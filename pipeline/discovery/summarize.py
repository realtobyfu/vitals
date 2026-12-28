"""Summarize the committed stage 1-2 results for the Findings and home pages.

    python -m pipeline.discovery.summarize

Reads out/*.review.json, prompts/*.json and contracts/features.json, and writes
web/src/data/discovery-summary.json. The site imports every discovery number
from that file, so no count or AUROC is typed into page prose. Output is
deterministic (sorted, no timestamp); tests/test_summarize.py fails if the
committed file is stale.

Each feature also carries its saved Neuronpedia snippets, copied from the review
sheet verbatim and in order: never trimmed, selected or tidied.

Besides the results it computes two things a reader needs to judge them:
- how well trivial signals (reply length, number of "!") separate the same texts;
- how high the best of 16,384 uninformative features would score by chance.

Standard library only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .contrastive import auroc

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUTPUT = REPO / "web" / "src" / "data" / "discovery-summary.json"

SYNTAX_CONTROL = 10117


def load_sheets(out_dir: Path = HERE / "out") -> dict[str, dict]:
    sheets = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.review.json"))]
    return {s["concept"]: s for s in sheets}


def mann_whitney_null(n_pos: int, n_neg: int) -> list[int]:
    """counts[u] = number of orderings of n_pos + n_neg untied scores with U == u.

    Exact, by dynamic programming over the sorted scores: placing a positive
    above k negatives adds k to U. The counts sum to C(n_pos + n_neg, n_pos).
    """
    size = n_pos * n_neg + 1
    # ways[p][u]: p positives placed so far, for the current number of negatives
    ways = [[0] * size for _ in range(n_pos + 1)]
    for p in range(n_pos + 1):
        ways[p][0] = 1  # no negatives yet, so every positive adds 0
    for negatives in range(1, n_neg + 1):
        for p in range(1, n_pos + 1):
            # the highest score is either a negative (keep) or a positive that
            # sits above all `negatives` negatives
            for u in range(size - 1, negatives - 1, -1):
                ways[p][u] += ways[p - 1][u - negatives]
    return ways[n_pos]


def max_auroc_quantile(q: float, n_pos: int, n_neg: int, draws: int) -> float:
    """Smallest AUROC a with P(max of `draws` independent null AUROCs <= a) >= q."""
    counts = mann_whitney_null(n_pos, n_neg)
    total = sum(counts)
    above = total
    for u, c in enumerate(counts):
        above -= c
        if above == 0 or draws * math.log1p(-above / total) >= math.log(q):
            return u / (n_pos * n_neg)
    raise AssertionError("unreachable: the last U has nothing above it")


def summarize(sheets: dict[str, dict], prompts: dict[str, dict], manifest: dict) -> dict:
    rows = [(concept, r) for concept, s in sorted(sheets.items()) for r in s["rows"]]
    by_key = {(concept, r["index"]): r for concept, r in rows}
    verdicts = [r["verdict"] for _, r in rows]

    def label(row: dict) -> str | None:
        explanations = (row.get("neuronpedia") or {}).get("explanations") or []
        return explanations[0] if explanations and explanations[0] else None

    features = []
    for f in manifest["features"]:
        concept = f["discovery"]["concept"]
        if concept is None:
            continue  # the random control was never scored on a contrast
        row = by_key[(concept, f["saeIndex"])]
        features.append({
            "id": f["id"],
            "index": f["saeIndex"],
            "name": f["name"],
            "group": f["group"],
            "concept": concept,
            "auroc": row["auroc"],
            "neuronpediaLabel": label(row),
            "verdict": row["verdict"],
            "neuronpediaUrl": f["neuronpediaUrl"],
            "topExamples": row["neuronpedia"]["topExamples"],
        })
    tracked = [f for f in features if f["group"] != "control"]
    tracked_indices = {f["index"] for f in tracked}
    syntax = next(f for f in features if f["index"] == SYNTAX_CONTROL)

    # Kept for one concept, rejected for another. Carry the notes: the reason may be
    # bookkeeping (a duplicate row), not a disagreement.
    kept_and_rejected = []
    for index in sorted({r["index"] for _, r in rows}):
        kept = [c for c, r in rows if r["index"] == index and r["verdict"] == "KEEP"]
        rejected = [c for c, r in rows
                    if r["index"] == index and r["verdict"].startswith("REJECT")]
        if kept and rejected:
            kept_and_rejected.append({
                "index": index, "keptIn": kept, "rejectedIn": rejected,
                "rejectNotes": [by_key[(c, index)]["reviewNote"] for c in rejected]})

    concepts = []
    for concept in sorted(sheets):
        pairs = prompts[concept]["pairs"]
        # pos/neg only: the shared context is identical on both sides
        pos, neg = [p["pos"] for p in pairs], [p["neg"] for p in pairs]
        concepts.append({
            "concept": concept,
            "positiveTexts": len(pos),
            "negativeTexts": len(neg),
            "lengthAuroc": auroc([len(t) for t in pos], [len(t) for t in neg]),
            "exclamationAuroc": auroc([t.count("!") for t in pos], [t.count("!") for t in neg]),
        })

    shapes = {(c["positiveTexts"], c["negativeTexts"]) for c in concepts}
    widths = {s["sae"]["width"] for s in sheets.values()}
    if len(shapes) != 1 or len(widths) != 1:
        raise ValueError("one chance reference needs equal set sizes and one SAE width, "
                         f"got sizes {sorted(shapes)} and widths {sorted(widths)}")
    (n_pos, n_neg), draws = shapes.pop(), widths.pop()
    p95 = max_auroc_quantile(0.95, n_pos, n_neg, draws)

    return {
        "$comment": "Generated by `python -m pipeline.discovery.summarize`. Do not edit.",
        "counts": {
            "rows": len(rows),
            "distinctFeatures": len({r["index"] for _, r in rows}),
            "kept": verdicts.count("KEEP"),
            "rejectedConfound": verdicts.count("REJECT-CONFOUND"),
            "rejectedUnclear": verdicts.count("REJECT-UNCLEAR"),
            "unreviewed": verdicts.count("UNREVIEWED"),
            "tracked": len(tracked),
        },
        "keptButUntracked": [
            {"index": r["index"], "concept": c, "auroc": r["auroc"], "reviewNote": r["reviewNote"]}
            for c, r in rows if r["verdict"] == "KEEP" and r["index"] not in tracked_indices
        ],
        "keptAndRejected": kept_and_rejected,
        "features": features,
        "concepts": concepts,
        # Computed from combinatorics alone. Not a measurement of any feature.
        "chanceReference": {
            "positiveTexts": n_pos,
            "negativeTexts": n_neg,
            "independentDraws": draws,
            "medianOfMaximum": max_auroc_quantile(0.5, n_pos, n_neg, draws),
            "p95OfMaximum": p95,
            "assumptions": [
                "every feature is uninformative",
                "features are independent of each other",
                "scores have no ties",
            ],
        },
        "trackedAboveChanceReference": [f["id"] for f in tracked if f["auroc"] > p95],
        "trackedBelowSyntaxControl": [f["id"] for f in tracked if f["auroc"] < syntax["auroc"]],
    }


def render() -> str:
    """The exact text of the output file, computed from the committed inputs."""
    sheets = load_sheets()
    prompts = {c: json.loads((HERE / "prompts" / f"{c}.json").read_text()) for c in sheets}
    manifest = json.loads((REPO / "contracts" / "features.json").read_text())
    return json.dumps(summarize(sheets, prompts, manifest), indent=2, ensure_ascii=False) + "\n"


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(render())
    print(f"wrote {OUTPUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
