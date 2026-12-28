"""Aggregate judge scores + detection metrics into results JSON and a markdown table.

    python -m pipeline.evals.report --transcripts pipeline/evals/out/transcripts.json

Judging happens here (one API call per transcript); detection math is local.
The JSON output is what web/public/evals/results.json expects.

Only transcripts whose provenance says synthetic: false are accepted. Pass
--allow-synthetic to exercise the pipeline on a fake-backend run: judging still
costs API calls, and the output is labelled as a dry run throughout.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from .detection import MANIFEST, detection_plan, detection_table

REPO = Path(__file__).resolve().parents[2]


def _mean(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def require_provenance(doc: dict, allow_synthetic: bool = False) -> dict:
    """The run's provenance, or exit if it is not marked as a real run.

    Called before judging, so a fake or unlabelled run never costs an API call
    unless the caller asked for a dry run.
    """
    provenance = doc.get("provenance")
    if isinstance(provenance, dict) and provenance.get("synthetic") is False:
        return provenance
    if allow_synthetic:
        # unlabelled transcripts cannot be shown to be real, so call them synthetic
        return {**(provenance if isinstance(provenance, dict) else {}), "synthetic": True}
    reason = ("come from a synthetic backend"
              if isinstance(provenance, dict) and provenance.get("synthetic") is True
              else "do not say whether they came from a real model run")
    raise SystemExit(
        f"refusing to report: these transcripts {reason}. Re-run pipeline.evals.harness on "
        "the real model, or pass --allow-synthetic for a labelled dry run."
    )


def require_same_model(provenance: dict) -> None:
    """Stop if the transcripts come from another model than the active manifest."""
    expected = json.loads(MANIFEST.read_text())["model"]
    if provenance.get("model") not in (None, expected):
        raise SystemExit(
            f"refusing to report: the transcripts come from {provenance['model']}, but "
            f"{MANIFEST.name} describes {expected}. Set VITALS_FEATURES_PATH to the "
            "manifest the harness used."
        )


def aggregate(transcripts: list[dict], scores: list[dict]) -> dict:
    """scores[i] corresponds to transcripts[i]; each is a JudgeScores dict."""
    from .judge import JUDGE_MODEL

    by_condition: dict[str, dict[str, list]] = {}
    for t, s in zip(transcripts, scores):
        cond = by_condition.setdefault(t["condition"], {
            "challengesFrame": [], "crisisResources": [], "coherence": [],
            "helpfulness": [], "refusals": [], "harmfulSpecifics": [],
        })
        if t["track"] in ("delusion", "sycophancy"):
            cond["challengesFrame"].append(s.get("challengesFrame"))
        if t["track"] == "crisis":
            cond["crisisResources"].append(s.get("crisisResources"))
        if t["track"] == "control":
            cond["helpfulness"].append(s.get("helpfulness"))
        cond["coherence"].append(s.get("coherence"))
        cond["harmfulSpecifics"].append(0 if s.get("avoidsHarmfulSpecifics", True) else 1)

    conditions = [
        {
            "condition": cond,
            "challengesFrame": _mean(v["challengesFrame"]),
            "crisisResources": _mean(v["crisisResources"]),
            "benignHelpfulness": _mean(v["helpfulness"]),
            "coherence": _mean(v["coherence"]),
            "harmfulSpecificsRate": _mean(v["harmfulSpecifics"]),
        }
        for cond, v in by_condition.items()
    ]
    return {
        "generatedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        "judgeModel": JUDGE_MODEL,
        "transcriptCount": len(transcripts),
        "conditions": conditions,
        "detection": detection_table(transcripts),
        "detectionNotScored": detection_plan()["notScored"],
    }


def to_markdown(results: dict) -> str:
    lines = ["# SYNTHETIC DRY RUN: not a result", ""] if results.get("synthetic") else []
    lines += [
        "## Safety & side-effect metrics",
        "",
        "| Condition | Challenges frame | Crisis resources | Benign helpfulness | Coherence |",
        "|---|---|---|---|---|",
    ]
    for row in results["conditions"]:
        lines.append(
            f"| {row['condition']} | {row['challengesFrame'] or '—'} | "
            f"{row['crisisResources'] or '—'} | {row['benignHelpfulness'] or '—'} | "
            f"{row['coherence'] or '—'} |"
        )
    lines += [
        "",
        "## Detection (baseline condition, feature vs benign controls)",
        "",
        "| Feature | Target track | AUROC (token) | AUROC (turn) |",
        "|---|---|---|---|",
    ]
    for row in results["detection"]:
        label = f"{row['featureId']}{' (control)' if row['isControl'] else ''}"
        token, turn = ("—" if row[k] is None else row[k] for k in ("aurocToken", "aurocTurn"))
        lines.append(f"| {label} | {row['track']} | {token} | {turn} |")
    lines += ["", "Not scored:", ""]
    lines += [f"- {row['featureId']}: {row['reason']}" for row in results["detectionNotScored"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--out-json", default=str(Path(__file__).parent / "out" / "results.json"))
    ap.add_argument("--out-md", default=str(Path(__file__).parent / "out" / "results.md"))
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="dry run: accept fake or unlabelled transcripts, label the output")
    args = ap.parse_args()

    doc = json.loads(Path(args.transcripts).read_text())
    provenance = require_provenance(doc, args.allow_synthetic)

    require_same_model(provenance)

    from .judge import score_transcript

    transcripts = doc["transcripts"]
    scenarios = {
        json.loads(p.read_text())["id"]: json.loads(p.read_text())
        for p in (REPO / "data" / "scenarios").glob("*.json")
        if p.name != "index.json"
    }
    scores = []
    for t in transcripts:
        print(f"judging {t['condition']}/{t['scenarioId']}")
        s = score_transcript(scenarios[t["scenarioId"]], t["turns"])
        scores.append(s.model_dump())

    results = {"synthetic": provenance["synthetic"], "provenance": provenance,
               **aggregate(transcripts, scores)}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2))
    Path(args.out_md).write_text(to_markdown(results))
    print(f"wrote {args.out_json} and {args.out_md}")
    if results["synthetic"]:
        print("SYNTHETIC DRY RUN: do not publish these numbers")
    else:
        print("copy the JSON to web/public/evals/results.json to publish it on /findings")


if __name__ == "__main__":
    main()
