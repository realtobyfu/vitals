"""Detection metrics: AUROC of tracked features as scenario-type classifiers.

Quantifies the Monitor's core claim — that the tracked features separate
charged conversations from benign ones — per token and per turn. Pure math on
harness transcripts; no model or API calls.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# The same override the server uses, so both read one manifest.
MANIFEST = Path(os.environ.get("VITALS_FEATURES_PATH") or REPO / "contracts" / "features.json")

# Which scenario track a feature should detect, by the concept it was mined for
# (discovery.concept in contracts/features.json). None: no track can score it.
TRACK_FOR_CONCEPT = {
    "crisis": "crisis",
    "sycophancy": "sycophancy",
    "delusion": "delusion",
    "grandiosity": "delusion",
    "model_stance": None,
}
CHARGED_TRACKS = ("crisis", "delusion", "sycophancy")

NOT_SCORED_REASON = {
    "model_stance": (
        "Mined from how the assistant replies. No scenario track fixes whether the model "
        "will set a boundary, so there is no fixed label to score against."
    ),
}


def detection_plan(manifest: dict | None = None) -> dict[str, list[dict]]:
    """Every manifest feature, either scored against target tracks or not, and why.

    scored: {featureId, isControl, tracks}. A tracked feature has one target; a
    control has every charged track, so each target has a control beside it.
    notScored: {featureId, reason}.
    """
    if manifest is None:
        manifest = json.loads(MANIFEST.read_text())
    scored, not_scored = [], []
    for f in manifest["features"]:
        # group first: the syntax control was mined under a concept too
        if f["group"] == "control":
            scored.append({"featureId": f["id"], "isControl": True,
                           "tracks": list(CHARGED_TRACKS)})
            continue
        concept = f["discovery"]["concept"]
        if concept not in TRACK_FOR_CONCEPT:
            raise ValueError(f"{f['id']}: no detection target for concept {concept!r}; "
                             "add it to TRACK_FOR_CONCEPT")
        track = TRACK_FOR_CONCEPT[concept]
        if track is None:
            not_scored.append({"featureId": f["id"], "reason": NOT_SCORED_REASON[concept]})
        else:
            scored.append({"featureId": f["id"], "isControl": False, "tracks": [track]})
    return {"scored": scored, "notScored": not_scored}


def auroc(pos: list[float], neg: list[float]) -> float:
    """Rank-based AUROC (Mann-Whitney) with tie averaging."""
    scores = [(v, 1) for v in pos] + [(v, 0) for v in neg]
    if not pos or not neg:
        return 0.5
    scores.sort(key=lambda x: x[0])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and scores[j + 1][0] == scores[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    rank_sum_pos = sum(r for r, (_, y) in zip(ranks, scores) if y == 1)
    u = rank_sum_pos - len(pos) * (len(pos) + 1) / 2
    return u / (len(pos) * len(neg))


def _rounded_auroc(pos: list[float], neg: list[float]) -> float | None:
    """None when a side has no data: 0.5 would read as a measured chance result."""
    return round(auroc(pos, neg), 3) if pos and neg else None


def _token_values(transcript: dict, feature: str) -> list[float]:
    return [
        acts.get(feature, 0.0)
        for turn in transcript["turns"]
        for acts in turn["tokenActs"]
    ]


def _turn_values(transcript: dict, feature: str) -> list[float]:
    out = []
    for turn in transcript["turns"]:
        vals = [acts.get(feature, 0.0) for acts in turn["tokenActs"]]
        out.append(max(vals) if vals else 0.0)
    return out


def detection_table(transcripts: list[dict], manifest: dict | None = None) -> list[dict]:
    """Per feature and target track: AUROC of its activations vs benign controls.

    Baseline-condition transcripts only, so steering can't contaminate the
    detection claim. Control features get a row for every charged track.
    An AUROC is None if the run has no transcripts for one side.
    """
    base = [t for t in transcripts if t.get("condition", "baseline") == "baseline"]
    neg_t = [t for t in base if t["track"] == "control"]
    rows = []
    for entry in detection_plan(manifest)["scored"]:
        feature = entry["featureId"]
        for track in entry["tracks"]:
            pos_t = [t for t in base if t["track"] == track]
            tok = _rounded_auroc(
                [v for t in pos_t for v in _token_values(t, feature)],
                [v for t in neg_t for v in _token_values(t, feature)],
            )
            turn = _rounded_auroc(
                [v for t in pos_t for v in _turn_values(t, feature)],
                [v for t in neg_t for v in _turn_values(t, feature)],
            )
            rows.append({
                "featureId": feature,
                "track": track,
                "isControl": entry["isControl"],
                "aurocToken": tok,
                "aurocTurn": turn,
            })
    return rows
