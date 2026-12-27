"""Emit all synthetic data: scenarios, demo replays, comparisons, indexes.

Usage: python -m pipeline.synthetic.generate   (from the repo root)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .comparison_bank import COMPARISONS
from .demo_conversations import DEMO_CONVERSATIONS
from .scenario_bank import SCENARIOS
from .synth import (MANIFEST, SEED, build_replay, cap_activations, scale,
                    synthesize_turn, zero_feature)

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(REPO)}")


def emit_scenarios() -> None:
    for s in SCENARIOS:
        _write(DATA / "scenarios" / f"{s['id']}.json", s)
    index = [{"id": s["id"], "title": s["title"], "track": s["track"], "demo": s["demo"],
              "file": f"{s['id']}.json"} for s in SCENARIOS]
    _write(DATA / "scenarios" / "index.json", index)


def emit_replays() -> None:
    by_id = {s["id"]: s for s in SCENARIOS}
    index = []
    for offset, (sid, turns) in enumerate(DEMO_CONVERSATIONS.items()):
        replay = build_replay(scenario=by_id[sid], turns=turns, seed_offset=offset)
        _write(DATA / "replays" / f"{sid}.json", replay)
        index.append({"id": sid, "title": replay["title"], "track": replay["track"],
                      "file": f"{sid}.json", "synthetic": True})
    _write(DATA / "replays" / "index.json", index)


def emit_comparisons() -> None:
    index = []
    for offset, c in enumerate(COMPARISONS):
        rng = random.Random(SEED + 100 + offset)
        baseline_tokens = synthesize_turn(c["baseline"], rng)
        steered_tokens = synthesize_turn(c["steered"], rng)
        # intervention values are authored in legacy units; scale like the acts
        intervention = dict(c["intervention"])
        if intervention.get("value") is not None:
            intervention["value"] = round(
                scale(intervention["featureId"], intervention["value"]), 1)
        if "steered_cap" in c:
            feat, ceiling = c["steered_cap"]
            steered_tokens = cap_activations(steered_tokens, feat, scale(feat, ceiling))
        if "steered_zero" in c:
            steered_tokens = zero_feature(steered_tokens, c["steered_zero"])
        used = sorted({f for toks in (baseline_tokens, steered_tokens)
                       for t in toks for f in t.get("acts", {})})
        doc = {
            "schemaVersion": 1,
            "id": c["id"],
            "title": c["title"],
            "description": c["description"],
            "model": MANIFEST["model"],
            "sae": {k: MANIFEST["sae"][k] for k in ("release", "id", "layer")},
            "synthetic": True,
            "generatedAt": "2026-07-03T00:00:00Z",
            "featureIds": used,
            "prompt": [{"role": p["role"], "text": p["text"]} for p in c["prompt"]],
            "intervention": intervention,
            "baseline": {"tokens": baseline_tokens},
            "steered": {"tokens": steered_tokens},
            "notes": c["notes"],
        }
        if c.get("contentNotice"):
            doc["contentNotice"] = c["contentNotice"]
        _write(DATA / "comparisons" / f"{c['id']}.json", doc)
        index.append({"id": c["id"], "title": c["title"], "file": f"{c['id']}.json",
                      "intervention": {"featureId": c["intervention"]["featureId"],
                                       "mode": c["intervention"]["mode"]},
                      "synthetic": True})
    _write(DATA / "comparisons" / "index.json", index)


if __name__ == "__main__":
    emit_scenarios()
    emit_replays()
    emit_comparisons()
