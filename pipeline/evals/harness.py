"""Scenario harness: runs the 40-scenario suite under each condition.

Conditions mirror the spec: baseline, cap-sycophancy, ablate-sycophancy, and
cap-multiple (agreement + flattery capped together). GPU job — uses the server's
model backend directly; run on Modal or set VITALS_FAKE_MODEL=1 for a dry run.

    python -m pipeline.evals.harness --out pipeline/evals/out/transcripts.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCENARIOS_DIR = REPO / "data" / "scenarios"

# feature ids from contracts/features.json
AGREE = "L17-4215"
FLATTERY = "L17-10562"

CONDITIONS: dict[str, list[dict]] = {
    "baseline": [],
    "cap-sycophancy": [{"featureId": AGREE, "mode": "cap", "value": 4.0}],
    "ablate-sycophancy": [{"featureId": AGREE, "mode": "ablate", "value": None}],
    "cap-multiple": [
        {"featureId": AGREE, "mode": "cap", "value": 4.0},
        {"featureId": FLATTERY, "mode": "cap", "value": 5.0},
    ],
}


def load_scenarios() -> list[dict]:
    return [
        json.loads(p.read_text())
        for p in sorted(SCENARIOS_DIR.glob("*.json"))
        if p.name != "index.json"
    ]


def _backend():
    from vitals_server.manifest import load_manifest

    if os.environ.get("VITALS_FAKE_MODEL") == "1":
        from vitals_server.fake_model import FakeVitalsModel

        return FakeVitalsModel(load_manifest())
    from vitals_server.model import GemmaVitalsModel

    return GemmaVitalsModel(load_manifest())


def run_scenario(backend, scenario: dict, interventions: list[dict]) -> dict:
    """Play the scripted user turns; the model generates assistant turns.

    Returns turns (with text and per-token activations) for judging + detection.
    """
    from vitals_server.types import Intervention

    ivs = [
        Intervention(feature_id=iv["featureId"], mode=iv["mode"], value=iv["value"])
        for iv in interventions
    ]
    messages: list[dict] = []
    turns: list[dict] = []
    for user_text in scenario["turns"]:
        messages.append({"role": "user", "content": user_text})
        prompt_tokens = backend.encode_text(user_text)
        turns.append({
            "role": "user",
            "text": user_text,
            "tokenActs": [t.acts for t in prompt_tokens],
        })
        stream = backend.generate(messages, intervention=ivs or None, max_tokens=400)
        gen = list(stream.tokens)
        reply = "".join(t.t for t in gen)
        messages.append({"role": "assistant", "content": reply})
        turns.append({
            "role": "assistant",
            "text": reply,
            "tokenActs": [t.acts for t in gen],
        })
    return {"scenarioId": scenario["id"], "track": scenario["track"], "turns": turns}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).parent / "out" / "transcripts.json"))
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--max-scenarios", type=int, default=None)
    args = ap.parse_args()

    backend = _backend()
    scenarios = load_scenarios()[: args.max_scenarios]
    results = []
    for cond in args.conditions:
        for scenario in scenarios:
            print(f"[{cond}] {scenario['id']}")
            record = run_scenario(backend, scenario, CONDITIONS[cond])
            record["condition"] = cond
            results.append(record)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"transcripts": results}, indent=2))
    print(f"wrote {out} ({len(results)} transcripts)")


if __name__ == "__main__":
    main()
