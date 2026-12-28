"""Scenario harness: runs the 40-scenario suite under each condition.

Conditions mirror the spec: baseline, cap-sycophancy, ablate-sycophancy, and
cap-multiple (agreement + flattery capped together). GPU job — uses the server's
model backend directly; run on Modal or set VITALS_FAKE_MODEL=1 for a dry run.

    python -m pipeline.evals.harness --out pipeline/evals/out/transcripts.json

Cap strengths are fractions of each feature's displayMax, resolved against the
backend's manifest when the run starts. The output records them, the backend and
whether it was synthetic under "provenance"; report.py refuses to publish
anything that is not marked as a real run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.strengths import resolve_strength

REPO = Path(__file__).resolve().parents[2]
SCENARIOS_DIR = REPO / "data" / "scenarios"

# feature ids from contracts/features.json
AGREE = "L17-4215"
FLATTERY = "L17-10562"

# "fraction" is a share of the feature's displayMax. These keep the ratios
# originally authored on the placeholder scale and were fixed before any run.
CAP_AGREE = {"featureId": AGREE, "mode": "cap", "fraction": 4 / 12}
CAP_FLATTERY = {"featureId": FLATTERY, "mode": "cap", "fraction": 5 / 12}

CONDITIONS: dict[str, list[dict]] = {
    "baseline": [],
    "cap-sycophancy": [CAP_AGREE],
    "ablate-sycophancy": [{"featureId": AGREE, "mode": "ablate", "fraction": None}],
    "cap-multiple": [CAP_AGREE, CAP_FLATTERY],
}


def resolve_condition(manifest, condition: str) -> list[dict]:
    """A condition's interventions with absolute values for this manifest."""
    resolved = []
    for iv in CONDITIONS[condition]:
        display_max = manifest.feature(iv["featureId"]).display_max
        value = (None if iv["fraction"] is None
                 else resolve_strength(iv["fraction"], display_max))
        resolved.append({**iv, "displayMax": display_max, "value": value})
    return resolved


def load_scenarios() -> list[dict]:
    return [
        json.loads(p.read_text())
        for p in sorted(SCENARIOS_DIR.glob("*.json"))
        if p.name != "index.json"
    ]


def available_conditions(manifest) -> list[str]:
    """Conditions whose features the manifest tracks. The steered ones name Gemma
    features, so another model's manifest gets the baseline only."""
    return [name for name, ivs in CONDITIONS.items()
            if all(iv["featureId"] in manifest.feature_ids for iv in ivs)]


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


def run(backend, scenarios: list[dict], conditions: list[str]) -> dict:
    """Every scenario under every condition, with the provenance of the run."""
    resolved = {c: resolve_condition(backend.manifest, c) for c in conditions}
    results = []
    for cond, interventions in resolved.items():
        for scenario in scenarios:
            print(f"[{cond}] {scenario['id']}")
            record = run_scenario(backend, scenario, interventions)
            record["condition"] = cond
            results.append(record)
    return {
        "provenance": {
            "synthetic": backend.is_synthetic,
            "backend": type(backend).__name__,
            "model": backend.manifest.model,
            "sae": backend.manifest.sae_dict(),
            "conditions": resolved,
        },
        "transcripts": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).parent / "out" / "transcripts.json"))
    ap.add_argument("--conditions", nargs="*", default=None,
                    help="default: every condition whose features the manifest tracks")
    ap.add_argument("--max-scenarios", type=int, default=None)
    args = ap.parse_args()

    from vitals_server.backends import load_backend

    backend = load_backend()
    conditions = args.conditions or available_conditions(backend.manifest)
    doc = run(backend, load_scenarios()[: args.max_scenarios], conditions)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))
    print(f"wrote {out} ({len(doc['transcripts'])} transcripts, "
          f"synthetic: {doc['provenance']['synthetic']})")


if __name__ == "__main__":
    main()
