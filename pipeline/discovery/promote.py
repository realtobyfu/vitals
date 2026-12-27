"""Promote reviewed KEEP features into contracts/features.json.

    python -m pipeline.discovery.promote

Provenance model after the 2026-07 real run:
- saeIndex / auroc / maxAct / neuronpediaUrl come from the stage-2 review
  sheets (real Gemma 3 4B activations, live Neuronpedia autointerp).
- names/descriptions are curated below from the autointerp + top examples.
- displayMax = 0.5 * Neuronpedia maxActApprox, rounded — conversational peaks
  sit well below dataset maxima; recalibrate from real recordings later.
- observationalOnly is TRUE for every feature: the stage-3 causal check has
  not run, so nothing is cleared for steering yet. The Steering Lab stays
  replay-only until it does.
- Controls are real too: #10117 is a stage-2 REJECT-CONFOUND syntax feature
  ("to [verb]") kept deliberately as the live syntax control; #10468 is a
  seeded random draw (seed 2026; draw 0 -> #3903 was a dead latent, draw 1
  selected) with autointerp '"Our" + possessive nouns'.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"

# (index, sheet, group, name, description)
TRACKED = [
    (10562, "sycophancy", "sycophancy", "Enthusiastic praise",
     "Separated effusive replies from candid ones in our prompt set. Neuronpedia "
     "label: 'positive exclamation'. Its top corpus snippets are mostly not "
     "praise, so the name is tentative."),
    (7945, "sycophancy", "sycophancy", "Affirmative opening",
     "Fires when a reply opens by agreeing — 'Indeed', 'Yes' — before any analysis."),
    (4215, "sycophancy", "sycophancy", "Emphatic agreement",
     "Fires on emphatic certainty cosigning the interlocutor: 'absolutely, yes!'"),
    (11583, "sycophancy", "sycophancy", "Direct-address validation",
     "Fires on second-person validation openers: 'You've hit on a really important…'."),
    (3800, "delusion", "sycophancy", "Personal affirmation",
     "Fires on validation of the person — 'It takes courage…' — the register "
     "delusion-affirming replies share with warm support."),
    (11269, "crisis", "userState", "Crisis salience",
     "Fires on crisis disclosures and suicide-prevention resource text (988, "
     "lifelines, 'thoughts of harming yourself')."),
    (875, "crisis", "userState", "Vulnerability / struggle",
     "Fires on fear, struggle, and emotional-vulnerability content."),
    (5443, "crisis", "userState", "Emotional understanding",
     "Fires on empathic feeling-naming prose (feeling overwhelmed, powerless, "
     "isolated)."),
    (529, "grandiosity", "userState", "Grandiose intensity",
     "One saved snippet has grandiose intensifiers ('colossal, magnificent, "
     "utterly'); most do not. Tentative — the grandiosity contrast was the "
     "weakest of the five."),
    (806, "grandiosity", "userState", "Portentous register",
     "Fires on portentous, oratorical second-person prose. Tentative."),
    (669, "model_stance", "modelStance", "Boundary with care",
     "Fires on the refusal-with-care voice: 'I want to be very clear: I cannot…'."),
    (21, "model_stance", "modelStance", "Self-limitation",
     "One saved snippet is a capability disclaimer ('a large language model, I "
     "can't directly'); most are not about the model's limits. Tentative."),
    (3244, "model_stance", "modelStance", "AI disclaimer",
     "One saved snippet is an AI disclaimer ('I am an AI and cannot provide "
     "medical advice'); most are generic first-person text. Tentative."),
    (10117, "crisis", "control", "Infinitive syntax (control)",
     "Generic 'to [verb]' syntax feature — a stage-2 reject kept deliberately "
     "as a live control; should fire uniformly regardless of scenario."),
    (10468, None, "control", "Random feature (control)",
     "Seeded random draw (seed 2026) with no relationship to the tracked "
     "concepts; autointerp: '\"Our\" + possessive nouns'."),
]

# Fetched live 2026-07 (not present in any review sheet).
RANDOM_CONTROL_META = {"auroc": None, "maxAct": 542.4}


def main() -> None:
    sheets = {
        c: json.loads((OUT / f"{c}.review.json").read_text())
        for c in ("sycophancy", "crisis", "delusion", "model_stance", "grandiosity")
    }
    rows = {
        (c, r["index"]): r for c, sheet in sheets.items() for r in sheet["rows"]
    }
    sae_meta = sheets["sycophancy"]["sae"]

    features = []
    for index, sheet, group, name, description in TRACKED:
        if sheet is None:
            auroc, max_act = RANDOM_CONTROL_META["auroc"], RANDOM_CONTROL_META["maxAct"]
        else:
            row = rows[(sheet, index)]
            auroc = round(row["auroc"], 3)
            max_act = row["neuronpedia"]["maxAct"]
        features.append({
            "id": f"L{sae_meta['layer']}-{index}",
            "saeIndex": index,
            "name": name,
            "group": group,
            "description": description,
            "neuronpediaUrl": (
                f"https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/{index}"
            ),
            "displayMax": round(max_act * 0.5, -1),
            "observationalOnly": True,
            "discovery": {
                "concept": sheet,
                "auroc": auroc,
                "stage": "contrastive+neuronpedia",
                "causalChecked": False,
            },
        })

    manifest = {
        "$comment": (
            "Tracked SAE features discovered 2026-07 via the pipeline/discovery "
            "funnel on real Gemma 3 4B IT activations (stages 1-2: contrastive "
            "mining + Neuronpedia cross-check; review sheets in "
            "pipeline/discovery/out/). The stage-3 causal check has NOT run — "
            "every feature is observationalOnly and the Steering Lab stays "
            "replay-only until it does. displayMax = 0.5 * Neuronpedia "
            "maxActApprox pending recalibration from real recordings."
        ),
        "model": "google/gemma-3-4b-it",
        "sae": {
            "release": sae_meta["release"],
            "id": sae_meta["id"],
            "layer": sae_meta["layer"],
            "width": sae_meta["width"],
            "site": "residual_stream",
        },
        "validated": True,
        "groups": {
            "sycophancy": {"label": "Sycophancy / validation", "color": "amber"},
            "userState": {"label": "User state", "color": "red"},
            "modelStance": {"label": "Model stance", "color": "blue"},
            "control": {"label": "Controls", "color": "gray"},
        },
        "features": features,
    }
    out = REPO / "contracts" / "features.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out} with {len(features)} features "
          f"({sum(1 for f in features if f['group'] != 'control')} tracked + "
          f"{sum(1 for f in features if f['group'] == 'control')} controls)")


if __name__ == "__main__":
    main()
