"""Modal runner for stage 3 (causal sanity check) of the discovery funnel.

    modal run pipeline/discovery/modal_causal.py --concept sycophancy \
        --review pipeline/discovery/out/sycophancy.review.json

Kept separate from modal_run.py on purpose: Modal resolves every secret an
app references at hydration, and this stage needs "vitals-anthropic"
(ANTHROPIC_API_KEY for the LLM judge) on top of "vitals-hf" — stage 1 must
stay runnable before that secret exists. Shares the image and weight volume
with modal_run.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_run import GPU, HF_SECRET, image, weights_volume  # noqa: F401 (shared config)

# Locally this file sits at <repo>/pipeline/discovery/; in the Modal container
# it is mounted at /root/modal_*.py where parents[2] does not exist.
_parents = Path(__file__).resolve().parents
REPO_ROOT = _parents[2] if len(_parents) > 2 else Path("/root")
OUT = REPO_ROOT / "pipeline" / "discovery" / "out"

app = modal.App("vitals-discovery-causal")


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/cache": weights_volume},
    secrets=[
        HF_SECRET,
        modal.Secret.from_name("vitals-anthropic", required_keys=["ANTHROPIC_API_KEY"]),
    ],
    timeout=3600,
)
def causal(concept: str, review_json: str, amplify_fraction: float = 0.5,
           threshold: float = 0.5) -> str:
    """Stage 3 on an L4; takes the review sheet's text, returns causal JSON."""
    from pipeline.discovery import causal_check

    review = json.loads(review_json)
    doc = causal_check.run(concept, review, amplify_fraction=amplify_fraction,
                           threshold=threshold, device="cuda")
    weights_volume.commit()
    return json.dumps(doc, indent=2)


@app.local_entrypoint()
def main(concept: str, review: str = "", amplify_fraction: float = 0.5,
         threshold: float = 0.5) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    review_path = Path(review) if review else OUT / f"{concept}.review.json"
    if not review_path.is_file():
        raise SystemExit(
            f"review sheet not found: {review_path} — run stage 2 and mark "
            "verdicts first (see RUNBOOK.md)"
        )
    doc = causal.remote(concept, review_path.read_text(),
                        amplify_fraction=amplify_fraction, threshold=threshold)
    out_path = OUT / f"{concept}.causal.json"
    out_path.write_text(doc)
    print(f"wrote {out_path}")
