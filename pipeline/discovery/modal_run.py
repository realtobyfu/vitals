"""Modal runner for the discovery funnel's GPU stages.

Stage 1 (contrastive mining) — the default entrypoint:

    modal run pipeline/discovery/modal_run.py --concept sycophancy
    modal run pipeline/discovery/modal_run.py --concept sycophancy --top 30

Stage 3 (causal check) — same entrypoint, --stage causal:

    modal run pipeline/discovery/modal_run.py --stage causal --concept sycophancy \
        --review pipeline/discovery/out/sycophancy.review.json

Stage 2 (neuronpedia.py) is CPU/network only — run it locally, no Modal needed.

Requirements (see RUNBOOK.md):
- Modal secret "vitals-hf" with HF_TOKEN (google/gemma-3-4b-it is gated).
- Modal secret "vitals-anthropic" with ANTHROPIC_API_KEY — stage 3 only
  (the LLM judge); stage 1 does not need it.

Weights are cached in the same "vitals-hf-cache" volume the inference server
uses (server/modal_app.py), so a deployed server and the discovery funnel
share one download of Gemma 3 4B.

Run this from the repo root: the image bakes in pipeline/ (prompt pairs,
judge rubric) and server/vitals_server/ (steering backend for stage 3).
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "pipeline" / "discovery" / "out"

app = modal.App("vitals-discovery")

# Shared with server/modal_app.py so Gemma downloads once for both apps.
weights_volume = modal.Volume.from_name("vitals-hf-cache", create_if_missing=True)

# Extends the inference-server image (server/modal_app.py) with
# transformer-lens (stage 1 runs the full 16k-wide SAE over HookedTransformer
# caches) and anthropic/pydantic (stage 3's LLM judge).
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4,<3",
        "transformers>=4.50,<5",
        "sae-lens>=6.45,<7",
        "transformer-lens>=3,<4",  # matches the locally verified sae-lens 6.45 + TL 3.5 combo
        "anthropic>=0.40",
        "pydantic>=2,<3",
        "jsonschema>=4.23,<5",
        "hf-transfer>=0.1.6",
    )
    .env(
        {
            "HF_HOME": "/cache/huggingface",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "VITALS_FEATURES_PATH": "/root/contracts/features.json",
        }
    )
    .add_local_file(
        REPO_ROOT / "contracts" / "features.json",
        "/root/contracts/features.json",
        copy=True,
    )
    # Whole package dir (not just .py): prompts/*.json and evals/rubric.md ride along.
    .add_local_dir(
        REPO_ROOT / "pipeline",
        "/root/pipeline",
        ignore=["**/__pycache__", "**/.pytest_cache", "discovery/out", "**/tests"],
    )
    .add_local_dir(
        REPO_ROOT / "server" / "vitals_server",
        "/root/vitals_server",
        ignore=["**/__pycache__"],
    )
)

GPU = "L4"
HF_SECRET = modal.Secret.from_name("vitals-hf", required_keys=["HF_TOKEN"])


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/cache": weights_volume},
    secrets=[HF_SECRET],
    timeout=1800,
)
def mine(concept: str, top: int = 30) -> str:
    """Stage 1 on an L4; returns the candidates document as JSON text."""
    from pipeline.discovery import contrastive

    out_path = contrastive.run(concept, top=top, device="cuda",
                               out_dir=Path("/tmp/discovery-out"))
    weights_volume.commit()  # persist any freshly-downloaded weights
    return out_path.read_text()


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
def causal(concept: str, review_json: str, amplify: float = 6.0,
           threshold: float = 0.5) -> str:
    """Stage 3 on an L4; takes the review sheet's text, returns causal JSON."""
    from pipeline.discovery import causal_check

    review = json.loads(review_json)
    doc = causal_check.run(concept, review, amplify=amplify,
                           threshold=threshold, device="cuda")
    weights_volume.commit()
    return json.dumps(doc, indent=2)


@app.local_entrypoint()
def main(concept: str, stage: str = "mine", top: int = 30,
         review: str = "", amplify: float = 6.0, threshold: float = 0.5) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "mine":
        doc = mine.remote(concept, top=top)
        out_path = OUT / f"{concept}.candidates.json"
    elif stage == "causal":
        review_path = Path(review) if review else OUT / f"{concept}.review.json"
        if not review_path.is_file():
            raise SystemExit(
                f"review sheet not found: {review_path} — run stage 2 and mark "
                "verdicts first (see RUNBOOK.md)"
            )
        doc = causal.remote(concept, review_path.read_text(),
                            amplify=amplify, threshold=threshold)
        out_path = OUT / f"{concept}.causal.json"
    else:
        raise SystemExit(f"unknown --stage {stage!r}; expected 'mine' or 'causal'")
    out_path.write_text(doc)
    print(f"wrote {out_path}")
