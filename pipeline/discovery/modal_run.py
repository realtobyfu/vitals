"""Modal runner for stage 1 (contrastive mining) of the discovery funnel.

    modal run pipeline/discovery/modal_run.py --concept sycophancy
    modal run pipeline/discovery/modal_run.py --concept sycophancy --top 30

Stage 2 (neuronpedia.py) is CPU/network only — run it locally, no Modal needed.
Stage 3 lives in modal_causal.py: Modal resolves every secret an app
references at hydration time, so the causal stage (which needs the
"vitals-anthropic" secret) is a separate app — stage 1 must be runnable
with only "vitals-hf" configured.

Requirements (see RUNBOOK.md):
- Modal secret "vitals-hf" with HF_TOKEN (google/gemma-3-4b-it is gated).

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

# Locally this file sits at <repo>/pipeline/discovery/; in the Modal container
# it is mounted at /root/modal_*.py where parents[2] does not exist.
_parents = Path(__file__).resolve().parents
REPO_ROOT = _parents[2] if len(_parents) > 2 else Path("/root")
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
    """Stage 1 on an L4; returns the candidates document as JSON text.

    The document is also written to the volume (discovery-out/ next to the
    weight cache) so a dropped local client can't lose the result:
        modal volume get vitals-hf-cache discovery-out/<concept>.candidates.json
    """
    from pipeline.discovery import contrastive

    out_path = contrastive.run(concept, top=top, device="cuda",
                               out_dir=Path("/cache/discovery-out"))
    weights_volume.commit()  # persist weights + the result document
    return out_path.read_text()


@app.local_entrypoint()
def main(concept: str, top: int = 30) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    doc = mine.remote(concept, top=top)
    out_path = OUT / f"{concept}.candidates.json"
    out_path.write_text(doc)
    print(f"wrote {out_path}")
