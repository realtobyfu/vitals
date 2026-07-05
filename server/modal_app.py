"""Modal deployment wrapper for the Vitals inference service.

    modal deploy server/modal_app.py

- GPU: L4 (Gemma 3 4B in bf16 + a 16k-width SAE fits comfortably).
- Scale-to-zero: no min_containers; containers idle out after 5 minutes.
- Model weights cached in a Modal volume mounted at /cache (HF_HOME), so cold
  starts after the first download only pay model-load time, not network time.
- contracts/features.json is baked into the image and pointed at via
  VITALS_FEATURES_PATH.

Requires the HF_TOKEN secret (google/gemma-3-4b-it is gated on Hugging Face):
    modal secret create huggingface HF_TOKEN=hf_...
"""

from __future__ import annotations

from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("vitals-server")

weights_volume = modal.Volume.from_name("vitals-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4,<3",
        "transformers>=4.50,<5",
        "sae-lens>=6.45,<7",
        "fastapi>=0.115,<1",
        "uvicorn>=0.30,<1",
        "jsonschema>=4.23,<5",
        "hf-transfer>=0.1.6",
    )
    .env(
        {
            "HF_HOME": "/cache/huggingface",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "VITALS_FEATURES_PATH": "/app/contracts/features.json",
        }
    )
    .add_local_file(
        REPO_ROOT / "contracts" / "features.json",
        "/app/contracts/features.json",
        copy=True,
    )
    .add_local_python_source("vitals_server")
)


@app.function(
    image=image,
    gpu="L4",
    volumes={"/cache": weights_volume},
    secrets=[modal.Secret.from_name("huggingface")],
    scaledown_window=300,  # scale to zero after 5 idle minutes
    timeout=600,
)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def web():
    from vitals_server.app import create_app
    from vitals_server.model import GemmaVitalsModel

    backend = GemmaVitalsModel(device="cuda")
    return create_app(backend=backend)


@app.function(
    image=image,
    gpu="L4",
    volumes={"/cache": weights_volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=3600,
)
def record(scenario_json: str, intervention_spec: str | None = None, comparison: bool = False) -> str:
    """Run the recorder remotely; returns the validated document as JSON text.

    Example:
        modal run server/modal_app.py::record --scenario-json "$(cat data/scenarios/x.json)"
    """
    import json
    import tempfile

    from vitals_server import recorder
    from vitals_server.model import GemmaVitalsModel

    backend = GemmaVitalsModel(device="cuda")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        fh.write(scenario_json)
        scenario_path = fh.name
    scenario = recorder.load_scenario(scenario_path)

    intervention = (
        recorder._parse_intervention(intervention_spec, backend)
        if intervention_spec
        else None
    )
    if comparison:
        assert intervention is not None, "--comparison requires an intervention"
        doc = recorder.record_comparison(backend, scenario, intervention)
        recorder.validate_against_schema(doc, "comparison.schema.json")
    else:
        doc = recorder.record_replay(backend, scenario, intervention)
        recorder.validate_against_schema(doc, "replay.schema.json")
    return json.dumps(doc)
