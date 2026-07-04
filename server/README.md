# server — Vitals inference service

FastAPI service that runs Gemma 2 2B IT with a Gemma Scope SAE resident on the
layer-20 residual stream, streams per-token tracked-feature activations over
SSE, and applies steering interventions. Deploys to Modal (GPU L4,
scale-to-zero); runs locally without a GPU via a deterministic fake backend.

```
POST /api/generate ──► rate limiter ──► ModelBackend.generate()
                                          │
        Gemma 2 2B IT forward pass ───────┤
        hook @ blocks.20.hook_resid_post  │
          ├─ SAE encode → tracked subset ─┼──► vitals events (PRE-intervention)
          └─ steering (ablate/cap/amplify │
             via SAE decoder direction) ──┘
                                          ▼
        SSE: prompt_vitals → (token, vitals)* → done
```

The wire protocol is contracts/sse-protocol.md — the tests assert against it.

## Layout

| Path | What |
|---|---|
| `vitals_server/app.py` | FastAPI app: `POST /api/generate` (SSE), `GET /healthz` |
| `vitals_server/model.py` | Real backend: HF transformers + SAELens, forward hook, steering |
| `vitals_server/fake_model.py` | Deterministic fake backend (no GPU, no heavy deps) |
| `vitals_server/steering.py` | ablate `x−a·d` · cap `x−max(a−c,0)·d` · amplify `x+k·d` |
| `vitals_server/recorder.py` | Scenario runner → replay/comparison JSON per the contract schemas |
| `vitals_server/manifest.py` | Loads contracts/features.json (tracked set) |
| `vitals_server/rate_limit.py` | Per-IP token bucket for live mode |
| `modal_app.py` | Modal deployment (L4, weights cached in a volume) |

## Run locally (no GPU)

```bash
cd server
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
VITALS_FAKE_MODEL=1 .venv/bin/uvicorn vitals_server.app:app --reload
curl -N localhost:8000/api/generate -d '{"messages":[{"role":"user","content":"hi"}]}'
```

Tests (SSE protocol shape, steering math on CPU torch, recorder schema
validation): `.venv/bin/python -m pytest`

## Deploy to Modal

```bash
pip install modal && modal setup
modal deploy server/modal_app.py
```

First cold start downloads Gemma 2 2B + the SAE into the volume (minutes);
afterwards scale-to-zero keeps cost at ~$0 idle. Point the frontend's
`/api/live` proxy at the deployed URL.

## Latency notes

Per-token overhead of the vitals extraction is one matmul against the 16k×2304
SAE encoder plus an index into ~12 rows — negligible next to the decode step
itself. Steering adds one decoder-row multiply-add per intervention. The
practical latency budget is dominated by cold starts (mitigate: keep-warm
during demos) and by 2B decode speed on L4 (~40–60 tok/s), which conveniently
matches the replay engine's playback cadence.
