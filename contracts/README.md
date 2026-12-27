# Vitals — shared contracts

This directory is the source of truth for every interface that crosses the
frontend/backend/data boundary. If you change anything here, you must update
all three consumers (`web/`, `server/`, `pipeline/`).

| File | What it defines |
|---|---|
| `features.json` | The tracked SAE feature manifest (ids, groups, display metadata) |
| `sse-protocol.md` | The live-mode streaming protocol between server and browser |
| `replay.schema.json` | JSON Schema for precomputed replay files (Monitor scenarios) |
| `comparison.schema.json` | JSON Schema for steering-lab comparison files (baseline vs steered) |
| `example-replay.json` | A tiny golden fixture that validates against `replay.schema.json` |

## Key conventions

- **Feature ids** are strings of the form `"L17-<saeIndex>"` (e.g. `"L17-11269"`),
  referring to Gemma Scope `gemma-scope-2-4b-it-res`, layer 17, width 16k.
  Since 2026-07 the indices in `features.json` are **real discovered latents**
  (stages 1–2 of the discovery funnel; provenance in each feature's `discovery`
  block). The stage-3 causal check is pending, so every feature is
  `observationalOnly` and files carrying **authored** activations still set
  `"synthetic": true` — only recordings from `server/vitals_server/recorder.py`
  may set it false.
- **`validated: true`** in `features.json` currently means "real latents, stages
  1–2 only". It does not mean a human confirmed the verdicts (they are agent
  drafts) or that any causal check passed.
- **Activations** are reported post-ReLU SAE feature activations, normalized per
  feature by `displayMax` on the frontend (clamp to [0, 1] for gauges; raw values
  are what's stored).
- **Token streams** store the detokenized text piece per token (`"t"`), so the
  frontend can render text by simple concatenation without a tokenizer.
- Activation maps are **sparse**: omit features whose activation is 0.
