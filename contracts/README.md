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

- **Feature ids** are strings of the form `"L20-<saeIndex>"` (e.g. `"L20-12082"`),
  referring to Gemma Scope `gemma-scope-2b-pt-res-canonical`, layer 20, width 16k.
  Until the discovery pipeline (§6 of the spec) has been run for real, indices in
  `features.json` are **placeholders** and every file carrying activations must set
  `"synthetic": true`.
- **Activations** are reported post-ReLU SAE feature activations, normalized per
  feature by `displayMax` on the frontend (clamp to [0, 1] for gauges; raw values
  are what's stored).
- **Token streams** store the detokenized text piece per token (`"t"`), so the
  frontend can render text by simple concatenation without a tokenizer.
- Activation maps are **sparse**: omit features whose activation is 0.
