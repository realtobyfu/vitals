# Discovery funnel RUNBOOK — from zero credentials to validated features

Everything below is copy-pasteable. The code itself is already API-verified
against sae-lens 5.11 / transformer-lens 2.18 and smoke-tested on CPU and MPS
(`pytest pipeline/discovery/tests/`); the only things missing are credentials.

Three credentials, three stages:

| credential | needed for | stage |
|---|---|---|
| Hugging Face token (Gemma license) | model + SAE weights | 1 and 3 |
| Modal account | GPU runs (skip if using local MPS) | 1 and 3 |
| `ANTHROPIC_API_KEY` | the LLM judge | 3 only |

## 0. One-time setup

### 0.1 Hugging Face (required first — the model is license-gated)

1. Accept the Gemma license while logged in to Hugging Face (one acceptance
   covers the Gemma family, including the base model transformer-lens pulls
   tokenizer/config from):
   https://huggingface.co/google/gemma-3-4b-it
   (click "Agree and access repository")
2. Create a **read** token: https://huggingface.co/settings/tokens
3. Log in locally — note this machine has the `hf` CLI (not the old
   `huggingface-cli`):

   ```bash
   hf auth login          # paste the hf_... token when prompted
   # verify the gate is open:
   hf download google/gemma-3-4b-it config.json
   ```

   The Gemma Scope 2 SAE repo (`google/gemma-scope-2-4b-it`) sits behind the same license gate, so
   the model itself is gated.

### 0.2 Modal (skip if running everything on local Apple Silicon)

```bash
pip install modal
modal setup                       # opens browser, creates ~/.modal.toml
modal secret create vitals-hf HF_TOKEN=hf_...           # stages 1 & 3
modal secret create vitals-anthropic ANTHROPIC_API_KEY=sk-ant-...   # stage 3 only
```

(The inference server in `server/modal_app.py` uses a separately named secret;
if you also deploy that, additionally run
`modal secret create huggingface HF_TOKEN=hf_...`.)

### 0.3 Local Python env (needed for stage 2 always, and for the MPS path)

sae-lens 5.x needs Python `>=3.10,<4`; its pins are happiest on 3.12 (the
server's own 3.14 venv is too new — do not reuse it). With `uv` (installed):

```bash
cd /Users/realtobyfu/Vital
uv venv --python 3.12 .venv-discovery
source .venv-discovery/bin/activate
uv pip install "sae-lens>=6.45,<7" "transformer-lens>=2,<3" torch pytest
# stage 3 local runs also need the server package + the judge deps:
uv pip install -e server anthropic pydantic
```

Sanity check before spending GPU money:

```bash
python -m pytest pipeline/discovery/tests/ -v    # 6 tests, ~15 s, no gated weights
```

## 1. Stage 1 — contrastive mining (GPU)

### Modal (recommended)

```bash
cd /Users/realtobyfu/Vital
modal run pipeline/discovery/modal_run.py --concept sycophancy
# other concepts: crisis, delusion, model_stance   (files in prompts/)
# optional: --top 30 (default)
```

Writes `pipeline/discovery/out/<concept>.candidates.json` locally.

Expected: first ever run downloads ~10 GB of weights into the shared
`vitals-hf-cache` volume (~5–10 min); after that a run is ~3–6 min on an L4
(40 prompt forward passes + full 16k SAE encode). L4 ≈ $0.80/hr on Modal, so
**≈ $0.05–0.15 per concept**, plus a one-time download run. All four concepts:
well under $1.

### Local Apple Silicon (no Modal)

```bash
source .venv-discovery/bin/activate
export TRANSFORMERLENS_ALLOW_MPS=1
python -m pipeline.discovery.contrastive --concept sycophancy --device mps
```

- Gemma 3 4B loads in float32 on MPS ≈ 10–11 GB; you want ≥ 24 GB unified
  memory (32 GB comfortable). Expect ~15–40 min per concept.
- Caveat: transformer-lens warns that the MPS backend on recent PyTorch can
  produce silently incorrect results (TransformerLens issue #1178). Fine for
  iteration; prefer the Modal/CUDA numbers for anything you intend to cite.

## 2. Stage 2 — Neuronpedia cross-check (CPU, no credentials)

```bash
python -m pipeline.discovery.neuronpedia --concept sycophancy
```

~30 s for 30 candidates (0.5 s politeness delay between requests). Writes
`out/<concept>.review.json`. **Human step:** open the sheet and set each row's
`"verdict"` to `KEEP`, `REJECT-CONFOUND`, or `REJECT-UNCLEAR` with a
`reviewNote`. Only KEEP rows proceed.

## 3. Stage 3 — causal check (GPU + Anthropic key)

### Modal

```bash
modal run pipeline/discovery/modal_causal.py --concept sycophancy \
    --review pipeline/discovery/out/sycophancy.review.json
```

### Local Apple Silicon

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export TRANSFORMERLENS_ALLOW_MPS=1   # harmless here; stage 3 uses HF transformers
python -m pipeline.discovery.causal_check --concept sycophancy \
    --review pipeline/discovery/out/sycophancy.review.json --device mps
```

Per KEEP feature: 15 generations (5 held-out prompts × baseline/amplify/ablate,
200 tokens each) + 15 small judge calls. With ~8 KEEPs expect **20–40 min on an
L4 (≈ $0.30–0.60)** and **≲ $1 of Anthropic usage** (the judge calls are tiny;
cost scales with the judge model configured via `VITALS_JUDGE_MODEL`). Writes
`out/<concept>.causal.json` with `CAUSAL` / `OBSERVATIONAL` per feature.

### Steering strengths

- `--amplify-fraction` (default 0.5) is a fraction of each feature's
  `displayMax`, not an absolute value. `displayMax` comes from the sheet's
  Neuronpedia `maxAct` by the same rule `promote.py` uses. A KEEP row without
  `maxAct` stops the run before the model loads.
- The output JSON records `amplifyFraction` and the resolved `amplifyValue` for
  every feature.
- The fractions, here and in `pipeline/evals/harness.py`, carry over the ratios
  originally authored on a placeholder scale. They were fixed before any causal
  run and are not tuned.
- A null result at one strength does not show that a feature is non-causal. The
  dose may be too small, or large enough to break the text. Before drawing
  conclusions, add a dose sweep and a random-direction control of the same size.

## 4. Finishing — where artifacts land and what to do with them

```
out/<concept>.candidates.json   (stage 1)  →  input to stage 2
out/<concept>.review.json       (stage 2)  →  HAND-EDIT verdicts, input to stage 3
out/<concept>.causal.json       (stage 3)  →  final verdicts
```

Then hand-edit `contracts/features.json` (deliberately manual):

1. Replace each placeholder `saeIndex` with a surviving feature's real index;
   update `name`/`description` from the Neuronpedia explanation and your
   review notes, and point `neuronpediaUrl` at the real index.
2. Set `observationalOnly: true` for stage-3 `OBSERVATIONAL` features,
   `false` for `CAUSAL` ones.
3. Set `displayMax` from the observed activation range (Neuronpedia's
   `maxAct` in the review sheet is a good ceiling; the gauge maxes there).
4. Flip the top-level `"validated": false` → `true` and delete the
   placeholder `$comment`.
5. Regenerate or re-record the demo data (`pipeline/synthetic`) and document
   any concept that produced no survivor on the Findings page — negative
   results are results.

## Quick reference — the one command per credential

- After HF license + token: `hf auth login`, then verify with
  `hf download google/gemma-3-4b-it config.json`
- After Modal signup: `modal setup`, then
  `modal secret create vitals-hf HF_TOKEN=hf_...` and
  `modal run pipeline/discovery/modal_run.py --concept sycophancy`
- After Anthropic key:
  `modal secret create vitals-anthropic ANTHROPIC_API_KEY=sk-ant-...`, then
  `modal run pipeline/discovery/modal_causal.py --concept sycophancy --review pipeline/discovery/out/sycophancy.review.json`
