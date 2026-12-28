# Discovery funnel RUNBOOK — from zero credentials to a causal check

> **Status:** stages 1–2 ran on the real model in July 2026. Stage 3 has not run,
> and its Modal runner (`modal_causal.py`) has never been executed. The verdicts
> are drafts by an AI agent that no human has confirmed.

This file covers Gemma 3 4B, the model behind the features on the site. New runs use
Inkling 2 Mini: see [INKLING.md](INKLING.md). The two commands for stages 1 and 2
default to Inkling, so the Gemma ones here name the model.

The commands below run from the repo root. The version pins are the ones in
`modal_run.py`. `pytest pipeline/discovery/tests/` smoke-tests the stage-1 path on
a small ungated model, and skips that part if sae-lens is not installed. The
model and the judge also need the credentials below. Runtimes and costs are
estimates.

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
3. Log in locally with the `hf` CLI (it replaces `huggingface-cli`):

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

Use the Python version and pins of the Modal image in `modal_run.py`, in an
environment separate from the server's. With `uv`, from the repo root:

```bash
uv venv --python 3.11 .venv-discovery
source .venv-discovery/bin/activate
uv pip install "sae-lens>=6.45,<7" "transformer-lens>=3,<4" torch pytest
# stage 3 local runs also need the server package + the judge deps:
uv pip install -e server anthropic pydantic
```

Sanity check before spending GPU money:

```bash
python -m pytest pipeline/discovery/tests/ -v    # no gated weights
```

## 1. Stage 1 — contrastive mining (GPU)

### Modal (recommended)

From the repo root:

```bash
modal run pipeline/discovery/modal_run.py --concept sycophancy
# other concepts: crisis, delusion, grandiosity, model_stance   (files in prompts/)
# optional: --top 30 (default)
```

Writes `pipeline/discovery/out/<concept>.candidates.json` locally.

Expected: first ever run downloads ~10 GB of weights into the shared
`vitals-hf-cache` volume (~5–10 min); after that a run is ~3–6 min on an L4
(40 prompt forward passes + full 16k SAE encode). L4 ≈ $0.80/hr on Modal, so
**≈ $0.05–0.15 per concept**, plus a one-time download run. All five concepts:
well under $1.

### Local Apple Silicon (no Modal)

```bash
source .venv-discovery/bin/activate
export TRANSFORMERLENS_ALLOW_MPS=1
python -m pipeline.discovery.contrastive --concept sycophancy --model gemma-3-4b-it --device mps
```

- Gemma 3 4B loads in float32 on MPS ≈ 10–11 GB; you want ≥ 24 GB unified
  memory (32 GB comfortable). Expect ~15–40 min per concept.
- Caveat: transformer-lens warns that the MPS backend on recent PyTorch can
  produce silently incorrect results (TransformerLens issue #1178). Fine for
  iteration; prefer the Modal/CUDA numbers for anything you intend to cite.

## 2. Stage 2 — Neuronpedia cross-check (CPU, no credentials)

```bash
python -m pipeline.discovery.neuronpedia --concept sycophancy --model gemma-3-4b-it
```

~30 s for 30 candidates (0.5 s politeness delay between requests). Writes
`out/<concept>.review.json`. **Human step:** open the sheet and set each row's
`"verdict"` to `KEEP`, `REJECT-CONFOUND`, or `REJECT-UNCLEAR` with a
`reviewNote`. Only KEEP rows proceed.

**Re-running this command discards the review.** It rebuilds the sheet with every
row `UNREVIEWED` and an empty note. The committed sheets hold agent drafts, applied
with `python -m pipeline.discovery.apply_verdicts`. Re-running that puts the drafts
back over any human edit to the rows they cover.

## 3. Stage 3 — causal check (GPU + Anthropic key)

### Modal

This runner has never been executed, so try one concept before relying on it.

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

## 4. Finishing — what remains, and what each file feeds

```
out/<concept>.candidates.json   (stage 1)  →  input to stage 2
out/<concept>.review.json       (stage 2)  →  human confirms verdicts, input to stage 3
out/<concept>.causal.json       (stage 3)  →  CAUSAL / OBSERVATIONAL per feature
```

`contracts/features.json` already has the real indices, and `validated: true`.
That flag means "real latents, stages 1–2 only", not that the verdicts were
confirmed or a causal check passed (see `contracts/README.md`). `promote.py` writes
the file from its curated `TRACKED` list and the review sheets:

```bash
python -m pipeline.discovery.promote
```

What remains, in order:

1. A human confirms or edits the draft verdicts and removes the `draft (agent):`
   prefix from the notes. If the tracked set changes, edit `TRACKED` and re-run
   `promote.py` now, before stage 3.
2. Stage 3 runs on the KEEP rows.
3. Update the manifest from its output: `discovery.causalChecked: true` for every
   feature that was checked, and `observationalOnly: false` only for `CAUSAL` ones.
   **`promote.py` hard-codes `observationalOnly: true` and `causalChecked: false`
   for every feature, so re-running it after this step discards these edits.**
   Change the script first if it has to run again. Update the manifest's `$comment`
   too; it says that stage 3 has not run.
4. Recalibrate `displayMax` from real recordings. It is now 0.5 × Neuronpedia's
   approximate maximum activation. Cap and amplify strengths are fractions of
   `displayMax`, so this changes their absolute values: do it before an eval run,
   not between runs that will be compared.
5. Copy every manifest change into `web/src/lib/features.ts`. It is a hand-kept copy,
   and a test compares only the descriptions.
6. Regenerate what depends on the sheets and the manifest, then replace the
   authored replays with real recordings when they exist:

   ```bash
   python -m pipeline.discovery.summarize
   python -m pipeline.synthetic.generate
   cp data/replays/*.json web/public/replays/
   cp data/comparisons/*.json web/public/comparisons/
   python -m pipeline.synthetic.validate
   ```

7. Document any concept that produced nothing usable on the Findings page.
   Negative results are results.

## Quick reference — the one command per credential

- After HF license + token: `hf auth login`, then verify with
  `hf download google/gemma-3-4b-it config.json`
- After Modal signup: `modal setup`, then
  `modal secret create vitals-hf HF_TOKEN=hf_...` and
  `modal run pipeline/discovery/modal_run.py --concept sycophancy`
- After Anthropic key:
  `modal secret create vitals-anthropic ANTHROPIC_API_KEY=sk-ant-...`, then
  `modal run pipeline/discovery/modal_causal.py --concept sycophancy --review pipeline/discovery/out/sycophancy.review.json`
