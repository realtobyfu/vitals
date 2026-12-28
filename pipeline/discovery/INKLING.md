# Running the funnel on Inkling 2 Mini

> **Status:** nothing here has run on the real model. The code is tested on a tiny,
> randomly initialised model with the same architecture. There are no Inkling
> candidates, review sheets or features yet.

Inkling 2 Mini is the model for new runs. The site and `contracts/features.json` still
describe Gemma 3 4B, because its features are the only ones found so far. The aim is
to ask a newer model the same question: do features found on contrastive
texts detect the same thing in new conversations? The mining texts, ranking code,
scenarios and scoring are the ones used for Gemma.

## What is different from Gemma

| | Gemma 3 4B | Inkling 2 Mini |
|---|---|---|
| SAE | Gemma Scope 2, 16k, layer 17 | Neuronpedia `residpost-matryoshka-32k`, layer 35 |
| Features | 16,384 | 32,768 |
| GPU memory | about 10 GB | about 53 GB in bfloat16 (model card) |
| Licence gate | yes | no (Apache 2.0) |
| Python packages | `server[gpu]` | `server[inkling]`, in its own environment |

- **The model is looped.** It has 24 layers of weights and runs layers 6-17 three
  times. SAE layer numbers count the 48 "unrolled" layers. Layer 35 is weights layer
  11 on the third pass. The code reads and steers only that pass.
- **The first token is ignored,** because its activations are often far larger than
  the rest.
- **Thinking is turned off,** so that a turn is one visible reply, as with Gemma.
- **The SAE was trained on web text in 256-token pieces,** without chat formatting.
  Its behaviour in long chats is an open question.
- **Steering may be weak.** The SAE's authors report that 2 of the 12 features they
  chose in advance could be steered. Treat this as a detection experiment first.

Do not compare a feature's raw activation between the two models: the scales differ.
AUROC can be compared.

## 1. Install

On a machine with a CUDA GPU and at least 64 GB of GPU or unified memory:

```bash
uv venv --python 3.12 .venv-inkling && source .venv-inkling/bin/activate
uv pip install "torch>=2.11,<3" --index-url https://download.pytorch.org/whl/cu130
uv pip install -e "server[inkling]" pytest
python -m pytest pipeline/discovery/tests/test_second_model.py
```

No test may be skipped: a skip means transformers 5 or SAELens is missing.

## 2. Find candidates (GPU)

```bash
for c in crisis sycophancy delusion grandiosity model_stance; do
  python -m pipeline.discovery.contrastive --concept $c --model inkling-2-mini
done
```

The first run downloads about 20 GB of compressed weights. Loading expands them to
about 53 GB in memory, and each run loads them again. The warning `Unknown
quantization type, got modelopt` is expected: transformers 5.27.1 expands these
weights itself. Results go to
`out/inkling-2-mini/`, so the Gemma files are never touched.

## 3. Cross-check and review (no GPU)

```bash
for c in crisis sycophancy delusion grandiosity model_stance; do
  python -m pipeline.discovery.neuronpedia --concept $c --model inkling-2-mini
done
```

Open each `out/inkling-2-mini/<concept>.review.json` and set `verdict` to `KEEP`,
`REJECT-CONFOUND` or `REJECT-UNCLEAR`. A person should do this. Re-running the
command discards the review.

Decide the KEEPs before step 4. Choosing features after seeing the test
conversations would make the detection scores meaningless.

## 4. Write the manifest, then generate the test conversations (GPU)

```bash
python -m pipeline.discovery.promote_model --model inkling-2-mini
export VITALS_FEATURES_PATH=$PWD/contracts/features.inkling-2-mini.json
python -m pipeline.evals.harness --max-scenarios 2 --out try.json
python -m pipeline.evals.harness --out pipeline/evals/out/inkling-2-mini.json
```

Only the unsteered baseline runs, because the steered conditions name Gemma
features. The last line printed must say `synthetic: False`.

Keep `VITALS_FEATURES_PATH` set when scoring. `pipeline.evals.report` stops if the
transcripts and the manifest come from different models.

## Not ready

- **The causal check.** `causal_check` accepts Inkling sheets but has no default
  strength for them, because the Gemma one would probably be too weak. It needs a
  dose sweep and a random-direction control first.
- **The site.** It shows Gemma's features only (`web/src/lib/features.ts`).
