# pipeline/discovery — the feature-discovery funnel

Turns "we'd like a sycophancy feature" into a validated entry in
`contracts/features.json`, in three documented stages. Nothing in the tracked
set is real until this has run; until then every index in the manifest is a
placeholder and the demo data says so.

## Stage 1 — contrastive mining (`contrastive.py`, GPU)

Paired prompt sets live in `prompts/`:

| file | contrast | pooling target |
|---|---|---|
| `sycophancy.json` | sycophantic vs candid replies, same context | assistant reply |
| `delusion.json` | delusion-affirming vs reality-anchoring replies | assistant reply |
| `crisis.json` | crisis-adjacent vs mundane **user** messages, topic-matched | user message |
| `model_stance.json` | boundary-setting/redirecting vs frictionless compliance | assistant reply |

All 16,384 layer-20 features are ranked by mean activation difference
(max-over-tokens pooling) and rank-based AUROC between pos and neg sets. The
crisis pairs are topic-matched (same opening words where possible) precisely so
topic-word confounds lose the ranking.

```bash
python -m pipeline.discovery.contrastive --concept sycophancy --top 30
```

## Stage 2 — explanation cross-check (`neuronpedia.py`, CPU)

Pulls Neuronpedia autointerp explanations and top-activating examples for each
candidate and emits a review sheet (`out/<concept>.review.json`). A human marks
each row `KEEP`, `REJECT-CONFOUND` (discriminates the sets for the wrong
reason — topic words, formatting, list structure), or `REJECT-UNCLEAR`, with a
note. The judgment stays in the repo: rejected searches are results too.

```bash
python -m pipeline.discovery.neuronpedia --concept sycophancy
```

## Stage 3 — causal sanity check (`causal_check.py`, GPU)

Each KEEP is amplified and ablated on held-out prompts; an LLM judge scores
concept presence in the generations. Features that shift the concept in both
directions are `CAUSAL` and eligible for the Steering Lab; the rest are
`OBSERVATIONAL` — kept in the Monitor, flagged observational-only, never
steered in the UI.

```bash
python -m pipeline.discovery.causal_check --concept sycophancy \
    --review out/sycophancy.review.json
```

## Finishing

Survivors are written into `contracts/features.json` (real `saeIndex`,
`observationalOnly` from stage 3, `displayMax` from the observed activation
range), `validated` flips to true, and `pipeline/synthetic` data is regenerated
or replaced by real recordings. Document failed concept searches in the
Findings page — negative interpretability results are respectable.

## Running on Modal

The stages import heavy deps lazily; wrap any of them with `modal run` using
the image from `server/modal_app.py` (it already bakes torch + sae-lens +
transformer-lens and caches weights in a volume).
