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
| `grandiosity.json` | grandiose/referential vs mundane **user** messages, topic-matched | user message |

All 16,384 layer-17 features are ranked by mean activation difference
(max-over-tokens pooling) and rank-based AUROC between pos and neg sets. The
crisis pairs are topic-matched (same opening words where possible) precisely so
topic-word confounds lose the ranking.

**Lesson from the first real run (2026-07):** reply-contrast concepts surface
the assistant's *register* (affirmation, refusal voice), while user-message
contrasts surface *user-state content*. The original `delusion.json` reply
contrast found affirmation-register features, not grandiosity — hence the
added `grandiosity.json` user-message set for the user-state group.

```bash
python -m pipeline.discovery.contrastive --concept sycophancy --top 30
```

## Stage 2 — explanation cross-check (`neuronpedia.py`, CPU)

Pulls Neuronpedia autointerp explanations and top-activating examples for each
candidate and emits a review sheet (`out/<concept>.review.json`). The intended
process is that a human marks each row `KEEP`, `REJECT-CONFOUND` (discriminates
the sets for the wrong reason — topic words, formatting, list structure), or
`REJECT-UNCLEAR`, with a note. The judgment stays in the repo: rejected searches
are results too.

**The committed sheets are not there yet.** Their verdicts are agent drafts
(`out/draft_verdicts.json`, applied by `apply_verdicts.py`), and their notes keep
the prefix `draft (agent):` until a human confirms or edits them.

```bash
python -m pipeline.discovery.neuronpedia --concept sycophancy
```

`summarize.py` turns the sheets into `web/src/data/discovery-summary.json`, the
only source of discovery numbers on the site. It also computes two baselines from
the same texts: what length and exclamation marks alone would score, and how high
the best of 16,384 uninformative features would score by chance. Re-run it after
any change to a sheet, a prompt file or the manifest; a test fails if it is stale.
It also copies each feature's five saved snippets, verbatim and unselected, for the
"What each feature fires on" list on the Findings page.

```bash
python -m pipeline.discovery.summarize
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

## Running on Modal (or local Apple Silicon)

`modal_run.py` wraps stages 1 and 3 on an L4, sharing the weights volume with
the inference server:

```bash
modal run pipeline/discovery/modal_run.py --concept sycophancy
modal run pipeline/discovery/modal_run.py --stage causal --concept sycophancy \
    --review pipeline/discovery/out/sycophancy.review.json
```

Both GPU stages also run locally on Apple Silicon with `--device mps`. See
`RUNBOOK.md` for the full credential setup (HF license, Modal secrets,
`ANTHROPIC_API_KEY`), expected runtimes/costs, and the artifact flow into
`contracts/features.json`. `tests/` smoke-tests the stage-1 path on CPU with a
tiny non-gated model — no credentials needed:

```bash
pytest pipeline/discovery/tests/
```
