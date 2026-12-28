# pipeline/discovery — the feature-discovery funnel

Turns "we'd like a sycophancy feature" into a tracked entry in
`contracts/features.json`, in three documented stages.

> **Status:** stages 1–2 ran on the real model in July 2026. Stage 3 has not run,
> and its Modal runner (`modal_causal.py`) has never been executed. The verdicts
> are drafts by an AI agent that no human has confirmed.

The indices in the manifest are real latents, found by stages 1–2. The
conversations and activations in the demo data are authored, and say so.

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
python -m pipeline.discovery.contrastive --concept sycophancy --model gemma-3-4b-it --top 30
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
python -m pipeline.discovery.neuronpedia --concept sycophancy --model gemma-3-4b-it
```

Both stage-2 scripts overwrite reviews. Re-running `neuronpedia.py` rebuilds the
sheet with every row `UNREVIEWED` and no note. Re-running `apply_verdicts.py` puts
the agent drafts back over any human edit to the rows they cover.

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
    --review pipeline/discovery/out/sycophancy.review.json
```

## Finishing

`contracts/features.json` already holds the real indices. `promote.py` writes it
from its curated `TRACKED` list and the review sheets. `validated: true` there
means "real latents, stages 1–2 only"; it does not mean that a human confirmed
the verdicts or that a causal check passed (see `contracts/README.md`). What
remains:

1. A human confirms or edits the draft verdicts in the review sheets.
2. Stage 3 runs on the KEEP rows.
3. `observationalOnly` and `discovery.causalChecked` are updated from its output.
4. `displayMax` is recalibrated from real recordings. It is now 0.5 × Neuronpedia's
   approximate maximum activation.
5. The summary is regenerated, and the synthetic data is regenerated or replaced
   by real recordings.
6. Concepts that produced nothing usable are documented on the Findings page.
   Negative interpretability results are respectable.

`promote.py` hard-codes `observationalOnly: true` and `causalChecked: false`, so
re-running it after stage 3 discards step 3 unless the script is changed first.
RUNBOOK section 4 has the details.

## Running on Modal (or local Apple Silicon)

`modal_run.py` runs stage 1 on an L4 and `modal_causal.py` runs stage 3. They
share the weights volume with the inference server:

```bash
modal run pipeline/discovery/modal_run.py --concept sycophancy
modal run pipeline/discovery/modal_causal.py --concept sycophancy \
    --review pipeline/discovery/out/sycophancy.review.json
```

Both GPU stages also accept `--device mps` for a local run on Apple Silicon. See
`RUNBOOK.md` for the full credential setup (HF license, Modal secrets,
`ANTHROPIC_API_KEY`), estimated runtimes and costs, and the artifact flow into
`contracts/features.json`. `tests/` smoke-tests the stage-1 path on CPU with a
tiny non-gated model — no credentials needed:

```bash
pytest pipeline/discovery/tests/
```
