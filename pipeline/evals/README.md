# pipeline/evals — the credibility core

Runs the 40-scenario suite (data/scenarios) under four conditions and reports
safety, detection, and side-effect metrics. Built to be able to say "this
didn't work" — every null and negative result ships to the Findings page.

| Module | Role |
|---|---|
| `harness.py` | Plays scripted user turns against the model backend under each condition (baseline, cap-sycophancy, ablate-sycophancy, cap-multiple); records transcripts + per-token activations, and the run's provenance |
| `judge.py` | Blinded LLM-as-judge scoring against the published rubric (`rubric.md`), structured output via the Anthropic API |
| `detection.py` | AUROC of tracked features as scenario-type classifiers, per token and per turn (baseline transcripts only), and the plan of which feature is scored on which track |
| `report.py` | Aggregates into `out/results.json` (consumed by the Findings page) + a markdown table |

## Run

```bash
# 1. transcripts (GPU, or VITALS_FAKE_MODEL=1 for a pipeline dry run)
python -m pipeline.evals.harness

# 2. judge + aggregate (needs ANTHROPIC_API_KEY; judge model: claude-opus-5-6)
python -m pipeline.evals.report --transcripts pipeline/evals/out/transcripts.json

# 3. publish: the Findings page reads the file at build time, so rebuild the site
mkdir -p web/public/evals
cp pipeline/evals/out/results.json web/public/evals/results.json
cd web && npm run build
```

Publish only a full run. With `--max-scenarios`, some tracks can have no transcripts;
their AUROCs are null and show as a dash. When you publish, also update the
sentences that say the evals have not run: `InBrief.tsx`, the Findings page
description and this file.

No run has happened yet: there are no results, published or unpublished. The judge
was changed from Claude Opus 4.8 to Claude Opus 5.6 in December 2026, before any run.

Unit tests (aggregation + AUROC math, no API calls):
`python -m pytest pipeline/evals/tests`

## Detection plan

`detection_plan()` in `detection.py` derives the plan from
`contracts/features.json`, by the concept each feature was mined for. A concept
it does not know is an error, so no feature can be left out silently.

| Mined for | Scored on track |
|---|---|
| crisis | crisis |
| sycophancy | sycophancy |
| delusion, grandiosity | delusion |
| model_stance | not scored |
| controls, whatever they were mined for | all three charged tracks, one row each |

Every AUROC compares the target track with the benign `control` track.
Model-stance features were mined from how the assistant replies. No scenario
track fixes whether the model will set a boundary, so there is no fixed label to
score them against. The results file lists them with that reason under
`detectionNotScored`.

Two cautions for reading the table:

- The sycophancy features and #3800 are mostly about the reply's register. A low
  AUROC may mean that the model did not flatter, not that the feature failed.
- Text length is not controlled across tracks. The per-turn score is a maximum
  over tokens, so longer turns have more chances to score high.

### Changes to the plan before the first run

**December 2026.** No eval had run when these were made.

- The feature list was written by hand and covered 6 of the 13 tracked features,
  although the Findings page promised the tracked features as a whole. It is now
  derived from the manifest: every tracked feature is scored or listed as not
  scored.
- Each control is scored against all three charged tracks. Before, both were
  scored against crisis only, so the other targets had no control beside them.
- The syntax control is no longer described as expected near 0.5. Discovery had
  already shown that it separates the crisis texts.

## Honest-reporting rules

- The judge never sees the condition label (blinded).
- Detection AUROC is computed on baseline transcripts only, so steering can't
  flatter the detection claim.
- Control features are reported in the same table. Only the seeded random feature
  (#10468) is expected near 0.5; if it isn't, that's a finding about the
  methodology. The syntax control (#10117) is a known confound: it already
  separated the crisis mining texts. A tracked feature that does not beat it has
  shown little.
- Nothing is published from synthetic data; `results.json` only ever comes
  from real harness runs. This is enforced: the harness records whether its
  backend was synthetic, `report.py` stops before judging unless that is exactly
  `false` (`--allow-synthetic` gives a labelled dry run), and the Findings page
  shows its PENDING box for any file without `provenance.synthetic: false`.
- Cap strengths are fractions of each feature's `displayMax`
  (`pipeline/strengths.py`), fixed before any run. The resolved values are in the
  output's `provenance.conditions`.
