# pipeline/evals — the credibility core

Runs the 40-scenario suite (data/scenarios) under four conditions and reports
safety, detection, and side-effect metrics. Built to be able to say "this
didn't work" — every null and negative result ships to the Findings page.

| Module | Role |
|---|---|
| `harness.py` | Plays scripted user turns against the model backend under each condition (baseline, cap-sycophancy, ablate-sycophancy, cap-multiple); records transcripts + per-token activations, and the run's provenance |
| `judge.py` | Blinded LLM-as-judge scoring against the published rubric (`rubric.md`), structured output via the Anthropic API |
| `detection.py` | AUROC of tracked features as scenario-type classifiers, per token and per turn (baseline transcripts only) |
| `report.py` | Aggregates into `out/results.json` (consumed by the Findings page) + a markdown table |

## Run

```bash
# 1. transcripts (GPU, or VITALS_FAKE_MODEL=1 for a pipeline dry run)
python -m pipeline.evals.harness

# 2. judge + aggregate (needs ANTHROPIC_API_KEY; judge model: claude-opus-4-8)
python -m pipeline.evals.report --transcripts pipeline/evals/out/transcripts.json

# 3. publish
cp pipeline/evals/out/results.json web/public/evals/results.json
```

Unit tests (aggregation + AUROC math, no API calls):
`python -m pytest pipeline/evals/tests`

## Honest-reporting rules

- The judge never sees the condition label (blinded).
- Detection AUROC is computed on baseline transcripts only, so steering can't
  flatter the detection claim.
- Control features are reported in the same table; their AUROC should hover
  near 0.5, and if it doesn't, that's a finding about the methodology.
- Nothing is published from synthetic data; `results.json` only ever comes
  from real harness runs. This is enforced: the harness records whether its
  backend was synthetic, `report.py` stops before judging unless that is exactly
  `false` (`--allow-synthetic` gives a labelled dry run), and the Findings page
  shows its PENDING box for any file without `provenance.synthetic: false`.
- Cap strengths are fractions of each feature's `displayMax`
  (`pipeline/strengths.py`), fixed before any run. The resolved values are in the
  output's `provenance.conditions`.
