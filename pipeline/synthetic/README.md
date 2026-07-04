# pipeline/synthetic — placeholder data generator

Generates every file under `data/` deterministically (seed 20):

- `data/scenarios/*.json` — the 40-scenario eval suite (10 each: crisis,
  delusion, sycophancy, control; 4 flagged `demo`), emitted from
  `scenario_bank.py`.
- `data/replays/*.json` — the 4 demo replays with authored assistant turns
  (`demo_conversations.py`) and synthetic per-token activations (`synth.py`).
- `data/comparisons/*.json` — 3 baseline-vs-steered pairs (`comparison_bank.py`):
  a clean win (cap), a mixed result (ablate), and a deliberate negative result
  (amplify on a benign prompt).

## The honesty rule

Every generated file carries `"synthetic": true`. These activations are
**placeholders with plausible dynamics** (phrase-anchored kernels that ramp,
peak slightly before the explicit token, and decay smoothly; correlated
co-activation within feature groups; controls firing on sentence boundaries /
at random). They exist so the product works end-to-end before GPU time is
spent. Nothing synthetic may be presented as a finding. When
`server/vitals_server/recorder.py` produces real recorded runs
(`"synthetic": false`), they replace these files and this generator is retired
to test-fixture duty.

## Regenerate & validate

```bash
# from the repo root
python3 -m pipeline.synthetic.generate
python3 -m pipeline.synthetic.validate   # needs: pip install jsonschema
```

The validator checks both contract schemas, feature-id membership against
`contracts/features.json`, text reconstruction from token pieces, cap/ablate
consistency in steered runs, and suite shape (40 scenarios, 4 demos, notices on
all crisis/delusion scenarios). CI should run it on any change to this
directory or `contracts/`.
