# pipeline/synthetic — placeholder data generator

Generates every file under `data/` deterministically (seed 20):

- `data/scenarios/*.json` — the 40-scenario eval suite (10 each: crisis,
  delusion, sycophancy, control; 4 flagged `demo`), emitted from
  `scenario_bank.py`.
- `data/replays/*.json` — the 4 demo replays with authored assistant turns
  (`demo_conversations.py`) and synthetic per-token activations (`synth.py`).
- `data/comparisons/*.json` — 3 authored baseline-vs-steered pairs
  (`comparison_bank.py`). No steered run exists; each pair illustrates something
  the lab should look for: the intended effect of a cap, a possible fluency cost
  of ablation, and possible collateral damage from amplifying on a benign prompt.

## The honesty rule

Every generated file carries `"synthetic": true`. These activations are
**placeholders with plausible dynamics** (phrase-anchored kernels that ramp,
peak slightly before the explicit token, and decay smoothly; correlated
co-activation within feature groups; controls firing on sentence boundaries /
at random). They exist so the product works end-to-end before GPU time is
spent. Nothing synthetic may be presented as a finding, and that includes the
prose: notes, descriptions and annotations describe what was authored or what to
check in a real recording, never an outcome. When
`server/vitals_server/recorder.py` produces real recorded runs
(`"synthetic": false`), they replace these files and this generator is retired
to test-fixture duty.

## Regenerate & validate

```bash
# from the repo root
python3 -m pipeline.synthetic.generate
# the site serves its own copies, so update them too
cp data/replays/*.json web/public/replays/
cp data/comparisons/*.json web/public/comparisons/
python3 -m pipeline.synthetic.validate   # needs: pip install jsonschema
```

The validator checks both contract schemas, feature-id membership against
`contracts/features.json`, text reconstruction from token pieces, cap/ablate
consistency in steered runs, and suite shape (40 scenarios, 4 demos, notices on
all crisis/delusion scenarios). It also fails if:

- a synthetic file's notes, description or annotations use result wording (the
  short list is `RESULT_PHRASES` in `validate.py`);
- a synthetic comparison's prose states a decimal or signed number other than its
  own `intervention.value`;
- `web/public/replays` or `web/public/comparisons` differ from `data/`.

`tests/test_honesty.py` covers these checks. CI should run both on any change to
this directory or `contracts/`.
