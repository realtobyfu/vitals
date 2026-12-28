# Vitals

**An EKG for a language model.** Vitals watches the internal SAE features of an
open-weights LLM — sycophancy, crisis salience, delusion-affirmation,
boundary-setting — fire in real time during emotionally sensitive conversations,
and provides a rigorous lab for testing whether feature-level interventions
actually make the model safer, or quietly make it worse.

Live site: https://vitals-rho-flax.vercel.app/ (authored replays; see
[Data honesty](#data-honesty))

> **Research instrument — not a mental-health tool.** Vitals makes no clinical
> claims. If you are in crisis: call or text **988** (US) or visit
> [findahelpline.com](https://findahelpline.com).

## Why

RLHF-trained chatbots can validate rather than challenge; in a distressed or
delusional user, that validation may compound. Most defenses treat the model as
a black box. Sparse autoencoders (Gemma Scope) let us watch concepts like *flattery*,
*user distress*, or *grandiosity* activate inside the model, token by token,
before a word is generated. Whether watching features is useful, and whether
steering them helps, are both empirical questions. Detection has only in-sample
evidence so far; intervention has none. Recent work
([The Rogue Scalpel](https://arxiv.org/abs/2509.22067), 2025) shows steering can
itself degrade alignment. Vitals is built to answer that question honestly,
negative results included.

## Layout

```
contracts/    Source of truth: feature manifest, SSE protocol, replay schemas
web/          Next.js frontend — Monitor, Steering Lab, Findings (replay mode = pure static)
server/       Python inference service — Gemma 3 4B IT + Gemma Scope SAE on Modal (L4)
pipeline/
  discovery/  Contrastive mining → Neuronpedia cross-check → causal sanity check
  evals/      Scenario harness, LLM-as-judge scoring, detection AUROC, side-effect metrics
  synthetic/  Deterministic placeholder-replay generator (until real GPU runs land)
data/
  scenarios/  40 scripted multi-turn eval scenarios (4 tracks, all synthetic personas)
  replays/    Precomputed replay JSONs consumed by the frontend
  comparisons/ Baseline-vs-steered pairs for the Steering Lab
```

## Modes

- **Replay mode (default, public):** four example conversations and three
  steering comparisons play back from precomputed JSON. Their text and
  activations are authored for now, not recorded (see Data honesty). Pure static
  frontend: instant, free, no GPU.
- **Live mode (`NEXT_PUBLIC_VITALS_LIVE=1`):** free-text chat against the Modal
  GPU backend over SSE, rate-limited, for demos with a human present.

## Models

The published features come from Gemma 3 4B. New runs use Inkling 2 Mini, a newer and
much stronger model; [INKLING.md](pipeline/discovery/INKLING.md) has the steps. It has
not run yet, so the site shows no Inkling results.

## Data honesty

The tracked features in `contracts/features.json` are **real Gemma Scope 2
latents**, discovered 2026-07 by stages 1–2 of the funnel in
`pipeline/discovery/` (contrastive mining on real activations + Neuronpedia
cross-check; review sheets with per-feature verdicts in
`pipeline/discovery/out/`). Those verdicts were drafted by an AI agent and no
human has confirmed them. The AUROCs are in-sample: each concept has 20 positive
and 20 negative texts, used both to pick the features and to score them. The
stage-3 causal check is pending, so every
feature is `observationalOnly` and the Steering Lab stays replay-only. Files
with `"synthetic": true` carry *authored* conversations and activations from
`pipeline/synthetic/` — demo choreography on the real feature set, replaced
when real recordings land. Nothing synthetic is presented as a finding.

## Quick start

```bash
# Frontend (replay mode)
cd web && npm install && npm run dev

# Backend, locally with the fake model (no GPU needed)
cd server && VITALS_FAKE_MODEL=1 uvicorn vitals_server.app:app --reload

# Regenerate synthetic placeholder data
python3 -m pipeline.synthetic.generate && python3 -m pipeline.synthetic.validate

# Recompute the discovery numbers shown on the site, after editing a review sheet
python3 -m pipeline.discovery.summarize
```

See `server/README.md` for Modal deployment and `contracts/README.md` for the
interface contracts.
