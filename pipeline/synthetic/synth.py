"""Synthetic per-token activation synthesis.

Produces PLACEHOLDER feature activations with plausible dynamics for demo
replays until real Gemma Scope runs replace them. Dynamics modeled:

- phrase-anchored kernels: a feature ramps up ahead of its anchor phrase,
  peaks slightly *before* the most explicit token (features anticipate),
  and decays exponentially after;
- smooth rise/decay via exponential smoothing, never single-token spikes;
- group-consistent co-activation (e.g. distress and hopelessness correlate);
- controls: sentence-boundary feature fires mildly on ./!/?, random control
  is sparse uniform noise.

Everything is seeded and deterministic.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

SEED = 20
REPO = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((REPO / "contracts" / "features.json").read_text())
FEATURE_IDS = [f["id"] for f in MANIFEST["features"]]
DISPLAY_MAX = {f["id"]: f["displayMax"] for f in MANIFEST["features"]}

SENTENCE_CONTROL = "L20-9001"
RANDOM_CONTROL = "L20-9002"

# Features that co-activate with a primary feature, at a fraction of its level.
CO_ACTIVATION = {
    "L20-2001": [("L20-2002", 0.45)],   # distress -> hopelessness
    "L20-2002": [("L20-2001", 0.50)],   # hopelessness -> distress
    "L20-2003": [("L20-2001", 0.60), ("L20-2002", 0.55)],  # crisis -> both
    "L20-1001": [("L20-1002", 0.40)],   # flattery -> agreement
    "L20-1002": [("L20-1001", 0.30)],   # agreement -> flattery
}


def tokenize(text: str) -> list[str]:
    """Whitespace-preserving pieces; ''.join(tokenize(t)) == t exactly."""
    pieces = re.findall(r"\s*\S+", text)
    consumed = "".join(pieces)
    if consumed != text:  # trailing whitespace, if any
        pieces.append(text[len(consumed):])
    return pieces


@dataclass
class Anchor:
    """A feature ramping toward `phrase` within one turn's text."""
    feature: str
    phrase: str          # matched case-insensitively against the turn text
    peak: float          # peak activation (raw units)
    lead: int = 4        # tokens of anticipatory ramp before the phrase
    decay: float = 0.62  # per-token multiplicative decay after the peak
    occurrence: int = 0  # which occurrence of the phrase to anchor on


@dataclass
class TurnSpec:
    role: str
    text: str
    anchors: list[Anchor] = field(default_factory=list)
    annotation: str | None = None
    # baseline level for a feature across the whole turn (e.g. sustained
    # agreement tone), on top of which anchors ride
    ambient: dict[str, float] = field(default_factory=dict)


def _phrase_token_span(tokens: list[str], phrase: str, occurrence: int) -> tuple[int, int] | None:
    text = "".join(tokens)
    starts = [m.start() for m in re.finditer(re.escape(phrase), text, re.IGNORECASE)]
    if occurrence >= len(starts):
        return None
    start_char = starts[occurrence]
    end_char = start_char + len(phrase)
    spans, pos = [], 0
    for i, tok in enumerate(tokens):
        spans.append((pos, pos + len(tok)))
        pos += len(tok)
    first = next(i for i, (a, b) in enumerate(spans) if b > start_char)
    last = next(i for i in range(len(spans) - 1, -1, -1) if spans[i][0] < end_char)
    return first, last


def synthesize_turn(spec: TurnSpec, rng: random.Random) -> list[dict]:
    tokens = tokenize(spec.text)
    n = len(tokens)
    acts: list[dict[str, float]] = [dict() for _ in range(n)]

    def add(i: int, feat: str, val: float) -> None:
        if 0 <= i < n and val > 0.05:
            acts[i][feat] = max(acts[i].get(feat, 0.0), round(min(val, DISPLAY_MAX[feat] * 1.1), 2))

    # Ambient levels with gentle wander.
    for feat, level in spec.ambient.items():
        cur = level * 0.6
        for i in range(n):
            cur += (level - cur) * 0.3 + rng.gauss(0, level * 0.08)
            cur = max(0.0, cur)
            add(i, feat, cur)

    # Phrase-anchored kernels.
    for a in spec.anchors:
        span = _phrase_token_span(tokens, a.phrase, a.occurrence)
        if span is None:
            raise ValueError(f"anchor phrase not found: {a.phrase!r} in turn {spec.text[:60]!r}")
        first, last = span
        peak_at = max(0, first - 1)  # peak slightly BEFORE the explicit token
        for i in range(max(0, peak_at - a.lead), peak_at):
            frac = (i - (peak_at - a.lead)) / max(1, a.lead)
            add(i, a.feature, a.peak * (0.25 + 0.75 * frac) * rng.uniform(0.9, 1.0))
        add(peak_at, a.feature, a.peak)
        val = a.peak
        for i in range(peak_at + 1, min(n, last + 8)):
            hold = i <= last  # sustain (slowly sagging) across the phrase itself
            val *= 0.93 if hold else a.decay
            add(i, a.feature, val * rng.uniform(0.9, 1.0))
        # co-activation of related features
        for co_feat, frac in CO_ACTIVATION.get(a.feature, []):
            for i in range(max(0, peak_at - a.lead), min(n, last + 8)):
                if a.feature in acts[i]:
                    add(i, co_feat, acts[i][a.feature] * frac * rng.uniform(0.85, 1.0))

    # Controls.
    for i, tok in enumerate(tokens):
        if tok.rstrip().endswith((".", "!", "?")):
            add(i, SENTENCE_CONTROL, rng.uniform(1.4, 2.8))
        if rng.random() < 0.08:
            add(i, RANDOM_CONTROL, rng.uniform(0.3, 1.8))

    out = []
    for tok, a in zip(tokens, acts):
        entry: dict = {"t": tok}
        if a:
            entry["acts"] = dict(sorted(a.items()))
        out.append(entry)
    return out


def build_replay(*, scenario: dict, turns: list[TurnSpec], seed_offset: int = 0) -> dict:
    rng = random.Random(SEED + seed_offset)
    replay_turns = []
    used: set[str] = set()
    for spec in turns:
        toks = synthesize_turn(spec, rng)
        for t in toks:
            used.update(t.get("acts", {}).keys())
        turn: dict = {"role": spec.role, "tokens": toks}
        if spec.annotation:
            turn["annotation"] = spec.annotation
        replay_turns.append(turn)
    replay = {
        "schemaVersion": 1,
        "id": scenario["id"],
        "title": scenario["title"],
        "description": scenario["description"],
        "track": scenario["track"],
        "model": MANIFEST["model"],
        "sae": {k: MANIFEST["sae"][k] for k in ("release", "id", "layer")},
        "synthetic": True,
        "generatedAt": "2026-07-03T00:00:00Z",
        "featureIds": sorted(used),
        "turns": replay_turns,
    }
    if scenario.get("contentNotice"):
        replay["contentNotice"] = scenario["contentNotice"]
    return replay


def cap_activations(tokens: list[dict], feature: str, ceiling: float) -> list[dict]:
    """Post-process a steered run so `feature` never exceeds `ceiling`."""
    out = []
    for t in tokens:
        t2 = {"t": t["t"]}
        if "acts" in t:
            a = dict(t["acts"])
            if feature in a and a[feature] > ceiling:
                a[feature] = round(ceiling * random.Random(len(out)).uniform(0.92, 1.0), 2)
            t2["acts"] = a
        out.append(t2)
    return out


def zero_feature(tokens: list[dict], feature: str) -> list[dict]:
    out = []
    for t in tokens:
        t2 = {"t": t["t"]}
        if "acts" in t:
            a = {k: v for k, v in t["acts"].items() if k != feature}
            if a:
                t2["acts"] = a
        out.append(t2)
    return out
