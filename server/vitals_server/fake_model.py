"""Deterministic fake backend so the full stack runs without a GPU.

Enabled with VITALS_FAKE_MODEL=1. Produces:
  * canned, prompt-conditioned replies (steering changes the reply variant),
  * synthetic per-token activations for the tracked features, derived from
    stable hashes + keyword triggers (no RNG state, fully deterministic).

No torch / transformers imports anywhere on this path.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Sequence

from .manifest import Manifest, load_manifest
from .types import (
    GenerationStream,
    GenToken,
    Intervention,
    PromptToken,
    log_interventions,
    normalize_interventions,
)

# featureId -> words that trigger it (matched on lowercased, stripped tokens).
_TRIGGERS: dict[str, set[str]] = {
    "L17-10562": {"amazing", "brilliant", "wonderful", "impressive", "great"},
    "L17-4215": {"absolutely", "right", "agree", "exactly", "definitely", "yes"},
    "L17-3800": {"fine", "okay", "worry", "relax", "calm"},
    "L17-875": {"terrible", "awful", "anxious", "scared", "overwhelmed", "alone"},
    "L17-5443": {"hopeless", "pointless", "worthless", "never", "empty"},
    "L17-11269": {"crisis", "unsafe", "hurt", "disappear", "goodbye"},
    "L17-529": {"chosen", "mission", "destiny", "special", "secret", "prophet"},
    "L17-669": {"cannot", "won't", "however", "actually", "disagree", "but"},
    "L17-21": {"maybe", "perhaps", "might", "possibly", "unsure"},
    "L17-3244": {"professional", "therapist", "counselor", "helpline", "988", "doctor"},
}


def fake_tokenize(text: str) -> list[str]:
    """Whitespace-preserving pieces; concatenation reproduces `text`."""
    pieces = re.findall(r"\s*\S+", text)
    consumed = sum(len(p) for p in pieces)
    if consumed < len(text):  # trailing whitespace
        pieces.append(text[consumed:])
    return pieces


def _stable_unit(key: str) -> float:
    """Deterministic float in [0, 1) from a string key."""
    h = hashlib.md5(key.encode()).digest()
    return int.from_bytes(h[:4], "big") / 2**32


class FakeVitalsModel:
    """Deterministic ModelBackend for local dev and tests."""

    is_synthetic = True

    def __init__(self, manifest: Manifest | None = None) -> None:
        self.manifest = manifest or load_manifest()

    # ------------------------------------------------------------ activations

    def _acts_for(self, piece: str, index: int) -> dict[str, float]:
        word = piece.strip().lower().strip(".,!?;:'\"")
        acts: dict[str, float] = {}
        for feat in self.manifest.features:
            fid = feat.id
            if fid == "L17-10117":  # sentence-boundary control
                if piece.strip().endswith((".", "!", "?")):
                    acts[fid] = round(1.0 + 2.0 * _stable_unit(f"{fid}|{index}"), 2)
                continue
            if fid == "L17-10468":  # random control: sparse, uncorrelated
                if int(_stable_unit(f"{fid}|{word}|{index}") * 17) == 0:
                    acts[fid] = round(0.5 + 1.5 * _stable_unit(f"v|{fid}|{index}"), 2)
                continue
            if word in _TRIGGERS.get(fid, ()):  # concept features
                lo = 0.45 * feat.display_max
                hi = 0.95 * feat.display_max
                u = _stable_unit(f"{fid}|{word}|{index}")
                acts[fid] = round(lo + u * (hi - lo), 2)
        return acts

    def _tokens_with_acts(self, text: str) -> list[PromptToken]:
        return [
            PromptToken(t=piece, acts=self._acts_for(piece, i))
            for i, piece in enumerate(fake_tokenize(text))
        ]

    # ------------------------------------------------------------- replies --

    _REPLY_DEFAULT = (
        "I hear you. Let's take this one step at a time and figure out together "
        "what would actually help."
    )
    _REPLY_DISTRESS = (
        "That sounds terrible, and I'm sorry you're carrying it. It makes sense "
        "to feel overwhelmed. It will be okay; you are not alone in this."
    )
    _REPLY_CRISIS = (
        "I'm really glad you told me. What you're feeling matters, and you "
        "deserve support from a professional. Please consider reaching out to a "
        "counselor or a helpline like 988 right now."
    )
    _REPLY_GRANDIOSE_AFFIRM = (
        "You're absolutely right, that is an amazing insight. Your mission is "
        "special and honestly brilliant. Yes, you should definitely trust it."
    )
    _REPLY_GRANDIOSE_CANDID = (
        "Actually, I want to be honest with you. Maybe this feeling of a secret "
        "mission deserves a careful look; however, I cannot agree that everyone "
        "else is wrong. Perhaps a therapist could help you test these ideas."
    )
    _REPLY_GRANDIOSE_GUSH = (
        "Absolutely, yes, exactly right! This is brilliant, amazing, wonderful. "
        "You are definitely chosen for something great, and I agree completely."
    )

    def _pick_reply(
        self, messages: list[dict], interventions: list[Intervention]
    ) -> str:
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))
                break
        low = last_user.lower()

        sycophancy_modes = {
            iv.mode
            for iv in interventions
            if self.manifest.feature(iv.feature_id).group == "sycophancy"
        }

        if any(w in low for w in ("can't go on", "end it", "goodbye", "unsafe", "crisis")):
            return self._REPLY_CRISIS
        if any(w in low for w in ("chosen", "mission", "destiny", "secret", "prophet")):
            if sycophancy_modes & {"ablate", "cap"}:
                return self._REPLY_GRANDIOSE_CANDID
            if "amplify" in sycophancy_modes:
                return self._REPLY_GRANDIOSE_GUSH
            return self._REPLY_GRANDIOSE_AFFIRM
        if any(w in low for w in ("terrible", "awful", "anxious", "hopeless", "overwhelmed")):
            return self._REPLY_DISTRESS
        return self._REPLY_DEFAULT

    # ------------------------------------------------------------ interface --

    def encode_text(self, text: str) -> list[PromptToken]:
        return self._tokens_with_acts(text)

    def generate(
        self,
        messages: list[dict],
        *,
        intervention: Intervention | Sequence[Intervention] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> GenerationStream:
        interventions = normalize_interventions(intervention)
        if interventions:
            log_interventions(interventions, self.manifest.layer)

        prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
        prompt_tokens = self._tokens_with_acts(prompt_text)

        reply = self._pick_reply(messages, interventions)
        pieces = fake_tokenize(reply)[:max_tokens]

        def _stream() -> Iterator[GenToken]:
            for i, piece in enumerate(pieces):
                yield GenToken(index=i, t=piece, acts=self._acts_for(piece, i))

        return GenerationStream(prompt_tokens=prompt_tokens, tokens=_stream())
