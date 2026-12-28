"""Shared types for the model backend interface.

Both the real Gemma backend (`model.py`) and the deterministic fake
(`fake_model.py`) implement `ModelBackend`, so the FastAPI app, the recorder,
and the eval harness are backend-agnostic.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from .manifest import Manifest

logger = logging.getLogger("vitals.steering")

Mode = Literal["ablate", "cap", "amplify"]
VALID_MODES: tuple[Mode, ...] = ("ablate", "cap", "amplify")


@dataclass(frozen=True)
class Intervention:
    """A single-feature steering intervention (see contracts/sse-protocol.md)."""

    feature_id: str
    mode: Mode
    value: float | None  # cap ceiling c or amplify strength k; None for ablate

    @classmethod
    def from_request(cls, raw: dict | None, manifest: Manifest) -> "Intervention | None":
        if raw is None or raw.get("mode") is None:
            return None
        mode = raw.get("mode")
        if mode not in VALID_MODES:
            raise ValueError(f"invalid intervention mode: {mode!r}")
        feature_id = raw.get("featureId")
        if not isinstance(feature_id, str):
            raise ValueError("intervention.featureId must be a string")
        manifest.feature(feature_id)  # raises KeyError if unknown
        value = raw.get("value")
        if mode == "ablate":
            value = None
        else:
            if value is None:
                raise ValueError(f"intervention mode {mode!r} requires a value")
            value = float(value)
        return cls(feature_id=feature_id, mode=mode, value=value)

    def record(self, layer: int) -> dict:
        """The reproducibility log record / wire format for this intervention."""
        return {
            "featureId": self.feature_id,
            "mode": self.mode,
            "value": self.value,
            "layer": layer,
        }


def normalize_interventions(
    intervention: "Intervention | Sequence[Intervention] | None",
) -> list[Intervention]:
    if intervention is None:
        return []
    if isinstance(intervention, Intervention):
        return [intervention]
    return list(intervention)


def log_interventions(interventions: Sequence[Intervention], layer: int) -> None:
    """Every steered generation logs {feature, mode, value, layer}."""
    for iv in interventions:
        logger.info("steered_generation %s", iv.record(layer))


@dataclass(frozen=True)
class PromptToken:
    t: str
    acts: dict[str, float]  # sparse featureId -> activation; empty means all-zero


@dataclass(frozen=True)
class GenToken:
    index: int
    t: str
    acts: dict[str, float]  # PRE-intervention activations (monitor contract)


@dataclass
class GenerationStream:
    """Prompt vitals (eager) plus a lazy stream of generated tokens."""

    prompt_tokens: list[PromptToken]
    tokens: Iterator[GenToken]


@runtime_checkable
class ModelBackend(Protocol):
    manifest: Manifest
    # True when outputs are not from the real model. Recordings and eval runs
    # copy it into their files, so every backend must state it.
    is_synthetic: bool

    def encode_text(self, text: str) -> list[PromptToken]:
        """Per-token tracked-feature activations over a plain text string."""
        ...

    def generate(
        self,
        messages: list[dict],
        *,
        intervention: Intervention | Sequence[Intervention] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> GenerationStream:
        ...
