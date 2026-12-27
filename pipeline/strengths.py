"""Steering strengths as fractions of a feature's displayMax.

SAE features live on very different scales: tracked features have displayMax in
the hundreds, so one absolute strength means "almost nothing" for one feature
and "almost ablated" for a cap on another. Strengths are therefore written as
fractions and resolved per feature when a run starts.

The fractions in use carry over the ratios originally authored on a placeholder
scale where displayMax was about 12 (pipeline/synthetic/synth.py rescales the
same way). They have not been tuned on any result.

Standard library only: imported by code that must run without a GPU stack.
"""
from __future__ import annotations

import math


def _check(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


def display_max_from_max_act(max_act: float) -> float:
    """displayMax for a feature, from Neuronpedia's maxActApprox.

    Same rule as pipeline/discovery/promote.py, which writes features.json.
    """
    return round(_check("maxAct", max_act) * 0.5, -1)


def resolve_strength(fraction: float, display_max: float) -> float:
    """Absolute cap ceiling or amplify strength, in the feature's raw units."""
    return _check("fraction", fraction) * _check("displayMax", display_max)
