"""Feature-level steering math on the layer-17 residual stream.

Interventions modify the residual `x` using the SAE decoder direction `d` of a
single tracked feature, where `a` is the feature's *current* (pre-intervention)
SAE activation at each position:

    ablate:   x <- x - a * d
    cap:      x <- x - max(a - c, 0) * d      (ceiling c)
    amplify:  x <- x + k * d

Monitor readings are always captured PRE-intervention (see the SSE contract);
these functions only change what flows into subsequent layers.

torch is imported lazily so the fake-model path never requires it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import torch


def apply_intervention(
    resid: "torch.Tensor",
    acts: "torch.Tensor",
    direction: "torch.Tensor",
    mode: str,
    value: float | None,
) -> "torch.Tensor":
    """Apply one intervention to a residual tensor.

    Args:
        resid: (..., d_model) residual stream activations.
        acts: (...,) current SAE activation of the feature at each position
            (post-ReLU, pre-intervention).
        direction: (d_model,) the feature's decoder direction (W_dec row).
        mode: "ablate" | "cap" | "amplify".
        value: cap ceiling c or amplify strength k; ignored for ablate.

    Returns:
        A new residual tensor of the same shape.
    """
    import torch

    direction = direction.to(resid.dtype)
    if mode == "ablate":
        coeff = acts.to(resid.dtype)
        return resid - coeff.unsqueeze(-1) * direction
    if mode == "cap":
        if value is None:
            raise ValueError("cap requires a ceiling value")
        coeff = torch.clamp(acts.to(resid.dtype) - float(value), min=0.0)
        return resid - coeff.unsqueeze(-1) * direction
    if mode == "amplify":
        if value is None:
            raise ValueError("amplify requires a strength value")
        return resid + float(value) * direction
    raise ValueError(f"unknown intervention mode: {mode!r}")
