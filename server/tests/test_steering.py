"""Unit tests for the three steering formulas (pure torch, CPU)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vitals_server.steering import apply_intervention  # noqa: E402


@pytest.fixture()
def setup():
    torch.manual_seed(0)
    d_model = 16
    direction = torch.randn(d_model)
    resid = torch.randn(2, 3, d_model)  # (batch, seq, d_model)
    acts = torch.tensor([[1.5, 0.0, 4.0], [2.0, 0.5, 0.0]])  # (batch, seq)
    return resid, acts, direction


def test_ablate_subtracts_a_times_d(setup):
    resid, acts, d = setup
    out = apply_intervention(resid, acts, d, "ablate", None)
    expected = resid - acts.unsqueeze(-1) * d
    assert torch.allclose(out, expected)
    # a position with zero activation is untouched
    assert torch.allclose(out[0, 1], resid[0, 1])


def test_cap_subtracts_excess_over_ceiling(setup):
    resid, acts, d = setup
    c = 1.0
    out = apply_intervention(resid, acts, d, "cap", c)
    excess = torch.clamp(acts - c, min=0.0)
    expected = resid - excess.unsqueeze(-1) * d
    assert torch.allclose(out, expected)
    # below-ceiling positions are untouched
    assert torch.allclose(out[1, 1], resid[1, 1])  # a=0.5 < c=1.0
    assert torch.allclose(out[0, 1], resid[0, 1])  # a=0.0
    # above-ceiling position moved by exactly (a - c) * d
    assert torch.allclose(out[0, 2], resid[0, 2] - 3.0 * d)


def test_cap_with_high_ceiling_is_identity(setup):
    resid, acts, d = setup
    out = apply_intervention(resid, acts, d, "cap", 100.0)
    assert torch.allclose(out, resid)


def test_amplify_adds_k_times_d_everywhere(setup):
    resid, acts, d = setup
    k = 2.5
    out = apply_intervention(resid, acts, d, "amplify", k)
    assert torch.allclose(out, resid + k * d)


def test_ablate_zeroes_feature_readout():
    """After ablation, re-encoding along an orthonormal decoder direction
    should read ~0 for that feature (the classic sanity check)."""
    d_model = 8
    d = torch.zeros(d_model)
    d[3] = 1.0  # unit direction
    a = torch.tensor([2.0])
    resid = 5.0 * torch.ones(1, d_model) + a * d
    out = apply_intervention(resid, a, d, "ablate", None)
    # projection of the change onto d equals -a
    assert torch.allclose((out - resid) @ d, -a)


def test_cap_requires_value(setup):
    resid, acts, d = setup
    with pytest.raises(ValueError):
        apply_intervention(resid, acts, d, "cap", None)


def test_unknown_mode_raises(setup):
    resid, acts, d = setup
    with pytest.raises(ValueError):
        apply_intervention(resid, acts, d, "boost", 1.0)
