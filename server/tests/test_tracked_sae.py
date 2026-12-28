"""The sliced encoder must give the same activations as the SAE it came from."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from vitals_server.model import tracked_sae  # noqa: E402

D_IN, D_SAE, INDICES = 8, 32, [3, 17, 30]


class StubSae:
    """JumpReLU encode as in SAELens, with b_dec subtracted only if the cfg says so."""

    def __init__(self, apply_b_dec_to_input: bool):
        gen = torch.Generator().manual_seed(3)
        self.cfg = SimpleNamespace(apply_b_dec_to_input=apply_b_dec_to_input)
        self.W_enc = torch.randn(D_IN, D_SAE, generator=gen)
        self.W_dec = torch.randn(D_SAE, D_IN, generator=gen)
        self.b_enc = torch.randn(D_SAE, generator=gen)
        self.b_dec = 5 * torch.randn(D_IN, generator=gen)
        self.threshold = torch.rand(D_SAE, generator=gen)

    def encode(self, x):
        pre = (x - self.b_dec * self.cfg.apply_b_dec_to_input) @ self.W_enc + self.b_enc
        return pre * (pre > self.threshold)


@pytest.mark.parametrize("apply_b_dec_to_input", [False, True])
def test_slice_matches_the_full_sae(apply_b_dec_to_input):
    sae = StubSae(apply_b_dec_to_input)
    x = torch.randn(20, D_IN, generator=torch.Generator().manual_seed(4))
    expected = sae.encode(x)[:, INDICES]
    assert expected.any()
    assert torch.allclose(tracked_sae(sae, INDICES).encode(x), expected, atol=1e-5)


@pytest.mark.parametrize("apply_b_dec_to_input", [False, True])
def test_slice_matches_saelens_itself(apply_b_dec_to_input):
    sae_lens = pytest.importorskip("sae_lens")
    sae = sae_lens.JumpReLUSAE(sae_lens.JumpReLUSAEConfig(
        d_in=D_IN, d_sae=D_SAE, apply_b_dec_to_input=apply_b_dec_to_input))
    stub = StubSae(apply_b_dec_to_input)
    with torch.no_grad():
        for name in ("W_enc", "W_dec", "b_enc", "b_dec", "threshold"):
            getattr(sae, name).copy_(getattr(stub, name))
    x = torch.randn(20, D_IN, generator=torch.Generator().manual_seed(4))
    expected = sae.encode(x)[:, INDICES].detach()
    assert expected.any()
    assert torch.allclose(tracked_sae(sae, INDICES).encode(x), expected, atol=1e-5)
