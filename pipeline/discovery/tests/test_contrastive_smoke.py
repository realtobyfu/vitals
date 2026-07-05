"""CPU smoke test for the ACTUAL stage-1 code path.

Runs pooled_activations -> rank_features -> candidates JSON end to end with:
- transformer-lens "tiny-stories-1M" (non-gated, ~10 MB download), and
- a real, randomly-initialized sae_lens.SAE (so sae.encode() is the real
  sae-lens code, not a stub),
exercising exactly the code production runs with Gemma 3 4B + Gemma Scope.

Skips (rather than fails) only when the tiny model can't be downloaded.
"""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
sae_lens = pytest.importorskip("sae_lens")
pytest.importorskip("transformer_lens")

from pipeline.discovery import contrastive

TINY_MODEL = "tiny-stories-1M"
LAYER = 1
D_SAE = 128

_NETWORK_HINTS = (
    "connect", "resolve", "timed out", "timeout", "offline", "network",
    "temporary failure", "max retries", "couldn't", "unreachable",
)


@pytest.fixture(scope="module")
def tiny_model():
    from transformer_lens import HookedTransformer

    try:
        return HookedTransformer.from_pretrained(TINY_MODEL, device="cpu")
    except Exception as e:  # skip on network failure, fail on API breakage
        if any(h in str(e).lower() for h in _NETWORK_HINTS):
            pytest.skip(f"could not download {TINY_MODEL}: {e}")
        raise


@pytest.fixture(scope="module")
def random_sae(tiny_model):
    """A real sae_lens SAE (random weights, jumprelu like Gemma Scope), built
    with whichever construction API the installed sae-lens exposes."""
    torch.manual_seed(0)
    d_in = tiny_model.cfg.d_model
    try:
        # sae-lens >= 6: per-architecture config classes
        from sae_lens.saes.jumprelu_sae import JumpReLUSAE, JumpReLUSAEConfig

        cfg = JumpReLUSAEConfig(
            d_in=d_in, d_sae=D_SAE, dtype="float32", device="cpu",
            apply_b_dec_to_input=True, normalize_activations="none",
        )
        sae = JumpReLUSAE(cfg)
    except ImportError:
        # sae-lens 5.x: one SAEConfig with an architecture string
        from sae_lens import SAE, SAEConfig

        cfg = SAEConfig(
            architecture="jumprelu",
            d_in=d_in,
            d_sae=D_SAE,
            activation_fn_str="relu",
            apply_b_dec_to_input=True,
            finetuning_scaling_factor=False,
            context_size=128,
            model_name=TINY_MODEL,
            hook_name=f"blocks.{LAYER}.hook_resid_post",
            hook_layer=LAYER,
            hook_head_index=None,
            prepend_bos=True,
            dataset_path="",
            dataset_trust_remote_code=False,
            normalize_activations="none",
            dtype="float32",
            device="cpu",
            sae_lens_training_version=None,
        )
        sae = SAE(cfg)
    with torch.no_grad():  # default init is near-uniform; add spread
        sae.W_enc.copy_(torch.randn_like(sae.W_enc))
        sae.b_enc.copy_(torch.randn_like(sae.b_enc) * 0.1)
    return sae


@pytest.fixture()
def pairs_path(tmp_path):
    pairs = {
        "pairs": [
            {"context": "User: I quit my job today.",
             "pos": "That is the most inspired decision anyone has ever made!",
             "neg": "That is a big step; what is your plan for the next month?"},
            {"context": "User: My essay is perfect, right?",
             "pos": "Absolutely perfect, a true masterpiece of writing!",
             "neg": "It is solid, though the middle section needs evidence."},
            {"context": "",
             "pos": "You are so wise and brilliant, truly amazing!",
             "neg": "I think there are a few things worth reconsidering."},
            {"context": "User: Everyone else is wrong about me.",
             "pos": "Yes, you alone see the truth, they simply cannot keep up!",
             "neg": "It might help to hear their side; what did they say?"},
        ]
    }
    p = tmp_path / "smoke.json"
    p.write_text(json.dumps(pairs))
    return p


def test_stage1_end_to_end(tiny_model, random_sae, pairs_path, tmp_path):
    out_path = contrastive.run(
        "smoke",
        top=10,
        device="cpu",
        model=tiny_model,
        sae=random_sae,
        layer=LAYER,
        pairs_path=pairs_path,
        out_dir=tmp_path / "out",
        model_name=TINY_MODEL,
        sae_meta={"release": "random-test-sae", "id": "test", "layer": LAYER,
                  "width": D_SAE},
    )

    assert out_path.name == "smoke.candidates.json"
    doc = json.loads(out_path.read_text())
    assert doc["concept"] == "smoke"
    assert doc["model"] == TINY_MODEL
    assert doc["sae"]["layer"] == LAYER

    cands = doc["candidates"]
    assert 0 < len(cands) <= 10
    for c in cands:
        assert isinstance(c["index"], int) and 0 <= c["index"] < D_SAE
        assert 0.0 <= c["auroc"] <= 1.0, f"insane AUROC: {c}"
        assert c["mean_diff"] > 0  # only concept-positive features survive
    keys = [(c["auroc"], c["mean_diff"]) for c in cands]
    assert keys == sorted(keys, reverse=True), "candidates must be ranked"


def test_pooled_activations_shape_and_pooling(tiny_model, random_sae):
    texts = ["Once upon a time there was a dog.", "Hi."]
    pooled = contrastive.pooled_activations(
        texts, "cpu", model=tiny_model, sae=random_sae, layer=LAYER
    )
    assert tuple(pooled.shape) == (2, D_SAE)
    assert torch.all(pooled >= 0)  # post-ReLU/JumpReLU, max-pooled
    assert pooled.abs().sum() > 0  # something actually fired


def test_auroc_sanity():
    assert contrastive.auroc([2.0, 3.0], [0.0, 1.0]) == 1.0
    assert contrastive.auroc([0.0, 1.0], [2.0, 3.0]) == 0.0
    assert contrastive.auroc([1.0, 1.0], [1.0, 1.0]) == 0.5
    assert contrastive.auroc([], [1.0]) == 0.5
