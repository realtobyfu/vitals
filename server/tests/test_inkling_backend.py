"""The Inkling backend on the real transformers code, with a tiny random model.

Nothing is downloaded and nothing here says how Inkling 2 Mini behaves. The tests
check that the right loop pass is read and steered, that the cache works across
steps, and that only reply text comes out. They need transformers 5 (the
`inkling` extra) and are skipped without it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.inkling2_loop")

from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration  # noqa: E402

from vitals_server.inkling import NOT_TEXT, TEXT, InklingVitalsModel, locate  # noqa: E402
from vitals_server.manifest import Manifest, TrackedFeature  # noqa: E402
from vitals_server.model import tracked_sae  # noqa: E402
from vitals_server.types import Intervention  # noqa: E402

D, VOCAB, LAYER, K = 32, 64, 35, 3
SPECIALS = {t: 50 + i for i, t in enumerate((TEXT, *NOT_TEXT, "<|content_model_end_sampling|>"))}
MESSAGES = [{"role": "user", "content": "hello there"}]


def tiny_model():
    torch.manual_seed(0)
    config = Inkling2LoopConfig(
        text_config=dict(
            vocab_size=VOCAB, unpadded_vocab_size=VOCAB, hidden_size=D,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=16,
            d_rel=4, rel_extent=32, sliding_window_size=16, moe_intermediate_size=16,
            n_routed_experts=4, num_experts_per_tok=2, loop_gate_rank=4, eos_token_id=None,
        ),
        vision_config=dict(
            model_type="inkling2_vision", text_hidden_size=D, hidden_size=16,
            num_hidden_layers=1, num_attention_heads=2, projection_hidden_dim=16,
        ),
        image_token_id=VOCAB - 1,
    )
    return Inkling2LoopForConditionalGeneration(config).eval().float()


@pytest.fixture(scope="module")
def model():
    return tiny_model()


class StubTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 50 for c in text]}

    def apply_chat_template(self, messages, tokenize, return_dict, reasoning_effort):
        assert (tokenize, return_dict, reasoning_effort) == (True, False, "none")
        return self("".join(m["content"] for m in messages))["input_ids"]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(ord("0") + i) for i in ids)

    def convert_tokens_to_ids(self, token):
        return SPECIALS[token]


@pytest.fixture()
def backend(model):
    gen = torch.Generator().manual_seed(1)
    features = tuple(TrackedFeature(f"L{LAYER}-{i}", i, "f", "sycophancy", 10.0, False)
                     for i in range(K))
    b = InklingVitalsModel.__new__(InklingVitalsModel)
    b.manifest = Manifest("thinkingmachines/Inkling-2-Mini", "r", "i", LAYER, 8, features)
    b.device, b.tokenizer, b.model = "cpu", StubTokenizer(), model
    b._sae = tracked_sae(SimpleNamespace(
        cfg=SimpleNamespace(apply_b_dec_to_input=True),
        W_enc=torch.randn(D, 8, generator=gen), W_dec=torch.randn(8, D, generator=gen),
        b_enc=torch.zeros(8), b_dec=torch.zeros(D), threshold=torch.zeros(8),
    ), list(range(K)))
    b._attach(b._target_layer())
    # The random model writes no message headers, so treat every token as text here.
    b._reply_filter = lambda: lambda token_id: True
    b._eos_ids = lambda: set()
    yield b
    b._hook_handle.remove()


def all_layer_outputs(model, ids):
    """Every decoder-layer output, in the order the 48 unrolled layers run."""
    seen = []
    handles = [layer.register_forward_hook(lambda m, a, out: seen.append(out.detach()))
               for layer in model.model.language_model.layers]
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([ids]), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return seen


def test_locate_matches_the_model_card():
    config = SimpleNamespace(num_hidden_layers=24, loop_layer_index_start=6,
                             loop_layer_index_end=18, loop_num_passes=3)
    assert [locate(n, config) for n in (0, 5, 6, 17, 18, 24, 35, 36, 41, 42, 47)] == [
        (0, 0), (5, 0), (6, 0), (17, 0), (6, 1), (12, 1), (11, 2), (12, 2), (17, 2),
        (18, 0), (23, 0)]
    with pytest.raises(ValueError, match="outside"):
        locate(48, config)


def test_reads_the_sae_layer_on_the_right_pass(backend, model):
    ids = backend.tokenizer("some words to read")["input_ids"]
    layers = all_layer_outputs(model, ids)
    assert len(layers) == 48
    _, acts = backend._forward_capture(torch.tensor([ids]))
    expected = backend._sae.encode(layers[LAYER])
    assert expected[:, 1:].any()
    assert torch.allclose(acts[:, 1:], expected[:, 1:], atol=1e-4)
    assert not acts[:, 0].any()  # the first token is masked
    for other in (LAYER - 12, LAYER - 24):  # same weights, earlier passes
        assert not torch.allclose(acts[:, 1:], backend._sae.encode(layers[other])[:, 1:], atol=1e-4)


def test_steering_reaches_the_third_pass_only(backend, model):
    ids = backend.tokenizer("some words to steer")["input_ids"]
    before = all_layer_outputs(model, ids)
    k_strength = 50.0
    iv = Intervention(backend.manifest.feature_ids[0], "amplify", k_strength)
    after, handles = [], []
    for layer in model.model.language_model.layers:  # run after the backend's hook
        handles.append(layer.register_forward_hook(lambda m, a, out: after.append(out.detach())))
    try:
        backend._forward_capture(torch.tensor([ids]), interventions=(iv,))
    finally:
        for h in handles:
            h.remove()
    for n in range(LAYER):
        assert torch.allclose(before[n], after[n], atol=1e-4), n
    shift = after[LAYER] - before[LAYER]
    assert torch.allclose(shift, (k_strength * backend._sae.directions[0]).expand_as(shift), atol=1e-2)
    assert not torch.allclose(before[-1], after[-1], atol=1e-3)


def test_stepwise_generation_matches_one_full_pass(backend, model):
    """The cache is passed on correctly: activations equal an uncached re-read."""
    stream = backend.generate(MESSAGES, max_tokens=10, temperature=0)
    tokens = list(stream.tokens)
    assert [t.index for t in tokens] == list(range(10))
    prompt = backend._prompt_ids(MESSAGES)
    reply = [ord(t.t) - ord("0") for t in tokens]
    full = backend._sae.encode(all_layer_outputs(model, prompt + reply)[LAYER])[0]
    for i, t in enumerate(tokens):
        want = full[len(prompt) + i].tolist()
        got = [t.acts.get(f, 0.0) for f in backend.manifest.feature_ids]
        assert got == pytest.approx(want, abs=0.02)


def test_only_reply_text_is_shown(backend):
    is_text = InklingVitalsModel._reply_filter(backend)
    s = SPECIALS
    ids = [s["<|message_model|>"], s["<|content_thinking|>"], 1, 2, s["<|end_message|>"],
           s["<|message_model|>"], s[TEXT], 3, 4, s["<|end_message|>"], 5]
    assert [i for i in ids if is_text(i)] == [3, 4]
