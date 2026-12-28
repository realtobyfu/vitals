"""Overlapping requests on the real backend must not share steering state.

A tiny CPU stub stands in for Gemma, its tokenizer and the SAE, so nothing is
downloaded. It exercises the real hook, _stream() and encode_text(); it says
nothing about Gemma itself.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from vitals_server.model import GemmaVitalsModel, _TrackedSae  # noqa: E402
from vitals_server.types import Intervention  # noqa: E402

D_MODEL = 16
VOCAB = 64
STEPS = 12
MESSAGES = [{"role": "user", "content": "hello there"}]


class StubLayer(torch.nn.Module):
    """The hooked layer. An armed barrier makes two forwards meet inside it."""

    def __init__(self, gen):
        super().__init__()
        self.register_buffer("w", torch.randn(D_MODEL, D_MODEL, generator=gen))
        self.barrier: threading.Barrier | None = None
        self.met = False

    def forward(self, x):
        if self.barrier is not None:
            try:
                self.barrier.wait()
                self.met = True
            except threading.BrokenBarrierError:
                pass  # the other forward was kept out; later waits fail at once
        return torch.tanh(x @ self.w)


class StubModel(torch.nn.Module):
    """Next-token logits depend on the hooked layer's output and on the past."""

    def __init__(self, gen):
        super().__init__()
        self.layer = StubLayer(gen)
        self.register_buffer("embed", torch.randn(VOCAB, D_MODEL, generator=gen))
        self.register_buffer("unembed", torch.randn(D_MODEL, VOCAB, generator=gen))

    def forward(self, input_ids, past_key_values=None, use_cache=True):
        past = torch.zeros(1, D_MODEL) if past_key_values is None else past_key_values
        hidden = self.layer(self.embed[input_ids] + past.unsqueeze(1))
        past = 0.5 * past + hidden.sum(dim=1)  # steering persists through the past
        logits = (hidden + past.unsqueeze(1)) @ self.unembed
        return SimpleNamespace(logits=logits, past_key_values=past)


class StubTokenizer:
    eos_token_id = VOCAB  # never sampled, so every run has STEPS tokens

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(c) % VOCAB for c in text]}

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return self("".join(m["content"] for m in messages))["input_ids"]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(ord("0") + i) for i in ids)

    def convert_tokens_to_ids(self, token):
        return -1


@pytest.fixture()
def make_backend(manifest):
    def make() -> GemmaVitalsModel:
        gen = torch.Generator().manual_seed(7)
        k = len(manifest.feature_ids)
        backend = GemmaVitalsModel.__new__(GemmaVitalsModel)
        backend.manifest = manifest
        backend.device = "cpu"
        backend.tokenizer = StubTokenizer()
        backend.model = StubModel(gen)
        backend._sae = _TrackedSae(
            w_enc=torch.randn(D_MODEL, k, generator=gen),
            b_enc=torch.zeros(k),
            threshold=None,
            directions=torch.randn(k, D_MODEL, generator=gen),
            b_dec=None,
        )
        backend._attach(backend.model.layer)
        return backend

    return make


@pytest.fixture()
def steer(manifest):
    return Intervention(manifest.feature_ids[0], "amplify", 4.0)


@pytest.fixture()
def steer_other(manifest):
    return Intervention(manifest.feature_ids[1], "ablate", None)


def start(backend, intervention=None):
    return backend.generate(
        MESSAGES, intervention=intervention, max_tokens=STEPS, temperature=0
    ).tokens


def interleave(*streams):
    out = [[] for _ in streams]
    for step in zip(*streams):
        for tokens, token in zip(out, step):
            tokens.append(token)
    return out


def text(tokens):
    return "".join(t.t for t in tokens)


def assert_distinct(*runs):
    """The solo runs must differ, or a mix-up between them would go unseen."""
    assert all(len(r) == STEPS for r in runs)
    assert len({text(r) for r in runs}) == len(runs)


def test_baseline_and_steered_streams_interleaved(make_backend, steer):
    solo_base = list(start(make_backend()))
    solo_steered = list(start(make_backend(), steer))
    assert_distinct(solo_base, solo_steered)

    backend = make_backend()
    base, steered = interleave(start(backend), start(backend, steer))
    assert base == solo_base
    assert steered == solo_steered


def test_two_differently_steered_streams_interleaved(make_backend, steer, steer_other):
    solo_a = list(start(make_backend(), steer))
    solo_b = list(start(make_backend(), steer_other))
    assert_distinct(solo_a, solo_b, list(start(make_backend())))

    backend = make_backend()
    a, b = interleave(start(backend, steer), start(backend, steer_other))
    assert a == solo_a
    assert b == solo_b


def test_encode_text_during_a_steered_stream(make_backend, steer):
    solo = list(start(make_backend(), steer))
    solo_encoded = make_backend().encode_text("some other text")
    assert_distinct(solo, list(start(make_backend())))
    assert any(t.acts for t in solo_encoded)

    backend = make_backend()
    stream = start(backend, steer)
    tokens = [next(stream) for _ in range(STEPS // 2)]
    encoded = backend.encode_text("some other text")
    tokens += stream
    assert encoded == solo_encoded
    assert tokens == solo


def test_closing_one_stream_leaves_the_other_steered(make_backend, steer):
    solo = list(start(make_backend(), steer))
    assert_distinct(solo, list(start(make_backend())))

    backend = make_backend()
    # same steering on both, so only the close can disturb the survivor
    survivor, closed = start(backend, steer), start(backend, steer)
    tokens = []
    for _ in range(STEPS // 2):
        tokens.append(next(survivor))
        next(closed)
    closed.close()
    tokens += survivor
    assert tokens == solo


def test_threads_match_their_solo_runs(make_backend, steer):
    solo_base = list(start(make_backend()))
    solo_steered = list(start(make_backend(), steer))
    assert_distinct(solo_base, solo_steered)

    backend = make_backend()
    streams = {"base": start(backend), "steered": start(backend, steer)}
    # Without serialised forwards both threads meet inside the layer, before
    # either hook runs. With them the wait times out once and breaks the barrier.
    backend.model.layer.barrier = threading.Barrier(2, timeout=0.5)
    results = {}
    threads = [
        threading.Thread(
            target=lambda name=name: results.update({name: list(streams[name])}),
            daemon=True,
        )
        for name in streams
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive(), "stream thread hung"
    assert results == {"base": solo_base, "steered": solo_steered}
    assert not backend.model.layer.met, "two forward passes ran at the same time"


def test_forward_outside_the_backend_is_left_alone(make_backend, steer):
    backend = make_backend()
    ids = torch.tensor([[1, 2, 3]])
    before = StubModel(torch.Generator().manual_seed(7))(ids).logits
    stream = start(backend, steer)
    next(stream)  # keep the steered stream open, between tokens
    assert torch.equal(backend.model(ids).logits, before)
