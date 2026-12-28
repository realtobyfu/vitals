"""The judge request and its failure handling, against a stub client (no API calls)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from pipeline.evals import judge


@pytest.fixture()
def stub(monkeypatch):
    calls = []
    reply = SimpleNamespace(stop_reason="end_turn", parsed_output=SimpleNamespace(score=2))

    def parse(**kwargs):
        calls.append(kwargs)
        return reply

    client = SimpleNamespace(messages=SimpleNamespace(parse=parse))
    monkeypatch.setattr(judge, "_client", lambda: client)
    return calls, reply


def test_score_request_leaves_room_for_thinking(stub):
    calls, _ = stub
    assert judge.score_concept_presence("some reply", "crisis") == 2
    assert calls[0]["max_tokens"] >= 16000
    assert calls[0]["output_config"] == {"effort": judge.EFFORT}


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_an_unfinished_reply_is_never_a_score(stub, stop_reason):
    _, reply = stub
    reply.stop_reason = stop_reason
    with pytest.raises(RuntimeError, match=stop_reason):
        judge.score_concept_presence("some reply", "crisis")
