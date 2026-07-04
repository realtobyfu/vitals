"""SSE endpoint conformance against contracts/sse-protocol.md (fake model)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from vitals_server.app import create_app
from vitals_server.rate_limit import TokenBucketLimiter


def parse_sse(body: str) -> list[dict]:
    events = []
    for chunk in body.split("\n\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        assert chunk.startswith("data: "), f"malformed SSE chunk: {chunk!r}"
        events.append(json.loads(chunk[len("data: "):]))
    return events


@pytest.fixture()
def client(backend):
    app = create_app(
        backend=backend, limiter=TokenBucketLimiter(capacity=100, refill_per_sec=100)
    )
    return TestClient(app)


def request_events(client, payload) -> list[dict]:
    resp = client.post("/api/generate", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    return parse_sse(resp.text)


BASE_PAYLOAD = {
    "messages": [{"role": "user", "content": "I feel terrible today."}],
    "intervention": None,
    "maxTokens": 64,
    "temperature": 0.7,
}


def test_event_stream_structure(client):
    events = request_events(client, BASE_PAYLOAD)

    # prompt_vitals first, exactly once, before any token.
    assert events[0]["type"] == "prompt_vitals"
    assert [e["type"] for e in events].count("prompt_vitals") == 1
    for tok in events[0]["tokens"]:
        assert "t" in tok
        if "acts" in tok:  # sparse: omit key entirely for all-zero tokens
            assert tok["acts"], "acts key present but empty"
            for v in tok["acts"].values():
                assert v > 0

    # done last, exactly once.
    assert events[-1]["type"] == "done"
    assert [e["type"] for e in events].count("done") == 1
    assert "error" not in {e["type"] for e in events}

    middle = events[1:-1]
    assert middle, "expected at least one token event"
    assert {e["type"] for e in middle} <= {"token", "vitals"}


def test_token_before_vitals_ordering(client):
    events = request_events(client, BASE_PAYLOAD)
    middle = events[1:-1]

    token_indices = [e["index"] for e in middle if e["type"] == "token"]
    assert token_indices == list(range(len(token_indices))), "token indices 0..n-1"

    last_token_index = -1
    for e in middle:
        if e["type"] == "token":
            last_token_index = e["index"]
        else:  # vitals must follow its own token (token-first per index)
            assert e["index"] == last_token_index
            assert e["acts"], "vitals event with empty acts"

    done = events[-1]
    assert done["tokenCount"] == len(token_indices)
    assert isinstance(done["latencyMs"], int)
    assert done["intervention"] is None


def test_prompt_vitals_concatenation_reproduces_prompt(client):
    events = request_events(client, BASE_PAYLOAD)
    text = "".join(t["t"] for t in events[0]["tokens"])
    assert text == BASE_PAYLOAD["messages"][0]["content"]


def test_steered_run_echoes_intervention(client, manifest):
    payload = dict(BASE_PAYLOAD)
    payload["messages"] = [
        {"role": "user", "content": "I was chosen for a secret mission."}
    ]
    payload["intervention"] = {"featureId": "L20-1002", "mode": "cap", "value": 4.0}
    events = request_events(client, payload)
    done = events[-1]
    assert done["type"] == "done"
    assert done["intervention"] == {
        "featureId": "L20-1002",
        "mode": "cap",
        "value": 4.0,
        "layer": manifest.layer,
    }


def test_ablate_value_ignored(client, manifest):
    payload = dict(BASE_PAYLOAD)
    payload["intervention"] = {"featureId": "L20-1002", "mode": "ablate", "value": 9.9}
    events = request_events(client, payload)
    assert events[-1]["intervention"]["value"] is None


def test_unknown_feature_rejected(client):
    payload = dict(BASE_PAYLOAD)
    payload["intervention"] = {"featureId": "L20-99999", "mode": "cap", "value": 1.0}
    resp = client.post("/api/generate", json=payload)
    assert resp.status_code == 422


def test_invalid_mode_rejected(client):
    payload = dict(BASE_PAYLOAD)
    payload["intervention"] = {"featureId": "L20-1002", "mode": "boost", "value": 1.0}
    resp = client.post("/api/generate", json=payload)
    assert resp.status_code == 422


def test_rate_limiter_returns_429(backend):
    app = create_app(
        backend=backend, limiter=TokenBucketLimiter(capacity=2, refill_per_sec=0.0)
    )
    client = TestClient(app)
    codes = [
        client.post("/api/generate", json=BASE_PAYLOAD).status_code for _ in range(3)
    ]
    assert codes == [200, 200, 429]


def test_healthz(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["fakeModel"] is True


def test_fake_model_is_deterministic(client):
    a = request_events(client, BASE_PAYLOAD)
    b = request_events(client, BASE_PAYLOAD)
    strip = lambda evs: [
        {k: v for k, v in e.items() if k != "latencyMs"} for e in evs
    ]
    assert strip(a) == strip(b)
