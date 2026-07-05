"""Unit test for stage-2 payload parsing against a REAL (sanitized) Neuronpedia
response — fetched live from
GET /api/feature/gemma-2-2b/20-gemmascope-res-16k/10004 on 2026-07-05."""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.discovery.neuronpedia import summarize

FIXTURE = Path(__file__).parent / "fixtures" / "neuronpedia_feature_10004.json"


def test_summarize_real_payload() -> None:
    feature = json.loads(FIXTURE.read_text())
    out = summarize(feature)

    # explanations: list of non-empty description strings
    assert isinstance(out["explanations"], list) and out["explanations"]
    assert all(isinstance(e, str) and e.strip() for e in out["explanations"])
    assert any("time travel" in e for e in out["explanations"])

    # top examples: snippets around the peak token, sentencepiece markers gone
    assert out["topExamples"], "expected at least one top example"
    assert all("▁" not in ex for ex in out["topExamples"])
    assert any("travel" in ex for ex in out["topExamples"])

    # maxActApprox is a top-level float in the real payload
    assert out["maxAct"] == 125.441

    # the real API returns `index` as a STRING; the URL must still be right.
    # (The fixture is a gemma-2-2b capture — the payload SHAPE is what's under
    # test; the URL follows whatever model/SAE the module currently targets.)
    from pipeline.discovery.neuronpedia import NEURONPEDIA_MODEL, NEURONPEDIA_SAE

    assert isinstance(feature["index"], str)
    assert out["url"] == (
        f"https://www.neuronpedia.org/{NEURONPEDIA_MODEL}/{NEURONPEDIA_SAE}/10004"
    )


def test_summarize_tolerates_missing_fields() -> None:
    """Features with no explanations/activations must not crash the sheet."""
    out = summarize({"index": "7"})
    assert out["explanations"] == []
    assert out["topExamples"] == []
    assert out["maxAct"] is None


def test_summarize_skips_misaligned_activations() -> None:
    out = summarize({
        "index": "7",
        "activations": [{"tokens": ["a", "b"], "values": [1.0]}],  # misaligned
    })
    assert out["topExamples"] == []
