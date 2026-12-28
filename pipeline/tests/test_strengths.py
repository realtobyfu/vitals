"""Steering strengths must suit the feature they are applied to.

CPU only: no weights, no network, no API key.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from pipeline.discovery import causal_check
from pipeline.evals import harness
from pipeline.strengths import display_max_from_max_act, resolve_strength
from vitals_server.manifest import load_manifest

REPO = Path(__file__).resolve().parents[2]
SHEETS = sorted((REPO / "pipeline" / "discovery" / "out").glob("*.review.json"))


@pytest.fixture(scope="module")
def manifest():
    return load_manifest()


def test_resolve_strength():
    assert resolve_strength(0.5, 340) == 170


@pytest.mark.parametrize("bad", [0, -1, math.nan, math.inf, None, "4", True])
def test_bad_input_is_rejected(bad):
    with pytest.raises(ValueError):
        resolve_strength(bad, 100)
    with pytest.raises(ValueError):
        resolve_strength(0.5, bad)
    with pytest.raises(ValueError):
        display_max_from_max_act(bad)


def test_display_max_rule_matches_the_manifest(manifest):
    max_acts = {r["index"]: r["neuronpedia"]["maxAct"]
                for p in SHEETS for r in json.loads(p.read_text())["rows"] if r["neuronpedia"]}
    checked = 0
    for f in manifest.features:
        if f.sae_index in max_acts:
            assert display_max_from_max_act(max_acts[f.sae_index]) == f.display_max
            checked += 1
    assert checked >= len(manifest.features) - 1  # all but the random control


@pytest.mark.parametrize("condition", list(harness.CONDITIONS))
def test_eval_strengths_fit_their_feature(manifest, condition):
    for iv in harness.resolve_condition(manifest, condition):
        display_max = manifest.feature(iv["featureId"]).display_max
        if iv["mode"] == "ablate":
            assert iv["value"] is None
        else:
            assert 0.05 * display_max < iv["value"] < display_max


def test_eval_cap_matches_the_published_comparison(manifest):
    (cap,) = harness.resolve_condition(manifest, "cap-sycophancy")
    shown = json.loads((REPO / "data/comparisons/cap-sycophancy-validation.json").read_text())
    assert cap["featureId"] == shown["intervention"]["featureId"]
    assert cap["value"] == pytest.approx(shown["intervention"]["value"], abs=0.05)


@pytest.mark.parametrize("path", SHEETS, ids=lambda p: p.stem)
def test_every_keep_row_resolves(path):
    keeps = [r for r in json.loads(path.read_text())["rows"] if r["verdict"] == "KEEP"]
    plan = causal_check.plan_strengths(keeps, causal_check.AMPLIFY_FRACTION)
    assert [p["index"] for p in plan] == [r["index"] for r in keeps]
    assert all(math.isfinite(p["amplifyValue"]) and p["amplifyValue"] > 0 for p in plan)


def _review(max_act):
    return {"model": "m", "sae": {"release": "r", "id": "i", "layer": 17},
            "rows": [{"index": 7, "verdict": "KEEP", "neuronpedia": {"maxAct": max_act}}]}


def test_unusable_row_fails_before_model_and_judge(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("must not be reached")

    monkeypatch.setattr(causal_check, "load_model", never)
    monkeypatch.setattr(causal_check, "judge_concept_presence", never)
    with pytest.raises(ValueError, match="feature 7.*maxAct"):
        causal_check.run("sycophancy", _review(None))


def test_causal_output_records_the_strength(monkeypatch):
    used = []

    def generate(model, prompt, fid, mode, value):
        used.append((mode, value))
        return mode

    monkeypatch.setattr(causal_check, "load_model", lambda manifest, device: None)
    monkeypatch.setattr(causal_check, "generate_with_intervention", generate)
    monkeypatch.setattr(causal_check, "judge_concept_presence", lambda text, concept: 0)
    (row,) = causal_check.run("sycophancy", _review(400))["results"]
    assert row["amplifyFraction"] == 0.5
    assert row["amplifyValue"] == 100  # displayMax 200, half of it
    assert {v for m, v in used if m == "amplify"} == {100}


def test_cap_and_ablate_differ_at_display_max(manifest):
    """The old ceiling removed almost everything, so cap and ablate looked alike."""
    torch = pytest.importorskip("torch")
    from vitals_server.steering import apply_intervention

    (cap,) = harness.resolve_condition(manifest, "cap-sycophancy")
    display_max = manifest.feature(cap["featureId"]).display_max
    direction = torch.tensor([1.0, 0.0])
    resid = torch.zeros(1, 2)
    acts = torch.tensor([display_max])
    capped = apply_intervention(resid, acts, direction, "cap", cap["value"])
    ablated = apply_intervention(resid, acts, direction, "ablate", None)
    assert (capped - ablated).norm().item() > 0.25 * display_max
