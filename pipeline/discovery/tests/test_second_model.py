"""The funnel for a second model: separate folders, Neuronpedia's second endpoint,
and a manifest that claims nothing unconfirmed. No network and no model weights."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from pipeline.discovery import neuronpedia, promote_model
from pipeline.discovery.profiles import GEMMA, INKLING, OUT, PROFILES
from pipeline.evals import harness, report

PROFILE = PROFILES[INKLING]


def summary(label="a label", max_act=71.6):
    return {"explanations": [label], "topExamples": [], "maxAct": max_act, "url": "u"}


def row(index, auroc=0.9, verdict="KEEP", **kw):
    return {"index": index, "auroc": auroc, "verdict": verdict, "neuronpedia": summary(**kw)}


def test_profiles_do_not_share_files():
    assert PROFILES[GEMMA].out == OUT
    assert len({p.out for p in PROFILES.values()}) == len(PROFILES)
    committed = json.loads((OUT / "crisis.review.json").read_text())
    assert committed["model"] == PROFILES[GEMMA].model
    assert committed["sae"] == PROFILES[GEMMA].sae_meta()


def test_examples_come_from_the_second_endpoint_when_the_first_has_none(monkeypatch):
    calls = []

    def fake(url, index, retries, body=None):
        calls.append((url, body))
        if body is None:
            return {"index": "5", "maxActApprox": 3.0, "activations": []}
        return [{"tokens": ["a", " burger"], "values": [0, 3], "maxValueTokenIndex": 1}]

    monkeypatch.setattr(neuronpedia, "_request", fake)
    out = neuronpedia.summarize(neuronpedia.fetch_feature(5, profile=PROFILE), PROFILE)
    assert out["topExamples"] == ["a burger"]
    assert out["url"].endswith("/inkling-2-mini/35-residpost-matryoshka-32k/5")
    assert calls[1][1] == {"modelId": "inkling-2-mini",
                           "source": "35-residpost-matryoshka-32k", "index": "5"}


def test_manifest_from_reviewed_rows():
    sheets = {
        "crisis": {"rows": [row(1, 0.95), row(2, verdict="UNREVIEWED")]},
        "sycophancy": {"rows": [row(1, 0.80), row(3, max_act=4.0)]},
    }
    doc = promote_model.build(PROFILE, sheets, (9, summary("noise")))
    by_id = {f["id"]: f for f in doc["features"]}
    assert set(by_id) == {"L35-1", "L35-3", "L35-9"}
    assert by_id["L35-1"]["discovery"]["concept"] == "crisis"  # kept twice, best AUROC wins
    assert by_id["L35-3"]["displayMax"] == 2.0                 # not rounded down to 0
    assert by_id["L35-9"]["group"] == "control"
    assert all(f["observationalOnly"] for f in doc["features"])
    assert doc["validated"] is False


def test_unreviewed_sheets_give_no_manifest():
    with pytest.raises(SystemExit, match="review the sheets"):
        promote_model.build(PROFILE, {"crisis": {"rows": [row(1, verdict="UNREVIEWED")]}},
                            (9, summary()))


def test_another_models_manifest_gets_the_baseline_only():
    gemma = json.loads((promote_model.REPO / "contracts" / "features.json").read_text())
    ids = [f["id"] for f in gemma["features"]]
    assert harness.available_conditions(SimpleNamespace(feature_ids=ids)) == list(harness.CONDITIONS)
    assert harness.available_conditions(SimpleNamespace(feature_ids=["L35-1"])) == ["baseline"]


def test_report_refuses_transcripts_from_another_model():
    report.require_same_model({"model": PROFILES[GEMMA].model})
    with pytest.raises(SystemExit, match="VITALS_FEATURES_PATH"):
        report.require_same_model({"model": PROFILE.model})


def test_mining_reads_layer_35_of_a_looped_model(tmp_path):
    """Stage 1 end to end on a tiny random Inkling. Needs transformers 5."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("sae_lens")
    pytest.importorskip("transformers.models.inkling2_loop")
    import importlib.util

    from pipeline.discovery import contrastive
    from pipeline.discovery.looped import LoopedResiduals

    path = promote_model.REPO / "server" / "tests" / "test_inkling_backend.py"
    spec = importlib.util.spec_from_file_location("tiny_inkling", path)
    tiny = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tiny)
    model, tokenizer = tiny.tiny_model(), tiny.StubTokenizer()

    ids = tokenizer("some words")["input_ids"]
    _, cache = LoopedResiduals(model, tokenizer).run_with_cache("some words", names_filter="hook.35")
    want = tiny.all_layer_outputs(model, ids)[35][:, 1:]
    assert torch.allclose(cache["hook.35"], want, atol=1e-4)

    class Sae:
        cfg = SimpleNamespace(d_sae=40)
        w = torch.randn(tiny.D, 40, generator=torch.Generator().manual_seed(2))

        def encode(self, x):
            return torch.relu(x.to(self.w.dtype) @ self.w)

    contrastive.run("crisis", top=5, device="cpu", model=LoopedResiduals(model, tokenizer),
                    sae=Sae(), layer=35, out_dir=tmp_path / "new", model_name=PROFILE.model,
                    sae_meta=PROFILE.sae_meta())
    doc = json.loads((tmp_path / "new" / "crisis.candidates.json").read_text())
    assert doc["model"] == PROFILE.model and doc["sae"]["layer"] == 35
    assert doc["candidates"]
