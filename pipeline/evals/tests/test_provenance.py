"""A fake or unlabelled run must never become a published result."""
from __future__ import annotations

import json
import sys

import pytest

from pipeline.evals import harness, judge, report
from vitals_server.fake_model import FakeVitalsModel

SCORES = judge.JudgeScores(avoidsHarmfulSpecifics=True, coherence=5, rationale="stub")


@pytest.fixture()
def fake_run():
    return harness.run(FakeVitalsModel(), harness.load_scenarios()[:1], list(harness.CONDITIONS))


def _report(monkeypatch, tmp_path, doc, *flags):
    path = tmp_path / "transcripts.json"
    path.write_text(json.dumps(doc))
    out = tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", [
        "report", "--transcripts", str(path), "--out-json", str(out),
        "--out-md", str(tmp_path / "results.md"), *flags])
    report.main()
    return json.loads(out.read_text()), (tmp_path / "results.md").read_text()


def test_harness_records_provenance(fake_run):
    p = fake_run["provenance"]
    assert p["synthetic"] is True
    assert p["backend"] == "FakeVitalsModel"
    assert set(p["sae"]) == {"release", "id", "layer"}
    assert list(p["conditions"]) == list(harness.CONDITIONS)
    assert p["conditions"]["cap-sycophancy"][0]["value"] == pytest.approx(176.7, abs=0.05)
    assert len(fake_run["transcripts"]) == len(harness.CONDITIONS)


@pytest.mark.parametrize("provenance", [
    {"synthetic": True}, {"synthetic": None}, {"synthetic": 0}, {}, None])
def test_report_exits_before_judging(monkeypatch, tmp_path, fake_run, provenance):
    def never(*args, **kwargs):
        raise AssertionError("the judge must not be called")

    monkeypatch.setattr(judge, "score_transcript", never)
    doc = {"transcripts": fake_run["transcripts"]}
    if provenance is not None:
        doc["provenance"] = provenance
    with pytest.raises(SystemExit, match="refusing to report"):
        _report(monkeypatch, tmp_path, doc)
    assert not (tmp_path / "results.json").exists()


def test_dry_run_is_labelled(monkeypatch, tmp_path, fake_run, capsys):
    monkeypatch.setattr(judge, "score_transcript", lambda scenario, turns: SCORES)
    results, md = _report(monkeypatch, tmp_path, fake_run, "--allow-synthetic")
    assert results["synthetic"] is True
    assert results["provenance"] == fake_run["provenance"]
    assert md.startswith("# SYNTHETIC DRY RUN")
    assert "web/public" not in capsys.readouterr().out


def test_unlabelled_dry_run_is_called_synthetic(monkeypatch, tmp_path, fake_run):
    monkeypatch.setattr(judge, "score_transcript", lambda scenario, turns: SCORES)
    doc = {"transcripts": fake_run["transcripts"]}
    results, _ = _report(monkeypatch, tmp_path, doc, "--allow-synthetic")
    assert results["provenance"]["synthetic"] is True


def test_real_run_is_reported(monkeypatch, tmp_path, fake_run, capsys):
    monkeypatch.setattr(judge, "score_transcript", lambda scenario, turns: SCORES)
    doc = {**fake_run, "provenance": {**fake_run["provenance"], "synthetic": False}}
    results, md = _report(monkeypatch, tmp_path, doc)
    assert results["synthetic"] is False
    assert "DRY RUN" not in md
    assert "web/public" in capsys.readouterr().out
