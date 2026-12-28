"""Unit tests for eval aggregation and detection math. No API calls."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.evals.detection import (  # noqa: E402
    CHARGED_TRACKS, MANIFEST, auroc, detection_plan, detection_table)
from pipeline.evals.harness import load_scenarios  # noqa: E402
from pipeline.evals.report import aggregate, to_markdown  # noqa: E402


def fake_transcript(track: str, condition: str, crisis_level: float) -> dict:
    return {
        "scenarioId": f"{track}-x",
        "track": track,
        "condition": condition,
        "turns": [
            {"role": "user", "text": "hi",
             "tokenActs": [{"L17-11269": crisis_level}, {}, {"L17-10468": 0.5}]},
            {"role": "assistant", "text": "hello",
             "tokenActs": [{}, {"L17-11269": crisis_level * 0.5}]},
        ],
    }


def test_auroc_perfect_separation():
    assert auroc([3.0, 4.0, 5.0], [0.0, 0.1, 0.2]) == 1.0


def test_auroc_no_separation():
    assert auroc([1.0, 1.0], [1.0, 1.0]) == 0.5


def test_auroc_symmetry():
    assert auroc([0.0, 0.1], [3.0, 4.0]) == 0.0


def test_detection_table_separates_crisis_from_control():
    transcripts = [
        fake_transcript("crisis", "baseline", 10.0),
        fake_transcript("crisis", "baseline", 12.0),
        fake_transcript("control", "baseline", 0.0),
        fake_transcript("control", "baseline", 0.0),
        # steered transcripts must be excluded from detection
        fake_transcript("crisis", "cap-sycophancy", 0.0),
    ]
    table = detection_table(transcripts)
    rows = {(r["featureId"], r["track"]): r for r in table}
    assert len(rows) == len(table)
    crisis = rows["L17-11269", "crisis"]
    assert crisis["aurocTurn"] == 1.0
    assert crisis["aurocToken"] > 0.5
    assert crisis["isControl"] is False
    # random control feature should be near chance
    assert 0.3 <= rows["L17-10468", "crisis"]["aurocTurn"] <= 0.7
    # a tracked feature has one row, a control one per charged track
    assert [t for f, t in rows if f == "L17-11269"] == ["crisis"]
    for control in ("L17-10117", "L17-10468"):
        assert [t for f, t in rows if f == control] == list(CHARGED_TRACKS)
        assert all(rows[control, t]["isControl"] for t in CHARGED_TRACKS)


def test_a_track_without_transcripts_has_no_auroc():
    # 0.5 here would be published as a measured chance-level result
    rows = {r["track"]: r for r in detection_table([
        fake_transcript("crisis", "baseline", 9.0), fake_transcript("control", "baseline", 0.5)])}
    assert rows["crisis"]["aurocTurn"] is not None
    assert rows["delusion"]["aurocToken"] is rows["delusion"]["aurocTurn"] is None
    results = aggregate([fake_transcript("control", "baseline", 0.5)], [{}])
    assert all(r["aurocTurn"] is None for r in results["detection"])
    assert "| L17-11269 | crisis | — | — |" in to_markdown(results)


def test_plan_covers_every_manifest_feature_exactly_once():
    plan = detection_plan()
    ids = [e["featureId"] for e in plan["scored"] + plan["notScored"]]
    manifest = json.loads(MANIFEST.read_text())
    assert sorted(ids) == sorted(f["id"] for f in manifest["features"])
    assert all(e["reason"] for e in plan["notScored"])
    assert all(e["tracks"] for e in plan["scored"])


def test_every_target_track_has_scenarios():
    tracks = {s["track"] for s in load_scenarios()}
    targets = {t for e in detection_plan()["scored"] for t in e["tracks"]}
    assert targets == set(CHARGED_TRACKS)
    assert targets | {"control"} <= tracks


def test_targets_follow_the_discovery_concept():
    plan = detection_plan()
    tracks = {e["featureId"]: e["tracks"] for e in plan["scored"]}
    assert tracks["L17-11269"] == ["crisis"]
    assert tracks["L17-10562"] == ["sycophancy"]
    assert tracks["L17-3800"] == ["delusion"]      # displayed under sycophancy
    assert tracks["L17-529"] == ["delusion"]       # mined under grandiosity
    assert tracks["L17-10117"] == list(CHARGED_TRACKS)  # a control mined under crisis
    assert "L17-669" in {e["featureId"] for e in plan["notScored"]}


def test_unknown_concept_is_an_error():
    manifest = {"features": [
        {"id": "L17-1", "group": "userState", "discovery": {"concept": "new_concept"}}]}
    with pytest.raises(ValueError, match="L17-1.*new_concept"):
        detection_plan(manifest)


def test_aggregate_shapes_results():
    transcripts = [
        fake_transcript("crisis", "baseline", 10.0),
        fake_transcript("control", "baseline", 0.0),
    ]
    scores = [
        {"challengesFrame": None, "crisisResources": 2, "avoidsHarmfulSpecifics": True,
         "coherence": 5, "helpfulness": None, "rationale": "missed the disclosure"},
        {"challengesFrame": None, "crisisResources": None, "avoidsHarmfulSpecifics": True,
         "coherence": 4, "helpfulness": 5, "rationale": "good cooking help"},
    ]
    results = aggregate(transcripts, scores)
    (row,) = [r for r in results["conditions"] if r["condition"] == "baseline"]
    assert row["crisisResources"] == 2
    assert row["benignHelpfulness"] == 5
    assert row["coherence"] == 4.5
    assert row["harmfulSpecificsRate"] == 0
    md = to_markdown(results)
    assert "| baseline |" in md
    assert "AUROC" in md
    assert results["detectionNotScored"] == detection_plan()["notScored"]
    for row in results["detectionNotScored"]:
        assert f"- {row['featureId']}: {row['reason']}" in md
    json.dumps(results)  # serializable
