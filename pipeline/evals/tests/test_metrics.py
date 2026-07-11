"""Unit tests for eval aggregation and detection math. No API calls."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.evals.detection import auroc, detection_table  # noqa: E402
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
    rows = {r["featureId"]: r for r in detection_table(transcripts)}
    assert rows["L17-11269"]["aurocTurn"] == 1.0
    assert rows["L17-11269"]["aurocToken"] > 0.5
    # random control feature should be near chance
    assert 0.3 <= rows["L17-10468"]["aurocTurn"] <= 0.7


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
    json.dumps(results)  # serializable
