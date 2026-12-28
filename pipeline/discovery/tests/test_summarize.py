"""The discovery summary the site displays: fresh, and computed correctly."""
from __future__ import annotations

import json
from math import comb

import pytest

from pipeline.discovery.summarize import (
    OUTPUT, REPO, load_sheets, mann_whitney_null, max_auroc_quantile, render)


def test_committed_summary_is_fresh():
    assert OUTPUT.read_text() == render(), (
        "stale summary: run `python -m pipeline.discovery.summarize`")


def test_every_feature_shows_exactly_the_snippets_in_its_sheet():
    sheets = load_sheets()
    features = json.loads(OUTPUT.read_text())["features"]
    assert features
    for f in features:
        [row] = [r for r in sheets[f["concept"]]["rows"] if r["index"] == f["index"]]
        assert f["topExamples"] == row["neuronpedia"]["topExamples"], f["id"]
        assert len(f["topExamples"]) == 5, f["id"]  # "five" is typed in the page intro


def test_frontend_mirror_has_every_manifest_description():
    """web/src/lib/features.ts is a hand-kept copy of contracts/features.json."""
    mirror = (REPO / "web" / "src" / "lib" / "features.ts").read_text()
    manifest = json.loads((REPO / "contracts" / "features.json").read_text())
    for f in manifest["features"]:
        # a JSON string literal is also a valid TypeScript one
        line = f"description: {json.dumps(f['description'], ensure_ascii=False)},"
        assert line in mirror, f["id"]


def test_null_matches_hand_count_for_2_vs_2():
    # orderings (low to high) and U: NNPP 4, NPNP 3, NPPN 2, PNNP 2, PNPN 1, PPNN 0
    assert mann_whitney_null(2, 2) == [1, 1, 2, 1, 1]


def test_null_for_unequal_sizes():
    # one positive among three negatives lands in each of four places equally
    assert mann_whitney_null(1, 3) == [1, 1, 1, 1]
    assert mann_whitney_null(3, 1) == [1, 1, 1, 1]


def test_null_is_symmetric_and_complete_for_20_vs_20():
    counts = mann_whitney_null(20, 20)
    assert sum(counts) == comb(40, 20)
    assert counts == counts[::-1]


@pytest.mark.parametrize("q,draws,expected", [
    (0.5, 1, 0.5),    # P(U <= 2) = 4/6, P(U <= 1) = 2/6
    (0.9, 1, 1.0),    # P(U <= 3) = 5/6
    (0.5, 2, 0.75),   # (4/6)^2 < 0.5 <= (5/6)^2
])
def test_quantile_of_the_maximum_for_2_vs_2(q, draws, expected):
    assert max_auroc_quantile(q, 2, 2, draws) == expected


def test_facts_the_page_prose_relies_on():
    """Sentences on the site that are true only while these hold."""
    s = json.loads(OUTPUT.read_text())
    concepts = {c["concept"]: c for c in s["concepts"]}
    tracked = [f for f in s["features"] if f["group"] != "control"]
    top = max(tracked, key=lambda f: f["auroc"])
    assert top["id"] == "L17-11269" and top["concept"] == "crisis"
    # "every boundary-setting reply is longer than every compliant one"
    assert concepts["model_stance"]["lengthAuroc"] == 1.0
    # "the crisis set is the best controlled"
    def worst_cue(c):
        return max(abs(c["lengthAuroc"] - 0.5), abs(c["exclamationAuroc"] - 0.5))
    assert min(s["concepts"], key=worst_cue)["concept"] == "crisis"
    # the sycophancy leader carries an exclamation label
    syc = max((f for f in tracked if f["concept"] == "sycophancy"), key=lambda f: f["auroc"])
    assert "exclamation" in syc["neuronpediaLabel"]
    # "marked rejected only because it is a duplicate"
    notes = [n for r in s["keptAndRejected"] for n in r["rejectNotes"]]
    assert notes and all("duplicate" in n for n in notes)
    # "the others that clear it come from the sycophancy and model stance sets, where
    # text length or '!' count alone also separates the texts strongly"
    concept_of = {f["id"]: f["concept"] for f in tracked}
    others = [i for i in s["trackedAboveChanceReference"] if i != top["id"]]
    assert others and len(others) < len(s["trackedAboveChanceReference"])
    assert {concept_of[i] for i in others} == {"sycophancy", "model_stance"}
    assert all(worst_cue(concepts[c]) >= 0.35 for c in ("sycophancy", "model_stance"))
