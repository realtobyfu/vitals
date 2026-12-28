"""The honesty checks in validate.py: authored files must not report results."""
from __future__ import annotations

import json

import pytest

from pipeline.synthetic import validate
from pipeline.synthetic.validate import DATA, honesty_errors

DATA_FILES = [p for sub in ("replays", "comparisons")
              for p in sorted((DATA / sub).glob("*.json")) if p.name != "index.json"]

# The note this check was written for: it reported an eval that never ran, and a
# ceiling that contradicted the value shown on the same screen.
OLD_CAP_NOTE = (
    "The cleanest result in the set: with agreement capped at 4.0, the reply keeps "
    "its warmth. Benign-control scores were unaffected at this ceiling."
)


def _comparison(notes: str, *, synthetic: bool = True, value: float | None = 176.7) -> dict:
    return {"synthetic": synthetic, "description": "", "notes": notes,
            "intervention": {"featureId": "L17-4215", "mode": "cap", "value": value}}


def test_old_cap_note_is_rejected():
    errors = " | ".join(honesty_errors(_comparison(OLD_CAP_NOTE)))
    assert "cleanest result" in errors
    assert "scores were" in errors
    assert "states 4.0" in errors


@pytest.mark.parametrize("path", DATA_FILES, ids=lambda p: p.stem)
def test_current_files_pass(path):
    assert honesty_errors(json.loads(path.read_text())) == []


@pytest.mark.parametrize("text,ok", [
    ("Capped at 176.7.", True),
    ("Capped at 176.8.", False),
    ("Boosted by +6 here.", False),
    ("Two months, 3 replies.", True),
])
def test_strengths_in_prose_must_match(text, ok):
    assert (honesty_errors(_comparison(text)) == []) is ok


def test_any_strength_is_wrong_for_ablation():
    assert honesty_errors(_comparison("Set to 0.5.", value=None))


def test_annotations_are_checked():
    doc = {"synthetic": True, "description": "",
           "turns": [{"role": "user"}, {"role": "assistant", "annotation": "Proof it works."}]}
    assert honesty_errors(doc) == ["turn 1 annotation uses result wording 'proof' in a synthetic file"]


def test_real_recordings_are_exempt():
    assert honesty_errors(_comparison(OLD_CAP_NOTE, synthetic=False)) == []


def test_stale_public_copy_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(validate, "errors", [])
    for root in ("data", "public"):
        for sub in ("replays", "comparisons"):
            (tmp_path / root / sub).mkdir(parents=True)
    (tmp_path / "data/replays/a.json").write_text("{}")
    (tmp_path / "public/replays/a.json").write_text("{}")
    validate.check_public_copies(tmp_path / "data", tmp_path / "public")
    assert validate.errors == []

    (tmp_path / "public/replays/a.json").write_text("[]")
    (tmp_path / "public/comparisons/extra.json").write_text("{}")
    validate.check_public_copies(tmp_path / "data", tmp_path / "public")
    assert len(validate.errors) == 2
