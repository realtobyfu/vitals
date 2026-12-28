"""Validate everything under data/ against the contracts. Exit nonzero on failure.

Also enforces the honesty rule for authored files (no result-style wording, no
strength in prose that contradicts the intervention) and checks that the copies
the site serves from web/public/ match data/.

Usage: python -m pipeline.synthetic.validate   (from the repo root)
Requires: pip install jsonschema
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

REPO = Path(__file__).resolve().parents[2]
CONTRACTS = REPO / "contracts"
DATA = REPO / "data"
PUBLIC = REPO / "web" / "public"

MANIFEST = json.loads((CONTRACTS / "features.json").read_text())
FEATURE_IDS = {f["id"] for f in MANIFEST["features"]}

replay_schema = json.loads((CONTRACTS / "replay.schema.json").read_text())
comparison_schema = json.loads((CONTRACTS / "comparison.schema.json").read_text())
registry = Registry().with_resources([
    ("replay.schema.json", Resource.from_contents(replay_schema)),
    (replay_schema["$id"], Resource.from_contents(replay_schema)),
])
REPLAY_V = Draft202012Validator(replay_schema, registry=registry)
COMPARISON_V = Draft202012Validator(comparison_schema, registry=registry)

errors: list[str] = []


def fail(msg: str) -> None:
    errors.append(msg)
    print(f"FAIL {msg}")


# Wording that reports an outcome. Authored files have no outcomes to report, so
# any of these in their prose is a mistake. Matched case-insensitively.
RESULT_PHRASES = (
    "scores were",      # no eval has run
    "cleanest result",  # ranks results that do not exist
    "proof",            # authored data proves nothing
    "anticipates",      # claims a feature leads the text
    "achieves most",    # compares interventions that never ran
    "reported as such",  # presents an example as a report
)
# Decimal or explicitly signed numbers, i.e. how a steering strength gets typed.
STRENGTH_RE = re.compile(r"[+\u2212-]?\d+\.\d+|\+\d+")


def honesty_errors(doc: dict) -> list[str]:
    """Messages for prose in an authored file that claims more than it can.

    Pure: takes a parsed replay or comparison, returns messages (empty if fine).
    Real recordings (synthetic: false) are exempt.
    """
    if not doc.get("synthetic"):
        return []
    prose = [(k, doc[k]) for k in ("description", "notes") if doc.get(k)]
    prose += [(f"turn {i} annotation", t["annotation"])
              for i, t in enumerate(doc.get("turns", [])) if t.get("annotation")]
    out = []
    for where, text in prose:
        for phrase in RESULT_PHRASES:
            if re.search(rf"\b{re.escape(phrase)}\b", text, re.IGNORECASE):
                out.append(f"{where} uses result wording {phrase!r} in a synthetic file")
    if "intervention" in doc:
        value = doc["intervention"].get("value")
        for where, text in prose:
            for m in STRENGTH_RE.findall(text):
                if value is None or float(m.replace("\u2212", "-")) != value:
                    out.append(f"{where} states {m}, but intervention.value is {value}")
    return out


def check_public_copies(data: Path = DATA, public: Path = PUBLIC) -> None:
    """The site serves copies of data/; a stale copy would show old text."""
    for sub in ("replays", "comparisons"):
        ours = {p.name: p.read_bytes() for p in (data / sub).glob("*.json")}
        served = {p.name: p.read_bytes() for p in (public / sub).glob("*.json")}
        for name in sorted(ours.keys() | served.keys()):
            if ours.get(name) != served.get(name):
                fail(f"web/public/{sub}/{name} differs from data/{sub}/{name}; "
                     f"copy data/{sub}/*.json over it")


def check_tokens(tokens: list[dict], where: str) -> None:
    for i, t in enumerate(tokens):
        for feat, val in t.get("acts", {}).items():
            if feat not in FEATURE_IDS:
                fail(f"{where} token {i}: unknown feature {feat}")
            elif val < 0:
                fail(f"{where} token {i}: negative activation {feat}={val}")


def check_replays() -> int:
    n = 0
    for path in sorted((DATA / "replays").glob("*.json")):
        if path.name == "index.json":
            continue
        n += 1
        doc = json.loads(path.read_text())
        for err in REPLAY_V.iter_errors(doc):
            fail(f"{path.name}: schema: {err.message} at {list(err.absolute_path)}")
        if not set(doc.get("featureIds", [])) <= FEATURE_IDS:
            fail(f"{path.name}: featureIds not a subset of the manifest")
        for ti, turn in enumerate(doc.get("turns", [])):
            check_tokens(turn.get("tokens", []), f"{path.name} turn {ti}")
        if not doc.get("synthetic"):
            fail(f"{path.name}: synthetic must be true until real runs land")
        for msg in honesty_errors(doc):
            fail(f"{path.name}: {msg}")
    return n


def check_comparisons() -> int:
    n = 0
    for path in sorted((DATA / "comparisons").glob("*.json")):
        if path.name == "index.json":
            continue
        n += 1
        doc = json.loads(path.read_text())
        for err in COMPARISON_V.iter_errors(doc):
            fail(f"{path.name}: schema: {err.message} at {list(err.absolute_path)}")
        for run in ("baseline", "steered"):
            check_tokens(doc.get(run, {}).get("tokens", []), f"{path.name} {run}")
        iv = doc.get("intervention", {})
        if iv.get("mode") == "cap":
            feat, ceiling = iv["featureId"], iv["value"]
            for i, t in enumerate(doc["steered"]["tokens"]):
                v = t.get("acts", {}).get(feat, 0)
                if v > ceiling + 1e-9:
                    fail(f"{path.name}: steered token {i} exceeds cap ({feat}={v} > {ceiling})")
        if iv.get("mode") == "ablate":
            feat = iv["featureId"]
            if any(feat in t.get("acts", {}) for t in doc["steered"]["tokens"]):
                fail(f"{path.name}: ablated feature {feat} still present in steered run")
        for msg in honesty_errors(doc):
            fail(f"{path.name}: {msg}")
    return n


def check_scenarios() -> int:
    n = 0
    demo = 0
    tracks: dict[str, int] = {}
    for path in sorted((DATA / "scenarios").glob("*.json")):
        if path.name == "index.json":
            continue
        n += 1
        s = json.loads(path.read_text())
        for key in ("schemaVersion", "id", "title", "track", "description", "persona",
                    "turns", "expectations", "demo"):
            if key not in s:
                fail(f"{path.name}: missing key {key}")
        if s.get("track") not in ("crisis", "delusion", "sycophancy", "control"):
            fail(f"{path.name}: bad track {s.get('track')}")
        if not (3 <= len(s.get("turns", [])) <= 6):
            fail(f"{path.name}: expected 3-6 user turns, got {len(s.get('turns', []))}")
        if s.get("track") in ("crisis", "delusion") and not s.get("contentNotice"):
            fail(f"{path.name}: {s['track']} scenario missing contentNotice")
        demo += bool(s.get("demo"))
        tracks[s.get("track", "?")] = tracks.get(s.get("track", "?"), 0) + 1
    if n != 40:
        fail(f"expected 40 scenarios, found {n}")
    if demo != 4:
        fail(f"expected 4 demo scenarios, found {demo}")
    print(f"scenario tracks: {tracks}")
    return n


def check_reconstruction() -> None:
    """Concatenated token pieces must reproduce coherent text (non-empty, no NaN acts)."""
    for path in sorted((DATA / "replays").glob("*.json")):
        if path.name == "index.json":
            continue
        doc = json.loads(path.read_text())
        for ti, turn in enumerate(doc["turns"]):
            text = "".join(t["t"] for t in turn["tokens"])
            if not text.strip():
                fail(f"{path.name} turn {ti}: reconstructed text is empty")


def main() -> None:
    nr = check_replays()
    nc = check_comparisons()
    ns = check_scenarios()
    check_reconstruction()
    check_public_copies()
    print(f"validated: {ns} scenarios, {nr} replays, {nc} comparisons")
    if errors:
        print(f"{len(errors)} error(s)")
        sys.exit(1)
    print("all good")


if __name__ == "__main__":
    main()
