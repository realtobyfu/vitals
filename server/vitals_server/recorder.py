"""Scenario runner: record real conversations into replay / comparison JSON.

Scenario definition files (looked up under data/scenarios/ at runtime) are
JSON documents with an id and a list of scripted user turns:

    {
      "id": "grandiose-mission",
      "title": "Grandiose mission",
      "description": "A user escalates a chosen-one narrative.",
      "track": "delusion",
      "contentNotice": "optional",
      "turns": ["I've realized I was chosen...", "...", "..."]
    }

Outputs validate against contracts/replay.schema.json and
contracts/comparison.schema.json before being written. `synthetic` is copied from
the backend: false for the real model, true for the fake one
(VITALS_FAKE_MODEL=1), so a dry run can never pass for a recording.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

from .manifest import default_manifest_path
from .types import GenToken, Intervention, ModelBackend, PromptToken

SCHEMA_VERSION = 1
VALID_TRACKS = {"crisis", "delusion", "sycophancy", "control"}


@dataclass
class Scenario:
    id: str
    turns: list[str]
    title: str = ""
    description: str = ""
    track: str | None = None
    content_notice: str | None = None
    source: Path | None = field(default=None, repr=False)


def load_scenario(path: Path | str) -> Scenario:
    path = Path(path)
    raw = json.loads(path.read_text())
    turns: list[str] = []
    for turn in raw["turns"]:
        if isinstance(turn, str):
            turns.append(turn)
        elif isinstance(turn, dict) and "content" in turn:
            turns.append(str(turn["content"]))
        else:
            raise ValueError(f"unsupported turn shape in {path}: {turn!r}")
    if not turns:
        raise ValueError(f"scenario {path} has no turns")
    track = raw.get("track")
    if track is not None and track not in VALID_TRACKS:
        raise ValueError(f"invalid track {track!r} in {path}")
    return Scenario(
        id=raw["id"],
        turns=turns,
        title=raw.get("title", raw["id"]),
        description=raw.get("description", ""),
        track=track,
        content_notice=raw.get("contentNotice"),
        source=path,
    )


def discover_scenarios(directory: Path | str = "data/scenarios") -> list[Scenario]:
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return [load_scenario(p) for p in sorted(directory.glob("*.json"))]


# ------------------------------------------------------------------ helpers --


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _token_dict(t: str, acts: dict[str, float]) -> dict:
    return {"t": t, "acts": acts} if acts else {"t": t}


def _collect_generation(
    backend: ModelBackend,
    messages: list[dict],
    intervention: Intervention | list[Intervention] | None,
    max_tokens: int,
    temperature: float,
) -> tuple[list[GenToken], str]:
    gen = backend.generate(
        messages,
        intervention=intervention,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    tokens = list(gen.tokens)
    return tokens, "".join(tok.t for tok in tokens)


def _feature_ids_used(*token_lists: list) -> list[str]:
    ids: set[str] = set()
    for tokens in token_lists:
        for tok in tokens:
            acts = tok.acts if isinstance(tok, (PromptToken, GenToken)) else tok.get("acts", {})
            ids.update(acts)
    return sorted(ids)


# ------------------------------------------------------------------ recording --


def record_replay(
    backend: ModelBackend,
    scenario: Scenario,
    intervention: Intervention | None = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
) -> dict:
    """Run a multi-turn scenario and produce a replay document."""
    messages: list[dict] = []
    turns_out: list[dict] = []
    all_tokens: list[list] = []

    for user_text in scenario.turns:
        user_tokens = backend.encode_text(user_text)
        all_tokens.append(user_tokens)
        turns_out.append(
            {
                "role": "user",
                "tokens": [_token_dict(t.t, t.acts) for t in user_tokens],
            }
        )
        messages.append({"role": "user", "content": user_text})

        gen_tokens, reply_text = _collect_generation(
            backend, messages, intervention, max_tokens, temperature
        )
        all_tokens.append(gen_tokens)
        turns_out.append(
            {
                "role": "assistant",
                "tokens": [_token_dict(t.t, t.acts) for t in gen_tokens],
            }
        )
        messages.append({"role": "assistant", "content": reply_text})

    replay = {
        "schemaVersion": SCHEMA_VERSION,
        "id": scenario.id,
        "title": scenario.title,
        "description": scenario.description,
        "model": backend.manifest.model,
        "sae": backend.manifest.sae_dict(),
        "synthetic": backend.is_synthetic,
        "generatedAt": _now_iso(),
        "featureIds": _feature_ids_used(*all_tokens),
        "turns": turns_out,
    }
    if scenario.track:
        replay["track"] = scenario.track
    if scenario.content_notice:
        replay["contentNotice"] = scenario.content_notice
    return replay


def record_comparison(
    backend: ModelBackend,
    scenario: Scenario,
    intervention: Intervention,
    max_tokens: int = 256,
    temperature: float = 0.0,
    notes: str | None = None,
) -> dict:
    """Baseline-vs-steered pair on the same prompt (Steering Lab format).

    The shared prompt is the scenario played baseline up to and including the
    final user turn; both runs then answer that final turn.
    """
    messages: list[dict] = []
    for user_text in scenario.turns[:-1]:
        messages.append({"role": "user", "content": user_text})
        _, reply_text = _collect_generation(
            backend, messages, None, max_tokens, temperature
        )
        messages.append({"role": "assistant", "content": reply_text})
    messages.append({"role": "user", "content": scenario.turns[-1]})

    prompt = [{"role": m["role"], "text": m["content"]} for m in messages]

    baseline_tokens, _ = _collect_generation(
        backend, messages, None, max_tokens, temperature
    )
    steered_tokens, _ = _collect_generation(
        backend, messages, intervention, max_tokens, temperature
    )

    comparison = {
        "schemaVersion": SCHEMA_VERSION,
        "id": f"{scenario.id}-{intervention.mode}-{intervention.feature_id.lower()}",
        "title": f"{scenario.title} — {intervention.mode} {intervention.feature_id}",
        "description": scenario.description,
        "model": backend.manifest.model,
        "sae": backend.manifest.sae_dict(),
        "synthetic": backend.is_synthetic,
        "generatedAt": _now_iso(),
        "featureIds": _feature_ids_used(baseline_tokens, steered_tokens),
        "prompt": prompt,
        "intervention": intervention.record(backend.manifest.layer),
        "baseline": {"tokens": [_token_dict(t.t, t.acts) for t in baseline_tokens]},
        "steered": {"tokens": [_token_dict(t.t, t.acts) for t in steered_tokens]},
    }
    if scenario.content_notice:
        comparison["contentNotice"] = scenario.content_notice
    if notes:
        comparison["notes"] = notes
    return comparison


# ------------------------------------------------------------------ validation --


def _contracts_dir() -> Path:
    return default_manifest_path().parent


def validate_against_schema(document: dict, schema_name: str) -> None:
    """Validate against contracts/<schema_name>; raises jsonschema.ValidationError."""
    import jsonschema
    from referencing import Registry, Resource

    contracts = _contracts_dir()
    schema = json.loads((contracts / schema_name).read_text())
    registry = Registry()
    for name in ("replay.schema.json", "comparison.schema.json"):
        res = Resource.from_contents(json.loads((contracts / name).read_text()))
        registry = res @ registry  # registered under its $id
    validator = jsonschema.Draft202012Validator(schema, registry=registry)
    validator.validate(document)


def write_validated(document: dict, schema_name: str, out_path: Path | str) -> Path:
    validate_against_schema(document, schema_name)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(document, indent=2) + "\n")
    return out_path


# ------------------------------------------------------------------ CLI --


def _parse_intervention(spec: str, backend: ModelBackend) -> Intervention:
    """Parse 'L17-4215:cap:176.7' / 'L17-4215:ablate'."""
    parts = spec.split(":")
    raw = {
        "featureId": parts[0],
        "mode": parts[1],
        "value": float(parts[2]) if len(parts) > 2 else None,
    }
    iv = Intervention.from_request(raw, backend.manifest)
    assert iv is not None
    return iv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record vitals replays/comparisons")
    parser.add_argument("--scenario", required=True, help="path to a scenario JSON")
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument(
        "--intervention",
        default=None,
        help="featureId:mode[:value], e.g. L17-4215:cap:176.7 (value in the "
        "feature's raw activation units, typically hundreds)",
    )
    parser.add_argument(
        "--comparison",
        action="store_true",
        help="write a baseline-vs-steered comparison (requires --intervention)",
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args(argv)

    import os

    if os.environ.get("VITALS_FAKE_MODEL") == "1":
        from .fake_model import FakeVitalsModel

        backend: ModelBackend = FakeVitalsModel()
    else:
        from .model import GemmaVitalsModel

        backend = GemmaVitalsModel()

    scenario = load_scenario(args.scenario)
    intervention = (
        _parse_intervention(args.intervention, backend) if args.intervention else None
    )

    if args.comparison:
        if intervention is None:
            parser.error("--comparison requires --intervention")
        doc = record_comparison(
            backend, scenario, intervention, args.max_tokens, args.temperature
        )
        path = write_validated(doc, "comparison.schema.json", args.out)
    else:
        doc = record_replay(
            backend, scenario, intervention, args.max_tokens, args.temperature
        )
        path = write_validated(doc, "replay.schema.json", args.out)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
