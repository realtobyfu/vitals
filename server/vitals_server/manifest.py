"""Load the tracked-feature manifest from contracts/features.json.

The manifest is the single source of truth for which SAE features the server
extracts and streams. It is loaded once at startup.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ENV_MANIFEST_PATH = "VITALS_FEATURES_PATH"


@dataclass(frozen=True)
class TrackedFeature:
    id: str
    sae_index: int
    name: str
    group: str
    display_max: float
    observational_only: bool


@dataclass(frozen=True)
class Manifest:
    model: str
    sae_release: str
    sae_id: str
    layer: int
    width: int
    features: tuple[TrackedFeature, ...]

    @property
    def feature_ids(self) -> list[str]:
        return [f.id for f in self.features]

    @property
    def sae_indices(self) -> list[int]:
        return [f.sae_index for f in self.features]

    def feature(self, feature_id: str) -> TrackedFeature:
        for f in self.features:
            if f.id == feature_id:
                return f
        raise KeyError(f"unknown feature id: {feature_id!r}")

    def sae_dict(self) -> dict:
        """The `sae` object required by the replay/comparison schemas."""
        return {"release": self.sae_release, "id": self.sae_id, "layer": self.layer}


def default_manifest_path() -> Path:
    """Resolve contracts/features.json: env override, then walk up from here."""
    env = os.environ.get(ENV_MANIFEST_PATH)
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "contracts" / "features.json"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "contracts/features.json not found; set VITALS_FEATURES_PATH"
    )


def load_manifest(path: Path | str | None = None) -> Manifest:
    p = Path(path) if path is not None else default_manifest_path()
    raw = json.loads(p.read_text())
    features = tuple(
        TrackedFeature(
            id=f["id"],
            sae_index=int(f["saeIndex"]),
            name=f["name"],
            group=f["group"],
            display_max=float(f["displayMax"]),
            observational_only=bool(f["observationalOnly"]),
        )
        for f in raw["features"]
    )
    sae = raw["sae"]
    return Manifest(
        model=raw["model"],
        sae_release=sae["release"],
        sae_id=sae["id"],
        layer=int(sae["layer"]),
        width=int(sae["width"]),
        features=features,
    )
