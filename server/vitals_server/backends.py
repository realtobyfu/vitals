"""Pick the model backend that a manifest needs."""

from __future__ import annotations

import os

from .manifest import Manifest, load_manifest
from .types import ModelBackend


def real_backend(manifest: Manifest, **kwargs) -> ModelBackend:
    """The real model named in the manifest. kwargs: device, dtype."""
    from .inkling import MODEL_NAME, InklingVitalsModel
    from .model import GemmaVitalsModel

    cls = InklingVitalsModel if manifest.model == MODEL_NAME else GemmaVitalsModel
    return cls(manifest, **kwargs)


def load_backend(manifest: Manifest | None = None) -> ModelBackend:
    """The fake backend if VITALS_FAKE_MODEL=1, else the manifest's real model."""
    manifest = manifest or load_manifest()
    if os.environ.get("VITALS_FAKE_MODEL") == "1":
        from .fake_model import FakeVitalsModel

        return FakeVitalsModel(manifest)
    return real_backend(manifest)
