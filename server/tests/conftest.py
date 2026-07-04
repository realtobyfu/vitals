from __future__ import annotations

import os

import pytest

os.environ["VITALS_FAKE_MODEL"] = "1"

from vitals_server.fake_model import FakeVitalsModel  # noqa: E402
from vitals_server.manifest import load_manifest  # noqa: E402


@pytest.fixture(scope="session")
def manifest():
    return load_manifest()


@pytest.fixture()
def backend(manifest):
    return FakeVitalsModel(manifest)
