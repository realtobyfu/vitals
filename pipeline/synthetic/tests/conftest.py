"""Make the repo root importable so `pipeline.discovery.*` resolves when pytest
is invoked from anywhere (these tests don't require an installed package)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
