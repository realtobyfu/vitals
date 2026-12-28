"""Make `pipeline` and `vitals_server` importable for every pipeline test, from
any working directory and without installing the server package."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "server"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
