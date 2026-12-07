"""Test isolation: the suite must never touch the real data store or start a real refresh.

* The application's automatic-refresh singleton cannot start or trigger a real refresh (its configuration still reads as
  enabled, so status reporting stays production-like). Tests that need a scheduler build their own on a temp store.
* Derived rating caches that some code paths write (Data/Processed/*_2026_27.csv) are redirected to a temp dir.
* A session guard fingerprints Data/Raw and Data/History; if any test changes them, the run fails.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

os.environ.pop("PITCHIQ_TEST_AUTO_REFRESH", None)   # never let the app's own pytest guard be switched off

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTECTED_DIRS = [PROJECT_ROOT / "Data" / "Raw", PROJECT_ROOT / "Data" / "History"]


def fingerprint(dirs=PROTECTED_DIRS) -> dict[str, str]:
    out = {}
    for root in dirs:
        if not root.exists():
            continue
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            if ".lock" in path.name:  # lock files are transient by design
                continue
            out[str(path.relative_to(PROJECT_ROOT))] = hashlib.md5(path.read_bytes()).hexdigest()
    return out


@pytest.fixture(scope="session", autouse=True)
def _isolate_real_data(tmp_path_factory):
    before = fingerprint()
    processed = tmp_path_factory.mktemp("processed")
    patched = []
    for name in ("src.team_strength", "src.team_strength_v3"):
        module = __import__(name, fromlist=["PROCESSED_DATA_DIR"])
        patched.append((module, module.PROCESSED_DATA_DIR))
        module.PROCESSED_DATA_DIR = processed
    from src.ingestion.auto_refresh import AUTO_REFRESH

    def _blocked(*_a, **_k):
        return False
    originals = {name: getattr(AUTO_REFRESH, name) for name in ("start", "trigger_if_stale")}
    AUTO_REFRESH.start = lambda *a, **k: None
    AUTO_REFRESH.trigger_if_stale = _blocked
    yield
    for name, fn in originals.items():
        setattr(AUTO_REFRESH, name, fn)
    for module, original in patched:
        module.PROCESSED_DATA_DIR = original
    after = fingerprint()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    assert not changed, f"Tests modified the real data store: {changed[:10]}"
