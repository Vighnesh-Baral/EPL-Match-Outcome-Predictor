"""Transactional snapshot store and per-source status ledger.

Live files are replaced only after (a) the candidate passed validation and (b) a staged copy was
fully written.  The previous files are copied to ``backup_dir`` first and restored if any step
fails, so the last valid snapshot is never lost.  ``refresh_status.json`` records, per source,
when WE fetched, what date the SOURCE data runs through, record counts, errors, and the time of
the last success.  Timestamps are never invented: unknown values are null.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from contextlib import contextmanager
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from src.config import DATA_DIR, RAW_CURRENT_DIR

STATUS_FILE = "refresh_status.json"
SOURCES = ("fpl_fixtures", "fpl_players", "openfootball", "standings")
LOCK = threading.Lock()  # Retained for compatibility with older callers.


class RefreshInProgress(RuntimeError):
    """Raised when another process already owns the refresh lock."""


@contextmanager
def refresh_lock(paths: "StorePaths | None" = None, *, blocking: bool = False, timeout: float = 0.0):
    """Cross-process refresh mutex, implemented with OS file locking.

    The lock lives beside the last-known-good backup, so independently launched Uvicorn
    workers and local CLI processes coordinate through the same filesystem.
    """
    paths = paths or StorePaths()
    paths.backup_dir.mkdir(parents=True, exist_ok=True)
    lock_path = paths.backup_dir / ".refresh.lock"
    handle = lock_path.open("a+b")
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"0")
        handle.flush()
    deadline = time.monotonic() + max(0.0, timeout)
    acquired = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    mode = msvcrt.LK_LOCK if blocking and timeout <= 0 else msvcrt.LK_NBLCK
                    msvcrt.locking(handle.fileno(), mode, 1)
                else:
                    import fcntl
                    flags = fcntl.LOCK_EX | (0 if blocking and timeout <= 0 else fcntl.LOCK_NB)
                    fcntl.flock(handle.fileno(), flags)
                acquired = True
                break
            except (BlockingIOError, OSError):
                if not blocking or time.monotonic() >= deadline:
                    raise RefreshInProgress("A data refresh is already running in another worker or process.")
                time.sleep(0.1)
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()
        else:
            handle.close()


@dataclass
class StorePaths:
    live_dir: Path = RAW_CURRENT_DIR
    backup_dir: Path = DATA_DIR / "Snapshots" / "last_valid"

    @property
    def status_path(self) -> Path:
        return self.live_dir / STATUS_FILE


def _empty_status() -> dict:
    return {"schema": 1, "overall": "never_refreshed", "last_attempt_at": None, "last_success_at": None, "messages": [],
            "sources": {name: {"status": "never_refreshed", "fetched_at": None, "source_data_through": None,
                               "source_updated_at": None, "records": None, "last_success_at": None, "error": None,
                               "url": None, "note": None} for name in SOURCES}}


def load_status(paths: StorePaths | None = None) -> dict:
    paths = paths or StorePaths()
    try:
        data = json.loads(paths.status_path.read_text(encoding="utf-8"))
        base = _empty_status()
        base.update({k: v for k, v in data.items() if k != "sources"})
        for name, entry in (data.get("sources") or {}).items():
            base["sources"].setdefault(name, {}).update(entry)
        return base
    except (OSError, json.JSONDecodeError):
        return _empty_status()


def save_status(status: dict, paths: StorePaths | None = None) -> None:
    paths = paths or StorePaths()
    paths.live_dir.mkdir(parents=True, exist_ok=True)
    tmp = paths.status_path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, paths.status_path)


def mark_source(status: dict, name: str, ok: bool, **fields) -> None:
    """Record an attempt.  On failure the previous success data is retained and only the error changes."""
    entry = status["sources"].setdefault(name, {})
    if ok:
        entry.update(status="ok", error=None, last_success_at=fields.get("fetched_at"), **fields)
    else:
        entry.update(status="failed", error=fields.get("error"), fetched_at=entry.get("fetched_at"),
                     last_failure_at=fields.get("attempted_at"))


def write_transaction(files: dict[str, pd.DataFrame | str], paths: StorePaths | None = None,
                      verify: Callable[[], None] | None = None) -> list[str]:
    """Atomically publish ``files`` (name -> DataFrame or text) into the live directory."""
    paths = paths or StorePaths()
    live, backup = paths.live_dir, paths.backup_dir
    live.mkdir(parents=True, exist_ok=True)
    stage = live / f".stage_{uuid.uuid4().hex[:8]}"
    stage.mkdir()
    replaced: list[str] = []
    original_files = {name for name in files if (live / name).exists()}
    try:
        for name, content in files.items():
            target = stage / name
            if isinstance(content, pd.DataFrame):
                content.to_csv(target, index=False)
            else:
                target.write_text(content, encoding="utf-8")
        backup.mkdir(parents=True, exist_ok=True)
        for name in files:
            if (live / name).exists():
                shutil.copy2(live / name, backup / name)
        for name in files:
            os.replace(stage / name, live / name)
            replaced.append(name)
        if verify is not None:
            verify()
    except Exception:
        for name in reversed(replaced):
            target = live / name
            if name in original_files:
                previous = backup / name
                if previous.exists():
                    shutil.copy2(previous, target)
            else:
                # A file first introduced by this transaction has no valid predecessor.
                # Remove it rather than leaving an unverified artifact in the live snapshot.
                target.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return replaced
