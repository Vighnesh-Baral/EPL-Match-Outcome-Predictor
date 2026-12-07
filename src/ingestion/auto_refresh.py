"""In-process automatic refresh controller for the local PitchIQ application.

The scheduler is intentionally independent of GitHub Actions. It runs while the FastAPI
backend is running, catches up on startup / dashboard visits, and relies on the shared
filesystem lock in ``store.py`` to coordinate multiple server workers or CLI processes.
"""
from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd

from src.config import RAW_CURRENT_DIR
from src.ingestion.store import RefreshInProgress, StorePaths, load_status

NORMAL_INTERVAL_SECONDS = max(300, int(os.environ.get("PITCHIQ_REFRESH_INTERVAL_SECONDS", 3 * 60 * 60)))
MATCHDAY_INTERVAL_SECONDS = max(300, int(os.environ.get("PITCHIQ_MATCHDAY_REFRESH_INTERVAL_SECONDS", 30 * 60)))
POLL_SECONDS = max(15, int(os.environ.get("PITCHIQ_REFRESH_POLL_SECONDS", "60")))
RETRY_COOLDOWN_SECONDS = max(60, int(os.environ.get("PITCHIQ_REFRESH_RETRY_SECONDS", "600")))
ACTIVE_WINDOW_BEFORE_HOURS = float(os.environ.get("PITCHIQ_MATCHDAY_WINDOW_BEFORE_HOURS", "3"))
ACTIVE_WINDOW_AFTER_HOURS = float(os.environ.get("PITCHIQ_MATCHDAY_WINDOW_AFTER_HOURS", "3"))


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def is_active_matchday_window(schedule_path: Path | None = None, now: datetime | None = None) -> bool:
    """Return True from three hours before the first kickoff through three hours after the last.

    A matchday can be split across several dates. Its own fixture span is used, rather than
    assuming that every Saturday/Sunday is a matchday.
    """
    path = schedule_path or (RAW_CURRENT_DIR / "schedule_2026_27.csv")
    if not path.exists():
        return False
    try:
        schedule = pd.read_csv(path)
        required = {"Matchday", "Date", "KickOff"}
        if not required.issubset(schedule.columns):
            return False
        local_times = pd.to_datetime(
            schedule["Date"].astype(str).str.strip() + " " + schedule["KickOff"].fillna("12:00").astype(str).str.strip(),
            errors="coerce",
        )
        if getattr(local_times.dt, "tz", None) is None:
            local_times = local_times.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="shift_forward")
        else:
            local_times = local_times.dt.tz_convert("Europe/London")
        data = schedule.assign(_kickoff=local_times).dropna(subset=["_kickoff"])
        if data.empty:
            return False
        local_now = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo("Europe/London"))
        before = timedelta(hours=ACTIVE_WINDOW_BEFORE_HOURS)
        after = timedelta(hours=ACTIVE_WINDOW_AFTER_HOURS)
        for _, group in data.groupby("Matchday"):
            start = group["_kickoff"].min().to_pydatetime() - before
            end = group["_kickoff"].max().to_pydatetime() + after
            if start <= local_now <= end:
                return True
        return False
    except (OSError, ValueError, KeyError, TypeError):
        return False


class AutoRefreshManager:
    def __init__(
        self,
        *,
        paths: StorePaths | None = None,
        refresh_runner: Callable[[], dict] | None = None,
        cache_clearer: Callable[[], None] | None = None,
        clock: Callable[[], datetime] | None = None,
    ):
        self.paths = paths or StorePaths()
        self.refresh_runner = refresh_runner
        self.cache_clearer = cache_clearer
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._state_lock = threading.RLock()
        self._stop = threading.Event()
        self._scheduler_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._running = False
        self._enabled = os.environ.get("PITCHIQ_AUTO_REFRESH_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}
        self._last_trigger: str | None = None
        self._last_finished_at: str | None = None
        self._last_error: str | None = None
        self._last_result: str | None = None
        self._next_check_at: str | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def start(self) -> None:
        if not self._enabled:
            return
        with self._state_lock:
            if self._scheduler_thread and self._scheduler_thread.is_alive():
                return
            self._stop.clear()
            self._scheduler_thread = threading.Thread(target=self._scheduler_loop, name="pitchiq-auto-refresh", daemon=True)
            self._scheduler_thread.start()
        self.trigger_if_stale("application_startup")

    def stop(self) -> None:
        self._stop.set()
        with self._state_lock:
            thread = self._scheduler_thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2)

    def _interval(self) -> tuple[int, bool]:
        active = is_active_matchday_window(self.paths.live_dir / "schedule_2026_27.csv", self.clock())
        return (MATCHDAY_INTERVAL_SECONDS if active else NORMAL_INTERVAL_SECONDS, active)

    def is_stale(self) -> tuple[bool, int, bool, str | None]:
        interval, active = self._interval()
        ledger = load_status(self.paths)
        # Only a successful primary FPL fixtures/results pull satisfies the data-freshness
        # requirement. A partial OpenFootball fallback refresh must not make stale FPL data
        # appear current merely because the overall transaction committed something.
        primary = (ledger.get("sources") or {}).get("fpl_fixtures") or {}
        primary_success = primary.get("last_success_at")
        if not primary_success and primary.get("status") == "ok":
            primary_success = primary.get("fetched_at")
        last_success = _parse_utc(primary_success)
        now = self.clock().astimezone(timezone.utc)
        # A never-refreshed installation catches up on first start/visit.
        age = (now - last_success).total_seconds() if last_success else float("inf")
        last_attempt = _parse_utc(ledger.get("last_attempt_at"))
        if age <= interval:
            return False, interval, active, primary_success
        if last_attempt and (now - last_attempt).total_seconds() < RETRY_COOLDOWN_SECONDS:
            return False, interval, active, primary_success
        return True, interval, active, primary_success

    def trigger_if_stale(self, reason: str = "dashboard_visit") -> bool:
        if not self._enabled:
            return False
        stale, interval, active, last_success = self.is_stale()
        with self._state_lock:
            if not stale or self._running:
                return False
            if self._worker_thread and self._worker_thread.is_alive():
                return False
            self._running = True
            self._last_trigger = reason
            self._last_error = None
            self._next_check_at = None
            self._worker_thread = threading.Thread(target=self._run_worker, name="pitchiq-refresh-worker", daemon=True)
            self._worker_thread.start()
            return True

    def _run_worker(self) -> None:
        try:
            if self.refresh_runner:
                result = self.refresh_runner()
            else:
                from src.ingestion.refresh import run_refresh
                from src.ingestion.verify import verify_live_files
                result = run_refresh(verify=verify_live_files)
            if self.cache_clearer:
                self.cache_clearer()
            else:
                try:
                    from app.main import clear_caches
                    clear_caches()
                except Exception:
                    # A refresh can still succeed when a nonessential app cache is unavailable.
                    pass
            self._last_result = str(result.get("overall", "unknown"))
            if self._last_result not in {"ok", "degraded"}:
                messages = result.get("messages") or []
                self._last_error = "; ".join(messages)[:500] or self._last_result
        except RefreshInProgress as exc:
            self._last_result = "already_running"
            self._last_error = str(exc)
        except Exception as exc:  # scheduler must survive transient network / ingestion errors
            self._last_result = "failed"
            self._last_error = str(exc)[:500]
        finally:
            with self._state_lock:
                self._running = False
                self._last_finished_at = self.clock().astimezone(timezone.utc).isoformat()

    def _scheduler_loop(self) -> None:
        # Startup catch-up is handled by start(); visit checks are handled by API endpoints.
        while not self._stop.wait(POLL_SECONDS):
            self.trigger_if_stale("scheduled")

    def status(self) -> dict:
        interval, active = self._interval()
        stale, _, _, last_success = self.is_stale()
        with self._state_lock:
            return {
                "enabled": self._enabled,
                "state": "running" if self._running else ("stale" if stale else "idle"),
                "interval_seconds": interval,
                "normal_interval_seconds": NORMAL_INTERVAL_SECONDS,
                "matchday_interval_seconds": MATCHDAY_INTERVAL_SECONDS,
                "active_matchday_window": active,
                "stale": stale,
                "last_trigger": self._last_trigger,
                "last_finished_at": self._last_finished_at,
                "last_error": self._last_error,
                "last_result": self._last_result,
                "last_success_at": last_success,
                "retry_cooldown_seconds": RETRY_COOLDOWN_SECONDS,
                "next_check_at": self._next_check_at,
            }


AUTO_REFRESH = AutoRefreshManager()
