"""Automatic refresh scheduling, stale detection, restart recovery and cross-process lock tests."""
from datetime import datetime, timedelta, timezone
import time

import pandas as pd

from src.ingestion.auto_refresh import AutoRefreshManager, is_active_matchday_window
from src.ingestion.store import RefreshInProgress, StorePaths, load_status, refresh_lock, save_status


def _paths(tmp_path):
    return StorePaths(live_dir=tmp_path / "live", backup_dir=tmp_path / "backup")


def _seed_status(paths, now, *, success_age_hours=4, attempt_age_minutes=60):
    status = load_status(paths)
    status["overall"] = "ok"
    status["last_success_at"] = (now - timedelta(hours=success_age_hours)).isoformat()
    status["last_attempt_at"] = (now - timedelta(minutes=attempt_age_minutes)).isoformat()
    primary_success = (now - timedelta(hours=success_age_hours)).isoformat()
    status["sources"]["fpl_fixtures"].update(
        status="ok", fetched_at=primary_success, last_success_at=primary_success
    )
    save_status(status, paths)


def _wait(manager, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not manager.status()["state"] == "running":
            return
        time.sleep(0.01)


def test_normal_interval_marks_data_stale_after_three_hours(tmp_path):
    paths = _paths(tmp_path)
    now = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
    _seed_status(paths, now, success_age_hours=4)
    manager = AutoRefreshManager(paths=paths, clock=lambda: now)
    stale, interval, active, _ = manager.is_stale()
    assert stale is True
    assert interval == 3 * 60 * 60
    assert active is False


def test_recent_success_is_not_stale_before_interval(tmp_path):
    paths = _paths(tmp_path)
    now = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
    _seed_status(paths, now, success_age_hours=2)
    manager = AutoRefreshManager(paths=paths, clock=lambda: now)
    assert manager.is_stale()[0] is False


def test_matchday_window_uses_30_minute_refresh_interval(tmp_path):
    paths = _paths(tmp_path)
    now = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
    london = now.astimezone(__import__("zoneinfo").ZoneInfo("Europe/London"))
    kickoff = (london + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
    date, clock = kickoff.split(" ")
    paths.live_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Matchday": [15, 15], "Date": [date, date], "KickOff": [clock, clock]}).to_csv(paths.live_dir / "schedule_2026_27.csv", index=False)
    assert is_active_matchday_window(paths.live_dir / "schedule_2026_27.csv", now)
    _seed_status(paths, now, success_age_hours=1, attempt_age_minutes=60)
    manager = AutoRefreshManager(paths=paths, clock=lambda: now)
    stale, interval, active, _ = manager.is_stale()
    assert active and interval == 30 * 60 and stale


def test_startup_catches_up_when_last_success_is_old(tmp_path):
    paths = _paths(tmp_path)
    now = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
    _seed_status(paths, now, success_age_hours=5)
    calls = []
    manager = AutoRefreshManager(paths=paths, clock=lambda: now,
                                 refresh_runner=lambda: calls.append("refresh") or {"overall": "ok"})
    manager.start()
    _wait(manager)
    manager.stop()
    assert calls == ["refresh"]
    assert manager.status()["last_trigger"] == "application_startup"


def test_dashboard_visit_does_not_start_duplicate_refresh(tmp_path):
    paths = _paths(tmp_path)
    now = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
    _seed_status(paths, now, success_age_hours=5)
    started = []
    def slow_refresh():
        started.append(True)
        time.sleep(0.15)
        return {"overall": "ok"}
    manager = AutoRefreshManager(paths=paths, clock=lambda: now, refresh_runner=slow_refresh)
    assert manager.trigger_if_stale("application_startup") is True
    assert manager.trigger_if_stale("dashboard_visit") is False
    _wait(manager)
    assert len(started) == 1


def test_shared_file_lock_rejects_a_second_refresh_process(tmp_path):
    paths = _paths(tmp_path)
    with refresh_lock(paths):
        try:
            with refresh_lock(paths):
                assert False, "second refresh should not acquire the shared lock"
        except RefreshInProgress:
            pass


def test_partial_fallback_success_does_not_make_stale_fpl_data_look_fresh(tmp_path):
    paths = _paths(tmp_path)
    now = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
    _seed_status(paths, now, success_age_hours=5, attempt_age_minutes=60)
    status = load_status(paths)
    # OpenFootball may have committed a fallback schedule minutes ago, while the primary
    # FPL fixtures feed still has only an older successful pull.
    status["last_success_at"] = now.isoformat()
    status["sources"]["openfootball"].update(
        status="ok", fetched_at=now.isoformat(), last_success_at=now.isoformat()
    )
    save_status(status, paths)
    manager = AutoRefreshManager(paths=paths, clock=lambda: now)
    stale, _, _, primary_last_success = manager.is_stale()
    assert stale is True
    assert primary_last_success == status["sources"]["fpl_fixtures"]["last_success_at"]
