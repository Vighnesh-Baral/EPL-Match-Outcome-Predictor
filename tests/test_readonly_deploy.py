"""Read-only hosting (Vercel Functions): no writable disk, no in-app ingestion, no crash on cache writes."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.main as main
import src.team_strength as team_strength
from src.engine import production


@pytest.fixture()
def read_only(monkeypatch):
    monkeypatch.setattr(main, "READ_ONLY_DEPLOYMENT", True)
    monkeypatch.setattr(main, "STALE_HOURS", 8.0)
    return TestClient(main.app)


def test_manual_refresh_is_blocked_and_advertised_off(read_only):
    resp = read_only.post("/api/refresh")
    assert resp.status_code == 405
    status = read_only.get("/api/data-status").json()
    assert status["refresh"]["manual_available"] is False
    assert status["stale_after_hours"] == 8.0


def test_manual_refresh_stays_available_off_vercel(monkeypatch):
    monkeypatch.setattr(main, "READ_ONLY_DEPLOYMENT", False)
    assert TestClient(main.app).get("/api/data-status").json()["refresh"]["manual_available"] is True


def test_rating_cache_write_failure_does_not_break_the_request(tmp_path, monkeypatch):
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("x")                                   # mkdir/to_csv under a file raises OSError, like a read-only disk
    monkeypatch.setattr(team_strength, "PROCESSED_DATA_DIR", blocker / "Processed")
    strength, form, players = team_strength.compute_team_strength()
    assert len(strength) == 20 and len(players) > 0


def test_model_save_failure_still_returns_the_trained_model(monkeypatch):
    def refuse(*args, **kwargs):
        raise PermissionError("read-only file system")
    monkeypatch.setattr(production.joblib, "dump", refuse)
    hist = production.load_historical_matches() if hasattr(production, "load_historical_matches") else None
    if hist is None:
        from src.data_loader import load_historical_matches
        hist = load_historical_matches()
    bundle = production.train_production_engine(hist, None, save=True)
    assert bundle["metadata"]["version"] == production.VERSION
