"""Active refresh pipeline (src.ingestion.refresh): FPL-offline fallback, source conflicts, provenance and isolation.

Replaces the retired V3 ``src/refresh.py`` tests.  Every test publishes into a temporary store; none touches Data/.
"""
from __future__ import annotations

import json
from datetime import timedelta

import pandas as pd
import pytest

from src.ingestion import fpl as fplp
from src.ingestion.refresh import (FALLBACK_SOURCE, OPENFOOTBALL_URL, apply_openfootball_fallback, run_refresh)
from src.ingestion.store import StorePaths, load_status
from tests.conftest import fingerprint
from tests.fpl_factory import make_bootstrap, make_fetcher, make_fixtures


def valid_fixtures(finished_gws: int = 10) -> list[dict]:
    """Factory fixtures with a real calendar (one matchday a week from 15 Aug 2026, 14:00 UTC)."""
    fixtures = make_fixtures(finished_gws)
    for f in fixtures:
        f["kickoff_time"] = (pd.Timestamp("2026-08-15T14:00:00Z") + timedelta(weeks=int(f["event"]) - 1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return fixtures


def fpl_ok(fixtures=None):
    return make_fetcher(fixtures=fixtures if fixtures is not None else valid_fixtures())


@pytest.fixture()
def paths(tmp_path):
    return StorePaths(live_dir=tmp_path / "live", backup_dir=tmp_path / "backup")


def _schedule(paths) -> pd.DataFrame:
    return pd.read_csv(paths.live_dir / "schedule_2026_27.csv")


def openfootball_text(schedule: pd.DataFrame, overrides: dict | None = None) -> str:
    """Render a schedule as an OpenFootball season file; ``overrides`` maps (home, away) -> (date, kickoff)."""
    overrides = overrides or {}
    lines = ["= Premier League 2026/27", ""]
    for md, g in schedule[schedule["Matchday"] > 0].groupby("Matchday"):
        lines.append(f"▪ Matchday {md}")
        for r in g.itertuples():
            date, kick = overrides.get((r.HomeTeam, r.AwayTeam), (r.Date, r.KickOff))
            d = pd.Timestamp(date)
            lines.append(f"  {d.strftime('%a %b')} {d.day} {d.year}")
            score = f"  {int(r.FTHG)}-{int(r.FTAG)}" if r.Status == "Completed" else ""
            lines.append(f"    {kick}  {r.HomeTeam} v {r.AwayTeam}{score}")
    # FPL-unscheduled fixtures still sit in their original OpenFootball matchday
    for r in schedule[schedule["Matchday"] == 0].itertuples():
        date, kick = overrides[(r.HomeTeam, r.AwayTeam)]
        d = pd.Timestamp(date)
        lines += [f"▪ Matchday 38", f"  {d.strftime('%a %b')} {d.day} {d.year}", f"    {kick}  {r.HomeTeam} v {r.AwayTeam}"]
    return "\n".join(lines) + "\n"


def fpl_offline(of_text: str):
    """FPL unreachable, OpenFootball reachable."""
    base = make_fetcher(openfootball_text=of_text)

    def fetcher(url, kind="json", **kw):
        if url in (fplp.BOOTSTRAP_URL, fplp.FIXTURES_URL):
            raise RuntimeError("simulated FPL outage")
        return base(url, kind, **kw)
    return fetcher


def _open_row(schedule: pd.DataFrame, n: int = 0):
    return schedule[(schedule["Status"] == "Scheduled") & (schedule["Matchday"] > 0)].iloc[n]


# ----------------------------------------------------------------- FPL offline / rescheduled / conflicts

def test_fpl_offline_never_overwrites_rescheduled_fpl_kickoff_with_older_openfootball_date(paths):
    fixtures = valid_fixtures(10)
    run_refresh(fetcher=fpl_ok(fixtures), paths=paths, use_openfootball=False)
    original = _schedule(paths)
    target = _open_row(original)
    # FPL reschedules one fixture (the primary feed is the newer information) ...
    moved = next(f for f in fixtures if f["id"] == int(target["fixture_id"]))
    moved["kickoff_time"] = "2027-01-20T19:45:00Z"
    run_refresh(fetcher=fpl_ok(fixtures), paths=paths, use_openfootball=False)
    rescheduled = _schedule(paths)
    row = rescheduled[rescheduled["fixture_id"] == target["fixture_id"]].iloc[0]
    assert (row["Date"], row["KickOff"]) == ("2027-01-20", "19:45")
    good_success = load_status(paths)["sources"]["fpl_fixtures"]["last_success_at"]
    before = (paths.live_dir / "schedule_2026_27.csv").read_bytes()

    # ... then FPL goes offline and OpenFootball still carries the ORIGINAL (older) date.
    stale_of = openfootball_text(rescheduled, {(row["HomeTeam"], row["AwayTeam"]): (target["Date"], target["KickOff"])})
    status = run_refresh(fetcher=fpl_offline(stale_of), paths=paths)

    after = _schedule(paths)
    kept = after[after["fixture_id"] == target["fixture_id"]].iloc[0]
    assert (kept["Date"], kept["KickOff"], kept["Source"]) == ("2027-01-20", "19:45", "fpl")
    assert (paths.live_dir / "schedule_2026_27.csv").read_bytes() == before  # nothing to fill -> file untouched
    fb = status["schedule_fallback"]
    assert fb["state"] == "stale" and fb["filled"] == []
    assert fb["conflicts"] == [{"home_team": row["HomeTeam"], "away_team": row["AwayTeam"], "matchday": int(row["Matchday"]),
                                "kept": {"source": "fpl", "date": "2027-01-20", "kickoff": "19:45"},
                                "rejected": {"source": "openfootball", "date": target["Date"], "kickoff": target["KickOff"]}}]
    assert fb["primary_last_success_at"] == good_success
    assert status["sources"]["fpl_fixtures"]["status"] == "failed"
    assert status["sources"]["fpl_fixtures"]["last_success_at"] == good_success
    assert status["overall"] == "degraded"
    assert any("stale" in m for m in status["messages"]) and any("kept the last-known-good" in m for m in status["messages"])
    assert load_status(paths)["schedule_fallback"]["conflicts"]  # persisted in the ledger


def test_conflicting_kickoff_time_on_the_same_date_is_recorded_not_applied(paths):
    run_refresh(fetcher=fpl_ok(), paths=paths, use_openfootball=False)
    sched = _schedule(paths)
    r = _open_row(sched, 3)
    status = run_refresh(fetcher=fpl_offline(openfootball_text(sched, {(r.HomeTeam, r.AwayTeam): (r.Date, "12:30")})), paths=paths)
    kept = _schedule(paths).set_index(["HomeTeam", "AwayTeam"]).loc[(r.HomeTeam, r.AwayTeam)]
    assert kept["KickOff"] == r.KickOff
    [conflict] = status["schedule_fallback"]["conflicts"]
    assert conflict["kept"]["kickoff"] == r.KickOff and conflict["rejected"]["kickoff"] == "12:30"


def test_fpl_postponed_fixture_is_not_given_an_openfootball_date(paths):
    fixtures = valid_fixtures(10)
    postponed = next(f for f in fixtures if f["event"] == 15)
    postponed["event"], postponed["kickoff_time"] = None, None          # FPL: postponed, awaiting a new date
    run_refresh(fetcher=fpl_ok(fixtures), paths=paths, use_openfootball=False)
    sched = _schedule(paths)
    row = sched[sched["fixture_id"] == postponed["id"]].iloc[0]
    assert row["Matchday"] == 0 and pd.isna(row["Date"])
    status = run_refresh(fetcher=fpl_offline(openfootball_text(sched, {(row.HomeTeam, row.AwayTeam): ("2026-12-12", "15:00")})),
                         paths=paths)
    after = _schedule(paths)
    still = after[after["fixture_id"] == postponed["id"]].iloc[0]
    assert still["Matchday"] == 0 and pd.isna(still["Date"]) and still["Source"] == "fpl"
    assert any(c["home_team"] == row.HomeTeam and c["kept"]["date"] is None for c in status["schedule_fallback"]["conflicts"])


def test_non_primary_rows_take_fallback_dates_and_are_tagged_for_provenance(paths):
    run_refresh(fetcher=fpl_ok(), paths=paths, use_openfootball=False)
    sched = _schedule(paths)
    r = _open_row(sched, 5)
    # simulate a row that never came from FPL (e.g. the bootstrap schedule) with an out-of-date kick-off
    sched.loc[sched["fixture_id"] == r.fixture_id, ["Date", "KickOff", "Source"]] = ["2026-09-01", "20:00", "bootstrap"]
    sched.to_csv(paths.live_dir / "schedule_2026_27.csv", index=False)
    status = run_refresh(fetcher=fpl_offline(openfootball_text(_schedule(paths), {(r.HomeTeam, r.AwayTeam): (r.Date, r.KickOff)})),
                         paths=paths)
    row = _schedule(paths).set_index("fixture_id").loc[r.fixture_id]
    assert (row["Date"], row["KickOff"], row["Source"]) == (r.Date, r.KickOff, FALLBACK_SOURCE)
    assert status["schedule_fallback"]["filled"] == [{"home_team": r.HomeTeam, "away_team": r.AwayTeam,
                                                      "date": r.Date, "kickoff": r.KickOff}]
    assert status["schedule_fallback"]["conflicts"] == []
    # every other row is byte-for-byte the primary data
    others = _schedule(paths)[lambda d: d["fixture_id"] != r.fixture_id]
    assert (others["Source"] == "fpl").all()


def test_completed_results_are_never_changed_by_the_fallback():
    cur = pd.DataFrame([{"Matchday": 1, "HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "Status": "Completed",
                         "Date": "2026-08-22", "KickOff": "15:00", "FTHG": 2, "FTAG": 1, "Source": "bootstrap"}])
    of = pd.DataFrame([{"HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "Date": pd.Timestamp("2026-08-23"), "KickOff": "16:30"}])
    merged, summary = apply_openfootball_fallback(cur, of)
    assert merged.equals(cur) and summary["filled"] == [] and summary["conflicts"] == []


def test_successful_primary_refresh_clears_the_stale_fallback_marker(paths):
    run_refresh(fetcher=fpl_ok(), paths=paths, use_openfootball=False)
    sched = _schedule(paths)
    r = _open_row(sched)
    run_refresh(fetcher=fpl_offline(openfootball_text(sched, {(r.HomeTeam, r.AwayTeam): ("2026-08-01", "12:00")})), paths=paths)
    assert load_status(paths)["schedule_fallback"]["state"] == "stale"
    status = run_refresh(fetcher=fpl_ok(), paths=paths, use_openfootball=False)
    assert "schedule_fallback" not in status and "schedule_fallback" not in load_status(paths)
    assert status["sources"]["fpl_fixtures"]["status"] == "ok"


# ----------------------------------------------------------------- outputs consumed by the app

def test_refresh_publishes_rich_player_snapshot_that_the_app_loader_accepts(paths, monkeypatch):
    run_refresh(fetcher=fpl_ok(), paths=paths, use_openfootball=False)
    full = pd.read_csv(paths.live_dir / "fpl_players_full_2026_27.csv")
    assert {"minutes", "goals_scored", "assists", "expected_goal_involvements", "ict_index"}.issubset(full.columns)
    from src import data_loader
    monkeypatch.setattr(data_loader, "RAW_CURRENT_DIR", paths.live_dir)
    loaded = data_loader.load_current_players()
    assert len(loaded) == len(full) and loaded["id"].is_unique
    assert loaded["team_name"].nunique() == 20
    assert loaded["now_cost"].between(3.5, 16).all()            # FPL tenths-of-a-million normalised to £m


def test_data_status_api_exposes_fallback_state(monkeypatch):
    from app import main as api
    ledger = load_status(StorePaths(live_dir=__import__("pathlib").Path("/nonexistent")))
    ledger["schedule_fallback"] = {"state": "stale", "filled": [], "conflicts": [{"home_team": "A"}]}
    monkeypatch.setattr(api, "load_status", lambda *a, **k: ledger)
    out = api.summarise_status()
    assert out["schedule_fallback"]["state"] == "stale" and len(out["schedule_fallback"]["conflicts"]) == 1


# ----------------------------------------------------------------- isolation

def test_refresh_into_a_temp_store_never_writes_the_real_data_store(paths):
    before = fingerprint()
    run_refresh(fetcher=fpl_ok(), paths=paths, use_openfootball=False)
    sched = _schedule(paths)
    run_refresh(fetcher=fpl_offline(openfootball_text(sched)), paths=paths)
    assert fingerprint() == before
    assert (paths.live_dir.parent / "openfootball" / "2026-27.txt").exists()   # cache stays inside the temp store


def test_automatic_refresh_is_disabled_for_the_test_process():
    from fastapi.testclient import TestClient
    from app.main import app
    from src.ingestion.auto_refresh import AUTO_REFRESH
    assert AUTO_REFRESH.trigger_if_stale("test") is False
    with TestClient(app) as client:
        assert client.get("/api/overview").status_code == 200
    assert AUTO_REFRESH.status()["state"] != "running" and AUTO_REFRESH._worker_thread is None
