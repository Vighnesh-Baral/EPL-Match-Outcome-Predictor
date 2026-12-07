"""Automated-ingestion tests: validation, derived standings, retention, rollback, regression guard."""
import json

import pandas as pd
import pytest

from src.ingestion import fpl as fplp
from src.ingestion.refresh import run_refresh
from src.ingestion.store import StorePaths, load_status
from src.ingestion.validation import (build_standings, compare_results, guard_against_regression, validate_fixtures,
                                      validate_players, validate_standings)
from tests.fpl_factory import make_bootstrap, make_fetcher, make_fixtures


@pytest.fixture()
def paths(tmp_path):
    return StorePaths(live_dir=tmp_path / "live", backup_dir=tmp_path / "backup")


def _parsed(finished=10, **kw):
    boot = make_bootstrap()
    names = fplp.parse_teams(boot).set_index("fpl_team_id")["Squad"].to_dict()
    return fplp.parse_fixtures(make_fixtures(finished, **kw), names), boot


def _snapshot_bytes(paths):
    return {p.name: p.read_bytes() for p in sorted(paths.live_dir.glob("*.csv"))}


def test_fpl_names_normalise_to_the_20_configured_clubs():
    from src.config import TEAMS_2026_27
    teams = fplp.parse_teams(make_bootstrap())
    assert set(teams["Squad"]) == set(TEAMS_2026_27) and len(teams) == 20


def test_complete_schedule_passes_validation_and_counts_are_right():
    fx, _ = _parsed(10)
    rep = validate_fixtures(fx)
    assert rep.ok, rep.errors
    assert rep.info == {"fixtures": 380, "finished": 100, "unscheduled": 0}


@pytest.mark.parametrize("mutate,needle", [
    (lambda f: f.iloc[:-1], "380"),
    (lambda f: pd.concat([f.iloc[:-1], f.iloc[[0]]], ignore_index=True), "Duplicate"),
])
def test_incomplete_or_duplicated_schedules_are_rejected(mutate, needle):
    fx, _ = _parsed(10)
    rep = validate_fixtures(mutate(fx))
    assert not rep.ok and any(needle in e for e in rep.errors)


def test_missing_club_and_bad_scores_are_rejected():
    fx, _ = _parsed(10)
    bad = fx.copy()
    bad.loc[bad["HomeTeam"] == "Arsenal", "HomeTeam"] = "Leicester"
    assert not validate_fixtures(bad).ok
    bad = fx.copy()
    bad.loc[0, "FTHG"] = float("nan")
    assert any("no score" in e for e in validate_fixtures(bad).errors)


def test_player_table_validation():
    boot = make_bootstrap()
    assert validate_players(fplp.parse_players(boot)).ok
    thin = fplp.parse_players(make_bootstrap(gk_per_club=1))
    assert any("goalkeeper" in e for e in validate_players(thin).errors)
    assert not validate_players(fplp.parse_players(boot).iloc[:200]).ok


def test_standings_are_derived_correctly_and_pass_invariants():
    fx, _ = _parsed(10)
    table = build_standings(fx)
    assert validate_standings(table).ok and (table["MP"] == 10).all()
    arsenal = fx[fx["Finished"] & ((fx["HomeTeam"] == "Arsenal") | (fx["AwayTeam"] == "Arsenal"))]
    pts = sum((3 if (r.FTHG > r.FTAG) == (r.HomeTeam == "Arsenal") and r.FTHG != r.FTAG else 1 if r.FTHG == r.FTAG else 0)
              for r in arsenal.itertuples())
    assert int(table.loc[table["Squad"] == "Arsenal", "Pts"].iloc[0]) == pts
    assert list(table["Rk"]) == list(range(1, 21))
    keys = list(zip(-table["Pts"], -table["GD"], -table["GF"]))
    assert keys == sorted(keys)


def test_regression_guard_blocks_older_standings():
    new = build_standings(_parsed(5)[0])
    old = build_standings(_parsed(10)[0])
    assert not guard_against_regression(new, old).ok
    assert guard_against_regression(old, new).ok and guard_against_regression(old, None).ok


def test_cross_source_conflicts_are_counted():
    fx, _ = _parsed(2)
    other = fx[fx["Finished"]][["HomeTeam", "AwayTeam", "FTHG", "FTAG"]].copy()
    assert compare_results(fx, other).info["conflicts"] == 0
    other.loc[other.index[:5], "FTHG"] += 1
    rep = compare_results(fx, other)
    assert rep.info["conflicts"] == 5 and not rep.ok


def test_successful_refresh_publishes_all_files_and_status(paths):
    status = run_refresh(fetcher=make_fetcher(10), paths=paths, use_openfootball=False)
    assert status["overall"] in {"ok", "degraded"} and status["sources"]["fpl_fixtures"]["status"] == "ok"
    standings = pd.read_csv(paths.live_dir / "current_standings_2026_27.csv")
    assert len(standings) == 20 and (standings["MP"] == 10).all()
    assert len(pd.read_csv(paths.live_dir / "schedule_2026_27.csv")) == 380
    assert len(pd.read_csv(paths.live_dir / "match_results_2026_27.csv")) == 100
    assert len(pd.read_csv(paths.live_dir / "fpl_players_full_2026_27.csv")) == 20 * 22
    s = status["sources"]
    assert s["fpl_fixtures"]["fetched_at"] == "2026-11-30T10:00:00+00:00" and s["fpl_fixtures"]["records"] == 380
    assert s["fpl_fixtures"]["source_data_through"] is not None and s["standings"]["status"] == "ok"
    assert json.loads((paths.live_dir / "refresh_status.json").read_text())["sources"]["fpl_players"]["records"] == 440


def test_failed_refresh_keeps_the_last_valid_snapshot_and_last_success_time(paths):
    run_refresh(fetcher=make_fetcher(10), paths=paths, use_openfootball=False)
    before = _snapshot_bytes(paths)
    ok_time = load_status(paths)["sources"]["fpl_fixtures"]["last_success_at"]
    status = run_refresh(fetcher=make_fetcher(fail=True), paths=paths, use_openfootball=False)
    assert status["overall"] == "failed" and status["sources"]["fpl_fixtures"]["status"] == "failed"
    assert status["sources"]["fpl_fixtures"]["last_success_at"] == ok_time
    assert "simulated outage" in status["sources"]["fpl_fixtures"]["error"]
    assert _snapshot_bytes(paths) == before


def test_partial_data_never_replaces_a_more_complete_table(paths):
    run_refresh(fetcher=make_fetcher(10), paths=paths, use_openfootball=False)
    before = _snapshot_bytes(paths)
    status = run_refresh(fetcher=make_fetcher(6), paths=paths, use_openfootball=False)
    assert status["sources"]["standings"]["status"] == "failed"
    assert any("not replaced" in m for m in status["messages"])
    assert _snapshot_bytes(paths) == before
    run_refresh(fetcher=make_fetcher(11), paths=paths, use_openfootball=False)
    assert (pd.read_csv(paths.live_dir / "current_standings_2026_27.csv")["MP"] == 11).all()


def test_invalid_schedule_from_the_api_is_rejected(paths):
    run_refresh(fetcher=make_fetcher(10), paths=paths, use_openfootball=False)
    before = _snapshot_bytes(paths)
    status = run_refresh(fetcher=make_fetcher(fixtures=make_fixtures(12)[:-3]), paths=paths, use_openfootball=False)
    assert status["sources"]["fpl_fixtures"]["status"] == "failed" and _snapshot_bytes(paths) == before


def test_publish_is_rolled_back_when_post_write_verification_fails(paths):
    run_refresh(fetcher=make_fetcher(10), paths=paths, use_openfootball=False)
    before = _snapshot_bytes(paths)

    def boom():
        raise ValueError("loader rejected the new files")
    status = run_refresh(fetcher=make_fetcher(12), paths=paths, use_openfootball=False, verify=boom)
    assert any("rolled back" in m for m in status["messages"])
    assert _snapshot_bytes(paths) == before


def test_score_conflict_with_openfootball_blocks_the_candidate(paths, tmp_path, monkeypatch):
    monkeypatch.setattr("src.data_sources.openfootball.OPENFOOTBALL_DIR", tmp_path / "of_cache")
    lines = ["= Premier League 2026/27", "# Matches 380", ""]
    fx, _ = _parsed(1)
    lines += ["▪ Matchday 1", "  Sat Aug 22"]
    for r in fx[fx["Matchday"] == 1].itertuples():
        lines.append(f"    15:00  {r.HomeTeam} v {r.AwayTeam}  {int(r.FTHG) + 1}-{int(r.FTAG)} (0-0)")
    for r in fx[fx["Matchday"] > 1].itertuples():
        lines += ["▪ Matchday %d" % r.Matchday, "  Sat Sep 12", f"    15:00  {r.HomeTeam} v {r.AwayTeam}"]
    status = run_refresh(fetcher=make_fetcher(1, openfootball_text="\n".join(lines)), paths=paths)
    assert status["sources"]["fpl_fixtures"]["status"] == "failed"
    assert not (paths.live_dir / "current_standings_2026_27.csv").exists()


def test_status_ledger_starts_honest_when_never_refreshed(paths):
    s = load_status(paths)
    assert s["overall"] == "never_refreshed" and s["sources"]["fpl_fixtures"]["fetched_at"] is None


def test_readable_error_messages():
    from src.ingestion.http_client import describe_error
    msg = describe_error("https://fantasy.premierleague.com/api/x", RuntimeError("HTTPSConnectionPool Max retries exceeded NameResolutionError"))
    assert "unreachable" in msg and "Max retries" not in msg


def test_rollback_removes_files_created_by_a_failed_transaction(paths):
    from src.ingestion.store import write_transaction
    existing = paths.live_dir / "existing.csv"
    paths.live_dir.mkdir(parents=True, exist_ok=True)
    existing.write_text("value\nold\n", encoding="utf-8")

    def boom():
        raise ValueError("verification failed")

    with pytest.raises(ValueError, match="verification failed"):
        write_transaction({"existing.csv": pd.DataFrame({"value": ["new"]}),
                           "new_first_time_file.csv": pd.DataFrame({"value": [1]})}, paths, boom)
    assert existing.read_text(encoding="utf-8") == "value\nold\n"
    assert not (paths.live_dir / "new_first_time_file.csv").exists()
