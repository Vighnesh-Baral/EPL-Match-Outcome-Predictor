"""V2.7: data quality, provenance, dynamic strength, histories, PL Stats / PL Facts, API recovery, prediction compatibility."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.intel_routes as intel
import app.main as main
from src.config import RAW_DATA_DIR
from src.quality import audit, clean, provenance
from src.ratings.players import build_player_ratings
from src.stats.pl_stats import rank_rows
from src.v27 import dynamic_strength as ds
from src.v27 import history

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)


# ---- data quality, cleaning, provenance -------------------------------------------------------------
def test_audit_finds_the_known_defect_and_no_leakage():
    res = audit.run(include_cross_source=True, include_leakage=True)
    assert set(res["summary"]) == {"error", "warning", "info", "ok"}
    leak = [r for r in res["findings"] if r["area"] == "leakage"]
    assert leak and all(r["severity"] == "ok" for r in leak), "behavioural leakage check must pass"
    assert any(r["check"] == "shots_on_target_exceed_shots" and r["count"] == 1 for r in res["findings"])


def test_cleaning_quarantines_without_touching_raw_files():
    raw = sorted((RAW_DATA_DIR / "match_results").glob("season-*.csv"))
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in raw]
    cleaned, quarantine = clean.clean_historical()
    assert len(quarantine) >= 1 and {"rule", "original"} <= set(quarantine.columns)
    bad = quarantine.iloc[0]
    row = cleaned[(cleaned["Date"] == bad["Date"]) & (cleaned["HomeTeam"] == bad["HomeTeam"])].iloc[0]
    assert pd.isna(row["AST"]) or pd.isna(row["AS"])            # impossible value removed, not 'repaired'
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in raw] == before


def test_manifest_hashes_match_files_and_never_invent_timestamps():
    m = provenance.build()
    assert m["files"], "manifest is empty"
    for e in m["files"][:10]:
        assert hashlib.sha256((ROOT / e["file"]).read_bytes()).hexdigest() == e["sha256"]
        assert e["source"] and e["url"].startswith("http")
        assert e.get("retrieved_at_in_file") in (None, "") or "-" in str(e["retrieved_at_in_file"])      # only ever a date really found in the file


# ---- player ratings: price must not matter -----------------------------------------------------------
def _players(n=40):
    rng = np.random.default_rng(3)
    rows = []
    for i in range(n):
        mins = 0 if i < 5 else int(rng.integers(300, 900))
        rows.append({"id": i + 1, "player_name": f"P{i}", "team_name": "Arsenal", "position_group": "FWD", "total_points": 5,
                     "event_points": 0, "now_cost": 5.0 + (i % 7), "minutes": mins,
                     "expected_goals": float(rng.uniform(.1, .6)) * mins / 90, "goals_scored": int(rng.integers(0, 6)) if mins else 0,
                     "threat": float(rng.uniform(50, 300)) if mins else 0, "expected_assists": float(rng.uniform(.05, .3)) * mins / 90,
                     "assists": int(rng.integers(0, 4)) if mins else 0, "creativity": float(rng.uniform(30, 200)) if mins else 0})
    return pd.DataFrame(rows)


def test_ratings_are_independent_of_price():
    a = _players()
    b = a.copy()
    b["now_cost"] = b["now_cost"].iloc[::-1].to_numpy() * 3
    ra, rb = build_player_ratings(a, prior=pd.DataFrame()), build_player_ratings(b, prior=pd.DataFrame())
    cols = ["Rating", "Z_Attack", "Z_Creativity", "Rating_Confidence"]
    pd.testing.assert_frame_equal(ra[cols].reset_index(drop=True), rb[cols].reset_index(drop=True))


def test_players_without_minutes_are_unrated_not_defaulted():
    r = build_player_ratings(_players(), prior=pd.DataFrame())
    zero = r[r["Minutes_Current"] == 0]
    assert len(zero) == 5 and zero["Rating"].isna().all() and (zero["Rating_Basis"] == "Unrated").all() and (zero["Rating_Confidence"] == 0).all()
    assert not r.loc[r["Rated"], "Rating"].isna().any()


# ---- dynamic team strength ---------------------------------------------------------------------------
def _toy_matches():
    teams = ["A", "B", "C", "D"]
    rng = np.random.default_rng(0)
    rows, d = [], pd.Timestamp("2022-08-06")
    for week in range(30):
        order = rng.permutation(teams)
        for i in (0, 2):
            rows.append({"Date": d + pd.Timedelta(days=7 * week), "HomeTeam": order[i], "AwayTeam": order[i + 1],
                         "FTHG": int(rng.poisson(1.6)), "FTAG": int(rng.poisson(1.1)), "HS": 13, "AS": 10, "HST": 5, "AST": 4})
    return pd.DataFrame(rows)


def test_dynamic_features_use_only_earlier_matches():
    m = _toy_matches()
    f1, _ = ds.run(m)
    m2 = m.copy()
    last = m2["Date"].max()
    m2.loc[m2["Date"] == last, ["FTHG", "FTAG"]] = [9, 9]            # change the final day's results only
    f2, _ = ds.run(m2)
    pd.testing.assert_frame_equal(f1, f2)                              # pre-match features cannot see their own result
    first_day = m["Date"].min()
    m3 = m.copy(); m3.loc[m3["Date"] == m3["Date"].iloc[5], ["FTHG", "FTAG"]] = [7, 0]
    f3, _ = ds.run(m3)
    cut = m3["Date"].iloc[5]
    pd.testing.assert_frame_equal(f1[f1["Date"] <= cut].reset_index(drop=True), f3[f3["Date"] <= cut].reset_index(drop=True))


def test_same_day_results_do_not_leak_between_fixtures_of_one_date():
    m = _toy_matches()
    f, _ = ds.run(m)
    day = f[f["Date"] == m["Date"].iloc[0]]
    assert (day[["h_dyn_att", "h_dyn_def", "a_dyn_att", "a_dyn_def"]].abs().to_numpy() == 0).all()      # first day: nothing known yet


def test_winning_raises_attack_and_snapshots_are_retained_and_sorted():
    m = _toy_matches()
    m.loc[m["HomeTeam"] == "A", "FTHG"] = 4
    m.loc[m["AwayTeam"] == "A", "FTAG"] = 4
    _, snaps = ds.run(m, snapshots=True)
    a = snaps[snaps["Team"] == "A"]
    assert a["Attack"].iloc[-1] > 0 and a["Date"].is_monotonic_increasing and a["Matches_In_Model"].iloc[-1] == 30
    assert set(snaps["Season"]) == {"2022-23"}


def test_missing_shot_data_leaves_shot_state_untouched():
    m = _toy_matches().drop(columns=["HS", "AS", "HST", "AST"])
    _, snaps = ds.run(m, snapshots=True)
    assert (snaps["Matches_With_Shot_Data"] == 0).all() and (snaps["Midfield_Control"] == 0).all() and (snaps["Goalkeeping"] == 0).all()


def test_season_carry_shrinks_ratings():
    eng = ds.DynamicStrength()
    eng.start_season("2022-23")
    for _ in range(20):
        eng.update("A", "B", 4, 0)
    before = eng.t["A"].att
    eng.start_season("2023-24")
    assert eng.t["A"].att == pytest.approx(before * ds.CARRY)


# ---- append-only histories -----------------------------------------------------------------------------
def _fake_players(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def test_availability_log_is_append_only_and_records_changes_and_recoveries(tmp_path):
    csv, log = tmp_path / "p.csv", tmp_path / "log.csv"
    base = {"player_id": 1, "player_name": "X", "Club": "Arsenal", "Position": "MID", "status": "i", "news": "Knee - back 20 Dec",
            "chance_of_playing_next_round": 0.0, "chance_of_playing_this_round": 0.0}
    ok = {"player_id": 2, "player_name": "Y", "Club": "Arsenal", "Position": "DEF", "status": "a", "news": "",
          "chance_of_playing_next_round": np.nan, "chance_of_playing_this_round": np.nan}
    _fake_players(csv, [base, ok])
    assert history.update_availability_log(csv, "2026-12-01T00:00:00Z", log) == 1
    assert history.update_availability_log(csv, "2026-12-01T06:00:00Z", log) == 0            # unchanged -> nothing appended
    _fake_players(csv, [{**base, "chance_of_playing_next_round": 50.0, "status": "d"}, ok])
    assert history.update_availability_log(csv, "2026-12-02T00:00:00Z", log) == 1
    _fake_players(csv, [{**base, "status": "a", "news": "", "chance_of_playing_next_round": np.nan}, ok])
    assert history.update_availability_log(csv, "2026-12-09T00:00:00Z", log) == 1            # recovery recorded
    out = pd.read_csv(log)
    assert list(out["status"]) == ["i", "d", "a"] and list(out["logged_at"]) == sorted(out["logged_at"])


def test_strength_snapshots_append_only_and_idempotent(tmp_path):
    path = tmp_path / "snap.csv"
    n1 = history.update_strength_snapshots(path)
    first = path.read_text()
    assert n1 > 5000 and history.update_strength_snapshots(path) == 0
    assert path.read_text() == first


def test_refresh_hook_failure_cannot_break_record_after_refresh(monkeypatch):
    monkeypatch.setattr(history, "update_availability_log", lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(history, "update_strength_snapshots", lambda *a, **k: 0)
    res = history.record_after_refresh("2026-12-06T00:00:00Z")
    assert str(res["availability_rows"]).startswith("failed") and res["strength_snapshot_rows"] == 0


# ---- PL Stats / PL Facts -----------------------------------------------------------------------------
def test_rank_rows_uses_competition_ranking_and_keeps_ties_at_the_cutoff():
    df = pd.DataFrame({"n": list("abcdefg"), "v": [10, 8, 8, 6, 6, 6, 1]})
    out = rank_rows(df, "v", [("v", False), ("n", True)], n=4)
    assert list(out["rank"]) == [1, 2, 2, 4, 4, 4] and out["tied"].tolist() == [False, True, True, True, True, True]


def test_pl_stats_payload_is_reconciled_and_ranked(client):
    d = client.get("/api/pl-stats").json()
    assert d["meta"]["reconciliation"]["ok"] and d["league"]["matches"] > 0
    assert d["league"]["home_wins"] + d["league"]["draws"] + d["league"]["away_wins"] == d["league"]["matches"]
    goals = next(b for sec in d["boards"].values() for b in sec if b["title"] == "Top goalscorers")
    vals = [r["value"] for r in goals["rows"]]
    assert vals == sorted(vals, reverse=True) and goals["rows"][0]["rank"] == 1 and all(r["name"] and r["club"] for r in goals["rows"])
    assert d["meta"]["data_through"] and d["meta"]["players_fetched_at"]


def test_pl_facts_are_sourced_and_data_checks_pass(client):
    d = client.get("/api/pl-facts").json()
    assert d["counts"]["failed"] == 0 and d["counts"]["verified_against_data"] >= 5
    for f in d["facts"]:
        assert f["headline"] and f["verification"]["status"]
        if f["kind"] == "record":
            assert f["sources"] and all(s["url"].startswith("https://") for s in f["sources"])


def test_intelligence_endpoints_recover_cleanly_from_failures(client, monkeypatch):
    intel._cache.clear()
    monkeypatch.setattr(intel, "get_pl_stats", lambda: (_ for _ in ()).throw(FileNotFoundError(2, "missing", "players.csv")))
    r = client.get("/api/pl-stats")
    assert r.status_code == 503 and "players.csv" in r.json()["detail"]
    monkeypatch.setattr(intel, "get_pl_stats", lambda: (_ for _ in ()).throw(ValueError("bad table")))
    assert client.get("/api/pl-stats").status_code == 500
    monkeypatch.undo()
    intel._cache.clear()
    assert client.get("/api/pl-stats").status_code == 200                     # recovers without a restart
    assert client.get("/api/health").status_code == 200                       # other routes unaffected


def test_availability_and_strength_history_endpoints(client):
    a = client.get("/api/availability").json()
    assert a["counts"] and "not confirmed lineups" in a["note"]
    assert client.get("/api/team-strength-history?team=Arsenal").status_code in (200, 404)
    assert client.get("/api/team-strength-history?team=Nonexistent FC").status_code == 404


# ---- production compatibility ---------------------------------------------------------------------------
def test_production_engine_is_still_v25_and_probabilities_ignore_the_new_ratings(client):
    v = client.get("/api/model-version").json()
    assert v["production"]["version"].startswith("2.5") if isinstance(v.get("production"), dict) else str(v).count("2.5") >= 1
    body = client.get("/api/overview").json()
    prod = [m for m in body["test_metrics"] if m["is_production"]]
    assert len(prod) == 1 and body["evaluation"]["test_matches"] == 760
    p1 = client.post("/api/predict", json={"home_team": "Arsenal", "away_team": "Manchester City"}).json()
    data = main.get_data()
    perturbed = data["strength"].copy()
    for col in ("Overall_Team_Strength", "Attacking_Strength", "Defensive_Strength"):
        perturbed[col] = perturbed[col].iloc[::-1].to_numpy()
    from src.predict import predict_match
    p2 = predict_match("Arsenal", "Manchester City", perturbed, data["form"], data["matches"], data["model_bundle"])
    assert p2["probabilities"] == p1["probabilities"]
