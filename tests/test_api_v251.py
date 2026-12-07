"""API regression tests: data status honesty, manual refresh guards, evaluation-metric availability."""
import json

import pytest
from fastapi.testclient import TestClient

import app.main as main
from src.engine import evaluation


@pytest.fixture()
def client():
    return TestClient(main.app)


def test_data_status_never_invents_timestamps(client):
    body = client.get("/api/data-status").json()
    assert {s["key"] for s in body["sources"]} == {"fpl_fixtures", "fpl_players", "openfootball", "standings"}
    for src in body["sources"]:
        if src["freshness"] == "never_refreshed":
            assert src["fetched_at"] is None and src["last_success_at"] is None
        assert src["status"] in {"ok", "failed", "retained", "never_refreshed"}
    assert body["refresh"]["manual_available"] is True


def test_overview_reports_actual_evaluation_metrics(client):
    o = client.get("/api/overview").json()
    assert o["evaluation"]["available"] is True and o["evaluation"]["test_matches"] == 760
    prod = [m for m in o["test_metrics"] if m["is_production"]]
    assert len(prod) == 1
    for key in ("accuracy", "log_loss", "brier_score", "home_recall", "draw_recall", "away_recall"):
        assert prod[0][key] is not None
    assert abs(prod[0]["log_loss"] - 1.0091) < 5e-4
    assert "data_status" in o


def test_missing_or_corrupt_evaluation_report_is_explicit_not_blank(client, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "REPORT", tmp_path / "nope.json")
    o = client.get("/api/overview").json()
    assert o["evaluation"]["available"] is False and "final_eval" in o["evaluation"]["reason"] and o["test_metrics"] == []
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    monkeypatch.setattr(evaluation, "REPORT", bad)
    assert client.get("/api/overview").json()["evaluation"]["available"] is False
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps({"metrics": {"x production recipe": {"accuracy": 0.5}}, "n_matches": 1}))
    monkeypatch.setattr(evaluation, "REPORT", partial)
    assert client.get("/api/overview").json()["evaluation"]["available"] is False


def test_metrics_do_not_depend_on_the_model_artifact():
    from src.engine.production import _test_metrics_for_ui
    assert len(_test_metrics_for_ui()) >= 10


def test_manual_refresh_is_token_guarded_and_rate_limited(client, monkeypatch):
    calls = []

    def fake_run(**kwargs):
        calls.append(1)
        return {"overall": "ok", "messages": [], "committed_files": []}
    monkeypatch.setattr("src.ingestion.refresh.run_refresh", fake_run)
    monkeypatch.setattr(main, "_last_refresh_started", 0.0)
    monkeypatch.setenv("PITCHIQ_REFRESH_TOKEN", "secret")
    assert client.post("/api/refresh").status_code == 403
    assert client.post("/api/refresh", headers={"X-Refresh-Token": "wrong"}).status_code == 403
    ok = client.post("/api/refresh", headers={"X-Refresh-Token": "secret"})
    assert ok.status_code == 200 and ok.json()["overall"] == "ok" and calls == [1]
    assert client.post("/api/refresh", headers={"X-Refresh-Token": "secret"}).status_code == 429
    assert calls == [1]


def test_players_endpoint_filters_and_has_no_blank_ratings(client):
    body = client.get("/api/players?club=Arsenal&limit=100").json()
    assert body["count"] > 20 and all(p["Club"] == "Arsenal" for p in body["players"])
    assert all((p["Rating"] is not None or p["Rating_Basis"] == "Unrated") and p["Rating_Basis"] and p["Confidence_Label"] for p in body["players"])
    gk = client.get("/api/players?position=GK&limit=50").json()["players"]
    assert gk and all(p["Position"] == "GK" for p in gk)
    vals = [p["Rating"] for p in gk if p["Rating"] is not None]
    assert vals == sorted(vals, reverse=True)
    assert client.get("/api/players?q=haaland").json()["count"] >= 1


def test_team_detail_exposes_component_breakdown_and_roster_ratings(client):
    body = client.get("/api/teams/Arsenal").json()
    for key in ("Perf_Attack", "Squad_Attack", "Rating_Confidence", "Overall_Team_Strength"):
        assert key in body["team"]
    assert body["players"] and {"Rating", "Rating_Confidence", "Rating_Basis"} <= set(body["players"][0])


def test_matchday_fixtures_carry_dates_when_known(client):
    states = client.get("/api/matchday-status").json()["matchdays"]
    n = next(m["matchday"] for m in states if m["state"] == "upcoming" and m["fixtures"] == 10)
    md = client.get(f"/api/matchday/{n}").json()
    assert md["matchday"] == n and len(md["fixtures"]) == 10
    assert all(f.get("date") for f in md["fixtures"])
    assert client.get("/api/matchday/0").status_code == 400


def test_simulator_follows_the_schedule_not_a_hard_coded_matchday(tmp_path, monkeypatch):
    """Remaining fixtures must equal 38 minus matches played, for any matchday."""
    import src.season_simulator as sim
    from src.ingestion.refresh import run_refresh
    from src.ingestion.store import StorePaths
    from tests.fpl_factory import make_fetcher
    paths = StorePaths(live_dir=tmp_path / "live", backup_dir=tmp_path / "bk")
    run_refresh(fetcher=make_fetcher(14), paths=paths, use_openfootball=False)
    monkeypatch.setattr(sim, "SCHEDULE_PATH", paths.live_dir / "schedule_2026_27.csv")
    monkeypatch.setattr(sim, "STANDINGS_PATH", paths.live_dir / "current_standings_2026_27.csv")
    remaining = sim.load_remaining_fixtures()
    assert len(remaining) == 380 - 140 and remaining["Matchday"].min() == 15


def test_data_status_exposes_source_provenance_and_refresh_cadence(client):
    body = client.get("/api/data-status").json()
    assert body["auto_refresh"]["enabled"] is True
    assert body["auto_refresh"]["normal_interval_seconds"] == 3 * 60 * 60
    assert body["auto_refresh"]["matchday_interval_seconds"] == 30 * 60
    dynamic = {source["key"]: source for source in body["sources"]}
    assert dynamic["fpl_fixtures"]["source_type"] == "live"
    assert dynamic["standings"]["source_type"] == "derived"
    assert dynamic["openfootball"]["source_type"] == "cross_check"
    assert all(source.get("purpose") for source in body["sources"] + body["static_sources"])
    assert {source["key"] for source in body["static_sources"]} == {
        "fbref_squad_statistics", "prior_season_player_statistics", "model_evaluation_report"
    }
    all_sources = dynamic | {source["key"]: source for source in body["static_sources"]}
    assert len(all_sources) == 7
    assert all(source.get("source_type") and source.get("purpose") for source in all_sources.values())
    assert all("last_pulled_label" in source for source in all_sources.values())
    assert all_sources["fbref_squad_statistics"]["last_pulled_at"] is None
    assert all_sources["model_evaluation_report"]["last_pulled_label"] == "Report generated"
