"""V2.7 release tests: fixture/matchday states, matchday API, PL Facts citations, branding and metadata."""
import glob
import json
import os
import re
from datetime import datetime, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.matchday_status import COMPLETED_MESSAGE, classify_fixtures, eligible_fixture_keys, matchday_states

NOW = datetime(2026, 8, 20, 12, 0, tzinfo=timezone.utc)
FUTURE, PAST = "2026-08-22", "2026-08-18"


def _sched(rows):
    return pd.DataFrame(rows, columns=["Matchday", "HomeTeam", "AwayTeam", "Status", "Date", "KickOff", "FTHG", "FTAG"])


def _state(rows, md=1):
    return matchday_states(_sched(rows), NOW)[md - 1]


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_completed_matchday_requires_every_score():
    s = _state([(1, "A", "B", "Completed", PAST, "15:00", 2, 1), (1, "C", "D", "Completed", PAST, "15:00", 0, 0)])
    assert s["state"] == "completed" and s["outstanding"] == 0 and s["eligible"] == 0


def test_partial_matchday_forecasts_only_unplayed_fixtures():
    rows = [(1, "A", "B", "Completed", PAST, "15:00", 2, 1), (1, "C", "D", "Scheduled", FUTURE, "15:00", None, None)]
    s = _state(rows)
    assert s["state"] == "partial" and s["eligible"] == 1 and s["completed"] == 1
    assert eligible_fixture_keys(1, _sched(rows), NOW) == {("C", "D")}


def test_upcoming_matchday():
    s = _state([(1, "A", "B", "Scheduled", FUTURE, "15:00", None, None)])
    assert s["state"] == "upcoming" and s["eligible"] == 1


def test_live_fixture_is_never_forecast_and_never_counts_as_played():
    rows = [(1, "A", "B", "Live", PAST, "15:00", None, None), (1, "C", "D", "Scheduled", FUTURE, "15:00", None, None)]
    s = _state(rows)
    assert s["state"] == "partial" and s["live"] == 1 and s["completed"] == 0
    assert eligible_fixture_keys(1, _sched(rows), NOW) == {("C", "D")}


def test_postponed_and_rescheduled_are_handled_separately():
    rows = [(1, "A", "B", "Completed", PAST, "15:00", 1, 1), (1, "C", "D", "Postponed", None, None, None, None),
            (1, "E", "F", "Rescheduled", FUTURE, "20:00", None, None)]
    s = _state(rows)
    assert s["state"] == "partial" and s["postponed"] == 1 and s["rescheduled"] == 1
    assert eligible_fixture_keys(1, _sched(rows), NOW) == {("E", "F")}


def test_completed_without_score_is_not_completed():
    s = _state([(1, "A", "B", "Completed", PAST, "15:00", None, None), (1, "C", "D", "Completed", PAST, "15:00", None, None)])
    assert s["state"] == "unavailable" and s["unverified_results"] == 2 and s["completed"] == 0
    assert "awaiting a confirmed result" in s["reason"]


def test_past_kickoff_without_status_update_is_not_forecast():
    rows = [(1, "A", "B", "Scheduled", PAST, "15:00", None, None)]
    assert classify_fixtures(_sched(rows), NOW)["fixture_state"].tolist() == ["awaiting_update"]
    assert _state(rows)["state"] == "unavailable"


def test_unscheduled_fixtures_are_not_forecast():
    rows = [(0, "A", "B", "Scheduled", None, None, None, None)]
    assert classify_fixtures(_sched(rows), NOW)["fixture_state"].tolist() == ["unscheduled"]


def test_all_38_matchdays_listed_and_message_exact():
    assert len(matchday_states(_sched([(1, "A", "B", "Scheduled", FUTURE, "15:00", None, None)]), NOW)) == 38
    assert COMPLETED_MESSAGE == ("This matchday has already been concluded. Please select a matchday with "
                                 "upcoming fixtures to view predictions.")


def test_api_matchday_status_is_consistent(client):
    j = client.get("/api/matchday-status").json()
    assert len(j["matchdays"]) == 38 and j["completed_message"] == COMPLETED_MESSAGE
    for m in j["matchdays"]:
        assert m["state"] in {"completed", "partial", "upcoming", "unavailable"}
        assert (m["state"] == "completed") == (m["fixtures"] > 0 and m["completed"] == m["fixtures"])
        assert (m["state"] == "unavailable") == (m["eligible"] == 0 and m["state"] != "completed" and m["fixtures"] > 0)


def test_api_matchday_returns_only_eligible_fixtures(client):
    states = client.get("/api/matchday-status").json()["matchdays"]
    classified = classify_fixtures()
    for m in states:
        r = client.get(f"/api/matchday/{m['matchday']}")
        if m["state"] == "completed":
            assert r.status_code == 400 and r.json()["detail"] == COMPLETED_MESSAGE
        elif m["state"] == "unavailable":
            assert r.status_code == 400 and r.json()["detail"] == m["reason"]
        else:
            assert r.status_code == 200
            got = {(f["home_team"], f["away_team"]) for f in r.json()["fixtures"]}
            g = classified[classified["Matchday"] == m["matchday"]]
            assert got == set(zip(g.loc[g["fixture_state"] == "upcoming", "HomeTeam"], g.loc[g["fixture_state"] == "upcoming", "AwayTeam"]))
            assert len(got) == m["eligible"]
            break   # one non-completed matchday is enough for the API round trip


def test_every_fact_has_https_source(client):
    j = client.get("/api/pl-facts").json()
    facts = j["facts"] if isinstance(j, dict) and "facts" in j else j
    assert facts
    for f in facts:
        srcs = f.get("sources") or []
        assert srcs, f.get("id")
        assert all(str(s.get("url") if isinstance(s, dict) else s).startswith("https://") for s in srcs), f.get("id")


def test_model_version_reports_production_v25_and_release(client):
    j = client.get("/api/model-version").json()
    assert j["production"]["version"] == "2.5.0" and j["production"]["status"] == "production"
    assert j["release"] == {"name": "PitchIQ", "version": "2.7.0"}
    assert app.version == "2.7.0" and app.title == "PitchIQ"


def test_version_metadata_is_consistent():
    root = os.path.dirname(os.path.dirname(__file__))
    assert open(os.path.join(root, "VERSION.txt")).readline().strip() == "PitchIQ 2.7.0"
    assert json.load(open(os.path.join(root, "frontend", "package.json")))["version"] == "2.7.0"


def test_public_pages_carry_no_version_numbers(client):
    version = re.compile(r"\b[vV]?[23]\.[0-9](\.[0-9])?\b")
    for path in ("/", "/matchday", "/table"):
        html = client.get(path).text
        assert "<title>PitchIQ</title>" in html, path
        assert not version.search(re.sub(r"<script.*?</script>|https?://\S+|/assets/\S+", "", html, flags=re.S)), path
    assert "pitchiq-automation-ui.js" not in client.get("/").text       # one authoritative status UI (React)
    assert client.get("/static/favicon.svg").status_code == 200


def test_built_bundle_has_source_cited_and_no_visible_version_labels():
    import re
    served = re.search(r'assets/(index-[^"]+\.js)', open("app/static/index.html", encoding="utf-8").read()).group(1)
    js = open(f"app/static/assets/{served}", encoding="utf-8").read()     # the bundle index.html actually loads
    assert "Source cited" in js and "Premier League coverage" in js and "2026 / 27 season snapshot" not in js and "Partially verified" not in js and "Partially Verified" not in js
    for label in ("PITCHIQ / 2.7", "v2.5 ensemble", "season-chip", "user-avatar", "Snapshot ·", "LAST DATA SNAPSHOT",
                  "2026/27 DATA SNAPSHOT"):
        assert label not in js, label


def test_homepage_cards_route_to_their_own_pages():
    """Each homepage card passes its destination; only the generic workspace CTAs go to Overview."""
    src = open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "src", "main.jsx"), encoding="utf-8").read()
    for label, page in (("Open match predictor", "Match predictor"), ("Explore team ratings", "Team intelligence"),
                        ("Explore player data", "Player intelligence"),
                        ("See the methodology in the workspace", "Model performance")):
        assert f"onEnter('{page}')}}>{label}" in src, label
    assert "onClick={onEnter}" not in src           # no CTA may fall through to the Overview default
    assert "routeFromHash" in src and "popstate" in src


def test_pl_stats_reconciliation_treats_live_matches_as_pending():
    from src.stats.pl_stats import reconcile
    import src.stats.pl_stats as ps
    pl = pd.DataFrame({"Club": ["Arsenal", "Chelsea"], "goals_scored": [3, 1]})
    res = pd.DataFrame({"HomeTeam": ["Arsenal"], "AwayTeam": ["Chelsea"], "FTHG": [2], "FTAG": [1]})
    orig = ps._clubs_in_unfinished_matches
    try:
        ps._clubs_in_unfinished_matches = lambda: set()
        assert reconcile(pl, res)["unexplained"] == {"Arsenal": -1}            # a real discrepancy is still caught
        ps._clubs_in_unfinished_matches = lambda: {"Arsenal"}
        r = reconcile(pl, res)
        assert r["ok"] and r["pending_live_or_unconfirmed"] == ["Arsenal"]
    finally:
        ps._clubs_in_unfinished_matches = orig


def test_dynamic_strength_marks_shot_components_not_current(client):
    j = client.get("/api/team-strength-history", params={"team": "Arsenal"})
    if j.status_code == 404:
        pytest.skip("no strength snapshots generated in this checkout")
    j = j.json()
    latest, cs = j["latest"], j["component_status"]
    assert cs["Attack"]["current"] and cs["Attack"]["updated_through"] == latest["Date"]
    # current-season feed has no shot data, so these may never be reported as current for a 2026/27 date
    if latest["Date"] >= "2026-07-01":
        assert not cs["Midfield_Control"]["current"] and not cs["Goalkeeping"]["current"]
        assert cs["Midfield_Control"]["updated_through"] < "2026-07-01"


def test_team_detail_states_goalkeeping_input_is_static(client):
    fresh = client.get("/api/teams/Arsenal").json()["component_freshness"]
    assert fresh["attack"]["current"] and fresh["defence"]["current"]
    assert fresh["goalkeeping"]["current"] is False


def test_v27_experiment_prepares_quality_checked_data():
    from src.data_loader import load_historical_matches
    from src.v27.data import prepare
    raw = load_historical_matches()
    matches, table, quarantine = prepare(write_quarantine=False)
    assert len(matches) == len(raw) == len(table)
    for r in quarantine.itertuples():
        row = matches[(matches["Date"] == r.Date) & (matches["HomeTeam"] == r.HomeTeam) & (matches["AwayTeam"] == r.AwayTeam)]
        assert row[r.columns.split(",")].isna().all(axis=None)       # set to missing, never repaired
    assert not ((matches["HST"] > matches["HS"]) | (matches["AST"] > matches["AS"])).any()
