import pandas as pd
import pytest

from src.dynamic_ratings import calculate_elo, build_dynamic_team_outputs, rate_players
from src.season import current_season_label, season_directory_name
from src import refresh


def sample_matches():
    return pd.DataFrame([
        {"Season": "2026-27", "Date": "2026-08-15", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "FTHG": 2, "FTAG": 0},
        {"Season": "2026-27", "Date": "2026-08-22", "HomeTeam": "Chelsea", "AwayTeam": "Arsenal", "FTHG": 1, "FTAG": 1},
        {"Season": "2026-27", "Date": "2026-08-29", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "FTHG": 3, "FTAG": 1},
    ])


def test_elo_updates_chronologically_and_returns_both_clubs():
    ratings = calculate_elo(sample_matches())
    assert set(ratings) == {"Arsenal", "Chelsea"}
    assert ratings["Arsenal"] > ratings["Chelsea"]


def test_player_rating_uses_minutes_confidence_and_position_groups():
    players = pd.DataFrame([
        {"id": 1, "player_name": "Forward A", "team_name": "Arsenal", "position_group": "FWD",
         "minutes": 900, "total_points": 110, "goals_scored": 10, "assists": 8, "expected_goal_involvements": 16.0, "ict_index": 150},
        {"id": 2, "player_name": "Forward B", "team_name": "Chelsea", "position_group": "FWD",
         "minutes": 90, "total_points": 10, "goals_scored": 1, "assists": 0, "expected_goal_involvements": 1.0, "ict_index": 10},
    ])
    rated = rate_players(players)
    assert rated["Player_Performance_Rating"].between(0, 100).all()
    assert rated.loc[rated["Player_ID"] == 1, "Player_Rating_Confidence"].iloc[0] == 1
    assert rated.loc[rated["Player_ID"] == 2, "Player_Rating_Confidence"].iloc[0] == pytest.approx(0.1)
    assert rated.loc[rated["Player_ID"] == 1, "Player_Performance_Rating"].iloc[0] > rated.loc[rated["Player_ID"] == 2, "Player_Performance_Rating"].iloc[0]


def test_dynamic_outputs_are_api_compatible_and_season_scoped():
    strength, form, players = build_dynamic_team_outputs(sample_matches(), pd.DataFrame(), ["Arsenal", "Chelsea"], "2026-27")
    assert set(strength["Squad"]) == {"Arsenal", "Chelsea"}
    assert {"Overall_Team_Strength", "Attacking_Strength", "Defensive_Strength", "Squad_Depth_Score",
            "W", "D", "L", "Pts", "Rk"}.issubset(strength.columns)
    assert set(form["Squad"]) == {"Arsenal", "Chelsea"}
    assert form.set_index("Squad").loc["Arsenal", "Last_5"] == "W D W"


def test_season_helpers():
    assert current_season_label(pd.Timestamp("2026-11-28").to_pydatetime()) == "2026-27"
    assert current_season_label(pd.Timestamp("2027-02-01").to_pydatetime()) == "2026-27"
    assert season_directory_name("2026-27") == "2026_27"
    with pytest.raises(ValueError):
        season_directory_name("2026-28")



def test_legacy_player_snapshot_uses_points_percentile_when_minutes_are_unavailable():
    players = pd.DataFrame([
        {"id": 1, "player_name": "Player A", "team_name": "Arsenal", "position_group": "MID", "total_points": 60},
        {"id": 2, "player_name": "Player B", "team_name": "Chelsea", "position_group": "MID", "total_points": 10},
    ])
    rated = rate_players(players)
    assert rated["Player_Performance_Rating"].nunique() == 2
    assert (rated["Player_Rating_Confidence"] == 1.0).all()
    assert rated.loc[rated["Player_ID"] == 1, "Player_Performance_Rating"].iloc[0] > rated.loc[rated["Player_ID"] == 2, "Player_Performance_Rating"].iloc[0]
    assert rated["Player_Rating_Basis"].str.contains("minutes unavailable").all()


def test_free_fpl_refresh_writes_rich_player_snapshot(tmp_path, monkeypatch):
    teams = [{"id": i, "name": f"Club {i}"} for i in range(1, 21)]
    elements = []
    for i in range(300):
        elements.append({
            "id": i + 1, "web_name": f"Player {i + 1}", "team": (i % 20) + 1,
            "element_type": (i % 4) + 1, "minutes": 900, "total_points": i,
            "event_points": i % 10, "now_cost": 50, "goals_scored": i % 5,
            "assists": i % 4, "clean_sheets": i % 3, "saves": i % 7,
            "bonus": i % 3, "expected_goals": "1.2", "expected_assists": "0.4",
            "expected_goal_involvements": "1.6", "expected_goals_conceded": "2.1",
            "ict_index": "20.0", "influence": "30.0", "creativity": "40.0",
            "threat": "50.0", "status": "a", "chance_of_playing_next_round": 100,
        })
    monkeypatch.setattr(refresh, "RAW_DATA_DIR", tmp_path)
    path = refresh.refresh_fpl({"teams": teams, "elements": elements}, season="2026-27")
    result = pd.read_csv(path)
    assert len(result) == 300
    assert result["id"].is_unique
    assert {"minutes", "goals_scored", "assists", "expected_goal_involvements", "ict_index"}.issubset(result.columns)



def test_api_cache_signature_changes_when_raw_snapshot_changes(tmp_path, monkeypatch):
    from app import main as api

    raw = tmp_path / "Raw"
    raw.mkdir()
    snapshot = raw / "fpl_live_players.csv"
    snapshot.write_text("id,minutes\\n1,90\\n", encoding="utf-8")
    monkeypatch.setattr(api, "RAW_DATA_DIR", raw)
    before = api._raw_data_signature()
    snapshot.write_text("id,minutes\\n1,180\\n", encoding="utf-8")
    after = api._raw_data_signature()
    assert before != after



def make_fpl_fixtures():
    clubs = [{"id": index, "name": f"Club {index}", "position": index,
              "played": 38, "win": 19, "draw": 0, "loss": 19, "points": 57}
             for index in range(1, 21)]
    fixtures = []
    fixture_id = 1
    for home in range(1, 21):
        for away in range(1, 21):
            if home == away:
                continue
            fixtures.append({
                "id": fixture_id, "event": (fixture_id - 1) // 10 + 1,
                "kickoff_time": "2026-08-01T12:00:00Z",
                "team_h": home, "team_a": away,
                "team_h_score": 1, "team_a_score": 0,
                "finished": True, "started": True,
            })
            fixture_id += 1
    return fixtures, clubs


def test_fpl_fixture_refresh_writes_full_verified_standings(tmp_path, monkeypatch):
    fixtures, clubs = make_fpl_fixtures()
    monkeypatch.setattr(refresh, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(refresh, "RAW_CURRENT_DIR", tmp_path / "2026_27")

    fixture_path, results_path, standings_path, score_crosschecks, summary_verified = refresh.refresh_fpl_fixtures(
        fixtures, clubs, season="2026-27"
    )
    canonical_fixtures = pd.read_csv(fixture_path)
    results = pd.read_csv(results_path)
    table = pd.read_csv(standings_path)

    assert len(canonical_fixtures) == 380
    assert len(results) == 380
    assert len(table) == 20
    assert score_crosschecks == 0
    assert summary_verified is True
    arsenal = table.set_index("Squad").loc["Club 1"]
    assert arsenal["MP"] == 38
    assert arsenal["W"] == 19
    assert arsenal["L"] == 19
    assert arsenal["Pts"] == 57
    assert arsenal["GD"] == 0


def test_fpl_fixture_refresh_rejects_partial_or_mismatched_table(tmp_path, monkeypatch):
    fixtures, clubs = make_fpl_fixtures()
    clubs[0]["played"] = 6
    monkeypatch.setattr(refresh, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(refresh, "RAW_CURRENT_DIR", tmp_path / "2026_27")

    with pytest.raises(ValueError, match="standings mismatch"):
        refresh.refresh_fpl_fixtures(fixtures, clubs, season="2026-27")
    assert not (tmp_path / "2026_27" / "fixtures.csv").exists()
    assert not (tmp_path / "2026_27" / "current_standings_2026_27.csv").exists()



def test_live_fpl_player_loader_prefers_validated_feed_and_normalizes_cost(tmp_path, monkeypatch):
    from src import data_loader
    from src.config import TEAMS_2026_27

    rows = []
    for index in range(300):
        rows.append({
            "id": index + 1,
            "player_name": f"Player {index + 1}",
            "team_name": TEAMS_2026_27[index % 20],
            "position_group": ["GK", "DEF", "MID", "FWD"][index % 4],
            "minutes": 900,
            "total_points": index,
            "event_points": index % 10,
            "now_cost": 62,
            "goals_scored": index % 4,
            "assists": index % 3,
        })
    live_path = tmp_path / "fpl_live_players.csv"
    pd.DataFrame(rows).to_csv(live_path, index=False)
    monkeypatch.setattr(data_loader, "RAW_CURRENT_DIR", tmp_path)

    loaded = data_loader.load_current_players()
    assert len(loaded) == 300
    assert loaded["id"].is_unique
    assert loaded["team_name"].nunique() == 20
    assert loaded["now_cost"].iloc[0] == pytest.approx(6.2)


def test_v3_team_adapter_preserves_v25_composite_rating_scale(tmp_path, monkeypatch):
    from src import team_strength_v3
    from src.season import current_season_label

    original = pd.DataFrame({
        "Squad": ["Arsenal", "Manchester City"],
        "Overall_Team_Strength": [83.2, 81.7],
        "MP": [10, 10], "W": [9, 8], "D": [0, 1], "L": [1, 1], "Pts": [27, 25],
    })
    form = pd.DataFrame({"Squad": ["Arsenal", "Manchester City"], "Last_5": ["W W W W W", "W W D W W"]})
    players = pd.DataFrame(columns=["Player_ID", "Club", "Position"])
    monkeypatch.setattr(team_strength_v3, "compute_v25_team_strength", lambda: (original.copy(), form.copy(), players.copy()))
    monkeypatch.setattr(team_strength_v3, "load_historical_matches", lambda: pd.DataFrame(
        columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "Season"]
    ))
    monkeypatch.setattr(team_strength_v3, "load_current_season_results", lambda: pd.DataFrame(
        columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "Season"]
    ))
    monkeypatch.setattr(team_strength_v3, "PROCESSED_DATA_DIR", tmp_path)

    strength, _, _ = team_strength_v3.compute_team_strength()
    indexed = strength.set_index("Squad")
    assert indexed.loc["Arsenal", "Overall_Team_Strength"] == pytest.approx(83.2)
    assert indexed.loc["Manchester City", "Overall_Team_Strength"] == pytest.approx(81.7)
    assert strength["Overall_Team_Strength"].max() < 100



def test_fpl_fixture_refresh_never_replaces_fuller_trusted_table_with_partial_results(tmp_path, monkeypatch):
    fixtures, clubs = make_fpl_fixtures()
    for fixture in fixtures:
        fixture["finished"] = False
        fixture["finished_provisional"] = False
        fixture["team_h_score"] = None
        fixture["team_a_score"] = None
    for club in clubs:
        club["played"] = 0
        club["win"] = 0
        club["draw"] = 0
        club["loss"] = 0
        club["points"] = 0

    raw_current = tmp_path / "2026_27"
    raw_current.mkdir(parents=True)
    pd.DataFrame([
        {"Squad": f"Club {index}", "MP": 10}
        for index in range(1, 21)
    ]).to_csv(raw_current / "current_standings_2026_27.csv", index=False)

    monkeypatch.setattr(refresh, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(refresh, "RAW_CURRENT_DIR", raw_current)

    with pytest.raises(ValueError, match="less complete than the last trusted standings snapshot"):
        refresh.refresh_fpl_fixtures(fixtures, clubs, season="2026-27")

    assert not (raw_current / "fixtures.csv").exists()
    assert not (raw_current / "match_results.csv").exists()
    assert not (raw_current / "current_standings_2026_27.csv").empty
    trusted = pd.read_csv(raw_current / "current_standings_2026_27.csv")
    assert (trusted["MP"] == 10).all()
