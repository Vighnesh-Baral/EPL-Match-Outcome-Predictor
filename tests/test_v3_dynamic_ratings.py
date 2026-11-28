import pandas as pd
import pytest

from src.dynamic_ratings import calculate_elo, build_dynamic_team_outputs, rate_players
from src.season import current_season_label, season_directory_name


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
         "minutes": 900, "total_points": 60, "goals_scored": 6, "assists": 2, "expected_goal_involvements": 7.0, "ict_index": 80},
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
    assert {"Overall_Team_Strength", "Attacking_Strength", "Defensive_Strength", "Squad_Depth_Score"}.issubset(strength.columns)
    assert set(form["Squad"]) == {"Arsenal", "Chelsea"}
    assert form.set_index("Squad").loc["Arsenal", "Last_5"] == "W D W"


def test_season_helpers():
    assert current_season_label(pd.Timestamp("2026-11-28").to_pydatetime()) == "2026-27"
    assert current_season_label(pd.Timestamp("2027-02-01").to_pydatetime()) == "2026-27"
    assert season_directory_name("2026-27") == "2026_27"
    with pytest.raises(ValueError):
        season_directory_name("2026-28")
