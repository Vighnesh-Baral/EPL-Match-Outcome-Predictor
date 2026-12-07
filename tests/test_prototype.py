import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app, get_data
from src.config import SEASON_SAMPLE_WEIGHTS, TEAMS_2026_27
from src.h2h import get_head_to_head
from src.historical_model import (
    FEATURE_COLUMNS,
    build_historical_features,
    load_historical_matches,
    season_sample_weights,
)
from src.engine.production import load_or_train_model
from src.predict import predict_match
from src.team_strength import compute_team_strength


def _completed_results():
    from src.config import RAW_CURRENT_DIR, standardize_team_name
    res = pd.read_csv(RAW_CURRENT_DIR / "match_results_2026_27.csv")
    for c in ("HomeTeam", "AwayTeam"):
        res[c] = res[c].map(standardize_team_name)
    return res


def test_current_data_integrity():
    """Expectations come from the refreshed data itself, never from a hard-coded matchday."""
    from src.config import RAW_CURRENT_DIR
    strength, form, players = compute_team_strength()
    assert len(strength) == 20
    res = _completed_results()
    played = res["HomeTeam"].value_counts().add(res["AwayTeam"].value_counts(), fill_value=0)
    assert (strength.set_index("Squad")["MP"] == played.reindex(strength["Squad"]).to_numpy()).all()  # standings == completed results
    assert set(strength["Squad"]) == set(TEAMS_2026_27)
    raw = pd.read_csv(RAW_CURRENT_DIR / "fpl_players_full_2026_27.csv")
    assert len(players) == raw["player_id"].nunique()          # every fetched player, none invented or dropped
    assert players["Player_ID"].is_unique
    assert set(players["Club"]) == set(TEAMS_2026_27)
    assert strength["Overall_Team_Strength"].between(0, 100).all()
    # Unrated players never fill XI/bench slots, so a club can legitimately lack a complete rated squad.
    # The flag must be exactly "enough minutes-backed players in each role" -- reported, never papered over.
    rated = players[players["Rating_Basis"] != "Unrated"]
    for club, row in strength.set_index("Squad").iterrows():
        c = rated[rated["Club"] == club]["Position"].value_counts()
        gk, d, m, fw = (int(c.get(k, 0)) for k in ("GK", "DEF", "MID", "FWD"))
        expected = gk >= 2 and d >= 4 and m >= 3 and (fw + m - 3) >= 3 and (d + m + fw) >= 16
        assert bool(row["Squad_Selection_Complete"]) == expected, club
    assert len(form) == 20
    assert {"W", "D", "L"}.issubset(strength.columns)


def test_recency_weights_follow_user_priority():
    seasons = pd.Series(["2015-16", "2019-20", "2021-22", "2023-24", "2024-25", "2025-26"])
    weights = season_sample_weights(seasons)
    assert np.all(np.diff(weights) > 0)
    assert weights[-1] == SEASON_SAMPLE_WEIGHTS["2025-26"]


def test_same_date_matches_do_not_leak_into_each_other():
    matches = pd.DataFrame([
        {"Date": "2024-08-17", "Season": "2024-25", "HomeTeam": "A", "AwayTeam": "B", "FTHG": 2, "FTAG": 0, "FTR": "H"},
        {"Date": "2024-08-17", "Season": "2024-25", "HomeTeam": "C", "AwayTeam": "D", "FTHG": 1, "FTAG": 1, "FTR": "D"},
        {"Date": "2024-08-24", "Season": "2024-25", "HomeTeam": "A", "AwayTeam": "C", "FTHG": 1, "FTAG": 0, "FTR": "H"},
    ])
    features = build_historical_features(matches)
    assert features.loc[0, "home_form5_ppm"] == 1.35
    assert features.loc[1, "home_form5_ppm"] == 1.35
    # Only the previous date's result is visible before the third fixture.
    assert features.loc[2, "home_form5_ppm"] == 3.0
    assert list(features[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS


def test_historical_feature_set_is_complete_and_finite():
    data = get_data()
    from src.historical_model import load_training_matches
    features = build_historical_features(load_training_matches())
    assert len(features) == len(load_training_matches())
    hist = load_historical_matches()
    assert len(hist) == 4180                                                # 11 complete seasons 2015/16-2025/26
    assert len(features) == len(hist) + len(_completed_results())           # + every completed 2026/27 result
    assert np.isfinite(features[FEATURE_COLUMNS].to_numpy()).all()
    assert len(load_historical_matches()) == 4180
    assert data["model_bundle"]["metadata"]["training_matches"] == 4180
    assert data["model_bundle"]["metadata"]["partial_current_season_results_excluded_from_training"] is True


def test_probabilities_sum_to_100_and_have_both_model_branches():
    strength, form, _ = compute_team_strength()
    matches = get_data()["matches"]
    bundle = load_or_train_model()
    result = predict_match("Arsenal", "Liverpool", strength, form, matches, bundle)
    p = result["probabilities"]
    assert round(sum(p.values()), 2) == 100.00
    assert all(0 <= value <= 100 for value in p.values())
    assert result["model_components"]["historical_classifier_weight_pct"] > 0
    assert result["model_components"]["current_season_poisson_weight_pct"] >= 0
    assert result["expected_goals"]["home"] > 0
    assert result["expected_goals"]["away"] > 0


def test_h2h_returns_only_pair_meetings_and_is_model_feature():
    data = get_data()
    result = get_head_to_head("Arsenal", "Liverpool", data["matches"], limit=10)
    assert result["matches_found"] <= 10
    assert result["matches_found"] == len(result["matches"])
    assert result["home_team_wins"] + result["draws"] + result["away_team_wins"] == result["matches_found"]
    assert "historical classifier" in result["note"]


def test_api_health_and_prediction():
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["clubs"] == 20
    overview = client.get("/api/overview")
    assert overview.status_code == 200
    assert overview.json()["model_type"]
    prediction = client.post("/api/predict", json={"home_team": "Arsenal", "away_team": "Liverpool"})
    assert prediction.status_code == 200
    assert round(sum(prediction.json()["probabilities"].values()), 2) == 100.00


def test_same_team_prediction_rejected():
    strength, form, _ = compute_team_strength()
    try:
        predict_match("Arsenal", "Arsenal", strength, form, get_data()["matches"], load_or_train_model())
    except ValueError:
        return
    raise AssertionError("Same-team fixture should be rejected")


def test_2026_27_brighton_arsenal_result_is_in_h2h():
    from src.historical_model import load_training_matches
    matches = load_training_matches()
    result = get_head_to_head("Brighton", "Arsenal", matches, limit=10)
    assert any(row["date"] == "2026-09-19" and row["score"] == "3–0" for row in result["matches"])


def test_previous_season_prior_is_visible_and_bounded():
    strength, _, _ = compute_team_strength()
    # V2.5.1: the prior weight is data-driven, k/(n+k) with k measured from 11 seasons of results
    # (previously a hand-set 15% that decayed with matches played).  At 10 matches it is roughly 0.4-0.65.
    from src.ratings.reference import team_reference
    assert strength["Prior_Season_Weight"].between(0, 1).all()
    assert strength["Prior_Season_Strength"].between(0, 100).all()
    ks = [team_reference()["metrics"][m]["k_matches"] for m in ("gf", "ga", "gd")]
    expected = strength["MP"].map(lambda n: np.mean([k / (n + k) for k in ks]))
    assert np.allclose(strength["Prior_Season_Weight"], expected, atol=0.01)


def test_matchday_predictor_returns_all_ten_fixtures():
    client = TestClient(app)
    states = client.get("/api/matchday-status").json()["matchdays"]
    md = next(m["matchday"] for m in states if m["state"] == "upcoming" and m["fixtures"] == 10)   # first fully upcoming round
    response = client.get(f"/api/matchday/{md}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["matchday"] == md
    assert payload["fixtures_count"] == 10
    assert sum(payload["summary"].values()) == 10
    for item in payload["fixtures"]:
        probabilities = item["prediction"]["probabilities"]
        assert round(sum(probabilities.values()), 2) == 100.00


def test_table_predictor_simulates_a_complete_38_match_season():
    client = TestClient(app)
    response = client.get("/api/table-prediction?simulations=1000")
    assert response.status_code == 200
    payload = response.json()
    assert payload["fixtures_simulated"] == 380 - len(_completed_results())   # every fixture without a final result
    assert payload["simulations"] == 1000
    assert len(payload["table"]) == 20
    assert [row["projected_position"] for row in payload["table"]] == list(range(1, 21))
    assert all(row["matches_played"] == 38 for row in payload["table"])
    assert all(0 <= row["title_probability"] <= 100 for row in payload["table"])
    assert abs(sum(row["title_probability"] for row in payload["table"]) - 100) < 0.1


def test_matchday_and_table_pages_are_served():
    client = TestClient(app)
    matchday = client.get("/matchday")
    table = client.get("/table")
    home = client.get("/")
    dock_styles = client.get("/static/pitchiq-v24.css")
    assert matchday.status_code == 200 and "matchday-fixtures" in matchday.text
    assert table.status_code == 200 and "table-content" in table.text
    assert home.status_code == 200 and "pitchiq-v24-dock.js" not in home.text
    assert "v24-dock" not in home.text
    assert dock_styles.status_code == 200 and "v24-dock" not in dock_styles.text


def test_matchday_list_contains_every_round_with_unfinished_fixtures():
    from src.season_simulator import load_schedule
    client = TestClient(app)
    response = client.get("/api/matchdays")
    assert response.status_code == 200
    payload = response.json()
    s = load_schedule()
    open_ = s[s["Status"] != "Completed"]
    assert payload["matchdays"] == sorted(int(m) for m in open_["Matchday"].unique() if int(m) > 0)
    assert payload["matchdays"][-1] == 38
    assert payload["fixture_count"] == 380 - len(_completed_results())
