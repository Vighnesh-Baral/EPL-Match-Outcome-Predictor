"""Player/team rating engines: evidence weighting, confidence, scale, and absence of placeholder values."""
import numpy as np
import pandas as pd
import pytest

from src.ratings.players import build_player_ratings, load_prior_stats
from src.ratings.reference import team_reference
from src.team_strength import compute_team_strength


@pytest.fixture(scope="module")
def shipped():
    return compute_team_strength()


def test_no_placeholder_default_ratings(shipped):
    _, _, players = shipped
    rated = players[players["Rated"]]
    assert rated["Rating"].between(0, 100).all() and rated["Rating"].notna().all()
    assert (players["Rating"] == 50.0).mean() < 0.02          # V2.5 had 47% of players stuck on a default 50
    assert players.loc[~players["Rated"], "Rating"].isna().all()    # V2.7: no evidence -> no rating, never an invented one


def test_every_rating_states_its_evidence_basis(shipped):
    _, _, players = shipped
    assert set(players["Rating_Basis"]) <= {"Current season + 2025/26", "Current season", "2025/26 season", "Limited evidence", "Unrated"}
    evidenced = players[players["Minutes_2025_26"] >= 450]
    assert (evidenced["Rating_Basis"] != "Unrated").all()
    unrated = players[players["Rating_Basis"] == "Unrated"]
    assert len(unrated) > 0 and (unrated["Rating_Confidence"] == 0).all() and unrated["Rating"].isna().all()
    limited = players[players["Rating_Basis"] == "Limited evidence"]
    others = players[players["Rating_Basis"].isin(["Current season", "2025/26 season", "Current season + 2025/26"])]
    assert limited["Rating_Confidence"].median() < 0.2 < others["Rating_Confidence"].median()
    assert players["Rating_Confidence"].between(0, 1).all()


def test_goalkeepers_have_no_outfield_subratings(shipped):
    _, _, players = shipped
    gk = players[players["Position"] == "GK"]
    assert gk["Attack_Rating"].isna().all() and gk["Creativity_Rating"].isna().all() and gk.loc[gk["Rated"], "Defending_Rating"].notna().all()


def test_prior_join_covers_all_mapped_players():
    prior = load_prior_stats()
    mapping = pd.read_csv("Data/Processed/player_mapping_2026_27.csv")
    assert len(prior) == int(mapping["has_historical_prior"].astype(str).str.lower().eq("true").sum())


def _synthetic_players(n=60, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        mins = int(rng.integers(400, 900))
        rows.append({"id": i + 1, "player_name": f"F{i}", "team_name": "Arsenal", "position_group": "FWD", "total_points": 10,
                     "event_points": 0, "now_cost": 6.0 + (i % 5) * 0.5, "minutes": mins,
                     "expected_goals": float(rng.uniform(0.1, 0.6)) * mins / 90, "goals_scored": int(rng.integers(0, 6)),
                     "threat": float(rng.uniform(50, 300)), "expected_assists": float(rng.uniform(0.05, 0.3)) * mins / 90,
                     "assists": int(rng.integers(0, 4)), "creativity": float(rng.uniform(30, 200))})
    return pd.DataFrame(rows)


def test_more_minutes_at_the_same_per90_gives_a_more_extreme_rating_and_higher_confidence():
    base = _synthetic_players()
    a, b = base.copy(), base.copy()
    for df, scale in ((a, 1.0), (b, 3.0)):
        mins = base.loc[0, "minutes"] * scale
        df.loc[0, "minutes"] = mins
        df.loc[0, "expected_goals"] = 0.9 * mins / 90
        df.loc[0, "goals_scored"] = 0.9 * mins / 90
    ra, rb = build_player_ratings(a, prior=pd.DataFrame()), build_player_ratings(b, prior=pd.DataFrame())
    pa, pb = ra[ra["Player_ID"] == 1].iloc[0], rb[rb["Player_ID"] == 1].iloc[0]
    assert pb["Z_Attack"] > pa["Z_Attack"] > 0
    assert pb["Rating_Confidence"] > pa["Rating_Confidence"] and pb["Sample_90s"] > pa["Sample_90s"]


def test_no_minutes_means_unrated_and_zero_confidence():
    df = _synthetic_players()
    df.loc[5, ["minutes", "expected_goals", "goals_scored", "threat", "expected_assists", "assists", "creativity"]] = 0
    r = build_player_ratings(df, prior=pd.DataFrame())
    row = r[r["Player_ID"] == 6].iloc[0]
    assert row["Rating_Basis"] == "Unrated" and row["Rating_Confidence"] == 0.0 and row["Minutes_Current"] == 0 and pd.isna(row["Rating"])


def test_reference_variance_components_are_measured_and_sane():
    ref = team_reference()
    assert ref["seasons"] == 11 and ref["team_seasons"] == 220
    k = {m: v["k_matches"] for m, v in ref["metrics"].items()}
    assert all(2 < x < 40 for x in k.values()) and k["ga"] > k["gf"]
    assert ref["metrics"]["gf"]["promoted_z"] < -0.5 and ref["metrics"]["ga"]["promoted_z"] > 0.5
    assert all(0 < v["rho_season"] < 1 for v in ref["metrics"].values())


def test_team_scale_is_realistic_and_not_forced(shipped):
    strength, _, _ = shipped
    assert 85 <= strength["Overall_Team_Strength"].max() <= 96
    assert strength["Overall_Team_Strength"].between(1, 99).all()
    comps = ["Attacking_Strength", "Midfield_Strength", "Defensive_Strength", "Goalkeeping_Strength", "Squad_Depth_Score"]
    assert strength[comps].to_numpy().max() < 99.0 and strength[comps].to_numpy().min() > 1.0


def test_team_rating_tracks_current_results(shipped):
    strength, _, _ = shipped
    assert strength["Overall_Team_Strength"].corr(strength["Pts"], method="spearman") > 0.55
    # V2.7: unrated players never fill slots, so a thin rated bench is reported, not papered over
    assert "Squad_Selection_Complete" in strength and strength["Overall_Team_Strength"].notna().all()


def test_component_breakdown_is_exposed_with_confidence(shipped):
    strength, _, _ = shipped
    for col in ("Perf_Attack", "Perf_Defence", "Squad_Attack", "Squad_Goalkeeper", "Rating_Confidence", "Squad_Evidence_Share"):
        assert col in strength.columns
    assert strength["Rating_Confidence"].between(0, 1).all()
    assert set(strength[strength["Promoted_Prior"]]["Squad"]) >= {"Coventry City", "Hull City"}


def test_winsorisation_bounds_squad_components(shipped):
    strength, _, _ = shipped
    assert strength[["Squad_Attack", "Squad_Midfield", "Squad_Defence", "Squad_Goalkeeper"]].to_numpy().max() <= 100 * 0.9773 + 0.05
