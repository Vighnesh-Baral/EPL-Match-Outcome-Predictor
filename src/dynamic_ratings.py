"""Dynamic, season-aware team and player ratings.

These ratings are descriptive intelligence outputs, not predictors. Player ratings
are never injected into the v2.5 probability ensemble without historical validation.
Team Elo is updated chronologically from completed match results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import standardize_team_name
from src.engine.features import FeatureEngine, RatingParams, build_feature_table


def _percentile(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if numeric.notna().sum() == 0 or numeric.nunique(dropna=True) <= 1:
        return pd.Series(50.0, index=values.index)
    ranks = numeric.rank(method="average", pct=True) * 100.0
    return ranks if higher_is_better else 100.0 - ranks


def _normalise_matches(matches: pd.DataFrame) -> pd.DataFrame:
    required = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}
    missing = required - set(matches.columns)
    if missing:
        raise ValueError(f"Match data missing required columns: {sorted(missing)}")
    frame = matches.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame["HomeTeam"] = frame["HomeTeam"].map(standardize_team_name)
    frame["AwayTeam"] = frame["AwayTeam"].map(standardize_team_name)
    frame["FTHG"] = pd.to_numeric(frame["FTHG"], errors="coerce")
    frame["FTAG"] = pd.to_numeric(frame["FTAG"], errors="coerce")
    frame = frame.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    frame = frame[(frame["FTHG"] >= 0) & (frame["FTAG"] >= 0)]
    frame = frame[frame["HomeTeam"] != frame["AwayTeam"]]
    frame = frame.drop_duplicates(["Date", "HomeTeam", "AwayTeam"], keep="last")
    return frame.sort_values(["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)


def calculate_elo(matches: pd.DataFrame, k_factor: float = 20.0, home_advantage: float = 55.0) -> dict[str, float]:
    """Chronological Elo update over completed results; draw outcomes split the point."""
    if k_factor <= 0:
        raise ValueError("k_factor must be positive.")
    frame = _normalise_matches(matches)
    ratings: dict[str, float] = {}
    for row in frame.itertuples(index=False):
        home = row.HomeTeam
        away = row.AwayTeam
        rh = ratings.get(home, 1500.0)
        ra = ratings.get(away, 1500.0)
        expected_home = 1.0 / (1.0 + 10.0 ** (-(rh + home_advantage - ra) / 400.0))
        if row.FTHG > row.FTAG:
            actual_home = 1.0
        elif row.FTHG < row.FTAG:
            actual_home = 0.0
        else:
            actual_home = 0.5
        # Margin multiplier is capped to stop a single blowout dominating the rating.
        margin = abs(float(row.FTHG) - float(row.FTAG))
        multiplier = min(1.0 + np.log1p(margin) * 0.35, 2.0)
        delta = k_factor * multiplier * (actual_home - expected_home)
        ratings[home] = rh + delta
        ratings[away] = ra - delta
    return ratings


def rate_players(players: pd.DataFrame) -> pd.DataFrame:
    """Create a transparent, position-relative player performance index from FPL data.

    Uses production per 90, xGI per 90, ICT per 90 and defensive/goalkeeping
    contribution where available. Early-season scores are shrunk toward 50 according
    to minutes played. These are descriptive indices, not scouting grades.
    """
    if players.empty:
        return players.copy()
    frame = players.copy()
    aliases = {
        "Player_ID": "id", "Club": "team_name", "Position": "position_group",
        "player_name": "player_name",
    }
    for target, source in aliases.items():
        if source in frame.columns and target not in frame.columns:
            frame[target] = frame[source]
    required = {"Player_ID", "Club", "Position"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Player table missing fields: {sorted(required - set(frame.columns))}")
    frame["Club"] = frame["Club"].map(standardize_team_name)
    frame["Position"] = frame["Position"].astype(str).str.upper().replace(
        {"GKP": "GK", "G": "GK", "D": "DEF", "M": "MID", "F": "FWD"})
    metric_specs = {
        "points_per90": ("total_points", True),
        "goal_involvement_per90": (None, True),
        "xgi_per90": ("expected_goal_involvements", True),
        "ict_per90": ("ict_index", True),
        "clean_sheets_per90": ("clean_sheets", True),
        "saves_per90": ("saves", True),
    }
    minutes = pd.to_numeric(frame.get("minutes", pd.Series(0, index=frame.index)), errors="coerce").fillna(0)
    frame["minutes"] = minutes
    per90_columns: list[str] = []
    def numeric_column(name: str, default: float = 0.0) -> pd.Series:
        return pd.to_numeric(frame[name], errors="coerce") if name in frame.columns else pd.Series(default, index=frame.index, dtype=float)

    for name, (source, _) in metric_specs.items():
        if name == "goal_involvement_per90":
            goals = numeric_column("goals_scored").fillna(0)
            assists = numeric_column("assists").fillna(0)
            raw = goals + assists
        elif source in frame.columns:
            raw = numeric_column(source)
        else:
            continue
        column = name
        frame[column] = np.where(minutes > 0, raw * 90.0 / minutes, np.nan)
        per90_columns.append(column)
    if not per90_columns or not any(frame[column].notna().any() for column in per90_columns):
        # Backward-compatible fallback: older static FPL snapshots may omit minutes.
        frame["points_per90"] = numeric_column("total_points")
        per90_columns = ["points_per90"]
    component_scores = []
    for column in per90_columns:
        frame[f"{column}_pct"] = frame.groupby("Position", dropna=False)[column].transform(_percentile)
        component_scores.append(f"{column}_pct")
    raw_score = frame[component_scores].mean(axis=1)
    has_minutes_data = "minutes" in players.columns and pd.to_numeric(players["minutes"], errors="coerce").notna().any()
    confidence = (minutes / 900.0).clip(0.0, 1.0) if has_minutes_data else pd.Series(1.0, index=frame.index)
    frame["Player_Rating_Confidence"] = confidence.round(3)
    frame["Player_Performance_Rating"] = (50.0 + (raw_score - 50.0) * confidence).clip(0, 100).round(2)
    frame["FPL_Contribution_Rating"] = frame["Player_Performance_Rating"]
    frame["FPL_Event_Points"] = pd.to_numeric(
        frame.get("event_points", pd.Series(0, index=frame.index)), errors="coerce").fillna(0)
    frame["Player_Rating_Basis"] = (
        "Position-relative FPL per-90 metrics with minutes confidence; descriptive, not predictive"
        if has_minutes_data else
        "Legacy FPL total-points percentile; minutes unavailable; descriptive, not predictive"
    )
    return frame.sort_values(["Club", "Position", "Player_Performance_Rating"],
                             ascending=[True, True, False]).reset_index(drop=True)


def build_dynamic_team_outputs(matches: pd.DataFrame, players: pd.DataFrame,
                               teams: list[str], season: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return API-compatible team-strength, form and player dataframes."""
    frame = _normalise_matches(matches)
    frame["Season"] = frame.get("Season", pd.Series("", index=frame.index)).astype(str)
    current = frame[frame["Season"] == season].copy()
    season_teams = {str(label): set(group["HomeTeam"]) | set(group["AwayTeam"])
                    for label, group in frame.groupby("Season")}
    season_teams[season] = set(teams)
    _, rating_engine = build_feature_table(frame, RatingParams(), season_teams=season_teams)
    if rating_engine.season != season:
        rating_engine.start_season(season, teams)
    # Use the same season-regressed Elo state as the prediction FeatureEngine.
    elo = dict(rating_engine.elo)
    current_players = rate_players(players) if not players.empty else players.copy()

    team_rows, form_rows = [], []
    for team in teams:
        home = current[current["HomeTeam"] == team]
        away = current[current["AwayTeam"] == team]
        played = pd.concat([
            home[["Date", "FTHG", "FTAG"]].rename(columns={"FTHG": "GF", "FTAG": "GA"}),
            away[["Date", "FTAG", "FTHG"]].rename(columns={"FTAG": "GF", "FTHG": "GA"}),
        ]).sort_values("Date")
        mp = len(played)
        gf = float(played["GF"].sum()) if mp else 0.0
        ga = float(played["GA"].sum()) if mp else 0.0
        last = played.tail(5)
        # Reconstruct outcomes using the venue-specific rows; order by date.
        outcomes = []
        for row in current[(current["HomeTeam"] == team) | (current["AwayTeam"] == team)].sort_values("Date").itertuples(index=False):
            if row.HomeTeam == team:
                outcomes.append("W" if row.FTHG > row.FTAG else "L" if row.FTHG < row.FTAG else "D")
            else:
                outcomes.append("W" if row.FTAG > row.FTHG else "L" if row.FTAG < row.FTHG else "D")
        last5 = outcomes[-5:]
        last5_points = sum(3 if x == "W" else 1 if x == "D" else 0 for x in last5)
        roster = current_players[current_players["Club"] == team] if not current_players.empty else pd.DataFrame()
        def pos_mean(pos: str, n: int | None = None) -> float:
            if roster.empty:
                return 50.0
            subset = roster[roster["Position"] == pos].sort_values("Player_Performance_Rating", ascending=False)
            if n is not None:
                subset = subset.head(n)
            return float(subset["Player_Performance_Rating"].mean()) if len(subset) else 50.0
        if len(roster):
            squad_top = roster.sort_values("Player_Performance_Rating", ascending=False).head(18)
            squad_depth = float(squad_top["Player_Performance_Rating"].mean())
        else:
            squad_depth = 50.0
        wins = sum(x == "W" for x in outcomes)
        draws = sum(x == "D" for x in outcomes)
        losses = sum(x == "L" for x in outcomes)
        team_rows.append({
            "Squad": team, "MP": mp, "W": wins, "D": draws, "L": losses,
            "Pts": 3 * wins + draws, "GD": gf - ga, "GF": gf, "GA": ga,
            "GF_per_match": gf / mp if mp else 0.0,
            "GA_per_match": ga / mp if mp else 0.0, "Attacking_Strength": 50.0,
            "Midfield_Strength": pos_mean("MID", 3), "Defensive_Strength": pos_mean("DEF", 4),
            "Goalkeeping_Strength": pos_mean("GK", 1), "Squad_Depth_Score": squad_depth,
            "Overall_Team_Strength": elo.get(team, 1500.0), "Elo_Rating": elo.get(team, 1500.0),
            "Starting_XI_FPL_Rating": pos_mean("FWD", 3) * 0.25 + pos_mean("MID", 3) * 0.35 +
                                     pos_mean("DEF", 4) * 0.30 + pos_mean("GK", 1) * 0.10,
            "Bench_FPL_Rating": squad_depth, "Current_Season_Strength": elo.get(team, 1500.0),
            "Prior_Season_Strength": np.nan, "Prior_Season_Weight": 0.0,
            "FPL_Attack_Rating": pos_mean("FWD", 3), "FPL_Midfield_Rating": pos_mean("MID", 3),
            "FPL_Defence_Rating": pos_mean("DEF", 4), "FPL_GK_Rating": pos_mean("GK", 1),
            "Squad_Size": int(len(roster)), "Squad_Selection_Complete": len(roster) >= 18,
        })
        form_rows.append({
            "Squad": team, "Last_5": " ".join(last5), "Last_5_Points": last5_points,
            "Last_5_PPM": last5_points / max(len(last5), 1), "Season_PPM": 0.0,
            "Goals_Scored_Per_Match": gf / mp if mp else 0.0,
            "Goals_Conceded_Per_Match": ga / mp if mp else 0.0,
            "Goal_Difference_Per_Match": (gf - ga) / mp if mp else 0.0,
        })
        form_rows[-1]["Season_PPM"] = (3 * sum(x == "W" for x in outcomes) + sum(x == "D" for x in outcomes)) / max(mp, 1)

    strength = pd.DataFrame(team_rows)
    # Percentile components are for comparison/display. Overall ordering stays Elo-driven.
    strength["Attacking_Strength"] = _percentile(strength["GF_per_match"]).round(2)
    strength["Defensive_Strength"] = _percentile(strength["GA_per_match"], higher_is_better=False).round(2)
    strength["Overall_Team_Strength"] = _percentile(strength["Elo_Rating"]).round(2)
    strength = strength.sort_values("Elo_Rating", ascending=False).reset_index(drop=True)
    strength["Rk"] = np.arange(1, len(strength) + 1)
    form = pd.DataFrame(form_rows)
    return strength, form, current_players
