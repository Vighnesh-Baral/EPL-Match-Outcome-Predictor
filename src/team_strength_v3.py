"""V3 dynamic team and player intelligence adapter.

Uses completed Premier League match history for Elo/form and the current FPL
snapshot for squad/player indices. The existing API dataframe contract is preserved.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import RAW_CURRENT_DIR, RAW_DATA_DIR, TEAMS_2026_27, PROCESSED_DATA_DIR
from src.data_loader import load_current_players, load_historical_matches
from src.dynamic_ratings import build_dynamic_team_outputs
from src.season import current_season_label, season_directory_name


def _current_results(season: str) -> pd.DataFrame:
    directory = RAW_DATA_DIR / season_directory_name(season)
    if season == "2026-27":
        directory = RAW_CURRENT_DIR
    candidates = [directory / "match_results.csv", directory / "match_results_2026_27.csv"]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        return pd.DataFrame(columns=["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    matches = pd.read_csv(path)
    matches["Season"] = season
    return matches


def _current_players(season: str) -> pd.DataFrame:
    directory = RAW_DATA_DIR / season_directory_name(season)
    if season == "2026-27":
        directory = RAW_CURRENT_DIR
    live_path = directory / "fpl_live_players.csv"
    if live_path.exists():
        players = pd.read_csv(live_path)
        players["team_name"] = players["team_name"].astype(str)
        return players
    # Keeps v2.5 static snapshots usable before the scheduled feed has run.
    return load_current_players()


def _season_teams(season: str, players: pd.DataFrame) -> list[str]:
    try:
        from src.data_sources.openfootball import load_openfootball_season
        schedule = load_openfootball_season(season)
        clubs = sorted(set(schedule["HomeTeam"]) | set(schedule["AwayTeam"]))
        if len(clubs) == 20:
            return clubs
    except (FileNotFoundError, ValueError):
        pass
    if not players.empty and "team_name" in players.columns:
        clubs = sorted(set(players["team_name"].dropna().astype(str)))
        if len(clubs) == 20:
            return clubs
    return list(TEAMS_2026_27)


def compute_team_strength() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build dynamic, season-aware API-compatible team/form/player outputs."""
    season = current_season_label()
    historical = load_historical_matches()
    current = _current_results(season)
    if current.empty:
        # Backward-compatible v2.5 completed-results path when no V3 refresh exists.
        current = pd.DataFrame()
    else:
        current["Date"] = pd.to_datetime(current["Date"], errors="coerce")
    matches = pd.concat([historical, current], ignore_index=True, sort=False)
    players = _current_players(season)
    teams = _season_teams(season, players)
    strength, form, rated_players = build_dynamic_team_outputs(matches, players, teams, season)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    suffix = season.replace("-", "_")
    rated_players.to_csv(PROCESSED_DATA_DIR / f"player_ratings_{suffix}.csv", index=False)
    strength.to_csv(PROCESSED_DATA_DIR / f"team_strength_{suffix}.csv", index=False)
    form.to_csv(PROCESSED_DATA_DIR / f"team_recent_form_{suffix}.csv", index=False)
    return strength, form, rated_players
