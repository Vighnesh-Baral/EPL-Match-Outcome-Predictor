"""V3 dynamic team and player intelligence adapter.

Uses completed Premier League match history for Elo/form and the current FPL
snapshot for squad/player indices. The existing API dataframe contract is preserved.
"""
from __future__ import annotations

import pandas as pd

from src.config import RAW_CURRENT_DIR, RAW_DATA_DIR, TEAMS_2026_27, PROCESSED_DATA_DIR
from src.data_loader import load_current_players, load_historical_matches
from src.dynamic_ratings import build_dynamic_team_outputs
from src.season import current_season_label, season_directory_name


def _season_directory(season: str):
    directory = RAW_DATA_DIR / season_directory_name(season)
    return RAW_CURRENT_DIR if season == "2026-27" else directory


def _current_results(season: str) -> pd.DataFrame:
    directory = _season_directory(season)
    refreshed = directory / "match_results.csv"
    if refreshed.exists():
        matches = pd.read_csv(refreshed)
        matches["Season"] = season
        return matches
    # Before the first V3 refresh, union the cached public schedule with the
    # already validated repository-only result log (2026/27 legacy snapshot).
    try:
        from src.data_sources.openfootball import load_openfootball_season
        from src.engine.production import known_current_results
        from src.data_loader import load_current_season_results
        schedule = load_openfootball_season(season)
        repo_log = load_current_season_results() if season == "2026-27" else pd.DataFrame()
        return known_current_results(schedule, repo_log, season=season)
    except FileNotFoundError:
        legacy = directory / "match_results_2026_27.csv"
        if legacy.exists():
            matches = pd.read_csv(legacy)
            matches["Season"] = season
            return matches
    return pd.DataFrame(columns=["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])


def _current_players(season: str) -> pd.DataFrame:
    live_path = _season_directory(season) / "fpl_live_players.csv"
    if live_path.exists():
        players = pd.read_csv(live_path)
        players["team_name"] = players["team_name"].astype(str)
        return players
    # Keeps existing v2.5 snapshots usable before the scheduled feed has run.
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
    if not current.empty:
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
