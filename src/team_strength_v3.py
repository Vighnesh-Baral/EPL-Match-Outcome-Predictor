"""V3 team-intelligence adapter that preserves the evaluated V2.5 rating scale.

The V3 data pipeline updates the inputs; it does not redefine the meaning of the
existing Overall_Team_Strength score. Current standings are loaded from the last
validated full table snapshot, never reconstructed from a partial result subset.
"""
from __future__ import annotations

import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, RAW_CURRENT_DIR
from src.data_loader import load_current_season_results, load_historical_matches
from src.dynamic_ratings import calculate_elo
from src.season import current_season_label, season_directory_name
from src.team_strength import compute_team_strength as compute_v25_team_strength


def compute_team_strength() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Refresh V2.5-compatible team scores with V3 player inputs and current data."""
    strength, form, players = compute_v25_team_strength()

    # Keep Elo available as a separate diagnostic signal. It is not rescaled into
    # Overall_Team_Strength and therefore cannot force the top club to score 100.
    historical = load_historical_matches()
    season = current_season_label()
    canonical_dir = RAW_CURRENT_DIR if season == "2026-27" else RAW_DATA_DIR / season_directory_name(season)
    canonical_results = canonical_dir / "match_results.csv"
    current = pd.read_csv(canonical_results) if canonical_results.exists() else load_current_season_results()
    matches = pd.concat([historical, current], ignore_index=True, sort=False)
    if len(matches) and {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(matches.columns):
        elo = calculate_elo(matches)
        strength["Elo_Rating"] = strength["Squad"].map(elo).fillna(1500.0)
    else:
        strength["Elo_Rating"] = 1500.0

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    suffix = season.replace("-", "_")
    players.to_csv(PROCESSED_DATA_DIR / f"player_ratings_{suffix}.csv", index=False)
    strength.to_csv(PROCESSED_DATA_DIR / f"team_strength_{suffix}.csv", index=False)
    form.to_csv(PROCESSED_DATA_DIR / f"team_recent_form_{suffix}.csv", index=False)
    return strength, form, players
