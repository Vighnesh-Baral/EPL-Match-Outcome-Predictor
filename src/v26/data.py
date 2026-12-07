"""Builds (and caches) the leakage-safe feature table used by every V2.6 experiment."""
from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from src.config import REPORTS_DIR
from src.data_loader import load_historical_matches
from src.engine.features import RatingParams, build_feature_table
from src.v26.protocol import file_sha256
from src.v26.team_features import EXTRA_COLUMNS, build_extra_table

OUT_DIR = REPORTS_DIR / "v26"
CACHE_DIR = OUT_DIR / "_cache"


def load_table(use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (matches, table): historical matches 2015-16..2025-26 and the joint V2.5 + extra feature table."""
    matches = load_historical_matches()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = f"{len(matches)}_{matches['Date'].max().date()}_{int(matches[['FTHG', 'FTAG']].sum().sum())}"
    path = CACHE_DIR / f"table_{key}.pkl"
    if use_cache and path.exists():
        return matches, pickle.loads(path.read_bytes())
    table, _ = build_feature_table(matches, RatingParams())
    extra = build_extra_table(matches)
    table = table.merge(extra, on=["Date", "HomeTeam", "AwayTeam"], how="left", validate="one_to_one")
    if table[EXTRA_COLUMNS].isna().any().any():
        raise ValueError("Extra features failed to align with the base feature table.")
    path.write_bytes(pickle.dumps(table))
    return matches, table
