"""Data preparation for V2.7 experiments: the quality-checked (cleaned + quarantined) view of history.

V2.7 experiments train on ``src.quality.clean.clean_historical`` rather than the raw loader, so physically
impossible shot statistics are set to missing (never invented) and every change is written to
``reports/v27/data_quarantine.csv``.  The V2.5 production loader, features and stored artifact are untouched:
production adoption of the cleaned view would need its own walk-forward validation.
"""
from __future__ import annotations

import pickle

import pandas as pd

from src.config import REPORTS_DIR
from src.data_loader import load_historical_matches
from src.engine.features import RatingParams, build_feature_table
from src.quality.clean import clean_historical

OUT_DIR = REPORTS_DIR / "v27"
CACHE_DIR = OUT_DIR / "_cache"
QUARANTINE_FILE = OUT_DIR / "data_quarantine.csv"


def prepare(use_cache: bool = True, write_quarantine: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (cleaned matches, V2.5-feature table built on them, quarantine log)."""
    raw = load_historical_matches()
    matches, quarantine = clean_historical(raw)
    if len(matches) != len(raw):
        raise ValueError("Cleaning must never add or drop matches.")
    if write_quarantine:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        quarantine.to_csv(QUARANTINE_FILE, index=False)
    key = f"clean_{len(matches)}_{matches['Date'].max().date()}_{int(matches[['FTHG', 'FTAG']].sum().sum())}_q{len(quarantine)}"
    path = CACHE_DIR / f"table_{key}.pkl"
    if use_cache and path.exists():
        return matches, pickle.loads(path.read_bytes()), quarantine
    table, _ = build_feature_table(matches, RatingParams())
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(table))
    return matches, table, quarantine
