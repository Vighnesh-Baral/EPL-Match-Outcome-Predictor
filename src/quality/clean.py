"""Non-destructive cleaning view of the historical training matches.

Raw files are never edited.  ``clean_historical`` returns the same rows as ``load_historical_matches``
with impossible *shot statistics* set to missing (NaN) -- never repaired with an invented value -- and
records every change in a quarantine table so it can be audited or reversed.

Rules (each is a physical impossibility, not a statistical outlier):
  * shots on target greater than shots for the same side
  * negative counts
  * half-time goals greater than full-time goals
Result columns/scores are not touched: they are cross-validated against a second source (OpenFootball).
The production loader and the stored V2.5 artifact are unchanged; this view is used by V2.7 experiments
and may be adopted by production only after the walk-forward comparison in reports/v27.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import load_historical_matches

PAIRS = (("HS", "HST"), ("AS", "AST"))
NONNEG = ["HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR"]


def clean_historical(matches: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = (load_historical_matches() if matches is None else matches).copy()
    quarantine = []

    def flag(mask, rule, cols):
        for idx in m.index[mask]:
            quarantine.append({"Season": m.at[idx, "Season"], "Date": m.at[idx, "Date"], "HomeTeam": m.at[idx, "HomeTeam"],
                               "AwayTeam": m.at[idx, "AwayTeam"], "rule": rule, "columns": ",".join(cols),
                               "original": ",".join(str(m.at[idx, c]) for c in cols)})
        for c in cols:
            m.loc[mask, c] = np.nan

    for shots, sot in PAIRS:
        if shots in m and sot in m:
            flag((m[sot] > m[shots]).fillna(False).to_numpy(), "shots_on_target_exceed_shots", [shots, sot])
    for c in NONNEG:
        if c in m:
            flag((m[c] < 0).fillna(False).to_numpy(), "negative_count", [c])
    if {"HTHG", "HTAG"} <= set(m.columns):
        flag(((m["HTHG"] > m["FTHG"]) | (m["HTAG"] > m["FTAG"])).fillna(False).to_numpy(), "half_time_exceeds_full_time", ["HTHG", "HTAG"])
    q = pd.DataFrame(quarantine, columns=["Season", "Date", "HomeTeam", "AwayTeam", "rule", "columns", "original"])
    return m, q
