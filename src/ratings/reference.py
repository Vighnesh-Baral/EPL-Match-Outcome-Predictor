"""Empirical reference statistics measured from 11 seasons of Premier League results.

Used to (a) put current-season rates on a fixed scale, and (b) decide how much to trust a
partial-season sample, via variance components estimated from the data rather than guessed.

For a per-match rate with within-team match variance s2 and between-team variance of true
rates t2, the posterior weight on n observed matches is n / (n + s2/t2).  Season-to-season
persistence rho shrinks the prior toward the league mean.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.data_loader import load_historical_matches

METRICS = ("gf", "ga", "ppm", "gd")


def _team_matches(matches: pd.DataFrame) -> pd.DataFrame:
    h = pd.DataFrame({"Season": matches["Season"], "team": matches["HomeTeam"], "gf": matches["FTHG"], "ga": matches["FTAG"]})
    a = pd.DataFrame({"Season": matches["Season"], "team": matches["AwayTeam"], "gf": matches["FTAG"], "ga": matches["FTHG"]})
    long = pd.concat([h, a], ignore_index=True)
    long["pts"] = np.where(long["gf"] > long["ga"], 3, np.where(long["gf"] == long["ga"], 1, 0))
    long["ppm"] = long["pts"]
    long["gd"] = long["gf"] - long["ga"]
    return long


@lru_cache(maxsize=1)
def team_reference() -> dict:
    long = _team_matches(load_historical_matches())
    season = long.groupby(["Season", "team"]).agg(n=("gf", "size"), **{m: (m, "mean") for m in METRICS}).reset_index()
    ref: dict = {"seasons": int(season["Season"].nunique()), "team_seasons": int(len(season)), "metrics": {}}
    order = sorted(season["Season"].unique())
    for m in METRICS:
        within = long.groupby(["Season", "team"])[m].var(ddof=1).mean()          # s2: per-match variance
        mean, var_ts = float(season[m].mean()), float(season[m].var(ddof=1))
        t2 = max(var_ts - within / float(season["n"].mean()), 1e-6)               # between-team variance of true rates
        pairs = []
        for prev, cur in zip(order[:-1], order[1:]):
            both = season[season["Season"] == prev].merge(season[season["Season"] == cur], on="team", suffixes=("_p", "_c"))
            pairs.append(both[[f"{m}_p", f"{m}_c"]])
        pairs = pd.concat(pairs)
        rho = float(np.corrcoef(pairs.iloc[:, 0], pairs.iloc[:, 1])[0, 1])
        promoted = []
        for prev, cur in zip(order[:-1], order[1:]):
            new = set(season[season["Season"] == cur]["team"]) - set(season[season["Season"] == prev]["team"])
            promoted += season[(season["Season"] == cur) & (season["team"].isin(new))][m].tolist()
        ref["metrics"][m] = {"mean": mean, "sd": float(np.sqrt(var_ts)), "within_var": float(within), "between_var": float(t2),
                             "k_matches": float(within / t2), "rho_season": rho,
                             "promoted_z": float((np.mean(promoted) - mean) / np.sqrt(var_ts)) if promoted else 0.0,
                             "promoted_n": len(promoted)}
    return ref


def z_from_rate(metric: str, rate: float) -> float:
    r = team_reference()["metrics"][metric]
    return (rate - r["mean"]) / r["sd"]
