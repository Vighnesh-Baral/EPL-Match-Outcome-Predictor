"""Walk-forward (expanding-window, periodically refit) evaluation protocol for V2.6.

Windows (chosen before any V2.6 model was run):
  warm-up      2015-16                 ratings/histories only, never trained on or scored
  development  2017-18 .. 2020-21      feature ablation, tuning, choosing ONE candidate
  validation   2021-22 .. 2023-24      pre-registered acceptance test against V2.5
  holdout      2024-25 .. 2025-26      untouched; one-shot, guarded (see ``holdout_guard``)
  prospective  2026-27 (to date)       one-shot, only for an adopted candidate

Supervised training starts in 2016-17 (as in V2.5).  Inside an evaluation season the model is
refit every ``REFIT_DAYS`` days on every match dated strictly before the refit date, so completed
current-season matches enter training only after they were played.  Every fit is logged and
``max(train date) < min(predicted date)`` is asserted for each block.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

FIRST_TRAIN_SEASON = "2016-17"
WARMUP_SEASONS = ("2015-16",)
DEV_SEASONS = ("2017-18", "2018-19", "2019-20", "2020-21")
VAL_SEASONS = ("2021-22", "2022-23", "2023-24")
HOLDOUT_SEASONS = ("2024-25", "2025-26")
PROSPECTIVE_SEASONS = ("2026-27",)
REFIT_DAYS = 28
# Matches played without (or with heavily restricted) crowds: 2019-20 restart (from 2020-06-17) and 2020-21.
COVID_START, COVID_END = pd.Timestamp("2020-06-17"), pd.Timestamp("2021-05-23")

FitPredict = Callable[[pd.DataFrame, pd.DataFrame, str], np.ndarray]


class HoldoutAccessError(RuntimeError):
    pass


def assert_not_holdout(seasons) -> None:
    bad = [s for s in seasons if s in HOLDOUT_SEASONS or s in PROSPECTIVE_SEASONS]
    if bad:
        raise HoldoutAccessError(f"Seasons {bad} are reserved for the one-shot holdout; use holdout.run_once().")


@dataclass
class FitLog:
    rows: list[dict] = field(default_factory=list)

    def add(self, **kw):
        self.rows.append(kw)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def refit_dates(season_rows: pd.DataFrame, refit_days: int = REFIT_DAYS) -> list[pd.Timestamp]:
    dates = sorted(pd.to_datetime(season_rows["Date"]).unique())
    out, current = [], None
    for d in dates:
        d = pd.Timestamp(d)
        if current is None or (d - current).days >= refit_days:
            out.append(d)
            current = d
    return out


def walk_forward(table: pd.DataFrame, seasons, fit_predict: FitPredict, refit_days: int = REFIT_DAYS,
                 log: FitLog | None = None, name: str = "", _allow_reserved: bool = False) -> pd.DataFrame:
    """Out-of-sample probabilities for every match of ``seasons``.

    ``fit_predict(train, block, season)`` receives only rows dated strictly before the block's
    first date (and from FIRST_TRAIN_SEASON onward) and must return (len(block), 3) probabilities.
    """
    if not _allow_reserved:
        assert_not_holdout(seasons)
    frames = []
    for season in seasons:
        rows = table[table["Season"] == season]
        if rows.empty:
            raise ValueError(f"No rows for {season}")
        starts = refit_dates(rows, refit_days) + [pd.Timestamp.max]
        for start, end in zip(starts[:-1], starts[1:]):
            block = rows[(rows["Date"] >= start) & (rows["Date"] < end)]
            train = table[(table["Season"] >= FIRST_TRAIN_SEASON) & (table["Date"] < start)]
            if train.empty or block.empty:
                raise ValueError(f"Empty train/block at {season} {start}")
            if not train["Date"].max() < block["Date"].min():
                raise AssertionError("Leakage: training data is not strictly before the predicted block.")
            probs = np.asarray(fit_predict(train, block, season), dtype=float)
            if probs.shape != (len(block), 3) or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
                raise ValueError(f"{name}: invalid probabilities at {season} {start}")
            if log is not None:
                log.add(model=name, season=season, refit_date=str(start.date()), n_train=int(len(train)),
                        train_max_date=str(train["Date"].max().date()), block_min_date=str(block["Date"].min().date()),
                        n_block=int(len(block)))
            out = block[["Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "y"]].copy()
            out[["p_H", "p_D", "p_A"]] = probs
            frames.append(out)
    return pd.concat(frames).sort_values(["Date", "HomeTeam", "AwayTeam"], kind="stable").reset_index(drop=True)


def probs(frame: pd.DataFrame) -> np.ndarray:
    return frame[["p_H", "p_D", "p_A"]].to_numpy(dtype=float)


def covid_mask(frame: pd.DataFrame) -> np.ndarray:
    d = pd.to_datetime(frame["Date"])
    return ((d >= COVID_START) & (d <= COVID_END)).to_numpy()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
