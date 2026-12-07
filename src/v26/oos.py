"""Cached out-of-sample prediction store (one pickle per model and season)."""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd

from src.engine.metrics import normalise_rows
from src.v26.data import CACHE_DIR
from src.v26.protocol import REFIT_DAYS, FitLog, walk_forward

LOG = FitLog()


def get(name: str, runner, table: pd.DataFrame, seasons, refit_days: int = REFIT_DAYS, refresh: bool = False,
        _allow_reserved: bool = False) -> pd.DataFrame:
    frames = []
    for s in seasons:
        path = CACHE_DIR / "oos" / f"{name}__{s}__r{refit_days}.pkl"
        if path.exists() and not refresh:
            frames.append(pickle.loads(path.read_bytes()))
            continue
        t0 = time.time()
        f = walk_forward(table, (s,), runner, refit_days, log=LOG, name=name, _allow_reserved=_allow_reserved)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(f))
        print(f"  [{name} {s}] {time.time() - t0:.1f}s", flush=True)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def combine(frames: list[pd.DataFrame], weights=None) -> pd.DataFrame:
    keep = [c for c in ["Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "y"] if c in frames[0].columns]
    base = frames[0][keep].copy()
    for f in frames[1:]:
        if not (f[["Date", "HomeTeam", "AwayTeam"]].to_numpy() == base[["Date", "HomeTeam", "AwayTeam"]].to_numpy()).all():
            raise ValueError("Frames are not aligned.")
    w = np.full(len(frames), 1 / len(frames)) if weights is None else np.asarray(weights, float)
    P = sum(wi * f[["p_H", "p_D", "p_A"]].to_numpy(float) for wi, f in zip(w, frames))
    base[["p_H", "p_D", "p_A"]] = normalise_rows(P)
    return base


def with_probs(frame: pd.DataFrame, P: np.ndarray) -> pd.DataFrame:
    out = frame[[c for c in ["Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "y"] if c in frame.columns]].copy()
    out[["p_H", "p_D", "p_A"]] = normalise_rows(np.asarray(P, float))
    return out
