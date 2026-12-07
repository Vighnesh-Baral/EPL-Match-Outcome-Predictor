"""Nested chronological ensemble weighting: weights for season s are fitted only on the
out-of-sample predictions of seasons strictly before s (equal weights when none exist)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.engine.ensemble import fit_weights
from src.v26.oos import combine


def nested_stack(frames: list[pd.DataFrame], names: list[str], shrink: float = 0.05, prior_frames: list[pd.DataFrame] | None = None):
    """Returns (blended frame, {season: weights}).  ``prior_frames`` optionally supplies earlier
    out-of-sample predictions (e.g. development seasons when evaluating validation seasons)."""
    seasons = sorted(frames[0]["Season"].unique())
    outs, weights = [], {}
    for s in seasons:
        hist = [f[f["Season"] < s] for f in frames]
        if prior_frames is not None:
            hist = [pd.concat([pf[pf["Season"] < s], h]) for pf, h in zip(prior_frames, hist)]
        if len(hist[0]) == 0:
            w = np.full(len(frames), 1 / len(frames))
        else:
            y = hist[0]["y"].to_numpy()
            w = fit_weights([h[["p_H", "p_D", "p_A"]].to_numpy() for h in hist], y, shrink)
        weights[s] = dict(zip(names, map(float, w)))
        outs.append(combine([f[f["Season"] == s].reset_index(drop=True) for f in frames], w))
    return pd.concat(outs, ignore_index=True), weights
