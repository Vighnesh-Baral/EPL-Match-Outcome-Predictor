"""Nested post-hoc calibration.  The map applied to season s is fitted only on out-of-sample
predictions of earlier seasons (identity when there are none).  All outputs are renormalised so
H + D + A = 1."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.engine.ensemble import fit_temperature, temperature
from src.engine.metrics import normalise_rows
from src.v26.oos import with_probs

COLS = ["p_H", "p_D", "p_A"]


class Calibrator:
    def __init__(self, method: str):
        self.method = method

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator":
        if self.method == "temperature":
            self.T = fit_temperature(p, y)
        elif self.method == "isotonic_ovr":
            self.iso = [IsotonicRegression(y_min=1e-3, y_max=1 - 1e-3, out_of_bounds="clip").fit(p[:, k], (y == k).astype(float))
                        for k in range(3)]
        elif self.method == "dirichlet_diag":
            # Dirichlet calibration (Kull et al. 2019) as multinomial logistic regression on log-probabilities, L2-regularised
            self.lr = LogisticRegression(C=0.1, max_iter=3000).fit(np.log(np.clip(p, 1e-6, 1)), y)
        else:
            raise KeyError(self.method)
        return self

    def apply(self, p: np.ndarray) -> np.ndarray:
        if self.method == "temperature":
            return temperature(p, self.T)
        if self.method == "isotonic_ovr":
            return normalise_rows(np.column_stack([m.predict(p[:, k]) for k, m in enumerate(self.iso)]))
        return normalise_rows(self.lr.predict_proba(np.log(np.clip(p, 1e-6, 1))))

    def describe(self) -> dict:
        if self.method == "temperature":
            return {"T": float(self.T)}
        return {}


def nested_calibrate(frame: pd.DataFrame, method: str, prior_frame: pd.DataFrame | None = None):
    seasons = sorted(frame["Season"].unique())
    outs, info = [], {}
    for s in seasons:
        hist = frame[frame["Season"] < s]
        if prior_frame is not None:
            hist = pd.concat([prior_frame[prior_frame["Season"] < s], hist])
        cur = frame[frame["Season"] == s]
        if len(hist) < 300:
            outs.append(cur)
            info[s] = {"identity": True}
            continue
        cal = Calibrator(method).fit(hist[COLS].to_numpy(float), hist["y"].to_numpy())
        outs.append(with_probs(cur, cal.apply(cur[COLS].to_numpy(float))))
        info[s] = {"fit_rows": int(len(hist)), **cal.describe()}
    return pd.concat(outs, ignore_index=True), info
