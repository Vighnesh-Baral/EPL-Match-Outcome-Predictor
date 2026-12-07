"""V2.6 candidate model runners.  Each returns ``fit_predict(train, block, season) -> (n, 3)``.

V2.5 members are reused unchanged through ``src.engine.backtest.make_runner``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.engine.backtest import FROZEN, MODEL_ORDER, make_runner
from src.engine.dixon_coles import DixonColesParams, rolling_dixon_coles
from src.engine.metrics import normalise_rows
from src.engine.models import ClassifierModel, SeparateGoalModels, logistic_factory


def season_weights(train: pd.DataFrame, season: str, half_life: float | None) -> np.ndarray:
    if half_life is None:
        return np.ones(len(train))
    age = int(season[:4]) - train["Season"].str[:4].astype(int).to_numpy()
    return 0.5 ** ((age - 1) / half_life)


def v25_member(name: str, matches: pd.DataFrame):
    return make_runner(name, matches)


def v25_members(matches: pd.DataFrame) -> dict:
    return {n: make_runner(n, matches) for n in MODEL_ORDER}


def goal_poisson(columns: Sequence[str], alpha: float = 1.0, half_life: float | None = None, use_rho: bool = True):
    def run(train, block, season):
        m = SeparateGoalModels(list(columns), alpha=alpha, use_rho=use_rho).fit(
            train, train["FTHG"].to_numpy(), train["FTAG"].to_numpy(), season_weights(train, season, half_life))
        return m.predict_proba(block)
    return run


def dixon_coles(matches: pd.DataFrame, half_life_days: float = 550.0, ridge: float = 2.0, refit_days: int = 14, use_rho: bool = True):
    params = DixonColesParams(half_life_days, ridge, refit_days=refit_days)

    def run(train, block, season):
        # rolling_dixon_coles fits only on matches dated strictly before each refit date (DixonColes.fit filters Date < as_of)
        if use_rho:
            return rolling_dixon_coles(matches, block, params)
        return _rolling_dc_no_rho(matches, block, params)
    return run


def _rolling_dc_no_rho(matches: pd.DataFrame, block: pd.DataFrame, params: DixonColesParams) -> np.ndarray:
    """Same rolling fit as V2.5's Dixon-Coles but scored with independent Poisson (rho = 0)."""
    from src.engine.dixon_coles import DixonColes
    rows = block.sort_values(["Date", "HomeTeam", "AwayTeam"], kind="stable")
    model, last, out = None, None, {}
    for r in rows.itertuples():
        if model is None or (r.Date - last).days >= params.refit_days:
            model, last = DixonColes(params).fit(matches, as_of=r.Date), r.Date
            model.rho = 0.0
        fb = {r.HomeTeam: (r.att_home, r.def_home), r.AwayTeam: (r.att_away, r.def_away)}
        out[r.Index] = model.predict_probs(r.HomeTeam, r.AwayTeam, fb)
    return np.vstack([out[i] for i in block.index])


def logistic(columns: Sequence[str], C: float, half_life: float | None = None, derive: bool = True):
    def run(train, block, season):
        m = ClassifierModel("lr", logistic_factory(C), list(columns), derive=derive).fit(
            train, train["y"].to_numpy(), season_weights(train, season, half_life))
        return m.predict_proba(block)
    return run


def equal_blend(runners: dict):
    def run(train, block, season):
        return normalise_rows(np.mean([r(train, block, season) for r in runners.values()], axis=0))
    return run


DRAW_BASE_COLUMNS = ["elo_diff", "lam_diff", "lam_home", "lam_away"]


def _draw_design(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    cols = []
    for c in columns:
        if c == "abs_elo_diff":
            cols.append(frame["elo_diff"].abs().to_numpy(float))
        elif c == "abs_lam_diff":
            cols.append(frame["lam_diff"].abs().to_numpy(float))
        elif c == "lam_total":
            cols.append((frame["lam_home"] + frame["lam_away"]).to_numpy(float))
        elif c == "lam_min":
            cols.append(np.minimum(frame["lam_home"], frame["lam_away"]).to_numpy(float))
        elif c == "draw_tendency":
            cols.append(((frame["h_draw20"] + frame["a_draw20"]) / 2).to_numpy(float))
        elif c == "tempo":
            cols.append(((frame["h_tot10"] + frame["a_tot10"]) / 2).to_numpy(float))
        else:
            cols.append(frame[c].to_numpy(float))
    return np.column_stack(cols)


class DrawOverlay:
    """Hierarchical draw model: P(D) from a dedicated binary logistic model; H vs A split
    taken from a base 3-way model's conditional P(H | not D).  Probabilities sum to one by
    construction; no constant is added to the draw probability."""

    def __init__(self, draw_columns: Sequence[str], C: float, half_life: float | None = None):
        self.draw_columns, self.C, self.half_life = list(draw_columns), C, half_life

    def fit_draw(self, train: pd.DataFrame, season: str):
        X = _draw_design(train, self.draw_columns)
        self.scaler = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=self.C, max_iter=2000).fit(
            self.scaler.transform(X), (train["y"].to_numpy() == 1).astype(int), sample_weight=season_weights(train, season, self.half_life))
        return self

    def p_draw(self, block: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(_draw_design(block, self.draw_columns)))[:, 1]

    @staticmethod
    def combine(base: np.ndarray, p_draw: np.ndarray) -> np.ndarray:
        not_draw = np.clip(base[:, 0] + base[:, 2], 1e-9, None)
        out = np.column_stack([(1 - p_draw) * base[:, 0] / not_draw, p_draw, (1 - p_draw) * base[:, 2] / not_draw])
        return normalise_rows(out)


def draw_overlay(base_runner, draw_columns: Sequence[str], C: float = 0.1, half_life: float | None = None):
    def run(train, block, season):
        base = base_runner(train, block, season)
        m = DrawOverlay(draw_columns, C, half_life).fit_draw(train, season)
        return DrawOverlay.combine(base, m.p_draw(block))
    return run
