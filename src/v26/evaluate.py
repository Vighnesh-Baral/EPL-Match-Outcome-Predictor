"""Extended evaluation for V2.6: full metric suite, per-class P/R, confusion matrix, calibration,
per-season and per-team breakdowns, draw discrimination and week-block paired bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.engine.metrics import (all_metrics, expected_calibration_error, per_match_brier, per_match_log_loss,
                                reliability_table)
from src.v26.protocol import covid_mask, probs

CLASSES = ("H", "D", "A")


def per_class(y: np.ndarray, p: np.ndarray) -> dict:
    pred = p.argmax(axis=1)
    out = {}
    for k, c in enumerate(CLASSES):
        tp = int(((pred == k) & (y == k)).sum())
        out[c] = {"precision": tp / max(int((pred == k).sum()), 1), "recall": tp / max(int((y == k).sum()), 1),
                  "predicted": int((pred == k).sum()), "actual": int((y == k).sum())}
    return out


def confusion(y: np.ndarray, p: np.ndarray) -> list[list[int]]:
    pred = p.argmax(axis=1)
    return [[int(((y == i) & (pred == j)).sum()) for j in range(3)] for i in range(3)]


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Mann-Whitney AUC (ties count half)."""
    from scipy.stats import rankdata
    pos, n_pos = label.astype(bool), int(label.sum())
    n_neg = len(label) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def draw_report(y: np.ndarray, p: np.ndarray) -> dict:
    d = (y == 1).astype(float)
    pd_ = p[:, 1]
    ll_bin = -np.mean(d * np.log(np.clip(pd_, 1e-12, 1)) + (1 - d) * np.log(np.clip(1 - pd_, 1e-12, 1)))
    base = d.mean()
    ll_base = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    return {"draw_auc": auc(pd_, d), "draw_binary_log_loss": float(ll_bin), "draw_binary_log_loss_constant_rate": float(ll_base),
            "draw_brier": float(np.mean((pd_ - d) ** 2)), "mean_p_draw": float(pd_.mean()), "observed_draw_rate": float(base),
            "mean_p_draw_when_draw": float(pd_[d == 1].mean()), "mean_p_draw_when_not": float(pd_[d == 0].mean()),
            "max_p_draw": float(pd_.max()), "ece_draw": expected_calibration_error(y, p, 1),
            "reliability_draw": reliability_table(y, p, 1, bins=8)}


def summary(frame: pd.DataFrame) -> dict:
    y, p = frame["y"].to_numpy(), probs(frame)
    m = all_metrics(y, p)
    m["ece_mean"] = float(np.mean([m["ece_home"], m["ece_draw"], m["ece_away"]]))
    return m


def full_report(frame: pd.DataFrame, by_team: bool = True) -> dict:
    y, p = frame["y"].to_numpy(), probs(frame)
    out = {"overall": summary(frame), "per_class": per_class(y, p), "confusion_rows_actual_HDA_cols_pred_HDA": confusion(y, p),
           "draw": draw_report(y, p),
           "reliability": {c: reliability_table(y, p, k, bins=10) for k, c in enumerate(CLASSES)},
           "per_season": {s: summary(g) for s, g in frame.groupby("Season")}}
    cm = covid_mask(frame)
    if cm.any():
        out["covid_period"] = summary(frame[cm])
        out["non_covid"] = summary(frame[~cm])
    if by_team:
        ll = per_match_log_loss(y, p)
        acc = (p.argmax(axis=1) == y).astype(float)
        f = frame.assign(_ll=ll, _acc=acc)
        out["by_home_team"] = {t: {"n": int(len(g)), "log_loss": float(g["_ll"].mean()), "accuracy": float(g["_acc"].mean())}
                               for t, g in f.groupby("HomeTeam")}
        out["by_away_team"] = {t: {"n": int(len(g)), "log_loss": float(g["_ll"].mean()), "accuracy": float(g["_acc"].mean())}
                               for t, g in f.groupby("AwayTeam")}
    return out


def week_blocks(frame: pd.DataFrame) -> np.ndarray:
    d = pd.to_datetime(frame["Date"])
    iso = d.dt.isocalendar()
    return (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()


def paired_block_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 4000, seed: int = 26) -> dict:
    """Paired comparison of A vs B (negative = A better) resampling whole match-weeks.

    Matches in the same week share conditions (fixture congestion, weather, refereeing trends),
    so resampling weeks rather than single matches gives a more honest interval.
    """
    key = ["Date", "HomeTeam", "AwayTeam"]
    m = a.merge(b, on=key, suffixes=("_a", "_b"), validate="one_to_one")
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError("Paired frames do not contain the same matches.")
    y = m["y_a"].to_numpy()
    pa = m[["p_H_a", "p_D_a", "p_A_a"]].to_numpy()
    pb = m[["p_H_b", "p_D_b", "p_A_b"]].to_numpy()
    dll = per_match_log_loss(y, pa) - per_match_log_loss(y, pb)
    dbr = per_match_brier(y, pa) - per_match_brier(y, pb)
    blocks = week_blocks(m)
    uniq, inv = np.unique(blocks, return_inverse=True)
    sums_ll = np.bincount(inv, dll)
    sums_br = np.bincount(inv, dbr)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot_ll = sums_ll[pick].sum(axis=1) / counts[pick].sum(axis=1)
    boot_br = sums_br[pick].sum(axis=1) / counts[pick].sum(axis=1)
    per_season = {s: float(dll[(m["Season_a"] == s).to_numpy()].mean()) for s in sorted(m["Season_a"].unique())}
    return {"n": int(len(m)), "n_week_blocks": int(len(uniq)),
            "log_loss_diff": float(dll.mean()), "log_loss_ci95": [float(x) for x in np.percentile(boot_ll, [2.5, 97.5])],
            "p_a_better_log_loss": float((boot_ll < 0).mean()),
            "brier_diff": float(dbr.mean()), "brier_ci95": [float(x) for x in np.percentile(boot_br, [2.5, 97.5])],
            "p_a_better_brier": float((boot_br < 0).mean()), "log_loss_diff_by_season": per_season,
            "seasons_a_better": int(sum(v < 0 for v in per_season.values())), "n_seasons": len(per_season)}
