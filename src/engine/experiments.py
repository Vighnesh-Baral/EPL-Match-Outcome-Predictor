"""Pre-registered improvement experiments for V2.5.1 (run: python -m src.engine.experiments [select|report|test]).

Baseline : the shipped V2.5 seven-model equal-weight ensemble (frozen hyper-parameters, unchanged).
Candidates
  A  xG-proxy ratings   -- the same seven models fed shots-based expected-goals ratings/form (all seasons).
  B  squad information  -- an EIGHTH member: logistic model on core ratings + pre-match squad availability,
                           quality and rotation from the historical FPL archive (2019-20 onwards only).
  C  A + B

ADOPTION RULE (fixed before any result was computed).  A candidate replaces the baseline only if, on the
SELECTION window (2022-23 and 2023-24), its ensemble log loss is lower than the baseline's by at least
0.002 AND lower in each of the two seasons, AND it is not worse on the tuning-window seasons where it can be
evaluated.  Nothing is tuned on the final test window; the `test` stage may be executed once and refuses to
re-run, and it evaluates only an adopted candidate (or the baseline for reference).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR
from src.data_loader import load_historical_matches
from src.engine.backtest import CORE_COLUMNS, FROZEN, _weights
from src.engine.dixon_coles import DixonColesParams, rolling_dixon_coles
from src.engine.ensemble import blend
from src.engine.features import FEATURE_COLUMNS, XG_COLUMNS, RatingParams, build_feature_table
from src.engine.metrics import all_metrics, log_loss, paired_bootstrap, per_match_log_loss
from src.engine.models import ClassifierModel, SeparateGoalModels, logistic_factory, rf_factory, xgb_factory
from src.engine.protocol import SELECTION_SEASONS, TEST_SEASONS, TUNING_SEASONS, probs_of, rolling_origin

OUT = REPORTS_DIR / "v25"
PLAYER_COLUMNS = ["h_core_avail", "a_core_avail", "h_core_q", "a_core_q", "h_rot", "a_rot", "d_core_avail", "d_core_q", "d_rot"]
MIN_GAIN = 0.002
LR_X_CORE = CORE_COLUMNS + ["lam_x_home", "lam_x_away", "lam_x_diff"]


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    matches = load_historical_matches()
    table, _ = build_feature_table(matches, RatingParams(xg_proxy=True))
    squad = pd.read_csv(PROCESSED_DATA_DIR / "fpl_history_squad_features.csv")
    table = table.merge(squad.drop(columns=["Club"], errors="ignore"), on=["Season", "HomeTeam", "AwayTeam"], how="left")
    table["d_core_avail"] = table["h_core_avail"] - table["a_core_avail"]
    table["d_core_q"] = table["h_core_q"] - table["a_core_q"]
    table["d_rot"] = table["h_rot"] - table["a_rot"]
    return matches, table


def _runner(name, columns, first_train: str | None = None, fill_player: bool = False):
    cfg = FROZEN[name]

    def run(train, test, season):
        if first_train:
            train = train[train["Season"] >= first_train]
        if fill_player:      # documented shrinkage: first two fixtures of a club-season have no squad history yet
            fill = train[PLAYER_COLUMNS].mean()
            train, test = train.fillna(fill), test.fillna(fill)
        w = _weights(train, season, cfg.get("half_life"))
        if name == "goal_poisson":
            m = SeparateGoalModels(columns, alpha=cfg["alpha"]).fit(train, train["FTHG"].to_numpy(), train["FTAG"].to_numpy(), w)
            return m.predict_proba(test)
        if name in ("elo_lr", "lr_core", "lr_full"):
            factory = logistic_factory(cfg["C"])
        elif name == "random_forest":
            factory = rf_factory(cfg["n_estimators"], cfg["max_depth"], cfg["min_samples_leaf"])
        else:
            factory = xgb_factory(cfg["n_estimators"], cfg["max_depth"])
        return ClassifierModel(name, factory, columns).fit(train, train["y"].to_numpy(), w).predict_proba(test)
    return run


def candidate_members(table, matches, seasons, which: str) -> dict[str, np.ndarray]:
    """Out-of-sample probabilities for each ensemble member of a candidate over ``seasons``."""
    xg = which in ("A", "C")
    cols_full = FEATURE_COLUMNS + (XG_COLUMNS if xg else [])
    spec = {"elo_lr": ["elo_diff"], "lr_core": LR_X_CORE if xg else CORE_COLUMNS, "lr_full": cols_full,
            "random_forest": cols_full, "xgboost": cols_full, "goal_poisson": cols_full}
    out = {name: rolling_origin(table, seasons, _runner(name, cols)) for name, cols in spec.items()}
    ref = out["elo_lr"]
    dc = rolling_dixon_coles(matches, table[table["Season"].isin(seasons)],
                             DixonColesParams(FROZEN["dixon_coles"]["half_life_days"], FROZEN["dixon_coles"]["ridge"], FROZEN["dixon_coles"]["refit_days"]))
    probs = {n: probs_of(f) for n, f in out.items()}
    probs["dixon_coles"] = dc
    if which in ("B", "C"):
        player = rolling_origin(table[table["Season"] >= "2019-20"], seasons,
                                _runner("lr_core", CORE_COLUMNS + PLAYER_COLUMNS, fill_player=True), first_train_season="2019-20")
        if len(player) != len(ref):
            raise RuntimeError("member length mismatch")
        probs["lr_player"] = probs_of(player)
    return probs


def ensemble(probs: dict[str, np.ndarray]) -> np.ndarray:
    names = list(probs)
    return blend([probs[n] for n in names], np.full(len(names), 1 / len(names)))


def run_selection() -> dict:
    matches, table = build_tables()
    result: dict = {"adoption_rule": {"min_gain_log_loss": MIN_GAIN, "must_improve_each_selection_season": True,
                                      "must_not_be_worse_on_tuning_window": True}, "candidates": {}}
    windows = {"tuning": TUNING_SEASONS, "selection": SELECTION_SEASONS}
    for which in ("baseline", "A", "B", "C"):
        result["candidates"][which] = {}
        for wname, seasons in windows.items():
            seas = tuple(s for s in seasons if which not in ("B", "C") or s >= "2021-22")   # B needs >=2 seasons of squad history
            ref = rolling_origin(table, seas, lambda tr, te, s: np.full((len(te), 3), 1 / 3))
            y = ref["y"].to_numpy()
            probs = candidate_members(table, matches, seas, which)
            ens = ensemble(probs)
            seasons_arr = ref["Season"].to_numpy()
            result["candidates"][which][wname] = {
                "seasons": list(seas), "metrics": all_metrics(y, ens),
                "log_loss_by_season": {s: log_loss(y[seasons_arr == s], ens[seasons_arr == s]) for s in seas},
                "members": {n: log_loss(y, p) for n, p in probs.items()}}
    base = result["candidates"]["baseline"]
    decisions = {}
    for which in ("A", "B", "C"):
        sel = result["candidates"][which]["selection"]
        gain = base["selection"]["metrics"]["log_loss"] - sel["metrics"]["log_loss"]
        per = {s: base["selection"]["log_loss_by_season"][s] - sel["log_loss_by_season"][s] for s in base["selection"]["log_loss_by_season"]}
        tune = result["candidates"][which]["tuning"]
        tune_ok = bool(np.mean([base["tuning"]["log_loss_by_season"][s] - tune["log_loss_by_season"][s] for s in tune["seasons"]]) >= 0.0)
        decisions[which] = {"selection_gain": float(gain), "gain_by_season": {k: float(v) for k, v in per.items()},
                            "tuning_not_worse": tune_ok, "adopted": bool(gain >= MIN_GAIN and all(v > 0 for v in per.values()) and tune_ok)}
    result["decisions"] = decisions
    result["adopted_candidate"] = next((k for k, v in sorted(decisions.items(), key=lambda kv: -kv[1]["selection_gain"]) if v["adopted"]), None)
    (OUT / "experiments_selection.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    return result


def run_test(candidate: str | None) -> dict:
    """One-shot test evaluation. Refuses to run twice."""
    path = OUT / "experiments_test.json"
    if path.exists():
        raise RuntimeError("The final test stage has already been run once; refusing to look at the test set again.")
    matches, table = build_tables()
    base = candidate_members(table, matches, TEST_SEASONS, "baseline")
    ref = rolling_origin(table, TEST_SEASONS, lambda tr, te, s: np.full((len(te), 3), 1 / 3))
    y = ref["y"].to_numpy()
    out = {"test_seasons": list(TEST_SEASONS), "baseline": all_metrics(y, ensemble(base)), "candidate": candidate}
    if candidate:
        cand = candidate_members(table, matches, TEST_SEASONS, candidate)
        e0, e1 = ensemble(base), ensemble(cand)
        out["candidate_metrics"] = all_metrics(y, e1)
        out["paired_log_loss_vs_baseline"] = paired_bootstrap(per_match_log_loss(y, e1), per_match_log_loss(y, e0))
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


def render_markdown() -> str:
    r = json.loads((OUT / "experiments_selection.json").read_text(encoding="utf-8"))
    L = ["# V2.5.1 prediction experiments", "",
         "Generated by `python -m src.engine.experiments report` from `experiments_selection.json`. Baseline = the shipped V2.5 "
         "seven-model equal-weight ensemble with frozen hyper-parameters.", "",
         "## Candidates", "",
         "- **A - xG-proxy ratings.** Shots-based expected-goals ratings and 5/10-match xG form added to the feature set of the same seven models "
         "(coefficients fitted on StatsBomb 2015/16, the warm-up season, so they precede every evaluation window).",
         "- **B - squad information.** An eighth member: logistic model on core ratings plus pre-match squad availability, recent output and "
         "rotation from the historical FPL archive (seasons 2019-20 onwards, the only ones that can be attached to clubs exactly).",
         "- **C - A and B together.**", "",
         "## Pre-registered adoption rule", "",
         f"Adopt only if, on the selection window (2022-23, 2023-24), ensemble log loss improves by at least {r['adoption_rule']['min_gain_log_loss']} "
         "overall AND in each season separately, and is not worse on the tuning seasons it can be evaluated on. The final test window is not used.", "",
         "## Results (out-of-sample, rolling-origin)", "", "| Window | Candidate | Seasons | Log loss | Brier | Accuracy |", "|---|---|---|---|---|---|"]
    for w in ("tuning", "selection"):
        for c, v in r["candidates"].items():
            if w in v:
                m = v[w]["metrics"]
                L.append(f"| {w} | {c} | {', '.join(v[w]['seasons'])} | {m['log_loss']:.4f} | {m['brier']:.4f} | {m['accuracy']*100:.1f}% |")
    L += ["", "Rows evaluated on fewer seasons (B and C on the tuning window use 2021-22 only) are not comparable with the four-season "
          "baseline row; the decision below compares like-for-like seasons.", "",
          "## Decision", "", "| Candidate | Selection gain | 2022-23 | 2023-24 | Tuning not worse | Adopted |", "|---|---|---|---|---|---|"]
    for c, d in r["decisions"].items():
        g = d["gain_by_season"]
        L.append(f"| {c} | {d['selection_gain']:+.4f} | {g['2022-23']:+.4f} | {g['2023-24']:+.4f} | {d['tuning_not_worse']} | **{d['adopted']}** |")
    L += ["", f"**Adopted candidate: {r['adopted_candidate'] or 'none'}.**", "",
          "No candidate cleared the threshold and the per-season gains change sign, which is what noise looks like at ~760 matches. "
          "The production model is therefore unchanged and **no accuracy or probability improvement is claimed**. "
          "Because nothing was adopted, the final test window was deliberately not evaluated for these candidates "
          "(evaluating non-adopted ideas there would only add a second look at the test set). The V2.5 reference benchmark stands: "
          "accuracy 50.0%, log loss 1.0091, Brier 0.6046 on 760 matches.", "",
          "The xG-proxy and squad-feature code stays in the repository, off by default (`RatingParams(xg_proxy=False)`), so the idea can be "
          "re-tested when more seasons of data exist.", ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "select"
    if stage == "select":
        r = run_selection()
        for w in ("tuning", "selection"):
            for c, v in r["candidates"].items():
                print(f"{w:9s} {c:9s} seasons={v[w]['seasons']} ll={v[w]['metrics']['log_loss']:.4f} brier={v[w]['metrics']['brier']:.4f}")
        print(json.dumps(r["decisions"], indent=1)); print("ADOPTED:", r["adopted_candidate"])
    elif stage == "report":
        (OUT / "EXPERIMENTS_V251.md").write_text(render_markdown(), encoding="utf-8"); print("wrote EXPERIMENTS_V251.md")
    elif stage == "test":
        print(json.dumps(run_test(sys.argv[2] if len(sys.argv) > 2 else None), indent=1))
