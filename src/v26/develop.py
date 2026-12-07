"""Development-window experiments (2017-18 .. 2020-21 only).

Run:  python -m src.v26.develop [stage ...]   stages: baseline ablation poisson draw ensemble calibration select
Writes reports/v26/dev_<stage>.json.  Never reads validation or holdout seasons.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.engine.backtest import CORE_COLUMNS, FROZEN, MODEL_ORDER
from src.engine.features import FEATURE_COLUMNS, FEATURE_GROUPS
from src.engine.metrics import log_loss
from src.engine.protocol import rolling_origin
from src.v26 import candidates as C
from src.v26 import oos
from src.v26.calibration import nested_calibrate
from src.v26.data import OUT_DIR, load_table
from src.v26.evaluate import full_report, paired_block_bootstrap, summary
from src.v26.protocol import DEV_SEASONS, assert_not_holdout, write_json
from src.v26.stacking import nested_stack
from src.v26.team_features import EXTRA_GROUPS

SEASONS = DEV_SEASONS
assert_not_holdout(SEASONS)
for s in SEASONS:
    if s >= "2021-22":
        raise RuntimeError("Development code must not touch validation seasons.")


def _row(frame, ref=None):
    s = summary(frame)
    out = {k: s[k] for k in ("n", "log_loss", "brier", "rps", "accuracy", "ece_home", "ece_draw", "ece_away", "ece_mean", "mean_p_draw")}
    out["per_season_log_loss"] = {k: float(log_loss(g["y"].to_numpy(), g[["p_H", "p_D", "p_A"]].to_numpy())) for k, g in frame.groupby("Season")}
    if ref is not None:
        b = paired_block_bootstrap(frame, ref)
        out["vs_v25_wf"] = {k: b[k] for k in ("log_loss_diff", "log_loss_ci95", "p_a_better_log_loss", "brier_diff", "seasons_a_better")}
    return out


class Ctx:
    def __init__(self):
        self.matches, self.table = load_table()
        self.members = {n: oos.get(f"v25_{n}", C.v25_member(n, self.matches), self.table, SEASONS) for n in MODEL_ORDER}
        self.v25 = oos.combine([self.members[n] for n in MODEL_ORDER])

    def get(self, name, runner):
        return oos.get(name, runner, self.table, SEASONS)


def stage_baseline(ctx: Ctx) -> dict:
    res = {"v25_ensemble_walk_forward": _row(ctx.v25)}
    for n in MODEL_ORDER:
        res[f"v25_{n}"] = _row(ctx.members[n], ctx.v25)
    clim = ctx.get("climatology", lambda tr, b, s: np.tile(np.bincount(tr["y"], minlength=3) / len(tr), (len(b), 1)))
    res["climatology"] = _row(clim, ctx.v25)
    # V2.5's own protocol (refit once per season, complete seasons only) for reference
    from src.engine.backtest import make_runner
    season_refit = [rolling_origin(ctx.table, SEASONS, make_runner(n, ctx.matches)) for n in MODEL_ORDER]
    sr = oos.combine([f.sort_values(["Date", "HomeTeam", "AwayTeam"], kind="stable").reset_index(drop=True) for f in season_refit])
    res["v25_ensemble_season_refit"] = _row(sr, ctx.v25)
    res["v25_full_report"] = full_report(ctx.v25)
    return res


def stage_ablation(ctx: Ctx) -> dict:
    res = {}
    gp_cfg = FROZEN["goal_poisson"]
    lr_cfg = FROZEN["lr_full"]
    base_sets = {"v25_features": list(FEATURE_COLUMNS)}
    for g, cols in EXTRA_GROUPS.items():
        base_sets[f"v25_plus_{g}"] = list(FEATURE_COLUMNS) + cols
    base_sets["v25_plus_all_extra"] = list(FEATURE_COLUMNS) + sum(EXTRA_GROUPS.values(), [])
    for g in FEATURE_GROUPS:
        base_sets[f"v25_minus_{g}"] = [c for c in FEATURE_COLUMNS if c not in FEATURE_GROUPS[g]]
    base_sets["core_goal_ratings_context"] = list(CORE_COLUMNS)
    base_sets["core_plus_elo"] = list(CORE_COLUMNS) + FEATURE_GROUPS["elo"]
    for label, cols in base_sets.items():
        gp = ctx.get(f"abl_gp_{label}", C.goal_poisson(cols, gp_cfg["alpha"], gp_cfg["half_life"]))
        lr = ctx.get(f"abl_lr_{label}", C.logistic(cols, lr_cfg["C"], lr_cfg["half_life"]))
        res[label] = {"n_features": len(cols), "goal_poisson": _row(gp, ctx.v25), "logistic": _row(lr, ctx.v25)}
    # correlation of the extra groups with existing features (redundancy check)
    t = ctx.table[ctx.table["Season"].isin(SEASONS)]
    corr = {}
    for g, cols in EXTRA_GROUPS.items():
        c = t[cols + FEATURE_COLUMNS].corr().loc[cols, FEATURE_COLUMNS].abs()
        corr[g] = {col: {"max_abs_corr": float(c.loc[col].max()), "with": str(c.loc[col].idxmax())} for col in cols}
    res["_redundancy"] = corr
    return res


def stage_poisson(ctx: Ctx) -> dict:
    res = {}
    for alpha in (0.3, 1.0, 3.0, 10.0):
        for hl in (None, 3.0, 8.0):
            for rho in (True, False):
                name = f"gp_a{alpha}_hl{hl}_rho{int(rho)}"
                res[name] = _row(ctx.get(name, C.goal_poisson(FEATURE_COLUMNS, alpha, hl, rho)), ctx.v25)
    for alpha in (1.0, 3.0):
        name = f"gp_core_elo_a{alpha}"
        res[name] = _row(ctx.get(name, C.goal_poisson(list(CORE_COLUMNS) + FEATURE_GROUPS["elo"], alpha)), ctx.v25)
    for hl in (365.0, 550.0, 900.0):
        for ridge in (1.0, 2.0, 5.0):
            name = f"dc_hl{int(hl)}_r{ridge}"
            res[name] = _row(ctx.get(name, C.dixon_coles(ctx.matches, hl, ridge)), ctx.v25)
            name = f"dc_hl{int(hl)}_r{ridge}_norho"
            res[name] = _row(ctx.get(name, C.dixon_coles(ctx.matches, hl, ridge, use_rho=False)), ctx.v25)
    return res


DRAW_SETS = {
    "closeness": ["abs_elo_diff", "abs_lam_diff", "lam_total"],
    "closeness_min": ["abs_elo_diff", "abs_lam_diff", "lam_total", "lam_min"],
    "closeness_tendency": ["abs_elo_diff", "abs_lam_diff", "lam_total", "draw_tendency", "tempo"],
}


def stage_draw(ctx: Ctx) -> dict:
    res = {"v25_ensemble": {"summary": _row(ctx.v25), "draw": full_report(ctx.v25, by_team=False)["draw"]}}
    gp_cfg = FROZEN["goal_poisson"]
    v25_blend = lambda: C.equal_blend(C.v25_members(ctx.matches))  # noqa: E731
    for label, cols in DRAW_SETS.items():
        for c in (0.01, 0.1, 1.0):
            name = f"draw_gp_{label}_C{c}"
            f = ctx.get(name, C.draw_overlay(C.goal_poisson(FEATURE_COLUMNS, gp_cfg["alpha"]), cols, c))
            res[name] = {"summary": _row(f, ctx.v25), "draw": full_report(f, by_team=False)["draw"]}
    # overlay on the full V2.5 ensemble (computed from cached member predictions + a draw model per block)
    for label in ("closeness", "closeness_tendency"):
        name = f"draw_on_v25_{label}_C0.1"
        overlay = ctx.get(f"drawonly_{label}_C0.1", _draw_only(DRAW_SETS[label], 0.1))
        P = C.DrawOverlay.combine(ctx.v25[["p_H", "p_D", "p_A"]].to_numpy(), overlay["p_D"].to_numpy())
        f = oos.with_probs(ctx.v25, P)
        res[name] = {"summary": _row(f, ctx.v25), "draw": full_report(f, by_team=False)["draw"]}
    return res


def _draw_only(cols, c):
    def run(train, block, season):
        m = C.DrawOverlay(cols, c).fit_draw(train, season)
        d = m.p_draw(block)
        return np.column_stack([(1 - d) / 2, d, (1 - d) / 2])
    return run


def ensemble_pool(ctx: Ctx) -> dict:
    gp_cfg = FROZEN["goal_poisson"]
    pool = dict(ctx.members)
    return pool


def stage_ensemble(ctx: Ctx) -> dict:
    m = dict(ctx.members)
    m["gp_norho"] = ctx.get("gp_a1.0_hlNone_rho0", C.goal_poisson(FEATURE_COLUMNS, 1.0, None, False))
    m["dc365"] = ctx.get("dc_hl365_r2.0", C.dixon_coles(ctx.matches, 365.0, 2.0))
    m["dc365_norho"] = ctx.get("dc_hl365_r2.0_norho", C.dixon_coles(ctx.matches, 365.0, 2.0, use_rho=False))
    m["gp_core"] = ctx.get("abl_gp_core_goal_ratings_context", C.goal_poisson(list(CORE_COLUMNS), 1.0, None))
    combos = {
        "v25_equal_7": MODEL_ORDER,
        "goal_poisson_only": ["goal_poisson"],
        "gp_dc": ["goal_poisson", "dixon_coles"],
        "gp_dc_elo": ["goal_poisson", "dixon_coles", "elo_lr"],
        "gp_dc_lrfull": ["goal_poisson", "dixon_coles", "lr_full"],
        "gp_dc_elo_lrfull": ["goal_poisson", "dixon_coles", "elo_lr", "lr_full"],
        "linear_and_goal_5": ["elo_lr", "lr_core", "lr_full", "goal_poisson", "dixon_coles"],
        "no_trees_no_dc": ["elo_lr", "lr_core", "lr_full", "goal_poisson"],
        "v25_with_gp_norho": ["elo_lr", "lr_core", "lr_full", "random_forest", "xgboost", "gp_norho", "dixon_coles"],
        "v25_with_dc365": ["elo_lr", "lr_core", "lr_full", "random_forest", "xgboost", "goal_poisson", "dc365"],
        "gpnorho_dc365": ["gp_norho", "dc365"],
        "gpnorho_dc365_lrcore": ["gp_norho", "dc365", "lr_core"],
        "gpnorho_dc365_lrcore_elo": ["gp_norho", "dc365", "lr_core", "elo_lr"],
        "gpcore_dc365": ["gp_core", "dc365"],
        "gpcore_gpnorho_dc365": ["gp_core", "gp_norho", "dc365"],
        "dc365_norho_only": ["dc365_norho"],
        "gpnorho_dc365norho": ["gp_norho", "dc365_norho"],
        "gpnorho_dc365norho_lrcore": ["gp_norho", "dc365_norho", "lr_core"],
        "gpcore_gpnorho_dc365norho": ["gp_core", "gp_norho", "dc365_norho"],
        "v25_dc_replaced_by_dc365norho": ["elo_lr", "lr_core", "lr_full", "random_forest", "xgboost", "goal_poisson", "dc365_norho"],
    }
    res = {}
    for k, names in combos.items():
        res[f"equal_{k}"] = _row(oos.combine([m[n] for n in names]), ctx.v25)
    for shrink in (0.0, 0.05, 0.2):
        f, w = nested_stack([m[n] for n in MODEL_ORDER], MODEL_ORDER, shrink)
        res[f"nested_stack_all7_shrink{shrink}"] = {**_row(f, ctx.v25), "weights_by_season": w}
    f, w = nested_stack([m[n] for n in ["goal_poisson", "dixon_coles", "elo_lr", "lr_full"]],
                        ["goal_poisson", "dixon_coles", "elo_lr", "lr_full"], 0.05)
    res["nested_stack_gp_dc_elo_lrfull_shrink0.05"] = {**_row(f, ctx.v25), "weights_by_season": w}
    pool = ["elo_lr", "lr_core", "lr_full", "random_forest", "xgboost", "goal_poisson", "dixon_coles", "gp_norho", "dc365", "gp_core"]
    for shrink in (0.05, 0.2):
        f, w = nested_stack([m[n] for n in pool], pool, shrink)
        res[f"nested_stack_pool10_shrink{shrink}"] = {**_row(f, ctx.v25), "weights_by_season": w}
    return res


def stage_calibration(ctx: Ctx) -> dict:
    res = {}
    gpn = ctx.get("gp_a1.0_hlNone_rho0", C.goal_poisson(FEATURE_COLUMNS, 1.0, None, False))
    dcn = ctx.get("dc_hl365_r2.0_norho", C.dixon_coles(ctx.matches, 365.0, 2.0, use_rho=False))
    targets = {"v25_equal_7": ctx.v25, "gp_dc": oos.combine([ctx.members["goal_poisson"], ctx.members["dixon_coles"]]),
               "gpnorho_dc365norho": oos.combine([gpn, dcn]), "dc365_norho_only": dcn}
    for tname, frame in targets.items():
        res[tname] = {"uncalibrated": _row(frame, ctx.v25)}
        for method in ("temperature", "isotonic_ovr", "dirichlet_diag"):
            f, info = nested_calibrate(frame, method)
            res[tname][method] = {**_row(f, ctx.v25), "fits": info}
    return res


def stage_select(ctx: Ctx) -> dict:
    """Pools every development candidate (single models, ensembles, draw overlays, calibrated variants) and
    applies the pre-registered selection rule; writes the pre-registration for the validation run."""
    from src.v26.acceptance import ACCEPTANCE, select
    pool = {}
    for stage in ("ablation", "poisson", "ensemble", "draw", "calibration"):
        data = json.loads((OUT_DIR / f"dev_{stage}.json").read_text())
        for k, v in data.items():
            if k.startswith("_") or k.startswith("v25_ensemble"):
                continue
            if stage == "ablation":
                for model in ("goal_poisson", "logistic"):
                    pool[f"abl_{model}_{k}"] = v[model]
            elif stage == "draw":
                pool[k] = v["summary"]
            elif stage == "calibration":
                for method, r in v.items():
                    if method != "uncalibrated":
                        pool[f"{k}+{method}"] = r
            else:
                pool[k] = v
    pool = {k: v for k, v in pool.items() if "vs_v25_wf" in v and k != "equal_v25_equal_7"}
    v25 = _row(ctx.v25)
    res = select(pool, v25)
    res["v25_dev"] = v25
    chosen = res["chosen"]
    prereg = {"written_utc": __import__("src.v26.protocol", fromlist=["utc_now"]).utc_now(),
              "candidate": chosen, "candidate_definition": CANDIDATE_DEFINITIONS.get(chosen),
              "baseline": "V2.5 seven-model equal-weight ensemble, frozen hyper-parameters, same walk-forward protocol",
              "validation_seasons": ["2021-22", "2022-23", "2023-24"], "refit_days": 28, "acceptance": ACCEPTANCE,
              "dev_gain_note": "the development gain is optimistic: it is the best of n_candidates_considered configurations",
              "n_candidates_considered": res["n_candidates_considered"]}
    path = OUT_DIR / "preregistration.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing["candidate"] != chosen:
            raise RuntimeError(f"Re-run selected {chosen!r} but the committed pre-registration names {existing['candidate']!r}; "
                               "results are not reproducing. Investigate before overwriting.")
        res["preregistration"] = "existing pre-registration kept (same candidate reproduced)"
    else:
        write_json(path, prereg)
    return res


CANDIDATE_DEFINITIONS = {
    "equal_gpnorho_dc365norho": {
        "members": {"goal_poisson_independent": {"features": "V2.5 FEATURE_COLUMNS (54)", "alpha": 1.0, "half_life": None, "rho": 0.0},
                    "dixon_coles_rates_independent": {"half_life_days": 365.0, "ridge": 2.0, "refit_days": 14, "rho": 0.0}},
        "weights": "equal (0.5 / 0.5)", "calibration": "none"},
}


STAGES = {"baseline": stage_baseline, "ablation": stage_ablation, "poisson": stage_poisson, "draw": stage_draw,
          "ensemble": stage_ensemble, "calibration": stage_calibration,
          "select": stage_select}


def main(argv):
    ctx = Ctx()
    for stage in argv or list(STAGES):
        print(f"== stage {stage}", flush=True)
        res = STAGES[stage](ctx)
        write_json(OUT_DIR / f"dev_{stage}.json", res)
        oos.LOG.frame().to_csv(OUT_DIR / "_cache" / f"fitlog_{stage}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
