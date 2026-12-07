"""V2.7 prediction experiment: does dynamic team strength add out-of-sample information to V2.5?

Pre-registered question (written before running): replace the V2.5 goal-Poisson and logistic members by
versions that also see the dynamic strength features (attack/defence/midfield-control/goalkeeping and their
implied expected goals); compare the equal-weight ensemble with V2.5 by chronological walk-forward
(28-day refits, same protocol as V2.6) on the DEVELOPMENT window only (2017-18..2020-21).

The validation window was already used for the V2.6 acceptance test and the holdout is protected, so
neither is touched here.  A positive result would NOT adopt anything: it would only justify a
pre-registered prospective test.  Run:  python -m src.v27.experiment
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.engine.backtest import FROZEN, MODEL_ORDER
from src.engine.features import FEATURE_COLUMNS
from src.v26 import candidates as C
from src.v26 import oos
from src.v27.data import prepare
from src.v26.evaluate import draw_report, paired_block_bootstrap, summary
from src.v26.protocol import DEV_SEASONS, assert_not_holdout, utc_now, write_json
from src.v27.dynamic_strength import run as dyn_run

from src.config import REPORTS_DIR
OUT = REPORTS_DIR / "v27"
SEASONS = DEV_SEASONS
assert_not_holdout(SEASONS)
DYN_COLUMNS = ["h_dyn_att", "h_dyn_def", "h_dyn_mid", "h_dyn_gk", "a_dyn_att", "a_dyn_def", "a_dyn_mid", "a_dyn_gk",
               "dyn_xg_h", "dyn_xg_a", "dyn_xg_diff"]
GROUPS = {"goals_only": ["h_dyn_att", "h_dyn_def", "a_dyn_att", "a_dyn_def", "dyn_xg_h", "dyn_xg_a", "dyn_xg_diff"],
          "all_components": DYN_COLUMNS}


def _pick(f):
    return {k: f[k] for k in ("log_loss", "brier", "accuracy", "ece_mean", "ece_draw")}


def run() -> dict:
    matches, table, quarantine = prepare()   # quality-checked view: impossible values set to missing, logged
    feats, _ = dyn_run(matches)
    table = table.merge(feats, on=["Date", "HomeTeam", "AwayTeam"], how="left", validate="one_to_one")
    if table[DYN_COLUMNS].isna().any().any():
        raise ValueError("Dynamic features failed to align.")
    # leakage guard: the first match of every team-season must see features independent of that match's own result
    members = {n: oos.get(f"v27clean_v25_{n}", C.v25_member(n, matches), table, SEASONS) for n in MODEL_ORDER}
    v25 = oos.combine([members[n] for n in MODEL_ORDER])
    gp, lr = FROZEN["goal_poisson"], FROZEN["lr_full"]
    res = {"run_utc": utc_now(), "window": list(SEASONS), "status": "experimental; development window only",
           "data": {"view": "src.quality.clean (quarantine applied)", "quarantined_rows": int(len(quarantine))},
           "v25": _pick(summary(v25)), "variants": {}}
    for label, cols in GROUPS.items():
        cand = {"goal_poisson": oos.get(f"v27clean_gp_{label}", C.goal_poisson(list(FEATURE_COLUMNS) + cols, gp["alpha"], gp["half_life"]), table, SEASONS),
                "lr_full": oos.get(f"v27clean_lr_{label}", C.logistic(list(FEATURE_COLUMNS) + cols, lr["C"], lr["half_life"]), table, SEASONS)}
        ens = oos.combine([cand.get(n, members[n]) for n in MODEL_ORDER])
        v = {"members_vs_v25_member": {}, "ensemble": _pick(summary(ens)), "ensemble_vs_v25": paired_block_bootstrap(ens, v25),
             "draw_auc": draw_report(ens["y"].to_numpy(), ens[["p_H", "p_D", "p_A"]].to_numpy())["draw_auc"],
             "v25_draw_auc": draw_report(v25["y"].to_numpy(), v25[["p_H", "p_D", "p_A"]].to_numpy())["draw_auc"]}
        for n, f in cand.items():
            v["members_vs_v25_member"][n] = {"candidate": _pick(summary(f)), "v25_member": _pick(summary(members[n])),
                                             "paired": paired_block_bootstrap(f, members[n])}
        res["variants"][label] = v
    write_json(OUT / "dynamic_strength_experiment.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print("V2.5 dev ensemble", {k: round(x, 4) for k, x in r["v25"].items()})
    for k, v in r["variants"].items():
        b = v["ensemble_vs_v25"]
        print(f"{k:15s} ens ll={v['ensemble']['log_loss']:.4f} d={b['log_loss_diff']:+.4f} CI[{b['log_loss_ci95'][0]:+.4f},{b['log_loss_ci95'][1]:+.4f}] "
              f"Brier d={b['brier_diff']:+.4f} seasons_better={b['seasons_a_better']}/{b['n_seasons']}")
        for n, m in v["members_vs_v25_member"].items():
            p = m["paired"]; print(f"   member {n:12s} d_ll={p['log_loss_diff']:+.4f} CI[{p['log_loss_ci95'][0]:+.4f},{p['log_loss_ci95'][1]:+.4f}]")
