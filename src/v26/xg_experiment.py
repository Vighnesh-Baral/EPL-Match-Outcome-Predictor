"""Exploratory expected-goals experiment (run AFTER the validation decision; cannot change it).

Question: do Dixon-Coles-style team rates fitted to real xG (instead of, or blended with, goals) predict
2023-24 results better?  Rates are fitted to the response  w * xG + (1 - w) * goals  for matches that
have real xG, and to goals otherwise (quasi-Poisson likelihood; outcome probabilities are still scored
against actual results).  2023-24 is the only full season with a full prior season of xG history
inside the permitted windows (2024-25/2025-26 are the holdout and are not scored here).

Run:  python -m src.v26.xg_experiment
"""
from __future__ import annotations

import pandas as pd

from src.engine.backtest import MODEL_ORDER
from src.engine.dixon_coles import DixonColesParams
from src.v26 import candidates as C
from src.v26 import oos
from src.v26.data import OUT_DIR, load_table
from src.v26.evaluate import draw_report, paired_block_bootstrap, summary
from src.v26.protocol import utc_now, write_json
from src.v26.xg import load as load_xg

SEASON = ("2023-24",)


def blended_matches(matches: pd.DataFrame, xg: pd.DataFrame, w: float) -> pd.DataFrame:
    m = matches.merge(xg[["Date", "HomeTeam", "AwayTeam", "xG_home", "xG_away"]], on=["Date", "HomeTeam", "AwayTeam"], how="left")
    m[["FTHG", "FTAG"]] = m[["FTHG", "FTAG"]].astype(float)
    has = m["xG_home"].notna()
    m.loc[has, "FTHG"] = w * m.loc[has, "xG_home"] + (1 - w) * m.loc[has, "FTHG"]
    m.loc[has, "FTAG"] = w * m.loc[has, "xG_away"] + (1 - w) * m.loc[has, "FTAG"]
    return m


def xg_dc(matches, xg, w, half_life):
    data = blended_matches(matches, xg, w)
    params = DixonColesParams(half_life, 2.0, refit_days=14)
    return lambda train, block, season: C._rolling_dc_no_rho(data, block, params)


def run() -> dict:
    matches, table = load_table()
    xg = load_xg()
    v25_members = {n: oos.get(f"v25_{n}", None, table, SEASON) for n in MODEL_ORDER}
    v25 = oos.combine(list(v25_members.values()))
    res = {"run_utc": utc_now(), "season": SEASON[0], "status": "exploratory, post-validation; not eligible for adoption",
           "xg_matches_before_season": int((xg["Date"] < table[table["Season"] == SEASON[0]]["Date"].min()).sum()),
           "v25": summary(v25), "variants": {}}
    for hl in (365.0, 550.0):
        for w in (0.0, 0.5, 1.0):
            name = f"xgdc_hl{int(hl)}_w{w}"
            f = oos.get(name, xg_dc(matches, xg, w, hl), table, SEASON)
            s = summary(f)
            res["variants"][name] = {"single": {k: s[k] for k in ("log_loss", "brier", "accuracy", "ece_mean", "ece_draw")},
                                     "single_vs_v25": paired_block_bootstrap(f, v25),
                                     "draw_auc": draw_report(f["y"].to_numpy(), f[["p_H", "p_D", "p_A"]].to_numpy())["draw_auc"]}
            # as a replacement for the V2.5 Dixon-Coles member
            repl = oos.combine([v25_members[n] for n in MODEL_ORDER if n != "dixon_coles"] + [f])
            res["variants"][name]["v25_with_dc_replaced"] = {"log_loss": summary(repl)["log_loss"], "brier": summary(repl)["brier"],
                                                             "vs_v25": paired_block_bootstrap(repl, v25)}
    write_json(OUT_DIR / "xg_experiment.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print("V2.5 2023-24 ll", round(r["v25"]["log_loss"], 4), "| xG matches before season:", r["xg_matches_before_season"])
    for k, v in r["variants"].items():
        b = v["single_vs_v25"]
        rb = v["v25_with_dc_replaced"]["vs_v25"]
        print(f"{k:20s} single ll={v['single']['log_loss']:.4f} d={b['log_loss_diff']:+.4f} [{b['log_loss_ci95'][0]:+.4f},{b['log_loss_ci95'][1]:+.4f}] "
              f"drawAUC={v['draw_auc']:.3f} | in-ensemble d={rb['log_loss_diff']:+.4f} [{rb['log_loss_ci95'][0]:+.4f},{rb['log_loss_ci95'][1]:+.4f}]")
