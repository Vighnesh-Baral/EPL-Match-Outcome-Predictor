"""Validation-window acceptance test (2021-22 .. 2023-24): the pre-registered candidate vs V2.5,
both under the identical 28-day walk-forward protocol.  Run:  python -m src.v26.validate
Refuses to run without reports/v26/preregistration.json, and records that file's hash."""
from __future__ import annotations

import json

import pandas as pd

from src.engine.backtest import MODEL_ORDER
from src.engine.features import FEATURE_COLUMNS
from src.engine.protocol import rolling_origin
from src.v26 import candidates as C
from src.v26 import oos
from src.v26.acceptance import accept
from src.v26.data import OUT_DIR, load_table
from src.v26.evaluate import full_report, paired_block_bootstrap, summary
from src.v26.protocol import DEV_SEASONS, VAL_SEASONS, file_sha256, utc_now, write_json

PREREG = OUT_DIR / "preregistration.json"


def candidate_runners(matches) -> dict:
    return {"gp_norho": C.goal_poisson(FEATURE_COLUMNS, 1.0, None, False),
            "dc365_norho": C.dixon_coles(matches, 365.0, 2.0, use_rho=False)}


def candidate_cache_names() -> dict:
    return {"gp_norho": "gp_a1.0_hlNone_rho0", "dc365_norho": "dc_hl365_r2.0_norho"}


def run() -> dict:
    if not PREREG.exists():
        raise RuntimeError("Pre-registration missing: run `python -m src.v26.develop select` first.")
    prereg = json.loads(PREREG.read_text())
    if prereg["candidate"] != "equal_gpnorho_dc365norho":
        raise RuntimeError("validate.py implements only the pre-registered candidate.")
    matches, table = load_table()
    oos.LOG.rows.clear()
    v25_members = {n: oos.get(f"v25_{n}", C.v25_member(n, matches), table, VAL_SEASONS) for n in MODEL_ORDER}
    v25 = oos.combine([v25_members[n] for n in MODEL_ORDER])
    runners, names = candidate_runners(matches), candidate_cache_names()
    cand_members = {k: oos.get(names[k], r, table, VAL_SEASONS) for k, r in runners.items()}
    cand = oos.combine(list(cand_members.values()))
    log = oos.LOG.frame()
    leakage_ok = bool((pd.to_datetime(log["train_max_date"]) < pd.to_datetime(log["block_min_date"])).all()) if len(log) else True
    paired = paired_block_bootstrap(cand, v25)
    s_c, s_v = summary(cand), summary(v25)
    decision = accept(s_c, s_v, paired, leakage_ok)
    # V2.5 under its own protocol (season refit) for reference
    season_refit = oos.combine([rolling_origin(table, VAL_SEASONS, C.v25_member(n, matches)).sort_values(
        ["Date", "HomeTeam", "AwayTeam"], kind="stable").reset_index(drop=True) for n in MODEL_ORDER])
    singles = {n: summary(f) for n, f in {**{f"v25_{k}": v for k, v in v25_members.items()}, **cand_members}.items()}
    result = {
        "run_utc": utc_now(), "preregistration_sha256": file_sha256(PREREG), "preregistration_written_utc": prereg["written_utc"],
        "seasons": list(VAL_SEASONS), "n_matches": int(len(cand)),
        "candidate": prereg["candidate"], "decision": decision,
        "paired_candidate_minus_v25": paired,
        "candidate_report": full_report(cand), "v25_walk_forward_report": full_report(v25),
        "v25_season_refit_summary": summary(season_refit),
        "member_summaries": singles,
        "fit_log": {"n_fits": int(len(log)), "all_train_before_block": leakage_ok,
                    "by_model": log.groupby("model").size().to_dict() if len(log) else {}},
    }
    write_json(OUT_DIR / "validation.json", result)
    if len(log):
        log.to_csv(OUT_DIR / "validation_fit_log.csv", index=False)
    return result


if __name__ == "__main__":
    r = run()
    print("accepted:", r["decision"]["accepted"])
    for k, c in r["decision"]["checks"].items():
        print(f"  {k:20s} {c['value']}  pass={c['pass']}")
