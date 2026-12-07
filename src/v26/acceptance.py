"""Pre-registered candidate selection (development window) and acceptance rule (validation window).

Selection, on development seasons only: among all development candidates, keep those with
  * pooled log-loss improvement >= 0.002 over V2.5 (same walk-forward protocol),
  * pooled Brier not worse, mean class ECE not worse by more than 0.005,
  * better log loss in >= 3 of the 4 development seasons;
then take the lowest log loss, preferring the candidate with fewer members when within 0.0005.

Acceptance, on validation seasons (written to reports/v26/preregistration.json BEFORE validation is run):
  1. pooled log-loss improvement >= 0.002 over V2.5 under the identical walk-forward protocol
  2. pooled Brier score not worse
  3. mean class ECE not worse by > 0.005 and draw ECE not worse by > 0.010
  4. better log loss in >= 2 of the 3 validation seasons
  5. week-block paired bootstrap P(candidate better on log loss) >= 0.90
  6. every walk-forward fit satisfied max(train date) < min(predicted date)
Holdout (one shot, only if 1-6 pass): production switches to V2.6 only if the candidate's holdout log loss is
not worse than V2.5's.  Otherwise V2.5 stays in production and the result is reported as is.
"""
from __future__ import annotations

SELECTION = {"min_ll_gain": 0.002, "max_ece_mean_worsening": 0.005, "min_seasons_better": 3, "simplicity_margin": 0.0005}
ACCEPTANCE = {"min_ll_gain": 0.002, "brier_not_worse": True, "max_ece_mean_worsening": 0.005, "max_ece_draw_worsening": 0.010,
              "min_seasons_better": 2, "min_bootstrap_prob": 0.90, "leakage_assertions": True,
              "holdout_rule": "switch production only if holdout log loss <= V2.5 holdout log loss"}


def n_members(name: str) -> int:
    if name.startswith("nested_stack_pool10"):
        return 10
    if name.startswith("nested_stack_all7") or name.startswith("equal_v25"):
        return 7
    return name.count("_") + 1 if name.startswith("equal_") else 1


def select(candidates: dict[str, dict], v25: dict) -> dict:
    rows = []
    for name, r in candidates.items():
        b = r["vs_v25_wf"]
        ok = (-b["log_loss_diff"] >= SELECTION["min_ll_gain"] and r["brier"] <= v25["brier"]
              and r["ece_mean"] - v25["ece_mean"] <= SELECTION["max_ece_mean_worsening"]
              and b["seasons_a_better"] >= SELECTION["min_seasons_better"])
        rows.append({"name": name, "log_loss": r["log_loss"], "gain": -b["log_loss_diff"], "brier": r["brier"],
                     "ece_mean": r["ece_mean"], "seasons_better": b["seasons_a_better"], "eligible": bool(ok)})
    eligible = sorted([r for r in rows if r["eligible"]], key=lambda r: r["log_loss"])
    chosen = None
    if eligible:
        best = eligible[0]["log_loss"]
        close = [r for r in eligible if r["log_loss"] - best <= SELECTION["simplicity_margin"]]
        chosen = min(close, key=lambda r: (n_members(r["name"]), r["log_loss"]))["name"]
    return {"rule": SELECTION, "candidates": sorted(rows, key=lambda r: r["log_loss"]), "chosen": chosen,
            "n_candidates_considered": len(rows)}


def accept(cand: dict, v25: dict, paired: dict, leakage_ok: bool) -> dict:
    checks = {
        "ll_gain": {"value": -paired["log_loss_diff"], "pass": -paired["log_loss_diff"] >= ACCEPTANCE["min_ll_gain"]},
        "brier": {"value": cand["brier"] - v25["brier"], "pass": cand["brier"] <= v25["brier"]},
        "ece_mean": {"value": cand["ece_mean"] - v25["ece_mean"], "pass": cand["ece_mean"] - v25["ece_mean"] <= ACCEPTANCE["max_ece_mean_worsening"]},
        "ece_draw": {"value": cand["ece_draw"] - v25["ece_draw"], "pass": cand["ece_draw"] - v25["ece_draw"] <= ACCEPTANCE["max_ece_draw_worsening"]},
        "season_consistency": {"value": f"{paired['seasons_a_better']}/{paired['n_seasons']}", "pass": paired["seasons_a_better"] >= ACCEPTANCE["min_seasons_better"]},
        "bootstrap": {"value": paired["p_a_better_log_loss"], "pass": paired["p_a_better_log_loss"] >= ACCEPTANCE["min_bootstrap_prob"]},
        "leakage": {"value": leakage_ok, "pass": bool(leakage_ok)},
    }
    return {"rule": ACCEPTANCE, "checks": checks, "accepted": all(c["pass"] for c in checks.values())}
