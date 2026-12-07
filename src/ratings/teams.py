"""Team strength = 65% current-season performance (evidence-weighted) + 35% squad quality.

Performance side (all on the fixed historical reference scale, see ``reference.py``)
  attack     goals for per match
  defence    goals against per match (inverted)
  midfield   goal difference per match  -- a 'control' proxy: no free source offers possession
  goalkeeper FBref save% / clean-sheet% snapshot (static, flagged) shrunk by sample size
Each rate is shrunk toward a prior with weight n/(n+k): k is measured from 11 seasons of results; the
prior is last season's z scaled by the measured season-to-season persistence, or the measured
promoted-club level for clubs without a 2025/26 Premier League season.

Squad side: role-weighted XI (1 GK, 4 DEF, 3 MID, 3 attackers) and a balanced seven-player bench,
built from the evidence-weighted player ratings, standardised across the 20 clubs and winsorised at +/-2 SD.
Every score is a normal-CDF transform of a z-score -- no rescaling to force a maximum.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import TEAMS_2026_27
from src.ratings.reference import team_reference, z_from_rate

PERF_WEIGHT, SQUAD_WEIGHT = 0.65, 0.35
UNIT_WEIGHTS = {"attack": 0.25, "midfield": 0.20, "defence": 0.25, "goalkeeper": 0.15, "depth": 0.15}
GK_FBREF_K = 20.0          # matches of evidence for the FBref goalkeeper snapshot to reach 50% weight
SQUAD_Z_CAP = 2.0          # winsorise so one outlier club cannot dominate a standardised score


def _role_z(df: pd.DataFrame, role: str) -> pd.Series:
    a, c, d = df["Z_Attack"], df["Z_Creativity"], df["Z_Defending"]
    if role == "att":
        return 0.55 * a + 0.35 * c + 0.10 * d
    if role == "mid":
        return 0.25 * a + 0.50 * c + 0.25 * d
    return 0.10 * a + 0.20 * c + 0.70 * d


def select_squad(players: pd.DataFrame) -> dict:
    # V2.7: only players with minutes-backed ratings can fill XI/bench slots; unrated players are never imputed.
    p = (players[players["Rated"]] if "Rated" in players else players).copy()
    p["z_att"], p["z_mid"], p["z_def"] = _role_z(p, "att"), _role_z(p, "mid"), _role_z(p, "def")
    gks = p[p["Position"] == "GK"].sort_values("Z_Goalkeeping", ascending=False)
    defs = p[p["Position"] == "DEF"].sort_values("z_def", ascending=False)
    mids = p[p["Position"] == "MID"].sort_values("z_mid", ascending=False)
    fwds = p[p["Position"] == "FWD"]
    gk_xi, def_xi, mid_xi = gks.head(1), defs.head(4), mids.head(3)
    used = set(pd.concat([gk_xi, def_xi, mid_xi])["Player_ID"])
    pool = pd.concat([fwds, mids[~mids["Player_ID"].isin(used)]]).sort_values("z_att", ascending=False)
    att_xi = pool.head(3)
    used |= set(att_xi["Player_ID"])
    bench_gk = gks[~gks["Player_ID"].isin(used)].head(1)
    used |= set(bench_gk["Player_ID"])
    rest = p[(p["Position"] != "GK") & ~p["Player_ID"].isin(used)].copy()
    rest["z_own"] = np.select([rest["Position"] == "DEF", rest["Position"] == "MID"], [rest["z_def"], rest["z_mid"]], rest["z_att"])
    bench_out = rest.sort_values("z_own", ascending=False).head(6)
    bench_z = pd.concat([bench_gk["Z_Goalkeeping"], bench_out["z_own"]])
    counts = players["Position"].value_counts()        # roster size, not rated size: unrated backups are missing evidence, not weak depth
    coverage = np.mean([min(counts.get("GK", 0) / 2, 1), min(counts.get("DEF", 0) / 6, 1),
                        min((counts.get("MID", 0) + counts.get("FWD", 0)) / 10, 1)])
    xi_ids = list(gk_xi["Player_ID"]) + list(def_xi["Player_ID"]) + list(mid_xi["Player_ID"]) + list(att_xi["Player_ID"])
    bench_ids = list(bench_gk["Player_ID"]) + list(bench_out["Player_ID"])
    xi_z = pd.concat([gk_xi["Z_Goalkeeping"], def_xi["z_def"], mid_xi["z_mid"], att_xi["z_att"]])
    evidence = (p.set_index("Player_ID").loc[xi_ids, "Rating_Confidence"] >= 0.30).mean() if xi_ids else 0.0
    return {
        "raw_attack": float(att_xi["z_att"].mean()) if len(att_xi) else 0.0, "raw_midfield": float(mid_xi["z_mid"].mean()) if len(mid_xi) else 0.0,
        "raw_defence": float(def_xi["z_def"].mean()) if len(def_xi) else 0.0, "raw_goalkeeper": float(gk_xi["Z_Goalkeeping"].mean()) if len(gk_xi) else 0.0,
        "raw_depth": float(bench_z.mean() - 1.0 * (1.0 - coverage)) if len(bench_z) else -1.0,
        "xi_mean_z": float(xi_z.mean()), "bench_mean_z": float(bench_z.mean()) if len(bench_z) else np.nan,
        "Squad_Size": int(len(p)), "GK_Count": int(counts.get("GK", 0)), "DEF_Count": int(counts.get("DEF", 0)),
        "MID_Count": int(counts.get("MID", 0)), "FWD_Count": int(counts.get("FWD", 0)),
        "Squad_Selection_Complete": bool(len(xi_ids) == 11 and len(bench_ids) == 7 and not set(xi_ids) & set(bench_ids)),
        "Squad_Evidence_Share": float(evidence),
    }


def _posterior(metric: str, observed_rate: float, n: float, prior_rate: float | None, invert: bool = False) -> tuple[float, float, float]:
    """Return (posterior z, prior z, weight on observation)."""
    ref = team_reference()["metrics"][metric]
    z_obs = z_from_rate(metric, observed_rate)
    z_prior = ref["rho_season"] * z_from_rate(metric, prior_rate) if prior_rate is not None else ref["promoted_z"]
    w = n / (n + ref["k_matches"]) if n > 0 else 0.0
    z = z_prior + w * (z_obs - z_prior)
    return (-z if invert else z), (-z_prior if invert else z_prior), w


def _prior_rates(matches: pd.DataFrame, season: str = "2025-26") -> dict[str, dict[str, float]]:
    prev = matches[matches["Season"].astype(str) == season]
    out = {}
    for club in set(prev["HomeTeam"]) | set(prev["AwayTeam"]):
        h, a = prev[prev["HomeTeam"] == club], prev[prev["AwayTeam"] == club]
        n = len(h) + len(a)
        gf, ga = h["FTHG"].sum() + a["FTAG"].sum(), h["FTAG"].sum() + a["FTHG"].sum()
        pts = (h["FTR"] == "H").sum() * 3 + (h["FTR"] == "D").sum() + (a["FTR"] == "A").sum() * 3 + (a["FTR"] == "D").sum()
        out[club] = {"n": n, "gf": gf / n, "ga": ga / n, "ppm": pts / n, "gd": (gf - ga) / n}
    return out


def _cross_z(values: pd.Series) -> pd.Series:
    sd = values.std(ddof=0)
    return ((values - values.mean()) / max(sd, 0.05)).clip(-SQUAD_Z_CAP, SQUAD_Z_CAP)


def compute_team_ratings(teams: pd.DataFrame, rated_players: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    prior = _prior_rates(history)
    squads = pd.DataFrame([{"Squad": c, **select_squad(rated_players[rated_players["Club"] == c])} for c in TEAMS_2026_27])
    df = teams.merge(squads, on="Squad", how="left", validate="one_to_one")

    for unit in ("attack", "midfield", "defence", "goalkeeper", "depth"):
        df[f"squad_z_{unit}"] = _cross_z(df[f"raw_{unit}"])

    rows = []
    for r in df.itertuples():
        mp = float(r.MP)
        pr = prior.get(r.Squad)
        gf, ga, pts, gd = r.GF / mp, r.GA / mp, r.Pts / mp, (r.GF - r.GA) / mp
        z_att, zp_att, w_att = _posterior("gf", gf, mp, pr["gf"] if pr else None)
        z_def, zp_def, w_def = _posterior("ga", ga, mp, pr["ga"] if pr else None, invert=True)
        z_mid, zp_mid, w_mid = _posterior("gd", gd, mp, pr["gd"] if pr else None)
        z_ppm, zp_ppm, _ = _posterior("ppm", pts, mp, pr["ppm"] if pr else None)
        rows.append({"Squad": r.Squad, "perf_z_attack": z_att, "perf_z_defence": z_def, "perf_z_midfield": z_mid,
                     "perf_z_ppm": z_ppm, "prior_z_mean": float(np.mean([zp_att, zp_def, zp_mid])),
                     "prior_weight": float(1.0 - np.mean([w_att, w_def, w_mid])), "Promoted_Prior": pr is None,
                     "Prior_MP_2025_26": int(pr["n"]) if pr else 0})
    df = df.merge(pd.DataFrame(rows), on="Squad", validate="one_to_one")

    gk_cols = [c for c in ("gk_Save%", "gk_CS%") if c in df.columns]
    if gk_cols:
        zs = pd.concat([_cross_z(pd.to_numeric(df[c], errors="coerce").fillna(pd.to_numeric(df[c], errors="coerce").median())) for c in gk_cols], axis=1).mean(axis=1)
        df["perf_z_goalkeeper"] = zs * (df["MP"] / (df["MP"] + GK_FBREF_K))
    else:
        df["perf_z_goalkeeper"] = np.nan

    comp = {}
    for unit in ("attack", "midfield", "defence", "goalkeeper"):
        perf_z = df[f"perf_z_{unit}"]
        comp[unit] = np.where(perf_z.notna(), PERF_WEIGHT * perf_z.fillna(0) + SQUAD_WEIGHT * df[f"squad_z_{unit}"], df[f"squad_z_{unit}"])
    comp["depth"] = df["squad_z_depth"].to_numpy()
    df["z_overall"] = sum(UNIT_WEIGHTS[u] * np.asarray(comp[u]) for u in UNIT_WEIGHTS)

    def score(z):
        return np.round(100 * norm.cdf(np.asarray(z)), 2)

    df["Attacking_Strength"], df["Midfield_Strength"] = score(comp["attack"]), score(comp["midfield"])
    df["Defensive_Strength"], df["Goalkeeping_Strength"] = score(comp["defence"]), score(comp["goalkeeper"])
    df["Squad_Depth_Score"] = score(comp["depth"])
    df["Overall_Team_Strength"] = score(df["z_overall"])
    for unit in ("attack", "midfield", "defence", "goalkeeper"):
        df[f"Perf_{unit.title()}"] = np.where(df[f"perf_z_{unit}"].notna(), score(df[f"perf_z_{unit}"].fillna(0)), np.nan)
        df[f"Squad_{unit.title()}"] = score(df[f"squad_z_{unit}"])
    perf_overall = (UNIT_WEIGHTS["attack"] * df["perf_z_attack"] + UNIT_WEIGHTS["midfield"] * df["perf_z_midfield"] +
                    UNIT_WEIGHTS["defence"] * df["perf_z_defence"]) / (UNIT_WEIGHTS["attack"] + UNIT_WEIGHTS["midfield"] + UNIT_WEIGHTS["defence"])
    df["Current_Season_Strength"] = score(perf_overall)
    df["Prior_Season_Strength"] = score(df["prior_z_mean"])
    df["Prior_Season_Weight"] = df["prior_weight"].round(4)
    df["Starting_XI_FPL_Rating"] = score(df["xi_mean_z"])
    df["Bench_FPL_Rating"] = score(df["bench_mean_z"].fillna(-1.0))
    df["Rating_Confidence"] = (0.5 * (1.0 - df["prior_weight"]) + 0.5 * df["Squad_Evidence_Share"]).round(3)
    df["FPL_Attack_Rating"], df["FPL_Midfield_Rating"] = df["Squad_Attack"], df["Squad_Midfield"]
    df["FPL_Defence_Rating"], df["FPL_GK_Rating"] = df["Squad_Defence"], df["Squad_Goalkeeper"]
    return df


def component_freshness() -> dict:
    """What each team-rating component is built from and whether it is current (shown alongside the ratings).

    Attack, defence and midfield performance move with every completed 2026/27 result.  The goalkeeping
    performance input is a supplied FBref snapshot that the automatic refresh does not update, so it must never
    be presented as current."""
    import json

    from src.config import RAW_CURRENT_DIR
    gk_asof = None
    try:
        meta = json.loads((RAW_CURRENT_DIR / "snapshot_metadata_v24.json").read_text(encoding="utf-8"))
        gk_asof = meta.get("team_statistics_snapshot")
    except (OSError, ValueError):
        pass
    return {
        "attack": {"current": True, "basis": "goals for per match, every completed 2026/27 result"},
        "defence": {"current": True, "basis": "goals against per match, every completed 2026/27 result"},
        "midfield": {"current": True, "basis": "goal difference per match (control proxy), every completed 2026/27 result"},
        "goalkeeping": {"current": False, "basis": "FBref squad goalkeeping snapshot (save% / clean-sheet%), not refreshed automatically",
                        "as_of": gk_asof},
        "squad": {"current": True, "basis": "evidence-weighted player ratings from the refreshed FPL player data"},
    }
