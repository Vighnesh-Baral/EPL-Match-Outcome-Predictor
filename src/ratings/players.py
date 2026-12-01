"""Position-specific player ratings with explicit sample-size handling.

Evidence per player
  current : 2026/27 FPL season totals -> per-90 rates (needs minutes; only present in the live bootstrap feed)
  prior   : 2025/26 detailed per-90 stats (GW35), matched to FPL ids through the transfer-aware mapping
  price   : FPL cost -> a position-specific, regression-estimated expectation used as the shrinkage target

For each skill group g (attack, creativity, defending / goalkeeping) the metric z-scores are first
averaged within source, then combined with empirical-Bayes shrinkage:

    z_g = (n_cur*cur_g + lam*n_prior*prior_g + k_g*beta_g*z_cost) / (n_cur + lam*n_prior + k_g)

where n are 90-minute units and k_g is a pseudo-sample (noise level of the skill).  A player with no
minutes anywhere is therefore rated by price alone and labelled so; nothing is a silent default.
Role weights follow the documented methodology: forward 55/35/10, midfielder 25/50/25,
defender 10/20/70 (attack/creativity/defending); goalkeepers are rated on goalkeeping only.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, standardize_team_name

PRIOR_STATS = RAW_DATA_DIR / "additional_statistics" / "premier_league_complete_stats_until35thGameDayOnSeason2025-26.csv"
MAPPING = PROCESSED_DATA_DIR / "player_mapping_2026_27.csv"

LAMBDA_PRIOR = 0.6            # a prior-season 90 counts 0.6 of a current 90 (age of evidence)
K_PSEUDO = {"A": 12.0, "C": 10.0, "D": 8.0, "G": 8.0}     # pseudo 90s: skill noise level (judgement values)
ROLE_WEIGHTS = {"FWD": {"A": 0.55, "C": 0.35, "D": 0.10}, "MID": {"A": 0.25, "C": 0.50, "D": 0.25},
                "DEF": {"A": 0.10, "C": 0.20, "D": 0.70}, "GK": {"G": 1.0}}
MIN_N90_REF = {"cur": 2.0, "prior": 5.0}

CURRENT_METRICS = {
    "A": [("xg90", .5, True), ("g90", .2, True), ("threat90", .3, True)],
    "C": [("xa90", .5, True), ("a90", .2, True), ("creat90", .3, True)],
    "D": [("dc90", .7, True), ("cs90", .15, True), ("xgc90", .15, False)],
    "G": [("gp90", .5, True), ("cs90", .25, True), ("xgc90", .15, False), ("ps90", .10, True)],
}
PRIOR_METRICS = {
    "A": [("expectedGoals", .35, True), ("goals", .15, True), ("shotsOnTarget", .30, True), ("totalShots", .20, True)],
    "C": [("expectedAssists", .30, True), ("assists", .15, True), ("keyPasses", .25, True),
          ("bigChancesCreated", .20, True), ("accurateFinalThirdPasses", .10, True)],
    "D": [("tackles", .25, True), ("interceptions", .25, True), ("clearances", .15, True),
          ("ballRecovery", .20, True), ("aerialDuelsWon", .15, True)],
    "G": [("save_pct", .40, True), ("goalsPrevented", .20, True), ("cleanSheet", .25, True),
          ("penaltySave", .05, True), ("errorLeadToGoal", .10, False)],
}
RATE_FROM_TOTAL = {"goals", "expectedGoals", "shotsOnTarget", "totalShots", "expectedAssists", "assists", "keyPasses",
                   "bigChancesCreated", "accurateFinalThirdPasses", "tackles", "interceptions", "clearances",
                   "ballRecovery", "aerialDuelsWon", "goalsPrevented", "cleanSheet", "penaltySave", "errorLeadToGoal"}


def _norm_name(x) -> str:
    x = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", "", x).strip()


def load_prior_stats() -> pd.DataFrame:
    """2025/26 detailed stats joined to FPL ids via the transfer-aware mapping (empty if files are missing)."""
    if not PRIOR_STATS.exists() or not MAPPING.exists():
        return pd.DataFrame()
    stats = pd.read_csv(PRIOR_STATS, encoding="utf-8")
    mapping = pd.read_csv(MAPPING)
    mapping = mapping[mapping["has_historical_prior"].astype(str).str.lower() == "true"].copy()
    stats["nname"] = stats["player_name"].map(_norm_name)
    stats["nkey"] = stats["nname"] + "|" + stats["team_name"].map(standardize_team_name)
    mapping["nname"] = mapping["historical_player_name"].map(_norm_name)
    mapping["nkey"] = mapping["nname"] + "|" + mapping["club_2025_26"].map(standardize_team_name)
    by_key = stats.drop_duplicates("nkey").set_index("nkey")
    by_name = stats.drop_duplicates("nname", keep=False).set_index("nname")      # name-only fallback if unambiguous
    rows = []
    for m in mapping.itertuples():
        src = by_key.loc[m.nkey] if m.nkey in by_key.index else (by_name.loc[m.nname] if m.nname in by_name.index else None)
        if src is not None:
            # the stats file carries its own provider ids: drop them so the FPL id is authoritative
            rows.append({**src.drop(labels=["nname", "nkey", "id", "player_id"], errors="ignore").to_dict(), "id": int(m.fpl_id)})
    return pd.DataFrame(rows)


def _per90_prior(prior: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"id": prior["id"]})
    n90 = prior["minutesPlayed"].astype(float) / 90.0
    out["n90"] = n90
    out["Position_prior"] = prior["position"]
    for col in RATE_FROM_TOTAL:
        if col in prior:
            out[col] = pd.to_numeric(prior[col], errors="coerce") / n90.replace(0, np.nan)
    if {"saves", "goalsConceded"} <= set(prior):
        saves, conc = pd.to_numeric(prior["saves"], errors="coerce"), pd.to_numeric(prior["goalsConceded"], errors="coerce")
        out["save_pct"] = saves / (saves + conc).replace(0, np.nan)
    return out


def _per90_current(p: pd.DataFrame) -> pd.DataFrame:
    n90 = (pd.to_numeric(p["minutes"], errors="coerce") / 90.0) if "minutes" in p else pd.Series(np.nan, index=p.index)
    n90 = n90.where(n90 > 0)

    def rate(col):
        return pd.to_numeric(p[col], errors="coerce") / n90 if col in p else pd.Series(np.nan, index=p.index)
    out = pd.DataFrame({"n90": n90.fillna(0.0)}, index=p.index)
    out["xg90"], out["g90"], out["threat90"] = rate("expected_goals"), rate("goals_scored"), rate("threat")
    out["xa90"], out["a90"], out["creat90"] = rate("expected_assists"), rate("assists"), rate("creativity")
    out["dc90"], out["cs90"], out["xgc90"] = rate("defensive_contribution"), rate("clean_sheets"), rate("expected_goals_conceded")
    out["ps90"] = rate("penalties_saved")
    if {"expected_goals_conceded", "goals_conceded"} <= set(p):
        out["gp90"] = (pd.to_numeric(p["expected_goals_conceded"], errors="coerce") - pd.to_numeric(p["goals_conceded"], errors="coerce")) / n90
    else:
        out["gp90"] = np.nan
    return out


def _group_z(frame: pd.DataFrame, positions: pd.Series, metrics: dict, n90_min: float) -> dict[str, pd.Series]:
    """Weighted mean of metric z-scores, standardised within position among players with enough minutes."""
    result = {g: pd.Series(np.nan, index=frame.index) for g in metrics}
    for pos in ("GK", "DEF", "MID", "FWD"):
        idx = positions.index[positions == pos]
        ref_idx = [i for i in idx if frame.at[i, "n90"] >= n90_min]
        for g, spec in metrics.items():
            if (g == "G") != (pos == "GK"):
                continue
            parts, weights = [], []
            for col, w, higher in spec:
                if col not in frame or len(ref_idx) < 8:
                    continue
                ref = frame.loc[ref_idx, col].dropna()
                if len(ref) < 8 or ref.std(ddof=0) == 0:
                    continue
                z = ((frame.loc[idx, col] - ref.mean()) / ref.std(ddof=0)).clip(-3, 3)
                parts.append(z if higher else -z)
                weights.append(w)
            if parts:
                w = np.array(weights) / np.sum(weights)
                stacked = pd.concat(parts, axis=1)
                mask = stacked.notna()
                num = (stacked.fillna(0) * w).sum(axis=1)
                den = (mask * w).sum(axis=1)
                result[g].loc[idx] = (num / den.replace(0, np.nan))
    return result


def build_player_ratings(players: pd.DataFrame, club_matches_played: dict[str, int] | None = None,
                         prior: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return one row per current FPL player with ratings, sub-ratings, confidence and basis."""
    need = {"id", "player_name", "team_name", "position_group", "total_points", "event_points"}
    missing = need - set(players.columns)
    if missing:
        raise ValueError(f"Current FPL player table is missing columns: {sorted(missing)}")
    p = players.copy().reset_index(drop=True)
    pos = p["position_group"].reset_index(drop=True)
    cost = pd.to_numeric(p["now_cost"], errors="coerce")
    prior = load_prior_stats() if prior is None else prior

    cur = _per90_current(p)
    cur_z = _group_z(cur, pos, CURRENT_METRICS, MIN_N90_REF["cur"])
    n_cur = cur["n90"].fillna(0.0)

    pr_z = {g: pd.Series(np.nan, index=p.index) for g in "ACDG"}
    n_pr = pd.Series(0.0, index=p.index)
    if len(prior):
        pr90 = _per90_prior(prior).set_index("id")
        aligned = pr90.reindex(p["id"]).reset_index(drop=True)
        aligned["n90"] = aligned["n90"].fillna(0.0)
        n_pr = aligned["n90"]
        pr_z = _group_z(aligned, pos, PRIOR_METRICS, MIN_N90_REF["prior"])

    # price-implied expectation per position/group: beta from players that have prior-season evidence
    z_cost = pd.Series(0.0, index=p.index)
    betas: dict[str, float] = {}
    for position in ("GK", "DEF", "MID", "FWD"):
        idx = pos.index[pos == position]
        c = cost.loc[idx]
        z_cost.loc[idx] = ((c - c.mean()) / (c.std(ddof=0) or 1.0)).fillna(0.0).clip(-2.5, 2.5)   # limit extrapolation
        for g in ("G",) if position == "GK" else ("A", "C", "D"):
            both = pr_z[g].loc[idx].notna() & (n_pr.loc[idx] >= MIN_N90_REF["prior"])
            if both.sum() >= 15 and z_cost.loc[idx][both].std() > 0:
                x, y = z_cost.loc[idx][both], pr_z[g].loc[idx][both]
                betas[f"{position}_{g}"] = float(np.cov(x, y, ddof=0)[0, 1] / np.var(x))
            else:
                betas[f"{position}_{g}"] = 0.0

    z = {}
    for g in "ACDG":
        beta = pd.Series([betas.get(f"{pp}_{g}", 0.0) for pp in pos], index=p.index)
        weight_c = n_cur.where(cur_z[g].notna(), 0.0)
        weight_p = (n_pr * LAMBDA_PRIOR).where(pr_z[g].notna(), 0.0)
        num = cur_z[g].fillna(0.0) * weight_c + pr_z[g].fillna(0.0) * weight_p + K_PSEUDO[g] * beta * z_cost
        z[g] = num / (weight_c + weight_p + K_PSEUDO[g])
        z[f"n_{g}"] = weight_c + weight_p

    role = pd.Series(0.0, index=p.index)
    for position, weights in ROLE_WEIGHTS.items():
        idx = pos.index[pos == position]
        role.loc[idx] = sum(w * z[g].loc[idx] for g, w in weights.items())
    is_gk = pos == "GK"
    n_eff = pd.Series(np.where(is_gk, z["n_G"], (z["n_A"] + z["n_C"] + z["n_D"]) / 3.0), index=p.index)
    k_pos = pd.Series(np.where(is_gk, K_PSEUDO["G"], np.mean([K_PSEUDO["A"], K_PSEUDO["C"], K_PSEUDO["D"]])), index=p.index)
    confidence = (n_eff / (n_eff + k_pos)).clip(0, 1)
    basis = np.select(
        [(n_cur >= 3) & (n_pr >= 5), n_cur >= 3, n_pr >= 5, (n_cur + n_pr) > 0.5],
        ["Current season + 2025/26", "Current season", "2025/26 season", "Limited evidence"],
        default="Price-implied")
    label = pd.cut(confidence, [-0.01, 0.30, 0.55, 0.75, 1.01], labels=["Very low", "Low", "Medium", "High"]).astype(str)

    mp = p["team_name"].map(club_matches_played or {}).astype(float)
    avail = np.where(n_cur > 0, (n_cur / mp.replace(0, np.nan)).clip(0, 1), (n_pr * 90.0 / (35 * 90.0)).clip(0, 1))

    out = pd.DataFrame({
        "Player_ID": p["id"].astype(int), "player_name": p["player_name"], "Club": p["team_name"], "Position": pos,
        "total_points": p["total_points"], "FPL_Event_Points": p["event_points"].astype(float), "now_cost": cost,
        "Rating": (100 * norm.cdf(role)).round(1),
        "Attack_Rating": np.where(is_gk, np.nan, (100 * norm.cdf(z["A"])).round(1)),
        "Creativity_Rating": np.where(is_gk, np.nan, (100 * norm.cdf(z["C"])).round(1)),
        "Defending_Rating": np.where(is_gk, (100 * norm.cdf(z["G"])).round(1), (100 * norm.cdf(z["D"])).round(1)),
        "Rating_Confidence": confidence.round(3), "Confidence_Label": label, "Rating_Basis": basis,
        "Sample_90s": n_eff.round(1), "Minutes_Current": (n_cur * 90).round(0), "Minutes_2025_26": (n_pr * 90).round(0),
        "Availability_Share": np.round(avail, 3),
        "Role_Z": role.round(4), "Z_Attack": z["A"].round(4), "Z_Creativity": z["C"].round(4),
        "Z_Defending": z["D"].round(4), "Z_Goalkeeping": z["G"].round(4),
    })
    out["FPL_Contribution_Rating"] = out["Rating"]            # compatibility alias used by squad selection
    if MAPPING.exists():
        tr = pd.read_csv(MAPPING).set_index("fpl_id")["transfer_status"]
        out["Transfer_Status"] = out["Player_ID"].map(tr).fillna("New to dataset")
    out.attrs["price_betas"] = betas
    return out.sort_values(["Club", "Position", "Rating"], ascending=[True, True, False]).reset_index(drop=True)
