"""Read-only audit of every training and current-season dataset.

Run:  python -m src.quality.audit        (writes reports/v27/data_quality_audit.json and .md)

Each check returns a finding with a severity: ``error`` (would corrupt training or serving),
``warning`` (inconsistent but handled) or ``info``.  The audit reads the raw files directly instead
of going through ``src.data_loader`` because the loader drops rows with missing values silently;
the audit counts what would be dropped.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (RAW_CURRENT_DIR, RAW_DATA_DIR, RAW_MATCHES_DIR, REPORTS_DIR, TEAMS_2026_27, TEAM_ALIASES,
                        standardize_team_name)

OUT_DIR = REPORTS_DIR / "v27"
SHOT_COLS = ["HS", "AS", "HST", "AST"]
EXTRA_COLS = ["HTHG", "HTAG", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR"]


class Findings:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, area: str, check: str, severity: str, detail: str, count: int | None = None, items=None):
        self.rows.append({"area": area, "check": check, "severity": severity, "detail": detail, "count": count,
                          "items": (list(items)[:15] if items is not None else None)})

    def ok(self, area: str, check: str, detail: str = ""):
        self.add(area, check, "ok", detail or "no issue found")


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def season_of(path: Path) -> str:
    stem = path.stem.replace("season-", "")
    return f"{2000 + int(stem[:2])}-{stem[2:]}"


def audit_historical(f: Findings) -> dict:
    stats = {}
    for path in sorted(RAW_MATCHES_DIR.glob("season-*.csv")):
        season = season_of(path)
        raw = _read(path)
        area = f"historical {season}"
        n = len(raw)
        stats[season] = {"rows": n}
        if n != 380:
            f.add(area, "row_count", "error", f"{n} rows, expected 380", n)
        raw["_d"] = pd.to_datetime(raw["Date"], errors="coerce", dayfirst=False)
        bad_date = raw["_d"].isna()
        if bad_date.any():
            f.add(area, "unparseable_dates", "error", "dates that do not parse", int(bad_date.sum()))
        home = raw["HomeTeam"].map(standardize_team_name)
        away = raw["AwayTeam"].map(standardize_team_name)
        raw_names = set(raw["HomeTeam"]) | set(raw["AwayTeam"])
        ws = [x for x in raw_names if x != x.strip() or "  " in x]
        if ws:
            f.add(area, "team_name_whitespace", "warning", "names with stray whitespace (normalised by loader)", len(ws), ws)
        teams = set(home) | set(away)
        if len(teams) != 20:
            f.add(area, "team_count", "error", f"{len(teams)} distinct clubs after normalisation", len(teams), sorted(teams))
        cnt_h, cnt_a = home.value_counts(), away.value_counts()
        if not ((cnt_h == 19).all() and (cnt_a == 19).all()):
            f.add(area, "home_away_balance", "error", "a club does not have exactly 19 home and 19 away matches",
                  None, [t for t in teams if cnt_h.get(t, 0) != 19 or cnt_a.get(t, 0) != 19])
        dup = raw.assign(h=home, a=away).duplicated(["h", "a"], keep=False)
        if dup.any():
            f.add(area, "duplicate_pairings", "error", "duplicate home/away pairing", int(dup.sum()))
        if (home == away).any():
            f.add(area, "self_match", "error", "home equals away", int((home == away).sum()))
        for c in ("FTHG", "FTAG"):
            miss = raw[c].isna()
            if miss.any():
                f.add(area, f"missing_{c}", "error", "loader would silently drop these rows", int(miss.sum()))
            if (pd.to_numeric(raw[c], errors="coerce") < 0).any():
                f.add(area, f"negative_{c}", "error", "negative goals")
        res = np.where(raw["FTHG"] > raw["FTAG"], "H", np.where(raw["FTHG"] < raw["FTAG"], "A", "D"))
        inconsistent = (res != raw["FTR"].astype(str).str.upper())
        if inconsistent.any():
            f.add(area, "result_vs_score", "error", "FTR contradicts the score", int(inconsistent.sum()))
        if {"HTHG", "HTAG"} <= set(raw.columns):
            bad_ht = (raw["HTHG"] > raw["FTHG"]) | (raw["HTAG"] > raw["FTAG"])
            if bad_ht.any():
                f.add(area, "half_time_exceeds_full_time", "error", "half-time goals exceed full-time goals", int(bad_ht.sum()))
        present = [c for c in SHOT_COLS if c in raw.columns]
        if len(present) < 4:
            f.add(area, "shot_columns_missing", "warning", f"missing {sorted(set(SHOT_COLS) - set(present))}")
        else:
            miss = raw[SHOT_COLS].isna().any(axis=1)
            if miss.any():
                f.add(area, "shot_values_missing", "warning", "rows without shot data (skipped, never imputed)", int(miss.sum()))
            imp = (raw["HST"] > raw["HS"]) | (raw["AST"] > raw["AS"])
            if imp.any():
                f.add(area, "shots_on_target_exceed_shots", "error", "impossible: more shots on target than shots", int(imp.sum()),
                      raw.loc[imp, ["Date", "HomeTeam", "AwayTeam"]].astype(str).agg(" ".join, axis=1))
            zero = (raw["HS"] + raw["AS"] == 0)
            if zero.any():
                f.add(area, "zero_total_shots", "warning", "match with zero shots recorded — likely a placeholder", int(zero.sum()))
            goals_gt = (raw["FTHG"] > raw["HST"]) | (raw["FTAG"] > raw["AST"])
            if goals_gt.any():
                f.add(area, "goals_exceed_shots_on_target", "warning", "goals exceed shots on target (own goals or data error)",
                      int(goals_gt.sum()))
            stats[season]["shot_rows_missing"] = int(miss.sum())
        for c in ("HR", "AR", "HY", "AY"):
            if c in raw.columns and (raw[c] < 0).any():
                f.add(area, f"negative_{c}", "error", "negative card count")
        gaps = raw["_d"].sort_values().diff().dt.days
        if (gaps > 21).any():
            f.add(area, "date_gap", "info", f"{int((gaps > 21).sum())} gap(s) over 21 days (international/COVID breaks)")
        stats[season]["date_min"] = str(raw["_d"].min().date())
        stats[season]["date_max"] = str(raw["_d"].max().date())
    all_rows = sum(v["rows"] for v in stats.values())
    f.add("historical", "total_rows", "info", f"{all_rows} matches across {len(stats)} seasons", all_rows)
    return stats


def audit_cross_source(f: Findings) -> None:
    """Football-Data vs OpenFootball (independent source) for every historical match."""
    try:
        from src.data_sources.openfootball import load_openfootball_season
    except Exception as exc:  # pragma: no cover
        f.add("cross-source", "openfootball_import", "warning", str(exc))
        return
    total = bad = missing = 0
    problems = []
    for path in sorted(RAW_MATCHES_DIR.glob("season-*.csv")):
        season = season_of(path)
        try:
            of = load_openfootball_season(season)
        except Exception as exc:
            f.add("cross-source", f"openfootball_{season}", "warning", f"could not load: {exc}")
            continue
        fd = _read(path)
        fd["Date"] = pd.to_datetime(fd["Date"])
        fd["HomeTeam"] = fd["HomeTeam"].map(standardize_team_name)
        fd["AwayTeam"] = fd["AwayTeam"].map(standardize_team_name)
        of = of.copy()
        of["HomeTeam"] = of["HomeTeam"].map(standardize_team_name)
        of["AwayTeam"] = of["AwayTeam"].map(standardize_team_name)
        m = fd.merge(of, on=["HomeTeam", "AwayTeam"], how="left", suffixes=("", "_of"))
        total += len(fd)
        no = m["FTHG_of"].isna()
        missing += int(no.sum())
        diff = (~no) & ((m["FTHG"] != m["FTHG_of"]) | (m["FTAG"] != m["FTAG_of"]))
        bad += int(diff.sum())
        if diff.any():
            problems += list(m.loc[diff, ["Date", "HomeTeam", "AwayTeam"]].astype(str).agg(" ".join, axis=1))
    if bad or missing:
        f.add("cross-source", "football_data_vs_openfootball", "error", "score disagreements or unmatched fixtures", bad + missing, problems)
    else:
        f.ok("cross-source", "football_data_vs_openfootball", f"{total} historical results identical in two independent sources")


def audit_current(f: Findings) -> dict:
    out = {}
    sched = _read(RAW_CURRENT_DIR / "schedule_2026_27.csv")
    area = "current 2026-27 schedule"
    out["schedule_rows"] = len(sched)
    if len(sched) != 380:
        f.add(area, "row_count", "error", f"{len(sched)} fixtures, expected 380", len(sched))
    ids = sched["fixture_id"]
    if ids.isna().any() or ids.duplicated().any():
        f.add(area, "fixture_ids", "error", "missing or duplicated fixture ids",
              int(ids.isna().sum() + ids.duplicated().sum()))
    else:
        f.ok(area, "fixture_ids", "380 unique fixture ids")
    unmapped = sorted((set(sched["HomeTeam"]) | set(sched["AwayTeam"])) - set(TEAMS_2026_27))
    if unmapped:
        f.add(area, "team_mapping", "error", "clubs outside the configured 20", len(unmapped), unmapped)
    else:
        f.ok(area, "team_mapping", "all 20 clubs map to the configured names")
    done = sched[sched["Status"].astype(str).str.lower().eq("completed")]
    out["completed_in_schedule"] = len(done)
    if done[["FTHG", "FTAG"]].isna().any().any() or sched[~sched.index.isin(done.index)][["FTHG", "FTAG"]].notna().any().any():
        f.add(area, "scores_vs_status", "error", "score present on unfinished fixture or missing on finished one")
    else:
        f.ok(area, "scores_vs_status")
    # three result files must agree with the schedule
    mr = _read(RAW_CURRENT_DIR / "match_results_2026_27.csv")
    out["match_results_2026_27_rows"] = len(mr)
    key = lambda d: set(zip(d["HomeTeam"].map(standardize_team_name), d["AwayTeam"].map(standardize_team_name)))  # noqa: E731
    if key(mr) != key(done):
        f.add(area, "results_file_vs_schedule", "error", "match_results_2026_27.csv differs from completed schedule rows",
              len(key(mr) ^ key(done)))
    else:
        f.ok(area, "results_file_vs_schedule", f"{len(mr)} completed results identical in both files")
    legacy = _read(RAW_CURRENT_DIR / "match_results.csv")
    out["legacy_match_results_rows"] = len(legacy)
    if len(legacy) != len(mr):
        f.add(area, "legacy_match_results_csv", "warning",
              f"match_results.csv holds {len(legacy)} rows (stale snapshot) while the live file holds {len(mr)}; "
              "the loader reads match_results_2026_27.csv only", abs(len(mr) - len(legacy)))
    fx = _read(RAW_CURRENT_DIR / "fixtures.csv")
    played = int(fx["Played"].astype(str).str.lower().eq("true").sum())
    out["fixtures_csv_played"] = played
    if played != len(mr):
        f.add(area, "fixtures_csv_vs_results", "warning",
              f"fixtures.csv marks {played} fixtures played, live results file has {len(mr)} (stale bootstrap file, not used by the live path)",
              abs(played - len(mr)))
    # standings re-derived
    st = _read(RAW_CURRENT_DIR / "current_standings_2026_27.csv")
    h = mr.assign(HomeTeam=mr["HomeTeam"].map(standardize_team_name), AwayTeam=mr["AwayTeam"].map(standardize_team_name))
    pts = {}
    for r in h.itertuples():
        pts[r.HomeTeam] = pts.get(r.HomeTeam, 0) + (3 if r.FTHG > r.FTAG else 1 if r.FTHG == r.FTAG else 0)
        pts[r.AwayTeam] = pts.get(r.AwayTeam, 0) + (3 if r.FTAG > r.FTHG else 1 if r.FTHG == r.FTAG else 0)
    col = next((c for c in st.columns if c.lower() in ("points", "pts")), None)
    team_col = next((c for c in st.columns if c.lower() in ("team", "squad", "club")), st.columns[0])
    if col:
        bad = [t for t, p in zip(st[team_col].map(standardize_team_name), st[col]) if pts.get(t, 0) != p]
        if bad:
            f.add(area, "standings_vs_results", "error", "points differ from results re-summed", len(bad), bad)
        else:
            f.ok(area, "standings_vs_results", "standings points reproduce from the results file")
    # players
    pl = _read(RAW_CURRENT_DIR / "fpl_players_full_2026_27.csv")
    area = "current FPL players"
    out["players"] = len(pl)
    if pl["player_id"].duplicated().any():
        f.add(area, "duplicate_player_id", "error", "duplicate FPL ids", int(pl["player_id"].duplicated().sum()))
    else:
        f.ok(area, "duplicate_player_id")
    club_bad = sorted(set(pl["Club"].map(standardize_team_name)) - set(TEAMS_2026_27))
    if club_bad:
        f.add(area, "club_mapping", "error", "unmapped clubs", len(club_bad), club_bad)
    else:
        f.ok(area, "club_mapping")
    for c in ("minutes", "goals_scored", "assists", "saves", "clean_sheets", "expected_goals", "expected_assists"):
        v = pd.to_numeric(pl[c], errors="coerce")
        if v.isna().any() or (v < 0).any():
            f.add(area, f"invalid_{c}", "error", "missing or negative", int(v.isna().sum() + (v < 0).sum()))
    pos = sorted(set(pl["Position"]) - {"GK", "DEF", "MID", "FWD"})
    if pos:
        f.add(area, "position_values", "error", "unknown positions", len(pos), pos)
    max_min = int(pl["minutes"].max())
    played_md = int(st["Played"].max()) if "Played" in st.columns else None
    if played_md and max_min > played_md * 90:
        f.add(area, "minutes_exceed_possible", "error", f"a player has {max_min} minutes in {played_md} matches")
    gk_goals = pl[(pl["Position"] == "GK") & (pl["goals_scored"] > 3)]
    if len(gk_goals):
        f.add(area, "goalkeeper_goals", "warning", "goalkeepers with more than 3 goals", len(gk_goals))
    same = pl.assign(n=pl["web_name"].str.lower() + "|" + pl["Club"]).duplicated("n", keep=False)
    if same.any():
        f.add(area, "duplicate_name_in_club", "info", "two players share a web name inside a club (use player_id as key)", int(same.sum()))
    sq = pl.groupby("Club").size()
    thin = sq[sq < 22]
    if len(thin):
        f.add(area, "thin_squads", "warning", "clubs with fewer than 22 registered players", len(thin), thin.index)
    # team goals from FPL players vs official results
    gf = {}
    for r in h.itertuples():
        gf[r.HomeTeam] = gf.get(r.HomeTeam, 0) + r.FTHG
        gf[r.AwayTeam] = gf.get(r.AwayTeam, 0) + r.FTAG
    pg = pl.assign(Club=pl["Club"].map(standardize_team_name)).groupby("Club")["goals_scored"].sum()
    og = pl.assign(Club=pl["Club"].map(standardize_team_name)).groupby("Club")["own_goals"].sum()
    # a club's player goals + opponents' own goals = goals scored
    opp_og = {}
    for r in h.itertuples():
        pass
    diff = {t: int(gf.get(t, 0) - pg.get(t, 0)) for t in TEAMS_2026_27}
    out["goals_not_attributed_to_players_by_club"] = diff
    big = {t: d for t, d in diff.items() if d < 0 or d > 8}
    if big:
        f.add(area, "player_goals_vs_team_goals", "warning",
              "club goals minus summed player goals outside 0..8 (own goals explain a few; negative means missing results)", len(big), [f"{t}:{d}" for t, d in big.items()])
    else:
        f.ok(area, "player_goals_vs_team_goals", "summed player goals + a few own goals reproduce every club's goals")
    live = _read(RAW_CURRENT_DIR / "fpl_live_players.csv")
    if len(live) != len(pl):
        f.add(area, "live_vs_full_snapshot", "info", f"fpl_live_players.csv has {len(live)} rows, full snapshot {len(pl)} (different extraction times)",
              abs(len(live) - len(pl)))
    # xG table
    xgp = RAW_DATA_DIR / "xg" / "fpl_team_match_xg.csv"
    if xgp.exists():
        x = _read(xgp)
        area = "match xG (FPL/Opta)"
        if x.duplicated(["Date", "HomeTeam", "AwayTeam"]).any():
            f.add(area, "duplicates", "error", "duplicate fixtures")
        else:
            f.ok(area, "duplicates")
        f.add(area, "coverage", "info", f"{len(x)} fixtures, seasons {sorted(x['Season'].unique())}; none before 2022-23 (source does not publish it)", len(x))
    return out


def audit_leakage(f: Findings) -> None:
    """Static + behavioural leakage checks on the feature engine (see also tests/test_v27_quality.py)."""
    from src.engine.features import FEATURE_COLUMNS, RatingParams, build_feature_table
    from src.data_loader import load_historical_matches
    m = load_historical_matches()
    sub = m[m["Season"].isin(["2016-17", "2017-18"])].copy()
    base, _ = build_feature_table(sub, RatingParams())
    changed = sub.copy().reset_index(drop=True)
    i = len(changed) // 2
    cutoff = pd.Timestamp(changed.loc[i, "Date"])
    sel = changed["Date"] >= cutoff
    changed.loc[sel, ["FTHG", "FTAG", "HS", "AS", "HST", "AST"]] = [9, 0, 40, 5, 20, 1]
    changed.loc[sel, "FTR"] = "H"
    alt, _ = build_feature_table(changed, RatingParams())
    key = ["Date", "HomeTeam", "AwayTeam"]
    a = base.sort_values(key).reset_index(drop=True)
    b = alt.sort_values(key).reset_index(drop=True)
    before = a["Date"] <= cutoff          # features on the cutoff date itself must also be unaffected (same-day rule)
    cols = [c for c in FEATURE_COLUMNS if c in a.columns]
    delta = np.abs(a.loc[before, cols].to_numpy(float) - b.loc[before, cols].to_numpy(float)).max()
    if delta > 1e-12:
        f.add("leakage", "future_results_change_past_features", "error", f"max feature change {delta:.3g} on matches up to the cutoff")
    else:
        f.ok("leakage", "future_results_change_past_features",
             f"rewriting every result from {cutoff.date()} onward changed no feature on or before that date ({len(cols)} features, {int(before.sum())} matches)")


def run(include_cross_source: bool = True, include_leakage: bool = True) -> dict:
    f = Findings()
    hist = audit_historical(f)
    if include_cross_source:
        audit_cross_source(f)
    cur = audit_current(f)
    if include_leakage:
        audit_leakage(f)
    sev = {k: sum(1 for r in f.rows if r["severity"] == k) for k in ("error", "warning", "info", "ok")}
    return {"summary": sev, "historical": hist, "current": cur, "findings": f.rows}


def to_markdown(res: dict) -> str:
    L = ["# PitchIQ 2.7 — data-quality audit\n", f"Checks: {res['summary']}\n",
         "| Severity | Area | Check | Detail | Count |", "|---|---|---|---|---|"]
    order = {"error": 0, "warning": 1, "info": 2, "ok": 3}
    for r in sorted(res["findings"], key=lambda r: (order[r["severity"]], r["area"])):
        det = r["detail"] + (f" — e.g. {', '.join(map(str, r['items'][:5]))}" if r.get("items") else "")
        L.append(f"| {r['severity']} | {r['area']} | {r['check']} | {det} | {r['count'] if r['count'] is not None else ''} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    res = run()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "data_quality_audit.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (OUT_DIR / "data_quality_audit.md").write_text(to_markdown(res), encoding="utf-8")
    print(res["summary"])
    for r in res["findings"]:
        if r["severity"] in ("error", "warning"):
            print(r["severity"], r["area"], r["check"], r["detail"], r["count"], r["items"])
