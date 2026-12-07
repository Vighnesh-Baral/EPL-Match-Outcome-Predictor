"""Real match-level expected goals from the FPL archive (Opta xG published by the FPL API).

Source : https://github.com/vaastav/Fantasy-Premier-League  data/<season>/gws/merged_gw.csv + fixtures.csv + teams.csv
Coverage: FPL started publishing per-player ``expected_goals`` in 2022-23 from gameweek 16 (Dec 2022); before that the
column does not exist.  So real xG covers ~1.6 of the 3 validation seasons and none of the development window.

Team xG for a fixture = sum of its players' ``expected_goals`` (players attached to the club through the fixture id and
``was_home`` flag, which is exact).  Own goals are not part of xG.  Each fixture is mapped to football-data results by
(date, home, away); unmatched or partially covered fixtures are dropped, never imputed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW_DATA_DIR, standardize_team_name

XG_SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
OUT_FILE = RAW_DATA_DIR / "xg" / "fpl_team_match_xg.csv"
FIRST_XG_GW = {"2022-23": 16}


def team_match_xg(season: str, gw: pd.DataFrame, fixtures: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    names = teams.set_index("id")["name"].map(standardize_team_name).to_dict()
    fx = fixtures.rename(columns={"id": "fixture"})[["fixture", "event", "team_h", "team_a", "kickoff_time", "team_h_score", "team_a_score", "finished"]]
    g = gw[["element", "fixture", "was_home", "expected_goals", "goals_scored", "own_goals", "minutes"]].copy()
    g["was_home"] = g["was_home"].astype(str).str.lower().isin(["true", "1"])
    for c in ("expected_goals", "goals_scored", "own_goals", "minutes"):
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g = g.drop_duplicates(["element", "fixture"])
    agg = g.groupby(["fixture", "was_home"]).agg(xg=("expected_goals", "sum"), xg_n=("expected_goals", "count"),
                                                  goals=("goals_scored", "sum"), og=("own_goals", "sum")).reset_index()
    home = agg[agg["was_home"]].drop(columns="was_home").add_prefix("h_").rename(columns={"h_fixture": "fixture"})
    away = agg[~agg["was_home"]].drop(columns="was_home").add_prefix("a_").rename(columns={"a_fixture": "fixture"})
    m = fx.merge(home, on="fixture").merge(away, on="fixture")
    m = m[m["finished"].astype(str).str.lower().isin(["true", "1"])]
    if season in FIRST_XG_GW:
        m = m[m["event"] >= FIRST_XG_GW[season]]
    m["Season"] = season
    m["Date"] = pd.to_datetime(m["kickoff_time"], utc=True).dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    m["HomeTeam"] = m["team_h"].map(names)
    m["AwayTeam"] = m["team_a"].map(names)
    # internal consistency: player goals + opponent own goals must reproduce the official score
    m["score_check"] = ((m["h_goals"] + m["a_og"] == m["team_h_score"]) & (m["a_goals"] + m["h_og"] == m["team_a_score"]))
    return m.rename(columns={"h_xg": "xG_home", "a_xg": "xG_away", "team_h_score": "FPL_HG", "team_a_score": "FPL_AG"})[
        ["Season", "fixture", "event", "Date", "HomeTeam", "AwayTeam", "FPL_HG", "FPL_AG", "xG_home", "xG_away", "score_check"]]


def build(archive_dir: Path, results: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Build the team-match xG table from a local copy of the archive and validate it against results."""
    frames, audit = [], {}
    for s in XG_SEASONS:
        d = Path(archive_dir) / s
        gw = pd.read_csv(d / "merged_gw.csv", low_memory=False, on_bad_lines="skip")
        t = team_match_xg(s, gw, pd.read_csv(d / "fixtures.csv"), pd.read_csv(d / "teams.csv"))
        res = results[results["Season"] == s][["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]]
        j = t.merge(res, on=["HomeTeam", "AwayTeam"], how="left", suffixes=("", "_fd"))
        date_gap = (j["Date"] - j["Date_fd"]).dt.days.abs()
        ok = j["FTHG"].notna() & (date_gap <= 1) & (j["FPL_HG"] == j["FTHG"]) & (j["FPL_AG"] == j["FTAG"]) & j["score_check"]
        audit[s] = {"fpl_fixtures_with_xg": int(len(t)), "matched_to_results": int(j["FTHG"].notna().sum()),
                    "score_and_date_agree": int(ok.sum()), "player_sum_reproduces_score": int(t["score_check"].sum()),
                    "dropped": int((~ok).sum()), "xg_per_goal": float(t["xG_home"].sum() + t["xG_away"].sum()) / float(t["FPL_HG"].sum() + t["FPL_AG"].sum())}
        good = j[ok].copy()
        good["Date"] = good["Date_fd"]          # use the results file's date as the canonical key
        frames.append(good[["Season", "Date", "HomeTeam", "AwayTeam", "xG_home", "xG_away", "fixture", "event"]])
    out = pd.concat(frames, ignore_index=True)
    return out, audit


def load() -> pd.DataFrame:
    if not OUT_FILE.exists():
        raise FileNotFoundError(f"{OUT_FILE} missing: run `python -m src.v26.xg_experiment --build <archive_dir>`.")
    x = pd.read_csv(OUT_FILE, parse_dates=["Date"])
    return x
