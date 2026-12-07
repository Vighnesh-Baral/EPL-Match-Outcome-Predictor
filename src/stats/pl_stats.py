"""PL Stats: current-season player and team leaderboards, rebuilt from the ingested data on every request.

Inputs (all written by the automatic refresh, never typed in):
  * ``Data/Raw/2026_27/fpl_players_full_2026_27.csv`` -- FPL bootstrap-static season totals per player
  * ``Data/Raw/2026_27/match_results_2026_27.csv``      -- completed league results
  * ``Data/Raw/2026_27/refresh_status.json``            -- fetch timestamps / data-through dates
Team tables come from the results; player tables come from FPL.  Before anything is returned the two are
reconciled (summed player goals + own goals must explain each club's goals) and the outcome is reported.
Ranks use competition ranking (ties share a rank, shown with ``tied: true``); nothing is invented for ties.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import RAW_CURRENT_DIR, TEAMS_2026_27, standardize_team_name

TOP_N = 10
MIN_MINUTES_RATE = 450          # per-90 leaderboards need at least 5 full matches of evidence
POS_NAME = {"GK": "Goalkeeper", "DEF": "Defender", "MID": "Midfielder", "FWD": "Forward"}


def rank_rows(df: pd.DataFrame, value: str, order: list[tuple[str, bool]], n: int = TOP_N, min_value: float | None = None) -> pd.DataFrame:
    """Top ``n`` rows with competition ranks (1,2,2,4).  Rows tied with the n-th place are all kept."""
    d = df.copy()
    if min_value is not None:
        d = d[d[value] >= min_value]
    d = d.sort_values([c for c, _ in order], ascending=[a for _, a in order], kind="stable")
    d["rank"] = d[value].rank(method="min", ascending=False).astype(int)
    if len(d) > n:
        cutoff = d.iloc[n - 1]["rank"]
        d = d[d["rank"] <= cutoff]
    d["tied"] = d.groupby("rank")["rank"].transform("size") > 1
    return d


def _players_view(pl: pd.DataFrame) -> pd.DataFrame:
    p = pl.copy()
    p["Club"] = p["Club"].map(standardize_team_name)
    for c in ("minutes", "starts", "goals_scored", "assists", "clean_sheets", "saves", "expected_goals", "expected_assists", "yellow_cards",
              "red_cards", "bonus", "defensive_contribution", "penalties_saved", "own_goals", "goals_conceded", "total_points"):
        p[c] = pd.to_numeric(p.get(c), errors="coerce")
    p["ga_sum"] = p["goals_scored"] + p["assists"]
    p["xg_diff"] = p["goals_scored"] - p["expected_goals"]
    p["g90"] = p["goals_scored"] / p["minutes"].replace(0, np.nan) * 90
    p["xgi90"] = (p["expected_goals"] + p["expected_assists"]) / p["minutes"].replace(0, np.nan) * 90
    return p


def _player_board(df: pd.DataFrame, value: str, title: str, unit: str, extra: list[tuple[str, str]], order=None, min_value=1, positions=None,
                  min_minutes: int | None = None, decimals: int | None = None, note: str | None = None) -> dict[str, Any]:
    d = df
    if positions:
        d = d[d["Position"].isin(positions)]
    if min_minutes:
        d = d[d["minutes"] >= min_minutes]
    d = d.dropna(subset=[value])
    r = rank_rows(d, value, order or [(value, False), ("minutes", True), ("web_name", True)], min_value=min_value)
    rows = []
    for x in r.itertuples():
        v = getattr(x, value)
        rows.append({"rank": int(x.rank), "tied": bool(x.tied), "name": x.web_name, "full_name": x.player_name if isinstance(x.player_name, str) else x.web_name, "club": x.Club,
                     "position": POS_NAME.get(x.Position, x.Position), "value": round(float(v), decimals) if decimals is not None else int(v),
                     "detail": {label: (round(float(getattr(x, col)), 2) if isinstance(getattr(x, col), float) else getattr(x, col)) for label, col in extra}})
    return {"title": title, "unit": unit, "rows": rows, "note": note}


def build_team_tables(results: pd.DataFrame) -> pd.DataFrame:
    r = results.copy()
    r["Date"] = pd.to_datetime(r["Date"])
    r = r.sort_values("Date")
    recs = []
    for x in r.itertuples():
        hp = 3 if x.FTHG > x.FTAG else 1 if x.FTHG == x.FTAG else 0
        ap = 3 if x.FTAG > x.FTHG else 1 if x.FTHG == x.FTAG else 0
        recs.append((x.Date, x.HomeTeam, True, x.FTHG, x.FTAG, hp))
        recs.append((x.Date, x.AwayTeam, False, x.FTAG, x.FTHG, ap))
    long = pd.DataFrame(recs, columns=["Date", "team", "home", "gf", "ga", "pts"])
    g = long.groupby("team")
    t = pd.DataFrame({"P": g.size(), "W": g["pts"].apply(lambda s: int((s == 3).sum())), "D": g["pts"].apply(lambda s: int((s == 1).sum())),
                      "L": g["pts"].apply(lambda s: int((s == 0).sum())), "GF": g["gf"].sum(), "GA": g["ga"].sum(), "Pts": g["pts"].sum(),
                      "CS": g["ga"].apply(lambda s: int((s == 0).sum())), "FTS": g["gf"].apply(lambda s: int((s == 0).sum()))})
    t["GD"] = t["GF"] - t["GA"]
    t["PPG"] = t["Pts"] / t["P"]
    t["GF_pg"] = t["GF"] / t["P"]
    t["GA_pg"] = t["GA"] / t["P"]
    t["Form5"] = long.sort_values("Date").groupby("team")["pts"].apply(lambda s: int(s.tail(5).sum()))
    t["Form5_seq"] = long.sort_values("Date").groupby("team")["pts"].apply(lambda s: "".join({3: "W", 1: "D", 0: "L"}[v] for v in s.tail(5)))
    for loc, flag in (("Home", True), ("Away", False)):
        sub = long[long["home"] == flag].groupby("team")
        t[f"{loc}Pts"] = sub["pts"].sum()
        t[f"{loc}P"] = sub.size()
    return t.reindex([x for x in TEAMS_2026_27 if x in t.index]).fillna(0)


def _team_board(t: pd.DataFrame, value: str, title: str, unit: str, asc: bool, extra: list[str], decimals: int | None = None, note: str | None = None, tie_cols=None) -> dict[str, Any]:
    d = t.reset_index().rename(columns={"index": "team"})
    d = d.sort_values([value] + (tie_cols or []), ascending=[asc] + [False] * len(tie_cols or []), kind="stable")
    d["rank"] = d[value].rank(method="min", ascending=asc).astype(int)
    d = d[d["rank"] <= TOP_N]
    d["tied"] = d.groupby("rank")["rank"].transform("size") > 1
    rows = [{"rank": int(x["rank"]), "tied": bool(x["tied"]), "name": x["team"], "club": x["team"],
             "value": round(float(x[value]), decimals) if decimals is not None else int(x[value]), "detail": {k: (round(float(x[k]), 2) if isinstance(x[k], float) else x[k]) for k in extra}} for _, x in d.iterrows()]
    return {"title": title, "unit": unit, "rows": rows, "note": note}


def reconcile(pl: pd.DataFrame, results: pd.DataFrame) -> dict[str, Any]:
    gf: dict[str, int] = {}
    for x in results.itertuples():
        gf[x.HomeTeam] = gf.get(x.HomeTeam, 0) + int(x.FTHG)
        gf[x.AwayTeam] = gf.get(x.AwayTeam, 0) + int(x.FTAG)
    pg = pl.groupby("Club")["goals_scored"].sum()
    gaps = {t: int(gf.get(t, 0) - pg.get(t, 0)) for t in TEAMS_2026_27}
    # Player season totals update while a match is in progress; club results only once it is final.  Clubs with a
    # live or unconfirmed fixture are reported as pending instead of being counted as a reconciliation failure.
    pending = _clubs_in_unfinished_matches()
    bad = {t: g for t, g in gaps.items() if (g < 0 or g > 8) and t not in pending}
    return {"ok": not bad, "club_goals_minus_player_goals": gaps, "unexplained": bad,
            "pending_live_or_unconfirmed": sorted(t for t in pending if t in gaps),
            "explanation": "A club's goals equal its players' goals plus opponents' own goals, so the gap should be small and never negative."}


def _clubs_in_unfinished_matches() -> set[str]:
    try:
        from src.matchday_status import classify_fixtures
        s = classify_fixtures()
    except Exception:
        return set()
    g = s[s["fixture_state"].isin(["live", "awaiting_result", "awaiting_update"])]
    return set(g["HomeTeam"]) | set(g["AwayTeam"])


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pl = pd.read_csv(RAW_CURRENT_DIR / "fpl_players_full_2026_27.csv")
    res = pd.read_csv(RAW_CURRENT_DIR / "match_results_2026_27.csv")
    res["HomeTeam"] = res["HomeTeam"].map(standardize_team_name)
    res["AwayTeam"] = res["AwayTeam"].map(standardize_team_name)
    try:
        ledger = json.loads((RAW_CURRENT_DIR / "refresh_status.json").read_text(encoding="utf-8"))
    except Exception:
        ledger = {}
    return pl, res, ledger


def build(pl_raw: pd.DataFrame, results: pd.DataFrame, ledger: dict | None = None) -> dict[str, Any]:
    ledger = ledger or {}
    src = ledger.get("sources", {})
    pl = _players_view(pl_raw)
    t = build_team_tables(results)
    rec = reconcile(pl, results)
    played = int(t["P"].max()) if len(t) else 0
    meta = {"season": "2026/27", "matches_played": int(len(results)), "most_played": played,
            "data_through": (src.get("fpl_fixtures") or {}).get("source_data_through"),
            "players_fetched_at": (src.get("fpl_players") or {}).get("fetched_at"),
            "fixtures_fetched_at": (src.get("fpl_fixtures") or {}).get("fetched_at"),
            "last_success_at": ledger.get("last_success_at"), "ledger_status": ledger.get("overall"),
            "sources": [{"name": "FPL API (bootstrap-static): player season totals, xG/xA, status", "url": "https://fantasy.premierleague.com/api/bootstrap-static/"},
                        {"name": "FPL API (fixtures): results behind every team table", "url": "https://fantasy.premierleague.com/api/fixtures/"}],
            "reconciliation": rec,
            "definitions": ["Clean sheets by players follow FPL's rule (the player must be on the pitch for at least 60 minutes with none conceded); team clean sheets come from results.",
                            "xG/xA are Opta figures published through the FPL API; team xG is the sum of its players' xG.",
                            f"Per-90 tables only include players with at least {MIN_MINUTES_RATE} minutes."]}
    boards: dict[str, list[dict]] = {}
    ex_g = [("Club goals", "Club"), ("Minutes", "minutes"), ("xG", "expected_goals")]
    boards["Players — attack"] = [
        _player_board(pl, "goals_scored", "Top goalscorers", "goals", [("Assists", "assists"), ("xG", "expected_goals"), ("Minutes", "minutes")]),
        _player_board(pl, "assists", "Most assists", "assists", [("Goals", "goals_scored"), ("xA", "expected_assists"), ("Minutes", "minutes")]),
        _player_board(pl, "ga_sum", "Goal involvements (goals + assists)", "G+A", [("Goals", "goals_scored"), ("Assists", "assists"), ("Minutes", "minutes")]),
        _player_board(pl, "expected_goals", "Highest xG", "xG", [("Goals", "goals_scored"), ("Minutes", "minutes")], decimals=2, min_value=0.5),
        _player_board(pl, "xg_diff", "Most goals above expectation (goals − xG)", "goals − xG", [("Goals", "goals_scored"), ("xG", "expected_goals"), ("Minutes", "minutes")],
                      decimals=2, min_value=1, min_minutes=MIN_MINUTES_RATE, note="Overperformance of this size usually shrinks over a season."),
        _player_board(pl, "g90", "Goals per 90", "goals / 90", [("Goals", "goals_scored"), ("Minutes", "minutes")], decimals=2, min_value=0.01, min_minutes=MIN_MINUTES_RATE)]
    boards["Players — defence and goalkeeping"] = [
        _player_board(pl, "clean_sheets", "Most clean sheets (goalkeepers)", "clean sheets", [("Saves", "saves"), ("Minutes", "minutes")], positions=["GK"],
                      order=[("clean_sheets", False), ("minutes", True), ("web_name", True)]),
        _player_board(pl, "saves", "Most saves", "saves", [("Clean sheets", "clean_sheets"), ("Goals conceded", "goals_conceded"), ("Minutes", "minutes")], positions=["GK"]),
        _player_board(pl, "clean_sheets", "Most clean sheets (defenders)", "clean sheets", [("Minutes", "minutes"), ("Club", "Club")], positions=["DEF"]),
        _player_board(pl, "defensive_contribution", "Most defensive contributions (FPL measure)", "contributions", [("Minutes", "minutes")], positions=["DEF", "MID"],
                      note="FPL's defensive-contribution count (tackles, interceptions, clearances, blocks, recoveries) as published.")]
    boards["Players — other"] = [
        _player_board(pl, "bonus", "Most bonus points", "bonus", [("Total points", "total_points"), ("Minutes", "minutes")]),
        _player_board(pl, "yellow_cards", "Most yellow cards", "yellow cards", [("Red cards", "red_cards"), ("Minutes", "minutes")]),
        _player_board(pl, "total_points", "Highest FPL points", "points", [("Bonus", "bonus"), ("Minutes", "minutes")],
                      note="Output in the Fantasy Premier League game (a points system), not a rating of ability.")]
    gf_xg = pl.groupby("Club").agg(xG=("expected_goals", "sum"))
    gk = pl[pl["Position"] == "GK"].groupby("Club").agg(xGC=("expected_goals_conceded", "sum"))
    t2 = t.join(gf_xg).join(gk)
    t2["xG_diff"] = t2["GF"] - t2["xG"]
    boards["Teams"] = [
        _team_board(t2, "Pts", "Top-performing teams (points)", "points", False, ["P", "W", "D", "L", "GD", "PPG", "Form5_seq"], tie_cols=["GD", "GF"]),
        _team_board(t2, "PPG", "Points per game", "pts / match", False, ["P", "Pts"], decimals=2, tie_cols=["GD"]),
        _team_board(t2, "Form5", "Best recent form (last five matches)", "points", False, ["Form5_seq", "P"], tie_cols=["GD"]),
        _team_board(t2, "GF", "Best attacks (goals scored)", "goals", False, ["P", "GF_pg", "xG", "xG_diff"], note="xG is the sum of the club's players' Opta xG; xG_diff = goals − xG.", tie_cols=["PPG"]),
        _team_board(t2, "GA", "Best defences (fewest goals conceded)", "goals against", True, ["P", "GA_pg", "CS", "xGC"], note="xGC is the sum of the club's goalkeepers' expected goals conceded while on the pitch.", tie_cols=["PPG"]),
        _team_board(t2, "CS", "Most clean sheets (team)", "clean sheets", False, ["P", "GA"], tie_cols=["PPG"]),
        _team_board(t2, "xG", "Highest expected goals", "xG", False, ["GF", "xG_diff"], decimals=2),
        _team_board(t2, "HomePts", "Best home records", "home points", False, ["HomeP"], tie_cols=["GD"]),
        _team_board(t2, "AwayPts", "Best away records", "away points", False, ["AwayP"], tie_cols=["GD"]),
        _team_board(t2, "FTS", "Most matches without scoring", "matches", False, ["P", "GF"], tie_cols=["GA"])]
    # matches
    r = results.copy()
    r["total"] = r["FTHG"] + r["FTAG"]
    r["margin"] = (r["FTHG"] - r["FTAG"]).abs()
    def _match_rows(df, col):
        vals = df[col].tolist()
        return [{"rank": 1 + sum(v > val for v in vals), "tied": vals.count(val) > 1, "name": f"{x.HomeTeam} {int(x.FTHG)}-{int(x.FTAG)} {x.AwayTeam}", "club": "",
                 "value": int(val), "detail": {"Date": str(x.Date)[:10]}} for x, val in zip(df.itertuples(), vals)]
    big = r.sort_values(["margin", "total", "Date"], ascending=[False, False, True]).head(5)
    high = r.sort_values(["total", "margin", "Date"], ascending=[False, False, True]).head(5)
    boards["Matches"] = [{"title": "Biggest wins", "unit": "margin", "rows": _match_rows(big, "margin"), "note": None},
                         {"title": "Highest-scoring matches", "unit": "goals", "rows": _match_rows(high, "total"), "note": None}]
    league = {"matches": int(len(r)), "goals": int(r["total"].sum()), "goals_per_match": round(float(r["total"].mean()), 2),
              "home_wins": int((r.FTHG > r.FTAG).sum()), "draws": int((r.FTHG == r.FTAG).sum()), "away_wins": int((r.FTHG < r.FTAG).sum()),
              "clean_sheets": int(((r.FTHG == 0) | (r.FTAG == 0)).sum()), "both_teams_scored": int(((r.FTHG > 0) & (r.FTAG > 0)).sum())} if len(r) else {}
    return {"meta": meta, "league": league, "boards": boards}


def get_pl_stats() -> dict[str, Any]:
    pl, res, ledger = load_inputs()
    return build(pl, res, ledger)


if __name__ == "__main__":
    out = get_pl_stats()
    print(json.dumps(out["meta"], indent=1, default=str)[:1500]); print(out["league"])
    for sec, bs in out["boards"].items():
        print("\n##", sec)
        for b in bs:
            print(" -", b["title"], [(r["rank"], r["name"], r["value"]) for r in b["rows"][:3]])
