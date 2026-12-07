"""PL Facts: curated records with source references + facts computed from the project's own results.

* Curated facts live in ``Data/Reference/pl_facts_curated.json``.  Every entry names its sources and an
  ``as_of`` note.  Entries with a ``check`` are re-verified against the local match data (or the local
  2025/26 player file) each time the facts are built; a failing check is reported as FAILED, never hidden.
* Computed facts are derived from the 2015/16-to-date results (``load_historical_matches`` + live 2026/27)
  and change as new results arrive.  They state their scope, and points deductions are not applied.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from src.config import PROJECT_ROOT, standardize_team_name
from src.data_loader import load_current_season_results, load_historical_matches

CURATED = PROJECT_ROOT / "Data" / "Reference" / "pl_facts_curated.json"


def _all_matches() -> pd.DataFrame:
    h = load_historical_matches()
    try:
        c = load_current_season_results()
    except Exception:
        c = h.iloc[0:0]
    a = pd.concat([h, c], ignore_index=True)
    a["Date"] = pd.to_datetime(a["Date"])
    return a.sort_values("Date").reset_index(drop=True)


def _check(check: dict, matches: pd.DataFrame) -> tuple[str, str]:
    t = check["type"]
    try:
        if t == "score":
            r = matches[(matches["Date"] == check["date"]) & (matches["HomeTeam"] == check["home"]) & (matches["AwayTeam"] == check["away"])]
            ok = len(r) == 1 and (int(r.iloc[0]["FTHG"]), int(r.iloc[0]["FTAG"])) == (check["hg"], check["ag"])
            return ("verified" if ok else "FAILED", f"{check['home']} {check['hg']}-{check['ag']} {check['away']} on {check['date']} " + ("found in results" if ok else "not found in results"))
        if t == "scores":
            bad = [row for row in check["rows"] if not _check({"type": "score", "date": row[0], "home": row[1], "away": row[2], "hg": row[3], "ag": row[4]}, matches)[0] == "verified"]
            return ("verified" if not bad else "FAILED", f"{len(check['rows']) - len(bad)}/{len(check['rows'])} scorelines found in results")
        if t == "season_goals":
            tot = int(matches[matches["Season"] == check["season"]][["FTHG", "FTAG"]].sum().sum())
            return ("verified" if tot == check["total"] else "FAILED", f"{check['season']} results sum to {tot} goals")
        if t == "season_record":
            s = matches[matches["Season"] == check["season"]]
            h, a = s[s["HomeTeam"] == check["team"]], s[s["AwayTeam"] == check["team"]]
            w = int((h.FTHG > h.FTAG).sum() + (a.FTAG > a.FTHG).sum()); l = int((h.FTHG < h.FTAG).sum() + (a.FTAG < a.FTHG).sum())
            ga = int(h.FTAG.sum() + a.FTHG.sum()); gf = int(h.FTHG.sum() + a.FTAG.sum())
            ok = w == check["wins"] and l == check["losses"] and ga == check["goals_against"] and check.get("goals_for", gf) == gf
            return ("verified" if ok else "FAILED", f"{check['team']} {check['season']}: W{w} L{l} GF{gf} GA{ga} from results")
        if t == "all_wins":
            tm, op = check["team"], check["opponent"]
            m = matches[(matches["Date"] < check["before"]) & (((matches.HomeTeam == tm) & (matches.AwayTeam == op)) | ((matches.AwayTeam == tm) & (matches.HomeTeam == op)))]
            wins = int(((m.HomeTeam == tm) & (m.FTHG > m.FTAG)).sum() + ((m.AwayTeam == tm) & (m.FTAG > m.FTHG)).sum())
            ok = len(m) == check["n"] and wins == check["n"]
            return ("verified" if ok else "FAILED", f"{wins} wins in {len(m)} meetings in results")
        if t == "player_stat":
            d = pd.read_csv(PROJECT_ROOT / check["file"])
            r = d[d["player_name"] == check["player"]]
            ok = len(r) == 1 and float(r.iloc[0][check["column"]]) == check["value"]
            return ("verified" if ok else "FAILED", f"{check['player']} {check['column']} = {r.iloc[0][check['column']] if len(r) else 'n/a'} in the 2025/26 player file")
    except Exception as exc:  # a broken check must be visible
        return "FAILED", f"check error: {exc}"
    return "FAILED", f"unknown check type {t}"


def curated_facts(matches: pd.DataFrame | None = None) -> list[dict]:
    data = json.loads(CURATED.read_text(encoding="utf-8"))
    matches = _all_matches() if matches is None else matches
    sources = data["_meta"]["sources"]
    out = []
    for f in data["facts"]:
        status, note = ("source-cited", "from the cited page; outside the project's data range or not machine-checkable")
        if "check" in f:
            status, note = _check(f["check"], matches)
            if f["check"].get("partial") and status == "verified":
                status, note = "partly verified", f"{note}; {f['check']['partial']}"
        out.append({"id": f["id"], "kind": "record", "category": f["category"], "headline": f["headline"], "detail": f["detail"],
                    "as_of": f["as_of"], "sources": [sources[s] for s in f["sources"]], "verification": {"status": status, "note": note},
                    "retrieved": data["_meta"]["retrieved"]})
    return out


def _runs(matches: pd.DataFrame, predicate) -> tuple[int, str, str, str]:
    """Longest consecutive run per club (across seasons) for ``predicate(is_home, gf, ga)``."""
    best = (0, "", "", "")
    long = pd.concat([matches.assign(team=matches.HomeTeam, gf=matches.FTHG, ga=matches.FTAG, home=True),
                      matches.assign(team=matches.AwayTeam, gf=matches.FTAG, ga=matches.FTHG, home=False)]).sort_values(["team", "Date"])
    for team, g in long.groupby("team"):
        n, start = 0, None
        for r in g.itertuples():
            if predicate(r.home, r.gf, r.ga):
                n += 1
                start = start or r.Date
                if n > best[0]:
                    best = (n, team, str(start.date()), str(r.Date.date()))
            else:
                n, start = 0, None
    return best


def computed_facts(matches: pd.DataFrame | None = None) -> list[dict]:
    m = _all_matches() if matches is None else matches
    n = len(m)
    first, last = m["Date"].min().date(), m["Date"].max().date()
    scope = f"{n:,} Premier League matches, {first} to {last} (Football-Data.co.uk and the live 2026/27 feed)"
    src = [{"name": "Football-Data.co.uk - Premier League results 2015/16 to 2025/26", "url": "https://www.football-data.co.uk/englandm.php"}]
    if (m["Date"] >= "2026-07-01").any():            # the 2026/27 results come from the official FPL fixtures feed
        src.append({"name": "Fantasy Premier League fixtures feed - 2026/27 results", "url": "https://fantasy.premierleague.com/api/fixtures/"})
    out = []

    def add(id_, cat, head, detail):
        out.append({"id": id_, "kind": "computed", "category": cat, "headline": head, "detail": detail, "as_of": f"computed from {scope}",
                    "sources": src, "verification": {"status": "computed", "note": "derived directly from the results table; recomputed on every request"}, "retrieved": None})

    d = (m.FTHG - m.FTAG)
    big = m.assign(margin=d.abs(), total=m.FTHG + m.FTAG).sort_values(["margin", "total", "Date"], ascending=[False, False, False])
    top = big[big.margin == big.margin.iloc[0]]
    games = "; ".join(f"{r.HomeTeam} {r.FTHG}-{r.FTAG} {r.AwayTeam} ({r.Date.date()})" for r in top.itertuples())
    add("biggest-margin", "Remarkable scorelines", f"Biggest win margin since 2015/16: {int(top.margin.iloc[0])} goals", games)
    tot = m.assign(total=m.FTHG + m.FTAG).sort_values(["total", "Date"], ascending=[False, False])
    mx = tot[tot.total == tot.total.iloc[0]]
    add("highest-scoring", "Remarkable scorelines", f"Highest-scoring match since 2015/16: {int(mx.total.iloc[0])} goals",
        "; ".join(f"{r.HomeTeam} {r.FTHG}-{r.FTAG} {r.AwayTeam} ({r.Date.date()})" for r in mx.itertuples()))
    # comeback from half-time deficit
    if {"HTHG", "HTAG"} <= set(m.columns):
        hd = m.dropna(subset=["HTHG", "HTAG"])
        home_cb = hd[(hd.HTHG < hd.HTAG) & (hd.FTHG > hd.FTAG)].assign(deficit=lambda x: x.HTAG - x.HTHG, side="home")
        away_cb = hd[(hd.HTAG < hd.HTHG) & (hd.FTAG > hd.FTHG)].assign(deficit=lambda x: x.HTHG - x.HTAG, side="away")
        cb = pd.concat([home_cb, away_cb]).sort_values(["deficit", "Date"], ascending=[False, False])
        if len(cb):
            top = cb[cb.deficit == cb.deficit.iloc[0]]
            add("comeback", "Unusual", f"Biggest half-time deficit overturned to win: {int(top.deficit.iloc[0])} goals",
                "; ".join(f"{r.HomeTeam} {r.FTHG}-{r.FTAG} {r.AwayTeam} ({r.Date.date()}), half-time {int(r.HTHG)}-{int(r.HTAG)}" for r in top.itertuples()))
    # most goals by a club in a season, fewest conceded
    long = pd.concat([m.assign(team=m.HomeTeam, season=m.Season, gf=m.FTHG, ga=m.FTAG), m.assign(team=m.AwayTeam, season=m.Season, gf=m.FTAG, ga=m.FTHG)])
    full = long.groupby(["season", "team"]).agg(p=("gf", "size"), gf=("gf", "sum"), ga=("ga", "sum"))
    full = full[full.p == 38]
    if len(full):
        r = full.sort_values("gf", ascending=False).iloc[0]
        add("most-goals-season", "Seasons", f"Most goals by a club in a completed season since 2015/16: {int(r.gf)}", f"{full.sort_values('gf', ascending=False).index[0][1]} in {full.sort_values('gf', ascending=False).index[0][0]}")
        r = full.sort_values("ga").iloc[0]
        add("fewest-conceded", "Seasons", f"Fewest goals conceded in a completed season since 2015/16: {int(r.ga)}", f"{full.sort_values('ga').index[0][1]} in {full.sort_values('ga').index[0][0]}")
    unb = _runs(m, lambda h, gf, ga: gf >= ga)
    win = _runs(m, lambda h, gf, ga: gf > ga)
    los = _runs(m, lambda h, gf, ga: gf < ga)
    add("unbeaten", "Streaks", f"Longest unbeaten run since 2015/16: {unb[0]} matches", f"{unb[1]}, {unb[2]} to {unb[3]} (runs continue across seasons)")
    add("winning", "Streaks", f"Longest winning run since 2015/16: {win[0]} matches", f"{win[1]}, {win[2]} to {win[3]}")
    add("losing", "Streaks", f"Longest losing run since 2015/16: {los[0]} matches", f"{los[1]}, {los[2]} to {los[3]}")
    # home advantage over time
    by = m.groupby("Season").apply(lambda g: (g.FTR == "H").mean(), include_groups=False)
    lo, hi = by.idxmin(), by.idxmax()
    add("home-advantage", "Unusual", f"Home wins ranged from {by.min():.1%} ({lo}) to {by.max():.1%} ({hi})",
        "The lowest home-win rate came in a season played largely without crowds." if lo in ("2020-21",) else f"Seasons compared: {by.index.min()} to {by.index.max()}.")
    seven = int(((m.FTHG + m.FTAG) >= 7).sum())
    nil = int(((m.FTHG == 0) & (m.FTAG == 0)).sum())
    add("seven-plus", "Unusual", f"{seven} matches had seven or more goals; {nil} ended 0-0", f"Out of {n:,} matches since 2015/16 ({seven / n:.2%} and {nil / n:.2%}).")
    if {"HR", "AR"} <= set(m.columns):
        rr = m.assign(reds=m.HR.fillna(0) + m.AR.fillna(0)).sort_values(["reds", "Date"], ascending=[False, False])
        top = rr[rr.reds == rr.reds.iloc[0]]
        add("most-reds", "Unusual", f"Most red cards in a single match since 2015/16: {int(top.reds.iloc[0])}",
            "; ".join(f"{r.HomeTeam} {r.FTHG}-{r.FTAG} {r.AwayTeam} ({r.Date.date()})" for r in top.itertuples()))
    return out


def build() -> dict:
    matches = _all_matches()
    cur, comp = curated_facts(matches), computed_facts(matches)
    cats = sorted({f["category"] for f in cur + comp})
    return {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "categories": cats,
            "counts": {"records": len(cur), "computed": len(comp), "verified_against_data": sum(f["verification"]["status"] in ("verified", "partly verified") for f in cur),
                       "failed": sum(f["verification"]["status"] == "FAILED" for f in cur + comp)},
            "facts": cur + comp,
            "notes": ["Records change. 'As of' states what each fact was true at; check the league's records page for the latest.",
                      "Computed facts use results from 2015/16 onward only and do not apply points deductions.",
                      "Nothing here is generated by a model: curated entries are quoted from the cited pages, computed entries come from the results table."]}


if __name__ == "__main__":
    r = build()
    print(r["counts"])
    for f in r["facts"]:
        print(f["verification"]["status"].ljust(12), f["headline"])
