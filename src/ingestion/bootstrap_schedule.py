"""One-off migration: build ``schedule_2026_27.csv`` from data already in the project.

Sources (all pre-existing, real data):
  * OpenFootball 2026-27 season file  -> all 380 fixtures with dates and kick-off times
  * current_standings_2026_27.csv     -> every club has played N matches, so matchdays 1..N are Completed
  * OpenFootball + match_results      -> scores where they are known
Matches that are Completed but whose score is not available in any source keep blank scores.
Run once; afterwards ``python -m src.ingestion.refresh`` maintains the file from the FPL API.
"""
from __future__ import annotations

import pandas as pd

from src.config import RAW_CURRENT_DIR
from src.data_sources.openfootball import load_openfootball_season


def build() -> pd.DataFrame:
    of = load_openfootball_season("2026-27")
    standings = pd.read_csv(RAW_CURRENT_DIR / "current_standings_2026_27.csv", encoding="utf-8-sig")
    through = int(standings["MP"].min())
    log = pd.read_csv(RAW_CURRENT_DIR / "match_results_2026_27.csv")
    scores = {(r.HomeTeam, r.AwayTeam): (r.FTHG, r.FTAG) for r in log.itertuples()}
    scores.update({(r.HomeTeam, r.AwayTeam): (r.FTHG, r.FTAG) for r in of[of["Played"]].itertuples()})
    sched = of.sort_values(["Matchday", "Date", "KickOff", "HomeTeam"], kind="stable").copy()
    sched["Fixture"] = sched.groupby("Matchday").cumcount() + 1
    sched["Status"] = ["Completed" if m <= through else "Scheduled" for m in sched["Matchday"]]
    sched["FTHG"] = [scores.get((h, a), (None, None))[0] if st == "Completed" else None
                     for h, a, st in zip(sched["HomeTeam"], sched["AwayTeam"], sched["Status"])]
    sched["FTAG"] = [scores.get((h, a), (None, None))[1] if st == "Completed" else None
                     for h, a, st in zip(sched["HomeTeam"], sched["AwayTeam"], sched["Status"])]
    sched["Date"] = sched["Date"].dt.strftime("%Y-%m-%d")
    sched["Source"] = "openfootball+matchday_snapshot"
    sched["fixture_id"] = range(1, len(sched) + 1)
    return sched[["Matchday", "Fixture", "HomeTeam", "AwayTeam", "Status", "Date", "KickOff", "FTHG", "FTAG", "Source", "fixture_id"]]


if __name__ == "__main__":
    out = build()
    path = RAW_CURRENT_DIR / "schedule_2026_27.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path}: {len(out)} fixtures, {int((out.Status == 'Completed').sum())} completed, "
          f"{int(out.FTHG.notna().sum())} with known scores")
