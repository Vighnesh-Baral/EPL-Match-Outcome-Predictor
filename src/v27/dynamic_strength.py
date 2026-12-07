"""Dynamic team strength (V2.7): ratings that move after every match day and keep their history.

Four components, each opponent-adjusted and updated by an online Poisson-gradient step:
  attack / defence   goals for / against, home advantage handled through separate home and away league means
  midfield (control) shots for / against, same update on shot counts -- a *proxy*: no free source offers possession
  goalkeeping        decayed goals-prevented vs shots on target faced, shrunk toward 0 by a pseudo-sample
Ratings are log-rate offsets from the league level, so 0 = average.  Between seasons they are shrunk by
``CARRY``; a team never seen before starts at 0 and is flagged by ``n_matches`` (confidence).

Leakage rule (same-day protocol): every fixture of a date is read BEFORE any result of that date is applied.
Snapshots hold the state *after* a match day for the teams that played (latest row per team = current rating);
a snapshot dated D contains no information from after D.

Shot-based components need shot data, which the current-season feed does not carry; for such rows the
shot/goalkeeping state is left untouched and reported as not updated (never filled in).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

ETA_GOALS, ETA_SHOTS = 0.05, 0.05
CARRY = 0.70
GK_DECAY, GK_PRIOR_N = 0.93, 8.0
PRIOR_N = 30.0                                  # pseudo-matches for the running league means


@dataclass
class _Team:
    att: float = 0.0
    dfn: float = 0.0
    sat: float = 0.0
    sdf: float = 0.0
    gk_sum: float = 0.0
    gk_n: float = 0.0
    n: int = 0
    n_shots: int = 0


class DynamicStrength:
    def __init__(self):
        self.t: dict[str, _Team] = defaultdict(_Team)
        self.sum = defaultdict(float)
        self.n = 0
        self.n_shot_matches = 0
        self.season: str | None = None

    # -- league levels (running means, shrunk to sensible seeds so the first matches are stable) ----------
    def _lg(self, key: str, seed: float, n: float | None = None) -> float:
        n = self.n if n is None else n
        return (self.sum[key] + PRIOR_N * seed) / (n + PRIOR_N)

    def start_season(self, season: str) -> None:
        if self.season is not None and season != self.season:
            for t in self.t.values():
                t.att *= CARRY; t.dfn *= CARRY; t.sat *= CARRY; t.sdf *= CARRY
                t.gk_sum *= CARRY; t.gk_n *= CARRY
        self.season = season

    def gk_rating(self, team: str) -> float:
        t = self.t[team]
        return t.gk_sum / (t.gk_n + GK_PRIOR_N)

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        h, a = self.t[home], self.t[away]
        return (self._lg("gh", 1.5) * float(np.exp(h.att - a.dfn)), self._lg("ga", 1.2) * float(np.exp(a.att - h.dfn)))

    def features(self, home: str, away: str) -> dict[str, float]:
        h, a = self.t[home], self.t[away]
        lh, la = self.expected_goals(home, away)
        return {"h_dyn_att": h.att, "h_dyn_def": h.dfn, "h_dyn_mid": h.sat + h.sdf, "h_dyn_gk": self.gk_rating(home),
                "a_dyn_att": a.att, "a_dyn_def": a.dfn, "a_dyn_mid": a.sat + a.sdf, "a_dyn_gk": self.gk_rating(away),
                "dyn_xg_h": lh, "dyn_xg_a": la, "dyn_xg_diff": lh - la}

    def update(self, home, away, hg, ag, hs=None, as_=None, hst=None, ast=None) -> None:
        h, a = self.t[home], self.t[away]
        lh, la = self.expected_goals(home, away)
        h.att += ETA_GOALS * (hg - lh); a.dfn -= ETA_GOALS * (hg - lh)
        a.att += ETA_GOALS * (ag - la); h.dfn -= ETA_GOALS * (ag - la)
        self.n += 1
        self.sum["gh"] += hg; self.sum["ga"] += ag
        h.n += 1; a.n += 1
        if None not in (hs, as_, hst, ast) and not any(pd.isna(v) for v in (hs, as_, hst, ast)):
            sh_h = self._lg("sh_h", 13.0, self.n_shot_matches) * float(np.exp(h.sat - a.sdf))
            sh_a = self._lg("sh_a", 11.0, self.n_shot_matches) * float(np.exp(a.sat - h.sdf))
            h.sat += ETA_SHOTS * (hs - sh_h) / sh_h; a.sdf -= ETA_SHOTS * (hs - sh_h) / sh_h
            a.sat += ETA_SHOTS * (as_ - sh_a) / sh_a; h.sdf -= ETA_SHOTS * (as_ - sh_a) / sh_a
            conv = (self.sum["g_all"] + PRIOR_N * 2.8) / (self.sum["sot_all"] + PRIOR_N * 9.0)       # league goals per shot on target
            for team, sot_faced, conceded in ((h, ast, ag), (a, hst, hg)):
                team.gk_sum = GK_DECAY * team.gk_sum + (conv * sot_faced - conceded)
                team.gk_n = GK_DECAY * team.gk_n + 1.0
                team.n_shots += 1
            self.sum["sh_h"] += hs; self.sum["sh_a"] += as_
            self.sum["g_all"] += hg + ag; self.sum["sot_all"] += hst + ast
            self.n_shot_matches += 1

    def snapshot(self, date, season: str, teams=None) -> list[dict]:
        return [{"Date": pd.Timestamp(date).date().isoformat(), "Season": season, "Team": team,
                 "Attack": round(t.att, 4), "Defence": round(t.dfn, 4), "Midfield_Control": round(t.sat + t.sdf, 4),
                 "Goalkeeping": round(self.gk_rating(team), 4), "Matches_In_Model": t.n, "Matches_With_Shot_Data": t.n_shots}
                for team, t in sorted(self.t.items()) if t.n > 0 and (teams is None or team in teams)]


def season_of(date: pd.Timestamp) -> str:
    y = date.year if date.month >= 7 else date.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def run(matches: pd.DataFrame, snapshots: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pre-match features for every match plus (optionally) a per-match-day snapshot history."""
    data = matches.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values(["Date", "HomeTeam", "AwayTeam"], kind="stable")
    eng, rows, snaps = DynamicStrength(), [], []
    for date, day in data.groupby("Date", sort=True):
        eng.start_season(season_of(date))
        for r in day.itertuples(index=False):                       # 1) read: no result of this date is in the state yet
            rows.append({"Date": date, "HomeTeam": r.HomeTeam, "AwayTeam": r.AwayTeam, **eng.features(r.HomeTeam, r.AwayTeam)})
        for r in day.itertuples(index=False):                       # 2) then apply the day's results
            g = lambda c: getattr(r, c, None)
            eng.update(r.HomeTeam, r.AwayTeam, float(r.FTHG), float(r.FTAG), g("HS"), g("AS"), g("HST"), g("AST"))
        if snapshots:
            snaps += eng.snapshot(date, eng.season, set(day['HomeTeam']) | set(day['AwayTeam']))   # only teams whose state changed that day
    return pd.DataFrame(rows), pd.DataFrame(snaps)
