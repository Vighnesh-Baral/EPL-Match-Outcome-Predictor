"""Additional pre-kickoff team-strength features for V2.6 ablation (same-day protocol).

Every value is computed from matches played strictly before the fixture date; all fixtures of a
date are featurised before any of that date's results are applied (identical protocol to the
V2.5 FeatureEngine).  Short histories are padded with the running league mean.  These features
are candidates only: a group is kept only if the development-window ablation supports it.

No expected-goals proxy is used here.  "Finishing residual" is explicitly goals minus the league
conversion rate times shots on target; it is a shot-based quantity, not xG.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

EXTRA_GROUPS = {
    "shot_volume": ["h_sh10", "a_sh10", "h_sha10", "a_sha10"],
    "conversion": ["h_conv10", "a_conv10", "h_conva10", "a_conva10"],
    "finishing_residual": ["h_fin10", "a_fin10", "h_finA10", "a_finA10"],
    "venue_goals": ["h_home_gf5", "h_home_ga5", "a_away_gf5", "a_away_ga5"],
    "draw_tendency": ["h_draw20", "a_draw20"],
    "tempo": ["h_tot10", "a_tot10"],
}
EXTRA_COLUMNS = [c for cols in EXTRA_GROUPS.values() for c in cols]
_PRIOR_N = 30.0


def _padded(values: list[float], window: int, prior: float) -> float:
    recent = values[-window:]
    return (sum(recent) + (window - len(recent)) * prior) / window


class ExtraFeatureEngine:
    def __init__(self):
        self.hist = defaultdict(list)           # team -> list of dicts (all venues)
        self.venue = defaultdict(list)          # (team, 'H'/'A') -> list of (gf, ga)
        self.n = 0
        self.sum = defaultdict(float)           # league running sums

    def _lg(self, key: str, seed: float) -> float:
        return (self.sum[key] + _PRIOR_N * seed) / (self.n + _PRIOR_N)

    def features(self, home: str, away: str) -> dict[str, float]:
        sh = self._lg("sh", 12.5)
        sot = self._lg("sot", 4.3)
        g = self._lg("g", 1.38)
        conv = g / max(sot, 1e-6)
        draw = (self.sum["draw"] + _PRIOR_N * 0.25) / (self.n + _PRIOR_N)
        out = {}
        for side, team in (("h", home), ("a", away)):
            h = self.hist[team]
            out[f"{side}_sh10"] = _padded([r["sh"] for r in h], 10, sh)
            out[f"{side}_sha10"] = _padded([r["sha"] for r in h], 10, sh)
            last = h[-10:]
            gs, ss = sum(r["gf"] for r in last), sum(r["sot"] for r in last)
            ga, sa = sum(r["ga"] for r in last), sum(r["sota"] for r in last)
            out[f"{side}_conv10"] = (gs + 10 * conv) / (ss + 10)          # 10 shots-on-target pseudo-count
            out[f"{side}_conva10"] = (ga + 10 * conv) / (sa + 10)
            out[f"{side}_fin10"] = _padded([r["gf"] - conv * r["sot"] for r in h], 10, 0.0)
            out[f"{side}_finA10"] = _padded([r["ga"] - conv * r["sota"] for r in h], 10, 0.0)
            out[f"{side}_tot10"] = _padded([r["gf"] + r["ga"] for r in h], 10, 2 * g)
            d20 = h[-20:]
            out[f"{side}_draw20"] = (sum(r["draw"] for r in d20) + 10 * draw) / (len(d20) + 10)
        vh, va = self.venue[(home, "H")], self.venue[(away, "A")]
        gh, ga_ = self._lg("gh", 1.5), self._lg("ga", 1.2)
        out["h_home_gf5"] = _padded([r[0] for r in vh], 5, gh)
        out["h_home_ga5"] = _padded([r[1] for r in vh], 5, ga_)
        out["a_away_gf5"] = _padded([r[0] for r in va], 5, ga_)
        out["a_away_ga5"] = _padded([r[1] for r in va], 5, gh)
        return out

    def update(self, home, away, hg, ag, hs, as_, hst, ast) -> None:
        draw = float(hg == ag)
        self.hist[home].append({"gf": hg, "ga": ag, "sh": hs, "sha": as_, "sot": hst, "sota": ast, "draw": draw})
        self.hist[away].append({"gf": ag, "ga": hg, "sh": as_, "sha": hs, "sot": ast, "sota": hst, "draw": draw})
        self.venue[(home, "H")].append((hg, ag))
        self.venue[(away, "A")].append((ag, hg))
        self.n += 1
        for k, v in (("sh", (hs + as_) / 2), ("sot", (hst + ast) / 2), ("g", (hg + ag) / 2), ("gh", hg), ("ga", ag), ("draw", draw)):
            self.sum[k] += v


def build_extra_table(matches: pd.DataFrame) -> pd.DataFrame:
    data = matches.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values(["Date", "HomeTeam", "AwayTeam"], kind="stable")
    if data[["HS", "AS", "HST", "AST"]].isna().any().any():
        raise ValueError("Shot statistics missing; extra features require complete shot data.")
    eng = ExtraFeatureEngine()
    rows = []
    for date, day in data.groupby("Date", sort=True):
        for r in day.itertuples(index=False):
            f = eng.features(r.HomeTeam, r.AwayTeam)
            f.update({"Date": date, "HomeTeam": r.HomeTeam, "AwayTeam": r.AwayTeam})
            rows.append(f)
        for r in day.itertuples(index=False):
            eng.update(r.HomeTeam, r.AwayTeam, float(r.FTHG), float(r.FTAG), float(r.HS), float(r.AS), float(r.HST), float(r.AST))
    out = pd.DataFrame(rows)
    if not np.isfinite(out[EXTRA_COLUMNS].to_numpy(float)).all():
        raise ValueError("Non-finite extra features.")
    return out
