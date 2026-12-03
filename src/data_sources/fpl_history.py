"""Historical FPL per-player, per-fixture minutes and points (community archive, MIT licence).

Source : https://github.com/vaastav/Fantasy-Premier-League  (data/<season>/gws/merged_gw.csv, fixtures.csv, teams.csv)
Used   : ONLY to build leakage-safe, pre-match squad-availability features for backtesting.  Each
         player-fixture row is attached to its club through the fixture id (home/away flag), which is
         exact even for mid-season transfers.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from src.config import RAW_DATA_DIR, standardize_team_name

BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
CACHE = RAW_DATA_DIR / "fpl_history"
# fixtures.csv / teams.csv (needed to attach players to clubs exactly) exist from 2019-20 onwards; earlier seasons
# cannot be mapped without guessing, so they are not used.
SEASONS = [f"{y}-{str(y + 1)[2:]}" for y in range(2019, 2026)]


def _read(text: bytes) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(io.StringIO(text.decode(enc)), low_memory=False, on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    raise ValueError("Cannot decode FPL archive file.")


def download_season(season: str, session=None) -> dict[str, pd.DataFrame]:
    import requests
    client = session or requests
    out = {}
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, path in (("gw", "gws/merged_gw.csv"), ("fixtures", "fixtures.csv"), ("teams", "teams.csv")):
        local = CACHE / f"{season}_{name}.csv"
        if local.exists():
            out[name] = pd.read_csv(local, low_memory=False)
            continue
        response = client.get(f"{BASE}/{season}/{path}", timeout=90)
        response.raise_for_status()
        frame = _read(response.content)
        frame.to_csv(local, index=False)
        out[name] = frame
    return out


def player_fixture_rows(season: str, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per player appearance record: season, club, fixture date, minutes, points."""
    gw, fx, teams = raw["gw"], raw["fixtures"], raw["teams"]
    names = teams.set_index("id")["name"].map(standardize_team_name).to_dict()
    fx = fx.rename(columns={"id": "fixture"})[["fixture", "team_h", "team_a", "kickoff_time"]]
    gw = gw[["element", "minutes", "total_points", "fixture", "was_home"]].copy()
    gw["was_home"] = gw["was_home"].astype(str).str.lower().isin(["true", "1"])
    m = gw.merge(fx, on="fixture", how="inner")
    m["team"] = np.where(m["was_home"], m["team_h"], m["team_a"]).astype(int)
    m["Club"] = m["team"].map(names)
    m["Date"] = pd.to_datetime(m["kickoff_time"], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
    m["Season"] = season
    m["home"] = m["team_h"].map(names)
    m["away"] = m["team_a"].map(names)
    m = m.dropna(subset=["Club", "Date"])
    m["minutes"] = pd.to_numeric(m["minutes"], errors="coerce").fillna(0)
    m["total_points"] = pd.to_numeric(m["total_points"], errors="coerce").fillna(0)
    m = m[["Season", "fixture", "Date", "Club", "home", "away", "element", "minutes", "total_points"]]
    # the archive occasionally repeats a player within a fixture: aggregate to one row per player-fixture
    keys = ["Season", "fixture", "Date", "Club", "home", "away", "element"]
    return m.groupby(keys, as_index=False).agg(minutes=("minutes", "sum"), total_points=("total_points", "sum"))


def build_player_fixture_table(seasons=SEASONS) -> pd.DataFrame:
    return pd.concat([player_fixture_rows(s, download_season(s)) for s in seasons], ignore_index=True)


def squad_features(rows: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    """Pre-match squad features per (Season, home, away) fixture, strictly from EARLIER fixtures.

    For each club-fixture we look at that club's previous ``window`` fixtures in the same season:
      core_avail : minutes-weighted share of the club's top-11 minutes-leaders who played >= 30 min in the previous match
      core_q     : minutes-weighted FPL points per 90 of those leaders over the window
      rotation   : number of 60+ minute starters in the previous match who did not start (60+) the match before
    Features are undefined (NaN) until a club has two earlier fixtures; callers must pad, not impute silently.
    """
    out = []
    for (season, club), g in rows.groupby(["Season", "Club"]):
        fixtures = g.groupby("fixture").agg(Date=("Date", "first"), home=("home", "first"), away=("away", "first")).sort_values("Date")
        by_fx = {fx: grp.set_index("element") for fx, grp in g.groupby("fixture")}
        order = list(fixtures.index)
        for i, fx in enumerate(order):
            rec = {"Season": season, "home": fixtures.at[fx, "home"], "away": fixtures.at[fx, "away"], "Club": club,
                   "avail": np.nan, "quality": np.nan, "rotation": np.nan}
            prev = order[max(0, i - window):i]
            if len(prev) >= 2:
                mins = pd.concat([by_fx[p]["minutes"].rename(p) for p in prev], axis=1).fillna(0)
                pts = pd.concat([by_fx[p]["total_points"].rename(p) for p in prev], axis=1).fillna(0)
                total = mins.sum(axis=1)
                core = total.sort_values(ascending=False).head(11)
                weights = core / core.sum()
                last = mins[prev[-1]].reindex(core.index).fillna(0)
                rec["avail"] = float((weights * (last >= 30)).sum())
                per90 = (pts.sum(axis=1).reindex(core.index) / (total.reindex(core.index) / 90.0)).replace([np.inf, -np.inf], np.nan).fillna(0)
                rec["quality"] = float((weights * per90).sum())
                starters_last = set(by_fx[prev[-1]].index[by_fx[prev[-1]]["minutes"] >= 60])
                starters_before = set(by_fx[prev[-2]].index[by_fx[prev[-2]]["minutes"] >= 60])
                rec["rotation"] = float(len(starters_last - starters_before))
            out.append(rec)
    f = pd.DataFrame(out)
    home = f[f["Club"] == f["home"]].rename(columns={"avail": "h_core_avail", "quality": "h_core_q", "rotation": "h_rot"}).drop(columns="Club")
    away = f[f["Club"] == f["away"]].rename(columns={"avail": "a_core_avail", "quality": "a_core_q", "rotation": "a_rot"}).drop(columns="Club")
    return home.merge(away, on=["Season", "home", "away"], how="inner").rename(columns={"home": "HomeTeam", "away": "AwayTeam"})
