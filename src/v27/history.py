"""Append-only histories created in V2.7: team-strength snapshots and the availability log.

Neither file is ever rewritten: new rows are appended, existing rows are kept, so earlier states stay
reconstructable.  Availability cannot be backfilled (the free FPL feed only exposes the current state),
so the log starts on the first refresh after V2.7 and grows prospectively.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR
from src.data_loader import load_historical_matches
from src.v27.dynamic_strength import run as dyn_run

ROOT = Path(__file__).resolve().parents[2]
HISTORY_DIR = ROOT / "Data" / "History"
STRENGTH_PATH = HISTORY_DIR / "team_strength_snapshots.csv"
AVAIL_PATH = HISTORY_DIR / "availability_log.csv"
LIVE_DIR = RAW_DATA_DIR / "2026_27"
AVAIL_COLS = ["logged_at", "player_id", "player_name", "club", "position", "status", "chance_next_round", "chance_this_round", "news", "source"]
STATUS_NAMES = {"a": "Available", "d": "Doubtful", "i": "Injured", "s": "Suspended", "u": "Unavailable", "n": "Not in squad"}


def _append(path: Path, new: pd.DataFrame, columns: list[str]) -> int:
    if new.empty:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    new[columns].to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(new)


def update_strength_snapshots(path: Path = STRENGTH_PATH, live_dir: Path = LIVE_DIR) -> int:
    """Recompute dynamic ratings over all completed matches; append only (Date, Team) rows not yet stored."""
    hist = load_historical_matches()
    cur_path = live_dir / "match_results_2026_27.csv"
    frames = [hist]
    if cur_path.exists():
        cur = pd.read_csv(cur_path, parse_dates=["Date"])[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]]
        frames.append(cur)               # current feed has no shots: shot/goalkeeping state is simply not updated
    matches = pd.concat(frames, ignore_index=True).drop_duplicates(["Date", "HomeTeam", "AwayTeam"], keep="first")
    _, snaps = dyn_run(matches, snapshots=True)
    if path.exists():
        have = pd.read_csv(path, usecols=["Date", "Team"])
        keys = set(zip(have["Date"], have["Team"]))
        snaps = snaps[[k not in keys for k in zip(snaps["Date"], snaps["Team"])]]
    return _append(path, snaps, list(snaps.columns) if not snaps.empty else [])


def update_availability_log(players_csv: Path | None = None, fetched_at: str | None = None, path: Path = AVAIL_PATH) -> int:
    players_csv = players_csv or LIVE_DIR / "fpl_players_full_2026_27.csv"
    p = pd.read_csv(players_csv)
    chance = pd.to_numeric(p.get("chance_of_playing_next_round"), errors="coerce")
    flagged = (p["status"].astype(str) != "a") | p["news"].fillna("").astype(str).str.strip().ne("") | (chance < 100)
    cur = pd.DataFrame({"player_id": p["player_id"], "player_name": p["player_name"], "club": p.get("Club"), "position": p.get("Position"),
                        "status": p["status"].astype(str), "chance_next_round": chance,
                        "chance_this_round": pd.to_numeric(p.get("chance_of_playing_this_round"), errors="coerce"),
                        "news": p["news"].fillna("").astype(str).str.strip()})
    last: dict[int, tuple] = {}
    if path.exists():
        old = pd.read_csv(path).sort_values("logged_at", kind="stable").drop_duplicates("player_id", keep="last")
        last = {int(r.player_id): (r.status, r.chance_next_round if pd.notna(r.chance_next_round) else None, str(r.news) if pd.notna(r.news) else "")
                for r in old.itertuples()}
    rows = []
    for r, flag in zip(cur.itertuples(), flagged):
        state = (r.status, r.chance_next_round if pd.notna(r.chance_next_round) else None, r.news)
        prev = last.get(int(r.player_id))
        if (flag and state != prev) or (not flag and prev is not None and prev[0] != "a"):     # also log recoveries
            rows.append(r._asdict())
    if not rows:
        return 0
    out = pd.DataFrame(rows).drop(columns="Index")
    out.insert(0, "logged_at", fetched_at or pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"))
    out["source"] = "FPL bootstrap-static (status / news / chance_of_playing)"
    return _append(path, out, AVAIL_COLS)


def availability_now(players_csv: Path | None = None) -> dict:
    """Current availability from the latest players file (no inference: FPL's own status, news and chance)."""
    p = pd.read_csv(players_csv or LIVE_DIR / "fpl_players_full_2026_27.csv")
    chance = pd.to_numeric(p["chance_of_playing_next_round"], errors="coerce")
    out = p[(p["status"].astype(str) != "a") & (p["status"].astype(str) != "u")].copy()   # 'u' = left the club/unavailable for the season
    out["chance"] = chance
    clubs = {}
    for club, g in out.groupby("Club"):
        clubs[club] = [{"player": r.player_name, "position": r.Position, "status": STATUS_NAMES.get(r.status, r.status),
                        "chance_next_round": None if pd.isna(r.chance) else int(r.chance), "news": r.news if isinstance(r.news, str) else ""}
                       for r in g.sort_values("total_points", ascending=False).itertuples()]
    return {"counts": {STATUS_NAMES.get(k, k): int(v) for k, v in p["status"].value_counts().items()}, "clubs": clubs,
            "note": "FPL's own status, news and chance_of_playing fields. These are FPL flags, not confirmed lineups: no free source provides official team sheets."}


def record_after_refresh(fetched_at: str | None = None) -> dict:
    """Called after a successful refresh; failures here must never break the refresh itself."""
    res = {}
    for name, fn in (("availability_rows", lambda: update_availability_log(fetched_at=fetched_at)),
                     ("strength_snapshot_rows", update_strength_snapshots)):
        try:
            res[name] = fn()
        except Exception as exc:  # noqa: BLE001
            res[name] = f"failed: {exc}"[:200]
    return res


if __name__ == "__main__":
    print(record_after_refresh())
