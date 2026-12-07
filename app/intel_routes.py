"""V2.7 read-only intelligence endpoints: PL Stats, PL Facts, data provenance.

Results are cached against the mtime of the input files, so a data refresh is
picked up on the next request without a restart.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, HTTPException

from src.facts.pl_facts import build as build_facts
from src.stats.pl_stats import get_pl_stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Data" / "Raw"
STATS_INPUTS = [RAW / "2026_27" / n for n in
                ("fpl_players_full_2026_27.csv", "match_results_2026_27.csv", "refresh_status.json")]
FACTS_INPUTS = [ROOT / "Data" / "Reference" / "pl_facts_curated.json", RAW / "2026_27" / "match_results_2026_27.csv"]
MANIFEST = ROOT / "Data" / "provenance" / "manifest.json"

router = APIRouter(prefix="/api", tags=["intelligence"])
_cache: dict[str, tuple[tuple, Any]] = {}


def _stamp(paths: list[Path]) -> tuple:
    return tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in paths)


def _cached(key: str, paths: list[Path], fn: Callable[[], Any]) -> Any:
    stamp = _stamp(paths)
    hit = _cache.get(key)
    if hit and hit[0] == stamp:
        return hit[1]
    value = fn()
    _cache[key] = (stamp, value)
    return value


@router.get("/pl-stats")
def pl_stats() -> dict:
    try:
        return _cached("stats", STATS_INPUTS, get_pl_stats)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"PL Stats inputs are missing: {exc.filename}") from exc
    except Exception as exc:  # keep the app up; the UI shows the message
        raise HTTPException(status_code=500, detail=f"PL Stats could not be built: {exc}") from exc


@router.get("/pl-facts")
def pl_facts() -> dict:
    try:
        return _cached("facts", FACTS_INPUTS, build_facts)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PL Facts could not be built: {exc}") from exc


@router.get("/data-provenance")
def data_provenance() -> dict:
    if not MANIFEST.exists():
        raise HTTPException(status_code=404, detail="Provenance manifest has not been generated yet.")
    return json.loads(MANIFEST.read_text())


@router.get("/availability")
def availability() -> dict:
    from src.v27.history import availability_now
    try:
        return availability_now()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Player feed is missing: {exc.filename}") from exc


def _annotate_shot_components(rows):
    """Midfield_Control and Goalkeeping only move when a match carries shot data.  Mark, per snapshot, the date
    those two values were last updated and whether they are current, so a newer Attack/Defence date never
    implies that they are."""
    rows = rows.sort_values("Date", kind="stable").copy()
    shots = rows["Matches_With_Shot_Data"].astype(float)
    updated = shots.ne(shots.shift())
    rows["Shot_Components_As_Of"] = rows["Date"].where(updated).ffill()
    rows["Shot_Components_Current"] = rows["Shot_Components_As_Of"].eq(rows["Date"])
    return rows


@router.get("/team-strength-history")
def team_strength_history(team: str) -> dict:
    """Retained dynamic-rating snapshots (state after each match day the team played)."""
    import pandas as pd
    from src.config import standardize_team_name
    from src.v27.history import STRENGTH_PATH
    if not STRENGTH_PATH.exists():
        raise HTTPException(status_code=404, detail="No strength snapshots have been generated yet.")
    df = pd.read_csv(STRENGTH_PATH)
    name = standardize_team_name(team)
    rows = df[df["Team"] == name]
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"No snapshots for {team}.")
    rows = _annotate_shot_components(rows)
    last = rows.iloc[-1]
    component_status = {
        "Attack": {"current": True, "updated_through": last["Date"]},
        "Defence": {"current": True, "updated_through": last["Date"]},
        "Midfield_Control": {"current": bool(last["Shot_Components_Current"]), "updated_through": last["Shot_Components_As_Of"]},
        "Goalkeeping": {"current": bool(last["Shot_Components_Current"]), "updated_through": last["Shot_Components_As_Of"]},
    }
    return {"team": name, "latest": last.where(last.notna(), None).to_dict(), "component_status": component_status,
            "snapshots": rows.tail(400).where(rows.tail(400).notna(), None).to_dict(orient="records"),
            "note": "Ratings are log-rate offsets from the league level (0 = average). Midfield is a shot-based control proxy. Attack/Defence update with every 2026/27 result; Midfield and Goalkeeping need shot data, which the current feed lacks, so they are NOT current: they are the 2025/26 values carried into the new season (shrunk toward average at the season start) and stay fixed until shot data is available. Each snapshot's Shot_Components_As_Of gives the date they last changed."}


@router.get("/matchday-status")
def matchday_status() -> dict:
    """Completion state of all 38 matchdays, derived from the schedule's own statuses and recorded scores."""
    from src.matchday_status import overview
    try:
        return overview()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Matchday status could not be derived: {exc}") from exc
