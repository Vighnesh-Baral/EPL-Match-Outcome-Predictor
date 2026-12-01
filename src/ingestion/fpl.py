"""Parsers for the official FPL API (bootstrap-static and fixtures).

Pure functions: given a payload they return DataFrames, never touching the network.
Fields absent from a payload stay NaN -- nothing is invented.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import standardize_team_name

BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

NUMERIC_FIELDS = [
    "now_cost", "minutes", "starts", "goals_scored", "assists", "clean_sheets", "goals_conceded", "own_goals",
    "penalties_saved", "penalties_missed", "yellow_cards", "red_cards", "saves", "bonus", "bps", "influence",
    "creativity", "threat", "ict_index", "expected_goals", "expected_assists", "expected_goal_involvements",
    "expected_goals_conceded", "total_points", "event_points", "points_per_game", "form", "selected_by_percent",
    "defensive_contribution", "chance_of_playing_next_round", "chance_of_playing_this_round",
    "expected_goals_per_90", "expected_assists_per_90", "expected_goal_involvements_per_90",
    "expected_goals_conceded_per_90", "defensive_contribution_per_90", "saves_per_90", "clean_sheets_per_90",
    "goals_conceded_per_90", "starts_per_90",
]


def parse_teams(payload: dict) -> pd.DataFrame:
    if "teams" not in payload:
        raise ValueError("FPL bootstrap payload has no 'teams'.")
    rows = [{"fpl_team_id": int(t["id"]), "fpl_name": t["name"], "short_name": t.get("short_name"),
             "Squad": standardize_team_name(t["name"])} for t in payload["teams"]]
    return pd.DataFrame(rows)


def parse_players(payload: dict) -> pd.DataFrame:
    for key in ("elements", "teams"):
        if key not in payload:
            raise ValueError(f"FPL bootstrap payload has no '{key}'.")
    teams = parse_teams(payload).set_index("fpl_team_id")["Squad"].to_dict()
    rows = []
    for p in payload["elements"]:
        row = {
            "player_id": int(p["id"]), "first_name": p.get("first_name"), "second_name": p.get("second_name"),
            "web_name": p.get("web_name"),
            "player_name": " ".join(x for x in (p.get("first_name"), p.get("second_name")) if x) or p.get("web_name"),
            "Club": teams.get(p.get("team")), "fpl_team_id": p.get("team"),
            "Position": POSITIONS.get(p.get("element_type"), "UNK"), "status": p.get("status"), "news": p.get("news") or "",
            "code": p.get("code"),
        }
        for field in NUMERIC_FIELDS:
            row[field] = pd.to_numeric(p.get(field), errors="coerce") if field in p else np.nan
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame["now_cost_m"] = frame["now_cost"] / 10.0
    return frame


def parse_events(payload: dict) -> pd.DataFrame:
    events = payload.get("events") or []
    return pd.DataFrame([{"gw": e.get("id"), "deadline": e.get("deadline_time"), "finished": bool(e.get("finished")),
                          "is_current": bool(e.get("is_current")), "is_next": bool(e.get("is_next"))} for e in events])


def parse_fixtures(payload: list, team_names: dict[int, str]) -> pd.DataFrame:
    """One row per fixture.  ``Matchday`` is the FPL event (0 = unscheduled / postponed)."""
    if not isinstance(payload, list):
        raise ValueError("FPL fixtures payload must be a list.")
    rows = []
    for f in payload:
        h, a = f.get("team_h"), f.get("team_a")
        if h not in team_names or a not in team_names:
            raise ValueError(f"Fixture {f.get('id')} references an unknown team id ({h}, {a}).")
        finished = bool(f.get("finished") or f.get("finished_provisional"))
        hg, ag = f.get("team_h_score"), f.get("team_a_score")
        rows.append({
            "fixture_id": f.get("id"), "Matchday": int(f["event"]) if f.get("event") else 0,
            "Kickoff": f.get("kickoff_time"), "HomeTeam": team_names[h], "AwayTeam": team_names[a],
            "Started": bool(f.get("started")), "Finished": finished,
            "FTHG": float(hg) if finished and hg is not None else np.nan,
            "FTAG": float(ag) if finished and ag is not None else np.nan,
        })
    frame = pd.DataFrame(rows)
    frame["Kickoff"] = pd.to_datetime(frame["Kickoff"], utc=True, errors="coerce")
    return frame
