"""Fixture and matchday states, derived only from the schedule's own statuses, recorded scores and kick-off times.

Each fixture is classified once:
  completed        Status "Completed" AND both scores recorded
  awaiting_result  Status "Completed" but a score is missing (never treated as played)
  live             Status "Live" (kicked off, not finished)
  postponed        Status Postponed / Suspended / Abandoned / Cancelled
  unscheduled      no matchday (FPL event 0) or no kick-off date
  awaiting_update  Scheduled/Rescheduled but the kick-off time has already passed and the feed has not caught up
  upcoming         Scheduled or Rescheduled with a kick-off still in the future  -> the only state that is forecast

A matchday is
  completed    every fixture is a verified completed fixture
  upcoming     every fixture is open for prediction
  partial      some fixtures are open for prediction and some are not (played, live, postponed ...)
  unavailable  not completed, but nothing is currently open for prediction (e.g. all remaining games are live)

Missing or incomplete data can never close a matchday.  Read-only: it never changes prediction logic or data files.
"""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from src.season_simulator import load_schedule

COMPLETED_MESSAGE = ("This matchday has already been concluded. Please select a matchday with upcoming fixtures "
                     "to view predictions.")
LONDON = ZoneInfo("Europe/London")
POSTPONED = {"Postponed", "Suspended", "Abandoned", "Cancelled", "Canceled"}
OPEN_STATUSES = {"Scheduled", "Rescheduled"}
LABELS = {"completed": "played", "awaiting_result": "awaiting a confirmed result", "live": "live",
          "postponed": "postponed", "unscheduled": "awaiting a new date", "awaiting_update": "past kick-off, awaiting update"}


def _kickoff_utc(date, kick) -> pd.Timestamp | None:
    day = pd.to_datetime(date, errors="coerce")
    if pd.isna(day):
        return None
    hhmm = str(kick).strip() if isinstance(kick, str) and kick.strip() else "00:00"
    try:
        local = pd.Timestamp(f"{day.date().isoformat()} {hhmm}").tz_localize(LONDON)
    except (ValueError, TypeError):
        return None
    return local.tz_convert("UTC")


def classify_fixtures(schedule: pd.DataFrame | None = None, now: datetime | None = None) -> pd.DataFrame:
    s = (load_schedule() if schedule is None else schedule).copy()
    now_ts = pd.Timestamp(now or datetime.now(timezone.utc))
    now_ts = now_ts.tz_localize("UTC") if now_ts.tzinfo is None else now_ts.tz_convert("UTC")
    s["Status"] = s["Status"].fillna("Scheduled").astype(str).str.strip().str.title()
    s["Matchday"] = pd.to_numeric(s["Matchday"], errors="coerce").fillna(0).astype(int)
    for col in ("Date", "KickOff", "FTHG", "FTAG"):
        if col not in s:
            s[col] = None
    scored = pd.to_numeric(s["FTHG"], errors="coerce").notna() & pd.to_numeric(s["FTAG"], errors="coerce").notna()
    kick = [_kickoff_utc(d, k) for d, k in zip(s["Date"], s["KickOff"])]
    states = []
    for status, has_score, md, ko in zip(s["Status"], scored, s["Matchday"], kick):
        if status == "Completed":
            states.append("completed" if has_score else "awaiting_result")
        elif status == "Live":
            states.append("live")
        elif status in POSTPONED:
            states.append("postponed")
        elif md < 1 or ko is None:
            states.append("unscheduled")
        elif status in OPEN_STATUSES and ko <= now_ts:
            states.append("awaiting_update")
        elif status in OPEN_STATUSES:
            states.append("upcoming")
        else:  # an unknown status is never forecast
            states.append("awaiting_update")
    s["fixture_state"] = states
    s["rescheduled"] = s["Status"].eq("Rescheduled")
    return s


def matchday_states(schedule: pd.DataFrame | None = None, now: datetime | None = None) -> list[dict]:
    s = classify_fixtures(schedule, now)
    out = []
    for md in range(1, 39):
        g = s[s["Matchday"] == md]
        counts = g["fixture_state"].value_counts()
        total = int(len(g))
        done = int(counts.get("completed", 0))
        open_ = int(counts.get("upcoming", 0))
        if total and done == total:
            state = "completed"
        elif total and open_ == total:
            state = "upcoming"
        elif open_:
            state = "partial"
        elif total:
            state = "unavailable"
        else:
            state = "upcoming"  # no fixtures recorded yet: nothing has been played
        blocked = {k: int(counts.get(k, 0)) for k in LABELS if k != "completed" and counts.get(k, 0)}
        reason = None
        if state == "unavailable":
            reason = ("No fixtures in this matchday are open for prediction right now: "
                      + ", ".join(f"{n} {LABELS[k]}" for k, n in blocked.items()) + ".")
        dates = pd.to_datetime(g.loc[g["fixture_state"] == "upcoming", "Date"], errors="coerce").dropna()
        out.append({"matchday": md, "state": state, "fixtures": total, "completed": done, "outstanding": total - done,
                    "eligible": open_, "live": int(counts.get("live", 0)),
                    "postponed": int(counts.get("postponed", 0)),
                    "rescheduled": int(g["rescheduled"].sum()),
                    "unverified_results": int(counts.get("awaiting_result", 0)),
                    "awaiting_update": int(counts.get("awaiting_update", 0)),
                    "reason": reason,
                    "next_date": None if dates.empty else dates.min().date().isoformat()})
    return out


def eligible_fixture_keys(matchday: int, schedule: pd.DataFrame | None = None, now: datetime | None = None) -> set:
    s = classify_fixtures(schedule, now)
    g = s[(s["Matchday"] == matchday) & (s["fixture_state"] == "upcoming")]
    return set(zip(g["HomeTeam"], g["AwayTeam"]))


def excluded_fixtures(matchday: int, schedule: pd.DataFrame | None = None, now: datetime | None = None) -> list[dict]:
    s = classify_fixtures(schedule, now)
    g = s[(s["Matchday"] == matchday) & (s["fixture_state"] != "upcoming")]
    return [{"home_team": r.HomeTeam, "away_team": r.AwayTeam, "state": r.fixture_state,
             "label": LABELS.get(r.fixture_state, r.fixture_state), "date": None if pd.isna(r.Date) else str(r.Date)}
            for r in g.itertuples()]


def overview(schedule: pd.DataFrame | None = None, now: datetime | None = None) -> dict:
    states = matchday_states(schedule, now)
    s = classify_fixtures(schedule, now)
    nxt = next((m["matchday"] for m in states if m["eligible"]), None)
    return {"season": "2026/27", "matchdays": states, "next_matchday": nxt, "completed_message": COMPLETED_MESSAGE,
            "unscheduled_fixtures": int((s["Matchday"] < 1).sum())}
