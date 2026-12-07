"""Orchestrates an automated data refresh.

    python -m src.ingestion.refresh                 # refresh every source
    python -m src.ingestion.refresh --skip-fpl      # OpenFootball only
    python -m src.ingestion.refresh --status        # print the status ledger

Design rules
  * FPL ``fixtures`` + ``bootstrap-static`` are primary (complete 380-fixture schedule, live scores,
    full squads).  OpenFootball is the independent cross-check and the fallback for fixture dates.
  * Standings are DERIVED from a validated, complete schedule -- never scraped or built from
    partial rows -- and a regression guard refuses to replace a more complete snapshot.
  * Nothing is published unless every check passes; a failed source keeps the last valid snapshot.
Exit code: 0 unless every source failed.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Callable

import numpy as np
import pandas as pd

from src.config import TEAMS_2026_27, standardize_team_name
from src.ingestion import fpl as fplp
from src.ingestion.http_client import FetchResult, fetch, utc_now_iso
from src.model_version import RELEASE_VERSION
from src.ingestion.store import (StorePaths, load_status, mark_source, refresh_lock, save_status, write_transaction)
from src.ingestion.validation import (build_standings, compare_results, guard_against_regression,
                                      validate_fixtures, validate_players, validate_standings)

OPENFOOTBALL_URL = "https://raw.githubusercontent.com/openfootball/england/master/2026-27/1-premierleague.txt"
SEASON = "2026-27"


def _london(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert("Europe/London")


def schedule_frame(fx: pd.DataFrame, source: str) -> pd.DataFrame:
    """Canonical schedule file consumed by the app (one row per fixture, all 380)."""
    s = fx.copy()
    local = _london(s["Kickoff"])
    s["Date"] = local.dt.strftime("%Y-%m-%d")
    s["KickOff"] = local.dt.strftime("%H:%M")
    s["Status"] = np.where(s["Finished"], "Completed", np.where(s["Started"], "Live", "Scheduled"))
    s = s.sort_values(["Matchday", "Kickoff", "HomeTeam"], kind="stable")
    s["Fixture"] = s.groupby("Matchday").cumcount() + 1
    s["Source"] = source
    return s[["Matchday", "Fixture", "HomeTeam", "AwayTeam", "Status", "Date", "KickOff", "FTHG", "FTAG", "Source", "fixture_id"]] \
        .reset_index(drop=True)


def results_frame(fx: pd.DataFrame) -> pd.DataFrame:
    done = fx[fx["Finished"]].sort_values(["Kickoff", "HomeTeam"], kind="stable").copy()
    done["Date"] = _london(done["Kickoff"]).dt.strftime("%Y-%m-%d")
    done["FTR"] = np.where(done["FTHG"] > done["FTAG"], "H", np.where(done["FTHG"] < done["FTAG"], "A", "D"))
    return done[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]].astype({"FTHG": int, "FTAG": int}).reset_index(drop=True)


def standings_with_legacy_columns(table: pd.DataFrame, players: pd.DataFrame | None) -> pd.DataFrame:
    out = table.copy()
    out["Attendance"] = np.nan          # not available from the free sources; left blank, never invented
    out["Notes"] = ""
    scorer, keeper = [], []
    for club in out["Squad"]:
        if players is not None and "goals_scored" in players:
            p = players[players["Club"] == club]
            top = p["goals_scored"].max()
            if pd.notna(top) and top > 0:
                names = p[p["goals_scored"] == top]["player_name"].tolist()
                scorer.append(f"{' '.join(names)} - {int(top)}")
            else:
                scorer.append("")
            g = p[p["Position"] == "GK"].sort_values("minutes", ascending=False)
            keeper.append(str(g.iloc[0]["player_name"]) if len(g) else "")
        else:
            scorer.append("")
            keeper.append("")
    out["Top Team Scorer"], out["Goalkeeper"] = scorer, keeper
    return out[["Rk", "Squad", "MP", "W", "D", "L", "GF", "GA", "GD", "Pts", "Pts/MP", "Last 5",
                "Attendance", "Top Team Scorer", "Goalkeeper", "Notes"]]


def legacy_player_files(players: pd.DataFrame, fetched_at: str) -> dict[str, pd.DataFrame]:
    pos = {"GK": "GKP", "DEF": "DEF", "MID": "MID", "FWD": "FWD"}
    meta = pd.DataFrame({"id": players["player_id"], "name": players["player_name"], "now_cost": players["now_cost"],
                         "position": players["Position"].map(pos), "team": players["Club"],
                         "news_added": "", "expected_goals_conceded": players["expected_goals_conceded"]})
    stats = pd.DataFrame({"player_id": players["player_id"], "first_name": players["first_name"],
                          "second_name": players["second_name"], "player_name": players["player_name"],
                          "club_name": players["Club"], "position_name": players["Position"], "extracted_at": fetched_at,
                          "total_points": players["total_points"], "event_points": players["event_points"].fillna(0),
                          "now_cost": players["now_cost_m"]})
    return {"fpl_players-selected-columns.csv": meta, "fpl_player_statistics-selected-columns.csv": stats}


def openfootball_to_fixtures(of: pd.DataFrame) -> pd.DataFrame:
    """Map the OpenFootball frame to the common fixture schema (kick-off kept as UK-local text)."""
    return pd.DataFrame({
        "fixture_id": np.arange(1, len(of) + 1), "Matchday": of["Matchday"].astype(int),
        "Kickoff": pd.to_datetime(of["Date"].dt.strftime("%Y-%m-%d") + " " + of["KickOff"].fillna("12:00"), errors="coerce")
                     .dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC"),
        "HomeTeam": of["HomeTeam"], "AwayTeam": of["AwayTeam"], "Started": of["Played"], "Finished": of["Played"],
        "FTHG": of["FTHG"], "FTAG": of["FTAG"]})


PRIMARY_SOURCE = "fpl"
FALLBACK_SOURCE = "openfootball_fallback"


def apply_openfootball_fallback(current: pd.DataFrame, of_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Merge OpenFootball dates into the live schedule while the primary FPL feed is unavailable.

    Rules (the last-known-good primary data always wins):
      * a row whose ``Source`` is the primary FPL feed is never modified -- not its date, kick-off or matchday,
        including FPL-unscheduled rows (matchday 0 / no date), which may be postponed fixtures;
      * a disagreement between such a row and OpenFootball is recorded as a source conflict, not applied;
      * only open rows that do not come from the primary feed (e.g. an earlier fallback or a bootstrap schedule)
        take OpenFootball's date, and are tagged ``openfootball_fallback`` so provenance stays accurate;
      * completed rows are never changed.
    Returns the merged schedule (same columns and row order) and a summary dict.
    """
    cur = current.copy()
    if "Source" not in cur:
        cur["Source"] = ""
    of = of_raw[["HomeTeam", "AwayTeam", "Date", "KickOff"]].copy()
    of["_d"] = pd.to_datetime(of["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    of["_k"] = of["KickOff"].where(of["KickOff"].notna(), None)
    of = of.drop_duplicates(["HomeTeam", "AwayTeam"]).set_index(["HomeTeam", "AwayTeam"])
    conflicts, filled = [], []
    for idx, row in cur.iterrows():
        key = (row["HomeTeam"], row["AwayTeam"])
        if key not in of.index or str(row.get("Status")) == "Completed":
            continue
        of_date, of_kick = of.at[key, "_d"], of.at[key, "_k"]
        if not isinstance(of_date, str):
            continue
        cur_date = row.get("Date") if isinstance(row.get("Date"), str) else None
        cur_kick = row.get("KickOff") if isinstance(row.get("KickOff"), str) else None
        differs = cur_date != of_date or (of_kick is not None and cur_kick != of_kick)
        if str(row.get("Source")).strip().lower() == PRIMARY_SOURCE:
            if differs:
                conflicts.append({"home_team": key[0], "away_team": key[1], "matchday": int(row["Matchday"]),
                                  "kept": {"source": PRIMARY_SOURCE, "date": cur_date, "kickoff": cur_kick},
                                  "rejected": {"source": "openfootball", "date": of_date, "kickoff": of_kick}})
            continue
        if differs:
            cur.at[idx, "Date"] = of_date
            if of_kick is not None:
                cur.at[idx, "KickOff"] = of_kick
            cur.at[idx, "Source"] = FALLBACK_SOURCE
            filled.append({"home_team": key[0], "away_team": key[1], "date": of_date, "kickoff": of_kick})
    summary = {"state": "stale", "primary_source": PRIMARY_SOURCE, "fallback_source": "openfootball",
               "filled": filled, "conflicts": conflicts,
               "note": "Primary FPL feed unavailable; last-known-good FPL kick-offs retained, fallback dates applied only "
                       "to rows that never came from FPL."}
    return cur[current.columns.tolist() if "Source" in current else cur.columns.tolist()], summary


def _is_live_store(paths: StorePaths) -> bool:
    from src.config import RAW_CURRENT_DIR
    try:
        return paths.live_dir.resolve() == RAW_CURRENT_DIR.resolve()
    except OSError:
        return False


def _existing_standings(paths: StorePaths) -> pd.DataFrame | None:
    path = paths.live_dir / "current_standings_2026_27.csv"
    if not path.exists():
        return None
    t = pd.read_csv(path, encoding="utf-8-sig")
    t["Squad"] = t["Squad"].map(standardize_team_name)
    return t


def run_refresh(*, use_fpl: bool = True, use_openfootball: bool = True, fetcher: Callable[..., FetchResult] = fetch,
                paths: StorePaths | None = None, verify: Callable[[], None] | None = None) -> dict:
    paths = paths or StorePaths()
    with refresh_lock(paths, blocking=False):
        status = load_status(paths)
        attempted = utc_now_iso()
        status["last_attempt_at"], status["messages"] = attempted, []
        # A source not refreshed in this run must not keep claiming "ok": it is retained data.
        if status["sources"]["standings"].get("status") in ("ok", "failed"):
            status["sources"]["standings"]["status"] = "retained"
        files: dict[str, pd.DataFrame | str] = {}
        fpl_fx = players = of_fx = of_raw = None

        # ---------------- OpenFootball (independent cross-check / fallback dates)
        if use_openfootball:
            try:
                from src.data_sources.openfootball import OPENFOOTBALL_DIR, parse_openfootball_text
                res = fetcher(OPENFOOTBALL_URL, kind="text")
                of_raw = parse_openfootball_text(res.payload, season=SEASON)
                of_fx = openfootball_to_fixtures(of_raw)
                rep = validate_fixtures(of_fx)
                played = of_raw[of_raw["Played"]]
                through = str(played["Date"].max().date()) if len(played) else None
                if not rep.ok:
                    raise ValueError("; ".join(rep.errors))
                of_dir = OPENFOOTBALL_DIR if _is_live_store(paths) else paths.live_dir.parent / "openfootball"
                of_dir.mkdir(parents=True, exist_ok=True)
                tmp = of_dir / f"{SEASON}.txt.tmp"
                tmp.write_text(res.payload, encoding="utf-8")
                tmp.replace(of_dir / f"{SEASON}.txt")        # cached only after validation; never outside this store
                mark_source(status, "openfootball", True, fetched_at=res.fetched_at, url=res.url, records=int(len(of_raw)),
                            source_data_through=through, source_updated_at=res.http_last_modified,
                            note=f"{len(played)} results published; schedule complete")
            except Exception as exc:
                of_fx = of_raw = None
                mark_source(status, "openfootball", False, error=str(exc)[:300], attempted_at=attempted)

        # ---------------- FPL (primary)
        fpl_ok = False
        if use_fpl:
            try:
                boot = fetcher(fplp.BOOTSTRAP_URL)
                fixr = fetcher(fplp.FIXTURES_URL)
                teams = fplp.parse_teams(boot.payload)
                team_names = teams.set_index("fpl_team_id")["Squad"].to_dict()
                fpl_fx = fplp.parse_fixtures(fixr.payload, team_names)
                fx_rep = validate_fixtures(fpl_fx)
                players = fplp.parse_players(boot.payload)
                pl_rep = validate_players(players)
                finished_ko = fpl_fx.loc[fpl_fx["Finished"], "Kickoff"]
                through = str(_london(finished_ko).max().date()) if len(finished_ko) else None
                if fx_rep.ok:
                    mark_source(status, "fpl_fixtures", True, fetched_at=fixr.fetched_at, url=fixr.url, records=int(len(fpl_fx)),
                                source_data_through=through, source_updated_at=fixr.http_last_modified,
                                note=f"{fx_rep.info['finished']} finished of {fx_rep.info['fixtures']}")
                else:
                    mark_source(status, "fpl_fixtures", False, error="; ".join(fx_rep.errors)[:300], attempted_at=attempted)
                    fpl_fx = None
                if pl_rep.ok:
                    mark_source(status, "fpl_players", True, fetched_at=boot.fetched_at, url=boot.url,
                                records=int(len(players)), source_updated_at=boot.http_last_modified,
                                source_data_through=None, note="Squads, positions, season totals")
                else:
                    mark_source(status, "fpl_players", False, error="; ".join(pl_rep.errors)[:300], attempted_at=attempted)
                    players = None
                for w in fx_rep.warnings + pl_rep.warnings:
                    status["messages"].append(w)
                fpl_ok = fpl_fx is not None
            except Exception as exc:
                fpl_fx = players = None
                msg = str(exc)[:300]
                mark_source(status, "fpl_fixtures", False, error=msg, attempted_at=attempted)
                mark_source(status, "fpl_players", False, error=msg, attempted_at=attempted)

        # ---------------- cross-source check (never blocks on a single disagreement)
        if fpl_fx is not None and of_raw is not None:
            cmp_rep = compare_results(fpl_fx, of_raw)
            status["messages"].append(f"Cross-check vs OpenFootball: {cmp_rep.info.get('compared', 0)} results compared, "
                                      f"{cmp_rep.info.get('conflicts', 0)} conflicts.")
            if not cmp_rep.ok:
                status["messages"].append("Cross-check failed: " + "; ".join(cmp_rep.errors))
                mark_source(status, "fpl_fixtures", False, error="; ".join(cmp_rep.errors)[:300], attempted_at=attempted)
                fpl_fx, fpl_ok = None, False

        # ---------------- standings + files
        previous = _existing_standings(paths)
        if fpl_fx is not None:
            table = build_standings(fpl_fx)
            rep = validate_standings(table)
            guard = guard_against_regression(table, previous)
            if rep.ok and guard.ok:
                status.pop("schedule_fallback", None)
                files["schedule_2026_27.csv"] = schedule_frame(fpl_fx, "fpl")
                files["match_results_2026_27.csv"] = results_frame(fpl_fx)
                files["current_standings_2026_27.csv"] = standings_with_legacy_columns(table, players)
                md = int(table["MP"].min())
                files["snapshot_metadata.json"] = json.dumps({
                    "version": RELEASE_VERSION, "standings_through_matchday": md, "fixture_schedule_source": "FPL API fixtures",
                    "completed_matches": int(table["MP"].sum() // 2), "refreshed_at": attempted}, indent=2)
                mark_source(status, "standings", True, fetched_at=attempted, source_data_through=status["sources"]["fpl_fixtures"].get("source_data_through"),
                            records=20, note=f"Derived from {int(table['MP'].sum() // 2)} finished fixtures; matchday {md} complete")
                if players is not None:
                    files["fpl_players_full_2026_27.csv"] = players
                    files.update(legacy_player_files(players, status["sources"]["fpl_players"]["fetched_at"]))
            else:
                err = "; ".join(rep.errors + guard.errors)
                mark_source(status, "standings", False, error=err[:300], attempted_at=attempted)
                status["messages"].append("Standings not replaced: " + err)
        elif of_fx is not None and previous is not None:
            # OpenFootball alone cannot replace complete standings or primary FPL kick-offs.
            sched_path = paths.live_dir / "schedule_2026_27.csv"
            if sched_path.exists():
                merged, fallback = apply_openfootball_fallback(pd.read_csv(sched_path), of_raw)
                if fallback["filled"]:
                    files["schedule_2026_27.csv"] = merged
                status["schedule_fallback"] = {**fallback, "checked_at": attempted,
                                               "primary_last_success_at": status["sources"]["fpl_fixtures"].get("last_success_at")}
                if fallback["conflicts"]:
                    status["messages"].append(
                        f"FPL unavailable: kept the last-known-good FPL kick-off for {len(fallback['conflicts'])} fixture(s) "
                        "where OpenFootball disagrees (see schedule_fallback.conflicts).")
                status["messages"].append("Fixture schedule is stale: the primary FPL source was not refreshed this run.")
            status["sources"]["standings"].update(
                status="retained", error=None,
                note="No complete primary source this run; the last valid snapshot was retained unchanged.")

        committed = []
        if files:
            try:
                committed = write_transaction(files, paths, verify)
            except Exception as exc:
                for name in ("fpl_fixtures", "fpl_players", "standings"):
                    if status["sources"][name].get("status") == "ok":
                        mark_source(status, name, False, error=f"Publish failed and was rolled back: {exc}"[:300], attempted_at=attempted)
                status["messages"].append(f"Publish rolled back: {exc}")
                committed = []

        attempted_sources = [n for n, used in (("fpl_fixtures", use_fpl), ("fpl_players", use_fpl), ("openfootball", use_openfootball)) if used]
        fetch_states = [status["sources"][n]["status"] for n in attempted_sources]
        if fpl_ok and committed and "failed" not in fetch_states and status["sources"]["standings"]["status"] == "ok":
            status["overall"], status["last_success_at"] = "ok", attempted
        elif fetch_states and all(x == "failed" for x in fetch_states):
            status["overall"] = "failed"
        else:
            status["overall"] = "degraded"
            if committed:
                status["last_success_at"] = attempted
        status["committed_files"] = committed
        save_status(status, paths)
        if committed:                       # V2.7: append-only availability log + strength snapshots; never allowed to break a refresh
            try:
                from pathlib import Path as _P
                from src.v27.history import LIVE_DIR, record_after_refresh
                if _P(paths.live_dir).resolve() == _P(LIVE_DIR).resolve():
                    record_after_refresh(attempted)
            except Exception:  # noqa: BLE001
                pass
        return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-fpl", action="store_true")
    parser.add_argument("--skip-openfootball", action="store_true")
    parser.add_argument("--status", action="store_true", help="print the current status ledger and exit")
    args = parser.parse_args(argv)
    if args.status:
        print(json.dumps(load_status(), indent=2))
        return 0
    from src.ingestion.verify import verify_live_files
    status = run_refresh(use_fpl=not args.skip_fpl, use_openfootball=not args.skip_openfootball, verify=verify_live_files)
    print(json.dumps({k: status[k] for k in ("overall", "last_attempt_at", "last_success_at", "messages", "committed_files")}, indent=2))
    for name, s in status["sources"].items():
        print(f"  {name:13s} {s['status']:15s} fetched={s['fetched_at']} through={s['source_data_through']} {('ERR: ' + s['error']) if s['error'] else ''}")
    return 1 if status["overall"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
