"""Refresh current Premier League results, fixtures and FPL player metrics.

Only public, no-key endpoints are used. Refreshes are idempotent, validate before
replacing files, and keep the last known-good snapshot when a provider is unavailable.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import RAW_CURRENT_DIR, RAW_DATA_DIR, standardize_team_name
from src.data_sources.openfootball import RAW_URL, parse_openfootball_text
from src.data_sources.fpl import BOOTSTRAP_URL, FIXTURES_URL
from src.season import current_season_label, season_directory_name

USER_AGENT = "PitchIQ/3.0.1 (open-data research project)"


def _request_text(url: str, timeout: int = 30) -> str:
    import requests
    response = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    return response.text


def _request_json(url: str, timeout: int = 30) -> dict:
    import requests
    response = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    return response.json()


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def refresh_openfootball(season: str, text: str | None = None) -> tuple[Path, Path]:
    content = text if text is not None else _request_text(RAW_URL.format(season=season))
    fixtures = parse_openfootball_text(content, season=season)
    # Preserve verified repository match-log results if the public feed is behind.
    # This step deliberately depends only on pandas; the scheduled refresh does not
    # need to install or train the ML stack.
    from src.data_loader import load_current_season_results
    repo_log = load_current_season_results() if season == current_season_label() else pd.DataFrame()
    fixture_index = {(row.HomeTeam, row.AwayTeam): idx for idx, row in fixtures.iterrows()}
    for match in repo_log.itertuples(index=False):
        idx = fixture_index.get((match.HomeTeam, match.AwayTeam))
        if idx is None:
            raise ValueError(f"Result has no matching scheduled fixture: {match.HomeTeam} vs {match.AwayTeam}.")
        current_scores = fixtures.loc[idx, ["FTHG", "FTAG"]]
        if current_scores.notna().all() and (
            float(current_scores["FTHG"]) != float(match.FTHG)
            or float(current_scores["FTAG"]) != float(match.FTAG)
        ):
            raise ValueError(f"Conflicting result for {match.HomeTeam} vs {match.AwayTeam}; retaining last verified snapshot.")
        fixtures.loc[idx, "FTHG"] = float(match.FTHG)
        fixtures.loc[idx, "FTAG"] = float(match.FTAG)
        fixtures.loc[idx, "FTR"] = "H" if match.FTHG > match.FTAG else "A" if match.FTHG < match.FTAG else "D"
        fixtures.loc[idx, "Played"] = True
    if len(fixtures) != 380:
        raise ValueError(f"Expected 380 Premier League fixtures for {season}; received {len(fixtures)}.")
    if fixtures[["HomeTeam", "AwayTeam"]].duplicated().any():
        raise ValueError("OpenFootball contains duplicate home/away pairings.")
    teams = set(fixtures["HomeTeam"]) | set(fixtures["AwayTeam"])
    if len(teams) != 20:
        raise ValueError(f"Expected 20 unique clubs, found {len(teams)}.")
    season_dir = RAW_DATA_DIR / "openfootball"
    season_dir.mkdir(parents=True, exist_ok=True)
    raw_path = season_dir / f"{season}.txt"
    tmp = raw_path.with_suffix(".txt.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(raw_path)

    current_dir = RAW_CURRENT_DIR if season_directory_name(season) == "2026_27" else RAW_DATA_DIR / season_directory_name(season)
    current_dir.mkdir(parents=True, exist_ok=True)
    # OpenFootball is retained as an independent cross-check, not the canonical
    # league table feed. Its partial current-season result coverage must not
    # overwrite the trusted standings snapshot.
    fixtures_path = current_dir / "fixtures_openfootball.csv"
    results_path = current_dir / "match_results_openfootball.csv"
    _atomic_csv(fixtures, fixtures_path)
    played = fixtures[fixtures["Played"]].copy()
    _atomic_csv(played[["Season", "Matchday", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]],
                results_path)
    return fixtures_path, results_path


def refresh_fpl(payload: dict | None = None, season: str | None = None) -> Path:
    data = payload if payload is not None else _request_json(BOOTSTRAP_URL)
    if not isinstance(data, dict) or not isinstance(data.get("elements"), list) or not isinstance(data.get("teams"), list):
        raise ValueError("FPL bootstrap payload does not have the expected teams/elements arrays.")
    teams = {int(row["id"]): row["name"] for row in data["teams"]}
    rows = []
    for player in data["elements"]:
        team = teams.get(int(player.get("team", 0)))
        if not team:
            continue
        row = {
            "id": int(player["id"]), "player_name": player.get("web_name") or player.get("second_name"),
            "team_name": team, "position_group": {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}.get(player.get("element_type"), "UNK"),
            "minutes": player.get("minutes", 0), "total_points": player.get("total_points", 0),
            "event_points": player.get("event_points", 0), "now_cost": player.get("now_cost", 0),
            "goals_scored": player.get("goals_scored", 0), "assists": player.get("assists", 0),
            "clean_sheets": player.get("clean_sheets", 0), "saves": player.get("saves", 0),
            "bonus": player.get("bonus", 0), "expected_goals": player.get("expected_goals"),
            "expected_assists": player.get("expected_assists"),
            "expected_goal_involvements": player.get("expected_goal_involvements"),
            "expected_goals_conceded": player.get("expected_goals_conceded"),
            "ict_index": player.get("ict_index"), "influence": player.get("influence"),
            "creativity": player.get("creativity"), "threat": player.get("threat"),
            "status": player.get("status"), "chance_of_playing_next_round": player.get("chance_of_playing_next_round"),
            "extracted_at": datetime.now(timezone.utc).isoformat(),
        }
        rows.append(row)
    frame = pd.DataFrame(rows)
    if len(frame) < 300 or frame["id"].duplicated().any():
        raise ValueError(f"FPL roster failed validation: {len(frame)} players.")
    if frame[["id", "team_name", "position_group"]].isna().any().any():
        raise ValueError("FPL roster contains missing identity fields.")
    label = season or current_season_label()
    directory = RAW_DATA_DIR / season_directory_name(label)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "fpl_live_players.csv"
    _atomic_csv(frame, path)
    return path



def refresh_fpl_fixtures(
    payload: list[dict] | None = None,
    team_rows: list[dict] | None = None,
    season: str | None = None,
    fallback_schedule: pd.DataFrame | None = None,
) -> tuple[Path, Path, Path]:
    """Refresh the canonical full-season fixture/results/standings from FPL.

    The FPL public fixtures endpoint supplies all 380 scheduled fixtures and
    completed scores. Team-level W/D/L/points are cross-checked against the
    bootstrap-static teams array before any canonical file is replaced.
    """
    label = season or current_season_label()
    fixtures_data = payload if payload is not None else _request_json(FIXTURES_URL)
    if not isinstance(fixtures_data, list) or len(fixtures_data) != 380:
        raise ValueError(f"FPL fixtures must contain 380 records; received {len(fixtures_data) if isinstance(fixtures_data, list) else 'invalid payload'}.")
    if not isinstance(team_rows, list) or len(team_rows) != 20:
        raise ValueError("FPL bootstrap teams must contain exactly 20 clubs.")

    team_map = {int(team["id"]): standardize_team_name(str(team["name"])) for team in team_rows}
    if len(team_map) != 20:
        raise ValueError("FPL team IDs must be unique.")
    schedule_rounds: dict[tuple[str, str], int] = {}
    schedule_dates: dict[tuple[str, str], pd.Timestamp] = {}
    if fallback_schedule is not None and len(fallback_schedule):
        for row in fallback_schedule.itertuples(index=False):
            key = (standardize_team_name(str(row.HomeTeam)), standardize_team_name(str(row.AwayTeam)))
            if pd.notna(getattr(row, "Matchday", None)):
                schedule_rounds[key] = int(row.Matchday)
            schedule_dates[key] = pd.to_datetime(getattr(row, "Date", pd.NaT), errors="coerce")

    rows = []
    fixture_ids = set()
    for fixture in fixtures_data:
        fixture_id = int(fixture["id"])
        if fixture_id in fixture_ids:
            raise ValueError(f"FPL fixtures contains duplicate fixture ID {fixture_id}.")
        fixture_ids.add(fixture_id)
        home = team_map.get(int(fixture.get("team_h", -1)))
        away = team_map.get(int(fixture.get("team_a", -1)))
        if not home or not away or home == away:
            raise ValueError(f"FPL fixture {fixture_id} has invalid club IDs.")
        event = fixture.get("event")
        if event is None:
            event = schedule_rounds.get((home, away))
        if event is None:
            raise ValueError(f"FPL fixture {fixture_id} has no assigned matchday.")
        kickoff = pd.to_datetime(fixture.get("kickoff_time"), errors="coerce", utc=True)
        fallback_date = schedule_dates.get((home, away), pd.NaT)
        if pd.isna(kickoff) and pd.notna(fallback_date):
            kickoff = pd.Timestamp(fallback_date).tz_localize("UTC") if pd.Timestamp(fallback_date).tzinfo is None else pd.Timestamp(fallback_date).tz_convert("UTC")
        finished = bool(fixture.get("finished", False))
        finished_provisional = bool(fixture.get("finished_provisional", False))
        home_score = pd.to_numeric(fixture.get("team_h_score"), errors="coerce")
        away_score = pd.to_numeric(fixture.get("team_a_score"), errors="coerce")
        played = (finished or finished_provisional) and pd.notna(home_score) and pd.notna(away_score)
        if (finished or finished_provisional) and (not played or pd.isna(kickoff)):
            raise ValueError(f"FPL fixture {fixture_id} is marked finished but lacks a final score or kickoff date.")
        result = None
        if played:
            result = "H" if home_score > away_score else "A" if home_score < away_score else "D"
        rows.append({
            "Season": label,
            "Matchday": int(event),
            "Fixture": fixture_id,
            "Date": kickoff.tz_convert(None) if pd.notna(kickoff) else pd.NaT,
            "HomeTeam": home,
            "AwayTeam": away,
            "FTHG": float(home_score) if played else pd.NA,
            "FTAG": float(away_score) if played else pd.NA,
            "FTR": result,
            "Played": bool(played),
            "Status": "Completed" if finished else "Completed (provisional)" if finished_provisional else "Live" if bool(fixture.get("started", False)) else "Scheduled",
            "Source": "FPL public fixtures endpoint",
        })

    frame = pd.DataFrame(rows).sort_values(["Matchday", "Date", "Fixture"]).reset_index(drop=True)
    if frame.duplicated(["HomeTeam", "AwayTeam"]).any():
        raise ValueError("FPL schedule contains duplicate home/away pairings.")
    clubs = set(frame["HomeTeam"]) | set(frame["AwayTeam"])
    if clubs != set(team_map.values()) or len(clubs) != 20:
        raise ValueError("FPL fixtures do not cover the same 20 clubs as bootstrap-static.")
    home_counts = frame["HomeTeam"].value_counts().reindex(sorted(clubs), fill_value=0)
    away_counts = frame["AwayTeam"].value_counts().reindex(sorted(clubs), fill_value=0)
    if not (home_counts == 19).all() or not (away_counts == 19).all():
        raise ValueError("FPL fixtures failed the 19-home / 19-away club integrity check.")

    played = frame[frame["Played"]].copy()

    # Cross-check every overlapping completed score from the independent
    # OpenFootball snapshot. This is supplementary; FPL fixtures remain canonical.
    openfootball_scores = {}
    if fallback_schedule is not None and len(fallback_schedule):
        for old in fallback_schedule.itertuples(index=False):
            played_flag = str(getattr(old, "Played", False)).strip().lower() in {"true", "1", "yes"}
            if played_flag:
                key = (standardize_team_name(str(old.HomeTeam)), standardize_team_name(str(old.AwayTeam)))
                openfootball_scores[key] = (int(old.FTHG), int(old.FTAG))
    score_crosschecks = 0
    for match in played.itertuples(index=False):
        key = (match.HomeTeam, match.AwayTeam)
        if key in openfootball_scores:
            if (int(match.FTHG), int(match.FTAG)) != openfootball_scores[key]:
                raise ValueError(f"FPL/OpenFootball score disagreement for {match.HomeTeam} vs {match.AwayTeam}.")
            score_crosschecks += 1

    table_rows = []
    for team in sorted(clubs):
        home = played[played["HomeTeam"] == team].sort_values(["Date", "Fixture"])
        away = played[played["AwayTeam"] == team].sort_values(["Date", "Fixture"])
        appearances = []
        for match in home.itertuples(index=False):
            appearances.append((match.Date, int(match.Fixture), "W" if match.FTHG > match.FTAG else "L" if match.FTHG < match.FTAG else "D"))
        for match in away.itertuples(index=False):
            appearances.append((match.Date, int(match.Fixture), "W" if match.FTAG > match.FTHG else "L" if match.FTAG < match.FTHG else "D"))
        appearances.sort(key=lambda item: (item[0], item[1]))
        outcomes = [item[2] for item in appearances]
        mp = len(outcomes)
        wins, draws, losses = outcomes.count("W"), outcomes.count("D"), outcomes.count("L")
        gf = int(home["FTHG"].sum() + away["FTAG"].sum())
        ga = int(home["FTAG"].sum() + away["FTHG"].sum())
        points = 3 * wins + draws
        table_rows.append({
            "Squad": team, "MP": mp, "W": wins, "D": draws, "L": losses,
            "GF": gf, "GA": ga, "GD": gf - ga, "Pts": points,
            "Pts/MP": points / mp if mp else 0.0,
            "Last 5": " ".join(outcomes[-5:]),
        })

    table = pd.DataFrame(table_rows)
    # Cross-check computed fixture totals against the FPL team standings summary.
    summaries = {standardize_team_name(str(row["name"])): row for row in team_rows}
    summary_fields = ("played", "win", "draw", "loss", "points")
    summary_available = all(
        all(row.get(field) is not None and pd.notna(row.get(field)) for field in summary_fields)
        and int(row.get("played", 0) or 0) > 0
        for row in team_rows
    )
    for row in table.itertuples(index=False):
        source = summaries.get(row.Squad, {})
        expected = {
            "MP": source.get("played"), "W": source.get("win"),
            "D": source.get("draw"), "L": source.get("loss"),
            "Pts": source.get("points"),
        }
        if summary_available:
            for column, value in expected.items():
                if value is not None and pd.notna(value) and int(value) != int(getattr(row, column)):
                    raise ValueError(
                        f"FPL fixture/standings mismatch for {row.Squad}: {column} "
                        f"fixtures={getattr(row, column)} bootstrap={int(value)}."
                    )
    if (table["MP"].isna().any()
            or not (table["W"] + table["D"] + table["L"]).equals(table["MP"])):
        raise ValueError("Derived standings failed W/D/L consistency checks.")

    # Derive rank from the same completed scorelines rather than trusting a
    # possibly stale/empty team summary ranking field.
    table = table.sort_values(
        ["Pts", "GD", "GF", "Squad"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    table["Rk"] = range(1, len(table) + 1)
    # Never replace a fuller trusted standings snapshot with a partial
    # result feed, even when the provider returned all 380 scheduled fixtures.
    baseline_dir = RAW_CURRENT_DIR if label == "2026-27" else RAW_DATA_DIR / season_directory_name(label)
    baseline_path = baseline_dir / f"current_standings_{label.replace('-', '_')}.csv"
    if label == "2026-27":
        baseline_path = RAW_CURRENT_DIR / "current_standings_2026_27.csv"
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
        if not {"Squad", "MP"}.issubset(baseline.columns):
            raise ValueError("Existing trusted standings snapshot lacks Squad/MP columns.")
        baseline["Squad"] = baseline["Squad"].map(standardize_team_name)
        baseline["MP"] = pd.to_numeric(baseline["MP"], errors="coerce")
        if baseline["Squad"].duplicated().any() or baseline["MP"].isna().any():
            raise ValueError("Existing trusted standings snapshot has invalid club/match counts.")
        previous_mp = baseline.set_index("Squad")["MP"]
        current_mp = table.set_index("Squad")["MP"]
        missing_clubs = set(previous_mp.index) - set(current_mp.index)
        behind = [
            (club, int(current_mp.get(club, -1)), int(matches))
            for club, matches in previous_mp.items()
            if club not in current_mp.index or int(current_mp.loc[club]) < int(matches)
        ]
        if missing_clubs or behind:
            raise ValueError(
                "FPL fixture results are less complete than the last trusted standings "
                f"snapshot (club, new MP, trusted MP): {behind[:5]}."
            )

    table["Last_Updated"] = datetime.now(timezone.utc).isoformat()

    directory = RAW_DATA_DIR / season_directory_name(label)
    directory.mkdir(parents=True, exist_ok=True)
    fixture_path = directory / "fixtures.csv"
    results_path = directory / "match_results.csv"
    standings_path = directory / f"current_standings_{label.replace('-', '_')}.csv"
    if label == "2026-27":
        standings_path = RAW_CURRENT_DIR / "current_standings_2026_27.csv"
    # Files are only replaced after all schedule and standings checks have passed.
    _atomic_csv(frame, fixture_path)
    _atomic_csv(
        played[["Season", "Matchday", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "Source"]],
        results_path,
    )
    _atomic_csv(table, standings_path)
    return fixture_path, results_path, standings_path, score_crosschecks, summary_available


def run_refresh(season: str | None = None) -> dict:
    label = season or current_season_label()
    result = {"season": label, "started_at": datetime.now(timezone.utc).isoformat(), "sources": {}}
    fallback_schedule = None
    openfootball_fixture_path = None
    try:
        openfootball_fixture_path, openfootball_results_path = refresh_openfootball(label)
        fallback_schedule = pd.read_csv(openfootball_fixture_path)
        result["sources"]["openfootball_crosscheck"] = {
            "status": "ok",
            "fixtures": int(len(fallback_schedule)),
            "played": int(len(pd.read_csv(openfootball_results_path))),
            "canonical": False,
        }
    except Exception as exc:
        result["sources"]["openfootball_crosscheck"] = {"status": "error", "error": str(exc)}

    bootstrap = None
    try:
        bootstrap = _request_json(BOOTSTRAP_URL)
        player_path = refresh_fpl(bootstrap, season=label)
        result["sources"]["fpl_players"] = {
            "status": "ok", "players_path": str(player_path),
            "players": int(len(pd.read_csv(player_path))),
        }
    except Exception as exc:
        result["sources"]["fpl_players"] = {"status": "error", "error": str(exc)}

    try:
        if bootstrap is None:
            raise RuntimeError("FPL bootstrap is unavailable; cannot map fixture team IDs.")
        fixtures_payload = _request_json(FIXTURES_URL)
        fixture_path, results_path, standings_path, score_crosschecks, summary_verified = refresh_fpl_fixtures(
            fixtures_payload, bootstrap["teams"], season=label,
            fallback_schedule=fallback_schedule,
        )
        result["sources"]["fpl_fixtures_and_standings"] = {
            "status": "ok",
            "fixtures_path": str(fixture_path),
            "results_path": str(results_path),
            "standings_path": str(standings_path),
            "fixtures": int(len(pd.read_csv(fixture_path))),
            "played": int(len(pd.read_csv(results_path))),
            "standings_verified_against_bootstrap": summary_verified,
            "openfootball_score_crosschecks": score_crosschecks,
            "validation_basis": "380-fixture identity + 20 clubs + 19 home/away fixtures per club + completed score consistency",
        }
    except Exception as exc:
        result["sources"]["fpl_fixtures_and_standings"] = {"status": "error", "error": str(exc)}

    status_dir = RAW_DATA_DIR / season_directory_name(label)
    status_dir.mkdir(parents=True, exist_ok=True)
    status_path = status_dir / "refresh_status.json"
    result["completed_at"] = datetime.now(timezone.utc).isoformat()
    result["canonical_data_updated"] = (
        result["sources"].get("fpl_fixtures_and_standings", {}).get("status") == "ok"
    )
    status_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not result["canonical_data_updated"]:
        raise RuntimeError(
            "Full FPL fixtures/standings refresh failed. Last known-good canonical "
            "fixtures and standings were retained; see refresh_status.json."
        )
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", default=None, help="Premier League season, e.g. 2026-27")
    args = parser.parse_args()
    print(json.dumps(run_refresh(args.season), indent=2))
