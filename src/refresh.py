"""Refresh current Premier League results, fixtures and FPL player metrics.

Only public, no-key endpoints are used. Refreshes are idempotent, validate before
replacing files, and keep the last known-good snapshot when a provider is unavailable.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import RAW_CURRENT_DIR, RAW_DATA_DIR
from src.data_sources.openfootball import RAW_URL, parse_openfootball_text
from src.data_sources.fpl import BOOTSTRAP_URL
from src.season import current_season_label, season_directory_name

USER_AGENT = "PitchIQ/3.0 (open-data research project)"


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
    fixtures_path = current_dir / "fixtures.csv"
    results_path = current_dir / "match_results.csv"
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


def run_refresh(season: str | None = None) -> dict:
    label = season or current_season_label()
    result = {"season": label, "started_at": datetime.now(timezone.utc).isoformat(), "sources": {}}
    try:
        fixtures, matches = refresh_openfootball(label)
        result["sources"]["openfootball"] = {
            "status": "ok", "fixtures_path": str(fixtures), "results_path": str(matches),
            "fixtures": int(len(pd.read_csv(fixtures))), "played": int(len(pd.read_csv(matches))),
        }
    except Exception as exc:
        result["sources"]["openfootball"] = {"status": "error", "error": str(exc)}
    try:
        path = refresh_fpl(season=label)
        result["sources"]["fpl"] = {"status": "ok", "players_path": str(path), "players": int(len(pd.read_csv(path)))}
    except Exception as exc:
        result["sources"]["fpl"] = {"status": "error", "error": str(exc)}

    status_dir = RAW_DATA_DIR / season_directory_name(label)
    status_dir.mkdir(parents=True, exist_ok=True)
    status_path = status_dir / "refresh_status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    result["completed_at"] = datetime.now(timezone.utc).isoformat()
    status_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not any(source["status"] == "ok" for source in result["sources"].values()):
        raise RuntimeError("All free data providers failed; retained last known-good snapshots.")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", default=None, help="Premier League season, e.g. 2026-27")
    args = parser.parse_args()
    print(json.dumps(run_refresh(args.season), indent=2))
