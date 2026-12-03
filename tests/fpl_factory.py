"""Synthetic, schema-faithful FPL payloads for tests (never shipped as data)."""
from __future__ import annotations

import random

from src.ingestion.http_client import FetchResult

FPL_NAMES = ["Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Chelsea", "Coventry", "Crystal Palace",
             "Everton", "Fulham", "Hull", "Ipswich", "Leeds", "Liverpool", "Man City", "Man Utd", "Newcastle",
             "Nott'm Forest", "Sunderland", "Spurs"]


def round_robin(n: int = 20) -> list[list[tuple[int, int]]]:
    """Circle-method double round robin: 38 rounds of 10 (home, away) team-index pairs."""
    teams = list(range(n))
    rounds = []
    for r in range(n - 1):
        pairs = []
        for i in range(n // 2):
            a, b = teams[i], teams[n - 1 - i]
            pairs.append((a, b) if (r + i) % 2 == 0 else (b, a))
        rounds.append(pairs)
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    return rounds + [[(b, a) for a, b in rd] for rd in rounds]


def make_fixtures(finished_gws: int, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    out, fid = [], 1
    for gw, pairs in enumerate(round_robin(), start=1):
        for h, a in pairs:
            done = gw <= finished_gws
            out.append({"id": fid, "event": gw, "kickoff_time": f"2026-{8 + gw // 5:02d}-{10 + gw % 18:02d}T14:00:00Z",
                        "team_h": h + 1, "team_a": a + 1, "started": done, "finished": done, "finished_provisional": done,
                        "team_h_score": rng.choice([0, 1, 1, 2, 2, 3]) if done else None,
                        "team_a_score": rng.choice([0, 0, 1, 1, 2]) if done else None})
            fid += 1
    return out


def make_bootstrap(gk_per_club: int = 3) -> dict:
    teams = [{"id": i + 1, "name": n, "short_name": n[:3].upper()} for i, n in enumerate(FPL_NAMES)]
    elements, pid = [], 1
    rng = random.Random(3)
    for t in teams:
        for pos, count in ((1, gk_per_club), (2, 7), (3, 8), (4, 4)):
            for k in range(count):
                mins = rng.randint(0, 900)
                elements.append({"id": pid, "first_name": f"P{pid}", "second_name": f"Surname{pid}", "web_name": f"S{pid}",
                                 "team": t["id"], "element_type": pos, "now_cost": 45 + rng.randint(0, 80), "status": "a",
                                 "news": "", "minutes": mins, "starts": mins // 80, "goals_scored": rng.randint(0, 5),
                                 "assists": rng.randint(0, 4), "clean_sheets": rng.randint(0, 5), "goals_conceded": rng.randint(0, 12),
                                 "saves": rng.randint(0, 30), "bonus": rng.randint(0, 8), "bps": rng.randint(0, 200),
                                 "influence": "55.1", "creativity": "40.2", "threat": "30.3", "ict_index": "12.5",
                                 "expected_goals": "1.50", "expected_assists": "0.90", "expected_goal_involvements": "2.40",
                                 "expected_goals_conceded": "8.00", "total_points": rng.randint(0, 70), "event_points": rng.randint(0, 9),
                                 "defensive_contribution": rng.randint(0, 40)})
                pid += 1
    return {"teams": teams, "elements": elements, "events": [{"id": 1, "finished": True, "deadline_time": "2026-08-21T17:30:00Z"}]}


def make_fetcher(finished_gws: int = 10, *, fixtures=None, bootstrap=None, fail: bool = False, openfootball_text: str | None = None):
    from src.ingestion import fpl as fplp
    from src.ingestion.refresh import OPENFOOTBALL_URL

    def fetcher(url, kind="json", **kwargs):
        if fail:
            raise RuntimeError("simulated outage")
        if url == fplp.BOOTSTRAP_URL:
            payload = bootstrap if bootstrap is not None else make_bootstrap()
        elif url == fplp.FIXTURES_URL:
            payload = fixtures if fixtures is not None else make_fixtures(finished_gws)
        elif url == OPENFOOTBALL_URL:
            if openfootball_text is None:
                raise RuntimeError("openfootball unavailable in this test")
            payload = openfootball_text
        else:
            raise AssertionError(url)
        return FetchResult(url, payload, "2026-11-30T10:00:00+00:00", None, 200)
    return fetcher
