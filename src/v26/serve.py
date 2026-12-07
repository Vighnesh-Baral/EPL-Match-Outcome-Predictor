"""Experimental V2.6 challenger predictions, kept apart from production.

The challenger is the pre-registered candidate (independent-Poisson goal model + 365-day Dixon-Coles rates
without the low-score correction, equal weights).  It FAILED validation, so production stays on V2.5; this
module exists so the challenger can be inspected side by side, always labelled with
``model_version = 2.6.0-exp`` and its validation status.

CLI:  python -m src.v26.serve "Arsenal" "Chelsea"
"""
from __future__ import annotations

import sys
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from src.config import TEAMS_2026_27, standardize_team_name
from src.engine.dixon_coles import DixonColes, DixonColesParams
from src.engine.features import FEATURE_COLUMNS, RatingParams, build_feature_table
from src.engine.metrics import normalise_rows
from src.engine.models import SeparateGoalModels
from src.model_version import EXPERIMENTAL_VERSION, v26_status


@lru_cache(maxsize=1)
def challenger() -> dict[str, Any]:
    from src.data_loader import load_historical_matches
    from src.engine.production import load_or_train_model  # noqa: F401  (same current-result loader as production)
    from src.engine.production import known_current_results
    from src.data_loader import load_current_season_results
    from src.data_sources.openfootball import load_openfootball_season
    hist = load_historical_matches()
    try:
        current = known_current_results(load_openfootball_season("2026-27"), load_current_season_results())
    except FileNotFoundError:
        current = load_current_season_results().assign(Season="2026-27")
    season_teams = {s: set(g["HomeTeam"]) | set(g["AwayTeam"]) for s, g in hist.groupby("Season")}
    frames = [hist]
    if len(current):
        frames.append(current)
        season_teams["2026-27"] = set(TEAMS_2026_27)
    all_matches = pd.concat(frames, ignore_index=True)
    all_matches["Date"] = pd.to_datetime(all_matches["Date"])
    table, engine = build_feature_table(all_matches, RatingParams(), season_teams=season_teams)
    last = str(hist["Season"].max())
    train = table[(table["Season"] >= "2016-17") & (table["Season"] <= last)]
    gp = SeparateGoalModels(FEATURE_COLUMNS, alpha=1.0, use_rho=False).fit(train, train["FTHG"].to_numpy(), train["FTAG"].to_numpy())
    as_of = all_matches["Date"].max() + pd.Timedelta(days=1)
    dc = DixonColes(DixonColesParams(365.0, 2.0)).fit(all_matches, as_of=as_of)
    dc.rho = 0.0
    return {"gp": gp, "dc": dc, "engine": engine, "as_of": as_of}


def predict(home_team: str, away_team: str, date: str | None = None) -> dict[str, Any]:
    home, away = standardize_team_name(home_team), standardize_team_name(away_team)
    if home == away:
        raise ValueError("Home and away teams must be different.")
    for club in (home, away):
        if club not in TEAMS_2026_27:
            raise ValueError(f"Unknown club: {club}")
    c = challenger()
    when = pd.Timestamp(date) if date else c["as_of"]
    row = pd.DataFrame([c["engine"].features(home, away, when)])
    fb = {home: (c["engine"].att[home], c["engine"].dfn[home]), away: (c["engine"].att[away], c["engine"].dfn[away])}
    p_gp = c["gp"].predict_proba(row)[0]
    p_dc = c["dc"].predict_probs(home, away, fb)
    p = normalise_rows(np.mean([p_gp, p_dc], axis=0, keepdims=True))[0]
    pct = {"home_win": round(float(p[0]) * 100, 2), "draw": round(float(p[1]) * 100, 2)}
    pct["away_win"] = round(100.0 - pct["home_win"] - pct["draw"], 2)
    status = v26_status()
    return {"home_team": home, "away_team": away, "probabilities": pct, "model_version": EXPERIMENTAL_VERSION,
            "model_status": status["status"], "production": False, "validation": status,
            "warning": "Experimental V2.6 challenger. It did not pass validation; use the production endpoint for real predictions."
            if not status["accepted"] else "Experimental V2.6 model."}


if __name__ == "__main__":
    import json
    print(json.dumps(predict(*sys.argv[1:3]), indent=2))
