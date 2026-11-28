from __future__ import annotations
from pathlib import Path
import json
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.team_strength_v3 import compute_team_strength
from src.config import RAW_DATA_DIR
from src.season import current_season_label, season_directory_name
from src.h2h import get_head_to_head
from src.predict import predict_match
from src.historical_model import load_training_matches
from src.engine.production import load_or_train_model
from src.season_simulator import get_matchday_predictions, simulate_final_table, load_remaining_fixtures, build_fixture_prediction_map

STATIC_DIR = Path(__file__).resolve().parent / "static"
app = FastAPI(title="PitchIQ EPL Predictor", version="3.0.0", description="PitchIQ v3.0: leakage-safe Elo/Dixon-Coles/ML ensemble, probabilistic match forecasts, matchday predictions and Monte Carlo season table forecasts.")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/assets", StaticFiles(directory=STATIC_DIR / 'assets'), name="assets")


@lru_cache(maxsize=1)
def get_data() -> dict[str, Any]:
    strength, form, players = compute_team_strength()
    matches = load_training_matches()
    model_bundle = load_or_train_model()
    current_players = players
    snapshot = None
    if "extracted_at" in current_players.columns and current_players["extracted_at"].notna().any():
        snapshot = str(current_players["extracted_at"].dropna().iloc[0])
    return {"strength": strength, "form": form, "players": players, "matches": matches,
            "snapshot": snapshot, "historical_match_count": int(len(matches)), "model_bundle": model_bundle}


class PredictionRequest(BaseModel):
    home_team: str = Field(min_length=2, max_length=80)
    away_team: str = Field(min_length=2, max_length=80)


def clean_record(record: dict) -> dict:
    clean = {}
    for k, v in record.items():
        if pd.isna(v): clean[k] = None
        elif hasattr(v, "item"): clean[k] = v.item()
        elif hasattr(v, "isoformat"): clean[k] = v.isoformat()
        else: clean[k] = v
    return clean


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/matchday", include_in_schema=False)
def matchday_page():
    return FileResponse(STATIC_DIR / "matchday.html")


@app.get("/table", include_in_schema=False)
def table_page():
    return FileResponse(STATIC_DIR / "table.html")


@app.get("/api/health")
def health():
    try:
        d = get_data()
        return {"status": "ok", "clubs": int(len(d["strength"])), "players": int(len(d["players"])),
                "h2h_matches_available": d["historical_match_count"], "snapshot": d["snapshot"]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/data-health")
def data_health():
    """Report the last automated refresh without hiding stale or missing providers."""
    season = current_season_label()
    status_path = RAW_DATA_DIR / season_directory_name(season) / "refresh_status.json"
    if not status_path.exists():
        return {
            "season": season.replace("-", "/"),
            "status": "not_refreshed",
            "last_successful_refresh": None,
            "sources": {},
            "message": "The V3 scheduled refresh has not run for this season yet.",
        }
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "season": season.replace("-", "/"),
            "status": "invalid_status_file",
            "last_successful_refresh": None,
            "sources": {},
            "message": "The refresh status file could not be read.",
        }
    sources = payload.get("sources", {})
    successful = [name for name, state in sources.items() if state.get("status") == "ok"]
    failed = [name for name, state in sources.items() if state.get("status") != "ok"]
    return {
        "season": season.replace("-", "/"),
        "status": "ok" if successful and not failed else "partial" if successful else "failed",
        "started_at": payload.get("started_at"),
        "completed_at": payload.get("completed_at"),
        "last_successful_refresh": payload.get("completed_at") if successful else None,
        "sources": sources,
        "successful_sources": successful,
        "failed_sources": failed,
    }


@app.get("/api/teams")
def teams():
    try:
        d = get_data()
        records = d["strength"].to_dict(orient="records")
        return {"teams": [clean_record(r) for r in records], "season": current_season_label().replace("-", "/")}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/teams/{team_name}")
def team_detail(team_name: str):
    try:
        d = get_data()
        row = d["strength"][d["strength"]["Squad"] == team_name]
        if row.empty:
            from src.config import standardize_team_name
            name = standardize_team_name(team_name)
            row = d["strength"][d["strength"]["Squad"] == name]
        if row.empty:
            raise HTTPException(status_code=404, detail=f"Club not found in {current_season_label()} data.")
        roster = d["players"][d["players"]["Club"] == row.iloc[0]["Squad"]]
        roster_cols = [c for c in ["Player_ID", "player_name", "Position", "minutes", "total_points", "goals_scored", "assists", "expected_goal_involvements", "ict_index", "FPL_Event_Points", "FPL_Contribution_Rating", "Player_Performance_Rating", "Player_Rating_Confidence", "Player_Rating_Basis", "now_cost"] if c in roster.columns]
        return {"team": clean_record(row.iloc[0].to_dict()), "players": [clean_record(r) for r in roster[roster_cols].to_dict(orient="records")]}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/h2h")
def h2h(home_team: str = Query(...), away_team: str = Query(...), limit: int = Query(10, ge=1, le=30)):
    try:
        return get_head_to_head(home_team, away_team, get_data()["matches"], limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/predict")
def predict(request: PredictionRequest):
    try:
        d = get_data()
        return predict_match(request.home_team, request.away_team, d["strength"], d["form"], d["matches"], d["model_bundle"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/overview")
def overview():
    try:
        d = get_data()
        strength = d["strength"]
        players = d["players"]
        snapshot = d["snapshot"]
        return {
            "season": current_season_label().replace("-", "/"), "clubs": int(strength["Squad"].nunique()),
            "players": int(players["Player_ID"].nunique()),
            "historical_h2h_matches": d["historical_match_count"],
            "snapshot": snapshot,
            "highest_rated_team": str(strength.iloc[0]["Squad"]),
            "top_rating": float(strength.iloc[0]["Overall_Team_Strength"]),
            "model_type": d["model_bundle"]["metadata"]["ensemble_name"],
            "training_status": f"Models fitted on {d['model_bundle']['metadata']['supervised_training_rows']} complete historical matches. Ratings use {d['model_bundle']['metadata']['state_includes_current_season_matches']} verified {d['model_bundle']['metadata'].get('current_season', current_season_label())} results; unavailable results are not imputed.",
            "training_matches": int(d["model_bundle"]["metadata"]["training_matches"]),
            "training_period": f"{d['model_bundle']['metadata']['training_start']} to {d['model_bundle']['metadata']['training_end']}",
            "test_period": "2024/25–2025/26",
            "test_metrics": d["model_bundle"]["metadata"]["test_metrics"],
            "model_metadata": {k: d["model_bundle"]["metadata"].get(k) for k in ["version", "prediction_recipe_version", "evaluation_basis", "model_name", "ensemble_name", "ml_probability_weight", "poisson_probability_weight", "home_advantage_factor", "validation_period", "test_period", "test_matches", "ensemble_members", "state_includes_current_season_matches"]},
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@lru_cache(maxsize=1)
def get_remaining_fixture_predictions() -> dict[tuple[str, str], dict]:
    """Cache all 280 season forecasts for repeated Monte Carlo run counts."""
    d = get_data()
    return build_fixture_prediction_map(d["strength"], d["form"], d["matches"], d["model_bundle"])


@app.get("/api/matchdays")
def matchdays():
    try:
        fixtures = load_remaining_fixtures()
        values = sorted(int(value) for value in fixtures["Matchday"].unique())
        return {"season": current_season_label().replace("-", "/"), "matchdays": values, "fixture_count": int(len(fixtures))}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/matchday/{matchday}")
def matchday_prediction(matchday: int):
    try:
        d = get_data()
        return get_matchday_predictions(matchday, d["strength"], d["form"], d["matches"], d["model_bundle"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/table-prediction")
def table_prediction(simulations: int = Query(10_000, ge=1_000, le=50_000)):
    try:
        d = get_data()
        forecasts = get_remaining_fixture_predictions()
        return simulate_final_table(d["strength"], d["form"], d["matches"], d["model_bundle"],
                                    simulations=simulations, fixture_predictions=forecasts)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
