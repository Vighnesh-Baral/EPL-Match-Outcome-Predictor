from __future__ import annotations
from pathlib import Path
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.data_loader import load_current_players
from src.team_strength import compute_team_strength
from src.h2h import get_head_to_head
from src.predict import predict_match
from src.historical_model import load_training_matches
from src.engine.production import load_or_train_model
from src.engine.evaluation import load_evaluation
from src.season_simulator import get_matchday_predictions, simulate_final_table, load_remaining_fixtures, build_fixture_prediction_map

STATIC_DIR = Path(__file__).resolve().parent / "static"
import json, os, time
from datetime import datetime, timezone
from pathlib import Path
from fastapi import Header
from src.ingestion.store import load_status

app = FastAPI(title="PitchIQ EPL Predictor", version="2.5.1", description="PitchIQ v2.5: leakage-safe Elo/Dixon-Coles/ML ensemble, calibrated match probabilities, matchday predictions and Monte Carlo season table forecasts.")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/assets", StaticFiles(directory=STATIC_DIR / 'assets'), name="assets")


@lru_cache(maxsize=1)
def get_data() -> dict[str, Any]:
    strength, form, players = compute_team_strength()
    matches = load_training_matches()
    model_bundle = load_or_train_model()
    current_players = load_current_players()
    snapshot = None
    if "extracted_at" in current_players.columns and current_players["extracted_at"].notna().any():
        snapshot = str(current_players["extracted_at"].dropna().iloc[0])
    return {"strength": strength, "form": form, "players": players, "matches": matches,
            "snapshot": snapshot, "historical_match_count": int(len(matches)), "model_bundle": model_bundle}

# ---------------------------------------------------------------- data status / manual refresh
STALE_HOURS = float(os.environ.get("PITCHIQ_STALE_HOURS", "12"))
REFRESH_COOLDOWN_SECONDS = 60
_last_refresh_started = 0.0


def _age_hours(iso: str | None):
    if not iso:
        return None
    try:
        then = datetime.fromisoformat(iso)
        if then.tzinfo is None:
            then = then.replace(tzinfo=timezone.utc)
        return round((datetime.now(timezone.utc) - then).total_seconds() / 3600.0, 2)
    except ValueError:
        return None


def build_data_status() -> dict[str, Any]:
    """Source-specific timestamps and ingestion status.  Unknown values are null, never invented."""
    ledger = load_status()
    labels = {"fpl_fixtures": "FPL fixtures & results", "fpl_players": "FPL players & squads",
              "openfootball": "OpenFootball schedule", "standings": "League standings (derived)"}
    sources = []
    for key, label in labels.items():
        entry = ledger["sources"].get(key, {})
        ok_time = entry.get("fetched_at") if entry.get("status") == "ok" else entry.get("last_success_at") or entry.get("fetched_at")
        age = _age_hours(ok_time)
        status = entry.get("status", "never_refreshed")
        if status == "never_refreshed" or ok_time is None:
            freshness = "never_refreshed"
        else:
            freshness = "stale" if age is not None and age > STALE_HOURS else "fresh"
        sources.append({"key": key, "label": label, "status": status, "freshness": freshness, "fetched_at": entry.get("fetched_at"),
                        "last_success_at": entry.get("last_success_at"), "source_data_through": entry.get("source_data_through"),
                        "age_hours": age, "records": entry.get("records"), "error": entry.get("error"), "note": entry.get("note")})
    static = []
    try:
        meta = json.loads((Path(__file__).resolve().parents[1] / "Data/Raw/2026_27/snapshot_metadata_v24.json").read_text(encoding="utf-8"))
        static.append({"label": "FBref squad statistics (static snapshot)", "as_of": meta.get("team_statistics_snapshot"),
                       "note": "Manual snapshot; not auto-refreshed. Used only for goalkeeper performance."})
    except (OSError, ValueError):
        pass
    static.append({"label": "2025/26 player statistics (through GW35)", "as_of": None, "note": "Static prior-season evidence for player ratings."})
    evaluation = load_evaluation()
    static.append({"label": "Model evaluation report", "as_of": evaluation["generated_at"], "note": "Holdout 2024/25-2025/26." if evaluation["available"] else evaluation["reason"]})
    return {"overall": ledger["overall"], "last_attempt_at": ledger["last_attempt_at"], "last_success_at": ledger["last_success_at"],
            "stale_after_hours": STALE_HOURS, "sources": sources, "static_sources": static, "messages": ledger.get("messages", []),
            "refresh": {"manual_available": True, "cooldown_seconds": REFRESH_COOLDOWN_SECONDS,
                        "token_required": bool(os.environ.get("PITCHIQ_REFRESH_TOKEN"))}}


def summarise_status() -> dict[str, Any]:
    full = build_data_status()
    return {k: full[k] for k in ("overall", "last_attempt_at", "last_success_at", "stale_after_hours", "sources", "static_sources", "refresh")}


def clear_caches() -> None:
    from src.predict import clear_schedule_cache
    get_data.cache_clear()
    get_remaining_fixture_predictions.cache_clear()
    clear_schedule_cache()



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
                "h2h_matches_available": d["historical_match_count"], "snapshot": d["snapshot"],
                "data_status": build_data_status()["overall"]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/teams")
def teams():
    try:
        d = get_data()
        records = d["strength"].to_dict(orient="records")
        return {"teams": [clean_record(r) for r in records], "season": "2026/27"}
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
            raise HTTPException(status_code=404, detail="Club not found in 2026/27 data.")
        roster = d["players"][d["players"]["Club"] == row.iloc[0]["Squad"]]
        roster = roster.sort_values(["Position", "Rating"], ascending=[True, False])
        roster_cols = [c for c in ["Player_ID", "player_name", "Position", "total_points", "FPL_Event_Points", "FPL_Contribution_Rating", "now_cost",
                                   "Rating", "Attack_Rating", "Creativity_Rating", "Defending_Rating", "Rating_Confidence", "Confidence_Label",
                                   "Rating_Basis", "Minutes_Current", "Minutes_2025_26", "Availability_Share", "Transfer_Status"] if c in roster.columns]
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
        evaluation = load_evaluation()
        strength = d["strength"]
        players = d["players"]
        snapshot = d["snapshot"]
        return {
            "season": "2026/27", "clubs": int(strength["Squad"].nunique()),
            "players": int(players["Player_ID"].nunique()),
            "historical_h2h_matches": d["historical_match_count"],
            "snapshot": snapshot,
            "highest_rated_team": str(strength.iloc[0]["Squad"]),
            "top_rating": float(strength.iloc[0]["Overall_Team_Strength"]),
            "model_type": d["model_bundle"]["metadata"]["ensemble_name"],
            "training_status": f"Models fitted on {d['model_bundle']['metadata']['supervised_training_rows']} complete historical matches (2016/17-2025/26). Ratings are also updated with {d['model_bundle']['metadata']['state_includes_current_season_matches']} known 2026/27 results; the remaining played 2026/27 matches are unavailable at match level and are not imputed.",
            "training_matches": int(d["model_bundle"]["metadata"]["training_matches"]),
            "training_period": f"{d['model_bundle']['metadata']['training_start']} to {d['model_bundle']['metadata']['training_end']}",
            "test_period": "2024/25–2025/26",
            "test_metrics": evaluation["metrics"],
            "evaluation": {k: evaluation[k] for k in ("available", "reason", "generated_at", "test_matches")},
            "data_status": summarise_status(),
            "model_metadata": {k: d["model_bundle"]["metadata"].get(k) for k in ["version", "model_name", "ensemble_name", "ml_probability_weight", "poisson_probability_weight", "home_advantage_factor", "validation_period", "test_period", "test_matches", "ensemble_members", "state_includes_current_season_matches"]},
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@lru_cache(maxsize=1)
def get_remaining_fixture_predictions() -> dict[tuple[str, str], dict]:
    """Cache all 280 season forecasts for repeated Monte Carlo run counts."""
    d = get_data()
    return build_fixture_prediction_map(d["strength"], d["form"], d["matches"], d["model_bundle"])


@app.get("/api/data-status")
def data_status():
    return build_data_status()


@app.post("/api/refresh")
def manual_refresh(x_refresh_token: str | None = Header(default=None)):
    """Run the automated ingestion now.  Cooldown-limited; optional token via PITCHIQ_REFRESH_TOKEN."""
    global _last_refresh_started
    token = os.environ.get("PITCHIQ_REFRESH_TOKEN")
    if token and x_refresh_token != token:
        raise HTTPException(status_code=403, detail="A valid X-Refresh-Token header is required.")
    wait = REFRESH_COOLDOWN_SECONDS - (time.time() - _last_refresh_started)
    if wait > 0:
        raise HTTPException(status_code=429, detail=f"Refresh already ran recently. Try again in {int(wait) + 1}s.")
    _last_refresh_started = time.time()
    from src.ingestion.refresh import run_refresh
    from src.ingestion.verify import verify_live_files
    try:
        result = run_refresh(verify=verify_live_files)
        clear_caches()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Refresh crashed: {exc}") from exc
    return {"overall": result["overall"], "messages": result.get("messages", []), "committed_files": result.get("committed_files", []),
            "data_status": build_data_status()}


@app.get("/api/players")
def players_endpoint(club: str | None = None, position: str | None = None, q: str | None = None,
                     limit: int = Query(200, ge=1, le=800)):
    try:
        df = get_data()["players"]
        if club:
            from src.config import standardize_team_name
            df = df[df["Club"] == standardize_team_name(club)]
        if position:
            df = df[df["Position"] == position.upper()]
        if q:
            df = df[df["player_name"].str.contains(q, case=False, na=False)]
        df = df.sort_values("Rating", ascending=False).head(limit)
        return {"players": [clean_record(r) for r in df.drop(columns=["Role_Z"], errors="ignore").to_dict(orient="records")], "count": int(len(df))}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/matchdays")
def matchdays():
    try:
        fixtures = load_remaining_fixtures()
        values = sorted(int(value) for value in fixtures["Matchday"].unique() if int(value) > 0)
        return {"season": "2026/27", "matchdays": values, "fixture_count": int(len(fixtures))}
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
