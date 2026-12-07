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

# Read-only hosting (Vercel Functions): no writable disk, no background threads, no in-app ingestion.
# Fresh data arrives through a new deployment instead (see DEPLOY_VERCEL.md).
READ_ONLY_DEPLOYMENT = bool(os.environ.get("VERCEL")) or os.environ.get("PITCHIQ_READ_ONLY", "").strip().lower() in {"1", "true", "yes", "on"}
if READ_ONLY_DEPLOYMENT:
    os.environ.setdefault("PITCHIQ_AUTO_REFRESH_ENABLED", "0")
from pathlib import Path
from fastapi import Header
import sys
from contextlib import asynccontextmanager
from src.ingestion.store import load_status

def _auto_refresh_allowed_in_process() -> bool:
    # Avoid real network requests when the FastAPI app is instantiated by the test suite.
    return os.environ.get("PITCHIQ_TEST_AUTO_REFRESH", "0") == "1" or "pytest" not in sys.modules


@asynccontextmanager
async def app_lifespan(application):
    if _auto_refresh_allowed_in_process():
        from src.ingestion.auto_refresh import AUTO_REFRESH
        AUTO_REFRESH.start()
    try:
        yield
    finally:
        from src.ingestion.auto_refresh import AUTO_REFRESH
        AUTO_REFRESH.stop()


from src.model_version import PRODUCTION_VERSION, RELEASE_VERSION  # noqa: E402

app = FastAPI(title="PitchIQ", version=RELEASE_VERSION, description=f"PitchIQ API. Production prediction model {PRODUCTION_VERSION} (leakage-safe Elo/Dixon-Coles/ML ensemble): calibrated match probabilities, matchday predictions and Monte Carlo season table forecasts.", lifespan=app_lifespan)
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
STALE_HOURS = float(os.environ.get("PITCHIQ_STALE_HOURS", "8" if READ_ONLY_DEPLOYMENT else "3"))   # deployed data only changes when a new deployment goes out
REFRESH_COOLDOWN_SECONDS = 60
_last_refresh_started = 0.0


def _parse_status_timestamp(iso: str | None):
    if not iso:
        return None
    try:
        value = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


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


def _csv_record_count(path: Path, *, skiprows: int = 0) -> int | None:
    try:
        if path.exists():
            return int(len(pd.read_csv(path, skiprows=skiprows)))
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    return None


def build_data_status() -> dict[str, Any]:
    """Return source provenance, freshness and scheduler state from actual metadata."""
    ledger = load_status()
    try:
        from src.ingestion.auto_refresh import AUTO_REFRESH
        scheduler = AUTO_REFRESH.status()
        freshness_hours = float(scheduler.get("interval_seconds", 3 * 60 * 60)) / 3600.0
    except Exception as exc:
        scheduler = {"enabled": False, "state": "unavailable", "last_error": str(exc)[:300]}
        freshness_hours = STALE_HOURS
    if READ_ONLY_DEPLOYMENT:
        freshness_hours = STALE_HOURS      # no in-app scheduler: data is as fresh as the latest deployment
    root = Path(__file__).resolve().parents[1]
    live_dir = root / "Data/Raw/2026_27"
    definitions = {
        "fpl_fixtures": ("FPL fixtures & results", "live", "Primary source for the 380-fixture schedule, live match states and final scores; drives standings and current-season form."),
        "fpl_players": ("FPL players & squads", "live", "Current player identities, clubs, positions and season statistics used in player and squad ratings."),
        "openfootball": ("OpenFootball schedule", "cross_check", "Independent schedule/results cross-check and fallback fixture dates; not the primary source when FPL is current."),
        "standings": ("League standings (derived)", "derived", "Recomputed from validated, finished FPL fixtures; supplies the current league table and team match records."),
    }
    sources = []
    for key, (label, source_type, purpose) in definitions.items():
        entry = ledger["sources"].get(key, {})
        ok_time = entry.get("fetched_at") if entry.get("status") == "ok" else entry.get("last_success_at") or entry.get("fetched_at")
        age = _age_hours(ok_time)
        status = entry.get("status", "never_refreshed")
        if status == "never_refreshed" or ok_time is None:
            freshness = "never_refreshed"
        else:
            freshness = "stale" if age is not None and age > freshness_hours else "fresh"
        finished_matches = entry.get("finished_matches")
        if finished_matches is None and key == "fpl_fixtures":
            import re
            match = re.search(r"(\d+) finished of", str(entry.get("note") or ""))
            finished_matches = int(match.group(1)) if match else None
        display_through = entry.get("source_data_through")
        if key == "fpl_players" and status == "ok" and not display_through:
            display_through = "Current 2026/27 player snapshot"
        sources.append({
            "key": key, "label": label, "source_type": source_type, "purpose": purpose,
            "status": status, "freshness": freshness, "fetched_at": entry.get("fetched_at"),
            "last_pulled_at": entry.get("fetched_at"), "last_pulled_label": "Last pulled", "last_success_at": entry.get("last_success_at"),
            "source_data_through": entry.get("source_data_through"), "display_data_through": display_through, "age_hours": age,
            "records": entry.get("records"), "finished_matches": finished_matches,
            "error": entry.get("error"), "note": entry.get("note"), "url": entry.get("url"),
        })

    primary_through = next((x.get("source_data_through") for x in sources if x["key"] == "fpl_fixtures" and x.get("source_data_through")), None)
    openfootball_row = next((x for x in sources if x["key"] == "openfootball"), None)
    if primary_through and openfootball_row and openfootball_row.get("source_data_through"):
        if str(openfootball_row["source_data_through"]) < str(primary_through):
            openfootball_row["freshness"] = "behind_primary"
            openfootball_row["freshness_note"] = f"Results through {openfootball_row['source_data_through']}; primary FPL feed through {primary_through}."

    static: list[dict[str, Any]] = []
    try:
        meta = json.loads((live_dir / "snapshot_metadata_v24.json").read_text(encoding="utf-8"))
        fbref_path = live_dir / "squad_goalkeeping_statistics_2026_27.csv"
        as_of = meta.get("team_statistics_snapshot")
        static.append({
            "key": "fbref_squad_statistics", "label": "FBref squad statistics",
            "source_type": "static", "status": "static", "freshness": "static",
            "last_pulled_at": None, "last_pulled_label": "Pull not tracked", "as_of": as_of, "source_data_through": as_of,
            "records": _csv_record_count(fbref_path, skiprows=1),
            "purpose": "Static FBref squad metrics used for supplementary goalkeeper/team context; not auto-refreshed.",
            "note": "Manual snapshot; not a live feed.", "error": None,
        })
    except (OSError, ValueError):
        static.append({"key": "fbref_squad_statistics", "label": "FBref squad statistics", "source_type": "static",
                       "status": "missing", "freshness": "unknown", "last_pulled_at": None, "last_pulled_label": "Pull not tracked", "as_of": None,
                       "source_data_through": None, "records": None,
                       "purpose": "Supplementary FBref squad metrics for goalkeeper/team context.",
                       "note": "Snapshot metadata or file unavailable.", "error": "Static snapshot metadata unavailable."})

    prior_stats_path = root / "Data/Raw/additional_statistics/premier_league_complete_stats_until35thGameDayOnSeason2025-26.csv"
    static.append({
        "key": "prior_season_player_statistics", "label": "2025/26 player statistics (through GW35)",
        "source_type": "static", "status": "static", "freshness": "static",
        "last_pulled_at": None, "last_pulled_label": "Pull not tracked", "as_of": None, "source_data_through": "2025/26 · GW35",
        "records": _csv_record_count(prior_stats_path),
        "purpose": "Prior-season player performance evidence used as a historical rating prior; not auto-refreshed.",
        "note": "Fixed historical dataset; no refresh timestamp is recorded.", "error": None,
    })
    evaluation = load_evaluation()
    static.append({
        "key": "model_evaluation_report", "label": "Model evaluation report",
        "source_type": "evaluation", "status": "available" if evaluation["available"] else "unavailable",
        "freshness": "static", "last_pulled_at": evaluation["generated_at"], "last_pulled_label": "Report generated",
        "as_of": evaluation["generated_at"], "source_data_through": "2024/25–2025/26 holdout",
        "records": evaluation.get("test_matches"),
        "purpose": "Frozen historical holdout metrics used to report accuracy, log loss, Brier score and class-level diagnostics.",
        "note": "Evaluation artifact; not a live data feed." if evaluation["available"] else evaluation["reason"],
        "error": None if evaluation["available"] else evaluation["reason"],
    })

    finished = next((x.get("finished_matches") for x in sources if x["key"] == "fpl_fixtures"), None)
    latest_through = next((x.get("source_data_through") for x in sources if x["key"] == "fpl_fixtures" and x.get("source_data_through")), None)
    primary = ledger["sources"].get("fpl_fixtures", {})
    primary_last_success = primary.get("last_success_at") or (primary.get("fetched_at") if primary.get("status") == "ok" else None)
    return {
        "overall": ledger["overall"], "last_attempt_at": ledger["last_attempt_at"],
        "last_success_at": primary_last_success, "ledger_last_success_at": ledger["last_success_at"], "stale_after_hours": freshness_hours,
        "sources": sources, "static_sources": static, "messages": ledger.get("messages", []),
        "completed_matches": finished, "latest_data_through": latest_through,
        "auto_refresh": scheduler,
        "schedule_fallback": ledger.get("schedule_fallback"),
        "refresh": {"manual_available": not READ_ONLY_DEPLOYMENT, "cooldown_seconds": REFRESH_COOLDOWN_SECONDS,
                    "token_required": bool(os.environ.get("PITCHIQ_REFRESH_TOKEN"))},
    }


def summarise_status() -> dict[str, Any]:
    full = build_data_status()
    return {k: full[k] for k in ("overall", "last_attempt_at", "last_success_at", "stale_after_hours", "sources", "static_sources", "completed_matches", "latest_data_through", "auto_refresh", "schedule_fallback", "refresh", "messages")}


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
        from src.ratings.teams import component_freshness
        return {"team": clean_record(row.iloc[0].to_dict()), "players": [clean_record(r) for r in roster[roster_cols].to_dict(orient="records")],
                "component_freshness": component_freshness()}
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


@app.get("/api/model-version")
def model_version():
    """Production (V2.5) and experimental (V2.6) version identifiers and the V2.6 validation status."""
    from src.model_version import version_info
    return version_info()


@app.post("/api/experimental/v26/predict")
def predict_experimental_v26(request: PredictionRequest):
    """Opt-in V2.6 challenger prediction.  Never used by the UI, the matchday predictor or the simulator;
    every response is labelled model_version 2.6.0-exp with its validation status."""
    try:
        from src.v26.serve import predict as v26_predict
    except ImportError as exc:  # experimental code is optional; production prediction never depends on it
        raise HTTPException(status_code=503, detail=f"Experimental V2.6 path is unavailable: {exc}") from exc
    try:
        return v26_predict(request.home_team, request.away_team)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/overview")
def overview():
    try:
        if _auto_refresh_allowed_in_process():
            from src.ingestion.auto_refresh import AUTO_REFRESH
            AUTO_REFRESH.trigger_if_stale("dashboard_visit")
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
    if _auto_refresh_allowed_in_process():
        from src.ingestion.auto_refresh import AUTO_REFRESH
        AUTO_REFRESH.trigger_if_stale("dashboard_visit")
    return build_data_status()


@app.post("/api/refresh")
def manual_refresh(x_refresh_token: str | None = Header(default=None)):
    """Run the automated ingestion now.  Cooldown-limited; optional token via PITCHIQ_REFRESH_TOKEN."""
    global _last_refresh_started
    if READ_ONLY_DEPLOYMENT:
        raise HTTPException(status_code=405, detail="Manual refresh is disabled on this deployment. Data updates with each scheduled deployment.")
    token = os.environ.get("PITCHIQ_REFRESH_TOKEN")
    if token and x_refresh_token != token:
        raise HTTPException(status_code=403, detail="A valid X-Refresh-Token header is required.")
    ledger_wait = 0.0
    last_attempt = _parse_status_timestamp(load_status().get("last_attempt_at"))
    if last_attempt is not None:
        ledger_wait = REFRESH_COOLDOWN_SECONDS - (datetime.now(timezone.utc) - last_attempt).total_seconds()
    wait = max(REFRESH_COOLDOWN_SECONDS - (time.time() - _last_refresh_started), ledger_wait)
    if wait > 0:
        raise HTTPException(status_code=429, detail=f"Refresh already ran recently. Try again in {int(wait) + 1}s.")
    _last_refresh_started = time.time()
    from src.ingestion.refresh import run_refresh
    from src.ingestion.verify import verify_live_files
    try:
        result = run_refresh(verify=verify_live_files)
        clear_caches()
    except Exception as exc:
        from src.ingestion.store import RefreshInProgress
        if isinstance(exc, RefreshInProgress):
            raise HTTPException(status_code=409, detail=str(exc)) from exc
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
        from src.matchday_status import COMPLETED_MESSAGE, eligible_fixture_keys, excluded_fixtures, matchday_states
        if 1 <= matchday <= 38:
            state = matchday_states()[matchday - 1]
            if state["state"] == "completed":
                raise ValueError(COMPLETED_MESSAGE)
            if state["state"] == "unavailable":
                raise ValueError(state["reason"])
        d = get_data()
        result = get_matchday_predictions(matchday, d["strength"], d["form"], d["matches"], d["model_bundle"],
                                          eligible=eligible_fixture_keys(matchday))
        result["excluded_fixtures"] = excluded_fixtures(matchday)
        return result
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


# V2.7: read-only PL Stats / PL Facts / provenance endpoints (additive).
from app.intel_routes import router as _intel_router  # noqa: E402
app.include_router(_intel_router)
