"""PitchIQ v3.0 production engine: refreshes live state and serves the frozen V2.5 recipe.

Recipe (frozen before the final test, see reports/v25/):
  equal-weight average of 7 models -- Elo logistic, core logistic, full logistic,
  Random Forest, XGBoost, separate home/away Poisson goal models, Dixon-Coles --
  all fed by the same leakage-safe FeatureEngine used in the backtest.
No manual home-advantage or draw adjustment is applied anywhere.
"""
from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from src.config import MODELS_DIR, REPORTS_DIR, TEAMS_2026_27, RAW_DATA_DIR, RAW_CURRENT_DIR
from src.season import current_season_label, season_directory_name
from src.engine.backtest import CORE_COLUMNS, FROZEN, MODEL_ORDER, _weights
from src.engine.dixon_coles import DixonColes, DixonColesParams
from src.engine.features import FEATURE_COLUMNS, FeatureEngine, RatingParams, build_feature_table
from src.engine.metrics import normalise_rows
from src.engine.models import ClassifierModel, SeparateGoalModels, logistic_factory, rf_factory, xgb_factory

VERSION = "3.0"
MODEL_FILE = MODELS_DIR / "pitchiq_v30.joblib"
ENSEMBLE_NAME = "PitchIQ v3.0 Ensemble (v2.5 prediction recipe)"
ML_MODELS = ("elo_lr", "lr_core", "lr_full", "random_forest", "xgboost")
GOAL_MODELS = ("goal_poisson", "dixon_coles")
DISCLAIMER = ("Probabilities come from a statistical ensemble trained on 2016-2026 Premier League results. "
              "Football outcomes are highly random; measured holdout accuracy is about 50% and draws are not "
              "separable from the available data. This is not betting or financial advice.")


@dataclass
class ProductionEngine:
    models: dict[str, Any]
    dc: DixonColes
    feature_engine: FeatureEngine
    as_of: pd.Timestamp
    metadata: dict[str, Any] = field(default_factory=dict)

    def feature_row(self, home: str, away: str, date: pd.Timestamp | None = None) -> pd.DataFrame:
        date = pd.Timestamp(date) if date is not None else self.as_of
        return pd.DataFrame([self.feature_engine.features(home, away, date)])

    def predict(self, home: str, away: str, date: pd.Timestamp | None = None) -> dict[str, Any]:
        row = self.feature_row(home, away, date)
        fallback = {home: (self.feature_engine.att[home], self.feature_engine.dfn[home]),
                    away: (self.feature_engine.att[away], self.feature_engine.dfn[away])}
        components = {n: self.models[n].predict_proba(row)[0] for n in MODEL_ORDER if n != "dixon_coles"}
        components["dixon_coles"] = self.dc.predict_probs(home, away, fallback)
        stack = np.vstack([components[n] for n in MODEL_ORDER])
        probs = normalise_rows(stack.mean(axis=0, keepdims=True))[0]
        lam_gp = self.models["goal_poisson"].lambdas(row)
        lam_dc = self.dc.lambdas(home, away, fallback)
        return {"probs": probs, "components": components,
                "lambda_home": float((lam_gp[0][0] + lam_dc[0]) / 2), "lambda_away": float((lam_gp[1][0] + lam_dc[1]) / 2),
                "features": row.iloc[0].to_dict()}



def _data_signature(frame: pd.DataFrame) -> str:
    """Stable hash of match identity and outcomes for model-cache invalidation."""
    columns = [c for c in ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "Season"] if c in frame.columns]
    stable = frame[columns].copy() if columns else frame.copy()
    if {"Date", "HomeTeam", "AwayTeam"}.issubset(stable.columns):
        stable = stable.sort_values(["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)
    payload = stable.astype(str).to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def known_current_results(openfootball: pd.DataFrame, repo_log: pd.DataFrame, season: str | None = None) -> pd.DataFrame:
    """Union of match-level 2026/27 results from OpenFootball and the repo log (dedupe by pairing)."""
    cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    played = openfootball[openfootball["Played"]][cols]
    log = repo_log[cols] if len(repo_log) else pd.DataFrame(columns=cols)
    merged = pd.concat([played, log], ignore_index=True)
    merged["Date"] = pd.to_datetime(merged["Date"])
    # Reject conflicting source scores instead of silently selecting one.
    for _, group in merged.groupby(["HomeTeam", "AwayTeam"], dropna=False):
        scores = group[["FTHG", "FTAG"]].dropna().drop_duplicates()
        if len(scores) > 1:
            pairing = group.iloc[0]
            raise ValueError(
                f"Conflicting current-season results for {pairing['HomeTeam']} vs {pairing['AwayTeam']}."
            )
    merged = merged.drop_duplicates(["HomeTeam", "AwayTeam"], keep="first").sort_values("Date")
    season_label = season or (str(openfootball["Season"].iloc[0]) if "Season" in openfootball.columns and len(openfootball) else current_season_label())
    merged["Season"] = season_label
    return merged.reset_index(drop=True)


def _fit_models(table: pd.DataFrame, train_end_season: str) -> dict[str, Any]:
    train = table[(table["Season"] >= "2016-17") & (table["Season"] <= train_end_season)]
    y = train["y"].to_numpy()
    target = f"{int(train_end_season[:4]) + 1}-{str((int(train_end_season[:4]) + 2) % 100).zfill(2)}"
    cfg = FROZEN
    models: dict[str, Any] = {}
    specs = {
        "elo_lr": (logistic_factory(cfg["elo_lr"]["C"]), ["elo_diff"]),
        "lr_core": (logistic_factory(cfg["lr_core"]["C"]), CORE_COLUMNS),
        "lr_full": (logistic_factory(cfg["lr_full"]["C"]), FEATURE_COLUMNS),
        "random_forest": (rf_factory(cfg["random_forest"]["n_estimators"], cfg["random_forest"]["max_depth"],
                                     cfg["random_forest"]["min_samples_leaf"]), FEATURE_COLUMNS),
        "xgboost": (xgb_factory(cfg["xgboost"]["n_estimators"], cfg["xgboost"]["max_depth"]), FEATURE_COLUMNS),
    }
    for name, (factory, columns) in specs.items():
        models[name] = ClassifierModel(name, factory, columns).fit(train, y, _weights(train, target, cfg[name].get("half_life")))
    models["goal_poisson"] = SeparateGoalModels(FEATURE_COLUMNS, alpha=cfg["goal_poisson"]["alpha"]).fit(
        train, train["FTHG"].to_numpy(), train["FTAG"].to_numpy(), _weights(train, target, cfg["goal_poisson"].get("half_life")))
    return models


def _test_metrics_for_ui() -> list[dict[str, Any]]:
    path = REPORTS_DIR / "v25" / "test_results.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for name, m in data["metrics"].items():
        if name.startswith("Always-home"):
            continue
        label = "V2.5 evaluated ensemble (frozen recipe)" if "production recipe" in name else name.replace("  <- production recipe", "")
        rows.append({"model": label, "accuracy": m["accuracy"], "log_loss": m["log_loss"], "brier_score": m["brier"],
                     "rps": m["rps"], "macro_f1": m["macro_f1"], "home_recall": m["home_recall"],
                     "draw_recall": m["draw_recall"], "away_recall": m["away_recall"]})
    return rows



def _build_current_state(hist: pd.DataFrame, current_results: pd.DataFrame | None,
                        current_season: str, season_teams_current: list[str] | None = None) -> tuple[FeatureEngine, DixonColes, pd.Timestamp, pd.DataFrame]:
    """Rebuild leakage-safe live feature state and Dixon-Coles state without fitting classifiers."""
    frames = [hist.copy()]
    season_teams = {str(s): set(g["HomeTeam"]) | set(g["AwayTeam"]) for s, g in hist.groupby("Season")}
    if current_results is not None and len(current_results):
        live = current_results.copy()
        live["Date"] = pd.to_datetime(live["Date"], errors="coerce")
        if "Season" not in live.columns:
            live["Season"] = current_season
        frames.append(live)
    teams = set()
    try:
        from src.data_sources.openfootball import load_openfootball_season
        schedule = load_openfootball_season(current_season)
        teams = set(schedule["HomeTeam"]) | set(schedule["AwayTeam"])
    except (FileNotFoundError, ValueError):
        if season_teams_current:
            teams = set(season_teams_current)
        elif current_results is not None and len(current_results):
            teams = set(current_results["HomeTeam"]) | set(current_results["AwayTeam"])
        else:
            latest_season = str(hist["Season"].max())
            previous = hist[hist["Season"].astype(str) == latest_season]
            teams = set(previous["HomeTeam"]) | set(previous["AwayTeam"])
    season_teams[current_season] = teams
    all_matches = pd.concat(frames, ignore_index=True, sort=False)
    _, feature_engine = build_feature_table(all_matches, RatingParams(), season_teams=season_teams)
    if feature_engine.season != current_season:
        feature_engine.start_season(current_season, teams)
    latest_match = pd.to_datetime(all_matches["Date"], errors="coerce").max()
    as_of = pd.Timestamp(latest_match).normalize() + pd.Timedelta(days=1)
    today = pd.Timestamp.now().normalize()
    if today > as_of:
        as_of = today
    dc = DixonColes(DixonColesParams(
        FROZEN["dixon_coles"]["half_life_days"], FROZEN["dixon_coles"]["ridge"]
    )).fit(all_matches, as_of=as_of)
    return feature_engine, dc, as_of, all_matches


def _save_bundle(bundle: dict[str, Any]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MODEL_FILE.with_suffix(".joblib.tmp")
    joblib.dump(bundle, tmp)
    tmp.replace(MODEL_FILE)


def _refresh_saved_state(bundle: dict[str, Any], hist: pd.DataFrame,
                         current_results: pd.DataFrame) -> dict[str, Any]:
    """Refresh Elo/form/Poisson state after new results without retraining classifiers."""
    metadata = dict(bundle["metadata"])
    season = str(current_results["Season"].iloc[0]) if len(current_results) and "Season" in current_results.columns else current_season_label()
    feature_engine, dc, as_of, all_matches = _build_current_state(hist, current_results, season)
    metadata.update({
        "current_season": season,
        "current_results_signature": _data_signature(current_results),
        "state_includes_current_season_matches": int(len(current_results)),
        "state_as_of": str(as_of.date()),
        "state_refreshed_at": pd.Timestamp.now(tz="UTC").isoformat(),
    })
    engine = ProductionEngine(bundle["engine"].models, dc, feature_engine, as_of, metadata)
    refreshed = {"metadata": metadata, "engine": engine}
    _save_bundle(refreshed)
    return refreshed


def train_production_engine(historical: pd.DataFrame, current_results: pd.DataFrame | None = None,
                            season_teams_current: list[str] | None = None, save: bool = True) -> dict[str, Any]:
    """Fit the frozen v2.5 recipe on complete seasons and prime ratings with current-season results."""
    hist = historical.copy()
    hist["Date"] = pd.to_datetime(hist["Date"])
    last_complete = str(hist["Season"].max())
    current_season = (str(current_results["Season"].iloc[0]) if current_results is not None and len(current_results) and "Season" in current_results.columns else current_season_label())
    feature_engine, dc, as_of, all_matches = _build_current_state(hist, current_results, current_season, season_teams_current)
    table, _ = build_feature_table(hist, RatingParams())
    models = _fit_models(table, last_complete)         # supervised fit uses complete seasons only
    train_rows = table[(table["Season"] >= "2016-17") & (table["Season"] <= last_complete)]
    metadata = {
        "version": VERSION, "prediction_recipe_version": "2.5.0", "evaluation_basis": "V2.5 frozen 760-match holdout; V3.0 live-state changes not yet independently evaluated.", "current_season": current_season, "sklearn_version": sklearn.__version__, "xgboost_version": xgboost.__version__,
        "model_name": "Elo/Logistic/RF/XGBoost classifiers", "ensemble_name": ENSEMBLE_NAME,
        "ml_probability_weight": len(ML_MODELS) / len(MODEL_ORDER), "poisson_probability_weight": len(GOAL_MODELS) / len(MODEL_ORDER),
        "home_advantage_factor": None,
        "ensemble_members": list(MODEL_ORDER), "ensemble_weights": {n: 1 / len(MODEL_ORDER) for n in MODEL_ORDER},
        "feature_columns": FEATURE_COLUMNS, "rating_params": RatingParams().to_dict(), "frozen_hyperparameters": FROZEN,
        "training_matches": int(len(hist)), "supervised_training_rows": int(len(train_rows)),
        "historical_data_signature": _data_signature(hist),
        "current_results_signature": _data_signature(current_results if current_results is not None else pd.DataFrame()),
        "training_start": str(hist["Date"].min().date()), "training_end": str(hist["Date"].max().date()),
        "partial_current_season_results_excluded_from_training": True,
        "state_includes_current_season_matches": int(len(current_results)) if current_results is not None else 0,
        "state_as_of": str(as_of.date()), "state_refreshed_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "validation_period": ["2022-23", "2023-24"], "test_period": ["2024-25", "2025-26"], "test_matches": 760,
        "test_metrics": _test_metrics_for_ui(), "disclaimer": DISCLAIMER,
    }
    bundle = {"metadata": metadata, "engine": ProductionEngine(models, dc, feature_engine, as_of, metadata)}
    if save:
        _save_bundle(bundle)
    return bundle


def load_or_train_model(historical: pd.DataFrame | None = None, current_results: pd.DataFrame | None = None) -> dict[str, Any]:
    """Load V3 state; refit classifiers only when full historical training data changes."""
    from src.data_loader import load_historical_matches, load_current_season_results
    from src.data_sources.openfootball import load_openfootball_season
    hist = historical if historical is not None else load_historical_matches()
    if current_results is None:
        season = current_season_label()
        season_dir = RAW_DATA_DIR / season_directory_name(season)
        if season == "2026-27":
            season_dir = RAW_CURRENT_DIR
        refreshed_results = season_dir / "match_results.csv"
        if refreshed_results.exists():
            current_results = pd.read_csv(refreshed_results)
            current_results["Date"] = pd.to_datetime(current_results["Date"], errors="coerce")
            current_results["Season"] = season
        else:
            current_results = load_current_season_results()
            if len(current_results):
                current_results = current_results.assign(Season=season)
        try:
            schedule = load_openfootball_season(season)
            current_results = known_current_results(schedule, current_results, season=season)
        except FileNotFoundError:
            if len(current_results):
                current_results["Season"] = season
    bundle = None
    if MODEL_FILE.exists():
        try:
            bundle = joblib.load(MODEL_FILE)
        except Exception:            # corrupt/incompatible artifact -> retrain rather than crash
            bundle = None
    if bundle is not None:
        meta = bundle.get("metadata", {})
        compatible = (
            meta.get("version") == VERSION
            and meta.get("current_season") == current_season_label()
            and meta.get("training_matches") == len(hist)
            and meta.get("historical_data_signature") == _data_signature(hist)
            and meta.get("sklearn_version") == sklearn.__version__
            and meta.get("xgboost_version") == xgboost.__version__
        )
        if compatible:
            if (meta.get("current_results_signature") == _data_signature(current_results)
                    and meta.get("state_includes_current_season_matches") == len(current_results)):
                return bundle
            # Current results change after a matchday: refresh chronological state only.
            # The supervised classifiers still use the exact same complete historical data.
            return _refresh_saved_state(bundle, hist, current_results)
    return train_production_engine(hist, current_results)
