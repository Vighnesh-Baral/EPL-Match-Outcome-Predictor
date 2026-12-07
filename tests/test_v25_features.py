"""Regression tests for the active PitchIQ production feature engine.

The old historical_model module remains as a V2.4 compatibility module. These
tests target the V2.5/V3 production engine that the API actually serves.
"""
import numpy as np
import pandas as pd

from src.engine.features import FEATURE_COLUMNS, build_feature_table
from src.engine.models import outcome_probs_from_scores, score_matrix
from src.engine.production import load_or_train_model


def test_production_feature_set_is_complete_and_pre_match():
    matches = pd.DataFrame([
        {"Date": "2024-08-17", "Season": "2024-25", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "FTHG": 2, "FTAG": 0, "HST": 5, "AST": 2},
        {"Date": "2024-08-17", "Season": "2024-25", "HomeTeam": "Liverpool", "AwayTeam": "Everton", "FTHG": 1, "FTAG": 1, "HST": 4, "AST": 3},
        {"Date": "2024-08-24", "Season": "2024-25", "HomeTeam": "Arsenal", "AwayTeam": "Liverpool", "FTHG": 3, "FTAG": 1, "HST": 6, "AST": 4},
    ])
    features, _ = build_feature_table(matches)
    assert set(FEATURE_COLUMNS).issubset(features.columns)
    assert np.isfinite(features[FEATURE_COLUMNS].to_numpy()).all()
    assert features.loc[0, "elo_home"] == 1500.0
    assert features.loc[1, "elo_home"] == 1500.0
    assert features.loc[2, "elo_home"] > 1500.0


def test_scoreline_model_produces_normalised_outcome_probabilities():
    joint = score_matrix(np.array([1.5, 0.8]), np.array([1.2, 1.4]), rho=-0.08)
    assert np.allclose(joint.sum(axis=(1, 2)), 1.0)
    probabilities = outcome_probs_from_scores(joint)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert (probabilities > 0).all()


def test_served_model_bundle_is_the_frozen_v25_production_model():
    """The served artifact is V2.5 (the abandoned V3 bundle is not served); the API reports it as 2.5.0."""
    from src.engine.production import MODEL_FILE
    from src.model_version import PRODUCTION_VERSION
    bundle = load_or_train_model()
    metadata = bundle["metadata"]
    assert MODEL_FILE.name == "pitchiq_v25.joblib"
    assert metadata["version"] == "2.5" and PRODUCTION_VERSION == "2.5.0"
    assert metadata["ensemble_name"] == "PitchIQ v2.5 Ensemble"
    assert metadata["test_matches"] == 760
    assert metadata["ensemble_members"] == ["elo_lr", "lr_core", "lr_full", "random_forest", "xgboost", "goal_poisson", "dixon_coles"]
    assert np.isclose(sum(metadata["ensemble_weights"].values()) if isinstance(metadata["ensemble_weights"], dict) else sum(metadata["ensemble_weights"]), 1.0)
