"""Experiment infrastructure: optional features are leak-safe and off by default; the test stage cannot be re-run."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import REPORTS_DIR
from src.data_loader import load_historical_matches
from src.engine import experiments
from src.engine.features import FEATURE_COLUMNS, XG_COLUMNS, RatingParams, build_feature_table


@pytest.fixture(scope="module")
def two_seasons():
    m = load_historical_matches()
    return m[m["Season"].isin(["2015-16", "2016-17"])].sort_values(["Date", "HomeTeam", "AwayTeam"], kind="stable").reset_index(drop=True)


def test_xg_proxy_is_off_by_default_and_does_not_change_baseline_features(two_seasons):
    base, _ = build_feature_table(two_seasons, RatingParams())
    ext, _ = build_feature_table(two_seasons, RatingParams(xg_proxy=True))
    assert not set(XG_COLUMNS) & set(base.columns) and set(XG_COLUMNS) <= set(ext.columns)
    pd.testing.assert_frame_equal(base[FEATURE_COLUMNS], ext[FEATURE_COLUMNS])
    assert np.isfinite(ext[XG_COLUMNS].to_numpy()).all()


def test_xg_features_ignore_own_result_and_future_shots(two_seasons):
    base, _ = build_feature_table(two_seasons, RatingParams(xg_proxy=True))
    k = 400
    alt = two_seasons.copy()
    alt.loc[k:, ["HS", "HST", "AS", "AST", "FTHG"]] = alt.loc[k:, ["HS", "HST", "AS", "AST", "FTHG"]] + 7
    new, _ = build_feature_table(alt, RatingParams(xg_proxy=True))
    upto = base["Date"] <= base.loc[k, "Date"]
    pd.testing.assert_frame_equal(base.loc[upto, XG_COLUMNS], new.loc[upto, XG_COLUMNS])


def _rows():
    recs = []
    for fx, (date, home, away) in enumerate([("2024-08-10", "A", "B"), ("2024-08-17", "B", "A"), ("2024-08-24", "A", "B"),
                                              ("2024-08-31", "B", "A")], start=1):
        for club in ("A", "B"):
            for p in range(14):
                recs.append({"Season": "2024-25", "fixture": fx, "Date": pd.Timestamp(date), "Club": club, "home": home, "away": away,
                             "element": (1000 if club == "A" else 2000) + p, "minutes": 90 if p < 11 else 0, "total_points": 2})
    return pd.DataFrame(recs)


def test_squad_features_use_only_earlier_fixtures():
    from src.data_sources.fpl_history import squad_features
    rows = _rows()
    f = squad_features(rows)
    assert f.loc[0, ["h_core_avail", "a_core_avail"]].isna().all()                 # no history before the first fixtures
    altered = rows.copy()
    altered.loc[altered["fixture"] == 4, ["minutes", "total_points"]] = 0          # corrupt the LAST fixture only
    g = squad_features(altered)
    pd.testing.assert_frame_equal(f.reset_index(drop=True), g.reset_index(drop=True))   # no row depends on its own or later minutes


def test_final_test_stage_refuses_to_run_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "OUT", tmp_path)
    (tmp_path / "experiments_test.json").write_text("{}")
    with pytest.raises(RuntimeError, match="already been run"):
        experiments.run_test(None)


def test_stored_selection_result_follows_the_preregistered_rule():
    r = json.loads((REPORTS_DIR / "v25" / "experiments_selection.json").read_text())
    for name, d in r["decisions"].items():
        should = d["selection_gain"] >= experiments.MIN_GAIN and all(v > 0 for v in d["gain_by_season"].values()) and d["tuning_not_worse"]
        assert d["adopted"] == should, name
    assert r["adopted_candidate"] is None or r["decisions"][r["adopted_candidate"]]["adopted"]
    assert not (REPORTS_DIR / "v25" / "experiments_test.json").exists()           # the test window was not used
