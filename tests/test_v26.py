"""V2.6 tests: walk-forward leakage guards, holdout guard, candidate features, draw model, nested
stacking/calibration, block bootstrap, real-xG table, pre-registration and version identifiers."""
import json

import numpy as np
import pandas as pd
import pytest

from src.engine.metrics import per_match_log_loss
from src.v26 import acceptance
from src.v26.calibration import nested_calibrate
from src.v26.candidates import DrawOverlay
from src.v26.evaluate import paired_block_bootstrap, summary
from src.v26.protocol import (DEV_SEASONS, HOLDOUT_SEASONS, REFIT_DAYS, VAL_SEASONS, HoldoutAccessError, refit_dates,
                              walk_forward)
from src.v26.stacking import nested_stack
from src.v26.team_features import EXTRA_COLUMNS, build_extra_table


def _toy_table(seasons=("2016-17", "2017-18", "2018-19"), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    teams = [f"T{i}" for i in range(6)]
    for s in seasons:
        start = pd.Timestamp(f"{s[:4]}-08-10")
        for k in range(30):
            h, a = rng.choice(teams, 2, replace=False)
            hg, ag = int(rng.poisson(1.5)), int(rng.poisson(1.1))
            rows.append({"Date": start + pd.Timedelta(days=7 * k), "Season": s, "HomeTeam": h, "AwayTeam": a,
                         "FTHG": hg, "FTAG": ag, "y": 0 if hg > ag else (1 if hg == ag else 2),
                         "HS": 12.0, "AS": 10.0, "HST": 4.0, "AST": 3.0})
    return pd.DataFrame(rows)


def test_windows_are_disjoint_and_ordered():
    assert max(DEV_SEASONS) < min(VAL_SEASONS) < max(VAL_SEASONS) < min(HOLDOUT_SEASONS)
    assert not set(DEV_SEASONS) & set(VAL_SEASONS)


def test_walk_forward_trains_strictly_on_the_past_and_refits():
    table = _toy_table()
    seen = []

    def fp(train, block, season):
        seen.append((train["Date"].max(), block["Date"].min(), len(train)))
        return np.tile([0.45, 0.27, 0.28], (len(block), 1))

    out = walk_forward(table, ("2017-18", "2018-19"), fp)
    assert len(out) == 60
    assert all(tmax < bmin for tmax, bmin, _ in seen)
    assert len(seen) > 2                           # refit inside a season, not once per season
    sizes = [n for *_, n in seen]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]   # completed matches join training only after they are played
    gaps = np.diff([b for _, b, _ in seen if b.year == 2017][:3])
    assert all(g >= pd.Timedelta(days=REFIT_DAYS) for g in gaps)


def test_walk_forward_refuses_holdout_and_prospective_seasons():
    table = _toy_table(("2016-17", "2024-25"))
    with pytest.raises(HoldoutAccessError):
        walk_forward(table, ("2024-25",), lambda tr, b, s: np.tile([1 / 3] * 3, (len(b), 1)))
    with pytest.raises(HoldoutAccessError):
        walk_forward(table, ("2026-27",), lambda tr, b, s: None)


def test_walk_forward_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        walk_forward(_toy_table(), ("2017-18",), lambda tr, b, s: np.tile([0.5, 0.5, 0.5], (len(b), 1)))


def test_refit_dates_are_at_least_refit_days_apart():
    d = refit_dates(_toy_table()[lambda t: t["Season"] == "2017-18"])
    assert all((b - a).days >= REFIT_DAYS for a, b in zip(d[:-1], d[1:]))


def test_extra_features_ignore_own_and_future_results_and_same_day():
    t = _toy_table(("2016-17",))
    base = build_extra_table(t).set_index(["Date", "HomeTeam", "AwayTeam"])
    k = 15
    changed = t.copy()
    changed.loc[k:, ["FTHG", "FTAG", "HS", "HST"]] = [9, 0, 40.0, 20.0]
    after = build_extra_table(changed).set_index(["Date", "HomeTeam", "AwayTeam"])
    key = list(base.index)
    np.testing.assert_allclose(base.loc[key[: k + 1], EXTRA_COLUMNS].to_numpy(), after.loc[key[: k + 1], EXTRA_COLUMNS].to_numpy())
    assert not np.allclose(base.loc[key[k + 1:], EXTRA_COLUMNS].to_numpy(), after.loc[key[k + 1:], EXTRA_COLUMNS].to_numpy())
    # two fixtures on the same day must not see each other's result
    same = t.copy()
    same.loc[1, "Date"] = same.loc[0, "Date"]
    s1 = build_extra_table(same)
    same.loc[0, ["FTHG", "FTAG"]] = [7, 0]
    s2 = build_extra_table(same)
    np.testing.assert_allclose(s1[EXTRA_COLUMNS].iloc[:2].to_numpy(), s2[EXTRA_COLUMNS].iloc[:2].to_numpy())


def test_draw_overlay_sums_to_one_and_keeps_home_away_ratio_without_boosting():
    base = np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6]])
    pd_ = np.array([0.25, 0.31])
    out = DrawOverlay.combine(base, pd_)
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    np.testing.assert_allclose(out[:, 1], pd_)
    np.testing.assert_allclose(out[:, 0] / out[:, 2], base[:, 0] / base[:, 2])


def _oos_frame(seasons=("2017-18", "2018-19", "2019-20"), n=400, seed=1, sharp=1.0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        logits = rng.normal(size=(n, 3)) * sharp
        p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y = np.array([rng.choice(3, p=pi) for pi in p])
        d = pd.date_range(f"{s[:4]}-08-10", periods=n, freq="D")
        rows.append(pd.DataFrame({"Date": d, "Season": s, "HomeTeam": [f"H{i}" for i in range(n)], "AwayTeam": "A",
                                  "y": y, "p_H": p[:, 0], "p_D": p[:, 1], "p_A": p[:, 2]}))
    return pd.concat(rows, ignore_index=True)


def test_nested_stacking_and_calibration_use_only_earlier_seasons():
    good, bad = _oos_frame(seed=1), _oos_frame(seed=1)
    bad[["p_H", "p_D", "p_A"]] = 1 / 3
    _, w = nested_stack([good, bad], ["good", "bad"], 0.0)
    assert w["2017-18"] == {"good": 0.5, "bad": 0.5}          # nothing earlier to learn from
    assert w["2019-20"]["good"] > 0.9
    flipped = good.copy()
    flipped.loc[flipped["Season"] == "2019-20", "y"] = 1      # change the season being predicted ...
    _, w2 = nested_stack([flipped, bad], ["good", "bad"], 0.0)
    assert w2["2019-20"] == w["2019-20"]                      # ... its weights must not move
    c1, info = nested_calibrate(good, "temperature")
    c2, _ = nested_calibrate(flipped, "temperature")
    assert info["2017-18"] == {"identity": True}
    np.testing.assert_allclose(c1[["p_H", "p_D", "p_A"]].to_numpy(), c2[["p_H", "p_D", "p_A"]].to_numpy())
    np.testing.assert_allclose(c1[["p_H", "p_D", "p_A"]].sum(axis=1), 1.0)


def test_block_bootstrap_detects_a_clear_difference_and_is_zero_for_identical_frames():
    a = _oos_frame(sharp=1.5)
    b = a.copy()
    same = paired_block_bootstrap(a, b)
    assert same["log_loss_diff"] == 0 and same["log_loss_ci95"] == [0.0, 0.0]
    b[["p_H", "p_D", "p_A"]] = 1 / 3
    r = paired_block_bootstrap(a, b)
    assert r["log_loss_diff"] < 0 and r["log_loss_ci95"][1] < 0 and r["p_a_better_log_loss"] > 0.99
    assert r["n_week_blocks"] < r["n"]


def test_acceptance_rule_rejects_small_or_inconsistent_gains():
    v25 = {"brier": 0.56, "ece_mean": 0.02, "ece_draw": 0.01}
    paired = {"log_loss_diff": -0.0015, "seasons_a_better": 3, "n_seasons": 3, "p_a_better_log_loss": 0.95}
    assert not acceptance.accept({"brier": 0.559, "ece_mean": 0.02, "ece_draw": 0.01}, v25, paired, True)["accepted"]
    paired = {"log_loss_diff": -0.003, "seasons_a_better": 1, "n_seasons": 3, "p_a_better_log_loss": 0.95}
    assert not acceptance.accept({"brier": 0.559, "ece_mean": 0.02, "ece_draw": 0.01}, v25, paired, True)["accepted"]
    paired = {"log_loss_diff": -0.003, "seasons_a_better": 3, "n_seasons": 3, "p_a_better_log_loss": 0.95}
    assert acceptance.accept({"brier": 0.559, "ece_mean": 0.02, "ece_draw": 0.01}, v25, paired, True)["accepted"]
    assert not acceptance.accept({"brier": 0.559, "ece_mean": 0.02, "ece_draw": 0.01}, v25, paired, False)["accepted"]


def test_stored_validation_follows_preregistration_and_the_rule():
    from src.v26.data import OUT_DIR
    from src.v26.protocol import file_sha256
    prereg_path, val_path = OUT_DIR / "preregistration.json", OUT_DIR / "validation.json"
    if not val_path.exists():
        pytest.skip("validation not run")
    prereg, val = json.loads(prereg_path.read_text()), json.loads(val_path.read_text())
    assert prereg["written_utc"] < val["run_utc"]
    assert val["preregistration_sha256"] == file_sha256(prereg_path)
    assert val["candidate"] == prereg["candidate"] and val["seasons"] == list(VAL_SEASONS)
    recomputed = acceptance.accept(val["candidate_report"]["overall"], val["v25_walk_forward_report"]["overall"],
                                   val["paired_candidate_minus_v25"], val["fit_log"]["all_train_before_block"])
    assert recomputed["accepted"] == val["decision"]["accepted"]
    assert val["fit_log"]["all_train_before_block"] is True
    assert not (OUT_DIR / "holdout.json").exists() or val["decision"]["accepted"]   # holdout only for an accepted candidate


def test_real_xg_table_is_exact_and_outside_the_development_window():
    from src.v26.xg import OUT_FILE, load
    if not OUT_FILE.exists():
        pytest.skip("xG table not built")
    x = load()
    assert not x.duplicated(["Date", "HomeTeam", "AwayTeam"]).any()
    assert x["Season"].min() >= "2022-23" and (x[["xG_home", "xG_away"]] >= 0).all().all()
    assert set(x.groupby("Season").size().loc[["2023-24", "2024-25", "2025-26"]]) == {380}


def test_version_identifiers_keep_production_on_v25_unless_accepted():
    from src.model_version import PRODUCTION_VERSION, version_info
    info = version_info()
    assert info["production"]["version"] == PRODUCTION_VERSION == "2.5.0"
    exp = info["experimental"]
    assert exp["version"] == "2.6.0-exp" and exp["status"].startswith("experimental")
    if not exp["accepted"]:
        assert exp["status"] == "experimental-rejected" and exp["failed_checks"]


def test_production_api_is_backward_compatible_and_versioned():
    from fastapi.testclient import TestClient
    import app.main as main
    client = TestClient(main.app)
    body = client.post("/api/predict", json={"home_team": "Arsenal", "away_team": "Chelsea"}).json()
    for key in ("home_team", "away_team", "probabilities", "predicted_outcome", "expected_goals", "model", "model_components",
                "component_probabilities", "model_probabilities", "training", "model_disclaimer"):
        assert key in body
    assert body["model_version"] == "2.5.0" and body["model_status"] == "production"
    assert abs(sum(body["probabilities"].values()) - 100) < 1e-6
    mv = client.get("/api/model-version").json()
    assert mv["production"]["version"] == "2.5.0"


def test_experimental_endpoint_is_labelled_and_separate():
    from fastapi.testclient import TestClient
    import app.main as main
    client = TestClient(main.app)
    body = client.post("/api/experimental/v26/predict", json={"home_team": "Arsenal", "away_team": "Chelsea"}).json()
    assert body["model_version"] == "2.6.0-exp" and body["production"] is False
    assert abs(sum(body["probabilities"].values()) - 100) < 1e-6
    assert client.post("/api/experimental/v26/predict", json={"home_team": "Arsenal", "away_team": "Arsenal"}).status_code == 400
