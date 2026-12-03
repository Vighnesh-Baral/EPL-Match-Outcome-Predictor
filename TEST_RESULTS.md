# PitchIQ 2.5.1 — test results

Generated 2026-12-03 10:32 UTC in a clean environment (Python 3.12, pandas 2.3, scikit-learn 1.9, XGBoost 3.x, Node 22).

## Backend test suite

`python -m pytest -v` → **82 passed in 36.08s**

| Test module | Tests | Passed |
|---|---|---|
| tests/test_api_v251.py | 9 | 9 |
| tests/test_data_sources.py | 9 | 9 |
| tests/test_experiments.py | 5 | 5 |
| tests/test_ingestion.py | 17 | 17 |
| tests/test_prototype.py | 14 | 14 |
| tests/test_ratings.py | 11 | 11 |
| tests/test_v25_engine.py | 17 | 17 |

New in 2.5.1: `test_ingestion.py`, `test_ratings.py`, `test_api_v251.py` and `test_experiments.py` (the 40 pre-existing tests all still pass;
one of them, the prior-season-weight assertion, was rewritten because the 15% hand-set cap it encoded was replaced by a measured weight — see CHANGELOG).

## Build and integration

- `python -m compileall app src tests`: ok
- `npm run build` (Vite production build): ok
- Headless-browser check of Overview (status panel), Team, Player and Model Performance pages: rendered with no page errors; Model Performance shows populated metrics.

## API smoke test (FastAPI TestClient against the shipped data)

```
from starlette.testclient import TestClient as TestClient  # noqa
GET  /api/health                                                  200 0.8s
GET  /api/overview                                                200 0.0s
GET  /api/data-status                                             200 0.0s
GET  /api/teams                                                   200 0.0s
GET  /api/teams/Arsenal                                           200 0.0s
GET  /api/players?limit=5                                         200 0.0s
GET  /api/matchdays                                               200 0.0s
GET  /api/matchday/11                                             200 0.2s
GET  /api/matchday/38                                             200 0.2s
GET  /api/h2h?home_team=Arsenal&away_team=Liverpool               200 0.0s
GET  /api/table-prediction?simulations=1000                       200 5.2s
GET  /                                                            200 0.0s
GET  /matchday                                                    200 0.0s
GET  /table                                                       200 0.0s
POST /api/predict (Arsenal v Liverpool) 200 {'home_win': 58.38, 'draw': 22.58, 'away_win': 19.04} {'date': '2027-02-06', 'kickoff': '15:00'}
POST /api/predict same team -> 400 | unknown club -> 400
```

## Not covered

- The FPL endpoints are unreachable from the build environment; the live path is tested with schema-faithful synthetic payloads (`tests/fpl_factory.py`).
- The GitHub Actions workflows were validated as YAML but not executed.

## Individual tests


### tests/test_api_v251.py
- ✓ `test_data_status_never_invents_timestamps`
- ✓ `test_overview_reports_actual_evaluation_metrics`
- ✓ `test_missing_or_corrupt_evaluation_report_is_explicit_not_blank`
- ✓ `test_metrics_do_not_depend_on_the_model_artifact`
- ✓ `test_manual_refresh_is_token_guarded_and_rate_limited`
- ✓ `test_players_endpoint_filters_and_has_no_blank_ratings`
- ✓ `test_team_detail_exposes_component_breakdown_and_roster_ratings`
- ✓ `test_matchday_fixtures_carry_dates_when_known`
- ✓ `test_simulator_follows_the_schedule_not_a_hard_coded_matchday`

### tests/test_data_sources.py
- ✓ `test_layout_v_parses_scores_unscored_and_aliases`
- ✓ `test_layout_mid_handles_year_rollover_and_july_restart`
- ✓ `test_count_guard_raises_when_fixtures_are_skipped`
- ✓ `test_openfootball_agrees_with_football_data_for_every_historical_match`
- ✓ `test_current_season_schedule_is_complete_and_consistent`
- ✓ `test_football_data_download_splits_results_and_odds`
- ✓ `test_football_data_rejects_malformed_files`
- ✓ `test_fpl_bootstrap_parsing_and_validation`
- ✓ `test_statsbomb_aggregation_excludes_shootouts_and_other_events`

### tests/test_experiments.py
- ✓ `test_xg_proxy_is_off_by_default_and_does_not_change_baseline_features`
- ✓ `test_xg_features_ignore_own_result_and_future_shots`
- ✓ `test_squad_features_use_only_earlier_fixtures`
- ✓ `test_final_test_stage_refuses_to_run_twice`
- ✓ `test_stored_selection_result_follows_the_preregistered_rule`

### tests/test_ingestion.py
- ✓ `test_fpl_names_normalise_to_the_20_configured_clubs`
- ✓ `test_complete_schedule_passes_validation_and_counts_are_right`
- ✓ `test_incomplete_or_duplicated_schedules_are_rejected[<lambda>-380]`
- ✓ `test_incomplete_or_duplicated_schedules_are_rejected[<lambda>-Duplicate]`
- ✓ `test_missing_club_and_bad_scores_are_rejected`
- ✓ `test_player_table_validation`
- ✓ `test_standings_are_derived_correctly_and_pass_invariants`
- ✓ `test_regression_guard_blocks_older_standings`
- ✓ `test_cross_source_conflicts_are_counted`
- ✓ `test_successful_refresh_publishes_all_files_and_status`
- ✓ `test_failed_refresh_keeps_the_last_valid_snapshot_and_last_success_time`
- ✓ `test_partial_data_never_replaces_a_more_complete_table`
- ✓ `test_invalid_schedule_from_the_api_is_rejected`
- ✓ `test_publish_is_rolled_back_when_post_write_verification_fails`
- ✓ `test_score_conflict_with_openfootball_blocks_the_candidate`
- ✓ `test_status_ledger_starts_honest_when_never_refreshed`
- ✓ `test_readable_error_messages`

### tests/test_prototype.py
- ✓ `test_current_data_integrity`
- ✓ `test_recency_weights_follow_user_priority`
- ✓ `test_same_date_matches_do_not_leak_into_each_other`
- ✓ `test_historical_feature_set_is_complete_and_finite`
- ✓ `test_probabilities_sum_to_100_and_have_both_model_branches`
- ✓ `test_h2h_returns_only_pair_meetings_and_is_model_feature`
- ✓ `test_api_health_and_prediction`
- ✓ `test_same_team_prediction_rejected`
- ✓ `test_2026_27_brighton_arsenal_result_is_in_h2h`
- ✓ `test_previous_season_prior_is_visible_and_bounded`
- ✓ `test_matchday_predictor_returns_all_ten_fixtures`
- ✓ `test_table_predictor_simulates_a_complete_38_match_season`
- ✓ `test_matchday_and_table_pages_are_served`
- ✓ `test_matchday_list_contains_every_round_11_to_38`

### tests/test_ratings.py
- ✓ `test_no_placeholder_default_ratings`
- ✓ `test_every_rating_states_its_evidence_basis`
- ✓ `test_goalkeepers_have_no_outfield_subratings`
- ✓ `test_prior_join_covers_all_mapped_players`
- ✓ `test_more_minutes_at_the_same_per90_gives_a_more_extreme_rating_and_higher_confidence`
- ✓ `test_no_minutes_means_price_only_and_zero_confidence`
- ✓ `test_reference_variance_components_are_measured_and_sane`
- ✓ `test_team_scale_is_realistic_and_not_forced`
- ✓ `test_team_rating_tracks_current_results`
- ✓ `test_component_breakdown_is_exposed_with_confidence`
- ✓ `test_winsorisation_bounds_squad_components`

### tests/test_v25_engine.py
- ✓ `test_features_ignore_own_result_and_future`
- ✓ `test_features_call_does_not_mutate_state`
- ✓ `test_same_day_fixtures_do_not_inform_each_other`
- ✓ `test_feature_table_finite_and_complete`
- ✓ `test_missing_shot_stats_are_skipped_not_imputed`
- ✓ `test_protocol_windows_are_disjoint_and_ordered`
- ✓ `test_rolling_origin_trains_only_on_the_past`
- ✓ `test_log_loss_brier_rps_known_values`
- ✓ `test_metrics_reject_bad_probabilities`
- ✓ `test_paired_bootstrap_detects_clear_difference`
- ✓ `test_reliability_table_counts_all_rows`
- ✓ `test_score_matrix_is_a_distribution_and_dc_keeps_normalisation`
- ✓ `test_dixon_coles_uses_only_matches_before_as_of_and_ranks_strength`
- ✓ `test_production_predictions_are_valid_and_unmodified`
- ✓ `test_home_advantage_is_learned_and_symmetric_fixture_favours_home`
- ✓ `test_production_is_deterministic`
- ✓ `test_stored_test_results_match_a_fresh_recomputation`
