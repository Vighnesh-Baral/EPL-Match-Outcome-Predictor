# PitchIQ 2.7 — data-quality audit

Checks: {'error': 1, 'warning': 12, 'info': 5, 'ok': 11}

| Severity | Area | Check | Detail | Count |
|---|---|---|---|---|
| error | historical 2021-22 | shots_on_target_exceed_shots | impossible: more shots on target than shots — e.g. 2021-08-15 Newcastle West Ham | 1 |
| warning | current 2026-27 schedule | legacy_match_results_csv | match_results.csv holds 60 rows (stale snapshot) while the live file holds 137; the loader reads match_results_2026_27.csv only | 77 |
| warning | current 2026-27 schedule | fixtures_csv_vs_results | fixtures.csv marks 60 fixtures played, live results file has 137 (stale bootstrap file, not used by the live path) | 77 |
| warning | historical 2015-16 | goals_exceed_shots_on_target | goals exceed shots on target (own goals or data error) | 3 |
| warning | historical 2016-17 | goals_exceed_shots_on_target | goals exceed shots on target (own goals or data error) | 3 |
| warning | historical 2017-18 | goals_exceed_shots_on_target | goals exceed shots on target (own goals or data error) | 3 |
| warning | historical 2018-19 | goals_exceed_shots_on_target | goals exceed shots on target (own goals or data error) | 3 |
| warning | historical 2019-20 | goals_exceed_shots_on_target | goals exceed shots on target (own goals or data error) | 2 |
| warning | historical 2021-22 | goals_exceed_shots_on_target | goals exceed shots on target (own goals or data error) | 3 |
| warning | historical 2022-23 | goals_exceed_shots_on_target | goals exceed shots on target (own goals or data error) | 2 |
| warning | historical 2023-24 | goals_exceed_shots_on_target | goals exceed shots on target (own goals or data error) | 3 |
| warning | historical 2024-25 | goals_exceed_shots_on_target | goals exceed shots on target (own goals or data error) | 2 |
| warning | historical 2025-26 | goals_exceed_shots_on_target | goals exceed shots on target (own goals or data error) | 2 |
| info | current FPL players | live_vs_full_snapshot | fpl_live_players.csv has 675 rows, full snapshot 679 (different extraction times) | 4 |
| info | historical | total_rows | 4180 matches across 11 seasons | 4180 |
| info | historical 2019-20 | date_gap | 1 gap(s) over 21 days (international/COVID breaks) |  |
| info | historical 2022-23 | date_gap | 1 gap(s) over 21 days (international/COVID breaks) |  |
| info | match xG (FPL/Opta) | coverage | 1384 fixtures, seasons ['2022-23', '2023-24', '2024-25', '2025-26']; none before 2022-23 (source does not publish it) | 1384 |
| ok | cross-source | football_data_vs_openfootball | 4180 historical results identical in two independent sources |  |
| ok | current 2026-27 schedule | fixture_ids | 380 unique fixture ids |  |
| ok | current 2026-27 schedule | team_mapping | all 20 clubs map to the configured names |  |
| ok | current 2026-27 schedule | scores_vs_status | no issue found |  |
| ok | current 2026-27 schedule | results_file_vs_schedule | 137 completed results identical in both files |  |
| ok | current 2026-27 schedule | standings_vs_results | standings points reproduce from the results file |  |
| ok | current FPL players | duplicate_player_id | no issue found |  |
| ok | current FPL players | club_mapping | no issue found |  |
| ok | current FPL players | player_goals_vs_team_goals | summed player goals + a few own goals reproduce every club's goals |  |
| ok | leakage | future_results_change_past_features | rewriting every result from 2017-08-11 onward changed no feature on or before that date (54 features, 381 matches) |  |
| ok | match xG (FPL/Opta) | duplicates | no issue found |  |
