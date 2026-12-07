# PitchIQ V2.7 — Data Intelligence & Football Analytics

**Headline:** V2.7 adds data-quality tooling, PL Stats and PL Facts sections, dynamic team-strength history, an availability log and evidence-only player ratings.
**The production prediction engine is unchanged: V2.5 (2.5.0).** No candidate demonstrated a reliable out-of-sample improvement, and none was tuned against the protected holdout.

## 1. What is production-ready and what is experimental

| Component | Status | Notes |
|---|---|---|
| V2.5 match prediction engine | **Production (unchanged)** | Probabilities do not read any V2.7 rating (tested: perturbing team strength leaves them identical). |
| Data audit, non-destructive cleaning, provenance manifest | Production-ready | Read-only on raw data; quarantine table instead of repairs. |
| PL Stats (`/api/pl-stats`, sidebar section) | Production-ready | Computed from the verified FPL feed, with a goals reconciliation check. |
| PL Facts (`/api/pl-facts`, sidebar section) | Production-ready, with caveat | 25 cited records plus 11 computed facts; 11 are machine-checked against local results, the rest are quoted from the cited page and labelled "source-cited". |
| Player ratings (no price) | Production-ready | 495 rated, 184 explicitly *Unrated*. |
| Team strength shown in the UI (`Overall_Team_Strength`) | Changed, display only | Moves up to 10.6 points for some clubs (section 4). |
| Dynamic strength snapshots (`Data/History/team_strength_snapshots.csv`) | Production-ready as a history; **experimental as a predictor** | Midfield and goalkeeping components frozen at end of 2025/26 (no shot data in the 2026/27 feed). |
| Availability log (`Data/History/availability_log.csv`) | Production-ready, prospective only | Cannot be backfilled; starts 2026-12-06. |
| Dynamic-strength prediction candidate | **Experimental, not adopted** | Section 5. |
| Early vs lineup-confirmed predictions | **Not built** | No free source of confirmed lineups; the data does not support it. |

## 2. Data quality (`python -m src.quality.audit`, report `data_quality_audit.md`)
- 4,180 historical matches (2015-16…2025-26) cross-checked against a second source (OpenFootball): scores agree.
- **One genuine defect:** Newcastle–West Ham, 2021-08-15, has 9 shots on target from 8 shots. The cleaning layer sets those two shot fields to missing (quarantined in `data_quarantine.csv`); the raw file is untouched and no value is invented. It has a negligible effect on any model (one row).
- Current-season files: the stale `match_results.csv` and `fixtures.csv` (60 rows each) are superseded by the 137-match `match_results_2026_27.csv`; flagged, not deleted.
- **Leakage test (behavioural):** rewriting every result after 2017-08-11 changed none of the 54 features on or before that date.
- Provenance: `Data/provenance/manifest.json` records source, URL, licence, sha256, rows and date range for 34 files; `retrieved_at_in_file` is only set when the file really states it.

## 3. Player and match intelligence
- **FPL fields** (minutes, starts, goals, assists, xG, xA, xGC, clean sheets, saves, defensive contribution, per-90, status, news, chance of playing) were already collected; V2.7 uses them for PL Stats, ratings and availability.
- **Availability:** FPL's own `status`, `news` and `chance_of_playing` are logged on every refresh, append-only, with the fetch timestamp (`/api/availability`). These are FPL flags, not official team news.
- **xG:** real match-level xG exists only from Dec 2022 to 2025-26 (1,384 fixtures, FPL/Opta) — too short to validate; there is no team match-level xG for 2026/27 in this version. Player-level 2026/27 xG/xA comes from FPL.
- **Lineups and substitutes:** no free, reliable source of confirmed lineups was found. Nothing was fabricated; confirmed-lineup predictions are not offered.

## 4. Player ratings and team strength: before and after
- V2.5.1 shrank thin samples toward a **price-implied** expectation (184 of 679 players were rated by price alone). V2.7 removes price entirely: thin samples shrink toward the position average with low confidence, and players with under 45 evidenced minutes get **null ratings** ("Unrated", confidence 0).
- Result: 495 rated (202 current+2025/26, 129 current only, 71 prior only, 93 limited evidence) and 184 unrated.
- Squad selection uses rated players only; depth coverage uses the real roster size, so unrated backups are treated as missing evidence rather than weak depth. 8 of 20 clubs now have a thin rated bench (`Squad_Selection_Complete = False`).
- Effect on `Overall_Team_Strength` (spearman with previous 0.95): Liverpool 74.3→66.9, Newcastle 41.7→36.0, Fulham 33.4→44.0, Hull 37.0→46.1 (full table: `team_strength_before_after.csv`). Price had been propping up expensive squads. Spearman of strength vs current points is 0.896 (was 0.895).
- **Caveat:** with only 13 matchdays played, many ratings still rest on a few hundred minutes; the confidence column is the honest guide.

## 5. Prediction experiment (development window only, 2017-18…2020-21)
Question fixed before running: do dynamic strength features (opponent-adjusted attack/defence, shot-based control, goalkeeping, implied expected goals) improve the V2.5 ensemble under 28-day walk-forward refits?

| Variant | Ensemble log loss | Δ vs V2.5 (95% week-block CI) | Seasons better |
|---|---|---|---|
| V2.5 | 0.9653 | — | — |
| goals-only dynamic ratings | 0.9652 | −0.0001 (−0.0005, +0.0003) | 2/4 |
| all components | 0.9646 | −0.0008 (−0.0014, −0.0001) | 4/4 |

Brier −0.0006; draw AUC 0.5852 vs 0.5851 (draws still not separable).
**Verdict: not adopted.** The gain is 0.08% of log loss, two variants were tried, the lower bound of the interval is ~0, and it is far below the noise seen on the real holdout. The validation window was consumed by V2.6 and the holdout is protected, so neither was touched. The only defensible next step is a pre-registered prospective test on 2026/27 matches as they are played.

## 6. Tests
`tests/test_v27.py` (19 tests): audit and leakage, non-destructive cleaning, manifest hashes, price-independence of ratings, unrated handling, dynamic-feature leakage (changing a day's results cannot change its features), season carry, missing shot data, append-only/idempotent histories, refresh-hook failure isolation, tie-aware ranking, stats reconciliation, facts sourcing, API failure and recovery, and V2.5 compatibility.
Full suite: 120 passed, 8 failed. The 8 failures predate V2.7 (data advanced to matchday 13: hard-coded matchday/row-count assumptions and a version-string test); `test_v3_dynamic_ratings.py` has a pre-existing import error and was excluded. V2.7 changed three existing assertions in `test_ratings.py`/`test_api_v251.py` because price-implied ratings no longer exist.

## 7. Limitations
- PL Facts curated records are quoted from cited pages and can go stale; each carries an "as of". Computed facts cover 2015-16 onward only.
- Midfield "control" is a shot-based proxy (no free possession data).
- Availability history starts now; there is no historical availability to test its predictive value.
- The frontend bundle was rebuilt with Vite; old bundles were kept in `app/static/assets`.
