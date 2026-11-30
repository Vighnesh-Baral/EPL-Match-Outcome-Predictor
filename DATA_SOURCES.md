# Data sources, licences and coverage (V2.5 historical + V3.0.1 refresh)

| Source | What is used | Licence / terms | Status in this build |
|---|---|---|---|
| **Football-Data.co.uk** | 4,180 historical results 2015-16 to 2025-26 with shots, shots on target, corners, fouls, cards (already in `Data/Raw/match_results/`) | Free for non-commercial use; credit requested | Local files used. `src/data_sources/football_data.py` can download seasons and store bookmaker odds separately; **not run live** (host unreachable from the build sandbox), covered by mocked tests. The shipped CSVs contain no odds, so no bookmaker benchmark is reported. |
| **OpenFootball** (`openfootball/england`) | Historical fixtures/results; current-season fixture and result cross-check | CC0 / public domain | Secondary current-season source. The V3 refresh writes `fixtures_openfootball.csv` and `match_results_openfootball.csv`; it does not replace canonical standings because its current-season result coverage is incomplete. |
| **StatsBomb Open Data** | Real xG for Premier League 2015-16 (380 matches) | StatsBomb Open Data User Agreement: **attribution required** ("Data provided by StatsBomb") | Downloaded and aggregated (`Data/Processed/statsbomb_pl_2015_16_xg.csv`). Only one of the 11 seasons has xG, so it is used only to validate shots-based features (`reports/v25/xg_validation.json`), not as a model input. |
| **FPL API** (`fantasy.premierleague.com/api/`) | `bootstrap-static/` player and club data; `fixtures/` full 380-fixture schedule and completed scorelines | Public, no-key endpoint; unofficial/undocumented API with no compatibility guarantee | Canonical V3 source for current fixtures/results and derived league standings after full schedule/club/score-integrity checks. Player snapshot records its extraction timestamp. |
| FPL historical archive (`vaastav/Fantasy-Premier-League`, MIT) | Would enable backtestable player-strength features | MIT | **Not integrated.** See limitations. |

## Coverage and gaps (stated, not hidden)
- Before the first successful V3 fixture refresh, the repository only had 60 of the first 100 played 2026/27 matches at match level. Those partial results must not be used to derive league points; the trusted Matchday-10 standings remain the fallback.
- After a successful V3 refresh, the canonical current-season fixture/results table is built from the FPL `fixtures/` endpoint. It requires 380 unique fixtures, 20 clubs, 19 home and 19 away matches per club, final/provisional score consistency and cross-checks against overlapping OpenFootball results. If validation fails, the last verified table and fixtures are retained.
- FPL's `finished_provisional` results are included when the fixture has a scoreline; live/incomplete fixtures are excluded from league standings.
- FBref advanced team statistics (shots, shots on target, possession, goalkeeper and defensive metrics) remain at the **2026-11-04** snapshot. The no-key FPL feed refreshes player metrics and fixture-derived results/standings, but does not refresh those advanced club metrics.
- StatsBomb Open Data has real Premier League xG for only 2015/16 in the integrated archive; xG is not a current-season model input.
- No lineup, injury or suspension data exists in the free sources used here.


## V3.0.1 automated refresh (free-tier only)

| Source / service | Data or function | Cost and operating notes |
|---|---|---|
| **FPL `bootstrap-static/`** | Current player roster, minutes, goals, assists, xG/xA/xGI, ICT, prices and availability flags | Public no-key endpoint; undocumented and not guaranteed as a permanent API contract |
| **FPL `fixtures/`** | All 380 current-season fixtures, kickoff, status and scorelines | Public no-key endpoint; canonical source for current-season fixtures/results in V3.0.1 |
| **OpenFootball** | Secondary schedule and overlapping score cross-check | CC0/public domain; not used alone to calculate the current league table |
| **GitHub Actions** | Daily scheduled refresh at 23:17 UTC (04:47 IST) and manual workflow dispatch | Uses the repository's free Actions allowance; the job writes snapshots only after validation |
| **Repository CSV snapshots** | Last known-good canonical schedule, results, standings and player data | No hosted database or paid scheduler required |

The refresh validates fixture identity (380 unique home/away pairings), all 20 clubs,
19 home and 19 away fixtures per club, available kickoff/event mapping, and completed
scorelines. It compares any overlapping completed OpenFootball results with FPL.
If FPL's bootstrap team table has populated match totals, derived MP/W/D/L/points
are also checked against it; if those fields are zero/unavailable, standings are
derived from the completed fixture scorelines and that independent check is marked
unavailable. Failed validation leaves the previous canonical table and fixture
files untouched. The API exposes `/api/data-health` with the canonical refresh
status and the separate FBref advanced-stat snapshot date.

Player/team ratings preserve the V2.5 composite team-score scale. The richer FPL
per-90 player index is an input to the descriptive squad components; it is not
injected into H/D/A probabilities because historical player data is not yet
integrated for leakage-safe walk-forward evaluation.

**Known freshness boundary:** FPL player and fixture-derived league data can update
through the free scheduled feed. FBref advanced club metrics remain at 2026-11-04
until a free, permitted source with equivalent shot/possession/goalkeeping coverage
is integrated. Do not interpret the V3.0.1 team score as though every underlying
advanced metric were refreshed to the latest matchday.

**Cost boundary:** no paid football API, database, or scheduler is introduced.
GitHub Actions is subject to its free usage allowance. No automatic paid-tier
upgrade is configured.
