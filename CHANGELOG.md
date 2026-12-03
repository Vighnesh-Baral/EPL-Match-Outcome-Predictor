# Changelog

## 2.5.1 — Intelligent Upgrade
Baseline preserved on branch `baseline/v2.5-user-upload` (tag `baseline-v2.5-upload`); work is on `feature/intelligent-upgrade`.
UI design language, typography, colours, navigation and the no-floating-navigation layout are unchanged.

### Added
- **Automated ingestion** (`src/ingestion/`): FPL `bootstrap-static` + `fixtures` (primary) and OpenFootball (cross-check / fallback dates).
  Strict validation (20 clubs, 380 unique fixtures, 19 home + 19 away per club, scores only on finished fixtures), standings derived from finished
  fixtures, per-team invariants, cross-source score check, regression guard (a complete table is never replaced by a partial/older one),
  staged transactional publish with rollback, post-publish verification through the app's own loaders, and a per-source status ledger
  (`Data/Raw/2026_27/refresh_status.json`) holding real fetched-at / data-through / last-success / error values (null when unknown).
- **Refresh paths**: CLI (`python -m src.ingestion.refresh`), `POST /api/refresh` (60 s cooldown, optional `PITCHIQ_REFRESH_TOKEN`),
  *Refresh now* button, scheduled GitHub Actions workflow (3-hourly + 30-minute weekend windows, `workflow_dispatch` with skip flags,
  commits only validated changes) and a CI workflow (tests + production build).
- **APIs**: `GET /api/data-status`, `GET /api/players` (filters, evidence-aware), richer `/api/teams/{club}`, fixture dates/kick-offs on matchday items.
- **UI** (existing components and palette): Source status panel on Overview, sidebar status reflecting real ingestion state, team component
  breakdown (performance vs squad, confidence), position-specific player table with sub-ratings, confidence and evidence basis (evidence-based players by default).
- **Ratings** (`src/ratings/`): evidence-weighted position-specific player ratings and measured-reliability team ratings
  (see `reports/v25/RATING_METHODOLOGY.md`).
- **Experiments** (`src/engine/experiments.py`): pre-registered xG-proxy and squad-availability candidates with a one-shot test guard;
  historical FPL archive module (`src/data_sources/fpl_history.py`).
- **Tests**: 82 total = the 40 existing + 42 new (ingestion, ratings, API, experiments), plus a schema-faithful FPL payload generator (`tests/fpl_factory.py`).

### Changed
- Season simulator, matchday predictor and loaders follow the data (any matchday, schedule-driven) instead of a hard-coded "Matchday 10 snapshot".
- Team ratings: top team now 90.4 (was 83.0, with Brighton rated above league leaders Arsenal). The old method mixed within-league percentiles with a
  decaying hand-set 15% prior; the prior weight is now measured (k/(n+k)), so the one existing test asserting the old cap was rewritten to assert the measured relationship.
- Player ratings: 47% of players previously carried an unmeasured default of 50; none do now, and each rating states its basis and confidence.
- Model Performance metrics come from `reports/v25/test_results.json` at request time with an explicit availability status.
- Club alias added (`Sheffield Utd`).

### Fixed
- Blank Model Performance values: metrics were baked into the model artifact at training time and came out empty if the report was missing during a retrain.
- The season simulator rejected any standings other than exactly Matchday 10.
- Misleading "Unmatched New Signing" label shown on established players.

### Measured results
- Model accuracy / log loss / Brier are unchanged from V2.5 (50.0% / 1.0091 / 0.6046 on 760 matches): the two improvement candidates were **not adopted**
  (selection-window gains 0.0003-0.0009 against the 0.002 pre-registered threshold, with opposite signs across seasons). No improvement is claimed.
  The final test window was not used for any candidate.

### Not verified / open
- The FPL endpoints were unreachable from the build environment; the live path is tested with schema-faithful synthetic payloads only.
  Run *Refresh now* or the workflow once to confirm against the real API.
- Squad quality (35% of the team rating) cannot be backtested.
- Until the first FPL refresh, the 2026/27 table is the supplied matchday snapshot and some played matches have no stored scores.
- The visual check of the UI (screenshots of Overview, Team, Player, Model Performance) was done before an environment reset, on identical front-end code;
  after the rebuild the front end was re-built and API-tested but not re-screenshotted.
