# Changelog


## Vercel deployment readiness (unreleased)
- Read-only deployment mode (`VERCEL=1` or `PITCHIQ_READ_ONLY=1`): scheduler off, manual refresh disabled, 8-hour freshness window. See `DEPLOY_VERCEL.md`.
- Rating-cache and model-save writes no longer fail a request on a read-only disk.
- `refresh-data.yml` retrains and commits the V2.5 model when new results arrive, so deployed data and model stay in sync.
- `requirements.txt`: exact scikit-learn/XGBoost pins; CPU-only XGBoost on Linux (bundle 584 MB -> 318 MB). Added `.python-version`, `.vercelignore`.
- Data connection panel hides "Refresh now" when manual refresh is unavailable. No prediction or rating changes.

## 2.7.0 — release stabilisation (production model unchanged: V2.5, 2.5.0)
- Retired the obsolete V3 refresh: `src/refresh.py` (could not import; nothing in the app used it) and the nightly
  `.github/workflows/pitchiq-data-refresh.yml` that ran it. The six tests that targeted removed V3 APIs were replaced by
  `tests/test_refresh_pipeline.py`, which covers the active pipeline. Active refresh retained: `src.ingestion.refresh`,
  the in-app automatic scheduler (`src/ingestion/auto_refresh.py`) and `.github/workflows/refresh-data.yml`.
- FPL-offline fallback fixed: OpenFootball can no longer overwrite a last-known-good FPL kick-off (including rescheduled and
  FPL-postponed fixtures). Disagreements are recorded as source conflicts in `refresh_status.json` → `schedule_fallback`; only rows
  that never came from FPL take fallback dates and are tagged `openfootball_fallback`; the schedule is flagged stale until FPL returns.
  `/api/data-status` exposes `schedule_fallback`.
- Test isolation: `tests/conftest.py` disables automatic refresh, redirects derived rating caches to a temp dir and fails the run if any
  test changes `Data/Raw` or `Data/History`. OpenFootball's cache is written inside the refresh store being used, never to the real one
  from a temporary store.
- Provenance manifest records per-row schedule sources and the fallback state; `python -m src.quality.provenance --verify` re-hashes every file.
- Homepage League coverage card: "2026 / 27 season snapshot" → "Premier League coverage" (text only).

## 2.7.0 — pre-deployment fixes and branding (production model unchanged: V2.5, 2.5.0)
- Matchday Predictor forecasts only fixtures that have not kicked off. Each fixture is classified as completed, awaiting result
  (marked completed without a score), live, postponed, unscheduled, past kick-off awaiting update, or upcoming (`src/matchday_status.py`).
  Matchday states: completed / partial / upcoming / unavailable; `/api/matchday/{n}` lists the fixtures it did not forecast and why.
- PL Stats reconciliation reports clubs with live or unconfirmed matches as pending instead of failing (player totals move during a match).
- `/api/model-version` adds the release (PitchIQ 2.7.0) and can no longer fail because of experimental V2.6 data; the experimental
  endpoint returns 503 if its modules are unavailable instead of crashing.
- V2.7 experiments now prepare data through the quality layer (`src/v27/data.py`: cleaned view + quarantine log). Re-run result is
  identical to the previous one (the single quarantined match is outside the development window).
- Dynamic team-strength history marks Midfield_Control/Goalkeeping with the date they last changed and `current=false` when no shot data
  supports them; Team intelligence states that the goalkeeping input is a fixed FBref snapshot.
- Public branding: browser title "PitchIQ", favicon from the existing PitchIQ mark, no version numbers on any page; the top-right
  season chip and profile circle removed; duplicate status UI injected by `pitchiq-automation-ui.js` no longer loaded (React is the one implementation).
- Homepage cards open their own pages (Match predictor, Team intelligence, Player intelligence) instead of always Overview;
  workspace pages have URLs (`#/match-predictor` ...) so direct links, refresh and the back button work.
- Homepage hero: removed the green status dot and the "2026/27 DATA SNAPSHOT" label (season-independent branding).
- Internal metadata: VERSION.txt, package.json, FastAPI and README report 2.7.0; model identifiers unchanged.
- Tests updated to derive expectations from the refreshed data (no hard-coded matchday), to accept legitimately unrated players and
  incomplete rated squads (the flag must match the role counts exactly), and to check the served bundle is the V2.5 artifact.

## V2.7 UI refinements
- Sidebar: LEAGUE above ANALYSIS; bottom-left Data Connection box removed (backend refresh/monitoring untouched).
- Removed the header `Snapshot` date and the `LAST DATA SNAPSHOT` card.
- PL Facts: `Source cited` badge (only shown when a fact has a source link); headlines 700, descriptions 400.
- Matchday predictor: all 38 matchdays; completion derived from fixture statuses/results (`src/matchday_status.py`, `GET /api/matchday-status`); concluded matchdays show the required message.
- Earlier broader redesign reverted. Tests: `tests/test_v27_ui.py`.

## 2.7.0 — Data intelligence and football analytics (production prediction engine unchanged: V2.5)

Full report: `reports/v27/V27_REPORT.md`.

### Added
- `src/quality`: read-only data audit, non-destructive cleaning with quarantine, provenance manifest (`Data/provenance`).
- PL Stats and PL Facts: `src/stats`, `src/facts`, `Data/Reference/pl_facts_curated.json`, API `/api/pl-stats`, `/api/pl-facts`,
  `/api/data-provenance`, and two new sidebar sections in the React app (existing navigation and design untouched).
- `src/v27`: dynamic team strength (attack, defence, shot-based control, goalkeeping), append-only
  `Data/History/team_strength_snapshots.csv` and `availability_log.csv` (refreshed after each successful data refresh;
  failures there cannot break a refresh); `/api/availability`, `/api/team-strength-history`.
- `tests/test_v27.py` (19 tests).

### Changed
- Player ratings no longer use price: thin samples shrink to the position average; players with <45 evidenced minutes are Unrated.
  Team strength shown in the UI moves (up to ~10 points); match probabilities do not depend on it.
- Dynamic-strength prediction candidate: tiny development-window gain (log loss -0.0008), not adopted.

## 2.6.0-exp — Match-prediction engine challenger (branch `feature/model-v2.6`; production unchanged)

**Outcome: no V2.6 candidate passed validation. V2.5 remains the production model; no accuracy improvement is claimed.**
Full report: `reports/v26/V26_EVALUATION_REPORT.md`.

### Added
- `src/v26/`: 28-day walk-forward evaluation (leakage assertions on every fit, holdout guard), extended metrics
  (per-class precision/recall, confusion matrix, reliability, ECE, draw AUC, per-season/per-team, week-block paired bootstrap),
  candidate team features, goal-Poisson / Dixon-Coles variants, a hierarchical draw model, nested ensemble weighting and calibration,
  pre-registered selection and acceptance rules, and an opt-in challenger predictor.
- Real match-level xG from the FPL/Opta archive (`Data/Raw/xg/fpl_team_match_xg.csv`, 1,384 fixtures from Dec 2022, mapping verified
  against every official score). Too short a history to validate; documented, not used in production.
- `src/model_version.py`; production prediction responses now include `model_version: "2.5.0"` and `model_status: "production"` (additive).
- API: `GET /api/model-version`, `POST /api/experimental/v26/predict` (labelled `2.6.0-exp`, not used by the UI).
- `tests/test_v26.py` (15 tests).

### Measured
- Development (2017-18…2020-21): best candidate improved log loss by 0.0052 over V2.5 under the same protocol.
- Validation (2021-22…2023-24, pre-registered): it was **worse** by 0.0012 (95% interval −0.0024…+0.0051), worse Brier and calibration,
  better in 1 of 3 seasons. Rejected. The holdout and 2026/27 windows were not opened.
- New feature groups, a dedicated draw model and post-hoc calibration did not improve out-of-sample log loss in development.

## 2.5.1 — Local automation and provenance update

### Added
- Local FastAPI scheduler: FPL fixtures/results refresh every 3 hours, or every 30 minutes inside a matchday window (3 hours before first kickoff through 3 hours after the last kickoff).
- Startup and dashboard-visit catch-up when the primary FPL fixtures feed is stale; scheduler retries after a cooldown and works independently of GitHub Actions.
- Cross-process refresh lock, cache invalidation after successful ingestion, and rollback cleanup for files first introduced by a failed transaction.
- Compact Overview data-connection card and a full seven-source provenance ledger in Model Performance, with source classification, timestamps, coverage, record counts and purpose.
- Data-health summary, scheduler state and last successful primary FPL pull in the data-status API.

### Fixed
- Partial fallback refreshes no longer make stale primary FPL data appear fresh to the scheduler or in the Overview's last-success timestamp.
- Static snapshot dates and evaluation report generation times are distinguished from live-source pull timestamps.

### Verification
- 91 Python tests passed across the test modules; Python compilation and the runtime UI helper's JavaScript syntax check passed.
- Local API smoke test returned all seven source rows and served the new UI helper.
- The Vite production build was not recompiled in this environment because frontend dependencies were unavailable and package-registry access failed; the Python-launcher runtime helper was tested separately.
- Live FPL network refresh was not executed from this environment; the new scheduler will perform startup catch-up against FPL when run locally with network access.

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
