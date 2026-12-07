# PitchIQ 2.5.1 — automatic refresh and data provenance

## Automatic refresh behaviour

The FastAPI backend owns the local refresh schedule; GitHub Actions is not required for the local application.

- On backend startup, PitchIQ checks the last successful **primary FPL fixtures/results pull** and starts a catch-up refresh if the current interval has elapsed. A partial OpenFootball-only fallback cannot make stale FPL data appear current.
- `/api/overview` and `/api/data-status` perform the same stale-data check, so opening or revisiting the dashboard catches up after downtime.
- The normal interval is three hours.
- During a matchday window (three hours before the earliest scheduled kickoff through three hours after the last kickoff in that matchday), the interval becomes 30 minutes.
- The scheduler checks its due state every 60 seconds while the backend is running.
- When the laptop or backend is stopped, no local job can run. The next startup performs the stale-data catch-up.
- The manual **Refresh now** control remains available.

## Safety controls

- A filesystem lock in `Data/Snapshots/last_valid/.refresh.lock` coordinates refresh work across Uvicorn workers, independent backend processes and the CLI.
- The manual endpoint observes a 60-second cooldown using the shared refresh-status ledger as well as its per-process request guard.
- Automatic retries wait at least ten minutes after a failed attempt by default.
- The snapshot store rolls replaced files back and removes files first introduced by a failed transaction.
- A successful ingestion clears cached team, player, prediction and remaining-fixture data so the next API read uses the new snapshot.

## Environment variables

| Variable | Default | Purpose |
|---|---:|---|
| `PITCHIQ_AUTO_REFRESH_ENABLED` | `1` | Enable or disable the local scheduler |
| `PITCHIQ_REFRESH_INTERVAL_SECONDS` | `10800` | Normal refresh cadence (3 hours) |
| `PITCHIQ_MATCHDAY_REFRESH_INTERVAL_SECONDS` | `1800` | Matchday cadence (30 minutes) |
| `PITCHIQ_REFRESH_POLL_SECONDS` | `60` | How often the scheduler checks whether refresh is due |
| `PITCHIQ_REFRESH_RETRY_SECONDS` | `600` | Minimum wait after an unsuccessful attempt |
| `PITCHIQ_MATCHDAY_WINDOW_BEFORE_HOURS` | `3` | Active window before first kickoff |
| `PITCHIQ_MATCHDAY_WINDOW_AFTER_HOURS` | `3` | Active window after last kickoff |
| `PITCHIQ_REFRESH_TOKEN` | unset | Optional token required by manual refresh endpoint |

## Data provenance in Model Performance

The source ledger is now presented in Model Performance and labels each source as a live feed, cross-check, derived dataset, static snapshot or evaluation artifact. It reports status, last pull, data-through value, record count and purpose from backend metadata. OpenFootball is marked as behind the primary FPL feed when its published result date is older than FPL's data-through date.

Overview retains a compact data-connection card, including connection state, last successful refresh, latest FPL data-through date, completed match count and manual refresh control.

## Frontend files

The maintained React implementation is in `frontend/src/main.jsx` and `frontend/src/styles.css`. The checked-in Python launcher also serves `app/static/index.html`; `app/static/pitchiq-automation-ui.js` applies the corresponding compact Overview/source-ledger UI to the currently checked-in production bundle. When Node dependencies are available, rebuild the normal Vite bundle with:

```bash
cd frontend
npm ci
npm run build
```

The React source and production runtime helper implement the same source grouping and status semantics.
