# Deploying PitchIQ on Vercel

PitchIQ runs on Vercel as one Python function (FastAPI) that also serves the built React app from `app/static`.
Vercel's filesystem is read-only and instances are short-lived, so the deployed app runs in **read-only mode**.
Vercel sets `VERCEL=1` automatically; locally you can test the same mode with `PITCHIQ_READ_ONLY=1`.

## What read-only mode changes

| Local / always-on server | Vercel |
|---|---|
| In-app scheduler pulls FPL data every 3 h (30 min on matchdays) | Off. The GitHub Action refreshes data and commits it; each commit redeploys the site |
| "Refresh now" button, `POST /api/refresh` | Button hidden, endpoint returns 405 |
| Rating CSVs in `Data/Processed` rewritten on use | Write is skipped, results are computed in memory |
| Stale model is retrained and saved | Retrained in memory (about 10 s per cold start) if it ever falls out of sync; the Action keeps it in sync |
| "Data connection" turns stale after one scheduler interval | Stale after 8 hours (`PITCHIQ_STALE_HOURS` overrides) |

Prediction logic, ratings and the UI design are unchanged.

## One-time setup

1. Commit your work and merge it into the default branch (`main`). Scheduled GitHub Actions only run on the default branch, and Vercel's production branch should be the same one.
2. vercel.com → Add New → Project → import the GitHub repo. Leave the framework preset (FastAPI), build command and output directory at their defaults. No environment variables are required.
3. GitHub repo → Settings → Actions → General → Workflow permissions → **Read and write**, so `refresh-data.yml` can commit data.
4. Deploy, then check: `/api/model-version` reports 2.5.0, `/api/health` is OK, Overview shows the Data connection panel without a Refresh button, and a prediction returns.

## How data stays fresh

`.github/workflows/refresh-data.yml` runs every 3 hours (every 30 minutes on weekend afternoons, UTC). It pulls FPL and OpenFootball data, **retrains the V2.5 model if new results arrived**, and commits `Data/Raw/2026_27`, `Data/Raw/openfootball` and `Models/pitchiq_v25.joblib`. Vercel redeploys on every push.

The app loads the saved model only if its recorded match count equals the data's. The Action's retrain step is what keeps them equal. Without it, every cold start would retrain.

## Dependencies

`requirements.txt` pins `scikit-learn==1.9.1` and XGBoost 3.4.1 because the saved model records those versions and is rebuilt if they differ. On Linux the CPU-only `xgboost-cpu` is used: regular `xgboost` 3.x installs a 205 MB GPU library there, which pushes the bundle past Vercel's 500 MB Python limit (584 MB measured with it, 318 MB without). If you change the pins, retrain and commit the model.

## Known limits

- Not yet deployed to a real Vercel project. Confirm on the first preview deployment that `app/static` is served and note the cold-start time.
- `/api/table-prediction` (Monte Carlo season simulation) took about 5 s in testing on a fast machine. Expect it to be slower on a 1 vCPU function.
- The Hobby plan is for non-commercial use and has daily deployment limits. The Action creates up to about 30 deployments on a weekend day (check Vercel's current limits).
- `refresh_status.json` changes on every Action run, so every run creates a commit and a deployment even when no data changed.
