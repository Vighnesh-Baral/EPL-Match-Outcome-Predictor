"""Train and save the PitchIQ V3.0 production model.

    python -m src.train            # V3.0 production model (frozen V2.5 classifier recipe)
    python -m src.train --legacy   # retrain the archived V2.4 Random Forest + Poisson model

The V2.5 classifier recipe and hyper-parameters remain frozen pending a fresh
chronological V3 evaluation. This command trains on complete historical seasons
and primes live state with verified results from the detected current season.
"""
from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", action="store_true", help="retrain the archived v2.4 model instead")
    args = parser.parse_args()
    if args.legacy:
        from src.historical_model import train_and_save_model
        bundle = train_and_save_model()
        print(json.dumps(bundle["metadata"], indent=2, default=str)[:2000])
        return
    import pandas as pd
    from src.data_loader import load_current_season_results, load_historical_matches
    from src.data_sources.openfootball import load_openfootball_season
    from src.engine.production import MODEL_FILE, known_current_results, train_production_engine
    from src.season import current_season_label

    season = current_season_label()
    repo_log = load_current_season_results() if season == "2026-27" else pd.DataFrame()
    current = known_current_results(load_openfootball_season(season), repo_log, season=season)
    bundle = train_production_engine(load_historical_matches(), current)
    meta = bundle["metadata"]
    print(f"Saved {MODEL_FILE}")
    print(f"  version {meta['version']} | members {meta['ensemble_members']}")
    print(f"  supervised rows {meta['supervised_training_rows']} | state primed with {meta['state_includes_current_season_matches']} known verified {meta['current_season']} results")


if __name__ == "__main__":
    main()
