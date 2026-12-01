"""Post-publish verification: the app's own loaders must accept the newly written files."""
from __future__ import annotations


def verify_live_files() -> None:
    from src.data_loader import load_current_players
    from src.season_simulator import load_current_standings, load_remaining_fixtures
    load_current_standings()
    load_remaining_fixtures()
    load_current_players()
