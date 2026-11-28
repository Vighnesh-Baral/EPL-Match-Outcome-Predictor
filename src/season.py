"""Season utilities shared by ingestion and model code.

The Premier League season is treated as August through May. The helper is
date-aware so scheduled ingestion does not remain pinned to 2026/27.
"""
from __future__ import annotations

from datetime import date, datetime


def current_season_label(on_date: date | datetime | None = None) -> str:
    """Return the season label for a date, e.g. 2026-27.

    Dates in January-July belong to the season that began the previous August.
    """
    value = on_date or date.today()
    if isinstance(value, datetime):
        value = value.date()
    start_year = value.year if value.month >= 8 else value.year - 1
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def season_directory_name(season: str) -> str:
    """Convert 2026-27 to the repository's 2026_27 directory convention."""
    if len(season) != 7 or season[4] != "-":
        raise ValueError(f"Invalid season label: {season!r}")
    start, end = season.split("-", 1)
    if not (start.isdigit() and end.isdigit()):
        raise ValueError(f"Invalid season label: {season!r}")
    if int(end) != (int(start) + 1) % 100:
        raise ValueError(f"Invalid consecutive season label: {season!r}")
    return f"{start}_{end}"
