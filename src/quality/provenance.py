"""Provenance manifest: where every data file came from, what it holds and when it was retrieved.

``retrieved_at`` is only filled when a real record exists (the refresh ledger, or a column inside the file);
otherwise it is null -- never the file's modification time, which only reflects copying.
Run:  python -m src.quality.provenance            -> Data/provenance/manifest.json
      python -m src.quality.provenance --verify   -> re-hash every recorded file and report mismatches
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, PROJECT_ROOT, RAW_CURRENT_DIR

OUT = DATA_DIR / "provenance" / "manifest.json"

SOURCES = [
    # (glob relative to Data/, source, url, licence, kind)
    ("Raw/match_results/season-*.csv", "Football-Data.co.uk", "https://www.football-data.co.uk/englandm.php", "free, non-commercial, credit requested", "historical results + match statistics"),
    ("Raw/openfootball/*.txt", "OpenFootball england", "https://github.com/openfootball/england", "CC0", "fixtures/results cross-check"),
    ("Raw/xg/fpl_team_match_xg.csv", "FPL API via vaastav/Fantasy-Premier-League (Opta xG)", "https://github.com/vaastav/Fantasy-Premier-League", "MIT (archive); underlying FPL data is unofficial", "team match xG, 2022-23 GW16 onward"),
    ("Processed/statsbomb_pl_2015_16_xg.csv", "StatsBomb Open Data", "https://github.com/statsbomb/open-data", "StatsBomb open data agreement: attribution required", "match xG 2015-16"),
    ("Raw/2026_27/fpl_players_full_2026_27.csv", "FPL API bootstrap-static", "https://fantasy.premierleague.com/api/bootstrap-static/", "unofficial public endpoint", "player season totals, status, news"),
    ("Raw/2026_27/fpl_live_players.csv", "FPL API bootstrap-static", "https://fantasy.premierleague.com/api/bootstrap-static/", "unofficial public endpoint", "player snapshot (earlier extraction)"),
    ("Raw/2026_27/schedule_2026_27.csv", "FPL API fixtures", "https://fantasy.premierleague.com/api/fixtures/", "unofficial public endpoint", "fixtures and results"),
    ("Raw/2026_27/match_results_2026_27.csv", "FPL API fixtures (derived)", "https://fantasy.premierleague.com/api/fixtures/", "unofficial public endpoint", "completed results"),
    ("Raw/2026_27/current_standings_2026_27.csv", "derived from completed results", None, "n/a", "league table"),
    ("Raw/additional_statistics/*.csv", "FBref-derived 2025/26 statistics (supplied with the project)", None, "unknown: supplied snapshot", "player statistics 2025/26"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _describe(path: Path) -> dict:
    info = {"rows": None, "date_min": None, "date_max": None, "retrieved_at_in_file": None}
    if path.suffix == ".csv":
        try:
            df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
        except Exception:
            return info
        info["rows"] = int(len(df))
        for c in ("Date", "kickoff", "date"):
            if c in df.columns:
                d = pd.to_datetime(df[c], errors="coerce")
                if d.notna().any():
                    info["date_min"], info["date_max"] = str(d.min().date()), str(d.max().date())
                break
        if "Source" in df.columns:  # per-row origin, e.g. primary FPL rows vs OpenFootball fallback rows
            info["row_sources"] = {str(k): int(v) for k, v in df["Source"].fillna("unknown").value_counts().items()}
        for c in ("extracted_at", "fetched_at"):
            if c in df.columns and df[c].notna().any():
                info["retrieved_at_in_file"] = str(df[c].dropna().iloc[0])
                break
    elif path.suffix == ".txt":
        info["rows"] = sum(1 for _ in path.open(encoding="utf-8", errors="ignore"))
    return info


def build() -> dict:
    ledger = {}
    try:
        ledger = json.loads((RAW_CURRENT_DIR / "refresh_status.json").read_text())
    except Exception:
        pass
    entries = []
    for pattern, source, url, licence, kind in SOURCES:
        for path in sorted(DATA_DIR.glob(pattern)):
            d = _describe(path)
            entries.append({"file": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"), "source": source, "url": url, "licence": licence,
                            "kind": kind, "sha256": sha256(path), "bytes": path.stat().st_size, **d})
    return {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "note": "retrieved_at_in_file is read from the data itself; null means no retrieval time was recorded for that file. "
                    "Live-source fetch times are in Data/Raw/2026_27/refresh_status.json.",
            "live_refresh_ledger": {k: {"fetched_at": v.get("fetched_at"), "source_data_through": v.get("source_data_through"), "status": v.get("status")}
                                    for k, v in ledger.get("sources", {}).items()},
            "schedule_fallback": ledger.get("schedule_fallback"),
            "files": entries}


def verify(manifest_path: Path = OUT) -> dict:
    """Integrity check: every recorded file still exists and still has the recorded size and SHA-256."""
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    missing, changed = [], []
    for e in m.get("files", []):
        path = PROJECT_ROOT / e["file"]
        if not path.exists():
            missing.append(e["file"])
        elif path.stat().st_size != e["bytes"] or sha256(path) != e["sha256"]:
            changed.append(e["file"])
    return {"files": len(m.get("files", [])), "missing": missing, "changed": changed, "ok": not missing and not changed}


if __name__ == "__main__":
    import sys
    if "--verify" in sys.argv:
        result = verify()
        print(json.dumps(result, indent=2))
        sys.exit(0 if result["ok"] else 1)
    m = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(len(m["files"]), "files recorded ->", OUT)
