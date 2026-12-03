"""Single source of truth for the evaluation metrics shown in the app.

Metrics are read from ``reports/v25/test_results.json`` at request time -- not baked into the
model artifact -- so a retrain on another machine can never silently produce blank values.
If the report is missing the API says so explicitly (``available: false`` plus a reason); it never
fabricates numbers.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from src.config import REPORTS_DIR

REPORT = REPORTS_DIR / "v25" / "test_results.json"
ENSEMBLE_NAME = "PitchIQ v2.5 Ensemble"
REQUIRED = ("accuracy", "log_loss", "brier", "home_recall", "draw_recall", "away_recall")


def load_evaluation() -> dict:
    if not REPORT.exists():
        return {"available": False, "reason": f"Evaluation report not found at {REPORT.name}. Run: python -m src.engine.final_eval",
                "metrics": [], "test_matches": None, "generated_at": None}
    try:
        data = json.loads(REPORT.read_text(encoding="utf-8"))
        rows = []
        for name, m in data["metrics"].items():
            if name.startswith("Always-home"):
                continue
            missing = [k for k in REQUIRED if m.get(k) is None]
            if missing:
                raise ValueError(f"metric {name!r} lacks {missing}")
            production = "production recipe" in name
            rows.append({"model": ENSEMBLE_NAME if production else name.replace("  <- production recipe", ""),
                         "is_production": production, "accuracy": m["accuracy"], "log_loss": m["log_loss"],
                         "brier_score": m["brier"], "rps": m.get("rps"), "macro_f1": m.get("macro_f1"),
                         "home_recall": m["home_recall"], "draw_recall": m["draw_recall"], "away_recall": m["away_recall"]})
        if not any(r["is_production"] for r in rows):
            raise ValueError("no production ensemble row in the report")
        stamp = datetime.fromtimestamp(REPORT.stat().st_mtime, tz=timezone.utc).replace(microsecond=0).isoformat()
        return {"available": True, "reason": None, "metrics": rows, "test_matches": data.get("n_matches"),
                "test_seasons": data.get("test_seasons"), "generated_at": stamp}
    except Exception as exc:
        return {"available": False, "reason": f"Evaluation report could not be read: {exc}", "metrics": [], "test_matches": None,
                "generated_at": None}
