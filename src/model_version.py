"""Model-version identifiers shared by the production (V2.5) and experimental (V2.6) prediction paths.

Production responses carry ``model_version = PRODUCTION_VERSION`` and ``model_status = "production"``.
Anything produced by ``src/v26`` carries ``EXPERIMENTAL_VERSION`` and a non-production status, so the two
can never be confused.  The V2.6 status is read from the stored validation result, never hard-coded.
"""
from __future__ import annotations

import json
from typing import Any

from src.config import REPORTS_DIR

RELEASE_VERSION = "2.7.0"          # PitchIQ application release (internal metadata only)
PRODUCTION_VERSION = "2.5.0"       # production prediction model; unchanged since V2.5
PRODUCTION_STATUS = "production"
EXPERIMENTAL_VERSION = "2.6.0-exp"
V26_VALIDATION_FILE = REPORTS_DIR / "v26" / "validation.json"


def v26_status() -> dict[str, Any]:
    try:
        result = json.loads(V26_VALIDATION_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"version": EXPERIMENTAL_VERSION, "status": "experimental-unevaluated", "accepted": False,
                "reason": "No V2.6 validation result is available."}
    decision = result.get("decision", {})
    accepted = bool(decision.get("accepted"))
    failed = [k for k, c in decision.get("checks", {}).items() if not c.get("pass")]
    return {"version": EXPERIMENTAL_VERSION, "status": "experimental-accepted" if accepted else "experimental-rejected",
            "accepted": accepted, "candidate": result.get("candidate"), "validation_seasons": result.get("seasons"),
            "validation_log_loss_diff_vs_production": result.get("paired_candidate_minus_v25", {}).get("log_loss_diff"),
            "failed_checks": failed, "evaluated_utc": result.get("run_utc"),
            "report": "reports/v26/V26_EVALUATION_REPORT.md"}


def version_info() -> dict[str, Any]:
    """Never fails because of experimental code: the production identity is reported even if V2.6 data is absent."""
    try:
        experimental = v26_status()
    except Exception as exc:  # malformed validation file: report, do not break the endpoint
        experimental = {"version": EXPERIMENTAL_VERSION, "status": "experimental-unavailable", "accepted": False,
                        "reason": f"V2.6 validation result could not be read: {exc.__class__.__name__}"}
    return {"release": {"name": "PitchIQ", "version": RELEASE_VERSION},
            "production": {"version": PRODUCTION_VERSION, "status": PRODUCTION_STATUS,
                           "description": "V2.5 seven-model equal-weight ensemble"},
            "experimental": experimental}
