"""PitchIQ V2.6 (experimental challenger).

Everything here is additive: V2.5 code in ``src/engine`` is imported, never modified.
Production predictions stay on V2.5 unless a V2.6 candidate passes the pre-registered
acceptance rule in ``src/v26/acceptance.py`` (see reports/v26/).
"""
MODEL_VERSION_PRODUCTION = "2.5.0"
MODEL_VERSION_EXPERIMENTAL = "2.6.0-exp"
