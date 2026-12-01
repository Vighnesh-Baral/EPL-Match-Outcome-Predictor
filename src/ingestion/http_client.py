"""Small HTTP layer: retries, browser-like User-Agent, and honest fetch metadata."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

USER_AGENT = ("Mozilla/5.0 (compatible; PitchIQ-refresh/2.5.1; +https://github.com/) "
              "AppleWebKit/537.36 (KHTML, like Gecko)")


@dataclass
class FetchResult:
    url: str
    payload: object                    # parsed JSON (kind="json") or text (kind="text")
    fetched_at: str                    # UTC ISO timestamp of when WE pulled it
    http_last_modified: str | None     # server-reported Last-Modified (ISO) or None; never invented
    status_code: int


class FetchError(RuntimeError):
    pass


def describe_error(url: str, exc: Exception | None) -> str:
    """Short, readable failure reason (full detail stays in the workflow log)."""
    from urllib.parse import urlparse
    host = urlparse(url).netloc or url
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, FetchError):
        return str(exc)[:200]
    if any(k in text for k in ("NameResolution", "ConnectionError", "Max retries", "ConnectTimeout", "ReadTimeout", "Timeout")):
        return f"{host} unreachable (network error or timeout)"
    if "JSONDecodeError" in text or "Expecting value" in text:
        return f"{host} returned a response that is not valid JSON"
    return f"{host}: {text[:160]}"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def fetch(url: str, kind: str = "json", session=None, timeout: int = 30, retries: int = 3, backoff: float = 2.0) -> FetchResult:
    import requests
    client = session or requests
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = client.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT, "Accept": "application/json,text/plain,*/*"})
            if response.status_code >= 400:
                raise FetchError(f"HTTP {response.status_code} from {url}")
            payload = response.json() if kind == "json" else response.text
            modified = None
            header = getattr(response, "headers", {}) or {}
            raw = header.get("Last-Modified") if hasattr(header, "get") else None
            if raw:
                try:
                    modified = parsedate_to_datetime(raw).astimezone(timezone.utc).replace(microsecond=0).isoformat()
                except (TypeError, ValueError):
                    modified = None
            return FetchResult(url, payload, utc_now_iso(), modified, int(response.status_code))
        except Exception as exc:       # network errors, bad JSON, HTTP errors
            last_error = exc
            if attempt < retries - 1:
                time.sleep(backoff * (attempt + 1))
    raise FetchError(describe_error(url, last_error))
