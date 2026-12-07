"""Small OpenF1 (https://openf1.org) client with on-disk caching, throttling and retries.

FastF1 can no longer load timing data without an F1TV subscription (the
livetiming server returns 401), so the pipeline reads the same underlying
timing feed through the free OpenF1 API instead.
"""

from __future__ import annotations

import gzip
import json
import logging
import time
from pathlib import Path

import requests

BASE_URL = "https://api.openf1.org/v1"
# 422 is normally a bad request, but OpenF1 also returns it, intermittently, for very
# large responses (e.g. a whole race of car_data), so it is retried too.
RETRY_STATUSES = {422, 429, 500, 502, 503, 504}

log = logging.getLogger(__name__)


class OpenF1Client:
    """GET wrapper. The free tier allows ~30 requests/minute, hence the 2.1 s spacing."""

    def __init__(self, cache_dir: Path, min_interval: float = 2.1,
                 max_retries: int = 6, timeout: float = 120.0):
        self.cache_dir = Path(cache_dir)
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self._http = requests.Session()
        self._http.headers["User-Agent"] = "cs3654-f1-lap-analytics"
        self._last_request = 0.0

    def get(self, endpoint: str, *, use_cache: bool = True, **params) -> list[dict]:
        """Return the records for ``endpoint`` filtered by ``params`` (empty list if none)."""
        path = self._cache_path(endpoint, params)
        if use_cache and path.exists():
            with gzip.open(path, "rt") as f:
                return json.load(f)

        records = self._fetch(endpoint, params)
        if use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with gzip.open(tmp, "wt") as f:
                json.dump(records, f)
            tmp.replace(path)
        return records

    def _cache_path(self, endpoint: str, params: dict) -> Path:
        key = "_".join(f"{k}={params[k]}" for k in sorted(params)) or "all"
        return self.cache_dir / endpoint / f"{key}.json.gz"

    def _fetch(self, endpoint: str, params: dict) -> list[dict]:
        url = f"{BASE_URL}/{endpoint}"
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

            try:
                resp = self._http.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                delay = 2 ** attempt
                log.warning("%s %s failed (%s); retrying in %ss", endpoint, params, exc, delay)
                time.sleep(delay)
                continue

            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:          # OpenF1's "No results found."
                return []
            if resp.status_code in RETRY_STATUSES:
                delay = float(resp.headers.get("Retry-After", 2 ** attempt))
                log.warning("%s %s -> HTTP %s; retrying in %ss",
                            endpoint, params, resp.status_code, delay)
                time.sleep(delay)
                continue
            resp.raise_for_status()

        raise RuntimeError(f"OpenF1 request failed after {self.max_retries} attempts: "
                           f"{endpoint} {params}")
