"""Discover sessions and download raw per-session data from OpenF1."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import pandas as pd

from .openf1 import OpenF1Client

log = logging.getLogger(__name__)

# Endpoints needed to build the lap-level table (one request each per session).
SESSION_ENDPOINTS = ("laps", "stints", "weather", "drivers")

# Wait this long after a session ends before ingesting it, so the feed is complete.
SETTLE_TIME = timedelta(hours=12)


def list_sessions(client: OpenF1Client, seasons) -> pd.DataFrame:
    """One row per completed, non-cancelled session in ``seasons``, with meeting info."""
    now = datetime.now(timezone.utc)
    rows = []
    for year in seasons:
        # Never cache the calendar, so new sessions show up on the next build.
        sessions = client.get("sessions", use_cache=False, year=year)
        meetings = {m["meeting_key"]: m
                    for m in client.get("meetings", use_cache=False, year=year)}
        for s in sessions:
            m = meetings.get(s["meeting_key"], {})
            rows.append({
                "session_key": s["session_key"],
                "meeting_key": s["meeting_key"],
                "season": s["year"],
                "event_name": m.get("meeting_name"),
                "circuit": s.get("circuit_short_name"),
                "country": s.get("country_name"),
                "session_type": s["session_name"],      # e.g. "Practice 1", "Race", "Day 2"
                "session_category": s["session_type"],  # "Practice" | "Qualifying" | "Race"
                "is_testing": "testing" in (m.get("meeting_name") or "").lower(),
                "date_start": s["date_start"],
                "date_end": s["date_end"],
                "is_cancelled": s.get("is_cancelled", False),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date_start"] = pd.to_datetime(df["date_start"], utc=True, format="ISO8601")
    df["date_end"] = pd.to_datetime(df["date_end"], utc=True, format="ISO8601")
    done = (~df["is_cancelled"].fillna(False).astype(bool)) & (df["date_end"] < now - SETTLE_TIME)
    skipped = len(df) - int(done.sum())
    if skipped:
        log.info("Skipping %d cancelled or not-yet-finished sessions", skipped)
    return (df[done].drop(columns="is_cancelled")
            .sort_values("date_start").reset_index(drop=True))


def fetch_session(client: OpenF1Client, session_key: int) -> dict[str, list[dict]]:
    """Raw records for every endpoint in SESSION_ENDPOINTS (served from cache when possible)."""
    return {ep: client.get(ep, session_key=session_key) for ep in SESSION_ENDPOINTS}
