"""Build the processed lap dataset.

Usage (from the repo root):
    python -m pipeline.build                              # all seasons, laps only
    python -m pipeline.build --seasons 2024 2025
    python -m pipeline.build --telemetry Race Qualifying  # also aggregate car telemetry
    python -m pipeline.build --telemetry Race --telemetry-seasons 2025  # telemetry for 2025 races only

Raw OpenF1 responses are cached under data/cache/, so re-runs only download
new sessions and an interrupted build picks up where it stopped.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import pandas as pd

from . import config
from .clean import clean_laps, session_laps
from .features import add_features
from .ingest import fetch_session, list_sessions
from .openf1 import OpenF1Client
from .telemetry import session_telemetry

log = logging.getLogger("pipeline.build")


def build(seasons, telemetry_sessions=(), session_types=None, telemetry_seasons=None) -> pd.DataFrame:
    client = OpenF1Client(config.CACHE_DIR)
    sessions = list_sessions(client, seasons)
    if session_types:
        sessions = sessions[sessions["session_type"].isin(session_types)]
    log.info("%d sessions to process", len(sessions))

    frames = []
    started = time.monotonic()
    for i, meta in enumerate(sessions.to_dict("records"), 1):
        raw = fetch_session(client, meta["session_key"])
        laps = session_laps(meta, raw)
        if not laps.empty:
            laps["session_key"] = meta["session_key"]
            frames.append(laps)
        log.info("[%d/%d] %s %s - %s: %d laps (%.0fs elapsed)", i, len(sessions),
                 meta["season"], meta["event_name"], meta["session_type"],
                 len(laps), time.monotonic() - started)

    df = add_features(clean_laps(pd.concat(frames, ignore_index=True)))

    if telemetry_sessions:
        df = _add_telemetry(client, df, telemetry_sessions, telemetry_seasons)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.LAPS_PATH, index=False)
    sessions.to_parquet(config.SESSIONS_PATH, index=False)
    report = build_report(df, sessions)
    config.REPORT_PATH.write_text(json.dumps(report, indent=2, default=str))
    log.info("Wrote %s (%d laps, %d clean)", config.LAPS_PATH, report["laps"], report["clean_laps"])
    return df


def _add_telemetry(client, df, session_types, seasons=None) -> pd.DataFrame:
    want = df["session_type"].isin(session_types)
    if seasons:
        want &= df["season"].isin(seasons)
    keys = df.loc[want, "session_key"].unique()
    log.info("Aggregating telemetry for %d sessions (~20 driver downloads each)", len(keys))
    frames = []
    for i, key in enumerate(keys, 1):
        laps = df.loc[df["session_key"] == key, ["driver_number", "lap_number",
                                                 "date_start", "lap_duration"]]
        frames.append(session_telemetry(client, int(key), laps, config.TELEMETRY_DIR))
        log.info("[%d/%d] telemetry for session %s", i, len(keys), key)
    tel = pd.concat(frames, ignore_index=True)
    tel["lap_number"] = tel["lap_number"].astype("int16")
    tel["driver_number"] = tel["driver_number"].astype("int16")
    df = df.merge(tel, on=["session_key", "driver_number", "lap_number"], how="left")
    # Laps with no car_data samples at all get no row from the aggregator.
    df["tel_valid"] = df["tel_valid"].astype("boolean").fillna(False).astype(bool)
    return df


def build_report(df: pd.DataFrame, sessions: pd.DataFrame) -> dict:
    return {
        "laps": len(df),
        "clean_laps": int(df["is_clean"].sum()),
        "sessions": int(df["session_key"].nunique()),
        "events": int(df["meeting_key"].nunique()),
        "drivers": int(df["driver"].nunique()),
        "seasons": sorted(int(s) for s in df["season"].unique()),
        "laps_by_season": df.groupby("season").size().to_dict(),
        "laps_by_session_type": df.groupby("session_type", observed=True).size().to_dict(),
        "dropped_from_clean": {
            "missing_lap_duration": int(df["lap_duration"].isna().sum()),
            "pit_out_lap": int(df["is_pit_out_lap"].sum()),
            "pit_in_lap": int(df["is_pit_in_lap"].sum()),
            "slower_than_107pct": int((df["lap_duration"].notna() & ~df["is_quicklap"]).sum()),
            "sector_sum_mismatch": int((df["lap_duration"].notna()
                                        & ~df["sectors_consistent"]).sum()),
        },
        "missing_fraction": df.isna().mean().round(4).loc[lambda s: s > 0].to_dict(),
        "sessions_without_laps": sorted(set(sessions["session_key"]) - set(df["session_key"])),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seasons", nargs="+", type=int, default=list(config.DEFAULT_SEASONS))
    p.add_argument("--session-types", nargs="+", default=None,
                   help='Restrict to session names, e.g. "Race" "Qualifying" "Day 2"')
    p.add_argument("--telemetry", nargs="*", default=[], metavar="SESSION_TYPE",
                   help='Session names to aggregate car telemetry for, e.g. "Race". Slow.')
    p.add_argument("--telemetry-seasons", nargs="+", type=int, default=None,
                   help="Only aggregate telemetry for these seasons (laps still cover --seasons)")
    p.add_argument("-q", "--quiet", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    build(args.seasons, args.telemetry, args.session_types, args.telemetry_seasons)


if __name__ == "__main__":
    main()
