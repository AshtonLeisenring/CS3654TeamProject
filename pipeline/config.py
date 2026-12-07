"""Shared paths and constants for the data pipeline."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"            # raw OpenF1 JSON responses (gzip)
TELEMETRY_DIR = DATA_DIR / "telemetry"    # per (session, driver) telemetry aggregates
PROCESSED_DIR = DATA_DIR / "processed"    # final tables consumed by the app
REPLAY_DIR = DATA_DIR / "replay"          # per-session race replay files (see pipeline/replay.py)

LAPS_PATH = PROCESSED_DIR / "laps.parquet"
SESSIONS_PATH = PROCESSED_DIR / "sessions.parquet"
REPORT_PATH = PROCESSED_DIR / "build_report.json"

# OpenF1 has historical timing data from 2023 onward.
DEFAULT_SEASONS = (2023, 2024, 2025, 2026)

# Dry compounds ordered soft -> hard; wet tyres are kept but get no hardness.
COMPOUND_HARDNESS = {"SOFT": 1, "MEDIUM": 2, "HARD": 3}
KNOWN_COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}

# FastF1's pick_quicklaps() default: laps within 107% of the session's fastest lap.
QUICKLAP_THRESHOLD = 1.07

# Telemetry cleaning
TELEMETRY_MAX_MISSING = 0.05        # drop lap telemetry if >5% of expected samples are missing
MAX_ACCEL_KMH_PER_S = 250.0         # ~7 g; any faster change in speed is a sensor glitch
FULL_THROTTLE = 98                  # throttle % treated as "flat out"
DRS_OPEN_CODES = {10, 12, 14}
