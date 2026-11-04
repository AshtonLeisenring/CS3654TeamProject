"""Lap-level derived features (pace, stint dynamics, tyre stress)."""

from __future__ import annotations

import pandas as pd

from .config import COMPOUND_HARDNESS

STINT_KEYS = ["session_key", "driver_number", "stint_number"]
MIN_LAPS_FOR_SLOPE = 5


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Pace relative to the session and to the driver's own best (comparable across circuits).
    session_best = df.groupby("session_key")["lap_duration"].transform("min")
    driver_best = df.groupby(["session_key", "driver_number"])["lap_duration"].transform("min")
    df["gap_to_session_best"] = df["lap_duration"] - session_best
    df["pct_off_session_best"] = 100 * (df["lap_duration"] / session_best - 1)
    df["gap_to_personal_best"] = df["lap_duration"] - driver_best

    # Tyre stress interaction term from the proposal: tyre_age x compound hardness.
    df["compound_hardness"] = (df["compound"].astype("string").map(COMPOUND_HARDNESS)
                               .astype("Int8"))
    df["tyre_stress"] = (df["tyre_age"] * df["compound_hardness"]).astype("Int32")

    df["degradation_slope"] = _degradation_slope(df)
    return df


def _degradation_slope(df: pd.DataFrame) -> pd.Series:
    """Per-stint OLS slope of lap_duration on tyre_age (s per lap of tyre age).

    Only clean laps are used, and stints need at least MIN_LAPS_FOR_SLOPE of them.
    In races this also absorbs the fuel-burn effect (roughly -0.03 to -0.06 s/lap),
    so race slopes understate true tyre degradation.
    """
    use = df["is_clean"] & df["tyre_age"].notna() & df["stint_number"].notna()
    d = df.loc[use, [*STINT_KEYS, "tyre_age", "lap_duration"]].copy()
    d["x"] = d["tyre_age"].astype(float)
    d["y"] = d["lap_duration"]
    d["xy"] = d["x"] * d["y"]
    d["xx"] = d["x"] ** 2

    g = d.groupby(STINT_KEYS, observed=True)[["x", "y", "xy", "xx"]].agg(["sum", "count"])
    n = g[("x", "count")]
    sx, sy, sxy, sxx = (g[(c, "sum")] for c in ("x", "y", "xy", "xx"))
    denom = n * sxx - sx ** 2
    slope = ((n * sxy - sx * sy) / denom).where((n >= MIN_LAPS_FOR_SLOPE) & (denom > 0))
    slope.name = "degradation_slope"

    return df[STINT_KEYS].merge(slope.reset_index(), on=STINT_KEYS, how="left")[
        "degradation_slope"].set_axis(df.index)
