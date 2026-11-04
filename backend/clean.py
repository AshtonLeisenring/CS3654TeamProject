"""Turn raw OpenF1 records into one clean, typed, lap-level table."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import KNOWN_COMPOUNDS, QUICKLAP_THRESHOLD

WEATHER_COLS = ["air_temperature", "track_temperature", "humidity",
                "pressure", "rainfall", "wind_speed", "wind_direction"]

# Physically plausible ranges; values outside are treated as missing.
SPEED_RANGE = (40, 380)          # km/h at the speed traps
LAP_RANGE = (30.0, 300.0)        # s; shortest F1 laps are ~55 s, so 30 s is a safe floor
SECTOR_SUM_TOLERANCE = 0.5       # s; sectors that don't add up to the lap time are suspect


def session_laps(meta: dict, raw: dict[str, list[dict]]) -> pd.DataFrame:
    """Join laps with drivers, tyre stints, weather and session metadata for one session."""
    laps = pd.DataFrame(raw["laps"])
    if laps.empty:
        return laps
    laps = laps.drop(columns=[c for c in laps.columns if c.startswith("segments_")])
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")

    laps = _attach_drivers(laps, pd.DataFrame(raw["drivers"]))
    laps = _attach_stints(laps, pd.DataFrame(raw["stints"]))
    laps = _attach_weather(laps, pd.DataFrame(raw["weather"]))

    for key in ("season", "event_name", "circuit", "country", "session_type",
                "session_category", "is_testing"):
        laps[key] = meta[key]
    return laps


def _attach_drivers(laps: pd.DataFrame, drivers: pd.DataFrame) -> pd.DataFrame:
    if drivers.empty:
        for col in ("driver", "driver_name", "team", "team_colour"):
            laps[col] = pd.NA
        return laps
    drivers = (drivers.rename(columns={"name_acronym": "driver", "full_name": "driver_name",
                                       "team_name": "team"})
               [["driver_number", "driver", "driver_name", "team", "team_colour"]]
               .drop_duplicates("driver_number", keep="last"))
    return laps.merge(drivers, on="driver_number", how="left")


def _attach_stints(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Expand stints to one row per lap, then add compound / tyre age / stint info."""
    cols = ["stint_number", "compound", "tyre_age", "stint_lap", "is_pit_in_lap"]
    if stints.empty:
        for col in cols:
            laps[col] = pd.NA
        return laps

    stints = stints.dropna(subset=["lap_start"]).copy()
    last_lap = laps.groupby("driver_number")["lap_number"].max()
    stints["lap_end"] = stints["lap_end"].fillna(stints["driver_number"].map(last_lap))
    stints = stints.dropna(subset=["lap_end"])
    stints = stints[stints["lap_end"] >= stints["lap_start"]]

    stints = stints.sort_values(["driver_number", "stint_number"])
    # An in-lap is the last lap of any stint that is followed by another stint.
    stints["has_next"] = stints.groupby("driver_number")["stint_number"].shift(-1).notna()

    stints["lap_number"] = [np.arange(int(a), int(b) + 1)
                            for a, b in zip(stints["lap_start"], stints["lap_end"])]
    per_lap = stints.explode("lap_number")
    per_lap["lap_number"] = per_lap["lap_number"].astype(int)
    per_lap["stint_lap"] = per_lap["lap_number"] - per_lap["lap_start"].astype(int) + 1
    per_lap["tyre_age"] = per_lap["tyre_age_at_start"] + per_lap["stint_lap"] - 1
    per_lap["is_pit_in_lap"] = per_lap["has_next"] & (per_lap["lap_number"] == per_lap["lap_end"])
    # Overlapping stints occasionally appear in the feed; keep the later one.
    per_lap = per_lap.drop_duplicates(["driver_number", "lap_number"], keep="last")

    return laps.merge(per_lap[["driver_number", "lap_number", *cols]],
                      on=["driver_number", "lap_number"], how="left")


def _attach_weather(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Nearest weather sample (within 10 min) to each lap's start time."""
    if weather.empty:
        for col in WEATHER_COLS:
            laps[col] = np.nan
        return laps
    weather = weather.copy()
    weather["date"] = pd.to_datetime(weather["date"], utc=True, format="ISO8601")
    weather = weather.sort_values("date")[["date", *WEATHER_COLS]]

    has_time = laps["date_start"].notna()
    timed = pd.merge_asof(laps[has_time].sort_values("date_start"), weather,
                          left_on="date_start", right_on="date",
                          direction="nearest", tolerance=pd.Timedelta("10min"))
    return pd.concat([timed.drop(columns="date"), laps[~has_time]], ignore_index=True)


def clean_laps(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise types and names, null out impossible values, and add validity flags."""
    df = df.rename(columns={
        "duration_sector_1": "sector_1", "duration_sector_2": "sector_2",
        "duration_sector_3": "sector_3", "i1_speed": "speed_i1",
        "i2_speed": "speed_i2", "st_speed": "speed_trap",
    }).copy()

    # Implausible numbers -> NaN rather than dropping the whole lap.
    for col in ("speed_i1", "speed_i2", "speed_trap"):
        df[col] = df[col].where(df[col].between(*SPEED_RANGE))
    df["lap_duration"] = df["lap_duration"].where(df["lap_duration"].between(*LAP_RANGE))
    for col in ("sector_1", "sector_2", "sector_3"):
        df[col] = df[col].where(df[col] > 0)

    df["compound"] = df["compound"].astype("string").str.upper().str.strip()
    df["compound"] = df["compound"].where(df["compound"].isin(KNOWN_COMPOUNDS))
    df["tyre_age"] = df["tyre_age"].where(df["tyre_age"] >= 0)

    df["lap_time"] = format_lap_time(df["lap_duration"])

    sectors = df[["sector_1", "sector_2", "sector_3"]]
    sector_sum = sectors.sum(axis=1, min_count=3)
    df["sectors_consistent"] = ((sector_sum - df["lap_duration"]).abs() <= SECTOR_SUM_TOLERANCE)

    for col in ("is_pit_out_lap", "is_pit_in_lap"):
        df[col] = df[col].astype("boolean").fillna(False).astype(bool)

    # FastF1 pick_quicklaps() equivalent: within 107% of the session's fastest lap.
    session_best = df.groupby("session_key")["lap_duration"].transform("min")
    df["is_quicklap"] = df["lap_duration"] <= QUICKLAP_THRESHOLD * session_best

    # "Representative" laps: the default set for pace analysis and modelling.
    df["is_clean"] = (df["lap_duration"].notna() & df["is_quicklap"]
                      & ~df["is_pit_out_lap"] & ~df["is_pit_in_lap"]
                      & df["sectors_consistent"])

    df["rainfall"] = df["rainfall"].fillna(0).astype(bool)   # nearest weather sample

    df = df.astype({
        "season": "int16", "driver_number": "int16", "lap_number": "int16",
        "stint_number": "Int16", "tyre_age": "Int16", "stint_lap": "Int16",
    })
    for col in ("event_name", "circuit", "country", "session_type", "session_category",
                "driver", "team", "compound"):
        df[col] = df[col].astype("category")

    return df.sort_values(["date_start", "driver_number", "lap_number"],
                          na_position="last").reset_index(drop=True)


def format_lap_time(seconds: pd.Series) -> pd.Series:
    """91.245 -> '1:31.245' (NaN stays missing)."""
    valid = seconds.dropna().astype(float)
    mins = np.floor(valid / 60)
    text = [f"{int(m)}:{s - m * 60:06.3f}" for m, s in zip(mins, valid)]
    return pd.Series(pd.array(text, dtype="string"), index=valid.index).reindex(seconds.index)
