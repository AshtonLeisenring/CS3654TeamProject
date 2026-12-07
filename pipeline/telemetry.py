"""Optional lap-level telemetry aggregates from OpenF1 car_data (~3.7 Hz samples).

car_data is large (~5 MB and ~10 s per driver per session), so raw samples are not
cached. Only the per-lap aggregates are stored, one parquet file per (session, driver).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .config import (DRS_OPEN_CODES, FULL_THROTTLE, MAX_ACCEL_KMH_PER_S,
                     TELEMETRY_MAX_MISSING)
from .openf1 import OpenF1Client

log = logging.getLogger(__name__)

CHANNELS = ["speed", "throttle", "rpm", "n_gear", "brake", "drs"]
CORNER_PROMINENCE = 30  # km/h dip in speed that counts as a corner
GAP_SECONDS = 1.0       # sampling is jittery (p99 ~0.5 s); a longer gap is a dropout
TEL_COLUMNS = ["tel_valid", "tel_missing_frac", "lap_distance_m", "avg_speed", "top_speed",
               "min_speed", "corner_min_speed", "n_corners", "pct_full_throttle",
               "pct_braking", "pct_drs_open", "gear_shifts", "avg_rpm", "max_rpm",
               "max_accel_g", "max_decel_g"]


def session_telemetry(client: OpenF1Client, session_key: int, laps: pd.DataFrame,
                      out_dir: Path) -> pd.DataFrame:
    """Telemetry aggregates for every lap of one session (cached per driver)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for driver_number, driver_laps in laps.groupby("driver_number"):
        path = out_dir / f"{session_key}_{driver_number}.parquet"
        if not path.exists():
            # Only request the span this driver was running laps; pre-race data (garage,
            # formation, rain delays) can double the response and OpenF1 then refuses it.
            window = _lap_window(driver_laps)
            car = pd.DataFrame(client.get("car_data", use_cache=False,
                                          session_key=session_key,
                                          driver_number=int(driver_number), **window))
            agg = aggregate_driver(car, driver_laps)
            agg.to_parquet(path, index=False)
        agg = flag_sensor_faults(pd.read_parquet(path))
        agg["session_key"] = session_key
        agg["driver_number"] = driver_number
        frames.append(agg)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def flag_sensor_faults(agg: pd.DataFrame) -> pd.DataFrame:
    """Catch channels that report samples but no real signal.

    * A dead feed reports zeros on every channel (2025 Monza, ALB laps 2-10), so the lap
      passes the missing-data check. A racing lap never tops out below 100 km/h.
    * A dead throttle channel reads ~0% while the car reaches race speed (2025 Imola, ANT
      laps 36-42); only the throttle metric is blanked, the other channels are fine.
    """
    if agg.empty or "top_speed" not in agg:
        return agg
    agg = agg.copy()
    dead = agg["tel_valid"].astype(bool) & (agg["top_speed"] < 100)
    metrics = [c for c in TEL_COLUMNS if c not in ("tel_valid", "tel_missing_frac")]
    agg.loc[dead, metrics] = np.nan
    agg.loc[dead, "tel_valid"] = False
    no_throttle = (agg["pct_full_throttle"] < 5) & (agg["top_speed"] > 250)
    agg.loc[no_throttle, "pct_full_throttle"] = np.nan
    return agg


def _lap_window(laps: pd.DataFrame, pad_s: float = 5.0) -> dict:
    """OpenF1 date filters covering the driver's laps (empty when lap times are missing)."""
    timed = laps.dropna(subset=["date_start"])
    if timed.empty:
        return {}
    end = timed["date_start"] + pd.to_timedelta(timed["lap_duration"].fillna(300), unit="s")
    fmt = "%Y-%m-%dT%H:%M:%S"
    return {"date>": (timed["date_start"].min() - pd.Timedelta(seconds=pad_s)).strftime(fmt),
            "date<": (end.max() + pd.Timedelta(seconds=pad_s)).strftime(fmt)}


def aggregate_driver(car: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["lap_number", *TEL_COLUMNS])
    if car.empty:
        return empty

    car = car.copy()
    car["date"] = pd.to_datetime(car["date"], utc=True, format="ISO8601")
    car = car.sort_values("date").drop_duplicates("date")
    car = clean_samples(car)
    mean_dt = car["date"].diff().dt.total_seconds().clip(upper=GAP_SECONDS).mean()

    windows = laps[["lap_number", "date_start", "lap_duration"]].dropna().sort_values("date_start")
    if windows.empty:
        return empty
    windows["date_end"] = windows["date_start"] + pd.to_timedelta(windows["lap_duration"], unit="s")

    samples = pd.merge_asof(car, windows, left_on="date", right_on="date_start",
                            direction="backward")
    samples = samples[samples["date"] < samples["date_end"]]

    rows = [aggregate_lap(g, lap_number, g["lap_duration"].iat[0], mean_dt)
            for lap_number, g in samples.groupby("lap_number")]
    return pd.DataFrame(rows) if rows else empty


def clean_samples(car: pd.DataFrame) -> pd.DataFrame:
    """Null out physically impossible readings and single-sample speed spikes."""
    car["speed"] = car["speed"].where(car["speed"].between(0, 380))
    car["rpm"] = car["rpm"].where(car["rpm"].between(0, 15500))
    car["n_gear"] = car["n_gear"].where(car["n_gear"].between(0, 8))
    car["throttle"] = car["throttle"].where(car["throttle"] >= 0).clip(upper=100)
    car["brake"] = (car["brake"] > 0).astype(float)

    # A GPS/sensor glitch shows up as a spike: an impossible acceleration into a sample
    # immediately followed by an impossible acceleration back out the other way.
    dt = car["date"].diff().dt.total_seconds()
    accel_in = car["speed"].diff() / dt
    accel_out = accel_in.shift(-1)
    spike = ((accel_in.abs() > MAX_ACCEL_KMH_PER_S) & (accel_out.abs() > MAX_ACCEL_KMH_PER_S)
             & (np.sign(accel_in) != np.sign(accel_out)))
    car.loc[spike, "speed"] = np.nan
    return car


def missing_fraction(g: pd.DataFrame, duration: float, mean_dt: float) -> float:
    """Share of the lap with no usable data: dropouts longer than GAP_SECONDS
    (including at the lap boundaries) plus samples nulled as glitches."""
    start = g["date_start"].iat[0]
    t = (g["date"] - start).dt.total_seconds().to_numpy()
    edges = np.diff(np.concatenate([[0.0], t, [duration]]))
    gap_time = np.clip(edges[edges > GAP_SECONDS] - mean_dt, 0, None).sum()
    glitch_time = g["speed"].isna().sum() * mean_dt
    return float(np.clip((gap_time + glitch_time) / duration, 0, 1))


def aggregate_lap(g: pd.DataFrame, lap_number: int, duration: float, mean_dt: float) -> dict:
    missing = missing_fraction(g, duration, mean_dt)
    row = {"lap_number": lap_number, "tel_missing_frac": missing,
           "tel_valid": missing <= TELEMETRY_MAX_MISSING and len(g) >= 10}
    if not row["tel_valid"]:
        return row

    t = (g["date"] - g["date"].iat[0]).dt.total_seconds().to_numpy()
    # Fill gaps in speed over time first, integrate to get distance, then
    # linearly interpolate the remaining channels over the distance axis.
    speed = pd.Series(g["speed"].to_numpy(), index=t).interpolate("index").bfill().ffill()
    dt = np.diff(t, append=t[-1] + mean_dt)
    distance = np.cumsum(speed.to_numpy() / 3.6 * dt)
    ch = (g[CHANNELS].set_axis(distance).assign(speed=speed.to_numpy())
          .interpolate("index").bfill().ffill())

    v = ch["speed"].to_numpy()
    w = dt / dt.sum()                              # time weights
    minima, _ = find_peaks(-v, prominence=CORNER_PROMINENCE)
    accel = np.gradient(v / 3.6, t) / 9.81 if len(t) > 1 else np.array([np.nan])

    row.update({
        "lap_distance_m": float(distance[-1]),
        "avg_speed": float(np.sum(v * w)),
        "top_speed": float(v.max()),
        "min_speed": float(v.min()),
        "corner_min_speed": float(v[minima].mean()) if len(minima) else np.nan,
        "n_corners": int(len(minima)),
        "pct_full_throttle": float(100 * np.sum(w * (ch["throttle"].to_numpy() >= FULL_THROTTLE))),
        "pct_braking": float(100 * np.sum(w * (ch["brake"].to_numpy() > 0.5))),
        "pct_drs_open": float(100 * np.sum(w * ch["drs"].round().isin(DRS_OPEN_CODES).to_numpy())),
        "gear_shifts": int((ch["n_gear"].round().diff().fillna(0) != 0).sum()),
        "avg_rpm": float(np.sum(ch["rpm"].to_numpy() * w)),
        "max_rpm": float(ch["rpm"].max()),
        "max_accel_g": float(np.nanmax(accel)),
        "max_decel_g": float(-np.nanmin(accel)),
    })
    return row
