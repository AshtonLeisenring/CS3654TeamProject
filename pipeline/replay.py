"""Race replay data: real car positions, running order and track status from OpenF1.

Usage (from the repo root, after `python -m pipeline.build`):
    python -m pipeline.replay --seasons 2025                   # Race + Sprint sessions
    python -m pipeline.replay --seasons 2025 --events Monaco   # one event, for testing

Writes, per session, into data/replay/:
    {session_key}.parquet   t, driver_number, x, y   (2 Hz, x/y in decimetres, null off track)
    {session_key}.json      track outline, drivers, lap timeline, running order, track status

`location` responses are ~3 MB per driver, so they are not cached raw. Each driver's
resampled positions are written to data/replay/parts/ as soon as they are processed,
so an interrupted build resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from . import config
from .data import load_laps, load_sessions
from .openf1 import OpenF1Client

log = logging.getLogger("pipeline.replay")

PARTS_DIR = config.REPLAY_DIR / "parts"
REPLAY_SESSION_TYPES = ("Race", "Sprint")

DT = 0.5               # seconds between resampled positions (2 Hz)
PRE_START = 10.0       # show the grid for this long before lights out
POST_FINISH = 30.0     # keep cars on screen this long after their last lap
MAX_GAP = 5.0          # longer gaps between samples are left empty, not interpolated
LAST_LAP_FALLBACK = 120.0  # assumed length of a final lap with no recorded duration


def session_paths(session_key: int):
    return (config.REPLAY_DIR / f"{session_key}.parquet",
            config.REPLAY_DIR / f"{session_key}.json")


#================================ timing
def race_window(laps: pd.DataFrame, race_control: list[dict],
                session_start: pd.Timestamp) -> tuple[pd.Timestamp, float]:
    """(t0, end): t0 is lights out, end is seconds after t0 when the last car finishes.

    Lights out is the lap-1 start time. OpenF1's lap feed sometimes has gaps (2025 Miami
    has no times for laps 1-24), so it falls back to race control's "SESSION STARTED"
    and then to the scheduled session start.
    """
    starts = laps.loc[laps["lap_number"] == 1, "date_start"].dropna()
    if not starts.empty:
        t0 = starts.min()
    else:
        started = [m["date"] for m in race_control
                   if m.get("category") == "SessionStatus"
                   and "STARTED" in (m.get("message") or "").upper()]
        t0 = (pd.to_datetime(max(started), utc=True, format="ISO8601") if started
              else pd.Timestamp(session_start))
    lap_end = laps["date_start"] + pd.to_timedelta(laps["lap_duration"].fillna(LAST_LAP_FALLBACK), unit="s")
    end = (lap_end.max() - t0).total_seconds() + POST_FINISH
    return t0, end


def seconds_since(dates, t0: pd.Timestamp) -> np.ndarray:
    return (pd.to_datetime(pd.Series(dates), utc=True, format="ISO8601") - t0).dt.total_seconds().to_numpy()


#================================ positions
def lap_timeline(laps: pd.DataFrame, t0: pd.Timestamp) -> list[list]:
    """[[t, lap]] for every lap 1..N: the first car's start time of each lap.

    Lap 1 starts at t0; laps the feed has no time for are interpolated between known ones.
    """
    known = (laps.dropna(subset=["date_start"]).groupby("lap_number")["date_start"].min()
             .map(lambda ts: (ts - t0).total_seconds()))
    known[1] = 0.0
    all_laps = pd.RangeIndex(1, int(laps["lap_number"].max()) + 1)
    t = known.sort_index().reindex(all_laps).interpolate(method="index", limit_area="inside")
    return [[round(float(v), 2), int(lap)] for lap, v in t.dropna().items()]


def resample_driver(samples: pd.DataFrame, t0: pd.Timestamp, grid: np.ndarray,
                    visible_until: float) -> pd.DataFrame:
    """Interpolate one car's raw ~3.7 Hz samples onto the shared grid."""
    out = pd.DataFrame({"t": grid, "x": np.nan, "y": np.nan})
    if samples.empty:
        return out
    s = samples[~((samples["x"] == 0) & (samples["y"] == 0) & (samples["z"] == 0))].copy()
    s["t"] = seconds_since(s["date"], t0)
    s = s.sort_values("t").drop_duplicates("t")
    if len(s) < 2:
        return out
    t, x, y = s["t"].to_numpy(), s["x"].to_numpy(float), s["y"].to_numpy(float)

    xi = np.interp(grid, t, x)
    yi = np.interp(grid, t, y)
    # Blank grid points outside the samples, inside long dropouts, or after the car's last lap.
    nxt = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    gap = t[nxt] - t[nxt - 1]
    hide = (grid < t[0]) | (grid > t[-1]) | (gap > MAX_GAP) | (grid > visible_until)
    xi[hide] = np.nan
    yi[hide] = np.nan
    out["x"], out["y"] = xi.astype("float32"), yi.astype("float32")
    return out


def track_outline(samples: pd.DataFrame, lap: pd.Series) -> dict:
    """Circuit shape from the raw samples of one clean lap (full resolution, closed loop)."""
    start = lap["date_start"]
    end = start + pd.Timedelta(seconds=float(lap["lap_duration"]))
    dates = pd.to_datetime(samples["date"], utc=True, format="ISO8601")
    pts = samples[(dates >= start) & (dates <= end) & ~((samples["x"] == 0) & (samples["y"] == 0))]
    xs, ys = pts["x"].astype(float).tolist(), pts["y"].astype(float).tolist()
    if xs:
        xs.append(xs[0])
        ys.append(ys[0])
    return {"x": xs, "y": ys}


def outline_lap(laps: pd.DataFrame) -> pd.Series:
    """Fastest clean lap of the session (falls back to the fastest timed lap)."""
    timed = laps[laps["lap_duration"].notna() & laps["date_start"].notna()]
    clean = timed[timed["is_clean"]]
    pick = clean if not clean.empty else timed
    return pick.loc[pick["lap_duration"].idxmin()]


#================================ running order and track status
def running_order(records: list[dict], t0: pd.Timestamp) -> list[list]:
    if not records:
        return []
    df = pd.DataFrame(records)
    df["t"] = seconds_since(df["date"], t0)
    df = df.sort_values("t")
    return [[round(float(t), 2), int(d), int(p)]
            for t, d, p in zip(df["t"], df["driver_number"], df["position"])]


STATUS_COLOURS = {"GREEN": "#2e9e44", "YELLOW": "#e8c21a", "SC": "#f08c00", "VSC": "#f08c00",
                  "RED": "#d62828", "CHEQUERED": "#333333"}


def track_status(records: list[dict], t0: pd.Timestamp) -> tuple[list[dict], list[list]]:
    """Turn race-control messages into a status timeline and a message ticker.

    Status: SC / VSC (and their 'ending' phases) and red flags last until a track-wide
    green or clear; sector yellows are tracked per sector and shown when no SC/VSC/red
    is active. Blue flags and DRS notices are left out of the ticker (too frequent).
    """
    if not records:
        return [], []
    df = pd.DataFrame(records)
    df["t"] = seconds_since(df["date"], t0)
    df = df.sort_values("t")

    timeline, ticker = [], []
    neutral = None            # "SC", "SC ending", "VSC", "VSC ending", "RED", "CHEQUERED"
    yellow_sectors: set[int] = set()

    def label():
        if neutral:
            kind = neutral.split()[0]
            text = {"SC": "SAFETY CAR", "VSC": "VIRTUAL SAFETY CAR", "RED": "RED FLAG",
                    "CHEQUERED": "CHEQUERED FLAG"}[kind]
            return (text + (" ENDING" if neutral.endswith("ending") else ""), STATUS_COLOURS[kind])
        if yellow_sectors:
            secs = ", ".join(str(s) for s in sorted(yellow_sectors))
            return f"YELLOW FLAG (marshal sector {secs})", STATUS_COLOURS["YELLOW"]
        return "GREEN FLAG", STATUS_COLOURS["GREEN"]

    for m in df.to_dict("records"):
        cat, flag, scope = m.get("category"), m.get("flag"), m.get("scope")
        msg = (m.get("message") or "").upper()
        sector = m.get("sector")
        if cat == "SafetyCar":
            if "VIRTUAL" in msg:
                neutral = "VSC ending" if "ENDING" in msg else "VSC"
            elif "IN THIS LAP" in msg:
                neutral = "SC ending"
            elif "DEPLOYED" in msg:
                neutral = "SC"
        elif cat == "Flag":
            if flag == "RED":
                neutral = "RED"
            elif flag == "CHEQUERED":
                neutral = "CHEQUERED"
            elif flag in ("GREEN", "CLEAR") and scope == "Track":
                if neutral != "CHEQUERED":
                    neutral = None
                yellow_sectors.clear()
            elif flag in ("YELLOW", "DOUBLE YELLOW") and scope == "Sector" and pd.notna(sector):
                yellow_sectors.add(int(sector))
            elif flag in ("GREEN", "CLEAR") and scope == "Sector" and pd.notna(sector):
                yellow_sectors.discard(int(sector))

        text, colour = label()
        t = round(float(m["t"]), 2)
        if not timeline or timeline[-1]["label"] != text:
            timeline.append({"t": t, "label": text, "colour": colour})
        if cat not in ("Drs",) and flag != "BLUE":
            ticker.append([t, m.get("message") or ""])
    return timeline, ticker


#================================ one session
def build_session(client: OpenF1Client, meta: dict, laps: pd.DataFrame) -> None:
    key = int(meta["session_key"])
    pq_path, json_path = session_paths(key)
    race_control = client.get("race_control", session_key=key)
    t0, end = race_window(laps, race_control, meta["date_start"])
    grid = np.arange(-PRE_START, end + DT / 2, DT).round(2)
    ref_lap = outline_lap(laps)
    track_path = PARTS_DIR / f"{key}_track.json"

    lap_end = laps["date_start"] + pd.to_timedelta(laps["lap_duration"].fillna(LAST_LAP_FALLBACK), unit="s")
    last_seen = ((lap_end.groupby(laps["driver_number"]).max() - t0).dt.total_seconds() + POST_FINISH)

    frames = []
    numbers = sorted(int(n) for n in laps["driver_number"].unique())
    for n in numbers:
        part = PARTS_DIR / f"{key}_{n}.parquet"
        needs_track = n == int(ref_lap["driver_number"]) and not track_path.exists()
        if not part.exists() or needs_track:
            samples = pd.DataFrame(client.get("location", use_cache=False,
                                              session_key=key, driver_number=n))
            if needs_track and not samples.empty:
                track_path.write_text(json.dumps(track_outline(samples, ref_lap)))
            resample_driver(samples, t0, grid, float(last_seen.get(n, end))).to_parquet(part, index=False)
        df = pd.read_parquet(part)
        df["driver_number"] = np.int16(n)
        frames.append(df)

    positions = pd.concat(frames, ignore_index=True)[["t", "driver_number", "x", "y"]]
    positions["t"] = positions["t"].astype("float32")
    # OpenF1 coordinates are whole decimetres; nullable ints compress ~2.5x better than floats.
    for axis in ("x", "y"):
        positions[axis] = positions[axis].round().astype("Int32")

    order = running_order(client.get("position", session_key=key), t0)
    status, ticker = track_status(race_control, t0)

    drivers = (laps.sort_values("lap_number")
               .groupby("driver_number", observed=True)[["driver", "team_colour", "team"]].last())
    track = json.loads(track_path.read_text()) if track_path.exists() else {"x": [], "y": []}

    meta_out = {
        "session_key": key,
        "season": int(meta["season"]),
        "event_name": meta["event_name"],
        "session_type": meta["session_type"],
        "t0": t0.isoformat(),
        "dt": DT,
        "t_start": float(grid[0]),
        "t_end": float(grid[-1]),
        "track": track,
        "drivers": [{"number": int(n), "code": str(r["driver"]), "team": str(r["team"]),
                     "colour": "#" + (str(r["team_colour"]) if pd.notna(r["team_colour"]) else "888888")}
                    for n, r in drivers.iterrows()],
        "laps": lap_timeline(laps, t0),
        "total_laps": int(laps["lap_number"].max()),
        "positions": order,
        "status": status,
        "messages": ticker,
    }
    positions.to_parquet(pq_path, index=False, compression="zstd")
    json_path.write_text(json.dumps(meta_out))


#================================ CLI
def build(seasons, session_types=REPLAY_SESSION_TYPES, events=None, force=False) -> None:
    config.REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenF1Client(config.CACHE_DIR)

    sessions = load_sessions()
    sessions = sessions[sessions["season"].isin(seasons) & sessions["session_type"].isin(session_types)]
    if events:
        hit = sessions["event_name"].str.contains("|".join(events), case=False, regex=True)
        sessions = sessions[hit]
    all_laps = load_laps()
    cols = ["session_key", "driver_number", "driver", "team", "team_colour", "lap_number",
            "date_start", "lap_duration", "is_clean"]
    all_laps = all_laps.loc[all_laps["session_key"].isin(sessions["session_key"]), cols]

    log.info("%d sessions to build", len(sessions))
    started = time.monotonic()
    for i, meta in enumerate(sessions.sort_values("date_start").to_dict("records"), 1):
        name = f"{meta['season']} {meta['event_name']} - {meta['session_type']}"
        if force:
            # Per-driver parts are resampled against the race start, so rebuild them too.
            for part in PARTS_DIR.glob(f"{meta['session_key']}_*"):
                part.unlink()
        elif all(p.exists() for p in session_paths(meta["session_key"])):
            log.info("[%d/%d] %s: already built", i, len(sessions), name)
            continue
        laps = all_laps[all_laps["session_key"] == meta["session_key"]]
        if laps.empty:
            log.warning("[%d/%d] %s: no laps, skipped", i, len(sessions), name)
            continue
        build_session(client, meta, laps)
        log.info("[%d/%d] %s (%.0fs elapsed)", i, len(sessions), name, time.monotonic() - started)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seasons", nargs="+", type=int, required=True)
    p.add_argument("--session-types", nargs="+", default=list(REPLAY_SESSION_TYPES))
    p.add_argument("--events", nargs="+", default=None,
                   help="Only events whose name contains one of these, e.g. Monaco")
    p.add_argument("--force", action="store_true", help="Rebuild sessions that already exist")
    p.add_argument("-q", "--quiet", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    build(args.seasons, args.session_types, args.events, args.force)


if __name__ == "__main__":
    main()
