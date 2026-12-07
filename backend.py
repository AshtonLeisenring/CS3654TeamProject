#====================================== Backend hooks
# Adapter between the data pipeline (pipeline/) and the dashboard (main.py).
# Function names and returned column names are the contract main.py relies on.
#
# Real data:   load_laps(), get_replay()
# Still fake:  get_pca, get_lda, get_clusters, get_classification
#======================================
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from pipeline.data import load_laps as pipeline_laps, load_sessions as pipeline_sessions
from pipeline.replay import session_paths as replay_paths

np.random.seed(3654)

driver_codes = ['VER', 'NOR', 'LEC', 'HAM', 'PIA']
compounds = ['SOFT', 'MEDIUM', 'HARD']


#================================
# Lap level data, one row per lap
# Numerical: lap_time, speed, tire_life, track_temp, air_temp,
#            sector1, sector2, sector3 (all times in seconds)
# Categorical: driver, tires, race (event), session, team
# Also: season, lap, date (lap start, UTC), is_clean (representative lap)
#================================

# pipeline column -> dashboard column.
# Note: the pipeline's own `lap_time` is a display string ("1:31.245"); the numeric
# lap time in seconds is `lap_duration`, so that is what becomes `lap_time` here.
LAP_COLUMNS = {
    'season': 'season',
    'event_name': 'race',
    'session_type': 'session',
    'driver': 'driver',
    'team': 'team',
    'lap_number': 'lap',
    'lap_duration': 'lap_time',
    'sector_1': 'sector1',
    'sector_2': 'sector2',
    'sector_3': 'sector3',
    'speed_trap': 'speed',
    'compound': 'tires',
    'tyre_age': 'tire_life',
    'track_temperature': 'track_temp',
    'air_temperature': 'air_temp',
    'date_start': 'date',
    'is_clean': 'is_clean',
}


@lru_cache(maxsize=1)
def load_laps():
    """Every lap from data/processed/laps.parquet, in the dashboard's column names.

    Laps with a missing lap time are kept (they still count for tire usage);
    filter on `is_clean` for pace analysis. Returns a shared frame: don't mutate.
    """
    lap_df = pipeline_laps()[list(LAP_COLUMNS)].rename(columns=LAP_COLUMNS)
    # Plain strings instead of pandas categoricals, so groupby and plotly only
    # see values that are actually present in the filtered slice.
    for col in ['race', 'session', 'driver', 'team', 'tires']:
        lap_df[col] = lap_df[col].astype(object).where(lap_df[col].notna(), None)
    # Nullable ints (Int16 with <NA>) -> float, which plotly serialises cleanly.
    lap_df['tire_life'] = lap_df['tire_life'].astype('float64')
    lap_df['season'] = lap_df['season'].astype(int)
    lap_df['lap'] = lap_df['lap'].astype(int)
    return lap_df


#================================
# PCA results
# Returns (DataFrame with PC1, PC2, label) and explained variance ratio list
#================================
def get_pca():
    n_pts = 300
    pca_out = pd.DataFrame({
        'PC1': np.random.normal(0, 2, n_pts),
        'PC2': np.random.normal(0, 1, n_pts),
        'label': np.random.choice(compounds, n_pts),
    })
    ratio_list = [0.45, 0.22, 0.12, 0.08, 0.05]
    return pca_out, ratio_list


#================================
# LDA results
# Columns: LD1, LD2, tires
#================================
def get_lda():
    lda_rows = []
    centers = {'SOFT': (-2, 0), 'MEDIUM': (0, 1.5), 'HARD': (2, 0)}
    for compound_name, (cx, cy) in centers.items():
        for _ in range(100):
            lda_rows.append({'LD1': np.random.normal(cx, 0.8),
                             'LD2': np.random.normal(cy, 0.8),
                             'tires': compound_name})
    return pd.DataFrame(lda_rows)


#================================
# K means driving style clusters
# Columns: driver, throttle_pct, braking_pct, cluster
#================================
def get_clusters():
    km_rows = []
    for code in driver_codes:
        for _ in range(40):
            km_rows.append({
                'driver': code,
                'throttle_pct': round(np.random.uniform(55, 80), 1),
                'braking_pct': round(np.random.uniform(10, 25), 1),
                'cluster': np.random.choice(['Late brakers', 'Smooth', 'Aggressive']),
            })
    return pd.DataFrame(km_rows)


#================================
# Tire compound classifier results
# Returns dict with:
#   accuracy: float
#   confusion: DataFrame, rows = actual, columns = predicted
#   importance: DataFrame with columns feature, importance
#================================
def get_classification():
    cm_df = pd.DataFrame([[80, 12, 8], [10, 75, 15], [5, 14, 81]],
                         index=compounds, columns=compounds)
    imp_df = pd.DataFrame({
        'feature': ['tire_life', 'speed', 'sector2', 'lap_time', 'track_temp', 'air_temp'],
        'importance': [0.30, 0.22, 0.18, 0.14, 0.10, 0.06],
    })
    return {'accuracy': 0.787, 'confusion': cm_df, 'importance': imp_df}


#================================
# Race replay (real OpenF1 car positions, built by `python -m pipeline.replay`)
# Returns a JSON-ready dict for the browser player in assets/replay.js, or None
# when the session is not a Race/Sprint or its replay has not been built.
#   t_start, t_end, dt: race clock in seconds (0 = lights out), sample spacing
#   track: {x, y} circuit outline
#   drivers: [{number, code, team, colour}]
#   cars: {number: {x: [...], y: [...]}}, one value per dt step, null when off track
#   laps: [[t, lap]] leader lap starts, total_laps
#   positions: [[t, number, position]] running-order changes
#   status: [{t, label, colour}] track status, messages: [[t, text]] race control
#================================
REPLAY_SESSIONS = ('Race', 'Sprint')


def replay_session_key(season_pick, race_pick, session_pick):
    # 'All sessions' (or no pick) means the race; other non-race sessions have no replay
    session_name = 'Race' if session_pick in (None, 'All sessions') else session_pick
    if session_name not in REPLAY_SESSIONS:
        return None, session_name
    sessions = pipeline_sessions()
    hit = sessions[(sessions['season'] == season_pick) &
                   (sessions['event_name'] == race_pick) &
                   (sessions['session_type'] == session_name)]
    return (int(hit['session_key'].iloc[0]), session_name) if len(hit) else (None, session_name)


def get_replay(season_pick, race_pick, session_pick):
    session_key, _ = replay_session_key(season_pick, race_pick, session_pick)
    if session_key is None:
        return None
    pq_path, json_path = replay_paths(session_key)
    if not (pq_path.exists() and json_path.exists()):
        return None
    return _replay_payload(session_key)


@lru_cache(maxsize=8)
def _replay_payload(session_key):
    pq_path, json_path = replay_paths(session_key)
    replay = json.loads(json_path.read_text())
    samples = pd.read_parquet(pq_path)
    cars = {}
    for number, car in samples.sort_values(['driver_number', 't']).groupby('driver_number'):
        cars[str(int(number))] = {
            axis: car[axis].astype(object).where(car[axis].notna(), None).tolist()
            for axis in ('x', 'y')
        }
    replay['cars'] = cars
    return replay
