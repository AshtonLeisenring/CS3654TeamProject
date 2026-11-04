#====================================== Backend hooks
# Nakul: replace the inside of each function with the real pipeline.
# Keep the function names and the returned column names the same
# and the dashboard works without any changes to main.py.
# Everything below is fake data for now.
#======================================
import numpy as np
import pandas as pd

np.random.seed(3654)

driver_codes = ['VER', 'NOR', 'LEC', 'HAM', 'PIA']
team_map = {'VER': 'Red Bull', 'NOR': 'McLaren', 'LEC': 'Ferrari', 'HAM': 'Ferrari', 'PIA': 'McLaren'}
compounds = ['SOFT', 'MEDIUM', 'HARD']
gp_names = ['Bahrain', 'Monaco', 'Monza']
year_list = [2024, 2025]


#================================
# Lap level data, one row per lap
# Numerical: lap_time, speed, tire_life, track_temp, air_temp,
#            sector1, sector2, sector3 (all times in seconds)
# Categorical: driver, tires, race (event), session, team
# Also: season, lap
#================================
session_types = ['Practice 1', 'Qualifying', 'Race']


def load_laps():
    lap_rows = []
    for yr in year_list:
        for gp in gp_names:
            base_track = np.random.uniform(28, 42)
            base_air = np.random.uniform(18, 30)
            for sess in session_types:
                for code in driver_codes:
                    compound_now = np.random.choice(compounds)
                    stint_age = 0
                    for lap_no in range(1, 21):
                        # pit stop halfway through
                        if lap_no == 11:
                            compound_now = np.random.choice(compounds)
                            stint_age = 0
                        stint_age += 1
                        track_now = base_track + np.random.normal(0, 1.5)
                        s1 = np.random.uniform(29.5, 30.5) + stint_age * 0.015
                        s2 = np.random.uniform(39.5, 40.5) + stint_age * 0.02 + (track_now - 35) * 0.01
                        s3 = np.random.uniform(22.5, 23.5) + stint_age * 0.015
                        lap_rows.append({
                            'season': yr,
                            'race': gp,
                            'session': sess,
                            'driver': code,
                            'team': team_map[code],
                            'lap': lap_no,
                            'lap_time': round(s1 + s2 + s3, 3),
                            'sector1': round(s1, 3),
                            'sector2': round(s2, 3),
                            'sector3': round(s3, 3),
                            'speed': round(np.random.uniform(300, 330), 1),
                            'tires': compound_now,
                            'tire_life': stint_age,
                            'track_temp': round(track_now, 1),
                            'air_temp': round(base_air + np.random.normal(0, 1), 1),
                        })
    return pd.DataFrame(lap_rows)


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
# Car positions for the race replay
# Returns (track_xy, car_pos)
#   track_xy: DataFrame with x, y tracing one lap of the circuit
#   car_pos: DataFrame with frame, driver, x, y (one row per car per frame)
# Real version: FastF1 telemetry X and Y, sampled at even time steps
#================================
def get_positions(season_pick, race_pick):
    angle = np.linspace(0, 2 * np.pi, 400)
    radius = 1 + 0.3 * np.sin(3 * angle) + 0.15 * np.cos(5 * angle)
    track_xy = pd.DataFrame({'x': radius * np.cos(angle),
                             'y': 0.6 * radius * np.sin(angle)})

    n_frames = 120
    pos_rows = []
    for idx, code in enumerate(driver_codes):
        pace = 1 + 0.03 * idx          # each car a little different speed
        start = -0.04 * idx            # staggered grid
        for frame_no in range(n_frames):
            progress = (start + pace * frame_no / n_frames) % 1
            point = int(progress * (len(track_xy) - 1))
            pos_rows.append({'frame': frame_no,
                             'driver': code,
                             'x': track_xy['x'].iloc[point],
                             'y': track_xy['y'].iloc[point]})
    return track_xy, pd.DataFrame(pos_rows)