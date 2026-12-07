# Backend: data pipeline

Builds one lap-level table (`data/processed/laps.parquet`) from the
[OpenF1](https://openf1.org) API for the 2023–2026 seasons: practice,
qualifying, sprint, race and pre-season testing sessions.

> **Why OpenF1 and not FastF1?** FastF1 reads F1's livetiming server, which now
> returns HTTP 401 unless you sign in with a paid F1TV account. OpenF1 serves the
> same timing feed (laps, sectors, speed traps, stints, weather, car telemetry)
> for free from 2023 onward. Pre-season testing ("Day 1/2/3") is included, so
> it also covers the Kaggle testing-day data.

## Setup

```bash
uv venv --python 3.11 .venv && uv pip install -r requirements.txt
# or: python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

The same environment runs the dashboard (`python main.py`).

## Build

```bash
python -m pipeline.build                                # everything, laps only (~1 h first run)
python -m pipeline.build --seasons 2025 --session-types Race Qualifying
python -m pipeline.build --telemetry Race               # + per-lap car telemetry (slow, see below)
python -m pipeline.build --telemetry Race --telemetry-seasons 2025  # telemetry for one season only
```

* Raw responses are cached as gzip JSON in `data/cache/`. Re-runs only download
  new sessions, and an interrupted build resumes where it stopped.
* OpenF1's free tier allows about 30 requests per minute. Each session needs 4
  requests, and the client spaces requests 2.1 s apart and backs off on HTTP 429.
* Telemetry costs one ~5 MB request per driver per session (~10 s each, about
  20 per session). Raw samples are not kept; per-lap aggregates are cached in
  `data/telemetry/`.
* Output: `laps.parquet`, `sessions.parquet`, and `build_report.json` (row
  counts, missingness, and how many laps each cleaning rule removed).

## Use from the app

```python
from pipeline.data import load_laps, load_sessions
laps = load_laps()                 # every lap
pace = load_laps(clean_only=True)  # representative laps only (is_clean)
```

## Analytics

The dashboard's Analytics tab (PCA, LDA, K-means, tyre-compound classifier) reads
results fitted offline:

```bash
python -m pipeline.analytics     # ~2 min; run after pipeline.build
```

It writes `data/processed/analytics/`: `pca.parquet` and `lda.parquet` (plot samples),
`clusters.parquet` (driving styles, with K-means and GMM labels), and `summary.json`:

| Key | Contents |
|---|---|
| `pca`, `svd` | explained variance, loadings; singular values, condition number, rank-k error, weakest direction |
| `lda`, `classifier` | LDA accuracy; random forest confusion matrix, permutation importance, baselines |
| `comparison` | logistic regression, LDA, Naive Bayes, KNN, decision tree, random forest: grouped 5-fold CV and held-out balanced accuracy / ROC AUC, ROC curves (`roc_fpr` × `roc[model][class]`), KNN k and tree-depth tuning curves, logistic coefficients |
| `regression` | lap % off session best on tyre / race-phase features: OLS table (classic and race-clustered SEs, VIF), overall F-test, condition number; OLS vs ridge / lasso / elastic net (CV-tuned) and the lasso path |
| `tests` | per-stint degradation slope by compound: one-sample and Welch t-tests (Bonferroni), ANOVA F-test, variance-ratio F-test, Levene, Kruskal-Wallis |
| `clusters` | K-means centroids, elbow / silhouette by k; GMM BIC by k, membership certainty, agreement with K-means |

* **Data:** clean laps on dry compounds from Race and Sprint sessions, all seasons.
* **Features:** tyre age, stint number, race progress, and lap / sector / speed-trap pace
  relative to the same session. Weather is left out: it is constant within a session, so
  a model uses it to memorise each race's tyre mix, and it lowered held-out accuracy.
  Label-derived columns (`compound_hardness`, `tyre_stress`) are never features.
* **Evaluation:** whole sessions are held out (25%), so laps from one stint never sit on
  both sides of the split. The summary also records a strategy-only model (stint, tyre
  age, race progress) and the majority-class baseline for comparison.
* **K-means:** one point per driver per race, using race telemetry (`--telemetry Race`):
  full-throttle share, braking share and corner speed, each minus the field average at
  that race so circuits don't form their own clusters. Skipped when telemetry is absent.

## Race replay

The dashboard's Race Replay tab plays back real car positions. It needs its own build
step, run after `python -m pipeline.build`. It only reads `data/processed/` and never
rewrites `laps.parquet`.

```bash
python -m pipeline.replay --seasons 2025                   # every Race and Sprint (~80 s each)
python -m pipeline.replay --seasons 2025 --events Monaco   # one event
python -m pipeline.replay --seasons 2025 --force           # rebuild existing sessions
```

Per session it writes two files to `data/replay/`:

| File | Contents |
|---|---|
| `{session_key}.parquet` | `t` (s from lights out), `driver_number`, `x`, `y` (decimetres): OpenF1 `location` resampled to 2 Hz, null when the car is off track or more than 30 s past its last lap. ~1.3 MB per race |
| `{session_key}.json` | track outline (raw samples of the fastest clean lap), drivers and team colours, leader lap-start times, running-order changes (`position`), track status and race-control messages (`race_control`) |

* `location` is about 3 MB per driver, so raw responses are not cached. Each driver's
  resampled track goes to `data/replay/parts/` (gitignored) as soon as it is done, so an
  interrupted build resumes per driver.
* Track status is derived from race control: SC / VSC / red flag hold until a track-wide
  green or clear; marshal-sector yellows show when nothing bigger is active. Blue flags and
  DRS notices are left out of the message ticker.
* Built so far: the 2025 season. Other seasons show a "not built" message in the app.

## Columns in `laps.parquet`

| Column | Type | Notes |
|---|---|---|
| `season`, `event_name`, `circuit`, `country` | int / category | `event_name` e.g. "Bahrain Grand Prix", "Pre-Season Testing" |
| `session_type` | category | "Practice 1..3", "Qualifying", "Sprint Qualifying", "Sprint", "Race", "Day 1..3" |
| `session_category`, `is_testing` | category / bool | OpenF1 "Practice" / "Qualifying" / "Race" |
| `session_key`, `meeting_key` | int | OpenF1 ids (join keys) |
| `driver`, `driver_number`, `driver_name`, `team`, `team_colour` | | `driver` = three-letter code (VER) |
| `lap_number`, `date_start` | int16 / UTC datetime | |
| `lap_duration` | float (s) | target variable; NaN if missing or outside 30–300 s |
| `lap_time` | string | "1:31.245" |
| `sector_1..3` | float (s) | |
| `speed_i1`, `speed_i2`, `speed_trap` | float (km/h) | `speed_i1` is ~15–25% null in the source feed |
| `compound`, `compound_hardness` | category / Int8 | SOFT/MEDIUM/HARD/INTERMEDIATE/WET; hardness 1–3 (dry only) |
| `stint_number`, `stint_lap`, `tyre_age` | Int16 | `tyre_age` counts laps on the set, including laps run before this stint |
| `air_temperature`, `track_temperature`, `humidity`, `pressure`, `wind_speed`, `wind_direction`, `rainfall` | | nearest weather sample to lap start |
| `is_pit_out_lap`, `is_pit_in_lap` | bool | |
| `is_quicklap` | bool | ≤107% of the session's fastest lap (FastF1 `pick_quicklaps` rule) |
| `sectors_consistent` | bool | sector sum within 0.5 s of lap time |
| `is_clean` | bool | has time, quick lap, not pit in/out, sectors consistent |
| `gap_to_session_best`, `gap_to_personal_best`, `pct_off_session_best` | float | pace normalised across circuits |
| `tyre_stress` | Int32 | `tyre_age × compound_hardness` |
| `degradation_slope` | float (s/lap) | per-stint OLS of lap time on tyre age (clean laps, ≥5 laps); includes the fuel-burn effect in races |

With `--telemetry`, these are added (NaN unless `tel_valid`):
`tel_valid`, `tel_missing_frac`, `lap_distance_m`, `avg_speed`, `top_speed`,
`min_speed`, `corner_min_speed`, `n_corners`, `pct_full_throttle`, `pct_braking`,
`pct_drs_open`, `gear_shifts`, `avg_rpm`, `max_rpm`, `max_accel_g`, `max_decel_g`.

Telemetry cleaning: impossible values (speed > 380, rpm > 15 500, gear > 8) are
nulled. Single-sample speed spikes, where acceleration exceeds 250 km/h/s into a
sample and back out of it, are removed as sensor glitches. Gaps are filled by
interpolating speed over time, integrating it to distance, then interpolating the
other channels over distance. Laps missing more than 5% of their data are marked
`tel_valid = False`, as are laps from a dead feed (all channels zero, top speed under
100 km/h). A dead throttle channel (under 5% full throttle at over 250 km/h) blanks only
`pct_full_throttle`. Requests cover only the span of each driver's laps, which keeps
responses small (OpenF1 can refuse very large ones with HTTP 422, which is retried).

## Modules

| File | Role |
|---|---|
| `openf1.py` | HTTP client: cache, throttle, retry |
| `ingest.py` | session discovery and raw download |
| `clean.py` | joins (drivers, stints, weather), typing, outlier nulling, validity flags |
| `features.py` | pace gaps, tyre stress, degradation slope |
| `telemetry.py` | car_data → per-lap aggregates |
| `build.py` | CLI that runs the above and writes `data/processed/` |
| `data.py` | cached loaders for the app |
| `replay.py` | CLI: car positions, running order and track status for the race replay |
| `analytics.py` | CLI: fits PCA, LDA, the compound classifier and driving-style K-means |

Encoding and scaling (one-hot, target encoding, standard scaling) are not done
here. They belong inside the modelling pipelines, fitted on training folds only,
so that test data doesn't leak into them.
