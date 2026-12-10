# F1 Lap Analytics Dashboard

An interactive Dash dashboard for exploring Formula 1 lap data from the 2023–2026
seasons, built from the free [OpenF1](https://openf1.org) API.

The processed data is committed to the repo, so the dashboard runs straight after a clone.
You don't need to run the data pipeline first.

## Quick start

Requires Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Then open <http://localhost:8080>.

### With Docker

```bash
docker build -t f1-dashboard .
docker run --rm -p 8080:8080 f1-dashboard
```

The Dockerfile also includes the command for deploying to Google Cloud Run.

## Using the dashboard

Use the **Filters** card at the top to pick a season, race, session, drivers and a lap
range. Every tab updates to match:

| Tab | What it shows |
|---|---|
| Overview | Summary of the selected laps, plus a stats table by driver, team, tyre or session |
| Lap Times | Lap time for each lap, per driver |
| Consistency | Box plots of lap times by driver, tyre or team |
| Tires | Tyre compound usage as grouped bars, stacked bars or a pie chart |
| Numerical Explorer | Plot any numeric feature, alone or against another |
| Analytics | PCA, LDA, K-means driving styles and the tyre-compound classifier |
| Race Replay | Car positions played back on the track (2025 races and sprints) |

**Download → Filtered laps (CSV)** in the top bar exports the laps you have selected.

## Rebuilding the data (optional)

Only needed if you want fresh or different data. Run these from the repo root, in order:

```bash
python -m pipeline.build                       # lap data (~1 h on the first run)
python -m pipeline.analytics                   # models for the Analytics tab (~2 min)
python -m pipeline.replay --seasons 2025       # race replay data
```

OpenF1 responses are cached in `data/cache/`, so re-runs only download new sessions.
See [`pipeline/README.md`](pipeline/README.md) for every option, the column list and
how the data is cleaned.

## Project layout

| Path | Contents |
|---|---|
| `main.py` | Dash app: layout and callbacks |
| `backend.py` | Loads processed data for the app |
| `assets/` | Logo and the race replay script |
| `pipeline/` | Downloads, cleans and models the OpenF1 data |
| `data/processed/` | Lap table, session table and analytics results |
| `data/replay/` | Race replay data, one pair of files per session |
| `report/make_figures.py` | Figures for the written report (not used by the app) |

## Repository

<https://github.com/AshtonLeisenring/CS3654TeamProject>
