"""Fit the dashboard's analytics (PCA, LDA, tyre-compound classifier, driving-style K-means).

Usage (from the repo root, after `python -m pipeline.build`):
    python -m pipeline.analytics

Models are fitted here, offline, and only their results are saved to
data/processed/analytics/, so the dashboard starts instantly and every viewer
sees the same numbers.

Data: clean laps (`is_clean`) on dry compounds from Race and Sprint sessions.
Pace features are normalised within each session, because raw lap and sector
times mostly encode the circuit. Columns derived from the label
(`compound_hardness`, `tyre_stress`) are never used as features.

Weather (track/air temperature, humidity) is left out of the models: it is constant
within a session, so it acts as a session ID that lets a model memorise each race's
tyre mix. With whole sessions held out for testing it lowered balanced accuracy
(0.55 -> 0.50 in 5-fold grouped CV).
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .data import load_laps

log = logging.getLogger("pipeline.analytics")

ANALYTICS_DIR = config.PROCESSED_DIR / "analytics"
SEED = 3654
DRY = ["SOFT", "MEDIUM", "HARD"]
RACE_SESSIONS = ["Race", "Sprint"]
PLOT_SAMPLE = 4000            # points saved for the PCA / LDA scatter plots

# feature column -> label shown in the dashboard
FEATURES = {
    "tyre_age": "Tyre age (laps)",
    "stint_number": "Stint number",
    "race_progress": "Race progress (lap / total)",
    "pct_off_session_best": "Lap time % off session best",
    "s1_pct_off_best": "Sector 1 % off session best",
    "s2_pct_off_best": "Sector 2 % off session best",
    "s3_pct_off_best": "Sector 3 % off session best",
    "speed_trap_vs_median": "Speed trap % vs session median",
}
# Strategy-only subset, fitted as a comparison: how much do timing features add?
STRATEGY = ["tyre_age", "stint_number", "race_progress"]

# driving-style features (per-lap telemetry, compared with the field at the same race)
STYLE = {
    "pct_full_throttle": "throttle_pct",
    "pct_braking": "braking_pct",
    "corner_min_speed": "corner_speed",
}
STYLE_NAMES = {
    ("throttle_pct", 1): "Flat-out", ("throttle_pct", -1): "Lift and coast",
    ("braking_pct", 1): "Heavy braking", ("braking_pct", -1): "Light braking",
    ("corner_speed", 1): "High corner speed", ("corner_speed", -1): "Slow corners",
}


#================================ features
def race_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Clean dry-tyre race laps with session-normalised features."""
    df = laps[laps["is_clean"] & laps["session_type"].isin(RACE_SESSIONS)
              & laps["compound"].isin(DRY)].copy()
    df["compound"] = df["compound"].astype(str)
    by_session = df.groupby("session_key")
    for i in (1, 2, 3):
        best = by_session[f"sector_{i}"].transform("min")
        df[f"s{i}_pct_off_best"] = 100 * (df[f"sector_{i}"] / best - 1)
    df["speed_trap_vs_median"] = 100 * (df["speed_trap"] / by_session["speed_trap"].transform("median") - 1)
    df["race_progress"] = df["lap_number"] / by_session["lap_number"].transform("max")
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df.reset_index(drop=True)


def plot_sample(df: pd.DataFrame, n: int = PLOT_SAMPLE) -> pd.Index:
    """Equal-sized random sample per compound, so no class hides the others."""
    per = n // len(DRY)
    return df.sample(frac=1, random_state=SEED).groupby("compound").head(per).index


#================================ models
def fit_pca(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          PCA(random_state=SEED))
    scores = model.fit_transform(df[list(FEATURES)])
    pca = model[-1]
    idx = plot_sample(df)
    points = pd.DataFrame({"PC1": scores[idx, 0], "PC2": scores[idx, 1],
                           "label": df.loc[idx, "compound"].to_numpy()})
    loadings = pd.DataFrame(pca.components_[:2].T, index=list(FEATURES.values()),
                            columns=["PC1", "PC2"]).round(3)
    info = {"explained_variance_ratio": pca.explained_variance_ratio_.round(4).tolist(),
            "loadings": loadings.reset_index(names="feature").to_dict("records"),
            "n_laps": len(df)}
    return points, info


def fit_lda(df: pd.DataFrame, train: np.ndarray, test: np.ndarray) -> tuple[pd.DataFrame, dict]:
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LinearDiscriminantAnalysis(n_components=2))
    X, y = df[list(FEATURES)], df["compound"]
    model.fit(X.iloc[train], y.iloc[train])
    idx = plot_sample(df.iloc[test])
    proj = model.transform(X.loc[idx])
    points = pd.DataFrame({"LD1": proj[:, 0], "LD2": proj[:, 1],
                           "tires": y.loc[idx].to_numpy()})
    lda = model[-1]
    info = {"test_accuracy": round(float(accuracy_score(y.iloc[test], model.predict(X.iloc[test]))), 4),
            "explained_variance_ratio": lda.explained_variance_ratio_.round(4).tolist()}
    return points, info


def forest():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                               n_jobs=-1, random_state=SEED))


def fit_classifier(df: pd.DataFrame, train: np.ndarray, test: np.ndarray) -> dict:
    X, y = df[list(FEATURES)], df["compound"]
    model = forest().fit(X.iloc[train], y.iloc[train])
    strategy_only = forest().fit(df[STRATEGY].iloc[train], y.iloc[train])
    pred = model.predict(X.iloc[test])
    y_test = y.iloc[test]

    cm = confusion_matrix(y_test, pred, labels=DRY)
    imp = permutation_importance(model, X.iloc[test], y_test, n_repeats=5,
                                 random_state=SEED, n_jobs=-1, scoring="balanced_accuracy")
    importance = (pd.DataFrame({"feature": list(FEATURES.values()), "importance": imp.importances_mean})
                  .sort_values("importance", ascending=False).round(4))
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, pred)), 4),
        "baseline_accuracy": round(float(y_test.value_counts(normalize=True).max()), 4),
        "strategy_only_balanced_accuracy": round(float(balanced_accuracy_score(
            y_test, strategy_only.predict(df[STRATEGY].iloc[test]))), 4),
        "labels": DRY,
        "confusion": cm.tolist(),
        "importance": importance.to_dict("records"),
        "n_train": int(len(train)), "n_test": int(len(test)),
        "n_test_sessions": int(df.iloc[test]["session_key"].nunique()),
    }


def fit_clusters(laps: pd.DataFrame, k: int = 3) -> tuple[pd.DataFrame | None, dict]:
    """Driving style per driver per race, relative to the field at that race."""
    if "tel_valid" not in laps:
        return None, {"skipped": "no telemetry in laps.parquet (run pipeline.build --telemetry Race)"}
    tel = laps[laps["is_clean"] & laps["tel_valid"] & laps["session_type"].isin(["Race"])]
    if tel.empty:
        return None, {"skipped": "no valid telemetry laps"}
    per = (tel.groupby(["season", "event_name", "session_key", "driver", "team"], observed=True)
           [list(STYLE)].mean().dropna().reset_index().rename(columns=STYLE))
    # compare with the field at the same race, so circuits don't form their own clusters
    style_cols = list(STYLE.values())
    per[style_cols] = per[style_cols] - per.groupby("session_key")[style_cols].transform("mean")

    scaled = StandardScaler().fit_transform(per[style_cols])
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(scaled)
    per["cluster"] = km.labels_

    # name each cluster by its strongest trait (centroid in standardised units)
    names, used = {}, set()
    for c, centre in enumerate(km.cluster_centers_):
        for j in np.argsort(-np.abs(centre)):
            name = STYLE_NAMES[(style_cols[j], int(np.sign(centre[j])) or 1)]
            if name not in used:
                break
        names[c] = name
        used.add(name)
    per["cluster"] = per["cluster"].map(names)
    centroids = (per.groupby("cluster")[style_cols].mean().round(2)
                 .reset_index().to_dict("records"))
    info = {"n_points": len(per), "k": k, "seasons": sorted(int(s) for s in per["season"].unique()),
            "centroids": centroids}
    cols = ["driver", "team", "season", "event_name", *style_cols, "cluster"]
    return per[cols].round(3), info


#================================ CLI
def build() -> dict:
    ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)
    laps = load_laps()
    df = race_laps(laps)
    log.info("%d clean dry race laps from %d sessions", len(df), df["session_key"].nunique())

    # hold out whole sessions, so laps from the same stint never sit on both sides
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
                       .split(df, groups=df["session_key"]))

    pca_points, pca_info = fit_pca(df)
    lda_points, lda_info = fit_lda(df, train, test)
    clf = fit_classifier(df, train, test)
    clusters, cluster_info = fit_clusters(laps)

    pca_points.to_parquet(ANALYTICS_DIR / "pca.parquet", index=False)
    lda_points.to_parquet(ANALYTICS_DIR / "lda.parquet", index=False)
    if clusters is not None:
        clusters.to_parquet(ANALYTICS_DIR / "clusters.parquet", index=False)
    summary = {
        "data": {"laps": len(df), "sessions": int(df["session_key"].nunique()),
                 "seasons": sorted(int(s) for s in df["season"].unique()),
                 "features": FEATURES, "compound_counts": df["compound"].value_counts().to_dict()},
        "pca": pca_info, "lda": lda_info, "classifier": clf, "clusters": cluster_info,
    }
    (ANALYTICS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("PCA: first 2 components explain %.0f%%",
             100 * sum(pca_info["explained_variance_ratio"][:2]))
    log.info("LDA test accuracy %.1f%%; classifier accuracy %.1f%% (balanced %.1f%%, "
             "strategy-only balanced %.1f%%, majority baseline %.1f%%)",
             100 * lda_info["test_accuracy"], 100 * clf["accuracy"], 100 * clf["balanced_accuracy"],
             100 * clf["strategy_only_balanced_accuracy"], 100 * clf["baseline_accuracy"])
    log.info("Clusters: %s", cluster_info)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-q", "--quiet", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    build()


if __name__ == "__main__":
    main()
