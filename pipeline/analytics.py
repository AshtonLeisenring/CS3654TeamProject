"""Fit the dashboard's analytics and the report's statistics.

Usage (from the repo root, after `python -m pipeline.build`):
    python -m pipeline.analytics

Models are fitted here, offline, and only their results are saved to
data/processed/analytics/, so the dashboard starts instantly and every viewer
sees the same numbers.

What is fitted (all keys of summary.json):
  pca          PCA of the classifier features (explained variance, loadings)
  svd          SVD of the same standardised matrix: singular values, condition number
  lda          LDA projection and test accuracy
  classifier   random-forest tyre-compound classifier (confusion matrix, importance)
  comparison   logistic regression, LDA, Naive Bayes, KNN, decision tree and random
               forest compared with grouped 5-fold CV and on held-out races (ROC / AUC)
  regression   lap pace on tyre / race-phase features: OLS (F-test, t-tests, VIF,
               condition number) vs ridge (L2), lasso (L1) and elastic net
  tests        per-stint degradation slopes by compound: one-sample and Welch t-tests,
               one-way ANOVA F-test, Levene and Kruskal-Wallis checks
  clusters     driving-style K-means (with elbow / silhouette) and a Gaussian mixture

Data: clean laps (`is_clean`) on dry compounds from Race and Sprint sessions.
Pace features are normalised within each session, because raw lap and sector
times mostly encode the circuit. Columns derived from the label
(`compound_hardness`, `tyre_stress`) are never used as classifier features.

Weather (track/air temperature, humidity) is left out of the models: it is constant
within a session, so it acts as a session ID that lets a model memorise each race's
tyre mix. With whole sessions held out for testing it lowered balanced accuracy
(0.55 -> 0.50 in 5-fold grouped CV).

Every split holds out whole sessions (GroupShuffleSplit / GroupKFold on session_key),
so laps from one stint never sit on both sides.
"""

from __future__ import annotations

import argparse
import json
import logging
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, adjusted_rand_score, balanced_accuracy_score,
                             confusion_matrix, mean_squared_error, r2_score, roc_auc_score,
                             roc_curve, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit,
                                     cross_validate, validation_curve)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config
from .data import load_laps

log = logging.getLogger("pipeline.analytics")

ANALYTICS_DIR = config.PROCESSED_DIR / "analytics"
SEED = 3654
DRY = ["SOFT", "MEDIUM", "HARD"]
RACE_SESSIONS = ["Race", "Sprint"]
PLOT_SAMPLE = 4000            # points saved for the PCA / LDA scatter plots
CV_FOLDS = 5
ROC_GRID = np.linspace(0, 1, 51)   # false-positive rates the saved ROC curves are sampled at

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

# Regression: lap pace (% off session best) from tyre and race-phase features.
# Sector times are left out: they add up to the lap time, so they would explain it trivially.
REG_TARGET = "pct_off_session_best"
REG_FEATURES = {
    "tyre_age": "Tyre age (laps)",
    "stint_number": "Stint number",
    "race_progress": "Race progress (lap / total)",
    "speed_trap_vs_median": "Speed trap % vs session median",
    "is_medium": "Medium tyre (vs soft)",
    "is_hard": "Hard tyre (vs soft)",
}
ALPHAS = np.logspace(-4, 1, 16)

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
    df["is_medium"] = (df["compound"] == "MEDIUM").astype(float)
    df["is_hard"] = (df["compound"] == "HARD").astype(float)
    return df.reset_index(drop=True)


def plot_sample(df: pd.DataFrame, n: int = PLOT_SAMPLE) -> pd.Index:
    """Equal-sized random sample per compound, so no class hides the others."""
    per = n // len(DRY)
    return df.sample(frac=1, random_state=SEED).groupby("compound").head(per).index


def standardised(X: pd.DataFrame) -> np.ndarray:
    return StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))


def r(x, nd: int = 4):
    """Round a float for JSON (keeps NaN out of the file)."""
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


#================================ PCA / SVD / LDA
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


def fit_svd(df: pd.DataFrame) -> dict:
    """SVD of the standardised feature matrix (the same matrix PCA decomposes).

    The squared singular values are proportional to the PCA variances. The condition
    number (largest / smallest singular value) measures how close the columns are to
    being linearly dependent; the weakest right singular vector shows which columns.
    """
    X = standardised(df[list(FEATURES)])
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    energy = s ** 2 / np.sum(s ** 2)
    rank_k_error = [r(np.sqrt(np.sum(s[k:] ** 2) / np.sum(s ** 2))) for k in range(1, len(s) + 1)]
    weakest = (pd.Series(vt[-1], index=list(FEATURES.values()))
               .sort_values(key=abs, ascending=False).round(3))
    return {
        "singular_values": [r(v, 2) for v in s],
        "variance_share": energy.round(4).tolist(),
        "condition_number": r(s[0] / s[-1], 2),
        "rank_k_relative_error": rank_k_error,
        "weakest_direction": weakest.reset_index().set_axis(["feature", "weight"], axis=1)
                                    .to_dict("records"),
        "n_rows": int(X.shape[0]),
    }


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


#================================ classifiers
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


def _scaled(estimator):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


KNN_K = [5, 15, 31, 61, 121, 241]
TREE_DEPTH = [2, 4, 6, 8, 12, 16]


def compare_classifiers(df: pd.DataFrame, train: np.ndarray, test: np.ndarray) -> dict:
    """Six classifiers on the same features, the same CV folds and the same held-out races.

    KNN's k and the tree's depth are tuned by grouped CV on the training races only;
    the held-out races are touched once, by the final fits.
    """
    X, y, groups = df[list(FEATURES)], df["compound"], df["session_key"]
    X_tr, y_tr, g_tr = X.iloc[train], y.iloc[train], groups.iloc[train]
    X_te, y_te = X.iloc[test], y.iloc[test]
    folds = list(GroupKFold(n_splits=CV_FOLDS).split(X_tr, y_tr, g_tr))

    def tune(model, param, grid):
        tr, va = validation_curve(model, X_tr, y_tr, param_name=param, param_range=grid,
                                  cv=folds, scoring="balanced_accuracy", n_jobs=-1)
        best = grid[int(np.argmax(va.mean(axis=1)))]
        curve = [{"value": v, "train": r(a), "cv": r(b), "cv_sd": r(c)}
                 for v, a, b, c in zip(grid, tr.mean(axis=1), va.mean(axis=1), va.std(axis=1))]
        return best, curve

    best_k, knn_curve = tune(_scaled(KNeighborsClassifier()),
                             "kneighborsclassifier__n_neighbors", KNN_K)
    tree = make_pipeline(SimpleImputer(strategy="median"),
                         DecisionTreeClassifier(min_samples_leaf=20, class_weight="balanced",
                                                random_state=SEED))
    best_depth, tree_curve = tune(tree, "decisiontreeclassifier__max_depth", TREE_DEPTH)
    log.info("Tuned KNN k=%d, tree depth=%d", best_k, best_depth)

    models = {
        "Logistic regression": _scaled(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "LDA": _scaled(LinearDiscriminantAnalysis()),
        "Naive Bayes": _scaled(GaussianNB()),
        f"KNN (k={best_k})": _scaled(KNeighborsClassifier(n_neighbors=best_k)),
        f"Decision tree (depth {best_depth})": tree.set_params(
            decisiontreeclassifier__max_depth=best_depth),
        "Random forest": forest(),
    }

    rows, roc, fitted = [], {}, {}
    for name, model in models.items():
        cv = cross_validate(model, X_tr, y_tr, cv=folds, n_jobs=1 if "forest" in name else -1,
                            scoring={"bal": "balanced_accuracy", "auc": "roc_auc_ovr"})
        model.fit(X_tr, y_tr)
        fitted[name] = model
        proba = model.predict_proba(X_te)
        pred = model.classes_[proba.argmax(axis=1)]
        per_class_auc, curves = {}, {}
        for j, cls in enumerate(model.classes_):
            fpr, tpr, _ = roc_curve(y_te == cls, proba[:, j])
            per_class_auc[cls] = r(roc_auc_score(y_te == cls, proba[:, j]))
            curves[cls] = np.interp(ROC_GRID, fpr, tpr).round(4).tolist()
        curves["macro"] = np.mean([curves[c] for c in DRY], axis=0).round(4).tolist()
        roc[name] = curves
        rows.append({
            "model": name,
            "cv_balanced_accuracy": r(cv["test_bal"].mean()), "cv_balanced_accuracy_sd": r(cv["test_bal"].std()),
            "cv_auc": r(cv["test_auc"].mean()), "cv_auc_sd": r(cv["test_auc"].std()),
            "test_accuracy": r(accuracy_score(y_te, pred)),
            "test_balanced_accuracy": r(balanced_accuracy_score(y_te, pred)),
            "test_auc": r(roc_auc_score(y_te, proba, multi_class="ovr", average="macro",
                                        labels=model.classes_)),
            "test_auc_by_class": per_class_auc,
            "fit_cv_folds": CV_FOLDS,
        })
        log.info("%-24s CV bal %.3f  CV AUC %.3f  test bal %.3f  test AUC %.3f", name,
                 rows[-1]["cv_balanced_accuracy"], rows[-1]["cv_auc"],
                 rows[-1]["test_balanced_accuracy"], rows[-1]["test_auc"])

    logit = fitted["Logistic regression"][-1]
    logit_coef = pd.DataFrame(logit.coef_.T, index=list(FEATURES.values()),
                              columns=logit.classes_).round(3)
    return {
        "models": rows,
        "roc_fpr": ROC_GRID.round(3).tolist(),
        "roc": roc,
        "tuning": {"knn_k": knn_curve, "tree_depth": tree_curve,
                   "best_knn_k": int(best_k), "best_tree_depth": int(best_depth)},
        "logistic_coefficients": logit_coef.reset_index(names="feature").to_dict("records"),
        "chance_auc": 0.5,
        "cv": f"GroupKFold({CV_FOLDS}) over training races; test = held-out races",
    }


#================================ regression
def _ols(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """OLS with classic and session-clustered standard errors, plus the overall F-test."""
    n, p = X.shape
    A = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = n - p - 1
    sigma2 = resid @ resid / dof
    bread = np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(bread) * sigma2)

    # Laps from one race share conditions, so classic SEs are too small;
    # the clustered (sandwich) SEs treat each race as one independent unit.
    scores = pd.DataFrame(A * resid[:, None]).groupby(groups).sum().to_numpy()
    n_groups = scores.shape[0]
    scale = n_groups / (n_groups - 1) * (n - 1) / dof
    se_cl = np.sqrt(np.diag(scale * bread @ (scores.T @ scores) @ bread))

    t, t_cl = beta / se, beta / se_cl
    r2 = 1 - resid @ resid / np.sum((y - y.mean()) ** 2)
    f = (r2 / p) / ((1 - r2) / dof)
    return {"beta": beta, "se": se, "t": t, "p": 2 * stats.t.sf(np.abs(t), dof),
            "se_cl": se_cl, "p_cl": 2 * stats.t.sf(np.abs(t_cl), n_groups - 1),
            "r2": r2, "adj_r2": 1 - (1 - r2) * (n - 1) / dof,
            "f": f, "f_p": stats.f.sf(f, p, dof), "df": (p, dof), "n_groups": n_groups}


def vif(X: np.ndarray) -> np.ndarray:
    """VIF_j = 1 / (1 - R^2_j) = j-th diagonal of the inverse correlation matrix."""
    return np.diag(np.linalg.inv(np.corrcoef(X, rowvar=False)))


def fit_regression(df: pd.DataFrame, train: np.ndarray, test: np.ndarray) -> dict:
    cols, labels = list(REG_FEATURES), list(REG_FEATURES.values())
    d = df[[*cols, REG_TARGET, "session_key"]]
    keep = d.notna().all(axis=1).to_numpy()
    tr = np.intersect1d(train, np.flatnonzero(keep))
    te = np.intersect1d(test, np.flatnonzero(keep))

    scaler = StandardScaler().fit(d.iloc[tr][cols])
    X_tr, X_te = scaler.transform(d.iloc[tr][cols]), scaler.transform(d.iloc[te][cols])
    y_tr, y_te = d.iloc[tr][REG_TARGET].to_numpy(), d.iloc[te][REG_TARGET].to_numpy()
    g_tr = d.iloc[tr]["session_key"].to_numpy()
    folds = list(GroupKFold(n_splits=CV_FOLDS).split(X_tr, y_tr, g_tr))

    ols = _ols(X_tr, y_tr, g_tr)
    v = vif(X_tr)
    _, s, _ = np.linalg.svd(X_tr, full_matrices=False)

    searches = {
        "OLS": (LinearRegression(), {}),
        "Ridge (L2)": (Ridge(), {"alpha": np.logspace(-2, 4, 13)}),
        "Lasso (L1)": (Lasso(max_iter=20000), {"alpha": ALPHAS}),
        "Elastic net": (ElasticNet(max_iter=20000),
                        {"alpha": ALPHAS, "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]}),
    }
    models, coefs = [], {"feature": labels}
    for name, (est, grid) in searches.items():
        search = GridSearchCV(est, grid or {"fit_intercept": [True]}, cv=folds,
                              scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_tr, y_tr)
        best = search.best_estimator_
        pred = best.predict(X_te)
        coefs[name] = best.coef_.round(4).tolist()
        models.append({
            "model": name,
            "params": {k: r(v_, 5) for k, v_ in search.best_params_.items() if k != "fit_intercept"},
            "cv_rmse": r(-search.best_score_),
            "test_rmse": r(np.sqrt(mean_squared_error(y_te, pred))),
            "test_r2": r(r2_score(y_te, pred)),
            "n_zero_coefs": int(np.sum(np.isclose(best.coef_, 0))),
        })
        log.info("%-12s %s  test RMSE %.3f  R2 %.3f", name, models[-1]["params"],
                 models[-1]["test_rmse"], models[-1]["test_r2"])

    # Lasso path: how coefficients shrink to zero as alpha grows (for a plot)
    path = [{"alpha": r(a, 5), **{lab: r(c) for lab, c in
                                  zip(labels, Lasso(alpha=a, max_iter=20000).fit(X_tr, y_tr).coef_)}}
            for a in ALPHAS]

    table = [{"feature": lab, "coef": r(b), "se": r(se), "t": r(t, 2), "p": r(p, 6),
              "se_clustered": r(sc), "p_clustered": r(pc, 6), "vif": r(vv, 2)}
             for lab, b, se, t, p, sc, pc, vv in zip(
                 ["(intercept)", *labels], ols["beta"], ols["se"], ols["t"], ols["p"],
                 ols["se_cl"], ols["p_cl"], [np.nan, *v])]
    return {
        "target": "Lap time % off session best",
        "features_standardised": True,
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "ols": {"coefficients": table, "r2": r(ols["r2"]), "adj_r2": r(ols["adj_r2"]),
                "f_statistic": r(ols["f"], 2), "f_p_value": float(ols["f_p"]),
                "f_df": list(ols["df"]), "n_clusters": int(ols["n_groups"]),
                "condition_number": r(s[0] / s[-1], 2)},
        "models": models,
        "coefficients": pd.DataFrame(coefs).to_dict("records"),
        "lasso_path": path,
    }


#================================ hypothesis tests
def stint_tests(df: pd.DataFrame) -> dict:
    """Does lap time rise faster on softer tyres? One degradation slope per stint.

    `degradation_slope` is the OLS slope of lap time on tyre age within a stint
    (pipeline/features.py), so each stint is one independent observation, unlike laps.
    In races it also contains the fuel-burn gain, so it understates pure tyre wear.
    """
    st = (df.drop_duplicates(["session_key", "driver_number", "stint_number"])
          .dropna(subset=["degradation_slope"]))
    groups = {c: st.loc[st["compound"] == c, "degradation_slope"].to_numpy() for c in DRY}

    describe = {c: {"n": int(len(g)), "mean": r(g.mean(), 5), "median": r(np.median(g), 5),
                    "sd": r(g.std(ddof=1), 5)} for c, g in groups.items()}
    one_sample = {}
    for c, g in groups.items():
        t = stats.ttest_1samp(g, 0.0)
        one_sample[c] = {"t": r(t.statistic, 3), "p": float(t.pvalue)}

    pairs = []
    n_pairs = len(DRY) * (len(DRY) - 1) // 2
    for a, b in combinations(DRY, 2):
        t = stats.ttest_ind(groups[a], groups[b], equal_var=False)
        pooled = np.sqrt((groups[a].var(ddof=1) + groups[b].var(ddof=1)) / 2)
        pairs.append({"a": a, "b": b, "mean_diff": r(groups[a].mean() - groups[b].mean(), 5),
                      "t": r(t.statistic, 3), "df": r(t.df, 1), "p": float(t.pvalue),
                      "p_bonferroni": min(1.0, float(t.pvalue) * n_pairs),
                      "cohens_d": r((groups[a].mean() - groups[b].mean()) / pooled, 3)})

    anova = stats.f_oneway(*groups.values())
    levene = stats.levene(*groups.values())
    kruskal = stats.kruskal(*groups.values())
    var_ratio = groups["SOFT"].var(ddof=1) / groups["HARD"].var(ddof=1)
    n_s, n_h = len(groups["SOFT"]), len(groups["HARD"])
    f_var_p = 2 * min(stats.f.sf(var_ratio, n_s - 1, n_h - 1), stats.f.cdf(var_ratio, n_s - 1, n_h - 1))
    return {
        "variable": "Degradation slope (s per lap of tyre age), one per stint",
        "n_stints": int(len(st)),
        "by_compound": describe,
        "one_sample_t_vs_zero": one_sample,
        "welch_t_pairs": pairs,
        "anova_f": {"f": r(anova.statistic, 3), "p": float(anova.pvalue),
                    "df": [len(DRY) - 1, int(len(st) - len(DRY))]},
        "variance_f_soft_vs_hard": {"f": r(var_ratio, 3), "p": float(f_var_p),
                                    "df": [n_s - 1, n_h - 1]},
        "levene": {"w": r(levene.statistic, 3), "p": float(levene.pvalue)},
        "kruskal_wallis": {"h": r(kruskal.statistic, 3), "p": float(kruskal.pvalue)},
    }


#================================ driving styles
def _name_clusters(centres: np.ndarray, style_cols: list[str]) -> dict[int, str]:
    """Name each cluster by its strongest trait (centre in standardised units)."""
    names, used = {}, set()
    for c, centre in enumerate(centres):
        for j in np.argsort(-np.abs(centre)):
            name = STYLE_NAMES[(style_cols[j], int(np.sign(centre[j])) or 1)]
            if name not in used:
                break
        names[c] = name
        used.add(name)
    return names


def fit_clusters(laps: pd.DataFrame, k: int = 3) -> tuple[pd.DataFrame | None, dict]:
    """Driving style per driver per race, relative to the field at that race.

    K-means (with elbow and silhouette over k) and a full-covariance Gaussian mixture
    (BIC over k) are fitted on the same standardised points.
    """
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
    per["cluster"] = pd.Series(km.labels_).map(_name_clusters(km.cluster_centers_, style_cols))
    k_selection = []
    for kk in range(2, 7):
        m = KMeans(n_clusters=kk, n_init=20, random_state=SEED).fit(scaled)
        k_selection.append({"k": kk, "inertia": r(m.inertia_, 2),
                            "silhouette": r(silhouette_score(scaled, m.labels_))})

    gmm_bic = []
    for kk in range(1, 7):
        g = GaussianMixture(kk, covariance_type="full", n_init=5, random_state=SEED).fit(scaled)
        gmm_bic.append({"k": kk, "bic": r(g.bic(scaled), 2), "aic": r(g.aic(scaled), 2)})
    gmm = GaussianMixture(k, covariance_type="full", n_init=5, random_state=SEED).fit(scaled)
    prob = gmm.predict_proba(scaled)
    gmm_labels = prob.argmax(axis=1)
    # give each GMM component the name of the K-means cluster it overlaps most
    # (one-to-one matching), so the two methods can be compared side by side
    overlap = confusion_matrix(km.labels_, gmm_labels, labels=range(k))
    km_idx, gmm_idx = linear_sum_assignment(-overlap)
    km_names = _name_clusters(km.cluster_centers_, style_cols)
    per["gmm_cluster"] = pd.Series(gmm_labels).map(
        {g: km_names[c] for c, g in zip(km_idx, gmm_idx)})
    per["gmm_prob"] = prob.max(axis=1)

    centroids = (per.groupby("cluster")[style_cols].mean().round(2)
                 .reset_index().to_dict("records"))
    info = {"n_points": len(per), "k": k, "seasons": sorted(int(s) for s in per["season"].unique()),
            "centroids": centroids,
            "silhouette": r(silhouette_score(scaled, km.labels_)),
            "k_selection": k_selection,
            "gmm": {
                "k": k, "covariance": "full",
                "bic_by_k": gmm_bic,
                "best_k_by_bic": int(min(gmm_bic, key=lambda x: x["bic"])["k"]),
                "sizes": per["gmm_cluster"].value_counts().to_dict(),
                "weights": gmm.weights_.round(3).tolist(),
                "mean_max_probability": r(prob.max(axis=1).mean()),
                "share_uncertain": r((prob.max(axis=1) < 0.8).mean()),
                "adjusted_rand_vs_kmeans": r(adjusted_rand_score(km.labels_, gmm_labels)),
                "same_label_as_kmeans": r((per["gmm_cluster"] == per["cluster"]).mean()),
                "centroids": (per.groupby("gmm_cluster")[style_cols].mean().round(2)
                              .reset_index().to_dict("records")),
            }}
    cols = ["driver", "team", "season", "event_name", *style_cols, "cluster",
            "gmm_cluster", "gmm_prob"]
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
    svd_info = fit_svd(df)
    lda_points, lda_info = fit_lda(df, train, test)
    clf = fit_classifier(df, train, test)
    comparison = compare_classifiers(df, train, test)
    regression = fit_regression(df, train, test)
    tests = stint_tests(df)
    clusters, cluster_info = fit_clusters(laps)

    pca_points.to_parquet(ANALYTICS_DIR / "pca.parquet", index=False)
    lda_points.to_parquet(ANALYTICS_DIR / "lda.parquet", index=False)
    if clusters is not None:
        clusters.to_parquet(ANALYTICS_DIR / "clusters.parquet", index=False)
    summary = {
        "data": {"laps": len(df), "sessions": int(df["session_key"].nunique()),
                 "seasons": sorted(int(s) for s in df["season"].unique()),
                 "features": FEATURES, "compound_counts": df["compound"].value_counts().to_dict()},
        "pca": pca_info, "svd": svd_info, "lda": lda_info, "classifier": clf,
        "comparison": comparison, "regression": regression, "tests": tests,
        "clusters": cluster_info,
    }
    (ANALYTICS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("PCA: first 2 components explain %.0f%%; SVD condition number %.1f",
             100 * sum(pca_info["explained_variance_ratio"][:2]), svd_info["condition_number"])
    log.info("LDA test accuracy %.1f%%; classifier accuracy %.1f%% (balanced %.1f%%, "
             "strategy-only balanced %.1f%%, majority baseline %.1f%%)",
             100 * lda_info["test_accuracy"], 100 * clf["accuracy"], 100 * clf["balanced_accuracy"],
             100 * clf["strategy_only_balanced_accuracy"], 100 * clf["baseline_accuracy"])
    log.info("Stint slopes ANOVA F=%.2f p=%.3g", tests["anova_f"]["f"], tests["anova_f"]["p"])
    log.info("Clusters: %s", {k: v for k, v in cluster_info.items() if k != "gmm"})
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
