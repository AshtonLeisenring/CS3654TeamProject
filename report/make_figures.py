"""Figures and extra statistics for the written report.

NOTE: this script is for Nakul Kumar's individual report only. The dashboard (main.py,
backend.py) does not import or depend on it, so it can be ignored when working on the app.

Usage (from the repo root, after `python -m pipeline.build` and `python -m pipeline.analytics`):
    python -m report.make_figures

Reads data/processed/laps.parquet and data/processed/analytics/summary.json, and writes
report/figures/*.pdf plus report/figures/extra.json (numbers quoted in the report).

Most model results come straight from summary.json (pipeline/analytics.py), so the report
and the dashboard show the same numbers. This script adds the analyses that only the
report needs: normality tests, a label-permutation test, a cluster bootstrap, a split
leakage check, circuit similarity, autocorrelation of lap times, and anomaly detection.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, cross_val_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline import config
from pipeline.analytics import (DRY, FEATURES, REG_FEATURES, REG_TARGET, SEED, race_laps,
                                standardised)
from pipeline.data import load_laps

OUT = Path(__file__).resolve().parent / "figures"
SUMMARY = config.PROCESSED_DIR / "analytics" / "summary.json"

COLOURS = {"SOFT": "#d62728", "MEDIUM": "#e0a800", "HARD": "#7f7f7f",
           "INTERMEDIATE": "#2ca02c", "WET": "#1f77b4"}
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
                     "axes.titlesize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
extra: dict = {}


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def rf(n_estimators: int = 100):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=SEED))


#================================ data cleaning
def cleaning(laps: pd.DataFrame) -> None:
    report = json.loads(config.REPORT_PATH.read_text())
    drops = report["dropped_from_clean"]
    labels = {"slower_than_107pct": "Slower than 107%", "pit_out_lap": "Pit out-lap",
              "pit_in_lap": "Pit in-lap", "missing_lap_duration": "No lap time",
              "sector_sum_mismatch": "Sectors ≠ lap time"}
    s = pd.Series({labels[k]: v for k, v in drops.items()}).sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 2.4))
    ax.barh(s.index, s.values, color="#4c72b0")
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {v:,}", va="center", fontsize=8)
    ax.set_xlabel("Laps flagged (a lap can fail several rules)")
    ax.set_title(f"Why laps are not clean ({report['clean_laps']:,} of {report['laps']:,} kept)")
    ax.set_xlim(0, s.max() * 1.18)
    save(fig, "cleaning_rules")

    miss = pd.Series(report["missing_fraction"])
    miss = miss[~miss.index.str.startswith(("tel_", "lap_distance")) &
                ~miss.index.isin(["avg_speed", "top_speed", "min_speed", "corner_min_speed",
                                  "n_corners", "pct_full_throttle", "pct_braking",
                                  "pct_drs_open", "gear_shifts", "avg_rpm", "max_rpm",
                                  "max_accel_g", "max_decel_g"])].sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.barh(miss.index, 100 * miss.values, color="#dd8452")
    ax.set_xlabel("Missing (% of all laps)")
    ax.set_title("Missing values after cleaning (telemetry columns omitted)")
    save(fig, "missingness")

    # Outlier rules compared on race laps that have a lap time
    race = laps[laps["session_type"].isin(["Race", "Sprint"]) & laps["lap_duration"].notna()].copy()
    g = race.groupby("session_key")["lap_duration"]
    q1, q3 = g.transform(lambda x: x.quantile(0.25)), g.transform(lambda x: x.quantile(0.75))
    iqr = q3 - q1
    z = (race["lap_duration"] - g.transform("mean")) / g.transform("std")
    rules = pd.DataFrame({
        "107% rule": ~race["is_quicklap"],
        "IQR (1.5×)": (race["lap_duration"] > q3 + 1.5 * iqr) | (race["lap_duration"] < q1 - 1.5 * iqr),
        "|z| > 3": z.abs() > 3,
    })
    pit = race["is_pit_in_lap"] | race["is_pit_out_lap"]
    lap1 = race["lap_number"] == 1
    tab = {name: {"flagged": int(col.sum()), "pct": round(100 * col.mean(), 2),
                  "pit_or_lap1_share": round(100 * (col & (pit | lap1)).sum() / max(col.sum(), 1), 1)}
           for name, col in rules.items()}
    tab["agreement"] = {
        "iqr_also_107": round(100 * (rules["IQR (1.5×)"] & rules["107% rule"]).sum()
                              / rules["IQR (1.5×)"].sum(), 1),
        "z_also_107": round(100 * (rules["|z| > 3"] & rules["107% rule"]).sum()
                            / rules["|z| > 3"].sum(), 1),
        "n_race_laps": int(len(race)),
    }
    extra["outlier_rules"] = tab

    # Lap-time distribution of one race before / after cleaning
    pick = laps[(laps["season"] == 2025) & (laps["event_name"] == "Chinese Grand Prix")
                & (laps["session_type"] == "Race")]
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    bins = np.linspace(pick["lap_duration"].min(), min(pick["lap_duration"].max(), 140), 60)
    ax.hist(pick["lap_duration"].dropna(), bins=bins, color="#c0c0c0", label="All laps")
    ax.hist(pick.loc[pick["is_clean"], "lap_duration"], bins=bins, color="#4c72b0",
            label="Clean laps")
    ax.set_yscale("log")
    ax.set_xlabel("Lap time (s)")
    ax.set_ylabel("Laps (log scale)")
    ax.set_title("2025 Chinese GP race: lap times before and after cleaning")
    ax.legend()
    save(fig, "cleaning_hist")
    extra["china_2025"] = {"all": int(pick["lap_duration"].notna().sum()),
                           "clean": int(pick["is_clean"].sum()),
                           "max_all": round(float(pick["lap_duration"].max()), 1),
                           "max_clean": round(float(pick.loc[pick["is_clean"], "lap_duration"].max()), 1)}


#================================ bias and randomisation
def bias_and_randomisation(df: pd.DataFrame, train, test) -> None:
    X, y, groups = df[list(FEATURES)], df["compound"], df["session_key"]

    # 1. class balance and season balance
    counts = y.value_counts().reindex(DRY)
    by_season = df.groupby(["season", "compound"]).size().unstack()[DRY]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5))
    axes[0].bar(counts.index, counts.values, color=[COLOURS[c] for c in DRY])
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, f"{v / counts.sum():.0%}", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("Clean race laps per compound")
    axes[0].set_ylabel("Laps")
    share = by_season.div(by_season.sum(axis=1), axis=0)
    bottom = np.zeros(len(share))
    for c in DRY:
        axes[1].bar(share.index.astype(str), share[c], bottom=bottom, color=COLOURS[c], label=c)
        bottom += share[c].to_numpy()
    axes[1].set_title("Compound share by season")
    axes[1].legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.35, 1))
    save(fig, "class_balance")
    extra["season_soft_share"] = share["SOFT"].round(3).to_dict()

    # 2. leakage: random lap-level folds vs whole-session folds
    sub = df.sample(30000, random_state=SEED)
    Xs, ys, gs = sub[list(FEATURES)], sub["compound"], sub["session_key"]
    random_cv = cross_val_score(rf(), Xs, ys, scoring="balanced_accuracy",
                                cv=KFold(5, shuffle=True, random_state=SEED))
    group_cv = cross_val_score(rf(), Xs, ys, scoring="balanced_accuracy",
                               cv=GroupKFold(5), groups=gs)
    extra["leakage"] = {"random_kfold": [round(random_cv.mean(), 4), round(random_cv.std(), 4)],
                        "group_kfold": [round(group_cv.mean(), 4), round(group_cv.std(), 4)],
                        "n": len(sub)}

    # 3. label-permutation test on held-out races
    tr = np.random.default_rng(SEED).choice(train, size=min(25000, len(train)), replace=False)
    model = rf().fit(X.iloc[tr], y.iloc[tr])
    observed = balanced_accuracy_score(y.iloc[test], model.predict(X.iloc[test]))
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(100):
        perm = rng.permutation(y.iloc[tr].to_numpy())
        m = rf(60).fit(X.iloc[tr], perm)
        null.append(balanced_accuracy_score(y.iloc[test], m.predict(X.iloc[test])))
    null = np.array(null)
    p = (1 + np.sum(null >= observed)) / (1 + len(null))
    extra["permutation"] = {"observed": round(observed, 4), "null_mean": round(null.mean(), 4),
                            "null_sd": round(null.std(), 4), "null_max": round(null.max(), 4),
                            "p": round(p, 4), "n_perm": len(null)}

    # 4. cluster bootstrap of the held-out balanced accuracy (resample races)
    pred = pd.Series(model.predict(X.iloc[test]), index=X.index[test])
    test_df = pd.DataFrame({"y": y.iloc[test], "pred": pred, "g": groups.iloc[test]})
    sessions = test_df["g"].unique()
    by_g = {g: d for g, d in test_df.groupby("g")}
    boots = []
    for _ in range(1000):
        pick = rng.choice(sessions, size=len(sessions), replace=True)
        d = pd.concat([by_g[g] for g in pick])
        boots.append(balanced_accuracy_score(d["y"], d["pred"]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    extra["bootstrap"] = {"ci95": [round(lo, 4), round(hi, 4)], "n_boot": 1000,
                          "n_sessions": int(len(sessions))}

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5))
    axes[0].hist(null, bins=20, color="#c0c0c0", label="Shuffled labels")
    axes[0].axvline(observed, color="#d62728", lw=2, label=f"Real labels ({observed:.3f})")
    axes[0].axvline(1 / 3, color="k", ls=":", lw=1, label="Chance (1/3)")
    axes[0].set_xlabel("Balanced accuracy, held-out races")
    axes[0].set_title(f"Permutation test ({len(null)} shuffles)")
    axes[0].legend(fontsize=7)
    axes[1].hist(boots, bins=30, color="#4c72b0")
    for v in (lo, hi):
        axes[1].axvline(v, color="k", ls="--", lw=1)
    axes[1].set_xlabel("Balanced accuracy")
    axes[1].set_title("Bootstrap over held-out races (95% CI)")
    save(fig, "randomisation")


#================================ statistics and similarity
def statistics(df: pd.DataFrame, laps: pd.DataFrame) -> None:
    desc = (df.groupby("compound")[["lap_duration", "pct_off_session_best", "tyre_age",
                                    "speed_trap"]]
            .agg(["count", "mean", "median", "std"]).reindex(DRY).round(3))
    extra["describe_by_compound"] = {c: desc.loc[c].unstack().to_dict() for c in DRY}

    # normality, three tests, on lap pace (% off session best)
    x = df["pct_off_session_best"].dropna().to_numpy()
    rng = np.random.default_rng(SEED)
    sample = rng.choice(x, 5000, replace=False)
    sw = stats.shapiro(sample)
    ks = stats.kstest((x - x.mean()) / x.std(ddof=1), "norm")
    ad = stats.anderson(x, dist="norm")
    log_x = np.log(x + 0.01)
    sw_log = stats.shapiro(rng.choice(log_x, 5000, replace=False))
    slopes = (df.drop_duplicates(["session_key", "driver_number", "stint_number"])
              ["degradation_slope"].dropna().to_numpy())
    sw_slope = stats.shapiro(rng.choice(slopes, min(5000, len(slopes)), replace=False))
    extra["normality"] = {
        "variable": "pct_off_session_best",
        "n": int(len(x)), "skew": round(float(stats.skew(x)), 3),
        "kurtosis": round(float(stats.kurtosis(x)), 3),
        "shapiro": {"w": round(sw.statistic, 4), "p": float(sw.pvalue), "n": 5000},
        "ks": {"d": round(ks.statistic, 4), "p": float(ks.pvalue)},
        "anderson": {"a2": round(float(ad.statistic), 2),
                     "crit_5pct": float(ad.critical_values[list(ad.significance_level).index(5.0)])},
        "shapiro_log": {"w": round(sw_log.statistic, 4), "p": float(sw_log.pvalue)},
        "shapiro_slopes": {"w": round(sw_slope.statistic, 4), "p": float(sw_slope.pvalue),
                           "n": int(min(5000, len(slopes)))},
    }

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    axes[0].hist(x, bins=80, density=True, color="#4c72b0", alpha=0.8)
    grid = np.linspace(x.min(), x.max(), 300)
    axes[0].plot(grid, stats.norm.pdf(grid, x.mean(), x.std()), "k--", lw=1, label="Normal fit")
    axes[0].set_xlabel("Lap time % off session best")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Distribution of race pace")
    axes[0].legend()
    (osm, osr), (slope, icpt, _) = stats.probplot(sample, dist="norm")
    axes[1].scatter(osm, osr, s=3, color="#4c72b0", alpha=0.5)
    axes[1].plot(osm, slope * osm + icpt, "k--", lw=1)
    axes[1].set_xlabel("Theoretical normal quantile")
    axes[1].set_ylabel("Sample quantile")
    axes[1].set_title("Q–Q plot (5,000-lap sample)")
    save(fig, "normality")

    # Pearson vs Spearman correlation on the dashboard's numeric features (clean laps)
    clean = laps[laps["is_clean"]]
    cols = {"lap_duration": "Lap time", "sector_1": "Sector 1", "sector_2": "Sector 2",
            "sector_3": "Sector 3", "speed_trap": "Speed trap", "tyre_age": "Tyre age",
            "track_temperature": "Track temp", "air_temperature": "Air temp"}
    d = clean[list(cols)].astype(float).rename(columns=cols)
    pear, spear = d.corr("pearson"), d.corr("spearman")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), gridspec_kw={"wspace": 0.45})
    for ax, m, title in ((axes[0], pear, "Pearson"), (axes[1], spear, "Spearman")):
        im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(m)), m.columns, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(m)), m.columns, fontsize=7)
        for i in range(len(m)):
            for j in range(len(m)):
                ax.text(j, i, f"{m.iloc[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if abs(m.iloc[i, j]) > 0.6 else "black")
        ax.set_title(f"{title} correlation (clean laps)")
    fig.colorbar(im, ax=axes, shrink=0.7)
    save(fig, "correlation")
    extra["corr"] = {"pearson": pear.round(3).to_dict(), "spearman": spear.round(3).to_dict()}

    # circuit similarity from 2025 race telemetry
    tel = laps[laps["is_clean"] & laps["tel_valid"] & (laps["session_type"] == "Race")]
    prof_cols = {"avg_speed": "Avg speed", "top_speed": "Top speed",
                 "corner_min_speed": "Min corner speed", "n_corners": "Corners",
                 "pct_full_throttle": "Full throttle %", "pct_braking": "Braking %",
                 "gear_shifts": "Gear shifts", "max_decel_g": "Max decel g"}
    prof = tel.groupby("circuit", observed=True)[list(prof_cols)].median().dropna()
    z = (prof - prof.mean()) / prof.std()
    unit = z.div(np.linalg.norm(z, axis=1), axis=0)
    cos = unit @ unit.T
    order = leaves_list(linkage(pdist(z, "cosine"), "average"))
    cos = cos.iloc[order, order]
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cos, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cos)), cos.columns, rotation=75, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(cos)), cos.index, fontsize=6.5)
    ax.set_title("Cosine similarity of 2025 circuits (median telemetry per lap)")
    fig.colorbar(im, ax=ax, shrink=0.7)
    save(fig, "circuit_similarity")
    tri = cos.where(np.triu(np.ones(cos.shape, bool), 1)).stack()
    eu = pd.DataFrame(np.sqrt(((z.values[:, None] - z.values[None]) ** 2).sum(-1)),
                      index=z.index, columns=z.index)
    extra["similarity"] = {
        "n_circuits": int(len(prof)), "n_laps": int(len(tel)),
        "most_similar": [[a, b, round(v, 3)] for (a, b), v in tri.nlargest(5).items()],
        "least_similar": [[a, b, round(v, 3)] for (a, b), v in tri.nsmallest(5).items()],
        "euclid_most_isolated": eu.mean().sort_values(ascending=False).round(2).head(4).to_dict(),
        "profiles": prof.round(1).loc[["Monza", "Monte Carlo"]].to_dict("index")
        if {"Monza", "Monte Carlo"} <= set(prof.index) else {},
    }


#================================ time series and ACF
def acf(x: np.ndarray, nlags: int) -> np.ndarray:
    x = x - x.mean()
    denom = np.sum(x ** 2)
    return np.array([1.0] + [np.sum(x[k:] * x[:-k]) / denom for k in range(1, nlags + 1)])


def ljung_box(r: np.ndarray, n: int, h: int) -> tuple[float, float]:
    q = n * (n + 2) * np.sum(r[1:h + 1] ** 2 / (n - np.arange(1, h + 1)))
    return q, stats.chi2.sf(q, h)


def time_series(df: pd.DataFrame) -> None:
    keys = ["session_key", "driver_number", "stint_number"]
    df = df.sort_values([*keys, "lap_number"])
    # a stint is a contiguous run of clean laps; keep long ones with no gaps
    long = []
    for k, s in df.groupby(keys):
        if len(s) >= 20 and (s["lap_number"].diff().dropna() == 1).all():
            long.append(s)
    nlags = 10
    raw_acf, res_acf, diff_acf, lb_raw, lb_res = [], [], [], [], []
    for s in long:
        y = s["lap_duration"].to_numpy()
        t = s["tyre_age"].astype(float).to_numpy()
        resid = y - np.polyval(np.polyfit(t, y, 1), t)
        raw_acf.append(acf(y, nlags))
        res_acf.append(acf(resid, nlags))
        diff_acf.append(acf(np.diff(y), nlags))
        lb_raw.append(ljung_box(raw_acf[-1], len(y), 5)[1])
        lb_res.append(ljung_box(res_acf[-1], len(y), 5)[1])
    raw_acf, res_acf, diff_acf = map(np.array, (raw_acf, res_acf, diff_acf))
    extra["acf"] = {
        "n_stints": len(long),
        "mean_raw": raw_acf.mean(0).round(3).tolist(),
        "mean_resid": res_acf.mean(0).round(3).tolist(),
        "mean_diff": diff_acf.mean(0).round(3).tolist(),
        "share_lb_reject_raw": round(float(np.mean(np.array(lb_raw) < 0.05)), 3),
        "share_lb_reject_resid": round(float(np.mean(np.array(lb_res) < 0.05)), 3),
    }

    # example: the longest stint in the 2025 races
    ex = max((s for s in long if s["season"].iloc[0] == 2025), key=len)
    y = ex["lap_duration"].to_numpy()
    t = ex["tyre_age"].astype(float).to_numpy()
    fit = np.polyfit(t, y, 1)
    resid = y - np.polyval(fit, t)
    r_raw, r_res = acf(y, nlags), acf(resid, nlags)
    q_raw, p_raw = ljung_box(r_raw, len(y), 5)
    q_res, p_res = ljung_box(r_res, len(y), 5)
    extra["acf_example"] = {
        "driver": str(ex["driver"].iloc[0]), "event": str(ex["event_name"].iloc[0]),
        "compound": str(ex["compound"].iloc[0]), "laps": int(len(ex)),
        "first_lap": int(ex["lap_number"].iloc[0]), "last_lap": int(ex["lap_number"].iloc[-1]),
        "trend_s_per_lap": round(float(fit[0]), 4),
        "acf1_raw": round(float(r_raw[1]), 3), "acf1_resid": round(float(r_res[1]), 3),
        "ljung_box_raw": [round(q_raw, 2), float(p_raw)],
        "ljung_box_resid": [round(q_res, 2), float(p_res)],
    }

    band = 1.96 / np.sqrt(len(y))
    fig = plt.figure(figsize=(7, 4.6))
    gs = fig.add_gridspec(2, 3)
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(ex["lap_number"], y, "o-", ms=3, color=COLOURS.get(ex["compound"].iloc[0], "k"))
    ax0.plot(ex["lap_number"], np.polyval(fit, t), "k--", lw=1,
             label=f"Linear trend ({fit[0]:+.3f} s/lap)")
    ax0.set_xlabel("Lap")
    ax0.set_ylabel("Lap time (s)")
    ax0.set_title(f"{extra['acf_example']['driver']}, {extra['acf_example']['event']} 2025: "
                  f"{len(ex)}-lap {extra['acf_example']['compound'].lower()} stint")
    ax0.legend()
    lags = np.arange(nlags + 1)
    for ax, r, title in ((fig.add_subplot(gs[1, 0]), r_raw, "ACF, raw lap times"),
                         (fig.add_subplot(gs[1, 1]), r_res, "ACF, after removing trend")):
        ax.vlines(lags, 0, r, color="#4c72b0")
        ax.plot(lags, r, "o", ms=3, color="#4c72b0")
        ax.axhspan(-band, band, color="#4c72b0", alpha=0.15)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylim(-1, 1)
        ax.set_xlabel("Lag (laps)")
        ax.set_title(title)
    ax = fig.add_subplot(gs[1, 2])
    for arr, label, colour in ((raw_acf, "Raw", "#c44e52"), (res_acf, "Detrended", "#4c72b0"),
                               (diff_acf, "Differenced", "#55a868")):
        ax.plot(lags[1:], arr.mean(0)[1:], "o-", ms=3, label=label, color=colour)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Lag (laps)")
    ax.set_title(f"Mean ACF, {len(long):,} stints")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "acf")


#================================ hypothesis tests (results from summary.json)
def hypothesis(df: pd.DataFrame, summary: dict) -> None:
    st = (df.drop_duplicates(["session_key", "driver_number", "stint_number"])
          .dropna(subset=["degradation_slope"]))
    data = [st.loc[st["compound"] == c, "degradation_slope"] for c in DRY]
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    parts = ax.violinplot(data, showextrema=False, widths=0.8)
    for body, c in zip(parts["bodies"], DRY):
        body.set_facecolor(COLOURS[c])
        body.set_alpha(0.45)
    ax.boxplot(data, widths=0.15, showfliers=False, medianprops={"color": "k"})
    means = [d.mean() for d in data]
    ax.plot(range(1, 4), means, "D", color="k", ms=4, label="Mean")
    ax.axhline(0, color="k", ls=":", lw=0.8)
    ax.set_xticks(range(1, 4), [f"{c}\n(n={len(d):,})" for c, d in zip(DRY, data)])
    ax.set_ylim(-0.35, 0.35)
    ax.set_ylabel("Degradation slope (s per lap)")
    ax.set_title("Per-stint degradation slope by compound (y-axis clipped)")
    ax.legend(loc="lower right")
    save(fig, "degradation")

    # permutation test of the SOFT - HARD difference in mean slope (randomisation)
    a, b = data[0].to_numpy(), data[2].to_numpy()
    obs = a.mean() - b.mean()
    pooled = np.concatenate([a, b])
    rng = np.random.default_rng(SEED)
    diffs = np.empty(10000)
    for i in range(len(diffs)):
        p = rng.permutation(pooled)
        diffs[i] = p[:len(a)].mean() - p[len(a):].mean()
    extra["slope_permutation"] = {"observed": round(float(obs), 5),
                                  "p": float((1 + np.sum(np.abs(diffs) >= abs(obs))) / (1 + len(diffs))),
                                  "n_perm": len(diffs)}


#================================ regression
def regression(summary: dict, df: pd.DataFrame, train) -> None:
    reg = summary["regression"]
    path = pd.DataFrame(reg["lasso_path"]).set_index("alpha")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for col in path.columns:
        axes[0].plot(path.index, path[col], "o-", ms=2.5, label=col)
    axes[0].set_xscale("log")
    axes[0].axhline(0, color="k", lw=0.6)
    best = next(m for m in reg["models"] if m["model"] == "Lasso (L1)")["params"]["alpha"]
    axes[0].axvline(best, color="k", ls="--", lw=0.8)
    axes[0].set_xlabel("Lasso penalty α (log scale)")
    axes[0].set_ylabel("Standardised coefficient")
    axes[0].set_title("Lasso path (dashed: CV-chosen α)")
    axes[0].legend(fontsize=6, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2)

    # residual check for OLS on the training races
    cols = list(REG_FEATURES)
    d = df.iloc[train][[*cols, REG_TARGET]].dropna()
    X = StandardScaler().fit_transform(d[cols])
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, d[REG_TARGET].to_numpy(), rcond=None)
    fitted = A @ beta
    resid = d[REG_TARGET].to_numpy() - fitted
    idx = np.random.default_rng(SEED).choice(len(resid), 5000, replace=False)
    axes[1].scatter(fitted[idx], resid[idx], s=3, alpha=0.3, color="#4c72b0")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xlabel("Fitted % off session best")
    axes[1].set_ylabel("Residual")
    axes[1].set_title("OLS residuals vs fitted (5,000 laps)")
    fig.tight_layout()
    save(fig, "regression")
    extra["ols_resid"] = {"skew": round(float(stats.skew(resid)), 3),
                          "share_positive": round(float(np.mean(resid > 0)), 3)}


#================================ PCA, SVD and anomaly detection
def pca_svd(df: pd.DataFrame, summary: dict) -> None:
    pca, svd = summary["pca"], summary["svd"]
    ev = np.array(pca["explained_variance_ratio"])
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.6))
    k = np.arange(1, len(ev) + 1)
    axes[0].bar(k, ev, color="#4c72b0", label="Per component")
    axes[0].plot(k, ev.cumsum(), "ko-", ms=3, label="Cumulative")
    axes[0].axhline(0.9, color="k", ls=":", lw=0.8)
    axes[0].set_xlabel("Component")
    axes[0].set_ylabel("Explained variance ratio")
    axes[0].set_title("PCA scree plot")
    axes[0].legend(fontsize=7)
    axes[1].bar(k, svd["singular_values"], color="#55a868")
    axes[1].set_xlabel("Index")
    axes[1].set_title(f"Singular values (κ = {svd['condition_number']})")
    axes[2].plot(k, svd["rank_k_relative_error"], "o-", ms=3, color="#c44e52")
    axes[2].set_xlabel("Rank k")
    axes[2].set_ylabel("‖X − X_k‖_F / ‖X‖_F")
    axes[2].set_title("Rank-k reconstruction error")
    fig.tight_layout()
    save(fig, "pca_svd")

    pts = pd.read_parquet(config.PROCESSED_DIR / "analytics" / "pca.parquet")
    lda = pd.read_parquet(config.PROCESSED_DIR / "analytics" / "lda.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for c in DRY:
        p = pts[pts["label"] == c]
        axes[0].scatter(p["PC1"], p["PC2"], s=3, alpha=0.35, color=COLOURS[c], label=c)
        q = lda[lda["tires"] == c]
        axes[1].scatter(q["LD1"], q["LD2"], s=3, alpha=0.35, color=COLOURS[c], label=c)
    axes[0].set(xlabel=f"PC1 ({ev[0]:.0%})", ylabel=f"PC2 ({ev[1]:.0%})",
                title="PCA (unsupervised)", xlim=(-4, 8), ylim=(-4, 5))
    axes[1].set(xlabel="LD1", ylabel="LD2", title="LDA (held-out races)")
    for ax in axes:
        ax.legend(markerscale=3, fontsize=7)
    fig.tight_layout()
    save(fig, "pca_lda_scatter")

    # anomaly detection on the same standardised matrix
    Z = standardised(df[list(FEATURES)])
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    k = int(np.argmax(ev.cumsum() >= 0.9)) + 1
    recon = (U[:, :k] * s[:k]) @ Vt[:k]
    err = np.sqrt(((Z - recon) ** 2).sum(axis=1))
    rate = 0.01
    svd_flag = err > np.quantile(err, 1 - rate)
    iso = IsolationForest(n_estimators=200, contamination=rate, random_state=SEED, n_jobs=-1).fit(Z)
    iso_flag = iso.predict(Z) == -1
    rng = np.random.default_rng(SEED)
    lof_idx = rng.choice(len(Z), 20000, replace=False)
    lof = LocalOutlierFactor(n_neighbors=35, contamination=rate, n_jobs=-1)
    lof_flag_sub = lof.fit_predict(Z[lof_idx]) == -1
    mahal = (Z @ np.linalg.inv(np.cov(Z, rowvar=False)) * Z).sum(1)
    chi_flag = mahal > stats.chi2.ppf(1 - rate, Z.shape[1])

    def jacc(a, b):
        return round(float((a & b).sum() / max((a | b).sum(), 1)), 3)

    sector_gap = (df["s1_pct_off_best"] + df["s2_pct_off_best"] + df["s3_pct_off_best"]) / 3 \
        - df["pct_off_session_best"]
    extra["anomaly"] = {
        "k_components": k, "rate": rate, "n": int(len(Z)),
        "flagged": {"svd": int(svd_flag.sum()), "iforest": int(iso_flag.sum()),
                    "mahalanobis_chi2": int(chi_flag.sum()),
                    "lof_on_20k": int(lof_flag_sub.sum())},
        "jaccard": {"svd_iforest": jacc(svd_flag, iso_flag), "svd_mahal": jacc(svd_flag, chi_flag),
                    "iforest_mahal": jacc(iso_flag, chi_flag),
                    "lof_svd_on_sub": jacc(lof_flag_sub, svd_flag[lof_idx]),
                    "lof_iforest_on_sub": jacc(lof_flag_sub, iso_flag[lof_idx])},
        "median_abs_sector_gap": {"svd_flagged": round(float(sector_gap[svd_flag].abs().median()), 3),
                                  "iforest_flagged": round(float(sector_gap[iso_flag].abs().median()), 3),
                                  "normal": round(float(sector_gap[~svd_flag & ~iso_flag].abs().median()), 3)},
        "median_tyre_age": {"iforest_flagged": float(df.loc[iso_flag, "tyre_age"].median()),
                            "normal": float(df.loc[~iso_flag, "tyre_age"].median())},
        "median_pct_off": {"iforest_flagged": round(float(df.loc[iso_flag, "pct_off_session_best"].median()), 2),
                           "svd_flagged": round(float(df.loc[svd_flag, "pct_off_session_best"].median()), 2),
                           "normal": round(float(df.loc[~iso_flag & ~svd_flag, "pct_off_session_best"].median()), 2)},
        "median_speed_trap_abs": {"iforest_flagged": round(float(df.loc[iso_flag, "speed_trap_vs_median"].abs().median()), 2),
                                  "normal": round(float(df.loc[~iso_flag, "speed_trap_vs_median"].abs().median()), 2)},
    }
    top = df.loc[svd_flag].assign(err=err[svd_flag]).nlargest(5, "err")
    extra["anomaly"]["svd_top"] = [
        {"season": int(r.season), "event": r.event_name, "driver": str(r.driver), "lap": int(r.lap_number),
         "lap_pct": round(r.pct_off_session_best, 2), "s1": round(r.s1_pct_off_best, 2),
         "s2": round(r.s2_pct_off_best, 2), "s3": round(r.s3_pct_off_best, 2)}
        for r in top.itertuples()]

    scores = U[:, :2] * s[:2]
    sample = rng.choice(len(Z), 15000, replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for ax, flag, title in ((axes[0], svd_flag, f"SVD reconstruction error (rank {k})"),
                            (axes[1], iso_flag, "Isolation forest")):
        ok = sample[~flag[sample]]
        ax.scatter(scores[ok, 0], scores[ok, 1], s=2, color="#c0c0c0", alpha=0.4, label="Normal")
        bad = np.flatnonzero(flag)
        ax.scatter(scores[bad, 0], scores[bad, 1], s=4, color="#d62728", alpha=0.6,
                   label=f"Flagged ({flag.sum():,})")
        ax.set(xlabel="PC1", ylabel="PC2", title=title)
        ax.legend(markerscale=3, fontsize=7)
    fig.tight_layout()
    save(fig, "anomalies")


#================================ model evaluation and classification
def evaluation(summary: dict) -> None:
    comp = summary["comparison"]
    fpr = comp["roc_fpr"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for name, curves in comp["roc"].items():
        auc = next(m["test_auc"] for m in comp["models"] if m["model"] == name)
        axes[0].plot(fpr, curves["macro"], lw=1.3, label=f"{name} ({auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate",
                title="Macro one-vs-rest ROC, held-out races")
    axes[0].legend(fontsize=6.5, title="Model (AUC)", title_fontsize=7)
    rf_curves = comp["roc"]["Random forest"]
    auc_cls = next(m for m in comp["models"] if m["model"] == "Random forest")["test_auc_by_class"]
    for c in DRY:
        axes[1].plot(fpr, rf_curves[c], color=COLOURS[c], lw=1.5, label=f"{c} vs rest ({auc_cls[c]:.3f})")
    axes[1].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[1].set(xlabel="False positive rate", title="Random forest ROC by compound")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "roc")

    tun = comp["tuning"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    for ax, key, xlabel, best in ((axes[0], "knn_k", "k (neighbours, log scale)", tun["best_knn_k"]),
                                  (axes[1], "tree_depth", "Max depth", tun["best_tree_depth"])):
        t = pd.DataFrame(tun[key])
        ax.plot(t["value"], t["train"], "o-", ms=3, label="Training folds")
        ax.errorbar(t["value"], t["cv"], yerr=t["cv_sd"], fmt="o-", ms=3, capsize=2,
                    label="Validation folds (±1 sd)")
        ax.axvline(best, color="k", ls="--", lw=0.8)
        ax.set(xlabel=xlabel, ylabel="Balanced accuracy")
        ax.legend(fontsize=7)
    axes[0].set_xscale("log")
    axes[0].set_title("KNN: choosing k")
    axes[1].set_title("Decision tree: choosing depth")
    fig.tight_layout()
    save(fig, "tuning")


def classification(summary: dict) -> None:
    clf = summary["classifier"]
    cm = np.array(clf["confusion"], float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.3]})
    axes[0].imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, f"{int(cm[i, j]):,}\n{norm[i, j]:.0%}", ha="center", va="center",
                         fontsize=7.5, color="white" if norm[i, j] > 0.5 else "black")
    axes[0].set_xticks(range(3), DRY)
    axes[0].set_yticks(range(3), DRY)
    axes[0].set(xlabel="Predicted", ylabel="Actual", title="Random forest confusion (row %)")
    axes[0].spines[:].set_visible(False)
    imp = pd.DataFrame(clf["importance"]).sort_values("importance")
    axes[1].barh(imp["feature"], imp["importance"],
                 color=np.where(imp["importance"] > 0, "#4c72b0", "#c0c0c0"))
    axes[1].axvline(0, color="k", lw=0.6)
    axes[1].set_xlabel("Drop in balanced accuracy when shuffled")
    axes[1].set_title("Permutation importance (held-out races)")
    axes[1].tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    save(fig, "classifier")


def clustering(summary: dict) -> None:
    cl = summary["clusters"]
    ks = pd.DataFrame(cl["k_selection"])
    bic = pd.DataFrame(cl["gmm"]["bic_by_k"])
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.5))
    axes[0].plot(ks["k"], ks["inertia"], "o-", ms=3)
    axes[0].set(xlabel="k", ylabel="Within-cluster SS", title="K-means elbow")
    axes[1].plot(ks["k"], ks["silhouette"], "o-", ms=3, color="#55a868")
    axes[1].set(xlabel="k", ylabel="Mean silhouette", title="Silhouette")
    axes[2].plot(bic["k"], bic["bic"], "o-", ms=3, color="#c44e52", label="BIC")
    axes[2].plot(bic["k"], bic["aic"], "s--", ms=3, color="#8172b2", label="AIC")
    axes[2].set(xlabel="Components", title="Gaussian mixture")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.axvline(cl["k"], color="k", ls=":", lw=0.8)
    fig.tight_layout()
    save(fig, "cluster_selection")

    pts = pd.read_parquet(config.PROCESSED_DIR / "analytics" / "clusters.parquet")
    palette = dict(zip(sorted(pts["cluster"].unique()), ["#c44e52", "#4c72b0", "#55a868"]))
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for name, d in pts.groupby("cluster"):
        axes[0].scatter(d["throttle_pct"], d["braking_pct"], s=8, alpha=0.6, color=palette[name], label=name)
        axes[1].scatter(d["corner_speed"], d["braking_pct"], s=8, alpha=0.6, color=palette[name], label=name)
    axes[0].set(xlabel="Full throttle vs field (pp)", ylabel="Braking vs field (pp)",
                title="K-means (k = 3): throttle vs braking")
    axes[1].set(xlabel="Min corner speed vs field (km/h)", title="Corner speed vs braking")
    axes[0].legend(fontsize=7, markerscale=1.5)
    fig.tight_layout()
    save(fig, "clusters")

    # which drivers end up where most often
    top = (pts.groupby(["driver", "cluster"]).size().unstack(fill_value=0))
    share = top.div(top.sum(axis=1), axis=0)
    extra["cluster_drivers"] = {c: share[c].sort_values(ascending=False).head(4).round(2).to_dict()
                                for c in share.columns}
    extra["cluster_teams"] = {c: (pts[pts["cluster"] == c]["team"].value_counts(normalize=True)
                                  .head(3).round(2).to_dict()) for c in share.columns}
    extra["cluster_events"] = {c: (pts[pts["cluster"] == c]["event_name"].value_counts()
                                   .head(3).to_dict()) for c in share.columns}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY.read_text())
    laps = load_laps()
    df = race_laps(laps)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
                       .split(df, groups=df["session_key"]))
    steps = [("cleaning", lambda: cleaning(laps)),
             ("statistics", lambda: statistics(df, laps)),
             ("time series", lambda: time_series(df)),
             ("hypothesis", lambda: hypothesis(df, summary)),
             ("regression", lambda: regression(summary, df, train)),
             ("pca/svd/anomaly", lambda: pca_svd(df, summary)),
             ("evaluation", lambda: evaluation(summary)),
             ("classification", lambda: classification(summary)),
             ("clustering", lambda: clustering(summary)),
             ("bias/randomisation", lambda: bias_and_randomisation(df, train, test))]
    only = set(sys.argv[1:])
    for name, step in steps:
        if only and name not in only:
            continue
        print(f"-> {name}", flush=True)
        step()
        old = json.loads((OUT / "extra.json").read_text()) if (OUT / "extra.json").exists() else {}
        (OUT / "extra.json").write_text(json.dumps({**old, **extra}, indent=2, default=str))
    print(f"Wrote {len(list(OUT.glob('*.pdf')))} figures and extra.json to {OUT}")


if __name__ == "__main__":
    main()
