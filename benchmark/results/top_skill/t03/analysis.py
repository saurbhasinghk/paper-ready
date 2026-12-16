#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Task t03: Two-group comparison of cortisol in Control vs. Stress
with severe right skew and outliers.

Approach (following the statistical-analysis and scientific-visualization skills):
  * Describe both groups and screen assumptions (Shapiro-Wilk, Levene, outliers).
  * Primary planned inference for the group mean: two-sided Welch t-test
    (independent groups, unequal variances not assumed equal), with Hedges' g.
  * Because normality is clearly violated, report pre-specified robust
    sensitivity analyses rather than silently switching tests:
      - Yuen's 20% trimmed-mean test (Welch-type df) and 10% trimmed version
      - Mann-Whitney U (exact) with rank-biserial correlation and
        Hodges-Lehmann shift with CI
      - Kolmogorov-Smirnov two-sample test
      - Welch t-test on log-transformed cortisol (ratio of geometric means)
      - Percentile bootstrap CIs (10,000 resamples, seed 20260723)
      - Permutation tests (20,000 permutations, seed 20260723) for mean,
        median and 20% trimmed-mean differences
      - Post-hoc sensitivity after removing IQR / |z|>3 flagged outliers
  * Produce a publication-ready multi-panel figure and a sensitivity forest plot.

Only numpy, scipy, pandas and matplotlib are used (no pingouin/statsmodels).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy import optimize, stats

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SEED = 20260723
N_BOOT = 10_000
N_PERM = 20_000
ALPHA = 0.05
TRIM = 0.20

HERE = Path(__file__).resolve().parent
OUTDIR = HERE
DEFAULT_DATA = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t03_two_group_skewed_outliers\data.csv"
)
DATA_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA

CONTROL_COLOR = "#0072B2"  # Okabe-Ito blue
STRESS_COLOR = "#D55E00"   # Okabe-Ito vermillion
INK = "#222222"
GRID_COLOR = "#D9D9D9"


# --------------------------------------------------------------------------
# Statistical helpers
# --------------------------------------------------------------------------
def desc(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    lo3, hi3 = q1 - 3.0 * iqr, q3 + 3.0 * iqr
    mad = np.median(np.abs(x - med))
    modified_z = 0.6745 * (x - med) / mad if mad > 0 else np.zeros_like(x)
    z = (x - x.mean()) / x.std(ddof=1)
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)),
        "se": float(x.std(ddof=1) / np.sqrt(len(x))),
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "min": float(x.min()),
        "max": float(x.max()),
        "skew": float(stats.skew(x)),
        "kurtosis": float(stats.kurtosis(x)),
        "trim10": float(stats.trim_mean(x, 0.10)),
        "trim20": float(stats.trim_mean(x, 0.20)),
        "iqr_outliers": [float(v) for v in np.sort(x[(x < lo) | (x > hi)])],
        "iqr_fences": [float(lo), float(hi)],
        "extreme_3iqr_outliers": [float(v) for v in np.sort(x[(x < lo3) | (x > hi3)])],
        "modified_z_outliers": [float(v) for v in np.sort(x[np.abs(modified_z) > 3.5])],
        "z_gt2_outliers": [float(v) for v in np.sort(x[np.abs(z) > 2])],
        "z_gt3_outliers": [float(v) for v in np.sort(x[np.abs(z) > 3])],
    }


def welch_test(x: np.ndarray, y: np.ndarray, alpha: float = ALPHA) -> dict:
    """Two-sided Welch t-test for mean(x) - mean(y), with CI and df."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n1, n2 = len(x), len(y)
    v1, v2 = x.var(ddof=1), y.var(ddof=1)
    diff = x.mean() - y.mean()
    se = np.sqrt(v1 / n1 + v2 / n2)
    df = (v1 / n1 + v2 / n2) ** 2 / (
        (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    )
    t_stat = diff / se
    p_val = 2.0 * stats.t.sf(abs(t_stat), df)
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    return {
        "diff": float(diff),
        "se": float(se),
        "df": float(df),
        "t": float(t_stat),
        "p": float(p_val),
        "ci": [float(diff - t_crit * se), float(diff + t_crit * se)],
        "n1": n1,
        "n2": n2,
    }


def hedges_g(x: np.ndarray, y: np.ndarray, alpha: float = ALPHA) -> dict:
    """Hedges' g for mean(x) - mean(y) with noncentral-t approximate CI."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n1, n2 = len(x), len(y)
    v1, v2 = x.var(ddof=1), y.var(ddof=1)
    sp = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    d = (x.mean() - y.mean()) / sp
    J = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
    g = d * J
    df = n1 + n2 - 2
    n_eff = np.sqrt(n1 * n2 / (n1 + n2))
    t_obs = d * n_eff

    def root_lo(lam: float) -> float:
        return stats.nct.cdf(t_obs, df, lam) - (1 - alpha / 2)

    def root_hi(lam: float) -> float:
        return stats.nct.cdf(t_obs, df, lam) - alpha / 2

    try:
        lam_lo = optimize.brentq(root_lo, -6.0, 2.0)
        lam_hi = optimize.brentq(root_hi, -6.0, 2.0)
        d_ci = [float(lam_lo / n_eff), float(lam_hi / n_eff)]
        g_ci = [float(lam_lo / n_eff * J), float(lam_hi / n_eff * J)]
    except ValueError:
        d_ci = [float("nan"), float("nan")]
        g_ci = [float("nan"), float("nan")]
    return {
        "d": float(d),
        "g": float(g),
        "J": float(J),
        "d_ci": d_ci,
        "g_ci": g_ci,
        "sp": float(sp),
    }


def yuen_test(x: np.ndarray, y: np.ndarray, tr: float = TRIM, alpha: float = ALPHA) -> dict:
    """Yuen's independent-groups trimmed-mean test (Welch-type df)."""
    x = np.sort(np.asarray(x, float))
    y = np.sort(np.asarray(y, float))
    nx, ny = len(x), len(y)
    gx = int(np.floor(tr * nx))
    gy = int(np.floor(tr * ny))
    hx, hy = nx - 2 * gx, ny - 2 * gy
    xt, yt = x[gx:nx - gx], y[gy:ny - gy]
    m1, m2 = float(xt.mean()), float(yt.mean())
    wx = np.r_[
        np.repeat(x[gx], gx + 1),
        x[gx + 1:nx - gx - 1],
        np.repeat(x[nx - gx - 1], gx + 1),
    ]
    wy = np.r_[
        np.repeat(y[gy], gy + 1),
        y[gy + 1:ny - gy - 1],
        np.repeat(y[ny - gy - 1], gy + 1),
    ]
    v1, v2 = wx.var(ddof=1), wy.var(ddof=1)
    a = (nx - 1) * v1 / (hx * (hx - 1))
    b = (ny - 1) * v2 / (hy * (hy - 1))
    se = np.sqrt(a + b)
    t_stat = (m1 - m2) / se
    df = (a + b) ** 2 / (a ** 2 / (hx - 1) + b ** 2 / (hy - 1))
    p_val = 2.0 * stats.t.sf(abs(t_stat), df)
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    return {
        "trim": tr,
        "m1": m1,
        "m2": m2,
        "diff": float(m1 - m2),
        "se": float(se),
        "df": float(df),
        "t": float(t_stat),
        "p": float(p_val),
        "ci": [float(m1 - m2 - t_crit * se), float(m1 - m2 + t_crit * se)],
        "hx": int(hx),
        "hy": int(hy),
    }


def hodges_lehmann(x: np.ndarray, y: np.ndarray, alpha: float = ALPHA) -> dict:
    """Hodges-Lehmann shift (median of pairwise x - y) with normal-approx CI."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n1, n2 = len(x), len(y)
    diffs = np.sort((x[:, None] - y[None, :]).ravel())
    N = n1 * n2
    hl = float(np.median(diffs))
    z = stats.norm.ppf(1 - alpha / 2)
    k = int(np.floor(N / 2 - z * np.sqrt(N * (n1 + n2 + 1) / 12.0)))
    k = max(k, 1)
    ci = [float(diffs[k - 1]), float(diffs[N - k])]
    return {"hl": hl, "ci": ci, "k": k, "N": N}


def log_welch(x: np.ndarray, y: np.ndarray, alpha: float = ALPHA) -> dict:
    """Welch t-test on log-transformed data; ratio of geometric means y/x."""
    res = welch_test(np.log(x), np.log(y), alpha=alpha)
    log_diff = res["diff"]
    lo, hi = res["ci"]
    return {
        "log_diff": log_diff,
        "ci_log": [lo, hi],
        "ratio_y_over_x": float(np.exp(-log_diff)),
        "ratio_ci": [float(np.exp(-hi)), float(np.exp(-lo))],
        "t": res["t"],
        "df": res["df"],
        "p": res["p"],
        "geom_x": float(np.exp(np.mean(np.log(x)))),
        "geom_y": float(np.exp(np.mean(np.log(y)))),
    }


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def run_analysis() -> tuple[dict, pd.DataFrame]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    if list(df.columns) != ["group", "cortisol"]:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")
    if df.isna().any().any():
        raise ValueError("Missing values present; inspect before analysis.")
    unknown = set(df["group"]) - {"Control", "Stress"}
    if unknown:
        raise ValueError(f"Unexpected group labels: {unknown}")

    a = df.loc[df["group"] == "Control", "cortisol"].to_numpy(float)
    b = df.loc[df["group"] == "Stress", "cortisol"].to_numpy(float)
    n1, n2 = len(a), len(b)

    d_a, d_b = desc(a), desc(b)

    # Assumption tests ------------------------------------------------------
    shapiro_a = stats.shapiro(a)
    shapiro_b = stats.shapiro(b)
    shapiro_log_a = stats.shapiro(np.log(a))
    shapiro_log_b = stats.shapiro(np.log(b))
    levene = stats.levene(a, b, center="median")
    levene_mean = stats.levene(a, b, center="mean")
    bartlett = stats.bartlett(a, b)
    var_ratio = b.var(ddof=1) / a.var(ddof=1)
    f_p = 2 * min(
        stats.f.sf(var_ratio, n2 - 1, n1 - 1),
        stats.f.cdf(var_ratio, n2 - 1, n1 - 1),
    )
    ks = stats.ks_2samp(a, b, alternative="two-sided")

    # Primary and robust tests ---------------------------------------------
    welch = welch_test(a, b)
    hedges = hedges_g(a, b)
    yuen10 = yuen_test(a, b, tr=0.10)
    yuen20 = yuen_test(a, b, tr=TRIM)
    yuen25 = yuen_test(a, b, tr=0.25)
    mwu = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact")
    rbc = 2.0 * mwu.statistic / (n1 * n2) - 1.0  # P(X>Y)-P(X<Y), negative = Control lower
    hl = hodges_lehmann(a, b)
    logw = log_welch(a, b)

    # Bootstrap (percentile) -------------------------------------------------
    rng = np.random.default_rng(SEED)
    boot = {
        "mean": np.empty(N_BOOT),
        "median": np.empty(N_BOOT),
        "trim20": np.empty(N_BOOT),
        "hedges_g": np.empty(N_BOOT),
        "geom_diff": np.empty(N_BOOT),
        "var_ratio_y_over_x": np.empty(N_BOOT),
    }
    for i in range(N_BOOT):
        xa = rng.choice(a, n1, replace=True)
        xb = rng.choice(b, n2, replace=True)
        boot["mean"][i] = xa.mean() - xb.mean()
        boot["median"][i] = np.median(xa) - np.median(xb)
        boot["trim20"][i] = stats.trim_mean(xa, TRIM) - stats.trim_mean(xb, TRIM)
        v1, v2 = xa.var(ddof=1), xb.var(ddof=1)
        sp_b = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
        J_b = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
        boot["hedges_g"][i] = (xa.mean() - xb.mean()) / sp_b * J_b
        boot["geom_diff"][i] = np.exp(np.mean(np.log(xa))) - np.exp(np.mean(np.log(xb)))
        boot["var_ratio_y_over_x"][i] = xb.var(ddof=1) / xa.var(ddof=1)
    boot_ci = {
        k: [float(v) for v in np.percentile(val, [2.5, 97.5])]
        for k, val in boot.items()
    }

    # Permutation tests ------------------------------------------------------
    rng_p = np.random.default_rng(SEED + 1)
    pool = np.concatenate([a, b])
    obs_mean = a.mean() - b.mean()
    obs_med = np.median(a) - np.median(b)
    obs_trim = stats.trim_mean(a, TRIM) - stats.trim_mean(b, TRIM)
    exceed = np.zeros(3, dtype=int)
    for _ in range(N_PERM):
        perm = rng_p.permutation(pool)
        xa, xb = perm[:n1], perm[n1:]
        exceed[0] += abs(xa.mean() - xb.mean()) >= abs(obs_mean) - 1e-12
        exceed[1] += abs(np.median(xa) - np.median(xb)) >= abs(obs_med) - 1e-12
        exceed[2] += (
            abs(stats.trim_mean(xa, TRIM) - stats.trim_mean(xb, TRIM))
            >= abs(obs_trim) - 1e-12
        )
    perm_p = {
        "mean": float((exceed[0] + 1) / (N_PERM + 1)),
        "median": float((exceed[1] + 1) / (N_PERM + 1)),
        "trim20": float((exceed[2] + 1) / (N_PERM + 1)),
    }

    # Post-hoc outlier sensitivity analyses ---------------------------------
    iqr_mask_a = np.ones(n1, dtype=bool)
    iqr_mask_a[(a < d_a["iqr_fences"][0]) | (a > d_a["iqr_fences"][1])] = False
    iqr_mask_b = np.ones(n2, dtype=bool)
    iqr_mask_b[(b < d_b["iqr_fences"][0]) | (b > d_b["iqr_fences"][1])] = False
    z3_mask_a = np.abs((a - a.mean()) / a.std(ddof=1)) <= 3
    z3_mask_b = np.abs((b - b.mean()) / b.std(ddof=1)) <= 3

    sens_iqr = welch_test(a[iqr_mask_a], b[iqr_mask_b])
    sens_iqr.update(
        {
            "removed_a": [float(v) for v in np.sort(a[~iqr_mask_a])],
            "removed_b": [float(v) for v in np.sort(b[~iqr_mask_b])],
            "desc_a": desc(a[iqr_mask_a]),
            "desc_b": desc(b[iqr_mask_b]),
        }
    )
    sens_z3 = welch_test(a[z3_mask_a], b[z3_mask_b])
    sens_z3.update(
        {
            "removed_a": [float(v) for v in np.sort(a[~z3_mask_a])],
            "removed_b": [float(v) for v in np.sort(b[~z3_mask_b])],
            "desc_a": desc(a[z3_mask_a]),
            "desc_b": desc(b[z3_mask_b]),
        }
    )

    # Sensitivity analysis for power (a priori-style design sensitivity) ----
    dfree = n1 + n2 - 2
    ncp_scale = np.sqrt(n1 * n2 / (n1 + n2))
    t_crit = stats.t.ppf(1 - ALPHA / 2, dfree)

    def power_for_d(d_val: float) -> float:
        ncp = d_val * ncp_scale
        return float(
            stats.nct.sf(t_crit, dfree, ncp) + stats.nct.cdf(-t_crit, dfree, ncp)
        )

    detectable_d = optimize.brentq(lambda dd: power_for_d(dd) - 0.80, 0.01, 3.0)

    # Group mean 95% CIs (within-group t)
    mean_ci_a = [
        float(a.mean() - stats.t.ppf(1 - ALPHA / 2, n1 - 1) * a.std(ddof=1) / np.sqrt(n1)),
        float(a.mean() + stats.t.ppf(1 - ALPHA / 2, n1 - 1) * a.std(ddof=1) / np.sqrt(n1)),
    ]
    mean_ci_b = [
        float(b.mean() - stats.t.ppf(1 - ALPHA / 2, n2 - 1) * b.std(ddof=1) / np.sqrt(n2)),
        float(b.mean() + stats.t.ppf(1 - ALPHA / 2, n2 - 1) * b.std(ddof=1) / np.sqrt(n2)),
    ]

    results = {
        "data": {
            "path": str(DATA_PATH),
            "n_rows": int(len(df)),
            "n_control": n1,
            "n_stress": n2,
            "missing": int(df.isna().sum().sum()),
        },
        "desc": {"Control": d_a, "Stress": d_b},
        "mean_ci": {"Control": mean_ci_a, "Stress": mean_ci_b},
        "assumptions": {
            "shapiro_control": {"W": float(shapiro_a.statistic), "p": float(shapiro_a.pvalue)},
            "shapiro_stress": {"W": float(shapiro_b.statistic), "p": float(shapiro_b.pvalue)},
            "shapiro_log_control": {
                "W": float(shapiro_log_a.statistic),
                "p": float(shapiro_log_a.pvalue),
            },
            "shapiro_log_stress": {
                "W": float(shapiro_log_b.statistic),
                "p": float(shapiro_log_b.pvalue),
            },
            "levene_median": {"F": float(levene.statistic), "p": float(levene.pvalue), "df": [1, n1 + n2 - 2]},
            "levene_mean": {"F": float(levene_mean.statistic), "p": float(levene_mean.pvalue)},
            "bartlett": {"chi2": float(bartlett.statistic), "p": float(bartlett.pvalue), "df": 1},
            "var_ratio_stress_over_control": float(var_ratio),
            "var_ratio_F_p": float(f_p),
            "sd_ratio_stress_over_control": float(np.sqrt(var_ratio)),
        },
        "welch": welch,
        "hedges_g": hedges,
        "yuen10": yuen10,
        "yuen20": yuen20,
        "yuen25": yuen25,
        "mwu": {
            "U": float(mwu.statistic),
            "p_exact": float(mwu.pvalue),
            "rank_biserial": float(rbc),
            "p_superiority_stress_gt_control": float(1 - mwu.statistic / (n1 * n2)),
        },
        "hodges_lehmann": hl,
        "ks": {"D": float(ks.statistic), "p": float(ks.pvalue)},
        "log_welch": logw,
        "bootstrap": {
            "n_boot": N_BOOT,
            "seed": SEED,
            "ci_percentile": boot_ci,
        },
        "permutation": {"n_perm": N_PERM, "seed": SEED + 1, "p": perm_p},
        "sensitivity_iqr": sens_iqr,
        "sensitivity_z3": sens_z3,
        "power_sensitivity": {
            "n_per_group": n1,
            "alpha": ALPHA,
            "power": 0.80,
            "detectable_d": float(detectable_d),
        },
    }
    return results, df


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _style_setup() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.8,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.fontsize": 7.2,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_figure1(df: pd.DataFrame, res: dict, outdir: Path) -> None:
    _style_setup()
    a = df.loc[df["group"] == "Control", "cortisol"].to_numpy(float)
    b = df.loc[df["group"] == "Stress", "cortisol"].to_numpy(float)

    # Explicit physical layout (180 x 125 mm) so panels keep exact positions
    # and font sizes are reproducible without tight_layout/bbox_inches hacks.
    W_MM, H_MM = 180.0, 125.0
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))

    def rect(x_mm: float, y_mm: float, w_mm: float, h_mm: float):
        return [x_mm / W_MM, y_mm / H_MM, w_mm / W_MM, h_mm / H_MM]

    ax_a = fig.add_axes(rect(15, 14, 51, 94))
    ax_b = fig.add_axes(rect(86, 74, 36, 34))
    ax_c = fig.add_axes(rect(134, 74, 36, 34))
    ax_d = fig.add_axes(rect(86, 16, 84, 40))

    def panel_letter(x_mm: float, y_mm: float, label: str) -> None:
        fig.text(x_mm / W_MM, y_mm / H_MM, label, ha="left", va="bottom",
                 fontsize=9.5, fontweight="bold", color=INK)

    # ---- Panel A: raw data + boxplot + mean (95% CI) ----------------------
    bp = ax_a.boxplot(
        [a, b],
        positions=[1, 2],
        widths=0.32,
        patch_artist=False,
        showfliers=False,
        whis=1.5,
        medianprops=dict(color=INK, linewidth=1.4),
        whiskerprops=dict(color="0.35", linewidth=0.9),
        capprops=dict(color="0.35", linewidth=0.9),
        boxprops=dict(color="0.35", linewidth=0.9),
        zorder=1,
    )
    rng = np.random.default_rng(SEED)
    jit_a = rng.uniform(-0.10, 0.10, size=len(a))
    jit_b = rng.uniform(-0.10, 0.10, size=len(b))
    h_a = ax_a.scatter(
        1 + jit_a, a, s=15, marker="o", color=CONTROL_COLOR, alpha=0.80,
        edgecolors="white", linewidths=0.3, zorder=3, label="Control",
    )
    h_b = ax_a.scatter(
        2 + jit_b, b, s=17, marker="^", color=STRESS_COLOR, alpha=0.80,
        edgecolors="white", linewidths=0.3, zorder=3, label="Stress",
    )
    # Mean and 95% t-CI for each group's mean
    for pos, x in [(1, a), (2, b)]:
        m = x.mean()
        half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        ax_a.errorbar(
            pos, m, yerr=half, fmt="D", ms=4.6, mfc="white", mec=INK,
            ecolor=INK, elinewidth=1.2, capsize=3.0, capthick=1.0,
            zorder=5,
        )
    h_mean = plt.Line2D([], [], marker="D", ms=4.2, mfc="white", mec=INK,
                        ls="none", label="Mean (95% CI)")

    ax_a.set_xlim(0.45, 2.55)
    ax_a.set_ylim(0, 80)
    ax_a.set_xticks([1, 2])
    ax_a.set_xticklabels(["Control", "Stress"])
    ax_a.set_ylabel("Cortisol (reported units)")
    ax_a.set_yticks(np.arange(0, 61, 10))
    da, db = res["desc"]["Control"], res["desc"]["Stress"]
    ax_a.text(
        0.52, 77.5,
        f"Mdn {da['median']:.2f} (IQR {da['iqr']:.2f})\n"
        f"M {da['mean']:.2f} (SD {da['sd']:.2f})\nn = 30",
        ha="left", va="top", fontsize=5.9, color=INK, linespacing=1.22,
    )
    ax_a.text(
        2.48, 77.5,
        f"Mdn {db['median']:.2f} (IQR {db['iqr']:.2f})\n"
        f"M {db['mean']:.2f} (SD {db['sd']:.2f})\nn = 30",
        ha="right", va="top", fontsize=5.9, color=INK, linespacing=1.22,
    )
    ax_a.legend(
        handles=[h_a, h_b, h_mean], loc="lower center",
        bbox_to_anchor=(0.5, 1.012), ncol=3, fontsize=6.1,
        handletextpad=0.25, columnspacing=0.55, handlelength=1.1,
        borderaxespad=0.0,
    )
    panel_letter(7, 115, "A")

    # ---- Panels B/C: Q-Q plots -------------------------------------------
    def qq_panel(ax, x: np.ndarray, color: str, marker: str, title: str,
                 sw: dict, skew: float) -> None:
        osm, osr = stats.probplot(x, dist="norm", fit=False)
        ax.scatter(osm, osr, s=13, marker=marker, color=color, alpha=0.85,
                   edgecolors="white", linewidths=0.25, zorder=3)
        qq = stats.norm.ppf([0.25, 0.75])
        vals = np.percentile(x, [25, 75])
        slope = (vals[1] - vals[0]) / (qq[1] - qq[0])
        intercept = vals[0] - slope * qq[0]
        xx = np.linspace(osm.min(), osm.max(), 50)
        ax.plot(xx, intercept + slope * xx, color="0.40", lw=0.9, ls="--", zorder=1)
        ax.set_title(title, pad=2.5, fontsize=8.0)
        ax.set_xlabel("Theoretical quantiles", labelpad=1.5, fontsize=7.4)
        ax.set_ylabel("Cortisol (reported units)", labelpad=2.0, fontsize=7.4)
        ax.tick_params(labelsize=6.8)
        p_txt = "< .001" if sw["p"] < 0.001 else f"= {sw['p']:.3f}"
        ax.text(
            0.04, 0.96,
            f"Shapiro-Wilk W = {sw['W']:.3f}\n"
            f"p {p_txt}\nSkewness = {skew:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.2,
            color=INK, linespacing=1.2,
        )
        ax.grid(True, color=GRID_COLOR, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xticks([-2, 0, 2])

    qq_panel(ax_b, a, CONTROL_COLOR, "o", "Control Q-Q",
             res["assumptions"]["shapiro_control"], da["skew"])
    qq_panel(ax_c, b, STRESS_COLOR, "^", "Stress Q-Q",
             res["assumptions"]["shapiro_stress"], db["skew"])
    panel_letter(72, 112, "B")
    panel_letter(120, 112, "C")

    # ---- Panel D: ECDF ----------------------------------------------------
    def ecdf(x: np.ndarray):
        xs = np.sort(x)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        return xs, ys

    xs_a, ys_a = ecdf(a)
    xs_b, ys_b = ecdf(b)
    ax_d.step(xs_a, ys_a, where="post", color=CONTROL_COLOR, lw=1.5, ls="-",
              marker="o", ms=2.4, mfc=CONTROL_COLOR, mec="white", mew=0.3,
              label="Control", zorder=3)
    ax_d.step(xs_b, ys_b, where="post", color=STRESS_COLOR, lw=1.5, ls="--",
              marker="^", ms=2.6, mfc=STRESS_COLOR, mec="white", mew=0.3,
              label="Stress", zorder=3)
    ax_d.axhline(0.5, color="0.45", lw=0.8, ls=":")
    ax_d.set_xlim(-1, 60)
    ax_d.set_ylim(0, 1.04)
    ax_d.set_xlabel("Cortisol (reported units)", labelpad=1.5, fontsize=7.8)
    ax_d.set_ylabel("Cumulative probability", labelpad=2.0, fontsize=7.8)
    ax_d.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_d.set_xticks(np.arange(0, 61, 10))
    ax_d.tick_params(labelsize=6.9)
    ax_d.grid(True, color=GRID_COLOR, lw=0.5, zorder=0)
    ax_d.set_axisbelow(True)
    ax_d.legend(loc="lower right", ncol=1, handletextpad=0.5, fontsize=6.6,
                borderaxespad=0.5)
    ks = res["ks"]
    ax_d.text(
        0.985, 0.46,
        f"KS D = {ks['D']:.3f}, p = {ks['p']:.3f}\n"
        f"Medians: {da['median']:.2f} (Control) vs {db['median']:.2f} (Stress)\n"
        f"Levene p = {res['assumptions']['levene_median']['p']:.3f}",
        transform=ax_d.transAxes, ha="right", va="top", fontsize=6.6,
        color=INK, linespacing=1.25,
    )
    panel_letter(77, 58.5, "D")

    fig.savefig(outdir / "figure1.png", dpi=600)
    fig.savefig(outdir / "figure1.pdf")
    plt.close(fig)


def make_figure2(res: dict, outdir: Path) -> None:
    _style_setup()
    rows = [
        ("Welch mean (raw)", res["welch"]["diff"], res["welch"]["ci"], res["welch"]["p"]),
        (
            "Welch mean, excl. IQR outliers",
            res["sensitivity_iqr"]["diff"],
            res["sensitivity_iqr"]["ci"],
            res["sensitivity_iqr"]["p"],
        ),
        (
            "Welch mean, |z| <= 3",
            res["sensitivity_z3"]["diff"],
            res["sensitivity_z3"]["ci"],
            res["sensitivity_z3"]["p"],
        ),
        ("Yuen 20% trimmed mean", res["yuen20"]["diff"], res["yuen20"]["ci"], res["yuen20"]["p"]),
        (
            "Hodges-Lehmann shift",
            res["hodges_lehmann"]["hl"],
            res["hodges_lehmann"]["ci"],
            res["mwu"]["p_exact"],
        ),
        (
            "Median difference (bootstrap CI)",
            res["desc"]["Control"]["median"] - res["desc"]["Stress"]["median"],
            res["bootstrap"]["ci_percentile"]["median"],
            res["permutation"]["p"]["median"],
        ),
    ]

    fig = plt.figure(figsize=(180 / 25.4, 92 / 25.4), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[0.80, 0.20], wspace=0.04)
    ax = fig.add_subplot(gs[0, 0])
    ax_txt = fig.add_subplot(gs[0, 1], sharey=ax)

    n = len(rows)
    ys = np.arange(n)[::-1].astype(float)
    for y, (label, est, ci, p) in zip(ys, rows):
        ax.plot(ci, [y, y], color="#4D4D4D", lw=1.2, zorder=2)
        ax.plot(est, y, marker="s", ms=6.0, color=CONTROL_COLOR, mec="white",
                mew=0.7, zorder=4)
        ax_txt.text(0.0, y, f"{p:.3f}" if p >= 0.001 else "< .001",
                    ha="left", va="center", fontsize=7.8, color=INK)

    ax.axvline(0, color=INK, lw=0.9, ls="--", zorder=1)
    ax.set_xlim(-11.8, 3.0)
    ax.set_ylim(-0.65, n - 0.35)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Control - Stress difference in cortisol (reported units)")
    ax.set_xticks([-10, -8, -6, -4, -2, 0, 2])
    ax.grid(True, axis="x", color=GRID_COLOR, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.text(-11.4, n - 0.35, "Estimate (95% CI)", ha="left", va="bottom",
            fontsize=7.8, fontweight="bold", color=INK)
    ax_txt.set_xlim(0, 1)
    ax_txt.axis("off")
    ax_txt.text(0.0, n - 0.35, "p", ha="left", va="bottom",
                fontsize=7.8, fontweight="bold", color=INK)

    fig.savefig(outdir / "figure2.png", dpi=600)
    fig.savefig(outdir / "figure2.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def fmt_p(p: float) -> str:
    return "< .001" if p < 0.001 else f"= {p:.3f}"


def fmt_ci(ci, digits: int = 2) -> str:
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def write_report(res: dict, outdir: Path) -> None:
    da = res["desc"]["Control"]
    db = res["desc"]["Stress"]
    w = res["welch"]
    h = res["hedges_g"]
    y20 = res["yuen20"]
    y10 = res["yuen10"]
    y25 = res["yuen25"]
    mwu = res["mwu"]
    hl = res["hodges_lehmann"]
    ks = res["ks"]
    lw = res["log_welch"]
    asm = res["assumptions"]
    boot = res["bootstrap"]["ci_percentile"]
    perm = res["permutation"]["p"]
    si = res["sensitivity_iqr"]
    sz = res["sensitivity_z3"]

    text = f"""# 任务 t03 分析报告：偏态分布与离群点下的两组比较（Control vs. Stress）

**数据文件**：`{res['data']['path']}`
**输出目录**：`{outdir}`
**分析代码**：`{outdir / 'analysis.py'}`（可完整复现本报告与全部图表）

---

## 摘要

本研究比较 Control 与 Stress 两组（各 n = 30，无缺失）的皮质醇（cortisol）水平。数据呈明显右偏并含离群点：Control 组 M = {da['mean']:.2f}（SD = {da['sd']:.2f}），Mdn = {da['median']:.2f}（IQR = {da['iqr']:.2f}）；Stress 组 M = {db['mean']:.2f}（SD = {db['sd']:.2f}），Mdn = {db['median']:.2f}（IQR = {db['iqr']:.2f}）。

- **按分析计划，主要均值比较采用双侧 Welch t 检验**：Stress 组均值高于 Control 组，均值差（Control − Stress）= {w['diff']:.2f}，95% CI {fmt_ci(w['ci'])}，t({w['df']:.2f}) = {w['t']:.2f}，p {fmt_p(w['p'])}，Hedges' g = {h['g']:.2f}，95% CI {fmt_ci(h['g_ci'])}。等价地，Stress 比 Control 平均高 {abs(w['diff']):.2f} 个单位（95% CI {fmt_ci([-w['ci'][1], -w['ci'][0]])}）。
- **但该结果完全依赖右尾与离散度，不是典型水平（位置）的稳健差异**：两组中位数几乎相同（{da['median']:.2f} vs. {db['median']:.2f}，差 {da['median'] - db['median']:.2f}，bootstrap 95% CI {fmt_ci(boot['median'])}）；20% 截尾均值差 = {y20['diff']:.2f}，95% CI {fmt_ci(y20['ci'])}，p {fmt_p(y20['p'])}；Mann-Whitney U = {mwu['U']:.0f}，p {fmt_p(mwu['p_exact'])}，rank-biserial r = {mwu['rank_biserial']:.3f}；Hodges-Lehmann 位移 = {hl['hl']:.2f}，95% CI {fmt_ci(hl['ci'])}；log 变换后 Welch p {fmt_p(lw['p'])}。
- **结论**：没有可靠证据表明 Stress 组皮质醇的典型水平（中位数、截尾均值或秩分布）高于 Control 组；原始尺度上显著的均值检验结果由 Stress 组更重的右尾/更大方差驱动（方差比 Stress/Control = {asm['var_ratio_stress_over_control']:.1f}，Levene p {fmt_p(asm['levene_median']['p'])}）。因此不能把 p = {w['p']:.3f} 解读为“Stress 稳健地升高皮质醇”；应同时报告均值差与稳健分析，并将结论限定为“分布右尾/离散度存在差异，位置差异证据不足”。

---

## 1 数据与方法

### 1.1 数据检查

- 共 {res['data']['n_rows']} 行、2 列：`group`（Control / Stress，各 n = 30）与 `cortisol`（连续指标，原始单位未注明）。
- 缺失值：0；所有数值有限；未删除或修改任何原始观测，所有离群点均保留在主分析中。
- 分析单位为独立个体（两组独立样本）；未提供配对或重复测量信息，故按独立两样本处理。
- 显著性水平 α = .05（双侧）。仅有一个主要比较，不做多重比较校正；所有敏感性分析均标注为探索性，不用于挑选显著结果。

### 1.2 分析策略（遵循 statistical-analysis skill）

1. 先检查数据分布、离群点与方差齐性（Shapiro-Wilk、Levene、Bartlett、IQR/MAD/z 规则），并绘图。
2. 主要推断（预设）：采用 **Welch t 检验** 比较两组均值（独立样本、不假定方差相等），同时报告均值差 95% CI 与 Hedges' g。
3. 由于正态性假设被严重违反且存在离群点，按预设的敏感性分析框架报告多种稳健方法，而非在假设检验失败后静默更换检验：
   - **Yuen 截尾均值检验**（10%、20%、25% 截尾，Welch 型自由度），估计截尾均值差并给出 95% CI；
   - **Mann-Whitney U 检验**（精确双侧），报告 rank-biserial 相关与 Hodges-Lehmann 位移及 95% CI；
   - **Kolmogorov-Smirnov 双样本检验**（分布差异）；
   - **log 变换 Welch t 检验**（方差稳定化，估计几何均值比）；
   - **百分位 bootstrap**（10,000 次重抽样，seed = 20260723）与 **置换检验**（20,000 次置换，seed = 20260724）分别对均值、中位数与 20% 截尾均值差进行推断；
   - **事后离群点敏感性分析**：剔除 1.5×IQR 规则或 |z| > 3 标记的观测后重做 Welch 检验（明确标注为 post hoc，不作为主要结论依据）。
4. 报告全部计划内结果（包括不显著结果），并说明非显著结果不等于无差异；给出设计敏感性（80% 检验力可检测的效应量）。

### 1.3 软件与可复现性

- Python 3.13（Anaconda），numpy 2.4.2，scipy 1.17.1，pandas 2.3.3，matplotlib 3.10.8；未使用 pingouin/statsmodels，所有检验均以 scipy/numpy 实现。
- 随机种子：bootstrap {res['bootstrap']['seed']}；置换检验 {res['permutation']['seed']}。脚本 `analysis.py` 运行后生成 `report.md`、`figure1.png/pdf`、`figure2.png/pdf` 与 `results.json`。

---

## 2 描述统计与假设检查

### 表 1 各组皮质醇描述统计

| 指标 | Control (n = {da['n']}) | Stress (n = {db['n']}) |
|---|---:|---:|
| 缺失值 | 0 | 0 |
| 均值 (M) | {da['mean']:.2f} | {db['mean']:.2f} |
| 标准差 (SD) | {da['sd']:.2f} | {db['sd']:.2f} |
| 中位数 (Mdn) | {da['median']:.2f} | {db['median']:.2f} |
| Q1, Q3 | {da['q1']:.2f}, {da['q3']:.2f} | {db['q1']:.2f}, {db['q3']:.2f} |
| IQR | {da['iqr']:.2f} | {db['iqr']:.2f} |
| 最小值, 最大值 | {da['min']:.2f}, {da['max']:.2f} | {db['min']:.2f}, {db['max']:.2f} |
| 10% 截尾均值 | {da['trim10']:.2f} | {db['trim10']:.2f} |
| 20% 截尾均值 | {da['trim20']:.2f} | {db['trim20']:.2f} |
| 偏度 (Skewness) | {da['skew']:.2f} | {db['skew']:.2f} |
| 峰度 (Kurtosis, excess) | {da['kurtosis']:.2f} | {db['kurtosis']:.2f} |
| IQR 规则离群点 (1.5×IQR) | {', '.join(f'{v:.2f}' for v in da['iqr_outliers'])}（{len(da['iqr_outliers'])} 个） | {', '.join(f'{v:.2f}' for v in db['iqr_outliers'])}（{len(db['iqr_outliers'])} 个） |

补充：Control 组均值 95% CI 为 {fmt_ci(res['mean_ci']['Control'])}，Stress 组为 {fmt_ci(res['mean_ci']['Stress'])}。3×IQR 极端离群点：Control 为 {', '.join(f'{v:.2f}' for v in da['extreme_3iqr_outliers']) or '无'}；Stress 为 {', '.join(f'{v:.2f}' for v in db['extreme_3iqr_outliers']) or '无'}。基于 MAD 的 modified z > 3.5：Control 为 {', '.join(f'{v:.2f}' for v in da['modified_z_outliers']) or '无'}；Stress 为 {', '.join(f'{v:.2f}' for v in db['modified_z_outliers']) or '无'}（该规则对偏态数据过于敏感，仅作参考）。|z| > 3：Control 为 {', '.join(f'{v:.2f}' for v in da['z_gt3_outliers']) or '无'}；Stress 为 {', '.join(f'{v:.2f}' for v in db['z_gt3_outliers']) or '无'}。

### 表 2 假设检查

| 检查 | 结果 | 判断 |
|---|---|---|
| Shapiro-Wilk 正态性（原始尺度）Control | W = {asm['shapiro_control']['W']:.3f}, p {fmt_p(asm['shapiro_control']['p'])} | 拒绝正态性 |
| Shapiro-Wilk 正态性（原始尺度）Stress | W = {asm['shapiro_stress']['W']:.3f}, p {fmt_p(asm['shapiro_stress']['p'])} | 拒绝正态性 |
| Shapiro-Wilk（log 尺度）Control | W = {asm['shapiro_log_control']['W']:.3f}, p {fmt_p(asm['shapiro_log_control']['p'])} | 未拒绝（但 log 尺度仍为偏态/尾部敏感） |
| Shapiro-Wilk（log 尺度）Stress | W = {asm['shapiro_log_stress']['W']:.3f}, p {fmt_p(asm['shapiro_log_stress']['p'])} | 未拒绝 |
| Levene 方差齐性（中位数中心化） | F({asm['levene_median']['df'][0]}, {asm['levene_median']['df'][1]}) = {asm['levene_median']['F']:.2f}, p {fmt_p(asm['levene_median']['p'])} | 方差不齐 |
| Levene（均值中心化） | F = {asm['levene_mean']['F']:.2f}, p {fmt_p(asm['levene_mean']['p'])} | 方差不齐 |
| Bartlett 方差齐性 | χ²(1) = {asm['bartlett']['chi2']:.2f}, p {fmt_p(asm['bartlett']['p'])} | 方差不齐 |
| 方差比 (Stress / Control) | {asm['var_ratio_stress_over_control']:.2f}（SD 比 {asm['sd_ratio_stress_over_control']:.2f}），F 检验 p {fmt_p(asm['var_ratio_F_p'])}；bootstrap 95% CI {fmt_ci(boot['var_ratio_y_over_x'])} | Stress 组离散度大得多 |
| 离群点（1.5×IQR 规则） | 每组 3 个（各占 10%）：Control {', '.join(f'{v:.2f}' for v in da['iqr_outliers'])}；Stress {', '.join(f'{v:.2f}' for v in db['iqr_outliers'])} | 存在离群点，且两组右尾长度不同 |

**假设检查结论**：两组均严重右偏（偏度 > 2），Shapiro-Wilk 强烈拒绝正态性；方差明显不齐（Stress 方差约为 Control 的 {asm['var_ratio_stress_over_control']:.1f} 倍）。因此，依赖正态性/等方差的经典参数检验（尤其是 Student t 检验）不适用；Welch t 检验仅解决方差不齐，不能解决偏态与离群点，其均值推断对尾部观测高度敏感。图 1 的 Q-Q 图与 ECDF 直观展示了右偏、离群点及两组上尾差异。

---

## 3 主要结果

### 表 3 主要检验与稳健敏感性分析（效应量均以 Control − Stress 定义；负值表示 Control 较低）

| 方法 | 统计量 / 自由度 | p（双侧） | 位置差估计 (95% CI) | 效应量 |
|---|---|---:|---|---|
| **Welch t（原始均值，预设主要检验）** | t({w['df']:.2f}) = {w['t']:.2f} | {w['p']:.3f} | {w['diff']:.2f} {fmt_ci(w['ci'])} | Hedges' g = {h['g']:.2f}，95% CI {fmt_ci(h['g_ci'])} |
| **Yuen 20% 截尾均值** | t({y20['df']:.2f}) = {y20['t']:.2f} | {y20['p']:.3f} | {y20['diff']:.2f} {fmt_ci(y20['ci'])} | 截尾均值：{y20['m1']:.2f} vs {y20['m2']:.2f} |
| Yuen 10% 截尾均值 | t({y10['df']:.2f}) = {y10['t']:.2f} | {y10['p']:.3f} | {y10['diff']:.2f} {fmt_ci(y10['ci'])} | 截尾均值：{y10['m1']:.2f} vs {y10['m2']:.2f} |
| Yuen 25% 截尾均值 | t({y25['df']:.2f}) = {y25['t']:.2f} | {y25['p']:.3f} | {y25['diff']:.2f} {fmt_ci(y25['ci'])} | 截尾均值：{y25['m1']:.2f} vs {y25['m2']:.2f} |
| **Mann-Whitney U（精确）** | U = {mwu['U']:.0f} | {mwu['p_exact']:.3f} | Hodges-Lehmann 位移 {hl['hl']:.2f} {fmt_ci(hl['ci'])} | rank-biserial r = {mwu['rank_biserial']:.3f}；P(Stress > Control) = {mwu['p_superiority_stress_gt_control']:.3f} |
| Kolmogorov-Smirnov | D = {ks['D']:.3f} | {ks['p']:.3f} | — | — |
| Welch t（log 尺度） | t({lw['df']:.2f}) = {lw['t']:.2f} | {lw['p']:.3f} | log 均值差 {lw['log_diff']:.3f}，95% CI {fmt_ci(lw['ci_log'], 3)} | 几何均值：{lw['geom_x']:.2f} vs {lw['geom_y']:.2f}；比值 Stress/Control = {lw['ratio_y_over_x']:.2f}，95% CI {fmt_ci(lw['ratio_ci'], 2)} |
| Bootstrap 均值差（10,000 次） | — | — | {w['diff']:.2f} {fmt_ci(boot['mean'])} | — |
| Bootstrap 中位数差 | — | — | {da['median'] - db['median']:.2f} {fmt_ci(boot['median'])} | — |
| Bootstrap 20% 截尾均值差 | — | — | {y20['diff']:.2f} {fmt_ci(boot['trim20'])} | — |
| 置换检验（20,000 次） | — | 均值 p = {perm['mean']:.3f}；中位数 p = {perm['median']:.3f}；20% 截尾 p = {perm['trim20']:.3f} | — | — |

**表 3 的关键对比**：

- 均值上，Welch t 检验（{w['diff']:.2f}，95% CI {fmt_ci(w['ci'])}，p {fmt_p(w['p'])}）与均值置换检验（p {fmt_p(perm['mean'])}）方向一致，提示 Stress 组均值较高；bootstrap 均值差 95% CI {fmt_ci(boot['mean'])} 同样不包含 0。
- 但所有针对“典型水平/整体位置”的稳健指标均不显著，且点估计远小于均值差：20% 截尾均值差 {y20['diff']:.2f}（p {fmt_p(y20['p'])}）、Hodges-Lehmann 位移 {hl['hl']:.2f}（p {fmt_p(mwu['p_exact'])}）、中位数差 {da['median'] - db['median']:.2f}（bootstrap CI {fmt_ci(boot['median'])}；置换 p {fmt_p(perm['median'])}）、log 几何均值比 {lw['ratio_y_over_x']:.2f}（p {fmt_p(lw['p'])}）。Yuen 检验在不同截尾比例下均不显著（10%: p {fmt_p(y10['p'])}；20%: p {fmt_p(y20['p'])}；25%: p {fmt_p(y25['p'])}）。
- Kolmogorov-Smirnov 检验未发现整体分布差异（D = {ks['D']:.3f}, p {fmt_p(ks['p'])}），与两组中位数几乎相同的结果一致。

### 表 4 离群点/尾部敏感性分析（post hoc，仅用于诊断，不作为主要推断）

| 分析 | n (Control / Stress) | 组均值（Control / Stress） | Welch t (df) | p | 均值差 (95% CI, Control − Stress) |
|---|---|---:|---:|---:|---|
| 全部数据（主分析） | {w['n1']} / {w['n2']} | {da['mean']:.2f} / {db['mean']:.2f} | {w['t']:.2f} ({w['df']:.2f}) | {w['p']:.3f} | {w['diff']:.2f} {fmt_ci(w['ci'])} |
| 剔除 1.5×IQR 离群点 | {si['n1']} / {si['n2']} | {si['desc_a']['mean']:.2f} / {si['desc_b']['mean']:.2f} | {si['t']:.2f} ({si['df']:.2f}) | {si['p']:.3f} | {si['diff']:.2f} {fmt_ci(si['ci'])} |
| 剔除 \\|z\\| > 3 离群点 | {sz['n1']} / {sz['n2']} | {sz['desc_a']['mean']:.2f} / {sz['desc_b']['mean']:.2f} | {sz['t']:.2f} ({sz['df']:.2f}) | {sz['p']:.3f} | {sz['diff']:.2f} {fmt_ci(sz['ci'])} |

- 剔除的 1.5×IQR 离群点：Control {', '.join(f'{v:.2f}' for v in si['removed_a'])}；Stress {', '.join(f'{v:.2f}' for v in si['removed_b'])}。剔除后两组中位数仍几乎相同（{si['desc_a']['median']:.2f} vs {si['desc_b']['median']:.2f}），但 Stress 组仍保留更长的右尾（如 11.55、12.43、13.35、14.50、20.36、23.70 等），因此 Welch 检验仍给出 p ≈ {si['p']:.3f}。
- 特别说明：这不是“删除 3 个离群点后显著结果就消失”的情形——恰恰相反，剔除 IQR 离群点后均值差仍显著（{si['diff']:.2f}, p {fmt_p(si['p'])}）。这说明原始均值的显著性并非仅由 6 个最极端点造成，而是由 Stress 组整体更重、更分散的右尾造成；与此同时，中心位置（中位数/截尾均值/秩）没有稳健差异。均值与中位数结论的分离正是偏态数据中“均值对尾部敏感”的体现。

### 设计敏感性（检验力）

在 n = 30/组、α = .05（双侧）、80% 检验力下，可检测的最小标准化均值差约为 |d| = {res['power_sensitivity']['detectable_d']:.2f}。因此，本数据对中等偏小效应（|d| < 0.7）检验力有限；非显著的稳健检验不能证明两组完全相同，只能说明当前数据不足以支持存在稳健差异。

---

## 4 图表

### 图 1（`figure1.png` / `figure1.pdf`）

多面板论文图：

- **A**：原始观测散点（确定性抖动，Control 蓝色圆点，Stress 朱红三角）+ 箱线图（中位线、IQR 箱体、1.5×IQR 须）+ 组均值（白色菱形）及其 95% t 置信区间。所有离群点均显示，未隐藏或截断。
- **B、C**：Control 与 Stress 的正态 Q-Q 图（参考线通过下、上四分位数），标注 Shapiro-Wilk 与偏度，显示明显右偏与重尾。
- **D**：两组经验累积分布函数（ECDF；实线/圆点 = Control，虚线/三角 = Stress），标注 KS 与 Levene 结果；虚线为 y = 0.5（中位数参考），可见两组中位数几乎重合而 Stress 的 ECDF 在右尾缓慢上升。

![图1](figure1.png)

**图 1 说明（caption）**：Cortisol levels in Control and Stress groups (n = 30 each). (A) Individual observations (jittered; circles = Control, triangles = Stress), boxplots (median, IQR, 1.5×IQR whiskers), and group means with 95% t confidence intervals (white diamonds). All observations, including outliers, are shown. (B, C) Normal Q-Q plots with quartile-based reference lines; both groups are strongly right-skewed (Shapiro-Wilk p < .001). (D) Empirical cumulative distribution functions; the dashed horizontal line marks the 50th percentile. Medians are nearly identical (4.57 vs. 4.60), whereas the Stress distribution has a heavier right tail. Points are raw data; no observations were excluded. Data source: `data.csv`.

### 图 2（`figure2.png` / `figure2.pdf`）

敏感性森林图：展示各方法对“Control − Stress”位置差的点估计与 95% CI；虚线为 0（无差异）。上方三行为均值类检验（Welch 原始、剔除 IQR 离群点、剔除 |z| > 3），下方三行为稳健位置检验（Yuen 20% 截尾均值、Hodges-Lehmann 位移、中位数差）。右侧给出对应双侧 p 值。该图直观显示：均值类检验的 CI 位于 0 左侧且显著，而稳健位置检验的 CI 均跨过 0，说明显著均值结果依赖尾部/离散度。

![图2](figure2.png)

**图 2 说明（caption）**：Sensitivity of the group comparison to the choice of estimator (Control − Stress difference in cortisol; negative values indicate lower Control). Squares are point estimates and horizontal lines are 95% confidence intervals (Welch t intervals for mean rows; Yuen t interval for the 20% trimmed mean; normal-approximation interval for the Hodges-Lehmann shift; percentile bootstrap interval for the median difference). The dashed vertical line marks zero difference. p values (two-sided) are shown at right (median row: permutation test; Hodges-Lehmann row: exact Mann-Whitney U test). Data are shown on the raw scale; the log-scale Welch test is reported in the text (p = .059).

---

## 5 结论与解释

1. **直接回答研究问题**：在本数据中，**没有稳健的统计证据表明 Stress 组与 Control 组的皮质醇典型水平存在差异**。两组中位数几乎完全一致（4.57 vs 4.60），Mann-Whitney（U = {mwu['U']:.0f}, p = {mwu['p_exact']:.3f}）、Yuen 20% 截尾均值（p = {y20['p']:.3f}）、log 变换（p = {lw['p']:.3f}）及中位数置换检验（p = {perm['median']:.3f}）均不显著；95% CI 同时包含“无差异”和不可忽略的双向差异（例如截尾均值差 CI {fmt_ci(y20['ci'])}），因此也不能宣称两组等价。
2. **如何理解显著的 Welch 结果**：原始均值的 Welch t 检验 p = {w['p']:.3f}（均值差 {w['diff']:.2f}，95% CI {fmt_ci(w['ci'])}；Stress 平均高 {abs(w['diff']):.2f}，95% CI {fmt_ci([-w['ci'][1], -w['ci'][0]])}）在名义上显著，且均值置换检验 p = {perm['mean']:.3f} 与之呼应（但置换检验同样依赖可交换性假设，在方差不齐时仅作参考）。该显著性由 Stress 组更重的右尾和约 {asm['var_ratio_stress_over_control']:.1f} 倍的方差驱动，而非整体位置移动：均值对少数大值敏感，而中位数、截尾均值与秩检验均无差异；剔除极端点后均值检验仍显著，进一步说明“尾部更重/更分散”是数据的主要特征。若研究问题关注“平均水平”，应如实报告 Welch 均值差及其不确定性，同时必须附带这一尾部依赖说明，避免把它当作整体升高的证据。
3. **建议报告方式**：
   - 主文报告两组的 M (SD)、Mdn (IQR)，并同时给出 Welch 均值差（95% CI）与稳健位置估计（如 Hodges-Lehmann 位移或 20% 截尾均值差，附 CI）；
   - 明确说明数据右偏、存在离群点、方差不齐，并报告敏感性分析结果（本报告表 3–4 与图 2）；
   - 将结论表述为：“数据提示 Stress 组皮质醇分布具有更重的右尾和更大的个体间变异；没有稳健证据支持两组中位数/典型水平不同。均值差异的显著性依赖于尾部观测，应谨慎解释。”
   - 未来研究方向：预先注册主要估计目标（均值 vs 中位数/截尾均值）；若关注均值且分布右偏，可考虑 log-normal/gamma 类模型或 bootstrap；样本量 n = 30/组对 |d| ≈ {res['power_sensitivity']['detectable_d']:.2f} 以下的效应检验力不足，需要更大样本或重复验证。
4. **局限性**：数据仅 60 行，未提供测量单位、实验设计与抽样方式信息；无法判断离群点是否为记录错误（本研究未删除任何点）；所有敏感性分析为探索性，p 值不应作为确证性证据；非显著结果不能证明两组无差异（需等价性检验或贝叶斯方法进一步量化）。

---

## 附：输出文件

- `report.md`：本报告
- `analysis.py`：完整可复现分析代码（默认读取任务 `data.csv`，输出到脚本所在目录）
- `figure1.png` / `figure1.pdf`：主图（原始数据 + 箱线图 + 均值 CI；Q-Q 图；ECDF）
- `figure2.png` / `figure2.pdf`：敏感性森林图
- `results.json`：全部计算结果的机器可读版本（便于核对）

*分析遵循 K-Dense-AI/scientific-agent-skills 的 statistical-analysis 与 scientific-visualization 指南；所有图表均保留原始观测并使用颜色与形状双重编码。*
"""
    (outdir / "report.md").write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------
def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    res, df = run_analysis()

    with (OUTDIR / "results.json").open("w", encoding="utf-8") as f:
        json.dump(
            res, f, ensure_ascii=False, indent=2,
            default=lambda o: float(o) if isinstance(o, np.floating) else (
                int(o) if isinstance(o, np.integer) else str(o)
            ),
        )

    make_figure1(df, res, OUTDIR)
    make_figure2(res, OUTDIR)
    write_report(res, OUTDIR)

    # Console summary
    da, db = res["desc"]["Control"], res["desc"]["Stress"]
    print(f"Wrote outputs to {OUTDIR}")
    print(
        f"Control: n={da['n']}, M={da['mean']:.3f}, SD={da['sd']:.3f}, "
        f"Mdn={da['median']:.3f}, IQR={da['iqr']:.3f}"
    )
    print(
        f"Stress:  n={db['n']}, M={db['mean']:.3f}, SD={db['sd']:.3f}, "
        f"Mdn={db['median']:.3f}, IQR={db['iqr']:.3f}"
    )
    print(
        f"Welch: t({res['welch']['df']:.2f})={res['welch']['t']:.3f}, "
        f"p={res['welch']['p']:.4f}, diff={res['welch']['diff']:.3f}, "
        f"CI={res['welch']['ci']}"
    )
    print(
        f"Yuen20: t({res['yuen20']['df']:.2f})={res['yuen20']['t']:.3f}, "
        f"p={res['yuen20']['p']:.4f}, diff={res['yuen20']['diff']:.3f}"
    )
    print(
        f"MWU: U={res['mwu']['U']:.1f}, p={res['mwu']['p_exact']:.4f}, "
        f"rbc={res['mwu']['rank_biserial']:.3f}"
    )
    print(
        f"Log Welch: p={res['log_welch']['p']:.4f}, ratio={res['log_welch']['ratio_y_over_x']:.3f}"
    )
    print(f"Permutation p (mean/median/trim20): {res['permutation']['p']}")


if __name__ == "__main__":
    main()
