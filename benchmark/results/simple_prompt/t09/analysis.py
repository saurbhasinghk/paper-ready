#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
t09_correlation_outlier -- correlation analysis in the presence of a
high-leverage outlier.

Pipeline
--------
1. Descriptives and distribution checks (full sample vs. outlier-excluded sample).
2. Outlier / high-leverage diagnostics: Tukey fences, MAD-based z, Mahalanobis
   distance, leverage, Cook's distance, standardized residuals, leave-one-out
   influence and leave-one-out prediction for the extreme point.
3. Assumption checks: Shapiro-Wilk normality, Breusch-Pagan heteroscedasticity,
   residual-vs-x rank correlation, quadratic curvature test.
4. Primary analysis: Spearman rank correlation (rho) with bootstrap 95% CI and
   permutation p-value. Sensitivity / comparison: Kendall tau and Pearson r
   with Fisher-z 95% CI, OLS slopes, and Theil-Sen robust slopes, with and
   without the high-leverage point.
5. Publication-quality figures:
      figure1.png / figure1.pdf -- scatter + model fits and CI forest plot
      figure2.png / figure2.pdf -- Q-Q plots and Cook's distance diagnostics
   results.json               -- machine-readable numerical results

Run:
    D:/Miniconda/python.exe analysis.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy.linalg as la

DEFAULT_DATA = (
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t09_correlation_outlier\data.csv"
)
DEFAULT_OUTDIR = str(Path(__file__).resolve().parent)

SEED_BOOT = 20261216
SEED_PERM = 12345
N_BOOT = 20000
N_PERM = 50000

# Okabe-Ito colour-blind-safe palette
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREY = "#555555"
LIGHT_GREY = "#BBBBBB"


# ----------------------------------------------------------------------------
# Basic statistical helpers
# ----------------------------------------------------------------------------
def describe(v) -> dict:
    v = np.asarray(v, dtype=float)
    q1, q3 = np.percentile(v, [25, 75])
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "sd": float(np.std(v, ddof=1)),
        "se": float(stats.sem(v)),
        "median": float(np.median(v)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "skewness": float(stats.skew(v, bias=False)),
        "kurtosis_excess": float(stats.kurtosis(v, bias=False)),
    }


def ols_fit(x, y) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    X = np.column_stack([np.ones(n), x])
    b = la.lstsq(X, y, rcond=None)[0]
    yhat = X @ b
    resid = y - yhat
    dof = n - 2
    sse = float(resid @ resid)
    sst = float(np.sum((y - y.mean()) ** 2))
    s2 = sse / dof
    xtx_inv = la.inv(X.T @ X)
    cov = s2 * xtx_inv
    se = np.sqrt(np.diag(cov))
    tcrit = float(stats.t.ppf(0.975, dof))
    tval = b[1] / se[1]
    pval = float(2 * stats.t.sf(abs(tval), dof))
    return {
        "n": int(n),
        "intercept": float(b[0]),
        "slope": float(b[1]),
        "se_intercept": float(se[0]),
        "se_slope": float(se[1]),
        "ci95_intercept": [float(b[0] - tcrit * se[0]), float(b[0] + tcrit * se[0])],
        "ci95_slope": [float(b[1] - tcrit * se[1]), float(b[1] + tcrit * se[1])],
        "t_slope": float(tval),
        "p_slope": pval,
        "r2": float(1.0 - sse / sst),
        "resid": resid,
        "yhat": yhat,
        "s2": float(s2),
        "dof": int(dof),
        "tcrit": tcrit,
        "xtx_inv": xtx_inv,
        "xbar": float(x.mean()),
        "sxx": float(np.sum((x - x.mean()) ** 2)),
    }


def spearman_rho(x, y) -> float:
    """Spearman rho as Pearson correlation of average ranks (with tie handling)."""
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt(np.sum(rx * rx) * np.sum(ry * ry))
    if denom == 0:
        return float("nan")
    return float(np.sum(rx * ry) / denom)


def fisher_z_ci(r: float, n: int, alpha: float = 0.05):
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    zcrit = stats.norm.ppf(1 - alpha / 2)
    lo, hi = np.tanh([z - zcrit * se, z + zcrit * se])
    return [float(lo), float(hi)]


def bootstrap_ci(x, y, method: str, n_boot: int = N_BOOT, seed: int = SEED_BOOT):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    n = x.size
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, yb = x[idx], y[idx]
        if method == "spearman":
            vals[b] = spearman_rho(xb, yb)
        elif method == "pearson":
            vals[b] = np.corrcoef(xb, yb)[0, 1]
        elif method == "kendall":
            vals[b] = stats.kendalltau(xb, yb).statistic
        else:
            raise ValueError(method)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "ci95_bootstrap_percentile": [float(lo), float(hi)],
        "bootstrap_se": float(np.std(vals, ddof=1)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def permutation_p_spearman(x, y, n_perm: int = N_PERM, seed: int = SEED_PERM) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    obs = abs(spearman_rho(x, y))
    count = 0
    for _ in range(n_perm):
        if abs(spearman_rho(x, rng.permutation(y))) >= obs - 1e-12:
            count += 1
    return float((count + 1) / (n_perm + 1))


def breusch_pagan_test(x, resid) -> dict:
    x = np.asarray(x, dtype=float)
    resid = np.asarray(resid, dtype=float)
    n = x.size
    X = np.column_stack([np.ones(n), x])
    e2 = resid ** 2
    b = la.lstsq(X, e2, rcond=None)[0]
    fitted = X @ b
    sst = float(np.sum((e2 - e2.mean()) ** 2))
    sse = float(np.sum((e2 - fitted) ** 2))
    r2 = 1.0 - sse / sst
    lm = n * r2
    return {
        "lm_statistic": float(lm),
        "df": 1,
        "p_value": float(stats.chi2.sf(lm, 1)),
        "aux_r2": float(r2),
    }


def tukey_fences(v):
    v = np.asarray(v, dtype=float)
    q1, q3 = np.percentile(v, [25, 75])
    iqr = q3 - q1
    lo = q1 - 1.5 * iqr
    hi = q3 + 1.5 * iqr
    return {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower_fence": float(lo),
        "upper_fence": float(hi),
        "outlier_values": [float(z) for z in v[(v < lo) | (v > hi)]],
    }


def mad_robust_z(v):
    v = np.asarray(v, dtype=float)
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    return (v - med) / (1.4826 * mad)


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def run_analysis(df: pd.DataFrame) -> dict:
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    n = x.size

    # Identify the bivariate extreme point automatically: largest Mahalanobis distance
    xy = np.column_stack([x, y])
    mu = xy.mean(axis=0)
    cov = np.cov(xy.T, ddof=1)
    cov_inv = la.inv(cov)
    diff = xy - mu
    mahal_d2 = np.einsum("ij,jk,ik->i", diff, cov_inv, diff)
    mahal_d = np.sqrt(mahal_d2)
    out_idx = int(np.argmax(mahal_d2))
    mask_out = np.ones(n, dtype=bool)
    mask_out[out_idx] = False
    xo, yo = x[mask_out], y[mask_out]

    # Khatri/descriptives
    descriptives = {
        "all": {"x": describe(x), "y": describe(y)},
        "outlier_excluded": {"x": describe(xo), "y": describe(yo)},
    }

    # Univariate outlier diagnostics
    mz_x = mad_robust_z(x)
    mz_y = mad_robust_z(y)
    outlier_diagnostics = {
        "outlier_index_1based": out_idx + 1,
        "outlier_x": float(x[out_idx]),
        "outlier_y": float(y[out_idx]),
        "tukey_x": tukey_fences(x),
        "tukey_y": tukey_fences(y),
        "mad_z_outlier_x": float(mz_x[out_idx]),
        "mad_z_outlier_y": float(mz_y[out_idx]),
        "mahalanobis_d2_outlier": float(mahal_d2[out_idx]),
        "mahalanobis_d_outlier": float(mahal_d[out_idx]),
        "mahalanobis_p_outlier": float(stats.chi2.sf(mahal_d2[out_idx], 2)),
        "mahalanobis_d2_max_other": float(np.max(mahal_d2[mask_out])),
        "mahalanobis_d2_max_other_index_1based": int(np.argmax(np.where(mask_out, mahal_d2, -np.inf)) + 1),
        "mahalanobis_p_max_other": float(stats.chi2.sf(np.max(mahal_d2[mask_out]), 2)),
    }

    # Full-sample OLS influence diagnostics
    full_fit = ols_fit(x, y)
    noout_fit = ols_fit(xo, yo)
    X_full = np.column_stack([np.ones(n), x])
    H = X_full @ full_fit["xtx_inv"] @ X_full.T
    h = np.diag(H)
    cooks = (full_fit["resid"] ** 2 / (2 * full_fit["s2"])) * h / (1 - h) ** 2
    std_resid = full_fit["resid"] / np.sqrt(full_fit["s2"] * (1 - h))
    outlier_diagnostics.update(
        {
            "leverage_outlier": float(h[out_idx]),
            "leverage_cutoff_2p_over_n": float(2 * 2 / n),
            "leverage_cutoff_3p_over_n": float(3 * 2 / n),
            "leverage_max_other": float(np.max(h[mask_out])),
            "cooks_d_outlier": float(cooks[out_idx]),
            "cooks_d_cutoff_4_over_n": float(4 / n),
            "cooks_d_max_other": float(np.max(cooks[mask_out])),
            "cooks_d_max_other_index_1based": int(np.argmax(np.where(mask_out, cooks, -np.inf)) + 1),
            "standardized_residual_outlier": float(std_resid[out_idx]),
            "standardized_residual_max_abs_other": float(np.max(np.abs(std_resid[mask_out]))),
            "raw_residual_outlier": float(full_fit["resid"][out_idx]),
        }
    )

    # Leave-one-out Pearson r
    loo_r = np.empty(n, dtype=float)
    for i in range(n):
        keep = np.ones(n, dtype=bool)
        keep[i] = False
        loo_r[i] = stats.pearsonr(x[keep], y[keep]).statistic
    loo_r_other = loo_r[mask_out]

    # Leave-one-out prediction of the extreme point from the remaining 30
    x0 = np.array([1.0, x[out_idx]])
    y_pred = float(x0 @ la.lstsq(np.column_stack([np.ones(n - 1), xo]), yo, rcond=None)[0])
    loo_se = float(np.sqrt(noout_fit["s2"] * (1.0 + x0 @ noout_fit["xtx_inv"] @ x0)))
    loo_t = float((y[out_idx] - y_pred) / loo_se)
    loo_p = float(2 * stats.t.sf(abs(loo_t), n - 1 - 2))

    outlier_diagnostics.update(
        {
            "loo_prediction_outlier": y_pred,
            "loo_prediction_se": loo_se,
            "loo_prediction_t": loo_t,
            "loo_prediction_p": loo_p,
            "loo_pearson_r_all": float(stats.pearsonr(x, y).statistic),
            "loo_pearson_r_without_outlier": float(stats.pearsonr(xo, yo).statistic),
            "loo_pearson_r_other_min": float(np.min(loo_r_other)),
            "loo_pearson_r_other_max": float(np.max(loo_r_other)),
        }
    )

    # Assumption checks
    shapiro = {
        "all": {
            "x": {"W": float(stats.shapiro(x).statistic), "p": float(stats.shapiro(x).pvalue)},
            "y": {"W": float(stats.shapiro(y).statistic), "p": float(stats.shapiro(y).pvalue)},
        },
        "outlier_excluded": {
            "x": {"W": float(stats.shapiro(xo).statistic), "p": float(stats.shapiro(xo).pvalue)},
            "y": {"W": float(stats.shapiro(yo).statistic), "p": float(stats.shapiro(yo).pvalue)},
        },
    }

    bp_full = breusch_pagan_test(x, full_fit["resid"])
    bp_noout = breusch_pagan_test(xo, noout_fit["resid"])
    res_spear_full = stats.spearmanr(x, np.abs(full_fit["resid"]))
    res_spear_noout = stats.spearmanr(xo, np.abs(noout_fit["resid"]))

    # Quadratic curvature test
    def quad_test(xx, yy):
        nn = xx.size
        Xr = np.column_stack([np.ones(nn), xx])
        Xf = np.column_stack([np.ones(nn), xx, xx ** 2])
        res_r = yy - Xr @ la.lstsq(Xr, yy, rcond=None)[0]
        res_f = yy - Xf @ la.lstsq(Xf, yy, rcond=None)[0]
        rss_r = float(res_r @ res_r)
        rss_f = float(res_f @ res_f)
        F = ((rss_r - rss_f) / 1.0) / (rss_f / (nn - 3))
        return {"F": float(F), "df1": 1, "df2": int(nn - 3), "p": float(stats.f.sf(F, 1, nn - 3))}

    assumptions = {
        "shapiro_wilk": shapiro,
        "breusch_pagan": {"all": bp_full, "outlier_excluded": bp_noout},
        "residual_abs_vs_x_spearman": {
            "all": {
                "rho": float(res_spear_full.statistic),
                "p": float(res_spear_full.pvalue),
            },
            "outlier_excluded": {
                "rho": float(res_spear_noout.statistic),
                "p": float(res_spear_noout.pvalue),
            },
        },
        "quadratic_curvature": {
            "all": quad_test(x, y),
            "outlier_excluded": quad_test(xo, yo),
        },
    }
    # Record duplicate values explicitly (ties affect rank-based statistics)
    x_vals, x_counts = np.unique(x, return_counts=True)
    y_vals, y_counts = np.unique(y, return_counts=True)
    assumptions["ties"] = {
        "x_values_with_ties": [float(v) for v in x_vals[x_counts > 1]],
        "y_values_with_ties": [float(v) for v in y_vals[y_counts > 1]],
    }

    # Correlation analyses
    def corr_block(xx, yy, permute=False):
        nn = xx.size
        pr = stats.pearsonr(xx, yy)
        sr = stats.spearmanr(xx, yy)
        kt = stats.kendalltau(xx, yy)
        rho_boot = bootstrap_ci(xx, yy, "spearman")
        kt_boot = bootstrap_ci(xx, yy, "kendall")
        ts = stats.theilslopes(yy, xx, alpha=0.95)
        block = {
            "n": int(nn),
            "pearson": {
                "r": float(pr.statistic),
                "p": float(pr.pvalue),
                "ci95_fisher_z": fisher_z_ci(float(pr.statistic), nn),
                "r2": float(pr.statistic ** 2),
            },
            "spearman": {
                "rho": float(sr.statistic),
                "p_asymptotic": float(sr.pvalue),
                "ci95_bootstrap": rho_boot["ci95_bootstrap_percentile"],
                "bootstrap_se": rho_boot["bootstrap_se"],
                "rho2": float(sr.statistic ** 2),
            },
            "kendall": {
                "tau_b": float(kt.statistic),
                "p": float(kt.pvalue),
                "ci95_bootstrap": kt_boot["ci95_bootstrap_percentile"],
                "bootstrap_se": kt_boot["bootstrap_se"],
            },
            "theil_sen": {
                "slope": float(ts.slope),
                "intercept": float(ts.intercept),
                "ci95_slope": [float(ts.low_slope), float(ts.high_slope)],
            },
        }
        if permute:
            block["spearman"]["p_permutation"] = permutation_p_spearman(xx, yy)
        return block

    correlation = {
        "all": corr_block(x, y, permute=True),
        "outlier_excluded": corr_block(xo, yo, permute=False),
    }

    regression = {
        "all": {k: v for k, v in full_fit.items() if k not in ("resid", "yhat", "xtx_inv")},
        "outlier_excluded": {k: v for k, v in noout_fit.items() if k not in ("resid", "yhat", "xtx_inv")},
    }

    results = {
        "data": {
            "n_rows": int(n),
            "columns": ["x", "y"],
            "missing_values": {c: int(df[c].isna().sum()) for c in ["x", "y"]},
            "outlier_row_1based": out_idx + 1,
            "outlier_x": float(x[out_idx]),
            "outlier_y": float(y[out_idx]),
        },
        "descriptives": descriptives,
        "outlier_diagnostics": outlier_diagnostics,
        "assumptions": assumptions,
        "correlation": correlation,
        "regression": regression,
        "settings": {
            "primary_test": "Spearman rank correlation",
            "bootstrap_resamples": N_BOOT,
            "bootstrap_seed": SEED_BOOT,
            "bootstrap_ci_method": "percentile",
            "permutation_resamples": N_PERM,
            "permutation_seed": SEED_PERM,
            "pearson_ci_method": "Fisher z",
        },
        "software": {
            "python": "D:/Miniconda/python.exe",
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    # Store arrays needed for figures outside JSON
    results["_arrays"] = {
        "x": x,
        "y": y,
        "xo": xo,
        "yo": yo,
        "out_idx": out_idx,
        "h": h,
        "cooks": cooks,
        "std_resid": std_resid,
        "full_fit": full_fit,
        "noout_fit": noout_fit,
        "mahal_d2": mahal_d2,
    }
    return results


def json_safe(obj):
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 10.5,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.2,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def ols_ci_band(fit, xgrid):
    xgrid = np.asarray(xgrid, dtype=float)
    yhat = fit["intercept"] + fit["slope"] * xgrid
    se_mean = np.sqrt(fit["s2"] * (1.0 / fit["n"] + (xgrid - fit["xbar"]) ** 2 / fit["sxx"]))
    half = fit["tcrit"] * se_mean
    return yhat, yhat - half, yhat + half


def make_figure1(results: dict, outdir: Path):
    setup_style()
    arr = results["_arrays"]
    x, y = arr["x"], arr["y"]
    xo, yo = arr["xo"], arr["yo"]
    out_idx = arr["out_idx"]
    fit_full, fit_no = arr["full_fit"], arr["noout_fit"]
    n, n_no = x.size, xo.size
    c_all = results["correlation"]["all"]
    c_no = results["correlation"]["outlier_excluded"]

    fig = plt.figure(figsize=(11.8, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.56)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---- Panel (a): scatter + OLS fits with 95% CI bands ----
    grid_all = np.linspace(x.min(), x.max(), 400)
    yh, lo, hi = ols_ci_band(fit_full, grid_all)
    ax.fill_between(grid_all, lo, hi, color=VERMILLION, alpha=0.12, linewidth=0, zorder=1)
    ax.plot(grid_all, yh, color=VERMILLION, lw=2.0, zorder=2)

    grid_no = np.linspace(xo.min(), xo.max(), 300)
    yh_n, lo_n, hi_n = ols_ci_band(fit_no, grid_no)
    ax.fill_between(grid_no, lo_n, hi_n, color=BLUE, alpha=0.18, linewidth=0, zorder=1)
    ax.plot(grid_no, yh_n, color=BLUE, lw=1.8, ls="--", zorder=2)

    ax.scatter(
        xo,
        yo,
        s=44,
        color=BLUE,
        edgecolor="white",
        linewidth=0.6,
        alpha=0.95,
        zorder=3,
    )
    ax.scatter(
        [x[out_idx]],
        [y[out_idx]],
        marker="D",
        s=98,
        color=VERMILLION,
        edgecolor="black",
        linewidth=0.7,
        zorder=5,
    )

    ax.annotate(
        "High-leverage point\n(25.0, 35.0)",
        xy=(x[out_idx], y[out_idx]),
        xytext=(14.3, 36.2),
        fontsize=8.6,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=GREY, lw=0.9, shrinkA=2, shrinkB=4),
    )

    ax.set_xlabel("x (arbitrary units, a.u.)")
    ax.set_ylabel("y (arbitrary units, a.u.)")
    ax.set_xlim(-0.54, 27.5)
    ax.set_ylim(-5.5, 41.0)

    handles = [
        Line2D(
            [], [], marker="o", linestyle="none", markersize=5.8,
            markerfacecolor=BLUE, markeredgecolor="white",
            label=f"Observations (n = {n_no})",
        ),
        Line2D(
            [], [], color=VERMILLION, lw=2.0,
            label=f"OLS, all data (n = {n}); 95% CI band",
        ),
        Line2D(
            [], [], color=BLUE, lw=1.8, ls="--",
            label=f"OLS, excl. outlier (n = {n_no}); 95% CI band",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        frameon=True,
        framealpha=0.96,
        edgecolor="#CCCCCC",
        borderpad=0.42,
        labelspacing=0.32,
        handlelength=1.35,
        fontsize=7.6,
    )

    # Inset zoom on the 30 bulk observations
    axins = ax.inset_axes([0.095, 0.56, 0.37, 0.36])
    axins.set_facecolor("white")
    grid_ins = np.linspace(xo.min(), xo.max(), 200)
    yhi, loi, hii = ols_ci_band(fit_no, grid_ins)
    axins.fill_between(grid_ins, loi, hii, color=BLUE, alpha=0.18, linewidth=0, zorder=1)
    axins.plot(grid_ins, yhi, color=BLUE, lw=1.5, ls="--", zorder=2)
    axins.scatter(
        xo, yo, s=22, color=BLUE, edgecolor="white", linewidth=0.4, alpha=0.95, zorder=3
    )
    axins.set_xlim(1.9, 7.5)
    axins.set_ylim(-2.9, 6.7)
    axins.set_title(f"Outlier excluded (n = {n_no})", fontsize=8.3, pad=3)
    axins.tick_params(labelsize=7.2, length=2.5, pad=1.5)
    axins.set_xlabel("x (a.u.)", fontsize=7.8, labelpad=1.5)
    axins.set_ylabel("y (a.u.)", fontsize=7.8, labelpad=1.5)

    ax.text(
        -0.105, 1.02, "a", transform=ax.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left",
    )

    # ---- Panel (b): effect sizes with 95% CI ----
    rows = [
        (
            "Pearson r \u2014 all data",
            c_all["pearson"]["r"],
            c_all["pearson"]["ci95_fisher_z"],
            VERMILLION,
            "o",
            True,
        ),
        (
            "Pearson r \u2014 outlier excluded",
            c_no["pearson"]["r"],
            c_no["pearson"]["ci95_fisher_z"],
            VERMILLION,
            "o",
            False,
        ),
        (
            "Spearman \u03c1 \u2014 all data",
            c_all["spearman"]["rho"],
            c_all["spearman"]["ci95_bootstrap"],
            BLUE,
            "s",
            True,
        ),
        (
            "Spearman \u03c1 \u2014 outlier excluded",
            c_no["spearman"]["rho"],
            c_no["spearman"]["ci95_bootstrap"],
            BLUE,
            "s",
            False,
        ),
    ]
    ypos = np.arange(len(rows))[::-1]
    labels = []
    for yp, (name, est, ci, color, marker, filled) in zip(ypos, rows):
        lo_e, hi_e = ci
        ax2.errorbar(
            est,
            yp,
            xerr=[[est - lo_e], [hi_e - est]],
            fmt="none",
            ecolor=color,
            elinewidth=1.8,
            capsize=4.0,
            capthick=1.4,
            zorder=2,
        )
        ax2.plot(
            est,
            yp,
            marker=marker,
            markersize=7.2,
            color=color if filled else "white",
            markerfacecolor=color if filled else "white",
            markeredgecolor=color,
            markeredgewidth=1.7,
            zorder=3,
        )
        if name.startswith("Pearson"):
            labels.append(f"{name}\nn = 31; r = {est:.2f} [{lo_e:.2f}, {hi_e:.2f}]" if filled
                          else f"{name}\nn = 30; r = {est:.2f} [{lo_e:.2f}, {hi_e:.2f}]")
        else:
            labels.append(f"{name}\nn = 31; \u03c1 = {est:.2f} [{lo_e:.2f}, {hi_e:.2f}]" if filled
                          else f"{name}\nn = 30; \u03c1 = {est:.2f} [{lo_e:.2f}, {hi_e:.2f}]")

    ax2.axvline(0, color="#666666", ls="--", lw=1.0, zorder=1)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.set_xlim(-0.56, 1.05)
    ax2.set_ylim(-0.65, 3.65)
    ax2.set_xlabel("Correlation coefficient (95% CI)")
    ax2.set_title("Effect sizes and 95% confidence intervals", fontsize=10.2, pad=8)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.text(
        -0.42, 1.02, "b", transform=ax2.transAxes,
        fontsize=13, fontweight="bold", va="top", ha="left",
    )

    fig.savefig(outdir / "figure1.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(outdir / "figure1.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figure2(results: dict, outdir: Path):
    setup_style()
    arr = results["_arrays"]
    xo, yo = arr["xo"], arr["yo"]
    cooks = arr["cooks"]
    out_idx = arr["out_idx"]
    n = arr["x"].size
    sh = results["assumptions"]["shapiro_wilk"]["outlier_excluded"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55))
    fig.subplots_adjust(wspace=0.38)

    for ax, vals, name, sh_key in [
        (axes[0], xo, "x", "x"),
        (axes[1], yo, "y", "y"),
    ]:
        (osm, osr), (slope, intercept, _r) = stats.probplot(vals, dist="norm")
        ax.scatter(osm, osr, s=28, color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
        xx = np.array([osm.min() - 0.15, osm.max() + 0.15])
        ax.plot(xx, slope * xx + intercept, color=GREY, lw=1.2, ls="--", zorder=2)
        ax.set_xlabel("Theoretical normal quantiles")
        ax.set_ylabel(f"{name} (a.u.)")
        ax.set_title(f"Normal Q\u2013Q plot: {name} (n = 30)", fontsize=10.0, pad=6)
        ax.text(
            0.04, 0.96,
            f"Shapiro\u2013Wilk\nW = {sh[sh_key]['W']:.3f}, p = {sh[sh_key]['p']:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.0, color="#333333",
        )

    axes[0].text(-0.163, 1.05, "a", transform=axes[0].transAxes, fontsize=13, fontweight="bold", va="top")
    axes[1].text(-0.163, 1.05, "b", transform=axes[1].transAxes, fontsize=13, fontweight="bold", va="top")

    idx = np.arange(1, n + 1)
    colors = [VERMILLION if i == out_idx else BLUE for i in range(n)]
    axes[2].vlines(idx, 1e-4, cooks, color=colors, lw=1.1, alpha=0.9, zorder=2)
    axes[2].scatter(idx, cooks, s=24, c=colors, edgecolor="white", linewidth=0.4, zorder=3)
    axes[2].scatter(
        [out_idx + 1], [cooks[out_idx]], marker="D", s=58, color=VERMILLION,
        edgecolor="black", linewidth=0.6, zorder=4,
    )
    axes[2].axhline(4 / n, color="#666666", ls="--", lw=1.0, zorder=1)
    axes[2].text(n + 0.6, 4 / n * 1.35, f"4/n = {4/n:.3f}", ha="right", va="bottom", fontsize=8.0, color="#444444")
    axes[2].set_yscale("log")
    axes[2].set_ylim(8e-5, 250)
    axes[2].set_xlim(0, n + 1.5)
    axes[2].set_xticks([1, 5, 10, 15, 20, 25, 30])
    axes[2].set_xlabel("Observation index (1\u201331)")
    axes[2].set_ylabel("Cook's distance (log scale)")
    axes[2].set_title("Influence: Cook's distance", fontsize=10.0, pad=6)
    axes[2].annotate(
        f"Obs {out_idx + 1}: {cooks[out_idx]:.1f}",
        xy=(out_idx + 1, cooks[out_idx]),
        xytext=(21.5, 90),
        fontsize=8.3,
        arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8, shrinkA=1, shrinkB=4),
    )
    axes[2].text(-0.163, 1.05, "c", transform=axes[2].transAxes, fontsize=13, fontweight="bold", va="top")

    fig.savefig(outdir / "figure2.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(outdir / "figure2.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------
# IO
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="t09 correlation with high-leverage outlier")
    parser.add_argument("--data", default=DEFAULT_DATA, help="Path to data.csv")
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR, help="Output directory")
    args = parser.parse_args()

    data_path = Path(args.data)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    if not {"x", "y"}.issubset(df.columns):
        raise SystemExit(f"data must contain columns x and y; found {list(df.columns)}")
    df = df[["x", "y"]].dropna().reset_index(drop=True)
    df["x"] = pd.to_numeric(df["x"], errors="raise")
    df["y"] = pd.to_numeric(df["y"], errors="raise")

    results = run_analysis(df)

    with open(outdir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(json_safe(results), fh, ensure_ascii=False, indent=2)

    make_figure1(results, outdir)
    make_figure2(results, outdir)

    # Console summary
    print(f"n = {results['data']['n_rows']}")
    print(f"outlier: row {results['data']['outlier_row_1based']} "
          f"({results['data']['outlier_x']}, {results['data']['outlier_y']})")
    for subset in ["all", "outlier_excluded"]:
        c = results["correlation"][subset]
        print(f"\n[{subset}] n = {c['n']}")
        print(f"  Pearson  r = {c['pearson']['r']:.4f}, p = {c['pearson']['p']:.4g}, "
              f"95% CI {c['pearson']['ci95_fisher_z']}")
        print(f"  Spearman rho = {c['spearman']['rho']:.4f}, p = {c['spearman']['p_asymptotic']:.4g}, "
              f"95% CI {c['spearman']['ci95_bootstrap']}")
        if "p_permutation" in c["spearman"]:
            print(f"    permutation p = {c['spearman']['p_permutation']:.4g}")
        print(f"  Kendall tau = {c['kendall']['tau_b']:.4f}, p = {c['kendall']['p']:.4g}, "
              f"95% CI {c['kendall']['ci95_bootstrap']}")
        print(f"  OLS slope = {results['regression'][subset]['slope']:.4f}, "
              f"95% CI {results['regression'][subset]['ci95_slope']}, p = {results['regression'][subset]['p_slope']:.4g}")
    od = results["outlier_diagnostics"]
    print("\nInfluence diagnostics for outlier:")
    for key in ["leverage_outlier", "cooks_d_outlier", "mahalanobis_d2_outlier",
                "standardized_residual_outlier", "loo_prediction_t", "loo_prediction_p",
                "loo_pearson_r_without_outlier"]:
        print(f"  {key} = {od[key]:.4g}")
    print(f"\nWrote results.json, figure1.png/pdf, figure2.png/pdf to {outdir}")


if __name__ == "__main__":
    main()
