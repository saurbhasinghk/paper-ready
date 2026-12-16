#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
t09 | Correlation analysis with a high-leverage outlier
=======================================================
Data: 31 paired observations (x, y), two continuous variables.

Workflow (following the statistical-analysis skill):
1. Inspect data (descriptives, missingness, distributions).
2. Fit simple OLS and run influence / outlier diagnostics
   (IQR, z-score, leverage, Cook's D, standardized/studentized residuals,
   DFFITS, Mahalanobis distance, leave-one-out sensitivity).
3. Pearson correlation (linear association) with Fisher-z 95% CI,
   Spearman rho and Kendall tau (monotone rank association),
   Theil-Sen robust slope, bootstrap and permutation checks.
4. Repeat the correlation analysis with the identified high-leverage
   observation excluded (sensitivity / primary robust analysis) and report
   both results transparently.
5. Produce publication-ready figures (Okabe-Ito colours + redundant shapes).

Runtime: Python 3.x, numpy, pandas, scipy, matplotlib.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUTDIR = HERE
DATA_PATH = (
    HERE.parents[2]
    / "tasks"
    / "t09_correlation_outlier"
    / "data.csv"
)
# Fallback: explicit absolute path (robust if script is moved)
if not DATA_PATH.exists():
    DATA_PATH = Path(
        r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
        r"\paper-ready\benchmark\tasks\t09_correlation_outlier\data.csv"
    )

SEED = 20260723
N_BOOT = 20000
N_PERM = 20000
ALPHA = 0.05

# Okabe-Ito colourblind-safe palette (https://jfly.uni-koeln.de/color/)
BLUE = "#0072B2"
VERMILLION = "#D55E00"
# Darker vermillion for small annotation text (>= 4.5:1 contrast on white);
# markers/lines keep the standard Okabe-Ito vermillion (>= 3:1 graphical).
VERMILLION_TEXT = "#A63F00"
INK = "#1A1A1A"
GREY = "#666666"
LIGHT_GREY = "#BFBFBF"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def describe(a: np.ndarray) -> dict:
    q1, q3 = np.percentile(a, [25, 75])
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=1)),
        "median": float(np.median(a)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "skew": float(stats.skew(a)),
    }


def fisher_z_ci(r: float, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Normal-approximation 95% CI for a Pearson correlation (Fisher z)."""
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    crit = stats.norm.ppf(1 - alpha / 2)
    return float(np.tanh(z - crit * se)), float(np.tanh(z + crit * se))


def bootstrap_corr_ci(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator, B: int = N_BOOT
) -> dict:
    """Percentile bootstrap CI for Pearson r (vectorised, fixed seed upstream)."""
    n = len(a)
    vals = []
    chunk = 5000
    remaining = B
    while remaining > 0:
        m = min(chunk, remaining)
        idx = rng.integers(0, n, size=(m, n))
        aa = a[idx]
        bb = b[idx]
        aa = aa - aa.mean(axis=1, keepdims=True)
        bb = bb - bb.mean(axis=1, keepdims=True)
        num = np.sum(aa * bb, axis=1)
        den = np.sqrt(np.sum(aa * aa, axis=1) * np.sum(bb * bb, axis=1))
        vals.append(num / den)
        remaining -= m
    vals = np.concatenate(vals)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "B": int(B),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "frac_negative": float(np.mean(vals < 0)),
        "frac_below_0.3": float(np.mean(vals < 0.3)),
    }


def permutation_p(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator, B: int = N_PERM
) -> float:
    """Two-sided permutation p-value for Pearson r (|r_perm| >= |r_obs|)."""
    r_obs = abs(np.corrcoef(a, b)[0, 1])
    n = len(a)
    count = 0
    chunk = 5000
    remaining = B
    while remaining > 0:
        m = min(chunk, remaining)
        base = np.broadcast_to(b, (m, n))
        perms = rng.permuted(base, axis=1)
        aa = a[None, :] - a.mean()
        pp = perms - perms.mean(axis=1, keepdims=True)
        num = np.sum(aa * pp, axis=1)
        den = np.sqrt(np.sum(aa * aa) * np.sum(pp * pp, axis=1))
        r_perm = num / den
        count += int(np.sum(np.abs(r_perm) >= r_obs))
        remaining -= m
    return float((count + 1) / (B + 1))


def analyze_pair(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict:
    n = len(x)
    r, p = stats.pearsonr(x, y)
    ci_lo, ci_hi = fisher_z_ci(r, n)
    t_stat = r * np.sqrt((n - 2) / (1 - r * r))
    lr = stats.linregress(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    tau, p_tau = stats.kendalltau(x, y)
    ts_slope, ts_intercept, ts_lo, ts_hi = stats.theilslopes(y, x, alpha=0.95)

    resid = y - (lr.intercept + lr.slope * x)
    sw_x = stats.shapiro(x)
    sw_y = stats.shapiro(y)
    sw_res = stats.shapiro(resid)

    return {
        "n": int(n),
        "descriptives": {"x": describe(x), "y": describe(y)},
        "pearson": {
            "r": float(r),
            "p": float(p),
            "df": int(n - 2),
            "t": float(t_stat),
            "r2": float(r * r),
            "ci_low": ci_lo,
            "ci_high": ci_hi,
        },
        "ols": {
            "slope": float(lr.slope),
            "intercept": float(lr.intercept),
            "slope_se": float(lr.stderr),
            "slope_p": float(lr.pvalue),
            "r2": float(lr.rvalue ** 2),
        },
        "spearman": {"rho": float(rho), "p": float(p_rho)},
        "kendall": {"tau": float(tau), "p": float(p_tau)},
        "theil_sen": {
            "slope": float(ts_slope),
            "intercept": float(ts_intercept),
            "ci_low": float(ts_lo),
            "ci_high": float(ts_hi),
        },
        "shapiro": {
            "x": {"W": float(sw_x.statistic), "p": float(sw_x.pvalue)},
            "y": {"W": float(sw_y.statistic), "p": float(sw_y.pvalue)},
            "residuals": {"W": float(sw_res.statistic), "p": float(sw_res.pvalue)},
        },
        "bootstrap_r": bootstrap_corr_ci(x, y, rng),
        "permutation_p": permutation_p(x, y, rng),
    }


def regression_diagnostics(x: np.ndarray, y: np.ndarray) -> dict:
    """Simple OLS influence diagnostics (p = 2 parameters: intercept + slope)."""
    n = len(x)
    p = 2
    X = np.column_stack([np.ones(n), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    fitted = X @ beta
    resid = y - fitted
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    s2 = float(resid @ resid / (n - p))
    std_resid = resid / np.sqrt(s2 * (1 - h))
    # Externally studentized residuals
    s2_i = ((n - p) * s2 - resid ** 2 / (1 - h)) / (n - p - 1)
    stud_resid = resid / np.sqrt(s2_i * (1 - h))
    cooks = (resid ** 2 / (p * s2)) * h / (1 - h) ** 2
    dffits = stud_resid * np.sqrt(h / (1 - h))

    # Mahalanobis distance (sample covariance, ddof=1), exact F test (df = 2, n-2)
    S = np.cov(x, y, rowvar=False)
    S_inv = np.linalg.inv(S)
    mu = np.array([x.mean(), y.mean()])
    points = np.column_stack([x, y]) - mu
    d2 = np.einsum("ij,jk,ik->i", points, S_inv, points)
    mal_f = d2 * (n - p) / (p * (n - 1))
    mal_p = stats.f.sf(mal_f, p, n - p)

    # Univariate outlier screens
    z_scores = {
        "x": (x - x.mean()) / x.std(ddof=1),
        "y": (y - y.mean()) / y.std(ddof=1),
    }
    iqr_out = {}
    bounds = {}
    for name, arr in [("x", x), ("y", y)]:
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        bounds[name] = {"lower": float(lo), "upper": float(hi)}
        iqr_out[name] = np.where((arr < lo) | (arr > hi))[0].tolist()

    # Leave-one-out sensitivity (Pearson r and OLS slope)
    loo_r, loo_slope = [], []
    for i in range(n):
        keep = np.arange(n) != i
        loo_r.append(stats.pearsonr(x[keep], y[keep])[0])
        loo_slope.append(stats.linregress(x[keep], y[keep]).slope)
    loo_r = np.asarray(loo_r)
    loo_slope = np.asarray(loo_slope)

    return {
        "n": int(n),
        "p_parameters": p,
        "beta": [float(beta[0]), float(beta[1])],
        "residual_sd": float(np.sqrt(s2)),
        "leverage": h.tolist(),
        "cooks_d": cooks.tolist(),
        "std_resid": std_resid.tolist(),
        "stud_resid": stud_resid.tolist(),
        "dffits": dffits.tolist(),
        "mahalanobis_d2": d2.tolist(),
        "mahalanobis_f": mal_f.tolist(),
        "mahalanobis_p": mal_p.tolist(),
        "z_scores": {"x": z_scores["x"].tolist(), "y": z_scores["y"].tolist()},
        "iqr_bounds": bounds,
        "iqr_outliers_1based": {k: [i + 1 for i in v] for k, v in iqr_out.items()},
        "thresholds": {
            "leverage_2p_over_n": float(2 * p / n),
            "leverage_3p_over_n": float(3 * p / n),
            "cooks_d_4_over_n": float(4 / n),
            "dffits_cutoff": float(2 * np.sqrt(p / n)),
            "std_resid_cutoff": 3.0,
        },
        "loo": {
            "r_min": float(loo_r.min()),
            "r_max": float(loo_r.max()),
            "slope_min": float(loo_slope.min()),
            "slope_max": float(loo_slope.max()),
            "r_per_index": loo_r.tolist(),
            "slope_per_index": loo_slope.tolist(),
        },
    }


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7,
            "axes.linewidth": 0.6,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def tidy_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", pad=2)


def add_ols_fit(ax: plt.Axes, x: np.ndarray, y: np.ndarray, xlim: tuple[float, float]):
    """OLS line + 95% confidence band over the observed x range only."""
    n = len(x)
    lr = stats.linregress(x, y)
    # Restrict the fitted line/band to the observed range (no extrapolation);
    # xlim is accepted for interface stability but not used to extend the fit.
    xx = np.linspace(float(np.min(x)), float(np.max(x)), 250)
    yy = lr.intercept + lr.slope * xx
    resid = y - (lr.intercept + lr.slope * x)
    s = np.sqrt(resid @ resid / (n - 2))
    sxx = np.sum((x - x.mean()) ** 2)
    se = s * np.sqrt(1.0 / n + (xx - x.mean()) ** 2 / sxx)
    tcrit = stats.t.ppf(0.975, n - 2)
    ax.fill_between(
        xx,
        yy - tcrit * se,
        yy + tcrit * se,
        color=BLUE,
        alpha=0.15,
        linewidth=0,
        zorder=1,
    )
    ax.plot(xx, yy, color=INK, linewidth=1.25, zorder=2)
    return lr


def make_figure1(
    x: np.ndarray,
    y: np.ndarray,
    outlier_idx: int,
    stats_full: dict,
    stats_no: dict,
) -> None:
    apply_style()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(180 / 25.4, 80 / 25.4),
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.06, wspace=0.04)

    mask = np.ones(len(x), dtype=bool)
    mask[outlier_idx] = False

    # ---- Panel (a): all observations -------------------------------------
    ax = axes[0]
    ax.scatter(
        x[mask],
        y[mask],
        s=18,
        color=BLUE,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label="Observation",
    )
    ax.scatter(
        x[outlier_idx],
        y[outlier_idx],
        s=52,
        marker="D",
        color=VERMILLION,
        edgecolor="white",
        linewidth=0.7,
        zorder=5,
        label="High-leverage observation (31)",
    )
    add_ols_fit(ax, x, y, xlim=(-0.5, 27.5))

    ax.set_xlim(-0.5, 27.5)
    ax.set_ylim(-6, 40)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_yticks([-5, 0, 5, 10, 15, 20, 25, 30, 35, 40])
    ax.set_xlabel("x", fontstyle="italic")
    ax.set_ylabel("y", fontstyle="italic")
    ax.set_title("(a) All observations (n = 31)", loc="left", fontweight="bold", pad=4)
    tidy_axes(ax)

    r_full = stats_full["pearson"]["r"]
    p_full = stats_full["pearson"]["p"]
    r2_full = stats_full["pearson"]["r2"]
    p_txt = "p < .001" if p_full < 0.001 else f"p = {p_full:.3f}"
    ax.text(
        0.03,
        0.97,
        f"Pearson r = {r_full:.2f}\n{p_txt}, R² = {r2_full:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        linespacing=1.3,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor=LIGHT_GREY,
            linewidth=0.5,
        ),
        zorder=6,
    )
    ax.annotate(
        f"Obs. 31 ({x[outlier_idx]:.1f}, {y[outlier_idx]:.1f})",
        xy=(x[outlier_idx], y[outlier_idx]),
        xytext=(13.2, 36.8),
        fontsize=7,
        color=VERMILLION_TEXT,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=VERMILLION, linewidth=0.7, shrinkB=3),
        zorder=6,
    )

    handles = [
        Line2D(
            [], [], marker="o", linestyle="None", markersize=4.2,
            markerfacecolor=BLUE, markeredgecolor="white", label="Observation",
        ),
        Line2D(
            [], [], marker="D", linestyle="None", markersize=5.0,
            markerfacecolor=VERMILLION, markeredgecolor="white",
            label="High-leverage obs. (31)",
        ),
        Line2D([], [], color=INK, linewidth=1.25, label="OLS fit"),
        Patch(facecolor=BLUE, alpha=0.15, edgecolor="none", label="95% CI of fit"),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        frameon=False,
        handletextpad=0.5,
        borderaxespad=0.4,
        labelspacing=0.35,
    )

    # ---- Panel (b): outlier excluded -------------------------------------
    ax = axes[1]
    ax.scatter(
        x[mask],
        y[mask],
        s=18,
        color=BLUE,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    add_ols_fit(ax, x[mask], y[mask], xlim=(1.5, 7.8))

    ax.set_xlim(1.5, 7.8)
    ax.set_ylim(-3.0, 7.5)
    ax.set_xticks([2, 3, 4, 5, 6, 7])
    ax.set_yticks([-2, 0, 2, 4, 6])
    ax.set_xlabel("x", fontstyle="italic")
    ax.set_ylabel("y", fontstyle="italic")
    ax.set_title(
        "(b) Excluding observation 31 (n = 30)", loc="left", fontweight="bold", pad=4
    )
    tidy_axes(ax)

    r_no = stats_no["pearson"]["r"]
    p_no = stats_no["pearson"]["p"]
    r2_no = stats_no["pearson"]["r2"]
    p_txt = "p < .001" if p_no < 0.001 else f"p = {p_no:.3f}"
    ax.text(
        0.03,
        0.97,
        f"Pearson r = {r_no:.2f}\n{p_txt}, R² = {r2_no:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        linespacing=1.3,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor=LIGHT_GREY,
            linewidth=0.5,
        ),
        zorder=6,
    )
    ax.text(
        0.98,
        0.97,
        "Obs. 31 (25.0, 35.0) excluded\n(outside axis range)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color=VERMILLION_TEXT,
        linespacing=1.2,
        zorder=6,
    )

    fig.savefig(OUTDIR / "figure1.png", dpi=600)
    fig.savefig(OUTDIR / "figure1.pdf")
    fig.savefig(OUTDIR / "figure1.svg")
    plt.close(fig)


def make_figure2(x: np.ndarray, y: np.ndarray, diag: dict, outlier_idx: int) -> None:
    apply_style()
    n = len(x)
    idx = np.arange(1, n + 1)
    mask = np.ones(n, dtype=bool)
    mask[outlier_idx] = False
    h = np.asarray(diag["leverage"])
    cd = np.asarray(diag["cooks_d"])
    th = diag["thresholds"]

    fig, axes = plt.subplots(
        1, 2, figsize=(180 / 25.4, 70 / 25.4), layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.06, wspace=0.05)

    # ---- (a) Leverage ----------------------------------------------------
    ax = axes[0]
    ax.axhline(th["leverage_2p_over_n"], color=GREY, linewidth=0.7, linestyle="--", zorder=1)
    ax.axhline(th["leverage_3p_over_n"], color=GREY, linewidth=0.7, linestyle=":", zorder=1)
    ax.text(
        0.99, th["leverage_2p_over_n"] + 0.02,
        f"2p/n = {th['leverage_2p_over_n']:.2f}",
        transform=ax.get_yaxis_transform(), ha="right", va="bottom",
        fontsize=6.5, color=GREY,
    )
    ax.text(
        0.99, th["leverage_3p_over_n"] + 0.02,
        f"3p/n = {th['leverage_3p_over_n']:.2f}",
        transform=ax.get_yaxis_transform(), ha="right", va="bottom",
        fontsize=6.5, color=GREY,
    )
    ax.vlines(idx[mask], 0, h[mask], color=BLUE, linewidth=0.8, zorder=2)
    ax.plot(idx[mask], h[mask], "o", markersize=3.2, markerfacecolor=BLUE,
            markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    ax.vlines(idx[outlier_idx], 0, h[outlier_idx], color=VERMILLION, linewidth=1.0, zorder=2)
    ax.plot(idx[outlier_idx], h[outlier_idx], "D", markersize=5.2,
            markerfacecolor=VERMILLION, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
    ax.annotate(
        f"Obs. 31\nh = {h[outlier_idx]:.2f}",
        xy=(idx[outlier_idx], h[outlier_idx]),
        xytext=(25.0, 0.70),
        fontsize=7,
        color=VERMILLION_TEXT,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-", color=VERMILLION, linewidth=0.7, shrinkB=3),
        zorder=5,
    )
    ax.set_xlim(0.2, 32.8)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 31])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Observation index", fontstyle="italic")
    ax.set_ylabel("Leverage ($h_{ii}$)")
    ax.set_title("(a) Leverage", loc="left", fontweight="bold", pad=4)
    tidy_axes(ax)
    ax.text(
        0.03, 0.97,
        f"max other h = {h[mask].max():.3f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.8, color=GREY,
    )

    # ---- (b) Cook's distance --------------------------------------------
    ax = axes[1]
    ax.set_yscale("log")
    ax.axhline(th["cooks_d_4_over_n"], color=GREY, linewidth=0.7, linestyle="--", zorder=1)
    ax.text(
        0.99, th["cooks_d_4_over_n"] * 1.12,
        f"4/n = {th['cooks_d_4_over_n']:.2f}",
        transform=ax.get_yaxis_transform(), ha="right", va="bottom",
        fontsize=6.5, color=GREY,
    )
    floor = 1e-4
    ax.vlines(idx[mask], floor, cd[mask], color=BLUE, linewidth=0.8, zorder=2)
    ax.plot(idx[mask], cd[mask], "o", markersize=3.2, markerfacecolor=BLUE,
            markeredgecolor="white", markeredgewidth=0.4, zorder=3)
    ax.vlines(idx[outlier_idx], floor, cd[outlier_idx], color=VERMILLION,
              linewidth=1.0, zorder=2)
    ax.plot(idx[outlier_idx], cd[outlier_idx], "D", markersize=5.2,
            markerfacecolor=VERMILLION, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
    ax.annotate(
        f"Obs. 31\nD = {cd[outlier_idx]:.2f}",
        xy=(idx[outlier_idx], cd[outlier_idx]),
        xytext=(23.0, 6.0),
        fontsize=7,
        color=VERMILLION_TEXT,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-", color=VERMILLION, linewidth=0.7, shrinkB=3),
        zorder=5,
    )
    ax.set_xlim(0.2, 32.8)
    ax.set_ylim(floor, 200)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 31])
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10, 100])
    ax.set_yticklabels(["0.001", "0.01", "0.1", "1", "10", "100"])
    ax.set_xlabel("Observation index", fontstyle="italic")
    ax.set_ylabel("Cook's D (log scale)")
    ax.set_title("(b) Cook's distance", loc="left", fontweight="bold", pad=4)
    tidy_axes(ax)
    i_other = int(np.argmax(np.where(mask, cd, -np.inf)))
    ax.text(
        0.03, 0.97,
        f"max other D = {cd[mask].max():.3f} (obs. {i_other + 1})",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.8, color=GREY,
    )

    fig.savefig(OUTDIR / "figure2.png", dpi=600)
    fig.savefig(OUTDIR / "figure2.pdf")
    fig.savefig(OUTDIR / "figure2.svg")
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    df = pd.read_csv(DATA_PATH)
    assert list(df.columns) == ["x", "y"], f"Unexpected columns: {df.columns.tolist()}"
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    n = len(df)
    assert not np.isnan(x).any() and not np.isnan(y).any()

    # Full-data OLS influence diagnostics
    diag = regression_diagnostics(x, y)
    cooks = np.asarray(diag["cooks_d"])
    h = np.asarray(diag["leverage"])
    th = diag["thresholds"]

    # Data-driven flag for high-leverage influential points:
    # Cook's D above 4/n AND leverage above 2p/n.
    influential = (cooks > th["cooks_d_4_over_n"]) & (
        h > th["leverage_2p_over_n"]
    )
    excluded = np.where(influential)[0].tolist()
    assert excluded == [n - 1], f"Expected only the last observation flagged; got {excluded}"

    # Correlation analyses (same RNG seed for both bootstrap/permutation runs;
    # reset so results are independent of order).
    rng_full = np.random.default_rng(SEED)
    full = analyze_pair(x, y, rng_full)
    rng_no = np.random.default_rng(SEED)
    mask = ~influential
    no_out = analyze_pair(x[mask], y[mask], rng_no)

    # Sensitivity: leave-one-out range excluding the influential point
    loo_r = np.asarray(diag["loo"]["r_per_index"])
    loo_other = np.delete(loo_r, excluded)
    sensitivity = {
        "excluded_indices_1based": [i + 1 for i in excluded],
        "excluded_rows": [
            {"index": i + 1, "x": float(x[i]), "y": float(y[i])} for i in excluded
        ],
        "loo_r_without_outlier": float(loo_r[excluded[0]]),
        "loo_r_range_when_dropping_other": [
            float(loo_other.min()),
            float(loo_other.max()),
        ],
        "detectable_r_n30_alpha05_power80": float(
            np.tanh(
                (stats.norm.ppf(0.975) + stats.norm.ppf(0.80))
                / np.sqrt(30 - 3)
            )
        ),
        "critical_r_n30_alpha05": float(
            np.tanh(stats.norm.ppf(0.975) / np.sqrt(30 - 3))
        ),
    }

    results = {
        "meta": {
            "data_path": str(DATA_PATH),
            "n_rows": int(n),
            "n_complete": int(np.sum(~np.isnan(x) & ~np.isnan(y))),
            "missing": {"x": int(np.isnan(x).sum()), "y": int(np.isnan(y).sum())},
            "seed": SEED,
            "n_bootstrap": N_BOOT,
            "n_permutation": N_PERM,
            "alpha": ALPHA,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": __import__("scipy").__version__,
            "matplotlib": matplotlib.__version__,
        },
        "descriptives_full": {
            "x": describe(x),
            "y": describe(y),
        },
        "diagnostics": diag,
        "sensitivity": sensitivity,
        "full": full,
        "excluding_outlier": no_out,
        "influential_flag": influential.tolist(),
    }

    with open(OUTDIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    make_figure1(x, y, excluded[0], full, no_out)
    make_figure2(x, y, diag, excluded[0])

    # Compact console summary
    print(f"Data: {DATA_PATH} | n = {n} | missing = 0")
    print(
        "Flagged high-leverage observation(s): "
        + ", ".join(f"row {i + 1} (x={x[i]}, y={y[i]})" for i in excluded)
    )
    print(
        f"  leverage h = {h[excluded[0]]:.4f} (cutoff 2p/n = {th['leverage_2p_over_n']:.4f}); "
        f"Cook's D = {cooks[excluded[0]]:.2f} (cutoff 4/n = {th['cooks_d_4_over_n']:.4f})"
    )
    for label, res in [("FULL (n=31)", full), ("EXCLUDING obs 31 (n=30)", no_out)]:
        p = res["pearson"]
        print(
            f"{label}: Pearson r = {p['r']:.3f}, 95% CI [{p['ci_low']:.3f}, {p['ci_high']:.3f}], "
            f"t({p['df']}) = {p['t']:.2f}, p = {p['p']:.4g}, R2 = {p['r2']:.3f}; "
            f"Spearman rho = {res['spearman']['rho']:.3f} (p = {res['spearman']['p']:.3f}); "
            f"Kendall tau = {res['kendall']['tau']:.3f} (p = {res['kendall']['p']:.3f}); "
            f"Theil-Sen slope = {res['theil_sen']['slope']:.3f} "
            f"[{res['theil_sen']['ci_low']:.3f}, {res['theil_sen']['ci_high']:.3f}]"
        )
    print("Saved results.json, figure1.{png,pdf,svg}, figure2.{png,pdf,svg}")


if __name__ == "__main__":
    main()
