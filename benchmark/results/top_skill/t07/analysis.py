#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task t07: Comparison of three independent groups (A/B/C) on a continuous outcome
with unequal variances.

Primary analysis (prespecified given the design and variance diagnostic):
  - Welch's one-way ANOVA (does not assume equal variances)
  - Games-Howell all-pairs post hoc comparisons (heteroscedastic, studentized-range)
  - Effect sizes: classical eta^2 / omega^2 (descriptive variance explained) and
    pairwise Hedges' g with approximate 95% CI
Sensitivity / diagnostics:
  - Shapiro-Wilk, Levene (mean and median), Bartlett, IQR/z outlier screens
  - Classical one-way ANOVA, Kruskal-Wallis, permutation Welch ANOVA
  - Monte-Carlo design sensitivity for the observed n and SDs

Outputs (written next to this script):
  - figure1.png / figure1.pdf       main two-panel publication figure
  - figure2_assumptions.png / .pdf assumption diagnostic figure
  - results_summary.json           machine-readable key results

Dependencies: numpy, scipy, pandas, matplotlib (no statsmodels/pingouin needed).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

SEED = 20261216
DEFAULT_DATA = (
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t07_three_group_unequal_var\data.csv"
)

# Okabe-Ito colour-blind-safe palette on white + redundant marker shapes
GROUP_ORDER = ["A", "B", "C"]
COLORS = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}
MARKERS = {"A": "o", "B": "s", "C": "^"}


# ----------------------------------------------------------------------------
# Core statistics
# ----------------------------------------------------------------------------
def descriptive_stats(arr: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for g in GROUP_ORDER:
        x = arr[g]
        n = len(x)
        m = x.mean()
        sd = x.std(ddof=1)
        se = sd / math.sqrt(n)
        tcrit = stats.t.ppf(0.975, n - 1)
        q1, q3 = np.percentile(x, [25, 75])
        rows.append(
            {
                "group": g,
                "n": n,
                "mean": m,
                "sd": sd,
                "se": se,
                "ci_low": m - tcrit * se,
                "ci_high": m + tcrit * se,
                "median": float(np.median(x)),
                "q1": float(q1),
                "q3": float(q3),
                "min": float(x.min()),
                "max": float(x.max()),
                "skew": float(stats.skew(x, bias=False)),
                "kurtosis": float(stats.kurtosis(x, bias=False)),
            }
        )
    return pd.DataFrame(rows)


def assumption_checks(arr: dict[str, np.ndarray]) -> dict:
    out = {"shapiro": {}, "outliers_iqr": {}, "outliers_z3": {}}
    for g in GROUP_ORDER:
        x = arr[g]
        w, p = stats.shapiro(x)
        out["shapiro"][g] = {"W": float(w), "p": float(p)}
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        mask_iqr = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
        z = (x - x.mean()) / x.std(ddof=1)
        out["outliers_iqr"][g] = [float(v) for v in x[mask_iqr]]
        out["outliers_z3"][g] = [float(v) for v in x[np.abs(z) > 3]]

    groups = [arr[g] for g in GROUP_ORDER]
    lev_mean = stats.levene(*groups, center="mean")
    lev_med = stats.levene(*groups, center="median")
    bart = stats.bartlett(*groups)
    out["levene_mean"] = {
        "F": float(lev_mean.statistic),
        "df1": len(GROUP_ORDER) - 1,
        "df2": len(np.concatenate(groups)) - len(GROUP_ORDER),
        "p": float(lev_mean.pvalue),
    }
    out["levene_median"] = {
        "F": float(lev_med.statistic),
        "df1": len(GROUP_ORDER) - 1,
        "df2": len(np.concatenate(groups)) - len(GROUP_ORDER),
        "p": float(lev_med.pvalue),
    }
    out["bartlett"] = {
        "chi2": float(bart.statistic),
        "df": len(GROUP_ORDER) - 1,
        "p": float(bart.pvalue),
    }
    var = np.array([arr[g].var(ddof=1) for g in GROUP_ORDER])
    out["variance_ratio_max_min"] = float(var.max() / var.min())
    out["variances"] = {g: float(arr[g].var(ddof=1)) for g in GROUP_ORDER}
    return out


def classical_anova(arr: dict[str, np.ndarray]) -> dict:
    groups = [arr[g] for g in GROUP_ORDER]
    res = stats.f_oneway(*groups)
    n = np.array([len(x) for x in groups], dtype=float)
    m = np.array([x.mean() for x in groups])
    v = np.array([x.var(ddof=1) for x in groups])
    k = len(groups)
    N = n.sum()
    grand = np.concatenate(groups).mean()
    ss_between = float(np.sum(n * (m - grand) ** 2))
    ss_within = float(np.sum((n - 1) * v))
    ss_total = ss_between + ss_within
    ms_within = ss_within / (N - k)
    eta2 = ss_between / ss_total
    omega2 = (ss_between - (k - 1) * ms_within) / (ss_total + ms_within)
    return {
        "F": float(res.statistic),
        "df1": int(k - 1),
        "df2": int(N - k),
        "p": float(res.pvalue),
        "ss_between": ss_between,
        "ss_within": ss_within,
        "ss_total": ss_total,
        "eta2": float(eta2),
        "omega2": float(omega2),
        "grand_mean": float(grand),
    }


def welch_anova(arr: dict[str, np.ndarray]) -> dict:
    """Welch's one-way ANOVA (heteroscedastic)."""
    n = np.array([len(arr[g]) for g in GROUP_ORDER], dtype=float)
    m = np.array([arr[g].mean() for g in GROUP_ORDER])
    v = np.array([arr[g].var(ddof=1) for g in GROUP_ORDER])
    k = len(GROUP_ORDER)
    w = n / v
    W = w.sum()
    grand_w = (w * m).sum() / W
    A = (w * (m - grand_w) ** 2).sum() / (k - 1)
    tmp = ((1.0 - w / W) ** 2 / (n - 1.0)).sum()
    B = 1.0 + 2.0 * (k - 2.0) / (k**2 - 1.0) * tmp
    F = A / B
    df1 = k - 1
    df2 = (k**2 - 1.0) / (3.0 * tmp)
    p = stats.f.sf(F, df1, df2)
    return {
        "F": float(F),
        "df1": int(df1),
        "df2": float(df2),
        "p": float(p),
        "weights": {g: float(w[i]) for i, g in enumerate(GROUP_ORDER)},
        "weighted_grand_mean": float(grand_w),
        "A": float(A),
        "B": float(B),
    }


def games_howell(arr: dict[str, np.ndarray]) -> list[dict]:
    """All-pairs Games-Howell tests + Hedges' g with approximate 95% CI."""
    k = len(GROUP_ORDER)
    n = {g: len(arr[g]) for g in GROUP_ORDER}
    m = {g: arr[g].mean() for g in GROUP_ORDER}
    v = {g: arr[g].var(ddof=1) for g in GROUP_ORDER}
    zcrit = stats.norm.ppf(0.975)
    rows = []
    for g1, g2 in itertools.combinations(GROUP_ORDER, 2):
        diff = m[g1] - m[g2]
        se = math.sqrt(v[g1] / n[g1] + v[g2] / n[g2])
        t_stat = diff / se
        df_welch = (v[g1] / n[g1] + v[g2] / n[g2]) ** 2 / (
            (v[g1] / n[g1]) ** 2 / (n[g1] - 1) + (v[g2] / n[g2]) ** 2 / (n[g2] - 1)
        )
        q_stat = abs(diff) / math.sqrt(0.5 * (v[g1] / n[g1] + v[g2] / n[g2]))
        p_gh = stats.studentized_range.sf(q_stat, k, df_welch)
        p_welch_unadj = 2.0 * stats.t.sf(abs(t_stat), df_welch)
        tcrit = stats.t.ppf(0.975, df_welch)
        df_pool = n[g1] + n[g2] - 2
        sp = math.sqrt(((n[g1] - 1) * v[g1] + (n[g2] - 1) * v[g2]) / df_pool)
        d = diff / sp
        J = 1.0 - 3.0 / (4.0 * df_pool - 1.0)
        g_hedges = d * J
        se_g = math.sqrt((n[g1] + n[g2]) / (n[g1] * n[g2]) + g_hedges**2 / (2.0 * (n[g1] + n[g2])))
        rows.append(
            {
                "comparison": f"{g1} vs {g2}",
                "g1": g1,
                "g2": g2,
                "mean_diff": float(diff),
                "se": float(se),
                "ci_low": float(diff - tcrit * se),
                "ci_high": float(diff + tcrit * se),
                "t": float(t_stat),
                "df": float(df_welch),
                "q": float(q_stat),
                "p_games_howell": float(p_gh),
                "p_welch_unadjusted": float(p_welch_unadj),
                "cohen_d_pooled": float(d),
                "hedges_g": float(g_hedges),
                "hedges_g_ci_low": float(g_hedges - zcrit * se_g),
                "hedges_g_ci_high": float(g_hedges + zcrit * se_g),
            }
        )
    return rows


def kruskal_wallis(arr: dict[str, np.ndarray]) -> dict:
    groups = [arr[g] for g in GROUP_ORDER]
    res = stats.kruskal(*groups)
    N = sum(len(x) for x in groups)
    eps2 = res.statistic / (N - 1.0)
    return {
        "H": float(res.statistic),
        "df": len(groups) - 1,
        "p": float(res.pvalue),
        "epsilon2": float(eps2),
    }


def permutation_welch_anova(arr: dict[str, np.ndarray], n_perm: int = 20000, seed: int = SEED) -> dict:
    """Permutation p-value for Welch's F (group labels permuted)."""
    rng = np.random.default_rng(seed)
    y = np.concatenate([arr[g] for g in GROUP_ORDER])
    labels = np.concatenate([[g] * len(arr[g]) for g in GROUP_ORDER])
    k = len(GROUP_ORDER)

    def welch_f(vals: np.ndarray, labs: np.ndarray) -> float:
        n = np.array([np.sum(labs == g) for g in GROUP_ORDER], dtype=float)
        m = np.array([vals[labs == g].mean() for g in GROUP_ORDER])
        v = np.array([vals[labs == g].var(ddof=1) for g in GROUP_ORDER])
        w = n / v
        W = w.sum()
        gm = (w * m).sum() / W
        A = (w * (m - gm) ** 2).sum() / (k - 1)
        tmp = ((1.0 - w / W) ** 2 / (n - 1.0)).sum()
        return float(A / (1.0 + 2.0 * (k - 2.0) / (k**2 - 1.0) * tmp))

    f_obs = welch_f(y, labels)
    count = 0
    for _ in range(n_perm):
        count += welch_f(y, rng.permutation(labels)) >= f_obs
    return {
        "F_observed": f_obs,
        "n_permutations": n_perm,
        "seed": seed,
        "p_permutation": float((count + 1) / (n_perm + 1)),
    }


def design_sensitivity(arr: dict[str, np.ndarray], seed: int = SEED, nsim: int = 10000) -> dict:
    """Monte-Carlo design sensitivity for Welch ANOVA.

    Scenario mirrors the observed data: groups A vs (B = C), observed n and SDs,
    normal data, alpha = .05 two-sided. Find the smallest constant mean offset
    delta (in response units) of B and C from A that yields ~80% power.
    This is a design-sensitivity calculation, not observed/post-hoc power.
    """
    ns = np.array([len(arr[g]) for g in GROUP_ORDER], dtype=float)
    sds = np.array([arr[g].std(ddof=1) for g in GROUP_ORDER])
    k = len(GROUP_ORDER)

    def power(delta: float, it: int) -> float:
        rng = np.random.default_rng(seed + 1000 + it)
        y = np.column_stack(
            [
                rng.normal(0.0, sds[0], (nsim, int(ns[0]))),
                rng.normal(delta, sds[1], (nsim, int(ns[1]))),
                rng.normal(delta, sds[2], (nsim, int(ns[2]))),
            ]
        )
        # group slices
        idx = np.cumsum([0] + [int(x) for x in ns])
        means = np.column_stack([y[:, idx[i] : idx[i + 1]].mean(axis=1) for i in range(k)])
        vars_ = np.column_stack([y[:, idx[i] : idx[i + 1]].var(axis=1, ddof=1) for i in range(k)])
        w = ns / vars_
        W = w.sum(axis=1)
        gm = (w * means).sum(axis=1) / W
        A = (w * (means - gm[:, None]) ** 2).sum(axis=1) / (k - 1)
        tmp = ((1.0 - w / W[:, None]) ** 2 / (ns - 1.0)).sum(axis=1)
        F = A / (1.0 + 2.0 * (k - 2.0) / (k**2 - 1.0) * tmp)
        df2 = (k**2 - 1.0) / (3.0 * tmp)
        p = stats.f.sf(F, k - 1, df2)
        return float((p < 0.05).mean())

    lo, hi = 0.0, 15.0
    # coarse monotone bisection on delta (80% power target)
    it = 0
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        pw = power(mid, it)
        it += 1
        if pw < 0.80:
            lo = mid
        else:
            hi = mid
    delta80 = 0.5 * (lo + hi)
    return {
        "nsim": nsim,
        "seed": seed,
        "scenario": "A mean = 0; B and C means = delta; observed n and SDs; normal data; alpha .05",
        "delta_80pct_power": float(delta80),
        "power_at_delta": float(power(delta80, it)),
    }


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.unicode_minus": True,
        }
    )


def make_figure1(arr, desc, pairwise, outdir: Path) -> None:
    apply_style()
    rng = np.random.default_rng(SEED)

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.1, 3.05),
        gridspec_kw={"width_ratios": [1.12, 1.0]},
        layout="constrained",
    )

    # ---- Panel A: raw observations + mean (95% CI) ----
    for i, g in enumerate(GROUP_ORDER):
        x = arr[g]
        pos = i + 1
        jitter = rng.uniform(-0.13, 0.13, size=len(x))
        ax1.scatter(
            pos + jitter,
            x,
            s=16,
            marker=MARKERS[g],
            facecolor=COLORS[g],
            edgecolor="white",
            linewidth=0.35,
            alpha=0.9,
            zorder=3,
        )
        row = desc.loc[desc["group"] == g].iloc[0]
        ax1.errorbar(
            pos,
            row["mean"],
            yerr=[[row["mean"] - row["ci_low"]], [row["ci_high"] - row["mean"]]],
            fmt="D",
            color="black",
            ecolor="black",
            markersize=5.0,
            elinewidth=1.25,
            capsize=4.0,
            capthick=1.1,
            zorder=5,
        )

    ax1.set_xticks([1, 2, 3])
    ax1.set_xticklabels([f"{g}\n(n = {len(arr[g])})" for g in GROUP_ORDER])
    ax1.set_xlim(0.45, 3.55)
    ax1.set_ylim(42, 82)
    ax1.set_ylabel("Response")
    ax1.yaxis.set_major_locator(MultipleLocator(10))
    ax1.yaxis.set_minor_locator(MultipleLocator(5))
    ax1.grid(axis="y", which="major", color="#DDDDDD", linewidth=0.5, linestyle="-", zorder=0)
    ax1.set_title("A", loc="left", fontweight="bold", fontsize=10, pad=4)
    handle_mean = Line2D(
        [0], [0], marker="D", color="black", linestyle="none", markersize=5.0, label="Mean (95% CI)"
    )
    ax1.legend(handles=[handle_mean], loc="upper left", frameon=False, handletextpad=0.5, borderaxespad=0.2)

    # ---- Panel B: pairwise mean differences with 95% CI ----
    order = [("A vs B", 2), ("A vs C", 1), ("B vs C", 0)]
    pmap = {row["comparison"]: row for row in pairwise}
    for label, y in order:
        row = pmap[label]
        g1, g2 = row["g1"], row["g2"]
        ax2.errorbar(
            row["mean_diff"],
            y,
            xerr=[[row["mean_diff"] - row["ci_low"]], [row["ci_high"] - row["mean_diff"]]],
            fmt="o",
            color="#222222",
            ecolor="#222222",
            markersize=5.0,
            elinewidth=1.25,
            capsize=4.0,
            capthick=1.1,
            zorder=4,
        )
        ax2.text(
            row["mean_diff"],
            y + 0.27,
            f"p = {row['p_games_howell']:.4f}" if row["p_games_howell"] >= 0.001 else f"p = {row['p_games_howell']:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax2.axvline(0, color="#777777", linestyle="--", linewidth=0.8, zorder=1)
    ax2.set_yticks([2, 1, 0])
    ax2.set_yticklabels([f"{g1} \u2212 {g2}" for g1, g2 in [("A", "B"), ("A", "C"), ("B", "C")]])
    ax2.set_ylim(-0.65, 2.75)
    ax2.set_xlim(-15.5, 10.0)
    ax2.xaxis.set_major_locator(MultipleLocator(5))
    ax2.set_xlabel("Mean difference (first \u2212 second), 95% CI")
    ax2.grid(axis="x", color="#DDDDDD", linewidth=0.5, linestyle="-", zorder=0)
    ax2.set_title("B", loc="left", fontweight="bold", fontsize=10, pad=4)

    fig.savefig(outdir / "figure1.png", dpi=600)
    fig.savefig(outdir / "figure1.pdf")
    plt.close(fig)


def make_figure2(arr, checks, outdir: Path) -> None:
    """Supplementary assumption diagnostics: Q-Q plots and residuals by group."""
    apply_style()
    rng = np.random.default_rng(SEED + 1)
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.15), layout="constrained")

    # Q-Q plots (A, B, C)
    for ax, letter, g in zip(axes[:3], ["A", "B", "C"], GROUP_ORDER):
        x = np.sort(arr[g])
        n = len(x)
        # Blom plotting positions
        probs = (np.arange(1, n + 1) - 0.375) / (n + 0.25)
        theo = stats.norm.ppf(probs)
        ax.scatter(theo, x, s=14, marker=MARKERS[g], facecolor=COLORS[g], edgecolor="white", linewidth=0.35, zorder=3)
        # reference line through first and third quartiles
        q25, q75 = np.percentile(x, [25, 75])
        t25, t75 = stats.norm.ppf([0.25, 0.75])
        slope = (q75 - q25) / (t75 - t25)
        intercept = q25 - slope * t25
        xx = np.linspace(theo.min() - 0.3, theo.max() + 0.3, 50)
        ax.plot(xx, intercept + slope * xx, color="#666666", linewidth=0.8, zorder=2)
        w = checks["shapiro"][g]["W"]
        p = checks["shapiro"][g]["p"]
        ax.set_title(f"{letter}   {g} (n = {n})", fontweight="bold", loc="left", fontsize=9, pad=3)
        ax.set_xlabel("Theoretical quantiles")
        if g == "A":
            ax.set_ylabel("Observed response")
        ax.text(
            0.03,
            0.97,
            f"Shapiro\u2013Wilk\n$W$ = {w:.2f}, $p$ = {p:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.8,
        )
        ax.grid(color="#EEEEEE", linewidth=0.4)

    # Residuals by group (variance heterogeneity)
    ax = axes[3]
    for i, g in enumerate(GROUP_ORDER):
        resid = arr[g] - arr[g].mean()
        jitter = rng.uniform(-0.12, 0.12, size=len(resid))
        ax.scatter(
            i + 1 + jitter,
            resid,
            s=14,
            marker=MARKERS[g],
            facecolor=COLORS[g],
            edgecolor="white",
            linewidth=0.35,
            alpha=0.9,
            zorder=3,
        )
        ax.hlines(0, i + 0.8, i + 1.2, color="#333333", linewidth=0.9, zorder=2)
        sd = arr[g].std(ddof=1)
        ax.text(i + 1, 33, f"SD\n{sd:.2f}", ha="center", va="top", fontsize=6.8, color="#333333")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(GROUP_ORDER)
    ax.set_ylim(-45, 37)
    ax.set_xlim(0.45, 3.55)
    ax.set_ylabel("Residual")
    ax.set_title("D   Residuals", fontweight="bold", loc="left", fontsize=9, pad=3)
    ax.grid(axis="y", color="#EEEEEE", linewidth=0.4)

    fig.savefig(outdir / "figure2_assumptions.png", dpi=600)
    fig.savefig(outdir / "figure2_assumptions.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA, help="Path to data.csv")
    parser.add_argument("--outdir", default=str(Path(__file__).resolve().parent), help="Output directory")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    df["group"] = df["group"].astype(str).str.strip()
    df["response"] = pd.to_numeric(df["response"], errors="raise")
    n_missing = int(df.isna().sum().sum())
    df = df.dropna(subset=["group", "response"]).reset_index(drop=True)

    assert set(df["group"].unique()) == set(GROUP_ORDER), "Unexpected group labels"
    arr = {g: df.loc[df["group"] == g, "response"].to_numpy(dtype=float) for g in GROUP_ORDER}

    desc = descriptive_stats(arr)
    checks = assumption_checks(arr)
    anova = classical_anova(arr)
    welch = welch_anova(arr)
    pairwise = games_howell(arr)
    kw = kruskal_wallis(arr)
    perm = permutation_welch_anova(arr)
    sens = design_sensitivity(arr)

    results = {
        "n_total": int(len(df)),
        "n_missing": n_missing,
        "descriptives": desc.to_dict(orient="records"),
        "assumption_checks": checks,
        "classical_anova": anova,
        "welch_anova": welch,
        "pairwise_games_howell": pairwise,
        "kruskal_wallis": kw,
        "permutation_welch_anova": perm,
        "design_sensitivity": sens,
        "environment": {
            "numpy": np.__version__,
            "scipy": stats.__name__ and __import__("scipy").__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "seed": SEED,
        },
    }

    with open(outdir / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    make_figure1(arr, desc, pairwise, outdir)
    make_figure2(arr, checks, outdir)

    # ---- Console report ----
    print("=" * 72)
    print("t07 | Three-group comparison with unequal variances")
    print("=" * 72)
    print(f"Data: {args.data} | N = {len(df)} | missing = {n_missing}")
    print("\nDescriptives:")
    print(desc.round(3).to_string(index=False))
    print("\nAssumption checks:")
    for g in GROUP_ORDER:
        print(f"  Shapiro-Wilk {g}: W = {checks['shapiro'][g]['W']:.4f}, p = {checks['shapiro'][g]['p']:.4f}")
    print(
        f"  Levene (mean): F({checks['levene_mean']['df1']}, {checks['levene_mean']['df2']}) = "
        f"{checks['levene_mean']['F']:.3f}, p = {checks['levene_mean']['p']:.3e}"
    )
    print(
        f"  Levene (median): F({checks['levene_median']['df1']}, {checks['levene_median']['df2']}) = "
        f"{checks['levene_median']['F']:.3f}, p = {checks['levene_median']['p']:.3e}"
    )
    print(f"  Bartlett: chi2({checks['bartlett']['df']}) = {checks['bartlett']['chi2']:.3f}, p = {checks['bartlett']['p']:.3e}")
    print("  Variance ratio max/min = %.2f" % checks["variance_ratio_max_min"])
    print("  IQR outliers:", checks["outliers_iqr"], "| |z|>3 outliers:", checks["outliers_z3"])
    print("\nPrimary: Welch ANOVA")
    print(
        f"  F({welch['df1']}, {welch['df2']:.2f}) = {welch['F']:.4f}, p = {welch['p']:.4e}"
    )
    print("\nGames-Howell pairwise comparisons:")
    for row in pairwise:
        print(
            f"  {row['comparison']}: diff = {row['mean_diff']:.3f}, 95% CI [{row['ci_low']:.3f}, {row['ci_high']:.3f}], "
            f"t({row['df']:.2f}) = {row['t']:.3f}, q = {row['q']:.3f}, p_GH = {row['p_games_howell']:.5f} "
            f"(unadj p = {row['p_welch_unadjusted']:.5f}), g = {row['hedges_g']:.3f} "
            f"[{row['hedges_g_ci_low']:.3f}, {row['hedges_g_ci_high']:.3f}]"
        )
    print("\nSensitivity:")
    print(
        f"  Classical ANOVA: F({anova['df1']}, {anova['df2']}) = {anova['F']:.3f}, p = {anova['p']:.4f}, "
        f"eta2 = {anova['eta2']:.4f}, omega2 = {anova['omega2']:.4f}"
    )
    print(f"  Kruskal-Wallis: H({kw['df']}) = {kw['H']:.3f}, p = {kw['p']:.4f}, epsilon2 = {kw['epsilon2']:.4f}")
    print(
        f"  Permutation Welch ANOVA ({perm['n_permutations']} perms): p = {perm['p_permutation']:.5f}"
    )
    print(
        f"  Design sensitivity (80% power, observed n/SDs): delta = {sens['delta_80pct_power']:.2f} response units "
        f"(simulated power = {sens['power_at_delta']:.3f})"
    )
    print("\nOutputs written to:", outdir)
    print("  figure1.png, figure1.pdf, figure2_assumptions.png, figure2_assumptions.pdf, results_summary.json")


if __name__ == "__main__":
    main()
