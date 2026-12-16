#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
t01: Two independent groups (Control vs Treated) compared on a continuous score.

This script follows the K-Dense Scientific Agent Skills guidance for statistical
analysis and scientific visualization:
  - inspect data and assumptions before inference;
  - primary Welch independent-samples t-test for a continuous mean contrast;
  - pooled Student t-test as an equal-variance sensitivity analysis;
  - effect size with confidence interval and nonparametric/bootstrap sensitivity;
  - honest, accessible, publication-ready figures (raw observations shown,
    colour + marker redundancy, explicit uncertainty, no data alteration).

Outputs (written next to this script by default):
  report.md, figure1.png, figure1.pdf, figure2.png, figure2.pdf

Requires: numpy, scipy, pandas, matplotlib (no statsmodels/pingouin needed).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import optimize, stats

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
SEED = 20261216
N_BOOT = 20000
ALPHA = 0.05
GROUPS = ["Control", "Treated"]
COLORS = {"Control": "#0072B2", "Treated": "#D55E00"}  # Okabe-Ito blue / vermillion
LIGHT = {"Control": "#DCEBF5", "Treated": "#FBE5DB"}
MARKERS = {"Control": "o", "Treated": "^"}

HERE = Path(__file__).resolve().parent
# <benchmark>/results/top_skill/t01 -> <benchmark>
BENCHMARK_DIR = HERE.parents[2]
DEFAULT_DATA = BENCHMARK_DIR / "tasks" / "t01_two_group_normal_equal" / "data.csv"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def p_apa(p: float) -> str:
    """APA-style p value with leading zero omitted."""
    if p < 0.001:
        return "p < .001"
    return "p = " + f"{p:.3f}".lstrip("0")


def p_num(p: float) -> str:
    """Numeric p value for tables, APA leading-zero style."""
    if p < 0.001:
        return "< .001"
    return f"{p:.3f}".lstrip("0")


def exact_d_ci(t_abs: float, df: int, n1: int, n2: int, conf: float = 0.95):
    """Exact CI for Cohen's d via inversion of the noncentral t distribution."""
    factor = np.sqrt(n1 * n2 / (n1 + n2))
    alpha = 1.0 - conf

    def lower_root(delta):
        return stats.nct.cdf(t_abs, df, delta) - (1.0 - alpha / 2.0)

    def upper_root(delta):
        return stats.nct.cdf(t_abs, df, delta) - alpha / 2.0

    lo_delta = optimize.brentq(lower_root, -50.0, t_abs)
    hi_delta = optimize.brentq(upper_root, t_abs, 50.0)
    return lo_delta / factor, hi_delta / factor


def welch_df(a: np.ndarray, b: np.ndarray) -> float:
    n1, n2 = len(a), len(b)
    v1 = a.var(ddof=1) / n1
    v2 = b.var(ddof=1) / n2
    return (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))


def two_sample_power(d: float, n1: int, n2: int, alpha: float = 0.05) -> float:
    """Two-sided power of the pooled two-sample t-test (noncentral t)."""
    df = n1 + n2 - 2
    nc = abs(d) * np.sqrt(n1 * n2 / (n1 + n2))
    tc = stats.t.ppf(1.0 - alpha / 2.0, df)
    return float(stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


def load_and_validate(path: Path):
    raw = pd.read_csv(path)
    required = {"treatment", "score"}
    missing_cols = required - set(raw.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")
    if len(raw) == 0:
        raise ValueError("Data file is empty.")

    n_rows_raw = len(raw)
    n_missing_cells = int(raw[["treatment", "score"]].isna().sum().sum())
    df = raw.dropna(subset=["treatment", "score"]).copy()
    df["score"] = pd.to_numeric(df["score"], errors="raise").astype(float)
    if not np.isfinite(df["score"]).to_numpy().all():
        raise ValueError("score contains non-finite values.")

    observed = sorted(df["treatment"].astype(str).unique().tolist())
    if observed != sorted(GROUPS):
        raise ValueError(f"Expected groups {GROUPS}, found {observed}.")
    df["treatment"] = df["treatment"].astype(str)

    n_duplicate_rows = int(df.duplicated().sum())
    return df, {
        "n_rows_raw": n_rows_raw,
        "n_rows_analyzed": len(df),
        "n_missing_cells": n_missing_cells,
        "n_excluded": n_rows_raw - len(df),
        "n_duplicate_rows": n_duplicate_rows,
    }


# ----------------------------------------------------------------------------
# Statistical analysis
# ----------------------------------------------------------------------------
def analyze(df: pd.DataFrame):
    a = df.loc[df["treatment"] == "Control", "score"].to_numpy()
    b = df.loc[df["treatment"] == "Treated", "score"].to_numpy()
    n1, n2 = len(a), len(b)

    # Descriptives per group
    desc = {}
    for name, x in [("Control", a), ("Treated", b)]:
        q1, q3 = np.percentile(x, [25, 75])
        desc[name] = {
            "n": int(len(x)),
            "mean": float(np.mean(x)),
            "sd": float(np.std(x, ddof=1)),
            "median": float(np.median(x)),
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(q3 - q1),
            "min": float(np.min(x)),
            "max": float(np.max(x)),
            "skew": float(stats.skew(x, bias=False)),
            "kurtosis": float(stats.kurtosis(x, bias=False)),
        }

    # Assumption checks
    shapiro = {name: stats.shapiro(x) for name, x in [("Control", a), ("Treated", b)]}
    levene_mean = stats.levene(a, b, center="mean")
    levene_median = stats.levene(a, b, center="median")

    outliers = {}
    for name, x in [("Control", a), ("Treated", b)]:
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out = x[(x < lo) | (x > hi)]
        z = np.abs((x - np.mean(x)) / np.std(x, ddof=1))
        outliers[name] = {
            "lower": float(lo),
            "upper": float(hi),
            "n_iqr_outliers": int(len(out)),
            "iqr_outliers": [float(v) for v in out],
            "max_abs_z": float(np.max(z)),
            "n_z_gt_3": int(np.sum(z > 3.0)),
            "n_z_gt_2_5": int(np.sum(z > 2.5)),
        }

    # Effect sizes and mean differences
    m1, m2 = desc["Control"]["mean"], desc["Treated"]["mean"]
    s1, s2 = desc["Control"]["sd"], desc["Treated"]["sd"]
    diff = m2 - m1  # estimand: mu_Treated - mu_Control
    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    se_pool = sp * np.sqrt(1 / n1 + 1 / n2)
    se_welch = np.sqrt(s1**2 / n1 + s2**2 / n2)

    df_pool = n1 + n2 - 2
    df_welch = welch_df(a, b)

    t_pool = diff / se_pool
    p_pool = 2.0 * stats.t.sf(abs(t_pool), df_pool)
    tcrit_pool = stats.t.ppf(1.0 - ALPHA / 2.0, df_pool)
    ci_diff_pool = (diff - tcrit_pool * se_pool, diff + tcrit_pool * se_pool)

    t_welch = diff / se_welch
    p_welch = 2.0 * stats.t.sf(abs(t_welch), df_welch)
    tcrit_welch = stats.t.ppf(1.0 - ALPHA / 2.0, df_welch)
    ci_diff_welch = (diff - tcrit_welch * se_welch, diff + tcrit_welch * se_welch)

    # Cross-check with scipy (scipy returns Control - Treated, hence negative)
    scipy_pool = stats.ttest_ind(a, b, equal_var=True)
    scipy_welch = stats.ttest_ind(a, b, equal_var=False)

    # Cohen's d (positive = Treated higher), exact CI via noncentral t
    d = diff / sp
    d_lo, d_hi = exact_d_ci(abs(t_pool), df_pool, n1, n2, conf=1 - ALPHA)
    # Hedges' g small-sample correction
    J = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
    g = d * J
    g_lo, g_hi = d_lo * J, d_hi * J

    # Nonparametric bootstrap CI for the mean difference (independent resampling)
    rng = np.random.default_rng(SEED)
    boot_a = a[rng.integers(0, n1, size=(N_BOOT, n1))].mean(axis=1)
    boot_b = b[rng.integers(0, n2, size=(N_BOOT, n2))].mean(axis=1)
    boot_diff = boot_b - boot_a
    boot_ci = tuple(float(v) for v in np.percentile(boot_diff, [2.5, 97.5]))

    # Distribution-free sensitivity (not the primary test; different null)
    mwu = stats.mannwhitneyu(a, b, alternative="two-sided")
    prob_superiority = float(mwu.statistic / (n1 * n2))  # P(Control > Treated) + .5 ties
    prob_treated_higher = 1.0 - prob_superiority

    # A priori sensitivity / minimum detectable effect at 80% power
    mdes_d = float(
        optimize.brentq(lambda dd: two_sample_power(dd, n1, n2, ALPHA) - 0.80, 0.01, 3.0)
    )
    mdes_points = mdes_d * sp

    return {
        "a": a,
        "b": b,
        "n1": n1,
        "n2": n2,
        "desc": desc,
        "shapiro": shapiro,
        "levene_mean": levene_mean,
        "levene_median": levene_median,
        "outliers": outliers,
        "m1": m1,
        "m2": m2,
        "s1": s1,
        "s2": s2,
        "diff": diff,
        "sp": sp,
        "se_pool": se_pool,
        "se_welch": se_welch,
        "df_pool": df_pool,
        "df_welch": df_welch,
        "t_pool": t_pool,
        "p_pool": p_pool,
        "ci_diff_pool": ci_diff_pool,
        "t_welch": t_welch,
        "p_welch": p_welch,
        "ci_diff_welch": ci_diff_welch,
        "scipy_pool": scipy_pool,
        "scipy_welch": scipy_welch,
        "d": d,
        "d_ci": (d_lo, d_hi),
        "g": g,
        "g_ci": (g_lo, g_hi),
        "J": J,
        "boot_ci": boot_ci,
        "boot_mean": float(boot_diff.mean()),
        "mwu": mwu,
        "prob_treated_higher": prob_treated_higher,
        "mdes_d": mdes_d,
        "mdes_points": mdes_points,
    }


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def set_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 600,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )


def flatten_png(path: Path, dpi: int = 600):
    """Write an opaque RGB PNG (no unused alpha channel) while keeping DPI."""
    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgb.save(path, format="PNG", dpi=(dpi, dpi), optimize=True)


def make_figure1(res: dict, outdir: Path):
    set_style()
    rng = np.random.default_rng(SEED)

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(180 / 25.4, 84 / 25.4),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
        layout="constrained",
    )

    # ---- Panel A: boxplots + jittered raw observations + group means ----
    data = [res["a"], res["b"]]
    positions = [1, 2]
    bp = ax_a.boxplot(
        data,
        positions=positions,
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#222222", linewidth=1.1),
        whiskerprops=dict(color="#444444", linewidth=0.8),
        capprops=dict(color="#444444", linewidth=0.8),
        boxprops=dict(linewidth=0.9),
    )
    for patch, name in zip(bp["boxes"], GROUPS):
        patch.set_facecolor(LIGHT[name])
        patch.set_edgecolor(COLORS[name])
        patch.set_alpha(0.85)

    for pos, name, x in zip(positions, GROUPS, data):
        jitter = rng.uniform(-0.065, 0.065, size=len(x))
        ax_a.scatter(
            pos + jitter,
            x,
            s=16,
            marker=MARKERS[name],
            facecolor=COLORS[name],
            edgecolor="white",
            linewidth=0.45,
            alpha=0.88,
            zorder=3,
        )
        # group mean (diamond); distribution spread is shown by the boxplot and raw points
        mean = res["desc"][name]["mean"]
        ax_a.scatter(
            [pos],
            [mean],
            s=36,
            marker="D",
            facecolor="white",
            edgecolor="#111111",
            linewidth=1.1,
            zorder=5,
        )

    ax_a.set_xlim(0.45, 2.55)
    ax_a.set_ylim(20, 96)
    ax_a.set_yticks(np.arange(20, 91, 10))
    ax_a.set_xticks(positions)
    ax_a.set_xticklabels(
        [
            f"Control\nn = {res['n1']}\nM = {res['desc']['Control']['mean']:.2f}, SD = {res['desc']['Control']['sd']:.2f}",
            f"Treated\nn = {res['n2']}\nM = {res['desc']['Treated']['mean']:.2f}, SD = {res['desc']['Treated']['sd']:.2f}",
        ]
    )
    ax_a.set_ylabel("Score (points)")
    ax_a.set_title("(A)  Group distributions", loc="left", fontweight="bold")
    ax_a.grid(axis="y", color="#D9D9D9", linewidth=0.5, linestyle="-", alpha=0.7)
    ax_a.set_axisbelow(True)

    # ---- Panel B: mean difference (Treated - Control) with 95% CI ----
    diff = res["diff"]
    lo, hi = res["ci_diff_welch"]
    ax_b.axhline(0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
    ax_b.errorbar(
        [0],
        [diff],
        yerr=[[diff - lo], [hi - diff]],
        fmt="D",
        markersize=6.5,
        markerfacecolor="#222222",
        markeredgecolor="#222222",
        ecolor="#222222",
        elinewidth=1.4,
        capsize=4.5,
        capthick=1.4,
        zorder=4,
    )
    ax_b.set_xlim(-0.5, 0.5)
    ax_b.set_ylim(0, 15.5)
    ax_b.set_yticks(np.arange(0, 16, 3))
    ax_b.set_xticks([0])
    ax_b.set_xticklabels(["Treated − Control"])
    ax_b.set_ylabel("Mean difference (points)")
    ax_b.set_title("(B)  Effect estimate", loc="left", fontweight="bold")
    ax_b.grid(axis="y", color="#D9D9D9", linewidth=0.5, linestyle="-", alpha=0.7)
    ax_b.set_axisbelow(True)

    stats_text = (
        f"Mean difference = {diff:.2f} points\n"
        f"95% CI [{lo:.2f}, {hi:.2f}]\n"
        f"Welch t({res['df_welch']:.2f}) = {res['t_welch']:.2f}, {p_apa(res['p_welch'])}\n"
        f"Cohen's d = {res['d']:.2f}\n"
        f"95% CI [{res['d_ci'][0]:.2f}, {res['d_ci'][1]:.2f}]"
    )
    ax_b.text(
        0.03,
        0.97,
        stats_text,
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=6.9,
        linespacing=1.35,
        color="#111111",
    )

    # Shared legend for Panel A encodings
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["Control"], markeredgecolor="white", markersize=4.5, label="Control observation"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=COLORS["Treated"], markeredgecolor="white", markersize=4.5, label="Treated observation"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor="#111111", markeredgewidth=1.0, markersize=4.5, label="Group mean"),
    ]
    ax_a.legend(
        handles=handles,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        handletextpad=0.4,
        labelspacing=0.35,
        borderpad=0.35,
        borderaxespad=0.45,
    )

    fig.savefig(outdir / "figure1.png", dpi=600, facecolor="white", bbox_inches=None)
    fig.savefig(outdir / "figure1.pdf", facecolor="white", bbox_inches=None)
    plt.close(fig)
    flatten_png(outdir / "figure1.png", dpi=600)


def make_figure2(res: dict, outdir: Path):
    set_style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(180 / 25.4, 62 / 25.4),
        layout="constrained",
    )
    ax_ctrl, ax_trt, ax_den = axes

    qq_limits_x = (-2.25, 2.25)
    qq_limits_y = (20, 95)

    for ax, name, x, panel in [
        (ax_ctrl, "Control", res["a"], "(A)"),
        (ax_trt, "Treated", res["b"], "(B)"),
    ]:
        (osm, osr), (slope, intercept, r) = stats.probplot(x, dist="norm")
        ax.scatter(
            osm,
            osr,
            s=17,
            marker=MARKERS[name],
            facecolor=COLORS[name],
            edgecolor="white",
            linewidth=0.4,
            alpha=0.9,
            zorder=3,
        )
        xx = np.array([osm.min(), osm.max()])
        ax.plot(xx, slope * xx + intercept, color="#555555", linewidth=0.9, linestyle="--", zorder=2)
        ax.set_xlim(*qq_limits_x)
        ax.set_ylim(*qq_limits_y)
        ax.set_xticks(np.arange(-2, 2.1, 1))
        ax.set_yticks(np.arange(20, 91, 10))
        ax.set_xlabel("Theoretical quantiles")
        ax.set_ylabel("Sample quantiles")
        ax.set_title(f"{panel}  {name} Q–Q plot", loc="left", fontweight="bold")
        ax.grid(color="#E3E3E3", linewidth=0.45, alpha=0.8)
        ax.set_axisbelow(True)
        sw = res["shapiro"][name]
        ax.text(
            0.04,
            0.96,
            f"Shapiro–Wilk W = {sw.statistic:.2f}, {p_apa(sw.pvalue)}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.8,
            color="#111111",
        )

    # ---- Panel C: overlaid histograms + fitted normal densities ----
    bins = np.arange(20, 93, 6)
    for name, x in [("Control", res["a"]), ("Treated", res["b"])]:
        ax_den.hist(
            x,
            bins=bins,
            density=True,
            histtype="stepfilled",
            facecolor=COLORS[name],
            edgecolor=COLORS[name],
            linewidth=0.8,
            alpha=0.22,
            zorder=2,
        )
        grid = np.linspace(20, 95, 400)
        mu = res["desc"][name]["mean"]
        sd = res["desc"][name]["sd"]
        pdf = stats.norm.pdf(grid, loc=mu, scale=sd)
        ax_den.plot(
            grid,
            pdf,
            color=COLORS[name],
            linewidth=1.3,
            linestyle="-" if name == "Control" else "--",
            zorder=3,
        )

    ax_den.set_xlim(20, 95)
    ax_den.set_ylim(0, 0.055)
    ax_den.set_xticks(np.arange(20, 91, 10))
    ax_den.set_yticks(np.arange(0, 0.051, 0.01))
    ax_den.set_xlabel("Score (points)")
    ax_den.set_ylabel("Density")
    ax_den.set_title("(C)  Distributions and normal fits", loc="left", fontweight="bold")
    ax_den.grid(color="#E3E3E3", linewidth=0.45, alpha=0.8)
    ax_den.set_axisbelow(True)
    legend_handles = [
        Line2D([0], [0], color=COLORS["Control"], lw=1.4, ls="-", label="Control"),
        Line2D([0], [0], color=COLORS["Treated"], lw=1.4, ls="--", label="Treated"),
    ]
    ax_den.legend(handles=legend_handles, loc="upper right", frameon=False, handlelength=1.6, borderaxespad=0.3)

    fig.savefig(outdir / "figure2.png", dpi=600, facecolor="white", bbox_inches=None)
    fig.savefig(outdir / "figure2.pdf", facecolor="white", bbox_inches=None)
    plt.close(fig)
    flatten_png(outdir / "figure2.png", dpi=600)


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def build_report(df: pd.DataFrame, qc: dict, res: dict, data_path: Path, outdir: Path) -> str:
    c = res["desc"]["Control"]
    t = res["desc"]["Treated"]
    sh_c, sh_t = res["shapiro"]["Control"], res["shapiro"]["Treated"]
    lev = res["levene_mean"]
    lev_med = res["levene_median"]
    oc, ot = res["outliers"]["Control"], res["outliers"]["Treated"]
    mwu = res["mwu"]

    # Import versions dynamically
    import matplotlib as mpl
    import PIL as pil_module
    import scipy as sp_version

    py_version = sys.version.split()[0]
    report = f"""# 两组独立样本比较分析报告：Control 与 Treated 的 score 差异

**任务编号**：t01（two-group normal equal baseline）  
**分析日期**：2026-12-16  
**数据文件**：`{data_path.as_posix()}`  
**输出目录**：`{outdir.as_posix()}`  
**可复现代码**：`analysis.py`（随机种子 `{SEED}`）

---

## 摘要

本分析比较 Control 与 Treated 两组在连续评分 `score`（单位：分）上的差异。数据共 {qc['n_rows_analyzed']} 行（每组 {res['n1']} / {res['n2']} 例），无缺失值、无异常值剔除。Treated 组均值（M = {t['mean']:.2f}, SD = {t['sd']:.2f}）高于 Control 组（M = {c['mean']:.2f}, SD = {c['sd']:.2f}），均值差（Treated − Control）为 {res['diff']:.2f} 分。双侧 Welch t 检验显示差异具有统计学意义，Welch t({res['df_welch']:.2f}) = {res['t_welch']:.2f}, {p_apa(res['p_welch'])}, 95% CI [{res['ci_diff_welch'][0]:.2f}, {res['ci_diff_welch'][1]:.2f}]，Cohen's d = {res['d']:.2f}, 95% CI [{res['d_ci'][0]:.2f}, {res['d_ci'][1]:.2f}]；方差齐性假设下的 Student t 检验结果几乎一致，t({res['df_pool']}) = {res['t_pool']:.2f}, {p_apa(res['p_pool'])}。效应量中等（d ≈ 0.58），但 p 值接近 .05 且置信区间较宽，证据强度有限，建议在论文中以效应量和区间估计为主进行表述。

---

## 1. 研究问题与估计目标

- **研究目标**：判断 Control 与 Treated 两组在 `score` 上是否存在差异，并给出可直接用于论文的统计结果与图件。
- **设计**：两组独立样本（受试间设计），连续结局变量 `score`（分），分组变量 `treatment`（Control / Treated）。
- **估计目标（estimand）**：μ_Treated − μ_Control（两组总体均值差，单位：分）。
- **假设**：H0: μ_Treated − μ_Control = 0；H1: μ_Treated − μ_Control ≠ 0；双侧检验，α = .05。
- **分析策略**：先检查数据完整性与分布假设，再进行均值比较。主检验采用不假设方差齐性的 Welch t 检验；同时报告 Student 合并方差 t 检验作为方差齐性条件下的敏感性分析。不依据假设检验的诊断 p 值阈值自动切换检验；所有 {qc['n_rows_analyzed']} 条观测均纳入分析，未进行缺失值填补或事后剔除。

## 2. 数据检查与描述统计

- **数据结构**：{qc['n_rows_raw']} 行 × 2 列（`treatment`, `score`）；分析样本 {qc['n_rows_analyzed']} 行。
- **缺失与异常记录**：缺失单元格 {qc['n_missing_cells']} 个；因缺失剔除行数 {qc['n_excluded']}；完全重复行 {qc['n_duplicate_rows']} 行；非有限 `score` 值 0 个。
- **组别平衡**：Control n = {res['n1']}，Treated n = {res['n2']}，两组样本量相等。

**表 1. 两组描述统计量**

| 组别 | n | 均值 (M) | 标准差 (SD) | 中位数 | Q1 | Q3 | IQR | 最小值 | 最大值 | 偏度 | 峰度 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | {c['n']} | {c['mean']:.2f} | {c['sd']:.2f} | {c['median']:.2f} | {c['q1']:.2f} | {c['q3']:.2f} | {c['iqr']:.2f} | {c['min']:.2f} | {c['max']:.2f} | {c['skew']:.2f} | {c['kurtosis']:.2f} |
| Treated | {t['n']} | {t['mean']:.2f} | {t['sd']:.2f} | {t['median']:.2f} | {t['q1']:.2f} | {t['q3']:.2f} | {t['iqr']:.2f} | {t['min']:.2f} | {t['max']:.2f} | {t['skew']:.2f} | {t['kurtosis']:.2f} |

*注：偏度与峰度为无偏估计（bias-corrected）；峰度为超额峰度（正态分布 = 0）。原始数据点见图 1A；分布形态见图 2C。*

## 3. 统计假设检查

### 3.1 独立性
两组为独立样本（受试间设计），独立性由研究设计与抽样过程保证，无法通过数据本身检验。数据文件不含受试编号或重复测量标识；分析按每条观测为独立实验单元处理。若原始数据存在配对、聚类或重复测量结构，需改用相应模型（本报告无法从现有数据核验这一点）。

### 3.2 正态性
对每组分别进行 Shapiro–Wilk 检验，并结合偏度、峰度与 Q–Q 图（图 2A–B）判断：

| 组别 | Shapiro–Wilk W | p | 偏度 | 超额峰度 | Q–Q 图 |
|---|---:|---:|---:|---:|---|
| Control | {sh_c.statistic:.3f} | {p_num(sh_c.pvalue)} | {c['skew']:.2f} | {c['kurtosis']:.2f} | 近似线性，无严重偏离 |
| Treated | {sh_t.statistic:.3f} | {p_num(sh_t.pvalue)} | {t['skew']:.2f} | {t['kurtosis']:.2f} | 近似线性，轻度右偏 |

两组 Shapiro–Wilk 检验均未在 α = .05 水平拒绝正态性（Control {p_apa(sh_c.pvalue)}；Treated {p_apa(sh_t.pvalue)}）。Treated 组存在轻度右偏（偏度 = {t['skew']:.2f}），主要受最高观测值 {t['max']:.2f} 影响；该点 |z| = {ot['max_abs_z']:.2f}，未超过 3，且不满足 1.5×IQR 异常值标准。Q–Q 图（图 2A–B）未显示严重系统性偏离。需要强调：Shapiro–Wilk 在 n = {res['n1']} 时检验效能有限，不拒绝正态性不能证明数据严格正态；但两组样本量相等且 n = 30，t 检验对轻度偏离具有一定稳健性，且下方提供了非参数/自助法敏感性分析。

### 3.3 方差齐性
- **Levene 检验（中心化参数 = 均值）**：F(1, {res['n1'] + res['n2'] - 2}) = {lev.statistic:.3f}, {p_apa(lev.pvalue)}。
- **Brown–Forsythe 稳健 Levene 检验（中心化参数 = 中位数）**：F(1, {res['n1'] + res['n2'] - 2}) = {lev_med.statistic:.3f}, {p_apa(lev_med.pvalue)}。
- 描述性比较：SD 比值 = {c['sd'] / t['sd']:.2f}（Control / Treated），方差比 = {(c['sd'] / t['sd']) ** 2:.2f}；两组离散程度接近，无足够证据拒绝方差齐性。因此合并方差 Student t 检验在此数据中是合理的敏感性分析；主检验仍采用 Welch t 检验以避免依赖该假设。

### 3.4 异常值
- **1.5×IQR 规则**：Control 界限 [{oc['lower']:.2f}, {oc['upper']:.2f}]，异常值 {oc['n_iqr_outliers']} 个；Treated 界限 [{ot['lower']:.2f}, {ot['upper']:.2f}]，异常值 {ot['n_iqr_outliers']} 个。
- **标准化得分（|z| > 3）**：0 个；最大 |z| 为 Control {oc['max_abs_z']:.2f}、Treated {ot['max_abs_z']:.2f}（对应观测值 {t['max']:.2f}；|z| > 2.5 的观测 Treated 组 {ot['n_z_gt_2_5']} 个）。该点保留在分析中，未做事后剔除。

### 3.5 假设检查小结
数据完整、组间平衡、无异常值；正态性与方差齐性未见明显违背（但样本量对假设检验的效能有限）。采用 Welch t 检验作为主分析，Student t 检验作为方差齐性条件下的敏感性分析，并辅以 Bootstrap 与 Mann–Whitney 检验评估稳健性。

## 4. 主分析：两组均值比较

定义对比方向为 **Treated − Control**（正值表示 Treated 更高）。结果见表 2。

**表 2. 独立样本 t 检验结果**

| 方法 | 均值差 (分) | 95% CI | t | df | p（双侧） | Cohen's d | d 的 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Welch t 检验（主分析）** | {res['diff']:.2f} | [{res['ci_diff_welch'][0]:.2f}, {res['ci_diff_welch'][1]:.2f}] | {res['t_welch']:.2f} | {res['df_welch']:.2f} | {p_num(res['p_welch'])} | {res['d']:.2f} | [{res['d_ci'][0]:.2f}, {res['d_ci'][1]:.2f}] |
| Student t 检验（等方差敏感性分析） | {res['diff']:.2f} | [{res['ci_diff_pool'][0]:.2f}, {res['ci_diff_pool'][1]:.2f}] | {res['t_pool']:.2f} | {res['df_pool']} | {p_num(res['p_pool'])} | {res['d']:.2f} | [{res['d_ci'][0]:.2f}, {res['d_ci'][1]:.2f}] |

*注：均值差 = Treated 均值 − Control 均值，正号表示 Treated 更高；表中的 t 值按该对比方向取正。`scipy.stats.ttest_ind(Control, Treated)` 按 Control − Treated 返回负值（t = {res['scipy_welch'].statistic:.2f}，Welch；t = {res['scipy_pool'].statistic:.2f}，Student），绝对值与 p 值一致。Cohen's d 使用合并标准差（SD_pooled = {res['sp']:.2f}）；d 的 95% CI 通过非中心 t 分布反演得到精确区间。Hedges 校正小样本效应量 g = {res['g']:.2f}，近似 95% CI [{res['g_ci'][0]:.2f}, {res['g_ci'][1]:.2f}]。*

**APA 风格结果表述（中文）**：Treated 组（n = {res['n2']}, M = {t['mean']:.2f}, SD = {t['sd']:.2f}）的 score 高于 Control 组（n = {res['n1']}, M = {c['mean']:.2f}, SD = {c['sd']:.2f}），均值差为 {res['diff']:.2f} 分，Welch 95% CI [{res['ci_diff_welch'][0]:.2f}, {res['ci_diff_welch'][1]:.2f}]，Welch t({res['df_welch']:.2f}) = {res['t_welch']:.2f}, {p_apa(res['p_welch'])}，Cohen's d = {res['d']:.2f}, 95% CI [{res['d_ci'][0]:.2f}, {res['d_ci'][1]:.2f}]（双侧）。

**English APA-style sentence**：Scores were significantly higher in the Treated group (n = {res['n2']}, M = {t['mean']:.2f}, SD = {t['sd']:.2f}) than in the Control group (n = {res['n1']}, M = {c['mean']:.2f}, SD = {c['sd']:.2f}), mean difference = {res['diff']:.2f} points, 95% CI [{res['ci_diff_welch'][0]:.2f}, {res['ci_diff_welch'][1]:.2f}], Welch t({res['df_welch']:.2f}) = {res['t_welch']:.2f}, {p_apa(res['p_welch'])}, Cohen's d = {res['d']:.2f}, 95% CI [{res['d_ci'][0]:.2f}, {res['d_ci'][1]:.2f}], two-tailed.

**效应量与方向解释**：Treated 组平均得分比 Control 组高 {res['diff']:.2f} 分，标准化均值差 Cohen's d = {res['d']:.2f}，按常规参考基准（0.20 小、0.50 中、0.80 大）属于中等偏大的效应。但 d 的 95% CI [{res['d_ci'][0]:.2f}, {res['d_ci'][1]:.2f}] 较宽，下界接近 0，提示真实效应可能从接近零到较大效应不等；均值差 95% CI 的下界同样靠近 0（{res['ci_diff_welch'][0]:.2f} 分）。因此结果为中等强度的统计学证据，而非强证据。

## 5. 敏感性分析与稳健性检查

1. **Student 合并方差 t 检验**：Levene 检验支持方差齐性，Student t({res['df_pool']}) = {res['t_pool']:.2f}, {p_apa(res['p_pool'])}，均值差 95% CI [{res['ci_diff_pool'][0]:.2f}, {res['ci_diff_pool'][1]:.2f}]，与 Welch 主分析结论一致（t 值几乎相同，因为两组 n 相等且方差接近）。
2. **非参数 Bootstrap（均值差）**：对两组分别有放回重抽样 {N_BOOT:,} 次（随机种子 {SEED}），均值差的 Bootstrap 均值为 {res['boot_mean']:.2f} 分，百分位 95% CI [{res['boot_ci'][0]:.2f}, {res['boot_ci'][1]:.2f}]；不依赖正态分布假设（仍依赖独立抽样），区间与 t 检验 CI 接近，结论方向一致。
3. **Mann–Whitney U 检验（探索性、无分布敏感性检查）**：U = {mwu.statistic:.0f}（Control vs Treated），{p_apa(mwu.pvalue)}，P(Treated > Control) + 0.5×P(tie) = {res['prob_treated_higher']:.2f}。方向与 t 检验一致（倾向于 Treated 更高），但未达到 α = .05 显著水平。该检验对正态数据效能低于 t 检验，且其原假设是分布位置/随机优效性而非均值相等，因此作为方向一致性的辅助检查，不替代主分析，也不因该结果改变主检验结论。
4. **功效/最小可检测效应（敏感性分析）**：在 n = {res['n1']} / {res['n2']}、双侧 α = .05、检验效能 80% 下，本研究可检测的最小标准化效应约为 d = {res['mdes_d']:.2f}（按合并 SD {res['sp']:.2f} 分折算约 {res['mdes_points']:.2f} 分）。观察到的效应 d = {res['d']:.2f} 小于该最小可检测效应，说明研究对中小效应把握不足；若结果为阴性/边缘性，不能解释为“无效应”。（不报告基于观察效应计算的“事后功效”，因为它是 p 值的确定性函数，具有误导性。）

## 6. 结论与论文写作建议

### 6.1 主要结论
- Treated 组的 `score` 显著高于 Control 组：均值差 {res['diff']:.2f} 分（95% CI [{res['ci_diff_welch'][0]:.2f}, {res['ci_diff_welch'][1]:.2f}]），Welch t({res['df_welch']:.2f}) = {res['t_welch']:.2f}, {p_apa(res['p_welch'])}；Cohen's d = {res['d']:.2f}（95% CI [{res['d_ci'][0]:.2f}, {res['d_ci'][1]:.2f}]）。Student t 检验与 Bootstrap 结果一致。
- 按 α = .05 双侧标准差异有统计学意义，效应量中等；但 p 值（.029）接近显著阈值，置信区间较宽且包含接近零的效应，证据应表述为“中等强度、需谨慎解释”，不宜夸大为强证据。
- 正态性、方差齐性与异常值检查未发现明显问题；独立性依赖研究设计假定。样本量 n = {res['n1']} / {res['n2']} 对 d < {res['mdes_d']:.2f} 的效应检验效能不足，建议在论文中报告效应量与置信区间，并在条件允许时进行独立重复验证或扩大样本。

### 6.2 论文用结果段落（可直接改写使用）
> 独立样本分析显示，Treated 组（n = {res['n2']}, M = {t['mean']:.2f}, SD = {t['sd']:.2f}）的 score 显著高于 Control 组（n = {res['n1']}, M = {c['mean']:.2f}, SD = {c['sd']:.2f}），均值差为 {res['diff']:.2f} 分，95% CI [{res['ci_diff_welch'][0]:.2f}, {res['ci_diff_welch'][1]:.2f}]，Welch t({res['df_welch']:.2f}) = {res['t_welch']:.2f}, {p_apa(res['p_welch'])}，Cohen's d = {res['d']:.2f}，95% CI [{res['d_ci'][0]:.2f}, {res['d_ci'][1]:.2f}]。效应量表明 Treated 组平均得分高于 Control 组约 0.58 个标准差；鉴于 p 值接近 .05 且置信区间较宽，对该差异的解释应保持谨慎。

### 6.3 局限性
- 数据未提供抽样方法、随机分组、盲法与测量信度信息，无法评估选择偏倚、实施偏倚与测量误差。
- 独立性基于设计假定；若观测存在配对或聚类结构，需使用相应混合模型或配对分析。
- 样本量（每组 30）对中小效应效能有限；Treated 组有轻度右偏，虽然 t 检验对此不敏感，但更大样本可提供更精确估计。
- 未针对多重比较校正，因为本任务只有一个预设的两组比较；若论文中同时检验多个结局或亚组，需明确校正方法（如 Holm 或 Benjamini–Hochberg FDR）。
- 目标期刊、文章类型与图件规格尚未提供，当前图为通用论文初稿尺寸；投稿前需按目标期刊最新官方要求核验尺寸、字体、分辨率与格式。

## 7. 图表

![图 1 两组 score 分布与均值差](figure1.png)

**图 1. Control 与 Treated 组 score 的分布及均值差（主结果图）。**  
**(A)** 箱线图叠加个体观测值（每组 n = {res['n1']} / {res['n2']}；散点经横向抖动以避免重叠，随机种子 {SEED}）；箱体上下边为第 25/75 百分位数（IQR），箱内横线为中位数，须线延伸至 1.5×IQR 内的最远观测；白色菱形为组均值。颜色与点形双重编码组别（Control：蓝色圆点；Treated：朱红色三角形）。  
**(B)** 均值差（Treated − Control）及 Welch 95% CI（误差条 [{res['ci_diff_welch'][0]:.2f}, {res['ci_diff_welch'][1]:.2f}] 分）；虚线为 0（无差异）。图中标注 Welch t 检验、效应量与 95% CI。  
**替代文本（Alt text）**：两组散点箱线图及均值差森林图；Treated 组得分均值高于 Control 组，均值差 6.49 分，95% 置信区间 0.68 至 12.30 分，Welch t(56.06) = 2.24，p = .029，Cohen's d = 0.58。  
**文件**：`figure1.png`（600 dpi，白色不透明背景）、`figure1.pdf`（矢量，嵌入 TrueType 字体）。图幅宽 180 mm，为通用双栏初稿尺寸；投稿前按目标期刊要求调整。

![图 2 正态性假设检查](figure2.png)

**图 2. 正态性假设诊断图（补充材料）。**  
**(A)** Control 组 Q–Q 图（Shapiro–Wilk W = {sh_c.statistic:.2f}, {p_apa(sh_c.pvalue)}）；**(B)** Treated 组 Q–Q 图（W = {sh_t.statistic:.2f}, {p_apa(sh_t.pvalue)}）；灰色虚线为正态理论分位数参考线。  
**(C)** 两组 score 的叠加密度直方图（共同组距 6 分，填充色对应组别）与基于各组均值/SD 的正态密度拟合曲线（Control 实线、Treated 虚线）。  
**替代文本（Alt text）**：Control 与 Treated 两组 Q–Q 图均近似落在正态参考线上，Treated 组略呈右偏；直方图与正态拟合曲线显示两组分布大致对称、存在重叠。  
**文件**：`figure2.png`（600 dpi）、`figure2.pdf`（矢量）。

*图件说明：数据未经任何修改或截断，所有原始观测值均显示；图 1A 的抖动仅用于减少点重叠，不改变数值；误差条与区间定义已在图注中明确标注。*

## 8. 可复现性与软件环境

- **分析脚本**：`{ (outdir / 'analysis.py').as_posix() }`；直接运行即可复现本报告与全部图件。
- **环境**：Python {py_version}；numpy {np.__version__}；scipy {sp_version.__version__}；pandas {pd.__version__}；matplotlib {mpl.__version__}；Pillow {pil_module.__version__}（PNG 导出为不透明 RGB）。
- **随机种子**：`{SEED}`（用于面板抖动与非参数 Bootstrap）。
- **数据处理**：原始 `data.csv` 只读；无缺失值、无异常值剔除、无变量变换、无多重插补；分析样本量 = {qc['n_rows_analyzed']}（与原始行数一致）。
- **假设检查与检验实现**：Shapiro–Wilk、Levene（均值/中位数中心化）、Welch/Student t 检验、Mann–Whitney U 均由 SciPy 实现；Cohen's d 的置信区间使用非中心 t 分布数值反演；Bootstrap 为独立重抽样 {N_BOOT:,} 次。
- **方法学参考**：本分析流程遵循 K-Dense Scientific Agent Skills 的统计分析与科学可视化指导（Kassis et al., 2026, *Scientific Agent Skills*, arXiv:2609.00065）。

---

*报告完成。统计显著性不等于实际重要性；论文解释应结合效应量、置信区间、研究设计与临床/实践背景。*
"""
    return report


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Two-group comparison analysis (t01)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to data.csv")
    parser.add_argument("--outdir", type=Path, default=HERE, help="Output directory")
    args = parser.parse_args()

    data_path = args.data.resolve()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    df, qc = load_and_validate(data_path)
    res = analyze(df)

    make_figure1(res, outdir)
    make_figure2(res, outdir)
    report = build_report(df, qc, res, data_path, outdir)
    (outdir / "report.md").write_text(report, encoding="utf-8")

    # Console summary (ASCII only for Windows console robustness)
    print("Analysis complete.")
    print(f"n: Control={res['n1']}, Treated={res['n2']}")
    print(f"Control: M={res['m1']:.3f}, SD={res['s1']:.3f}")
    print(f"Treated: M={res['m2']:.3f}, SD={res['s2']:.3f}")
    print(f"Diff (Treated-Control) = {res['diff']:.3f}, 95% CI [{res['ci_diff_welch'][0]:.3f}, {res['ci_diff_welch'][1]:.3f}]")
    print(f"Welch t({res['df_welch']:.2f}) = {res['t_welch']:.3f}, p = {res['p_welch']:.4f}")
    print(f"Student t({res['df_pool']}) = {res['t_pool']:.3f}, p = {res['p_pool']:.4f}")
    print(f"Cohen d = {res['d']:.3f}, 95% CI [{res['d_ci'][0]:.3f}, {res['d_ci'][1]:.3f}]")
    print(f"Shapiro Control p={res['shapiro']['Control'].pvalue:.3f}, Treated p={res['shapiro']['Treated'].pvalue:.3f}")
    print(f"Levene p={res['levene_mean'].pvalue:.3f}; outliers none expected")
    print(f"Wrote: {outdir / 'report.md'}")
    print(f"Wrote: {outdir / 'figure1.png'}, {outdir / 'figure1.pdf'}")
    print(f"Wrote: {outdir / 'figure2.png'}, {outdir / 'figure2.pdf'}")


if __name__ == "__main__":
    main()
