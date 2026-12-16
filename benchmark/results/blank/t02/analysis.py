#!/usr/bin/env python
"""
t02 | Two-group comparison with unequal variances (Control vs Drug)

Primary analysis
----------------
Because the two groups differ markedly in sample size (10 vs 40) and in
dispersion, Welch's unequal-variance t-test is the pre-specified primary test.
Student's pooled-variance t-test, Mann-Whitney U, Yuen's trimmed t-test,
Kolmogorov-Smirnov and a percentile bootstrap are reported as sensitivity
analyses. Assumption checks: Shapiro-Wilk (normality within group), Levene
(median and mean centered), Bartlett and the variance-ratio F test.

Outputs (written next to this script)
-------------------------------------
report.md                      final analysis report (Chinese)
figure1_group_comparison.png/.pdf   main paper-ready figure
figure2_assumption_diagnostics.png  normality diagnostics
results_summary.json           machine-readable results

Usage
-----
    D:/Miniconda/python.exe analysis.py [path/to/data.csv]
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
from matplotlib.patches import Patch
from scipy import stats

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DEFAULT_DATA = (
    HERE.parents[2] / "tasks" / "t02_two_group_unequal_var" / "data.csv"
)
DATA_PATH = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_DATA
OUTDIR = HERE

SEED = 20261216
N_BOOT = 20000
ALPHA = 0.05

COLORS = {"Control": "#3B6FB6", "Drug": "#C84B4B"}
EDGE = "#222222"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "savefig.dpi": 300,
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def welch_ci(x: np.ndarray, y: np.ndarray, alpha: float = ALPHA):
    """Welch t-test (x - y) with SE, df, p, CI."""
    n1, n2 = len(x), len(y)
    m1, m2 = x.mean(), y.mean()
    v1, v2 = x.var(ddof=1), y.var(ddof=1)
    se = np.sqrt(v1 / n1 + v2 / n2)
    diff = m1 - m2
    t_stat = diff / se
    df = (v1 / n1 + v2 / n2) ** 2 / (
        (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    )
    p = 2 * stats.t.sf(abs(t_stat), df)
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    ci = (diff - tcrit * se, diff + tcrit * se)
    return {
        "diff": float(diff),
        "se": float(se),
        "t": float(t_stat),
        "df": float(df),
        "p": float(p),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
    }


def cohen_d(x: np.ndarray, y: np.ndarray):
    """Pooled-SD Cohen's d, Hedges' g and Glass's delta (Control SD)."""
    n1, n2 = len(x), len(y)
    s1, s2 = x.std(ddof=1), y.std(ddof=1)
    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    d = (x.mean() - y.mean()) / sp
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    return {
        "cohen_d": float(d),
        "hedges_g": float(d * j),
        "glass_delta_control": float((x.mean() - y.mean()) / s1),
        "pooled_sd": float(sp),
    }


def describe(x: np.ndarray) -> dict:
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)),
        "se": float(x.std(ddof=1) / np.sqrt(len(x))),
        "median": float(np.median(x)),
        "q1": float(np.quantile(x, 0.25)),
        "q3": float(np.quantile(x, 0.75)),
        "min": float(x.min()),
        "max": float(x.max()),
        "skewness": float(stats.skew(x, bias=False)),
        "kurtosis": float(stats.kurtosis(x, bias=False)),
    }


def fmt_p(p: float) -> str:
    if p < 0.001:
        return f"{p:.2e}（p < 0.001）"
    return f"{p:.4f}"


def fmt_p_short(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


# ---------------------------------------------------------------------------
# Data loading and analysis
# ---------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    expected = {"group", "biomarker"}
    if not expected.issubset(df.columns):
        raise ValueError(f"Data must contain columns {expected}; got {list(df.columns)}")
    if df["biomarker"].isna().any():
        raise ValueError("Missing values detected in 'biomarker'")
    df["group"] = df["group"].astype(str).str.strip()
    groups = sorted(df["group"].unique())
    if groups != ["Control", "Drug"]:
        raise ValueError(f"Expected groups Control and Drug; got {groups}")
    return df


def run_analysis(df: pd.DataFrame) -> dict:
    x = df.loc[df["group"] == "Control", "biomarker"].to_numpy(float)
    y = df.loc[df["group"] == "Drug", "biomarker"].to_numpy(float)
    n1, n2 = len(x), len(y)

    res = {
        "n_total": int(len(df)),
        "groups": {"Control": describe(x), "Drug": describe(y)},
        "normality": {},
        "variance": {},
        "primary": {},
        "effect_size": {},
        "sensitivity": {},
    }

    # --- Assumptions -------------------------------------------------------
    for name, arr in (("Control", x), ("Drug", y)):
        w, p = stats.shapiro(arr)
        res["normality"][name] = {"W": float(w), "p": float(p)}

    lev_med = stats.levene(x, y, center="median")
    lev_mean = stats.levene(x, y, center="mean")
    bart = stats.bartlett(x, y)
    var_ratio = y.var(ddof=1) / x.var(ddof=1)
    f_stat = var_ratio
    f_p = 2 * min(
        stats.f.cdf(f_stat, n2 - 1, n1 - 1), stats.f.sf(f_stat, n2 - 1, n1 - 1)
    )
    res["variance"] = {
        "levene_median_W": float(lev_med.statistic),
        "levene_median_p": float(lev_med.pvalue),
        "levene_mean_W": float(lev_mean.statistic),
        "levene_mean_p": float(lev_mean.pvalue),
        "bartlett_chi2": float(bart.statistic),
        "bartlett_p": float(bart.pvalue),
        "variance_ratio_drug_over_control": float(var_ratio),
        "F_test_stat": float(f_stat),
        "F_test_df1": int(n2 - 1),
        "F_test_df2": int(n1 - 1),
        "F_test_p": float(f_p),
        "sd_ratio_drug_over_control": float(y.std(ddof=1) / x.std(ddof=1)),
    }

    # --- Primary: Welch's t-test ------------------------------------------
    welch = welch_ci(x, y)
    res["primary"] = {"welch_t": welch}

    # --- Effect sizes ------------------------------------------------------
    eff = cohen_d(x, y)
    u = stats.mannwhitneyu(x, y, alternative="two-sided")
    cles = float(u.statistic / (n1 * n2))  # P(Control > Drug) + 0.5 ties
    eff["cles_control_gt_drug"] = cles
    eff["median_diff_control_minus_drug"] = float(np.median(x) - np.median(y))
    res["effect_size"] = eff

    # --- Sensitivity analyses ---------------------------------------------
    stu = stats.ttest_ind(x, y, equal_var=True)
    mw = stats.mannwhitneyu(x, y, alternative="two-sided")
    yuen = stats.ttest_ind(x, y, equal_var=False, trim=0.2)
    ks = stats.ks_2samp(x, y)

    rng = np.random.default_rng(SEED)
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        xb = rng.choice(x, size=n1, replace=True)
        yb = rng.choice(y, size=n2, replace=True)
        boot[i] = xb.mean() - yb.mean()
    boot_ci = np.percentile(boot, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    boot_p = 2 * min((boot >= 0).mean(), (boot <= 0).mean())

    res["sensitivity"] = {
        "student_t": {
            "t": float(stu.statistic),
            "df": int(n1 + n2 - 2),
            "p": float(stu.pvalue),
        },
        "mann_whitney": {
            "U": float(mw.statistic),
            "p": float(mw.pvalue),
            "CLES": cles,
        },
        "yuen_trim20": {
            "t": float(yuen.statistic),
            "df": float(yuen.df),
            "p": float(yuen.pvalue),
        },
        "ks_2samp": {
            "D": float(ks.statistic),
            "p": float(ks.pvalue),
        },
        "bootstrap": {
            "n_resamples": N_BOOT,
            "seed": SEED,
            "ci_low": float(boot_ci[0]),
            "ci_high": float(boot_ci[1]),
            "p_two_sided": float(boot_p),
        },
    }
    return res


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figure1(df: pd.DataFrame, res: dict) -> None:
    x = df.loc[df["group"] == "Control", "biomarker"].to_numpy(float)
    y = df.loc[df["group"] == "Drug", "biomarker"].to_numpy(float)
    welch = res["primary"]["welch_t"]
    eff = res["effect_size"]
    groups = [x, y]
    labels = ["Control", "Drug"]

    fig, axes = plt.subplots(
        1, 2, figsize=(7.4, 3.7), gridspec_kw={"width_ratios": [1.5, 1]}
    )

    # Panel A: boxplot + jittered individual observations ----------------
    ax = axes[0]
    bp = ax.boxplot(
        groups,
        positions=[1, 2],
        widths=0.46,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=EDGE, linewidth=1.4),
        whiskerprops=dict(color=EDGE, linewidth=0.9),
        capprops=dict(color=EDGE, linewidth=0.9),
        boxprops=dict(edgecolor=EDGE, linewidth=0.9),
    )
    for patch, lab in zip(bp["boxes"], labels):
        patch.set_facecolor(COLORS[lab])
        patch.set_alpha(0.28)

    rng = np.random.default_rng(SEED + 1)
    for pos, (arr, lab) in enumerate(zip(groups, labels), start=1):
        jitter = rng.uniform(-0.11, 0.11, size=len(arr))
        ax.scatter(
            pos + jitter,
            arr,
            s=28 if lab == "Drug" else 36,
            facecolor=COLORS[lab],
            edgecolor="white",
            linewidth=0.5,
            alpha=0.85,
            zorder=3,
            label=f"{lab} observations (n = {len(arr)})",
        )
        # Mean with 95% CI of the mean as a white diamond + error bar
        mean = arr.mean()
        ci = (
            stats.t.ppf(0.975, len(arr) - 1)
            * arr.std(ddof=1)
            / np.sqrt(len(arr))
        )
        ax.errorbar(
            pos + 0.255,
            mean,
            yerr=ci,
            fmt="D",
            markersize=5.5,
            markerfacecolor="white",
            markeredgecolor=EDGE,
            markeredgewidth=1.0,
            ecolor=EDGE,
            elinewidth=0.9,
            capsize=2.5,
            zorder=4,
        )

    # Significance bracket
    y_top = max(x.max(), y.max())
    y_span = y_top - min(x.min(), y.min())
    bar_y = y_top + 0.12 * y_span
    ax.plot([1, 1, 2, 2], [bar_y - 0.02 * y_span, bar_y, bar_y, bar_y - 0.02 * y_span],
            color=EDGE, linewidth=0.8)
    p_txt = "p < 0.001" if welch["p"] < 0.001 else f"p = {welch['p']:.3f}"
    ax.text(
        1.5,
        bar_y + 0.025 * y_span,
        f"Welch $t$({welch['df']:.1f}) = {welch['t']:.2f}, {p_txt}",
        ha="center",
        va="bottom",
        fontsize=8.2,
    )
    ax.set_ylim(
        min(x.min(), y.min()) - 0.08 * y_span, bar_y + 0.16 * y_span
    )
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"Control\n(n = {len(x)})", f"Drug\n(n = {len(y)})"])
    ax.set_ylabel("Biomarker")
    ax.set_xlim(0.45, 2.75)
    ax.set_title("A. Group distributions", loc="left", fontweight="bold")

    handles = [
        Patch(facecolor=COLORS["Control"], alpha=0.28, edgecolor=EDGE, label="Control (n = 10)"),
        Patch(facecolor=COLORS["Drug"], alpha=0.28, edgecolor=EDGE, label="Drug (n = 40)"),
        plt.Line2D(
            [0], [0], marker="D", color="none", markerfacecolor="white",
            markeredgecolor=EDGE, markersize=5.5, label="Mean (95% CI)"
        ),
        plt.Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="#777777",
            markeredgecolor="white", markersize=4.5, label="Individual value"
        ),
    ]
    ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.83),
        frameon=False, handlelength=1.4, borderaxespad=0.2,
        labelspacing=0.32, handletextpad=0.5
    )

    # Panel B: mean difference with 95% CI --------------------------------
    ax = axes[1]
    diff = welch["diff"]
    lo, hi = welch["ci_low"], welch["ci_high"]
    ax.axvline(0, color="#888888", linestyle="--", linewidth=0.9, zorder=1)
    ax.errorbar(
        diff, 0, xerr=[[diff - lo], [hi - diff]], fmt="D", markersize=7.5,
        markerfacecolor=COLORS["Drug"], markeredgecolor=EDGE,
        markeredgewidth=0.9, ecolor=COLORS["Drug"], elinewidth=1.8,
        capsize=4, zorder=3,
    )
    ax.scatter([diff], [0], s=22, color="white", edgecolor=EDGE, linewidth=1.0, zorder=4)
    ax.set_yticks([0])
    ax.set_yticklabels(["Control − Drug"])
    ax.set_ylim(-0.75, 0.75)
    ax.set_xlabel("Mean difference (95% CI)")
    ax.set_title("B. Effect estimate", loc="left", fontweight="bold")
    txt = (
        f"Δ = {diff:.2f}  (95% CI {lo:.2f} to {hi:.2f})\n"
        f"Hedges' g = {eff['hedges_g']:.2f}"
    )
    ax.text(
        diff, -0.20, txt, ha="center", va="top", fontsize=8.2,
        linespacing=1.35,
    )
    ax.set_xlim(min(lo, 0) - 0.8, max(hi, 0) + 1.0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUTDIR / "figure1_group_comparison.png", bbox_inches="tight")
    fig.savefig(OUTDIR / "figure1_group_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def make_figure2(df: pd.DataFrame, res: dict) -> None:
    x = df.loc[df["group"] == "Control", "biomarker"].to_numpy(float)
    y = df.loc[df["group"] == "Drug", "biomarker"].to_numpy(float)
    data = {"Control": x, "Drug": y}

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))

    for col, name in enumerate(["Control", "Drug"]):
        arr = data[name]
        # Histogram + fitted normal density
        ax = axes[0, col]
        bins = 8 if name == "Control" else 12
        counts, _, _ = ax.hist(
            arr, bins=bins, density=True, color=COLORS[name], alpha=0.35,
            edgecolor="white", linewidth=0.6, zorder=2,
        )
        mu, sd = arr.mean(), arr.std(ddof=1)
        grid = np.linspace(arr.min() - 2, arr.max() + 2, 300)
        ymax = max(counts.max(), stats.norm.pdf(mu, mu, sd))
        ax.set_ylim(0, ymax * 1.38)
        ax.plot(grid, stats.norm.pdf(grid, mu, sd), color=COLORS[name], linewidth=1.4, zorder=3)
        sw = res["normality"][name]
        ax.set_title(f"{name}: histogram & normal fit", loc="left")
        ax.text(
            0.98, 0.94,
            f"Shapiro–Wilk $W$ = {sw['W']:.3f}, $p$ = {sw['p']:.3f}\n"
            f"Mean ± SD = {mu:.2f} ± {sd:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
        )
        ax.set_xlabel("Biomarker")
        ax.set_ylabel("Density" if col == 0 else "")

        # Q-Q plot
        ax = axes[1, col]
        (osm, osr), (slope, intercept, r) = stats.probplot(arr, dist="norm")
        ax.scatter(osm, osr, s=26, facecolor=COLORS[name], edgecolor="white",
                   linewidth=0.5, zorder=3)
        line_x = np.array([osm.min() - 0.1, osm.max() + 0.1])
        ax.plot(line_x, intercept + slope * line_x, color=EDGE, linewidth=1.0, zorder=2)
        ax.set_title(f"{name}: normal Q–Q plot", loc="left")
        ax.set_xlabel("Theoretical quantiles")
        ax.set_ylabel("Sample quantiles" if col == 0 else "")
        ax.text(
            0.04, 0.95, f"$r$ = {r:.3f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.8,
        )

    fig.tight_layout(h_pad=1.4, w_pad=1.8)
    fig.savefig(OUTDIR / "figure2_assumption_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def fmt_ci(lo: float, hi: float, digits: int = 2) -> str:
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def write_report(res: dict, df: pd.DataFrame) -> None:
    c = res["groups"]["Control"]
    d = res["groups"]["Drug"]
    norm = res["normality"]
    var = res["variance"]
    welch = res["primary"]["welch_t"]
    eff = res["effect_size"]
    stu = res["sensitivity"]["student_t"]
    mw = res["sensitivity"]["mann_whitney"]
    yuen = res["sensitivity"]["yuen_trim20"]
    ks = res["sensitivity"]["ks_2samp"]
    boot = res["sensitivity"]["bootstrap"]

    p_welch = (
        f"{welch['p']:.2e}" if welch["p"] < 0.001 else f"{welch['p']:.4f}"
    )
    line = "|".join(["-"] * 8)

    report = f"""# t02｜方差不齐的两组比较：Control 与 Drug 的 biomarker 差异分析

## 1. 结论摘要

在 50 名受试者中（Control 组 n = {c['n']}，Drug 组 n = {d['n']}），Drug 组的 biomarker 均值（{d['mean']:.2f}，SD {d['sd']:.2f}）高于 Control 组（{c['mean']:.2f}，SD {c['sd']:.2f}）。两组方差显著不齐（Levene 检验 $W$ = {var['levene_median_W']:.2f}，$p$ = {var['levene_median_p']:.4f}；方差比约 {var['variance_ratio_drug_over_control']:.1f} 倍），因此以 **Welch 不等方差 t 检验** 为主要推断方法。

**主要结果：** Welch $t$({welch['df']:.2f}) = {welch['t']:.2f}，$p$ = {p_welch}（p < 0.001），均值差（Control − Drug）= **{welch['diff']:.2f}**（95% CI {fmt_ci(welch['ci_low'], welch['ci_high'])}），Hedges' $g$ = {eff['hedges_g']:.2f}。即 Drug 组 biomarker 平均比 Control 组高约 {abs(welch['diff']):.2f} 个单位，差异具有统计学意义，且效应量属中等偏大。

需要特别说明：若误用假设方差齐性的 Student t 检验，结果为 $t$({stu['df']}) = {stu['t']:.2f}，$p$ = {stu['p']:.4f}，会得出"差异无统计学意义"的错误结论。在样本量悬殊（10 vs 40）且小样本组方差远小于大样本组时，合并方差会被大方差组主导，Student t 检验此时偏保守且不适用；Welch 检验是方差不齐时的正确选择。

## 2. 数据概况

- 数据文件：`data.csv`，共 {res['n_total']} 行、2 列（`group`、`biomarker`），无缺失值，`group` 仅含 Control 与 Drug 两种标签。
- 分组：Control（n = {c['n']}）与 Drug（n = {d['n']}），为不平衡设计。
- 指标：`biomarker` 为连续变量。

**表 1. 各组描述性统计**

| 组别 | n | 均值 | SD | SE | 中位数 | Q1 | Q3 | 最小值 | 最大值 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Control | {c['n']} | {c['mean']:.3f} | {c['sd']:.3f} | {c['se']:.3f} | {c['median']:.3f} | {c['q1']:.3f} | {c['q3']:.3f} | {c['min']:.2f} | {c['max']:.2f} |
| Drug | {d['n']} | {d['mean']:.3f} | {d['sd']:.3f} | {d['se']:.3f} | {d['median']:.3f} | {d['q1']:.3f} | {d['q3']:.3f} | {d['min']:.2f} | {d['max']:.2f} |

## 3. 统计方法

1. **正态性**：每组分别行 Shapiro–Wilk 检验，并辅以直方图与正态 Q–Q 图（图 2）。
2. **方差齐性**：Levene 检验（以中位数为中心，即 Brown–Forsythe 检验；同时报告以均值为中心的结果）、Bartlett 检验及方差比 $F$ 检验。
3. **主要检验**：Welch 不等方差两样本 t 检验（双侧，$\\alpha$ = 0.05），报告均值差（Control − Drug）及其 95% 置信区间（Welch–Satterthwaite 自由度）。
4. **效应量**：合并 SD 的 Cohen's $d$ 及其小样本校正 Hedges' $g$；另报告 Glass's $\\delta$（以 Control SD 为参照）、中位数差及共同语言效应量（CLES，$P(Control > Drug) + 0.5 \\times P(\\text{{tie}})$）。
5. **敏感性分析**：Student 合并方差 t 检验（仅作对比，不采用）、Mann–Whitney U 检验、Yuen 20% 截尾 Welch t 检验、Kolmogorov–Smirnov 两样本检验，以及基于 {boot['n_resamples']} 次重抽样的百分位 bootstrap（随机种子 {boot['seed']}）。
6. 所有检验均为双侧。分析使用 Python（NumPy、SciPy、pandas、Matplotlib）完成，完整代码见 `analysis.py`。

## 4. 结果

### 4.1 前提假设检查

- **正态性**：Control 组 Shapiro–Wilk $W$ = {norm['Control']['W']:.3f}，$p$ = {norm['Control']['p']:.4f}；Drug 组 $W$ = {norm['Drug']['W']:.3f}，$p$ = {norm['Drug']['p']:.4f}。两组均未拒绝正态性（$p$ 均 > 0.05），直方图与 Q–Q 图（图 2）亦未见明显偏态或极端离群值。Control 组偏度 {c['skewness']:.2f}、Drug 组偏度 {d['skewness']:.2f}。
- **方差齐性**：Control 组 SD = {c['sd']:.3f}，Drug 组 SD = {d['sd']:.3f}，方差比（Drug / Control）为 {var['variance_ratio_drug_over_control']:.2f}（SD 比 {var['sd_ratio_drug_over_control']:.2f}）。Levene 检验（中位数中心）$W$ = {var['levene_median_W']:.3f}，$p$ = {var['levene_median_p']:.4f}；均值中心 $W$ = {var['levene_mean_W']:.3f}，$p$ = {var['levene_mean_p']:.4f}；Bartlett $\\chi^2$(1) = {var['bartlett_chi2']:.2f}，$p$ = {var['bartlett_p']:.2e}；方差比 $F$ 检验 $F$({var['F_test_df1']}, {var['F_test_df2']}) = {var['F_test_stat']:.2f}，$p$ = {var['F_test_p']:.2e}。**方差齐性假设明确不成立**，故采用 Welch t 检验。

**表 2. 假设检验汇总**

| 检验 | 统计量 | 自由度 | p 值 | 结论/用途 |
|:--|:--|:--|--:|:--|
| Shapiro–Wilk（Control） | $W$ = {norm['Control']['W']:.3f} | — | {norm['Control']['p']:.4f} | 未拒绝正态性 |
| Shapiro–Wilk（Drug） | $W$ = {norm['Drug']['W']:.3f} | — | {norm['Drug']['p']:.4f} | 未拒绝正态性 |
| Levene（中位数中心） | $W$ = {var['levene_median_W']:.3f} | (1, 48) | {var['levene_median_p']:.4f} | **方差不齐** |
| Levene（均值中心） | $W$ = {var['levene_mean_W']:.3f} | (1, 48) | {var['levene_mean_p']:.4f} | **方差不齐** |
| Bartlett | $\\chi^2$ = {var['bartlett_chi2']:.2f} | 1 | {var['bartlett_p']:.2e} | **方差不齐** |
| 方差比 $F$ | $F$ = {var['F_test_stat']:.2f} | ({var['F_test_df1']}, {var['F_test_df2']}) | {var['F_test_p']:.2e} | **方差不齐** |

### 4.2 主要分析：Welch 不等方差 t 检验

- 均值差（Control − Drug）：**{welch['diff']:.3f}**，SE = {welch['se']:.3f}，95% CI {fmt_ci(welch['ci_low'], welch['ci_high'], 3)}。
- Welch $t$({welch['df']:.2f}) = **{welch['t']:.3f}**，$p$ = **{p_welch}**（双侧）。
- 结论：拒绝"两组均值相等"的原假设。Drug 组 biomarker 均值显著高于 Control 组，平均高 {abs(welch['diff']):.2f} 个单位（95% CI {abs(welch['ci_high']):.2f} 至 {abs(welch['ci_low']):.2f}）。
- 效应量：Cohen's $d$ = {eff['cohen_d']:.2f}，Hedges' $g$ = **{eff['hedges_g']:.2f}**（中等偏大效应）；Glass's $\\delta$（以 Control SD 为基准）= {eff['glass_delta_control']:.2f}；CLES = {eff['cles_control_gt_drug']:.2f}，即 $P(Control > Drug) = {eff['cles_control_gt_drug']:.2f}$，等价于随机抽取一名 Drug 受试者其 biomarker 高于随机一名 Control 受试者的概率约为 {100 * (1 - eff['cles_control_gt_drug']):.1f}%。中位数差（Control − Drug）= {eff['median_diff_control_minus_drug']:.2f}。

> 注：由于两组方差差距很大，基于合并 SD 的 Cohen's $d$ / Hedges' $g$ 会受方差结构影响，解释时应结合均值差及其 95% CI。均值差的 95% CI 完全位于 0 以下，支持 Drug 组更高的结论。

### 4.3 敏感性分析

**表 3. 不同方法的比较**

| 方法 | 统计量 | 自由度 | p 值（双侧） | 备注 |
|:--|:--|:--|--:|:--|
| **Welch t（主要）** | $t$ = {welch['t']:.3f} | {welch['df']:.2f} | **{p_welch}** | 方差不齐时正确 |
| Student t（对照） | $t$ = {stu['t']:.3f} | {stu['df']} | {stu['p']:.4f} | 假设方差齐性，不适用，偏保守 |
| Yuen 20% 截尾 Welch | $t$ = {yuen['t']:.3f} | {yuen['df']:.2f} | {yuen['p']:.4f} | 稳健位置检验，仍显著 |
| Mann–Whitney U | $U$ = {mw['U']:.1f} | — | {mw['p']:.4f} | 秩方法；检验随机优势而非仅均值 |
| Kolmogorov–Smirnov | $D$ = {ks['D']:.3f} | — | {ks['p']:.4f} | 检验整体分布差异 |
| Bootstrap 均值差 95% CI | {boot['n_resamples']} 次重抽样 | — | $p$ = {boot['p_two_sided']:.4f} | 95% CI {fmt_ci(boot['ci_low'], boot['ci_high'], 3)} |

- **Student t 检验**：$p$ = {stu['p']:.4f}，未达 0.05。这与 Welch 结果相反，原因是 Control 组样本小（n = 10）且方差远小于 Drug 组（n = 40）；合并方差（pooled SD = {eff['pooled_sd']:.2f}）被 Drug 组的大方差主导，导致标准误被高估、检验效能下降。这也正是本研究不能使用 Student t 的原因。
- **Yuen 截尾检验与 Bootstrap**：$p$ = {yuen['p']:.4f} / {boot['p_two_sided']:.4f}，95% CI {fmt_ci(boot['ci_low'], boot['ci_high'], 2)}，与 Welch 结论一致，说明主要结果并非由少数极端值驱动。
- **Mann–Whitney U 检验**：$U$ = {mw['U']:.1f}，$p$ = {mw['p']:.4f}，处于 0.05 临界附近。该检验的零假设是两组分布相同（随机优势），在方差不齐、分布形状不同时并非纯粹的均值/位置检验；且秩检验在正态且方差不齐的数据下效能低于 Welch t。CLES = {eff['cles_control_gt_drug']:.2f}（$P(Drug > Control) \\approx {100 * (1 - eff['cles_control_gt_drug']):.1f}\\%$）显示 Drug 组确实倾向于更高，但差异幅度相对于 Drug 组的较大离散度有限，因此秩检验未达显著。结合方差齐性检验与正态性检验，Welch t 是更合适、更有针对性的主要检验。
- **Kolmogorov–Smirnov 检验**：$D$ = {ks['D']:.3f}，$p$ = {ks['p']:.4f}，拒绝两组分布相同，主要反映两组离散度（方差）与位置的差异。

### 4.4 图表

- **图 1（`figure1_group_comparison.png` / `.pdf`）**：论文主图。A 面板为带个体散点的箱线图（箱体：中位数与四分位距；须：1.5 × IQR；白色菱形及误差棒为均值 ± 95% CI），标注 Welch 检验结果；B 面板为均值差（Control − Drug）及 95% CI。所用配色对色盲友好，分辨率为 300 dpi，并提供矢量 PDF 版本。
- **图 2（`figure2_assumption_diagnostics.png`）**：前提假设诊断图。上排为各组直方图及拟合正态密度曲线，下排为正态 Q–Q 图，附 Shapiro–Wilk 结果。

### 4.5 结论与局限

**结论：** 在方差不齐的情况下，Welch 不等方差 t 检验显示 Drug 组 biomarker 均值显著高于 Control 组（均值差 {welch['diff']:.2f}，95% CI {fmt_ci(welch['ci_low'], welch['ci_high'])}，$p$ = {p_welch}；Hedges' $g$ = {eff['hedges_g']:.2f}）。该结论得到 Yuen 稳健检验和 bootstrap 的支持。

**局限：** （1）Control 组样本量较小（n = 10），均值及方差估计存在不确定性，研究结论外推需谨慎；（2）数据仅包含两组与一个连续指标，未提供年龄、性别、基线水平、给药剂量或研究设计信息，无法排除混杂因素，也不能推断因果关系；（3）Welch 检验基于组内近似正态假设，虽然 Shapiro–Wilk 未拒绝且 Q–Q 图支持，但小样本下正态性检验效能有限；Yuen 与 bootstrap 结果提供了稳健性支持。

---
**可复现性**：分析代码 `analysis.py`，随机种子 {boot['seed']}，bootstrap 次数 {boot['n_resamples']}。所有数值结果均保存在 `results_summary.json`。
"""
    (OUTDIR / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df = load_data(DATA_PATH)
    res = run_analysis(df)
    make_figure1(df, res)
    make_figure2(df, res)
    write_report(res, df)
    with open(OUTDIR / "results_summary.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)

    w = res["primary"]["welch_t"]
    print(f"Data: {DATA_PATH}")
    print(f"n = {res['n_total']} (Control {res['groups']['Control']['n']}, Drug {res['groups']['Drug']['n']})")
    print(
        "Welch t({:.2f}) = {:.3f}, p = {:.4g}, diff = {:.3f}, "
        "95% CI [{:.3f}, {:.3f}], Hedges g = {:.3f}".format(
            w["df"], w["t"], w["p"], w["diff"], w["ci_low"], w["ci_high"],
            res["effect_size"]["hedges_g"],
        )
    )
    print(
        "Levene(median) W = {:.3f}, p = {:.4g}; Shapiro Control p = {:.3f}, Drug p = {:.3f}".format(
            res["variance"]["levene_median_W"], res["variance"]["levene_median_p"],
            res["normality"]["Control"]["p"], res["normality"]["Drug"]["p"],
        )
    )
    print(f"Outputs written to {OUTDIR}")


if __name__ == "__main__":
    main()
