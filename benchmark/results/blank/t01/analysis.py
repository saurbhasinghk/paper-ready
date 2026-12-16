# -*- coding: utf-8 -*-
"""
t01: Two independent groups (Control vs Treated) compared on a continuous score.

The script performs:
  1. Data validation and descriptive statistics.
  2. Assumption checks (Shapiro-Wilk normality, Levene / Bartlett variance tests, IQR outliers).
  3. Two-sided Student's t-test (primary) with mean-difference 95% CI.
  4. Welch's t-test, percentile bootstrap CI, permutation test and Mann-Whitney U as sensitivity analyses.
  5. Effect sizes: Cohen's d and Hedges' g with 95% CIs (noncentral-t method).
  6. Publication-ready figures (PNG + PDF).

Run:
    D:/Miniconda/python.exe -I analysis.py
Optional data path override:
    D:/Miniconda/python.exe -I analysis.py path/to/data.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


OUTDIR = Path(__file__).resolve().parent
DEFAULT_DATA = (
    OUTDIR.parents[2] / "tasks" / "t01_two_group_normal_equal" / "data.csv"
)
DATA_PATH = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_DATA

GROUPS = ["Control", "Treated"]
SEED = 20261216
ALPHA = 0.05

# Colour-blind-friendly palette (blue / orange)
COLORS = {"Control": "#4C78A8", "Treated": "#E39C5A"}
DARK = {"Control": "#2F5D82", "Treated": "#A9682F"}


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------
def mean_ci(x: np.ndarray, conf: float = 0.95) -> tuple[float, float, float]:
    """Mean and t-based confidence interval for one sample."""
    n = x.size
    m = float(np.mean(x))
    se = float(stats.sem(x, ddof=1))
    tcrit = float(stats.t.ppf(0.5 + conf / 2.0, n - 1))
    return m, m - tcrit * se, m + tcrit * se


def cohen_d_ci(
    m1: float,
    s1: float,
    n1: int,
    m2: float,
    s2: float,
    n2: int,
    conf: float = 0.95,
) -> dict:
    """Cohen's d (group 1 minus group 2, pooled SD) with exact noncentral-t CI."""
    df = n1 + n2 - 2
    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / df)
    d = (m1 - m2) / sp
    se_factor = np.sqrt(1.0 / n1 + 1.0 / n2)
    t_obs = d / se_factor
    alpha = 1.0 - conf

    # The lower endpoint of the noncentrality parameter gives
    # P(T_df(ncp) <= t_obs) = 1 - alpha/2; upper endpoint gives alpha/2.
    def f_low(ncp: float) -> float:
        return float(stats.nct.cdf(t_obs, df, ncp) - (1.0 - alpha / 2.0))

    def f_up(ncp: float) -> float:
        return float(stats.nct.cdf(t_obs, df, ncp) - alpha / 2.0)

    ncp_lo = brentq(f_low, -50.0, 50.0)
    ncp_hi = brentq(f_up, -50.0, 50.0)
    d_lo, d_hi = ncp_lo * se_factor, ncp_hi * se_factor

    # Hedges' small-sample correction J
    J = 1.0 - 3.0 / (4.0 * df - 1.0)
    g = d * J
    g_lo, g_hi = d_lo * J, d_hi * J
    return {
        "d": float(d),
        "d_ci_low": float(min(d_lo, d_hi)),
        "d_ci_high": float(max(d_lo, d_hi)),
        "g": float(g),
        "g_ci_low": float(min(g_lo, g_hi)),
        "g_ci_high": float(max(g_lo, g_hi)),
        "pooled_sd": float(sp),
        "J": float(J),
    }


def iqr_outliers(x: np.ndarray) -> dict:
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    vals = x[(x < lo) | (x > hi)]
    return {
        "n": int(vals.size),
        "values": [float(v) for v in vals],
        "lower_fence": float(lo),
        "upper_fence": float(hi),
    }


def rank_biserial(u: float, n1: int, n2: int) -> float:
    """Rank-biserial correlation from Mann-Whitney U for group 1 vs group 2."""
    return 2.0 * u / (n1 * n2) - 1.0


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
if list(df.columns) != ["treatment", "score"]:
    raise ValueError(f"Unexpected columns: {list(df.columns)}")
df["treatment"] = df["treatment"].astype(str).str.strip()
df["score"] = pd.to_numeric(df["score"], errors="raise")
if df["score"].isna().any():
    raise ValueError("Missing values found in score.")
if set(df["treatment"]) != set(GROUPS):
    raise ValueError(f"Unexpected treatment labels: {sorted(df['treatment'].unique())}")

x = {g: df.loc[df["treatment"] == g, "score"].to_numpy(dtype=float) for g in GROUPS}
for g in GROUPS:
    if x[g].size < 2:
        raise ValueError(f"Group {g} has fewer than 2 observations.")

n = {g: int(x[g].size) for g in GROUPS}
desc = {}
for g in GROUPS:
    xg = x[g]
    m, ci_lo, ci_hi = mean_ci(xg)
    q1, med, q3 = np.percentile(xg, [25, 50, 75])
    desc[g] = {
        "n": n[g],
        "mean": float(np.mean(xg)),
        "sd": float(np.std(xg, ddof=1)),
        "se": float(stats.sem(xg, ddof=1)),
        "mean_ci_low": float(ci_lo),
        "mean_ci_high": float(ci_hi),
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(np.min(xg)),
        "max": float(np.max(xg)),
        "skewness": float(stats.skew(xg, bias=False)),
        "kurtosis_excess": float(stats.kurtosis(xg, bias=False)),
        "outliers_iqr": iqr_outliers(xg),
    }

# ---------------------------------------------------------------------------
# Assumption checks
# ---------------------------------------------------------------------------
shapiro = {}
for g in GROUPS:
    res = stats.shapiro(x[g])
    shapiro[g] = {"W": float(res.statistic), "p": float(res.pvalue)}

levene_median = stats.levene(*[x[g] for g in GROUPS], center="median")
levene_mean = stats.levene(*[x[g] for g in GROUPS], center="mean")
bartlett = stats.bartlett(*[x[g] for g in GROUPS])
var_ratio = desc["Control"]["sd"] ** 2 / desc["Treated"]["sd"] ** 2

# ---------------------------------------------------------------------------
# Primary test: Student's two-sample t-test (two-sided), Treated - Control
# ---------------------------------------------------------------------------
t_student = stats.ttest_ind(x["Treated"], x["Control"], equal_var=True)
diff = desc["Treated"]["mean"] - desc["Control"]["mean"]
sp = np.sqrt(
    ((n["Treated"] - 1) * desc["Treated"]["sd"] ** 2
     + (n["Control"] - 1) * desc["Control"]["sd"] ** 2)
    / (n["Treated"] + n["Control"] - 2)
)
se_diff = sp * np.sqrt(1.0 / n["Treated"] + 1.0 / n["Control"])
df_student = n["Treated"] + n["Control"] - 2
tcrit = float(stats.t.ppf(1.0 - ALPHA / 2.0, df_student))
ci_diff = (diff - tcrit * se_diff, diff + tcrit * se_diff)

# Welch's t-test
t_welch = stats.ttest_ind(x["Treated"], x["Control"], equal_var=False)
se_welch = np.sqrt(
    desc["Treated"]["sd"] ** 2 / n["Treated"]
    + desc["Control"]["sd"] ** 2 / n["Control"]
)
df_welch = (
    (desc["Treated"]["sd"] ** 2 / n["Treated"] + desc["Control"]["sd"] ** 2 / n["Control"]) ** 2
    / (
        (desc["Treated"]["sd"] ** 2 / n["Treated"]) ** 2 / (n["Treated"] - 1)
        + (desc["Control"]["sd"] ** 2 / n["Control"]) ** 2 / (n["Control"] - 1)
    )
)
tcrit_welch = float(stats.t.ppf(1.0 - ALPHA / 2.0, df_welch))
ci_diff_welch = (
    diff - tcrit_welch * se_welch,
    diff + tcrit_welch * se_welch,
)

# Effect sizes (Treated - Control); positive = Treated higher
effects = cohen_d_ci(
    desc["Treated"]["mean"], desc["Treated"]["sd"], n["Treated"],
    desc["Control"]["mean"], desc["Control"]["sd"], n["Control"],
)

# ---------------------------------------------------------------------------
# Sensitivity analyses
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)

# Percentile bootstrap for the mean difference
B = 20000
boot_diffs = np.empty(B)
for b in range(B):
    boot_diffs[b] = (
        rng.choice(x["Treated"], size=n["Treated"], replace=True).mean()
        - rng.choice(x["Control"], size=n["Control"], replace=True).mean()
    )
boot_ci = (float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5)))

# Two-sided permutation test (reshuffle group labels)
n_perm = 100000
pooled = np.concatenate([x["Treated"], x["Control"]])
obs_abs = abs(diff)
n_extreme = 0
chunk = 10000
for start in range(0, n_perm, chunk):
    m = min(chunk, n_perm - start)
    idx = rng.random((m, pooled.size)).argsort(axis=1)
    perm = pooled[idx]
    perm_diff = perm[:, : n["Treated"]].mean(axis=1) - perm[:, n["Treated"] :].mean(axis=1)
    n_extreme += int(np.sum(np.abs(perm_diff) >= obs_abs - 1e-12))
perm_p = (n_extreme + 1) / (n_perm + 1)

# Mann-Whitney U (Control vs Treated; report Treated higher direction via rank-biserial)
mwu = stats.mannwhitneyu(x["Control"], x["Treated"], alternative="two-sided")
u_control_treated = float(mwu.statistic)
rb = rank_biserial(u_control_treated, n["Control"], n["Treated"])

# ---------------------------------------------------------------------------
# Collect results
# ---------------------------------------------------------------------------
results = {
    "data": {
        "path": str(DATA_PATH),
        "n_rows": int(len(df)),
        "groups": GROUPS,
    },
    "descriptives": desc,
    "assumptions": {
        "shapiro_wilk": shapiro,
        "levene_median": {"statistic": float(levene_median.statistic), "p": float(levene_median.pvalue)},
        "levene_mean": {"statistic": float(levene_mean.statistic), "p": float(levene_mean.pvalue)},
        "bartlett": {"statistic": float(bartlett.statistic), "p": float(bartlett.pvalue)},
        "variance_ratio_control_over_treated": float(var_ratio),
    },
    "student_t": {
        "diff_treated_minus_control": float(diff),
        "se_diff": float(se_diff),
        "df": float(df_student),
        "t": float(t_student.statistic),
        "p": float(t_student.pvalue),
        "ci_low": float(ci_diff[0]),
        "ci_high": float(ci_diff[1]),
    },
    "welch_t": {
        "diff_treated_minus_control": float(diff),
        "se_diff": float(se_welch),
        "df": float(df_welch),
        "t": float(t_welch.statistic),
        "p": float(t_welch.pvalue),
        "ci_low": float(ci_diff_welch[0]),
        "ci_high": float(ci_diff_welch[1]),
    },
    "effect_size": effects,
    "sensitivity": {
        "bootstrap_diff_ci": {"low": boot_ci[0], "high": boot_ci[1], "B": B, "seed": SEED},
        "permutation_p": float(perm_p),
        "permutation_n": n_perm,
        "mann_whitney": {
            "U_control_vs_treated": u_control_treated,
            "p": float(mwu.pvalue),
            "rank_biserial_control_vs_treated": float(rb),
        },
    },
}

(OUTDIR / "results_summary.json").write_text(
    json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
)

# Descriptive table as CSV for convenience
rows = []
for g in GROUPS:
    d = desc[g]
    rows.append(
        {
            "group": g,
            "n": d["n"],
            "mean": d["mean"],
            "sd": d["sd"],
            "median": d["median"],
            "q1": d["q1"],
            "q3": d["q3"],
            "min": d["min"],
            "max": d["max"],
        }
    )
pd.DataFrame(rows).to_csv(OUTDIR / "descriptives.csv", index=False, float_format="%.4f")

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
    }
)

# ---- Figure 1: distribution comparison -----------------------------------
fig, ax = plt.subplots(figsize=(6.5, 5.0))
positions = [1, 2]
bp = ax.boxplot(
    [x[g] for g in GROUPS],
    positions=positions,
    widths=0.42,
    patch_artist=True,
    showfliers=False,
    medianprops=dict(color="#1A1A1A", linewidth=1.6),
    whiskerprops=dict(color="#4A4A4A", linewidth=1.0),
    capprops=dict(color="#4A4A4A", linewidth=1.0),
    boxprops=dict(edgecolor="#4A4A4A", linewidth=1.0),
    zorder=2,
)
for patch, g in zip(bp["boxes"], GROUPS):
    patch.set_facecolor(to_rgba(COLORS[g], 0.30))
    patch.set_edgecolor("#4A4A4A")

jitter_rng = np.random.default_rng(SEED + 1)
for pos, g in zip(positions, GROUPS):
    xg = x[g]
    jitter = np.clip(jitter_rng.normal(0.0, 0.055, size=xg.size), -0.14, 0.14)
    ax.scatter(
        pos + jitter,
        xg,
        s=26,
        color=DARK[g],
        alpha=0.68,
        edgecolors="white",
        linewidths=0.5,
        zorder=4,
    )
    m, lo, hi = mean_ci(xg)
    ax.errorbar(
        pos,
        m,
        yerr=[[m - lo], [hi - m]],
        fmt="D",
        markersize=6.2,
        markerfacecolor="white",
        markeredgecolor="#1A1A1A",
        markeredgewidth=1.2,
        ecolor="#1A1A1A",
        elinewidth=1.2,
        capsize=3.2,
        capthick=1.1,
        zorder=6,
    )

# Significance bracket
y_bracket = 91.5
h = 1.6
ax.plot(
    [positions[0], positions[0], positions[1], positions[1]],
    [y_bracket, y_bracket + h, y_bracket + h, y_bracket],
    color="#333333",
    linewidth=0.9,
    zorder=5,
)
ax.text(
    np.mean(positions),
    y_bracket + h + 1.2,
    f"p = {t_student.pvalue:.3f}",
    ha="center",
    va="bottom",
    fontsize=10,
)

ax.set_xticks(positions)
ax.set_xticklabels([f"{g}\n(n = {n[g]})" for g in GROUPS])
ax.set_ylabel("Score (points)")
ax.set_xlim(0.45, 2.55)
ax.set_ylim(20, 100)
ax.set_yticks(np.arange(20, 101, 10))
ax.tick_params(axis="both", labelsize=10)

legend_handles = [
    Line2D([0], [0], marker="o", linestyle="", markersize=6, markerfacecolor="#555555",
           markeredgecolor="white", label="Individual participant"),
    Patch(facecolor="#B8B8B8", edgecolor="#4A4A4A", label="Median, IQR (box) and 1.5×IQR (whiskers)"),
    Line2D([0], [0], marker="D", linestyle="", markersize=6, markerfacecolor="white",
           markeredgecolor="#1A1A1A", label="Mean with 95% CI"),
]
fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=1,
    frameon=False,
    fontsize=9,
    bbox_to_anchor=(0.5, 0.005),
    handletextpad=0.6,
)
fig.subplots_adjust(left=0.13, right=0.97, top=0.96, bottom=0.24)
fig.savefig(OUTDIR / "figure1.png")
fig.savefig(OUTDIR / "figure1.pdf")
plt.close(fig)

# ---- Figure 2: effect estimate (mean difference with 95% CI) --------------
fig, ax = plt.subplots(figsize=(6.2, 2.9))
ax.axvline(0, color="#777777", linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
ax.errorbar(
    diff,
    0,
    xerr=[[diff - ci_diff[0]], [ci_diff[1] - diff]],
    fmt="D",
    markersize=7.5,
    markerfacecolor="#2F5D82",
    markeredgecolor="#1A1A1A",
    markeredgewidth=0.9,
    ecolor="#1A1A1A",
    elinewidth=1.5,
    capsize=4.5,
    capthick=1.2,
    zorder=3,
)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_ylim(-1.0, 1.0)
ax.set_xlim(-1.0, 14.0)
ax.set_xlabel("Mean difference, Treated − Control (points)")
ax.set_title("Treatment effect on score", pad=10)
ax.text(
    0.98,
    0.86,
    f"Δ = {diff:.2f} points\n95% CI [{ci_diff[0]:.2f}, {ci_diff[1]:.2f}]\n"
    f"t({df_student:.0f}) = {t_student.statistic:.2f}, p = {t_student.pvalue:.3f}\n"
    f"Cohen's d = {effects['d']:.2f}",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=9,
    color="#222222",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D0D0D0", linewidth=0.7),
)
fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.22)
fig.savefig(OUTDIR / "figure2.png")
fig.savefig(OUTDIR / "figure2.pdf")
plt.close(fig)

# ---- Figure S1: Q-Q plots for normality diagnostics -----------------------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
for ax, g in zip(axes, GROUPS):
    xg = x[g]
    (osm, osr), (slope, intercept, _) = stats.probplot(xg, dist="norm")
    ax.scatter(osm, osr, s=24, color=DARK[g], alpha=0.75, edgecolors="white",
               linewidths=0.5, zorder=3)
    ax.plot(osm, slope * osm + intercept, color="#333333", linewidth=1.1, zorder=2)
    ax.set_title(g, pad=8)
    ax.set_xlabel("Theoretical quantiles")
    if g == GROUPS[0]:
        ax.set_ylabel("Observed score")
    sw = shapiro[g]
    ax.text(
        0.04,
        0.96,
        f"Shapiro–Wilk W = {sw['W']:.3f}\np = {sw['p']:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
    )
fig.subplots_adjust(left=0.10, right=0.98, top=0.88, bottom=0.20, wspace=0.28)
fig.savefig(OUTDIR / "figureS1_qq.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------
print(json.dumps(results, indent=2, ensure_ascii=False))
print("\nSaved outputs to:", OUTDIR)
print(" - report-ready data: results_summary.json, descriptives.csv")
print(" - figures: figure1.png/.pdf, figure2.png/.pdf, figureS1_qq.png")
