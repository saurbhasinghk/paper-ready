# -*- coding: utf-8 -*-
"""
Task t03: Two-group comparison of cortisol (Control vs Stress) under
right-skewed distributions with outliers.

Outputs (written next to this script):
  - figure1.png : main paper-ready figure (raw scale + log scale)
  - figure2.png : diagnostic / sensitivity figure (QQ plots + bootstrap)
  - descriptives.csv : group-level descriptive statistics
  - results.json : all numerical results
Run with: D:/Miniconda/python.exe analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter

# ----------------------------------------------------------------------------
# Paths and global settings
# ----------------------------------------------------------------------------
TASK_DIR = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t03_two_group_skewed_outliers"
)
OUT_DIR = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\results\simple_prompt\t03"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = TASK_DIR / "data.csv"

SEED = 20261216
N_BOOT = 20000
N_PERM = 20000

COL_CONTROL = "#2C7FB8"
COL_STRESS = "#D94801"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "legend.fontsize": 9,
        "savefig.dpi": 300,
        "figure.dpi": 150,
    }
)


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def descriptive_stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    mad = float(stats.median_abs_deviation(x, scale="normal"))
    logx = np.log(x)
    return {
        "n": int(n),
        "mean": mean,
        "sd": sd,
        "se": sd / np.sqrt(n),
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "skewness": float(stats.skew(x, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(x, bias=False)),
        "cv": sd / mean,
        "mad": mad,
        "geometric_mean": float(np.exp(np.mean(logx))),
        "log_mean": float(np.mean(logx)),
        "log_sd": float(np.std(logx, ddof=1)),
    }


def trimmed_mean(x: np.ndarray, prop: float = 0.2) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    g = int(np.floor(prop * n))
    return float(np.mean(x[g : n - g]))


def yuen_test(a: np.ndarray, b: np.ndarray, prop: float = 0.2) -> dict:
    """Yuen's Welch-type test on trimmed means (20% trimming by default).

    Returns the difference b - a (Stress - Control).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    ga, gb = int(np.floor(prop * na)), int(np.floor(prop * nb))
    ha, hb = na - 2 * ga, nb - 2 * gb

    def winsor_var(x: np.ndarray, g: int) -> float:
        xs = np.sort(x)
        n = len(xs)
        w = xs.copy()
        w[:g] = xs[g]
        w[n - g :] = xs[n - g - 1]
        return float(np.sum((w - w.mean()) ** 2) / (n - 1))

    ta, tb = trimmed_mean(a, prop), trimmed_mean(b, prop)
    swa2, swb2 = winsor_var(a, ga), winsor_var(b, gb)
    aa = swa2 * na / ha**2
    ab = swb2 * nb / hb**2
    se = float(np.sqrt(aa + ab))
    df = float((aa + ab) ** 2 / (aa**2 / (ha - 1) + ab**2 / (hb - 1)))
    diff = tb - ta
    tstat = diff / se
    pval = float(2 * stats.t.sf(abs(tstat), df))
    tcrit = float(stats.t.ppf(0.975, df))
    return {
        "trim_prop": prop,
        "trimmed_mean_control": ta,
        "trimmed_mean_stress": tb,
        "diff_stress_minus_control": diff,
        "se": se,
        "df": df,
        "t": float(tstat),
        "p": pval,
        "ci_low": diff - tcrit * se,
        "ci_high": diff + tcrit * se,
    }


def mwu_cles(a: np.ndarray, b: np.ndarray) -> float:
    """P(Stress > Control) + 0.5 * P(tie), estimated from all pairs."""
    a = np.asarray(a, dtype=float)[None, :]  # (1, n_control)
    b = np.asarray(b, dtype=float)[:, None]  # (n_stress, 1)
    return float(
        np.mean((b > a) + 0.5 * (b == a))
    )


def hodges_lehmann(a: np.ndarray, b: np.ndarray) -> float:
    """Median of all pairwise differences b_j - a_i (Stress - Control)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diffs = (b[None, :] - a[:, None]).ravel()
    return float(np.median(diffs))


def tukey_outliers(x: np.ndarray) -> dict:
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    vals = np.sort(np.asarray(x, dtype=float))
    out = vals[(vals < lo) | (vals > hi)]
    return {
        "lower_fence": float(lo),
        "upper_fence": float(hi),
        "outlier_values": [float(v) for v in out],
        "n_outliers": int(len(out)),
    }


# ----------------------------------------------------------------------------
# Load and validate data
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
df["group"] = df["group"].astype(str).str.strip()
df["cortisol"] = pd.to_numeric(df["cortisol"], errors="coerce")

assert set(df.columns) == {"group", "cortisol"}
assert set(df["group"].unique()) == {"Control", "Stress"}
assert df["cortisol"].notna().all(), "Missing cortisol values found"
assert len(df) == 60

a = df.loc[df["group"] == "Control", "cortisol"].to_numpy(float)  # Control
b = df.loc[df["group"] == "Stress", "cortisol"].to_numpy(float)  # Stress
na, nb = len(a), len(b)
assert (na, nb) == (30, 30)

rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------------
# Descriptives
# ----------------------------------------------------------------------------
desc = {"Control": descriptive_stats(a), "Stress": descriptive_stats(b)}
desc_table = pd.DataFrame(desc).T
desc_table.index.name = "group"
desc_table.to_csv(OUT_DIR / "descriptives.csv", float_format="%.4f")

# Geometric mean 95% CI (t-based on log scale, back-transformed)
geo_ci = {}
for name, x in [("Control", a), ("Stress", b)]:
    lx = np.log(x)
    m, se = np.mean(lx), np.std(lx, ddof=1) / np.sqrt(len(lx))
    tc = stats.t.ppf(0.975, len(lx) - 1)
    geo_ci[name] = {
        "geometric_mean": float(np.exp(m)),
        "ci_low": float(np.exp(m - tc * se)),
        "ci_high": float(np.exp(m + tc * se)),
    }

# ----------------------------------------------------------------------------
# Assumption checks
# ----------------------------------------------------------------------------
assumptions = {
    "shapiro_control_raw": stats.shapiro(a)._asdict(),
    "shapiro_stress_raw": stats.shapiro(b)._asdict(),
    "shapiro_control_log": stats.shapiro(np.log(a))._asdict(),
    "shapiro_stress_log": stats.shapiro(np.log(b))._asdict(),
    "levene_mean_centered": stats.levene(a, b, center="mean")._asdict(),
    "levene_median_centered": stats.levene(a, b, center="median")._asdict(),
    "fligner_killeen": dict(
        zip(
            ["statistic", "pvalue"],
            [float(v) for v in stats.fligner(a, b)],
        )
    ),
    "variance_ratio_stress_over_control": float(np.var(b, ddof=1) / np.var(a, ddof=1)),
    "tukey_outliers_control": tukey_outliers(a),
    "tukey_outliers_stress": tukey_outliers(b),
}

# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
# Welch t-test (raw scale), defined as Stress - Control
tt = stats.ttest_ind(b, a, equal_var=False)
se_welch = np.sqrt(np.var(a, ddof=1) / na + np.var(b, ddof=1) / nb)
df_welch = (np.var(a, ddof=1) / na + np.var(b, ddof=1) / nb) ** 2 / (
    (np.var(a, ddof=1) / na) ** 2 / (na - 1)
    + (np.var(b, ddof=1) / nb) ** 2 / (nb - 1)
)
mean_diff = float(np.mean(b) - np.mean(a))
tcrit_welch = stats.t.ppf(0.975, df_welch)
welch = {
    "mean_diff": mean_diff,
    "se": float(se_welch),
    "df": float(df_welch),
    "t": float(tt.statistic),
    "p": float(tt.pvalue),
    "ci_low": float(mean_diff - tcrit_welch * se_welch),
    "ci_high": float(mean_diff + tcrit_welch * se_welch),
}

# Student t-test (reported for transparency, equal-variance assumption)
tt_student = stats.ttest_ind(b, a, equal_var=True)
sp = np.sqrt(
    ((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1))
    / (na + nb - 2)
)
d_student = mean_diff / sp
# Hedges' small-sample correction J (df = na + nb - 2)
df_hedges = na + nb - 2
J = 1 - 3 / (4 * df_hedges - 1)
hedges_g = J * d_student
student = {
    "mean_diff": mean_diff,
    "pooled_sd": float(sp),
    "t": float(tt_student.statistic),
    "df": int(df_hedges),
    "p": float(tt_student.pvalue),
    "cohens_d": float(d_student),
    "hedges_g": float(hedges_g),
    "J": float(J),
}

# Mann-Whitney U (two-sided). scipy returns U for first argument.
mwu = stats.mannwhitneyu(b, a, alternative="two-sided")
try:
    mwu_exact = stats.mannwhitneyu(b, a, alternative="two-sided", method="exact")
    mwu_exact_p = float(mwu_exact.pvalue)
except Exception:
    mwu_exact_p = None
cles_obs = mwu_cles(a, b)
# scipy's U for b (Stress) relates to CLES: U_b = CLES * na * nb
r_rb_obs = 2 * cles_obs - 1  # positive => Stress tends to be higher
mwu_res = {
    "U_stress_vs_control": float(mwu.statistic),
    "U_control_vs_stress": float(na * nb - mwu.statistic),
    "p_asymptotic_two_sided": float(mwu.pvalue),
    "p_exact_two_sided": mwu_exact_p,
    "CLES_P_stress_gt_control": cles_obs,
    "rank_biserial_r": r_rb_obs,
}

# Yuen 20% trimmed-mean Welch test
yuen = yuen_test(a, b, prop=0.2)

# Log-transformed Welch t-test (ratio of geometric means)
log_welch_tt = stats.ttest_ind(np.log(b), np.log(a), equal_var=False)
log_diff = float(np.mean(np.log(b)) - np.mean(np.log(a)))
log_se = float(
    np.sqrt(
        np.var(np.log(a), ddof=1) / na + np.var(np.log(b), ddof=1) / nb
    )
)
log_df = (
    np.var(np.log(a), ddof=1) / na + np.var(np.log(b), ddof=1) / nb
) ** 2 / (
    (np.var(np.log(a), ddof=1) / na) ** 2 / (na - 1)
    + (np.var(np.log(b), ddof=1) / nb) ** 2 / (nb - 1)
)
log_tcrit = stats.t.ppf(0.975, log_df)
log_welch = {
    "log_mean_diff": log_diff,
    "ratio_of_geometric_means": float(np.exp(log_diff)),
    "ratio_ci_low": float(np.exp(log_diff - log_tcrit * log_se)),
    "ratio_ci_high": float(np.exp(log_diff + log_tcrit * log_se)),
    "t": float(log_welch_tt.statistic),
    "df": float(log_df),
    "p": float(log_welch_tt.pvalue),
}

# ----------------------------------------------------------------------------
# Stratified bootstrap: CIs for effect sizes and robust estimates
# ----------------------------------------------------------------------------
boot_ids_a = rng.integers(0, na, size=(N_BOOT, na))
boot_ids_b = rng.integers(0, nb, size=(N_BOOT, nb))

boot_mean, boot_median, boot_trim, boot_g = (
    np.empty(N_BOOT),
    np.empty(N_BOOT),
    np.empty(N_BOOT),
    np.empty(N_BOOT),
)
boot_cles, boot_hl, boot_logratio, boot_varratio = (
    np.empty(N_BOOT),
    np.empty(N_BOOT),
    np.empty(N_BOOT),
    np.empty(N_BOOT),
)

# Pairwise-difference matrix for HL: rows = Control, cols = Stress
pair_diff = b[None, :] - a[:, None]  # (na, nb)

for i in range(N_BOOT):
    ia, ib = boot_ids_a[i], boot_ids_b[i]
    xa, xb = a[ia], b[ib]
    ma, mb = xa.mean(), xb.mean()
    va, vb = xa.var(ddof=1), xb.var(ddof=1)
    boot_mean[i] = mb - ma
    boot_median[i] = np.median(xb) - np.median(xa)
    boot_trim[i] = trimmed_mean(xb) - trimmed_mean(xa)
    sp_b = np.sqrt(
        ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
    )
    boot_g[i] = J * (mb - ma) / sp_b
    # superiority of resampled Stress over resampled Control
    boot_cles[i] = np.mean(
        (xb[:, None] > xa[None, :]) + 0.5 * (xb[:, None] == xa[None, :])
    )
    boot_hl[i] = np.median(pair_diff[np.ix_(ia, ib)])
    boot_logratio[i] = np.exp(np.mean(np.log(xb)) - np.mean(np.log(xa)))
    boot_varratio[i] = vb / va


def ci_percentile(arr: np.ndarray, alpha: float = 0.05):
    lo, hi = np.percentile(arr, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


boot_results = {}
for name, arr in [
    ("mean_diff", boot_mean),
    ("median_diff", boot_median),
    ("trimmed_mean_diff_20", boot_trim),
    ("hedges_g", boot_g),
    ("rank_biserial_r", 2 * boot_cles - 1),
    ("CLES_P_stress_gt_control", boot_cles),
    ("hodges_lehmann_shift", boot_hl),
    ("ratio_of_geometric_means", boot_logratio),
    ("variance_ratio_stress_over_control", boot_varratio),
]:
    lo, hi = ci_percentile(arr)
    boot_results[name] = {
        "estimate_observed": None,  # filled below
        "boot_mean": float(np.mean(arr)),
        "boot_se": float(np.std(arr, ddof=1)),
        "ci_low": lo,
        "ci_high": hi,
    }

boot_results["mean_diff"]["estimate_observed"] = mean_diff
boot_results["median_diff"]["estimate_observed"] = float(
    np.median(b) - np.median(a)
)
boot_results["trimmed_mean_diff_20"]["estimate_observed"] = yuen[
    "diff_stress_minus_control"
]
boot_results["hedges_g"]["estimate_observed"] = hedges_g
boot_results["rank_biserial_r"]["estimate_observed"] = r_rb_obs
boot_results["CLES_P_stress_gt_control"]["estimate_observed"] = cles_obs
boot_results["hodges_lehmann_shift"]["estimate_observed"] = hodges_lehmann(a, b)
boot_results["ratio_of_geometric_means"]["estimate_observed"] = log_welch[
    "ratio_of_geometric_means"
]
boot_results["variance_ratio_stress_over_control"]["estimate_observed"] = (
    assumptions["variance_ratio_stress_over_control"]
)

# ----------------------------------------------------------------------------
# Permutation tests (two-sided) for sensitivity: mean, median, trimmed mean, log mean
# ----------------------------------------------------------------------------
pooled = np.concatenate([a, b])
pooled_log = np.log(pooled)
perm_mean = np.empty(N_PERM)
perm_median = np.empty(N_PERM)
perm_trim = np.empty(N_PERM)
perm_logmean = np.empty(N_PERM)
for i in range(N_PERM):
    perm = rng.permutation(na + nb)
    pa, pb = pooled[perm[:na]], pooled[perm[na:]]
    perm_mean[i] = pb.mean() - pa.mean()
    perm_median[i] = np.median(pb) - np.median(pa)
    perm_trim[i] = trimmed_mean(pb) - trimmed_mean(pa)
    pla, plb = pooled_log[perm[:na]], pooled_log[perm[na:]]
    perm_logmean[i] = plb.mean() - pla.mean()


def perm_p(obs: float, dist: np.ndarray) -> float:
    return float((1 + np.sum(np.abs(dist) >= abs(obs))) / (N_PERM + 1))


perm_results = {
    "mean_diff": {
        "observed": mean_diff,
        "p_two_sided": perm_p(mean_diff, perm_mean),
    },
    "median_diff": {
        "observed": float(np.median(b) - np.median(a)),
        "p_two_sided": perm_p(float(np.median(b) - np.median(a)), perm_median),
    },
    "trimmed_mean_diff_20": {
        "observed": yuen["diff_stress_minus_control"],
        "p_two_sided": perm_p(
            yuen["diff_stress_minus_control"], perm_trim
        ),
    },
    "log_mean_diff": {
        "observed": log_diff,
        "p_two_sided": perm_p(log_diff, perm_logmean),
    },
}

# ----------------------------------------------------------------------------
# Assemble results
# ----------------------------------------------------------------------------
results = {
    "sample_sizes": {"Control": na, "Stress": nb},
    "descriptives": desc,
    "geometric_mean_95CI": geo_ci,
    "assumptions": assumptions,
    "welch_ttest_raw": welch,
    "student_ttest_raw": student,
    "mann_whitney": mwu_res,
    "yuen_trimmed_20": yuen,
    "log_welch": log_welch,
    "bootstrap_95CI": boot_results,
    "permutation_tests": perm_results,
    "settings": {
        "seed": SEED,
        "n_bootstrap": N_BOOT,
        "n_permutation": N_PERM,
    },
}

with open(OUT_DIR / "results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# ----------------------------------------------------------------------------
# Figure 1: paper-ready two-panel figure (raw scale and log scale)
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.3), gridspec_kw={"wspace": 0.32})
jitter_a = rng.uniform(-0.11, 0.11, size=na)
jitter_b = rng.uniform(-0.11, 0.11, size=nb)


def draw_panel(ax, mean_ci, mean_label, log_scale=False):
    # individual data points
    ax.scatter(
        1 + jitter_a,
        a,
        s=30,
        color=COL_CONTROL,
        alpha=0.80,
        edgecolors="white",
        linewidths=0.5,
        zorder=2,
    )
    ax.scatter(
        2 + jitter_b,
        b,
        s=30,
        color=COL_STRESS,
        alpha=0.80,
        edgecolors="white",
        linewidths=0.5,
        zorder=2,
    )
    # boxplots: median, IQR, whiskers 1.5*IQR (outliers not duplicated)
    bp = ax.boxplot(
        [a, b],
        positions=[1, 2],
        widths=0.34,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", linewidth=1.6),
        whiskerprops=dict(color="#333333", linewidth=1.0),
        capprops=dict(color="#333333", linewidth=1.0),
        boxprops=dict(linewidth=1.0, edgecolor="#333333"),
        zorder=3,
    )
    for patch, col in zip(bp["boxes"], [COL_CONTROL, COL_STRESS]):
        patch.set_facecolor(col)
        patch.set_alpha(0.14)

    # mean (or geometric mean) and 95% CI, offset to the right of each box
    for xpos, col, (est, lo, hi) in [
        (1.31, COL_CONTROL, mean_ci["Control"]),
        (2.31, COL_STRESS, mean_ci["Stress"]),
    ]:
        if log_scale:
            yerr = [[est - lo], [hi - est]]
        else:
            yerr = [[est - lo], [hi - est]]
        ax.errorbar(
            xpos,
            est,
            yerr=yerr,
            fmt="D",
            markersize=5.5,
            markerfacecolor="white",
            markeredgecolor="#111111",
            markeredgewidth=0.9,
            ecolor="#111111",
            elinewidth=1.2,
            capsize=3,
            capthick=1.1,
            zorder=5,
        )

    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"Control\n(n = {na})", f"Stress\n(n = {nb})"])
    ax.set_xlim(0.55, 2.58)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, color="#BBBBBB", alpha=0.8)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_ylabel("Cortisol (µg/dL)" + (" — log scale" if log_scale else ""))


# Panel A: raw scale, arithmetic mean with 95% t-based CI
mean_ci_raw = {}
for name, x in [("Control", a), ("Stress", b)]:
    n = len(x)
    m, se = np.mean(x), np.std(x, ddof=1) / np.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    mean_ci_raw[name] = (float(m), float(m - tc * se), float(m + tc * se))
draw_panel(axes[0], mean_ci_raw, "Arithmetic mean (95% CI)", log_scale=False)
axes[0].set_ylim(0, 60)
axes[0].set_yticks([0, 10, 20, 30, 40, 50, 60])
axes[0].set_title("A  Raw scale", loc="left", fontweight="bold")

# Panel B: log scale, geometric mean with 95% CI
geo_ci_plot = {
    name: (geo_ci[name]["geometric_mean"], geo_ci[name]["ci_low"], geo_ci[name]["ci_high"])
    for name in ["Control", "Stress"]
}
draw_panel(axes[1], geo_ci_plot, "Geometric mean (95% CI)", log_scale=True)
axes[1].set_yscale("log")
axes[1].set_ylim(1.15, 85)
axes[1].set_yticks([1.5, 2, 3, 5, 10, 20, 40, 60])
axes[1].get_yaxis().set_major_formatter(FormatStrFormatter("%g"))
axes[1].set_title("B  Log scale", loc="left", fontweight="bold")

# shared legend
legend_handles = [
    Line2D(
        [0], [0], marker="o", color="none", markerfacecolor="#555555",
        markeredgecolor="white", markersize=7, label="Individual observation (jittered)",
    ),
    Patch(
        facecolor="#888888", edgecolor="#333333", alpha=0.25,
        label="Box: median & IQR; whiskers: 1.5×IQR",
    ),
    Line2D(
        [0], [0], marker="D", color="#111111", markerfacecolor="white",
        markeredgecolor="#111111", markersize=6, linewidth=1.2,
        label="Diamond & error bars: mean (A) / geometric mean (B), 95% CI",
    ),
]
fig.legend(
    handles=legend_handles, loc="lower center", ncol=1, frameon=False,
    bbox_to_anchor=(0.5, -0.02), handletextpad=0.6, labelspacing=0.35,
)
fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.24)
fig.savefig(OUT_DIR / "figure1.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# Figure 2: diagnostics and bootstrap sensitivity
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.0))
fig.subplots_adjust(hspace=0.38, wspace=0.30, left=0.09, right=0.98, top=0.95, bottom=0.08)

# (a) QQ raw Control
ax = axes[0, 0]
stats.probplot(a, dist="norm", plot=ax)
ax.get_lines()[0].set_markerfacecolor(COL_CONTROL)
ax.get_lines()[0].set_markeredgecolor(COL_CONTROL)
ax.get_lines()[1].set_color("#333333")
ax.get_lines()[1].set_linewidth(1.0)
ax.set_title("", loc="center")
ax.set_title(
    f"A  Control, raw (Shapiro–Wilk p = {assumptions['shapiro_control_raw']['pvalue']:.2g})",
    loc="left", fontsize=10, fontweight="bold",
)
ax.set_xlabel("Theoretical quantiles")
ax.set_ylabel("Cortisol (µg/dL)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (b) QQ raw Stress
ax = axes[0, 1]
stats.probplot(b, dist="norm", plot=ax)
ax.get_lines()[0].set_markerfacecolor(COL_STRESS)
ax.get_lines()[0].set_markeredgecolor(COL_STRESS)
ax.get_lines()[1].set_color("#333333")
ax.get_lines()[1].set_linewidth(1.0)
ax.set_title("", loc="center")
ax.set_title(
    f"B  Stress, raw (Shapiro–Wilk p = {assumptions['shapiro_stress_raw']['pvalue']:.2g})",
    loc="left", fontsize=10, fontweight="bold",
)
ax.set_xlabel("Theoretical quantiles")
ax.set_ylabel("Cortisol (µg/dL)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (c) QQ log-transformed both groups
ax = axes[1, 0]
for x, col, lab in [(a, COL_CONTROL, "Control"), (b, COL_STRESS, "Stress")]:
    (osm, osr), (slope, intercept, r) = stats.probplot(np.log(x), dist="norm")
    ax.scatter(osm, osr, s=24, color=col, alpha=0.8, edgecolors="white",
               linewidths=0.4, label=lab)
    ax.plot(osm, slope * osm + intercept, color=col, linewidth=1.0, alpha=0.8)
ax.set_title("C  Log-transformed (Shapiro–Wilk p = 0.27 / 0.12)", loc="left",
             fontsize=10, fontweight="bold")
ax.set_xlabel("Theoretical quantiles")
ax.set_ylabel("ln(Cortisol)")
ax.legend(frameon=False, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (d) Bootstrap distributions of Stress - Control differences
ax = axes[1, 1]
bins = np.linspace(-2.5, 14, 55)
for arr, col, lab in [
    (boot_mean, "#111111", "Mean"),
    (boot_trim, "#7B3294", "20% trimmed mean"),
    (boot_median, COL_STRESS, "Median"),
]:
    ax.hist(arr, bins=bins, density=True, histtype="step", linewidth=1.6,
            color=col, label=lab)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    ax.axvline(lo, color=col, linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axvline(hi, color=col, linestyle=":", linewidth=1.0, alpha=0.8)
ax.axvline(0, color="#888888", linewidth=1.0)
ax.set_title("D  Bootstrap distributions (Stress − Control)", loc="left",
             fontsize=10, fontweight="bold")
ax.set_xlabel("Difference in cortisol (µg/dL)")
ax.set_ylabel("Bootstrap density")
ax.legend(frameon=False, loc="upper right", fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.savefig(OUT_DIR / "figure2.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# Print a compact summary
# ----------------------------------------------------------------------------
pd.set_option("display.width", 160)
print("=== Descriptives ===")
print(desc_table[["n", "mean", "sd", "median", "q1", "q3", "iqr", "min", "max",
                  "skewness", "excess_kurtosis", "geometric_mean"]].round(3))
print("\n=== Assumption checks ===")
print("Shapiro Control:", assumptions["shapiro_control_raw"])
print("Shapiro Stress :", assumptions["shapiro_stress_raw"])
print("Shapiro Control log:", assumptions["shapiro_control_log"])
print("Shapiro Stress  log:", assumptions["shapiro_stress_log"])
print("Levene mean-centered:", assumptions["levene_mean_centered"])
print("Levene median-centered:", assumptions["levene_median_centered"])
print("Fligner-Killeen:", assumptions["fligner_killeen"])
print("Variance ratio:", assumptions["variance_ratio_stress_over_control"])
print("Tukey outliers Control:", assumptions["tukey_outliers_control"])
print("Tukey outliers Stress:", assumptions["tukey_outliers_stress"])
print("\n=== Welch t (raw) ===", welch)
print("=== Student t ===", student)
print("=== Mann-Whitney ===", mwu_res)
print("=== Yuen 20% ===", yuen)
print("=== Log Welch ===", log_welch)
print("=== Bootstrap ===")
for k, v in boot_results.items():
    print(k, v)
print("=== Permutation ===", perm_results)
print("\nSaved outputs to:", OUT_DIR)
