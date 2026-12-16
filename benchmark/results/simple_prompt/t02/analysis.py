# -*- coding: utf-8 -*-
"""
t02 | Two-group comparison with unequal variances (Control vs Drug, biomarker)

Primary analysis : Welch's two-sample t-test (two-sided), because the two
                   groups differ strongly in variance and sample size.
Assumption checks: Shapiro-Wilk, Levene (mean / median), Fligner-Killeen,
                   Bartlett, IQR outlier rule, QQ plots.
Effect sizes     : mean difference (Welch 95% CI), Hedges' g, Glass's delta,
                   probability of superiority; bootstrap percentile CIs.
Sensitivity      : Student's t, Yuen's trimmed t (10% / 20%), Welch t on
                   log scale, exact Mann-Whitney U, permutation test.

Outputs (written next to this script):
  figure1_main.png / .pdf          publication-ready primary figure
  figure2_diagnostics.png / .pdf   normality diagnostics (QQ plots)
  results_summary.txt              numeric summary used for report.md

Run:  D:/Miniconda/python.exe analysis.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
TASK_DIR = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t02_two_group_unequal_var"
)
DATA_PATH = TASK_DIR / "data.csv"
OUT_DIR = Path(__file__).resolve().parent

GROUPS = ["Control", "Drug"]
COLORS = {"Control": "#3B6FA0", "Drug": "#C8633B"}
ALPHA = 0.05
N_BOOT = 50_000
N_PERM = 20_000
SEED = 20261216

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    }
)


def fmt_p(p: float) -> str:
    """Compact p-value formatting for text annotations."""
    if p < 0.001:
        return f"{p:.2e}"
    return f"{p:.4f}"


# --------------------------------------------------------------------------- #
# 1. Load and validate data
# --------------------------------------------------------------------------- #
df = pd.read_csv(DATA_PATH)
assert list(df.columns) == ["group", "biomarker"], df.columns.tolist()
assert set(df["group"].unique()) == set(GROUPS)
assert df["biomarker"].notna().all()
assert not df.duplicated().any()

# Clean text labels defensively (strip whitespace) without altering values.
df["group"] = df["group"].astype(str).str.strip()
df["biomarker"] = pd.to_numeric(df["biomarker"], errors="raise")

data = {g: df.loc[df["group"] == g, "biomarker"].to_numpy(float) for g in GROUPS}
c, d = data["Control"], data["Drug"]
n1, n2 = len(c), len(d)
m1, m2 = c.mean(), d.mean()
s1, s2 = c.std(ddof=1), d.std(ddof=1)
se1, se2 = s1 / np.sqrt(n1), s2 / np.sqrt(n2)
med1, med2 = np.median(c), np.median(d)
q1c, q3c = np.percentile(c, [25, 75])
q1d, q3d = np.percentile(d, [25, 75])
tcrit1 = stats.t.ppf(0.975, n1 - 1)
tcrit2 = stats.t.ppf(0.975, n2 - 1)
mean_ci1 = (m1 - tcrit1 * se1, m1 + tcrit1 * se1)
mean_ci2 = (m2 - tcrit2 * se2, m2 + tcrit2 * se2)

# --------------------------------------------------------------------------- #
# 2. Assumption checks
# --------------------------------------------------------------------------- #
shapiro_c = stats.shapiro(c)
shapiro_d = stats.shapiro(d)
levene_mean = stats.levene(c, d, center="mean")
levene_med = stats.levene(c, d, center="median")  # Brown-Forsythe
fligner = stats.fligner(c, d)
bartlett = stats.bartlett(c, d)

var_ratio = s2**2 / s1**2
sd_ratio = s2 / s1

outliers = {}
for g, x in data.items():
    q1, q3 = np.percentile(x, [25, 75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    outliers[g] = x[(x < lo) | (x > hi)]

# --------------------------------------------------------------------------- #
# 3. Primary test: Welch's t-test + effect sizes
# --------------------------------------------------------------------------- #
welch = stats.ttest_ind(c, d, equal_var=False, alternative="two-sided")
diff = m2 - m1  # Drug - Control
se_welch = np.sqrt(s1**2 / n1 + s2**2 / n2)
df_welch = (s1**2 / n1 + s2**2 / n2) ** 2 / (
    (s1**2 / n1) ** 2 / (n1 - 1) + (s2**2 / n2) ** 2 / (n2 - 1)
)
tcrit_w = stats.t.ppf(1 - ALPHA / 2, df_welch)
diff_ci = (diff - tcrit_w * se_welch, diff + tcrit_w * se_welch)

# Effect sizes (Drug - Control; positive = higher in Drug)
sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
cohen_d = diff / sp
J = 1 - 3 / (4 * (n1 + n2) - 9)  # small-sample bias correction
hedges_g = cohen_d * J
glass_delta = diff / s2  # control SD is the reference here; also report SD1 version
glass_delta_ctrl_sd = diff / s1

# Student's t for comparison
student = stats.ttest_ind(c, d, equal_var=True, alternative="two-sided")

# Nonparametric / robustness checks
mwu_exact = stats.mannwhitneyu(c, d, alternative="two-sided", method="exact")
yuen_10 = stats.ttest_ind(c, d, equal_var=False, trim=0.1)
yuen_20 = stats.ttest_ind(c, d, equal_var=False, trim=0.2)
log_welch = stats.ttest_ind(np.log(c), np.log(d), equal_var=False)
prob_superiority = 1 - mwu_exact.statistic / (n1 * n2)  # P(Drug > Control) + 0.5 ties

# Bootstrap (within-group resampling, percentile CI) for difference and effect sizes
rng = np.random.default_rng(SEED)
bc = rng.choice(c, size=(N_BOOT, n1), replace=True)
bd = rng.choice(d, size=(N_BOOT, n2), replace=True)
mc, md = bc.mean(axis=1), bd.mean(axis=1)
vc, vd = bc.var(axis=1, ddof=1), bd.var(axis=1, ddof=1)
sp_b = np.sqrt(((n1 - 1) * vc + (n2 - 1) * vd) / (n1 + n2 - 2))
boot_diff = md - mc
boot_g = boot_diff / sp_b * J
boot_glass = boot_diff / bd.std(axis=1, ddof=1)


def pct_ci(x: np.ndarray) -> tuple[float, float]:
    return tuple(np.percentile(x, [2.5, 97.5]))


diff_ci_boot = pct_ci(boot_diff)
g_ci = pct_ci(boot_g)
glass_ci = pct_ci(boot_glass)

# Permutation test on the difference in raw means (equal-label exchangeability).
# NOTE: with strongly unequal variances this null is not the Welch null; reported
# only as a sensitivity check.
rng_perm = np.random.default_rng(SEED + 1)
pooled = np.concatenate([c, d])
perm = rng_perm.permuted(np.tile(pooled, (N_PERM, 1)), axis=1)
perm_diff = perm[:, n1:].mean(axis=1) - perm[:, :n1].mean(axis=1)
p_perm = (np.sum(np.abs(perm_diff) >= abs(diff)) + 1) / (N_PERM + 1)

# --------------------------------------------------------------------------- #
# 4. Figures
# --------------------------------------------------------------------------- #
# ---- Figure 1: individual data points + mean and 95% CI ------------------ #
fig, ax = plt.subplots(figsize=(3.7, 3.5))
xpos = {"Control": 0.0, "Drug": 1.0}
jitter_rng = np.random.default_rng(7)

for g in GROUPS:
    x = data[g]
    xi = xpos[g]
    jitter = jitter_rng.uniform(-0.11, 0.11, size=len(x))
    ax.scatter(
        xi + jitter,
        x,
        s=26,
        color=COLORS[g],
        alpha=0.78,
        edgecolor="white",
        linewidth=0.6,
        zorder=2,
    )
    mean = x.mean()
    se = x.std(ddof=1) / np.sqrt(len(x))
    tc = stats.t.ppf(0.975, len(x) - 1)
    ax.errorbar(
        xi,
        mean,
        yerr=tc * se,
        fmt="o",
        markerfacecolor="white",
        markeredgecolor="black",
        markersize=6.5,
        ecolor="black",
        elinewidth=1.25,
        capsize=4,
        capthick=1.2,
        zorder=5,
    )

# Significance bracket and annotation
y_data_max = df["biomarker"].max()
y_bracket = y_data_max + 1.4
y_text = y_bracket + 1.0
ax.plot(
    [xpos["Control"], xpos["Control"], xpos["Drug"], xpos["Drug"]],
    [y_bracket - 0.45, y_bracket, y_bracket, y_bracket - 0.45],
    color="0.25",
    lw=0.9,
    zorder=1,
)
ax.text(
    0.5,
    y_text,
    f"Welch's t({df_welch:.1f}) = {abs(welch.statistic):.2f}\n"
    f"p < 0.001; Hedges' g = {hedges_g:.2f}",
    ha="center",
    va="bottom",
    fontsize=7.5,
    color="0.15",
)

ax.set_xticks([0, 1])
ax.set_xticklabels([f"Control\n(n = {n1})", f"Drug\n(n = {n2})"])
ax.set_xlim(-0.48, 1.48)
ax.set_ylim(11.0, y_text + 3.6)
ax.set_ylabel("Biomarker level (a.u.)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="both", width=0.8)

legend_handles = [
    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markerfacecolor="0.55",
        markeredgecolor="white",
        markersize=5.5,
        label="Individual participant",
    ),
    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="-",
        markerfacecolor="white",
        markeredgecolor="black",
        color="black",
        markersize=6,
        linewidth=1.1,
        label="Mean \u00b1 95% CI",
    ),
]
ax.legend(
    handles=legend_handles,
    loc="lower left",
    frameon=False,
    fontsize=7.2,
    handletextpad=0.5,
    borderaxespad=0.3,
)
fig.savefig(OUT_DIR / "figure1_main.png")
fig.savefig(OUT_DIR / "figure1_main.pdf")
plt.close(fig)

# ---- Figure 2: QQ plots (normality diagnostics) -------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=False)
sw = {"Control": shapiro_c, "Drug": shapiro_d}
for ax, g in zip(axes, GROUPS):
    x = data[g]
    (osm, osr), (slope, intercept, _r) = stats.probplot(x, dist="norm")
    ax.scatter(
        osm,
        osr,
        s=17,
        color=COLORS[g],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.4,
        zorder=3,
    )
    xx = np.linspace(osm.min(), osm.max(), 100)
    ax.plot(xx, intercept + slope * xx, color="0.25", lw=0.9, ls="--", zorder=2)
    ax.set_title(
        f"{g} (n = {len(x)})\nShapiro\u2013Wilk W = {sw[g].statistic:.2f}, "
        f"p = {sw[g].pvalue:.2f}",
        fontsize=8.2,
    )
    ax.set_xlabel("Theoretical normal quantiles")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
axes[0].set_ylabel("Observed biomarker (a.u.)")
fig.tight_layout(w_pad=1.5)
fig.savefig(OUT_DIR / "figure2_diagnostics.png")
fig.savefig(OUT_DIR / "figure2_diagnostics.pdf")
plt.close(fig)

# --------------------------------------------------------------------------- #
# 5. Numeric summary (stdout + results_summary.txt)
# --------------------------------------------------------------------------- #
lines: list[str] = []
add = lines.append
add("=" * 72)
add("t02 | Control vs Drug: biomarker")
add("=" * 72)
add(f"Total N = {len(df)} | Control n = {n1} | Drug n = {n2}")
add(f"Missing values = {int(df.isna().sum().sum())} | Duplicate rows = {int(df.duplicated().sum())}")
add("")
add("-- Descriptive statistics --")
for g, x in data.items():
    q1, q3 = np.percentile(x, [25, 75])
    add(
        f"{g:8s} n={len(x):2d} mean={x.mean():.3f} sd={x.std(ddof=1):.3f} "
        f"se={x.std(ddof=1)/np.sqrt(len(x)):.3f} median={np.median(x):.3f} "
        f"Q1={q1:.3f} Q3={q3:.3f} IQR={q3-q1:.3f} min={x.min():.2f} max={x.max():.2f} "
        f"skew={stats.skew(x):.3f} kurtosis={stats.kurtosis(x):.3f}"
    )
add(f"Control mean 95% CI (t, df={n1-1}): [{mean_ci1[0]:.3f}, {mean_ci1[1]:.3f}]")
add(f"Drug    mean 95% CI (t, df={n2-1}): [{mean_ci2[0]:.3f}, {mean_ci2[1]:.3f}]")
add(f"Mean difference (Drug - Control) = {diff:.3f} | ratio = {m2/m1:.3f} "
    f"(+{(m2/m1-1)*100:.1f}%)")
add(f"Median difference (Drug - Control) = {med2-med1:.3f}")
add("")
add("-- Assumption checks --")
add(f"Shapiro-Wilk Control: W = {shapiro_c.statistic:.4f}, p = {shapiro_c.pvalue:.4f}")
add(f"Shapiro-Wilk Drug   : W = {shapiro_d.statistic:.4f}, p = {shapiro_d.pvalue:.4f}")
add(f"Levene (mean)       : F = {levene_mean.statistic:.3f}, p = {levene_mean.pvalue:.5f}")
add(f"Brown-Forsythe      : F = {levene_med.statistic:.3f}, p = {levene_med.pvalue:.5f}")
add(f"Fligner-Killeen     : chi2 = {fligner.statistic:.3f}, p = {fligner.pvalue:.5f}")
add(f"Bartlett            : chi2 = {bartlett.statistic:.3f}, p = {bartlett.pvalue:.2e}")
add(f"Variance ratio (Drug/Control) = {var_ratio:.2f}; SD ratio = {sd_ratio:.2f}")
add(f"IQR-rule outliers: Control={list(outliers['Control'])}, Drug={list(outliers['Drug'])}")
add("")
add("-- Primary test: Welch's t-test (two-sided) --")
add(f"t = {welch.statistic:.4f}, df = {df_welch:.2f}, p = {welch.pvalue:.6g}")
add(f"Mean difference = {diff:.3f}, SE = {se_welch:.3f}, 95% CI = [{diff_ci[0]:.3f}, {diff_ci[1]:.3f}]")
add(f"Bootstrap 95% CI for mean difference = [{diff_ci_boot[0]:.3f}, {diff_ci_boot[1]:.3f}]")
add("")
add("-- Effect sizes (Drug - Control) --")
add(f"Cohen's d (uncorrected) = {cohen_d:.3f}")
add(f"Hedges' g = {hedges_g:.3f}, bootstrap 95% CI = [{g_ci[0]:.3f}, {g_ci[1]:.3f}]")
add(f"Glass's delta (SD_ref = Drug SD) = {glass_delta:.3f}, bootstrap 95% CI = [{glass_ci[0]:.3f}, {glass_ci[1]:.3f}]")
add(f"Glass's delta (SD_ref = Control SD) = {glass_delta_ctrl_sd:.3f}")
add(f"Probability of superiority P(Drug > Control) = {prob_superiority:.3f}")
add("")
add("-- Sensitivity analyses --")
add(f"Student's t (equal variance): t = {student.statistic:.4f}, df = {n1+n2-2}, p = {student.pvalue:.5f}")
add(f"Yuen trimmed t (10%): t = {yuen_10.statistic:.3f}, df = {yuen_10.df:.2f}, p = {yuen_10.pvalue:.5f}")
add(f"Yuen trimmed t (20%): t = {yuen_20.statistic:.3f}, df = {yuen_20.df:.2f}, p = {yuen_20.pvalue:.5f}")
add(f"Welch t on log scale : t = {log_welch.statistic:.3f}, df = {log_welch.df:.2f}, p = {log_welch.pvalue:.5f}")
add(f"Mann-Whitney U (exact): U = {mwu_exact.statistic:.1f}, p = {mwu_exact.pvalue:.5f}")
add(f"Permutation test on mean difference: p = {p_perm:.5f} "
    f"(NOTE: exchangeability null is questionable under unequal variances)")
add("")
add("-- Outputs --")
add("figure1_main.png / figure1_main.pdf")
add("figure2_diagnostics.png / figure2_diagnostics.pdf")

summary = "\n".join(lines)
print(summary)
(OUT_DIR / "results_summary.txt").write_text(summary + "\n", encoding="utf-8")
