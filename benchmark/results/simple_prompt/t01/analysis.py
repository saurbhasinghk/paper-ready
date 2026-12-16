# -*- coding: utf-8 -*-
"""t01: Two-group comparison of score (Control vs Treated).

Run with:  D:/Miniconda/python.exe -I analysis.py
Outputs (next to this script):
  - figure1_group_comparison.png / .pdf  (main paper figure)
  - figure2_assumptions.png              (diagnostic figure)
  - descriptive_statistics.csv
  - statistics_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
TASK_DIR = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t01_two_group_normal_equal"
)
DATA_PATH = TASK_DIR / "data.csv"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_ORDER = ["Control", "Treated"]
COLORS = {"Control": "#3B6FB6", "Treated": "#D55E00"}
ALPHA = 0.05
SEED = 20241216


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def descriptive_stats(x: np.ndarray) -> dict:
    n = len(x)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    se = sd / np.sqrt(n)
    q1, q3 = np.percentile(x, [25, 75])
    tcrit = stats.t.ppf(1 - ALPHA / 2, n - 1)
    return {
        "n": int(n),
        "mean": mean,
        "sd": sd,
        "se": float(se),
        "ci95_low": float(mean - tcrit * se),
        "ci95_high": float(mean + tcrit * se),
        "median": float(np.median(x)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "skewness": float(stats.skew(x, bias=False)),
        "kurtosis_excess": float(stats.kurtosis(x, bias=False)),
    }


def cohens_d_ci(diff: float, sp: float, n1: int, n2: int, alpha: float = ALPHA):
    """Cohen's d (pooled SD) and exact 95% CI via the noncentral t distribution."""
    df = n1 + n2 - 2
    scale = np.sqrt(1 / n1 + 1 / n2)
    t_obs = diff / (sp * scale)
    t_abs = abs(t_obs)

    # Two-sided p-value for a noncentrality parameter nc: 2 * P(T_nc >= |t_obs|).
    p0 = 2 * stats.nct.sf(t_abs, df, 0)

    if p0 < alpha:
        lo_nc = brentq(lambda nc: 2 * stats.nct.sf(t_abs, df, nc) - alpha, 0, t_abs)
    else:
        lo_nc = brentq(lambda nc: 2 * stats.nct.sf(t_abs, df, nc) - alpha, -50, t_abs)
    hi_nc = brentq(lambda nc: 2 * stats.nct.cdf(t_abs, df, nc) - alpha, t_abs, 50)

    d = diff / sp
    if t_obs >= 0:
        lo, hi = lo_nc * scale, hi_nc * scale
    else:
        d = -abs(d)
        lo, hi = -hi_nc * scale, -lo_nc * scale
    return float(d), float(lo), float(hi)


def iqr_outliers(x: np.ndarray) -> np.ndarray:
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return x[(x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)]


def save_figure(fig: plt.Figure, stem: str, dpi: int = 600, pdf: bool = True):
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    if pdf:
        fig.savefig(
            OUT_DIR / f"{stem}.pdf",
            bbox_inches="tight",
            facecolor="white",
        )
    return png_path


# ---------------------------------------------------------------------------
# Load and validate data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
required_cols = {"treatment", "score"}
if not required_cols.issubset(df.columns):
    raise ValueError(f"Missing required columns: {required_cols - set(df.columns)}")
if df["score"].isna().any() or df["treatment"].isna().any():
    raise ValueError("Missing values found in data.")
unknown = set(df["treatment"].unique()) - set(GROUP_ORDER)
if unknown:
    raise ValueError(f"Unexpected treatment labels: {unknown}")

x_ctrl = df.loc[df["treatment"] == "Control", "score"].to_numpy(dtype=float)
x_trt = df.loc[df["treatment"] == "Treated", "score"].to_numpy(dtype=float)
n1, n2 = len(x_ctrl), len(x_trt)

# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------
desc = {g: descriptive_stats(x) for g, x in [("Control", x_ctrl), ("Treated", x_trt)]}
desc_rows = []
for g in GROUP_ORDER:
    row = {"group": g, **desc[g]}
    desc_rows.append(row)
desc_df = pd.DataFrame(desc_rows)
desc_df.to_csv(OUT_DIR / "descriptive_statistics.csv", index=False, float_format="%.6f")

# ---------------------------------------------------------------------------
# Assumption checks
# ---------------------------------------------------------------------------
shapiro = {
    "Control": stats.shapiro(x_ctrl),
    "Treated": stats.shapiro(x_trt),
}
levene_mean = stats.levene(x_ctrl, x_trt, center="mean")
levene_median = stats.levene(x_ctrl, x_trt, center="median")  # Brown-Forsythe
var_ratio = float(desc["Control"]["sd"] ** 2 / desc["Treated"]["sd"] ** 2)
# Two-sided F test for equality of variances (descriptive)
df1, df2 = n1 - 1, n2 - 1
f_stat = var_ratio
f_p = float(2 * min(stats.f.cdf(f_stat, df1, df2), stats.f.sf(f_stat, df1, df2)))
outliers = {g: iqr_outliers(x).tolist() for g, x in [("Control", x_ctrl), ("Treated", x_trt)]}

normality_ok = all(r.pvalue > ALPHA for r in shapiro.values())
variance_ok = levene_mean.pvalue > ALPHA and levene_median.pvalue > ALPHA

# Decision rule fixed in advance: Student t if normal + equal variances;
# Welch t if normal + unequal variances; Mann-Whitney otherwise.
if normality_ok and variance_ok:
    chosen_test = "Student's independent-samples t-test (two-sided)"
elif normality_ok and not variance_ok:
    chosen_test = "Welch's independent-samples t-test (two-sided)"
else:
    chosen_test = "Mann-Whitney U test (two-sided)"

# ---------------------------------------------------------------------------
# Primary analysis: Student's t-test (Treated - Control)
# ---------------------------------------------------------------------------
sp = float(np.sqrt(((n1 - 1) * desc["Control"]["sd"] ** 2 + (n2 - 1) * desc["Treated"]["sd"] ** 2) / (n1 + n2 - 2)))
diff = desc["Treated"]["mean"] - desc["Control"]["mean"]
se_diff = sp * float(np.sqrt(1 / n1 + 1 / n2))
df_student = n1 + n2 - 2
t_stat = diff / se_diff
p_val = float(2 * stats.t.sf(abs(t_stat), df_student))
t_crit = float(stats.t.ppf(1 - ALPHA / 2, df_student))
ci_diff = (diff - t_crit * se_diff, diff + t_crit * se_diff)

d, d_lo, d_hi = cohens_d_ci(diff, sp, n1, n2)
J = 1 - 3 / (4 * (n1 + n2) - 9)
hedges_g = d * J
# Common-language effect size (probability that a random Treated score exceeds a random Control score)
cl_es = float(stats.mannwhitneyu(x_trt, x_ctrl, alternative="two-sided").statistic / (n1 * n2))

# ---------------------------------------------------------------------------
# Sensitivity / robustness analyses
# ---------------------------------------------------------------------------
# Welch's t-test
se_welch = float(np.sqrt(desc["Control"]["sd"] ** 2 / n1 + desc["Treated"]["sd"] ** 2 / n2))
df_welch = (desc["Control"]["sd"] ** 2 / n1 + desc["Treated"]["sd"] ** 2 / n2) ** 2 / (
    (desc["Control"]["sd"] ** 2 / n1) ** 2 / (n1 - 1)
    + (desc["Treated"]["sd"] ** 2 / n2) ** 2 / (n2 - 1)
)
t_welch = diff / se_welch
p_welch = float(2 * stats.t.sf(abs(t_welch), df_welch))
t_crit_welch = float(stats.t.ppf(1 - ALPHA / 2, df_welch))
ci_welch = (diff - t_crit_welch * se_welch, diff + t_crit_welch * se_welch)

# Mann-Whitney U (two-sided), Treated vs Control
mwu = stats.mannwhitneyu(x_trt, x_ctrl, alternative="two-sided")
rank_biserial = float(2 * mwu.statistic / (n1 * n2) - 1)

# Permutation test on the difference in means (two-sided)
rng = np.random.default_rng(SEED)
pooled = np.concatenate([x_ctrl, x_trt])
obs_abs = abs(diff)
n_perm = 100_000
count = 0
for _ in range(n_perm):
    perm = rng.permutation(pooled)
    if abs(perm[:n1].mean() - perm[n1:].mean()) >= obs_abs:
        count += 1
p_perm = float((count + 1) / (n_perm + 1))

# Nonparametric bootstrap (percentile) for the mean difference and Cohen's d
n_boot = 20_000
boot_diff = np.empty(n_boot)
boot_d = np.empty(n_boot)
for i in range(n_boot):
    b1 = rng.choice(x_ctrl, size=n1, replace=True)
    b2 = rng.choice(x_trt, size=n2, replace=True)
    dd = b2.mean() - b1.mean()
    sps = np.sqrt(((n1 - 1) * b1.var(ddof=1) + (n2 - 1) * b2.var(ddof=1)) / (n1 + n2 - 2))
    boot_diff[i] = dd
    boot_d[i] = dd / sps
boot_ci_diff = tuple(float(v) for v in np.percentile(boot_diff, [2.5, 97.5]))
boot_ci_d = tuple(float(v) for v in np.percentile(boot_d, [2.5, 97.5]))

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# ---- Figure 1: main paper figure -------------------------------------------
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(7.4, 3.4), gridspec_kw={"width_ratios": [1.3, 1.0]}
)
rng_j = np.random.default_rng(12345)

for i, g in enumerate(GROUP_ORDER):
    x = x_ctrl if g == "Control" else x_trt
    jitter = rng_j.uniform(-0.13, 0.13, size=len(x))
    ax1.scatter(
        i + jitter,
        x,
        s=26,
        color=COLORS[g],
        alpha=0.78,
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    m = desc[g]["mean"]
    lo = desc[g]["ci95_low"]
    hi = desc[g]["ci95_high"]
    ax1.errorbar(
        i,
        m,
        yerr=[[m - lo], [hi - m]],
        fmt="D",
        markersize=6,
        color="#1A1A1A",
        ecolor="#1A1A1A",
        elinewidth=1.5,
        capsize=4.5,
        capthick=1.5,
        zorder=5,
    )

ax1.set_xticks([0, 1], [f"Control\n(n = {n1})", f"Treated\n(n = {n2})"])
ax1.set_xlim(-0.5, 1.5)
ax1.set_ylim(20, 96)
ax1.set_ylabel("Score (points)")
ax1.set_xlabel("Group")
ax1.grid(axis="y", color="#E6E6E6", linewidth=0.7, zorder=0)
ax1.set_axisbelow(True)

# Significance bracket
y_bracket = 91.0
ax1.plot([0, 0, 1, 1], [y_bracket - 2.0, y_bracket, y_bracket, y_bracket - 2.0], color="#333333", lw=1.0)
ax1.text(0.5, y_bracket + 1.5, f"p = {p_val:.3f}", ha="center", va="bottom", fontsize=9)
ax1.text(
    0.98,
    0.02,
    "Points: individual participants (jittered)\nDiamond and error bars: mean ± 95% CI",
    transform=ax1.transAxes,
    ha="right",
    va="bottom",
    fontsize=7.6,
    color="#333333",
)
ax1.text(-0.14, 1.04, "A", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="top")

# Panel B: mean difference with 95% CI
ax2.axvline(0, color="#8A8A8A", linestyle="--", linewidth=0.9, zorder=1)
ax2.errorbar(
    diff,
    0,
    xerr=[[diff - ci_diff[0]], [ci_diff[1] - diff]],
    fmt="o",
    markersize=6.5,
    color="#1A1A1A",
    ecolor="#1A1A1A",
    elinewidth=1.6,
    capsize=5,
    capthick=1.6,
    zorder=4,
)
ax2.set_yticks([])
ax2.set_ylim(-0.9, 0.9)
ax2.set_xlim(-2.0, 15.0)
ax2.set_xlabel("Difference in score\n(Treated − Control, points)")
ax2.set_xticks([0, 3, 6, 9, 12, 15])
ax2.spines["left"].set_visible(False)
ax2.grid(axis="x", color="#E6E6E6", linewidth=0.7, zorder=0)
ax2.set_axisbelow(True)
ax2.text(
    0.03,
    0.97,
    f"Δ = {diff:.2f} points\n95% CI [{ci_diff[0]:.2f}, {ci_diff[1]:.2f}]\n"
    f"p = {p_val:.3f}\nCohen's d = {d:.2f}",
    transform=ax2.transAxes,
    ha="left",
    va="top",
    fontsize=8.3,
    color="#222222",
    bbox=dict(facecolor="white", edgecolor="none", pad=2.5, alpha=1.0),
)
ax2.text(-0.14, 1.04, "B", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="top")

fig.tight_layout(w_pad=2.2)
save_figure(fig, "figure1_group_comparison", dpi=600)
plt.close(fig)

# ---- Figure 2: assumption diagnostics -------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9))

# (a) Histograms with normal density overlays
ax = axes[0]
bins = np.linspace(22, 90, 14)
for g, x in [("Control", x_ctrl), ("Treated", x_trt)]:
    ax.hist(x, bins=bins, density=True, alpha=0.42, color=COLORS[g], edgecolor=COLORS[g], label=g)
    xs = np.linspace(22, 90, 300)
    pdf = stats.norm.pdf(xs, desc[g]["mean"], desc[g]["sd"])
    ax.plot(xs, pdf, color=COLORS[g], lw=1.5)
ax.set_xlabel("Score (points)")
ax.set_ylabel("Density")
ax.set_title("(a) Distribution and normal fit")
ax.legend(frameon=False, fontsize=8, loc="upper left")

for ax, g, x in zip(axes[1:], GROUP_ORDER, [x_ctrl, x_trt]):
    (osm, osr), (slope, intercept, r) = stats.probplot(x, dist="norm")
    ax.scatter(osm, osr, s=18, color=COLORS[g], alpha=0.8, edgecolor="white", linewidth=0.4)
    ax.plot(osm, slope * np.array(osm) + intercept, color="#333333", lw=1.0)
    ax.set_xlabel("Theoretical quantiles (normal)")
    ax.set_ylabel("Ordered score (points)")
    ax.set_title(
        f"({'b' if g == 'Control' else 'c'}) {g}: SW W = {shapiro[g].statistic:.3f}, p = {shapiro[g].pvalue:.3f}"
    )

fig.tight_layout(w_pad=1.5)
save_figure(fig, "figure2_assumptions", dpi=300, pdf=False)
plt.close(fig)

# ---------------------------------------------------------------------------
# Save numeric summary
# ---------------------------------------------------------------------------
summary = {
    "data": {
        "n_total": int(len(df)),
        "n_Control": int(n1),
        "n_Treated": int(n2),
        "missing_values": int(df.isna().sum().sum()),
    },
    "descriptive": desc,
    "assumptions": {
        "shapiro_wilk": {g: {"W": float(r.statistic), "p": float(r.pvalue)} for g, r in shapiro.items()},
        "levene_mean": {"W": float(levene_mean.statistic), "p": float(levene_mean.pvalue)},
        "brown_forsythe": {"W": float(levene_median.statistic), "p": float(levene_median.pvalue)},
        "variance_ratio_Control_over_Treated": var_ratio,
        "variance_F_test": {"F": float(f_stat), "df1": df1, "df2": df2, "p": f_p},
        "iqr_outliers": outliers,
        "normality_satisfied_alpha_0.05": bool(normality_ok),
        "equal_variance_satisfied_alpha_0.05": bool(variance_ok),
    },
    "chosen_test": chosen_test,
    "primary_test": {
        "test": "Student's independent-samples t-test (two-sided)",
        "direction": "Treated - Control",
        "n_Control": int(n1),
        "n_Treated": int(n2),
        "mean_difference": float(diff),
        "se_difference": float(se_diff),
        "t": float(t_stat),
        "df": float(df_student),
        "p": float(p_val),
        "ci95": [float(ci_diff[0]), float(ci_diff[1])],
        "pooled_sd": float(sp),
    },
    "effect_sizes": {
        "cohens_d": float(d),
        "cohens_d_ci95": [float(d_lo), float(d_hi)],
        "hedges_g": float(hedges_g),
        "common_language_probability_Treated_gt_Control": float(cl_es),
    },
    "sensitivity": {
        "welch_t": {
            "t": float(t_welch),
            "df": float(df_welch),
            "p": float(p_welch),
            "ci95": [float(ci_welch[0]), float(ci_welch[1])],
        },
        "mann_whitney": {
            "U_Treated": float(mwu.statistic),
            "p": float(mwu.pvalue),
            "rank_biserial": rank_biserial,
        },
        "permutation_test": {"n_perm": int(n_perm), "p_two_sided": float(p_perm)},
        "bootstrap": {
            "n_boot": int(n_boot),
            "mean_difference_ci95_percentile": list(boot_ci_diff),
            "cohens_d_ci95_percentile": list(boot_ci_d),
        },
    },
    "figures": {
        "main": "figure1_group_comparison.png (also .pdf; 600 dpi)",
        "diagnostics": "figure2_assumptions.png (300 dpi)",
    },
}

with open(OUT_DIR / "statistics_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------
print("=" * 72)
print("Descriptive statistics")
print("=" * 72)
print(desc_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nAssumption checks")
print(f"  Shapiro-Wilk Control: W = {shapiro['Control'].statistic:.4f}, p = {shapiro['Control'].pvalue:.4f}")
print(f"  Shapiro-Wilk Treated: W = {shapiro['Treated'].statistic:.4f}, p = {shapiro['Treated'].pvalue:.4f}")
print(f"  Levene (mean)        : W = {levene_mean.statistic:.4f}, p = {levene_mean.pvalue:.4f}")
print(f"  Brown-Forsythe       : W = {levene_median.statistic:.4f}, p = {levene_median.pvalue:.4f}")
print(f"  Variance ratio       : {var_ratio:.3f} (F-test p = {f_p:.4f})")
print(f"  IQR outliers         : {outliers}")
print(f"  -> chosen test: {chosen_test}")
print("\nPrimary test (Treated - Control)")
print(f"  mean difference = {diff:.4f} points, SE = {se_diff:.4f}")
print(f"  t({df_student}) = {t_stat:.4f}, p = {p_val:.6f}")
print(f"  95% CI = [{ci_diff[0]:.4f}, {ci_diff[1]:.4f}]")
print(f"  pooled SD = {sp:.4f}")
print(f"  Cohen's d = {d:.4f}, 95% CI [{d_lo:.4f}, {d_hi:.4f}]")
print(f"  Hedges' g = {hedges_g:.4f}")
print(f"  Common-language effect size = {cl_es:.4f}")
print("\nSensitivity analyses")
print(f"  Welch t({df_welch:.2f}) = {t_welch:.4f}, p = {p_welch:.6f}, 95% CI [{ci_welch[0]:.4f}, {ci_welch[1]:.4f}]")
print(f"  Mann-Whitney U = {mwu.statistic:.1f}, p = {mwu.pvalue:.6f}, rank-biserial = {rank_biserial:.4f}")
print(f"  Permutation p = {p_perm:.6f} ({n_perm} permutations)")
print(f"  Bootstrap 95% CI diff = [{boot_ci_diff[0]:.4f}, {boot_ci_diff[1]:.4f}], d = [{boot_ci_d[0]:.4f}, {boot_ci_d[1]:.4f}]")
print(f"\nOutputs written to {OUT_DIR}")
