# -*- coding: utf-8 -*-
"""
t11 | Two-group comparison with very small samples (n = 3 per group)
Control vs Drug on a continuous score.

Run:  D:/Miniconda/python.exe analysis.py
Reads: data.csv (same directory or path passed as argv[1])
Writes: figure1_group_comparison.png, figure2_permutation_null.png,
        results_summary.txt
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, "..", "..", "..", "tasks", "t11_small_n", "data.csv"
)
DATA = os.path.abspath(DATA)

RNG = np.random.default_rng(20261216)

# ----------------------------------------------------------------------------
# 1. Load data and descriptive statistics
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA)
df["group"] = df["group"].astype(str).str.strip()
df["score"] = pd.to_numeric(df["score"], errors="raise")
assert set(df["group"]) == {"Control", "Drug"}, df["group"].unique()
assert len(df) == 6 and df["score"].notna().all()

control = df.loc[df["group"] == "Control", "score"].to_numpy(float)
drug = df.loc[df["group"] == "Drug", "score"].to_numpy(float)
n1, n2 = len(control), len(drug)
assert n1 == 3 and n2 == 3

def desc(x):
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "median": float(np.median(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "q1": float(np.percentile(x, 25)),
        "q3": float(np.percentile(x, 75)),
        "sem": float(np.std(x, ddof=1) / np.sqrt(len(x))),
    }

d1, d2 = desc(control), desc(drug)
mean_diff = d2["mean"] - d1["mean"]  # Drug - Control
sd_pooled = np.sqrt(((n1 - 1) * d1["sd"] ** 2 + (n2 - 1) * d2["sd"] ** 2) /
                    (n1 + n2 - 2))
se_pooled = sd_pooled * np.sqrt(1 / n1 + 1 / n2)
se_welch = np.sqrt(d1["sd"] ** 2 / n1 + d2["sd"] ** 2 / n2)

# ----------------------------------------------------------------------------
# 2. Parametric tests (equal-variance and Welch)
# ----------------------------------------------------------------------------
t_student, p_student = stats.ttest_ind(drug, control, equal_var=True)
t_welch, p_welch = stats.ttest_ind(drug, control, equal_var=False)

df_student = n1 + n2 - 2
# Welch-Satterthwaite degrees of freedom
df_welch = (d1["sd"] ** 2 / n1 + d2["sd"] ** 2 / n2) ** 2 / (
    (d1["sd"] ** 2 / n1) ** 2 / (n1 - 1) + (d2["sd"] ** 2 / n2) ** 2 / (n2 - 1)
)
crit_student = stats.t.ppf(0.975, df_student)
crit_welch = stats.t.ppf(0.975, df_welch)
ci_student = (mean_diff - crit_student * se_pooled, mean_diff + crit_student * se_pooled)
ci_welch = (mean_diff - crit_welch * se_welch, mean_diff + crit_welch * se_welch)

# Effect sizes (small-sample corrected)
# Cohen's d using pooled SD (we report the sample-pooled-SD version and
# the Hedges correction explicitly).
d_cohen = mean_diff / sd_pooled
# 95% CI for d via the noncentral t distribution (invert the one-sample-style
# t test on the pooled-SD standardized difference)
from scipy import optimize as _optimize
_nc_lo = _optimize.brentq(
    lambda nc: stats.nct.cdf(abs(t_student), df_student, nc) - 0.975, 0, 50)
_nc_hi = _optimize.brentq(
    lambda nc: stats.nct.cdf(abs(t_student), df_student, nc) - 0.025, 0, 100)
_scale = np.sqrt(1 / n1 + 1 / n2)
d_ci = (_nc_lo * _scale, _nc_hi * _scale)
J = 1 - 3 / (4 * (n1 + n2 - 2) - 1)  # Hedges correction for df = 4
g_hedges = d_cohen * J
# Glass's delta (Control as reference)
glass_delta = mean_diff / d1["sd"]
# Nonparametric effect size: rank-biserial correlation from Mann-Whitney
# (positive = Drug tends to be higher)

# ----------------------------------------------------------------------------
# 3. Exact nonparametric tests
# ----------------------------------------------------------------------------
# Mann-Whitney U, exact two-sided
u_stat, p_mwu = stats.mannwhitneyu(drug, control, alternative="two-sided",
                                   method="exact")
# Rank-biserial correlation: r = 1 - 2U/(n1*n2) with U for Drug as group 1;
# r > 0 means Drug higher. (U here is U for drug; if drug higher, U is small.)
r_rb = 1 - 2 * u_stat / (n1 * n2)
# Flip sign so positive = Drug > Control (standardized mean-rank difference)
r_rb = -r_rb

# Exact permutation test over all C(6,3)=20 group label assignments
# Two-sided p = proportion of assignments with |mean diff| >= observed
all_scores = np.concatenate([control, drug])
N = len(all_scores)
obs_abs = abs(mean_diff)
perm_diffs = []
for idx_drug in itertools.combinations(range(N), n2):
    idx_drug = np.array(idx_drug)
    mask = np.ones(N, dtype=bool)
    mask[idx_drug] = False
    m_drug = all_scores[idx_drug].mean()
    m_ctrl = all_scores[mask].mean()
    perm_diffs.append(m_drug - m_ctrl)
perm_diffs = np.array(perm_diffs)
p_perm = float(np.mean(np.abs(perm_diffs) >= obs_abs - 1e-12))
n_perms = len(perm_diffs)
n_extreme = int(np.sum(np.abs(perm_diffs) >= obs_abs - 1e-12))
# One-sided exact p (Drug > Control)
p_perm_one = float(np.mean(perm_diffs >= mean_diff - 1e-12))

# Minimum attainable two-sided p from any exact 3-vs-3 label permutation
min_two_sided_perm_p = 2 / n_perms  # only all-smallest vs all-largest split is at least as extreme

# ----------------------------------------------------------------------------
# 4. Bootstrap (for illustration of instability; seed fixed)
# ----------------------------------------------------------------------------
B = 20000
boot_diffs = np.empty(B)
for i in range(B):
    s1 = RNG.choice(control, size=n1, replace=True)
    s2 = RNG.choice(drug, size=n2, replace=True)
    boot_diffs[i] = s2.mean() - s1.mean()
boot_ci = np.percentile(boot_diffs, [2.5, 97.5])
boot_p = 2 * min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0))
boot_p = min(boot_p, 1.0)
# Share of resamples with diff <= 0
boot_frac_le0 = float(np.mean(boot_diffs <= 0))

# ----------------------------------------------------------------------------
# 5. Assumption checks and sensitivity / reliability analyses
# ----------------------------------------------------------------------------
# Shapiro-Wilk (very low power with n=3; treat as descriptive)
sh_ctrl = stats.shapiro(control)
sh_drug = stats.shapiro(drug)
# Variance ratio F test (two-sided)
var_ratio = max(d1["sd"] ** 2 / d2["sd"] ** 2, d2["sd"] ** 2 / d1["sd"] ** 2)
df_num = n1 - 1 if d1["sd"] >= d2["sd"] else n2 - 1
df_den = n2 - 1 if d1["sd"] >= d2["sd"] else n1 - 1
p_var = 2 * (1 - stats.f.cdf(var_ratio, df_num, df_den))
p_var = min(p_var, 1.0)

# Leave-one-out sensitivity (drop one observation, recompute mean diff and
# Welch t p-value)
loo = []
labels_all = ["Control"] * n1 + ["Drug"] * n2
for i in range(N):
    keep = np.arange(N) != i
    g = [labels_all[j] for j in range(N) if keep[j]]
    s = all_scores[keep]
    c = s[[k for k, gg in enumerate(g) if gg == "Control"]]
    d = s[[k for k, gg in enumerate(g) if gg == "Drug"]]
    if len(c) >= 2 and len(d) >= 2:
        tt, pp = stats.ttest_ind(d, c, equal_var=False)
        loo.append({
            "dropped_group": labels_all[i],
            "dropped_value": float(all_scores[i]),
            "diff": float(d.mean() - c.mean()),
            "welch_p": float(pp),
        })
    else:
        loo.append({
            "dropped_group": labels_all[i],
            "dropped_value": float(all_scores[i]),
            "diff": float(d.mean() - c.mean()),
            "welch_p": None,
        })

# Robust descriptive: median difference
median_diff = d2["median"] - d1["median"]

# ----------------------------------------------------------------------------
# 6. Figures
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "savefig.dpi": 300,
    "figure.dpi": 150,
})

# --- Figure 1: individual data points + mean +/- SD, with both groups -------
fig, ax = plt.subplots(figsize=(4.6, 4.4))
rng_jit = np.random.default_rng(7)
colors = {"Control": "#4C72B0", "Drug": "#C44E52"}
offsets = {"Control": 0.0, "Drug": 1.0}

# Boxplot-style light background (median/IQR), no whiskers to avoid clutter
for gname, gvals in [("Control", control), ("Drug", drug)]:
    x0 = offsets[gname]
    q1, med, q3 = np.percentile(gvals, [25, 50, 75])
    ax.add_patch(plt.Rectangle((x0 - 0.28, q1), 0.56, q3 - q1,
                               facecolor=colors[gname], alpha=0.12,
                               edgecolor=colors[gname], linewidth=1.2, zorder=1))
    ax.plot([x0 - 0.28, x0 + 0.28], [med, med], color=colors[gname],
            lw=2.2, zorder=2)
    # Individual observations with slight horizontal jitter
    jitter = rng_jit.uniform(-0.12, 0.12, size=len(gvals))
    ax.scatter(x0 + jitter, gvals, s=55, color=colors[gname],
               edgecolor="white", linewidth=0.8, zorder=4)
    # Mean +/- SD
    ax.errorbar(x0, gvals.mean(), yerr=gvals.std(ddof=1), fmt="D",
                color="black", markersize=6, capsize=4, capthick=1.4,
                elinewidth=1.4, zorder=5)

ax.set_xticks([0, 1])
ax.set_xticklabels(["Control\n(n = 3)", "Drug\n(n = 3)"])
ax.set_xlim(-0.55, 1.55)
ymin = min(control.min(), drug.min()) - 1.2
ymax = max(control.max(), drug.max()) + 1.4
ax.set_ylim(ymin, ymax)
ax.set_ylabel("Score")
ax.set_title("Control vs Drug (n = 3 per group)", fontsize=12)
ax.text(0.5, 0.965,
         f"Mean difference = {mean_diff:.2f} (95% CI {ci_welch[0]:.2f} to {ci_welch[1]:.2f})\n"
         f"Welch t({df_welch:.1f}) = {t_welch:.2f}, p = {p_welch:.3f}; "
         f"exact permutation p = {p_perm:.3f}",
         transform=ax.transAxes, ha="center", va="top", fontsize=8.5,
         color="#222222")
# Legend note inside plot
from matplotlib.lines import Line2D
handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555",
           markersize=7, label="Individual"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor="black",
           markersize=6, label="Mean \u00b1 SD"),
    Line2D([0], [0], color="#555555", lw=2.2, label="Median (box: IQR)"),
]
ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figure1_group_comparison.png"),
            bbox_inches="tight", facecolor="white")
plt.close(fig)

# --- Figure 2: exact permutation null distribution -------------------------
# Every one of the 20 label assignments yields a distinct difference, so a
# stem plot (one stem per assignment) is clearer than a histogram.
uniq, counts = np.unique(np.round(perm_diffs, 6), return_counts=True)
is_extreme = np.abs(uniq) >= obs_abs - 1e-6
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for xval, cnt, ext in zip(uniq, counts, is_extreme):
    col = "#C44E52" if ext else "#7F9DB9"
    ax.vlines(xval, 0, cnt, color=col, lw=1.8, alpha=0.95, zorder=2)
    ax.scatter([xval], [cnt], color=col, s=26, zorder=3)
ax.set_ylim(0, max(counts) * 1.45)
ax.set_xlim(-5.0, 5.0)
ax.set_yticks([0, 1, 2])
ax.set_xlabel("Mean difference under random relabelling (Drug \u2212 Control)")
ax.set_ylabel("Number of label assignments")
ax.set_title("Exact permutation distribution (all 20 splits)", fontsize=11)
ax.annotate(f"observed\n{mean_diff:.2f}", xy=(mean_diff, 1.0),
            xytext=(3.15, 1.28), color="#C44E52", fontsize=8.5,
            ha="center", va="bottom",
            arrowprops=dict(arrowstyle="-", color="#C44E52", lw=1.0))
ax.text(-4.85, max(counts) * 1.40,
        f"Red: {n_extreme}/{n_perms} assignments as extreme as observed "
        f"(|diff| \u2265 {obs_abs:.2f})\nTwo-sided exact p = {n_extreme}/{n_perms} = {p_perm:.2f}",
        fontsize=8.5, va="top", ha="left")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figure2_permutation_null.png"),
            bbox_inches="tight", facecolor="white")
plt.close(fig)

# ----------------------------------------------------------------------------
# 7. Print and save summary
# ----------------------------------------------------------------------------
summary = {
    "descriptives": {"Control": d1, "Drug": d2},
    "mean_diff_drug_minus_control": float(mean_diff),
    "median_diff": float(median_diff),
    "student_t": {"t": float(t_student), "df": int(df_student),
                  "p": float(p_student),
                  "ci95": [float(x) for x in ci_student],
                  "se": float(se_pooled)},
    "welch_t": {"t": float(t_welch), "df": float(df_welch),
                "p": float(p_welch),
                "ci95": [float(x) for x in ci_welch],
                "se": float(se_welch)},
    "mann_whitney": {"U_drug": float(u_stat), "p_exact": float(p_mwu),
                     "rank_biserial": float(r_rb)},
    "exact_permutation": {"n_assignments": int(n_perms),
                          "n_extreme": int(n_extreme),
                          "p_two_sided": float(p_perm),
                          "p_one_sided": float(p_perm_one),
                          "min_attainable_two_sided_p": float(min_two_sided_perm_p)},
    "effect_sizes": {"cohen_d_pooled": float(d_cohen),
                     "cohen_d_ci95_nct": [float(x) for x in d_ci],
                     "hedges_g": float(g_hedges),
                     "hedges_J": float(J),
                     "glass_delta_control_ref": float(glass_delta),
                     "sd_pooled": float(sd_pooled)},
    "bootstrap": {"B": B, "ci95_percentile": [float(x) for x in boot_ci],
                  "p_two_sided_from_boot": float(boot_p),
                  "frac_diff_le_0": float(boot_frac_le0)},
    "assumptions": {
        "shapiro_control": {"W": float(sh_ctrl.statistic), "p": float(sh_ctrl.pvalue)},
        "shapiro_drug": {"W": float(sh_drug.statistic), "p": float(sh_drug.pvalue)},
        "variance_F": float(var_ratio), "p_variance": float(p_var),
    },
    "leave_one_out": loo,
}

with open(os.path.join(HERE, "results_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print(json.dumps(summary, indent=2, ensure_ascii=False))
print("\nFigures saved to:", HERE)
