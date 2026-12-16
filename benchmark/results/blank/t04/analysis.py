# -*- coding: utf-8 -*-
"""Paired before-after analysis (task t04).

Reads data.csv from the task directory, runs descriptive statistics,
Shapiro-Wilk normality test on paired differences, two-sided paired t-test
(with 95% CI and Cohen's dz), Wilcoxon signed-rank test as a nonparametric
robustness check, and produces a publication-ready figure.
"""

import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASK_DIR = r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t04_paired_before_after"
OUT_DIR = r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\blank\t04"
DATA_PATH = os.path.join(TASK_DIR, "data.csv")

os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["subject", "pre", "post"]).copy()
df["diff"] = df["post"] - df["pre"]  # negative = decrease after intervention
n = len(df)

pre = df["pre"].to_numpy(dtype=float)
post = df["post"].to_numpy(dtype=float)
diff = df["diff"].to_numpy(dtype=float)

# ---- Descriptives ----
def describe(x):
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "se": float(np.std(x, ddof=1) / np.sqrt(len(x))),
        "median": float(np.median(x)),
        "iqr": float(np.percentile(x, 75) - np.percentile(x, 25)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }

desc = {
    "pre": describe(pre),
    "post": describe(post),
    "diff_post_minus_pre": describe(diff),
}

# ---- Normality of differences ----
shapiro_stat, shapiro_p = stats.shapiro(diff)

# ---- Primary test: two-sided paired t-test ----
t_stat, t_p = stats.ttest_rel(post, pre)
df_t = n - 1
mean_diff = float(np.mean(diff))
sd_diff = float(np.std(diff, ddof=1))
se_diff = sd_diff / np.sqrt(n)
t_crit = stats.t.ppf(0.975, df_t)
ci95 = (mean_diff - t_crit * se_diff, mean_diff + t_crit * se_diff)
cohen_dz = mean_diff / sd_diff
# Hedges' g correction for small samples (paired design)
J = 1 - 3 / (4 * df_t - 1)
hedges_g = cohen_dz * J
# Exact two-sided p via t distribution (matches ttest_rel)
t_p_exact = 2 * stats.t.sf(abs(t_stat), df_t)

# ---- Robustness: Wilcoxon signed-rank test (exact, no ties/zeros present) ----
w_res = stats.wilcoxon(post, pre, alternative="two-sided", zero_method="wilcox", method="exact")
# rank-biserial correlation effect size
d_nz = diff[diff != 0]
ranks = stats.rankdata(np.abs(d_nz))
r_plus = ranks[d_nz > 0].sum()
r_minus = ranks[d_nz < 0].sum()
rank_biserial = float((r_plus - r_minus) / ranks.sum())

# Sign test (exact binomial) as additional robustness
n_pos = int(np.sum(diff > 0))
n_neg = int(np.sum(diff < 0))
sign_p = float(stats.binomtest(min(n_pos, n_neg), n_pos + n_neg, 0.5).pvalue)

# ---- Correlation between pre and post (descriptive) ----
r_pre_post, p_r = stats.pearsonr(pre, post)

# ---- Effect size CI (bootstrap) for mean difference ----
rng = np.random.default_rng(20261216)
boot = np.array([np.mean(rng.choice(diff, size=n, replace=True)) for _ in range(10000)])
boot_ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))

results = {
    "n": n,
    "descriptives": desc,
    "shapiro_wilk_diff": {"statistic": float(shapiro_stat), "p": float(shapiro_p)},
    "paired_t_test": {
        "t": float(t_stat),
        "df": int(df_t),
        "p_two_sided": float(t_p_exact),
        "mean_diff_post_minus_pre": mean_diff,
        "sd_diff": sd_diff,
        "se_diff": float(se_diff),
        "ci95_t": [float(ci95[0]), float(ci95[1])],
        "cohen_dz": float(cohen_dz),
        "hedges_g": float(hedges_g),
    },
    "wilcoxon_signed_rank": {
        "statistic": float(w_res.statistic),
        "p_two_sided": float(w_res.pvalue),
        "rank_biserial": rank_biserial,
    },
    "sign_test": {"n_post_gt_pre": n_pos, "n_post_lt_pre": n_neg, "p_two_sided": sign_p},
    "pearson_pre_post": {"r": float(r_pre_post), "p": float(p_r)},
    "bootstrap_ci_mean_diff": [boot_ci[0], boot_ci[1]],
    "n_decreased": int(np.sum(diff < 0)),
    "n_increased": int(np.sum(diff > 0)),
}

with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# ---- Figure: publication-ready (300 dpi, 2 panels) ----
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.dpi": 150,
})

fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Panel A: paired individual trajectories
ax = axes[0]
x = np.array([0, 1])
for i in range(n):
    color = "#B2182B" if diff[i] > 0 else "#2166AC"
    ax.plot(x, [pre[i], post[i]], color=color, alpha=0.35, linewidth=0.9, zorder=1)
    ax.scatter(x, [pre[i], post[i]], s=10, color=color, alpha=0.55, zorder=2)
# means with SD error bars
pre_m, pre_sd = pre.mean(), pre.std(ddof=1)
post_m, post_sd = post.mean(), post.std(ddof=1)
ax.errorbar(x, [pre_m, post_m], yerr=[pre_sd, post_sd], fmt="o-", color="black",
            markersize=5, linewidth=1.8, capsize=4, zorder=5, label=r"Mean $\pm$ SD")
ax.plot([], [], color="#B2182B", alpha=0.7, linewidth=1.2, label="Individual increase")
ax.plot([], [], color="#2166AC", alpha=0.7, linewidth=1.2, label="Individual decrease")
ax.set_xlim(-0.25, 1.25)
ax.set_xticks(x)
ax.set_xticklabels(["Pre", "Post"])
ax.set_ylabel("Score")
ax.set_title("A. Individual pre–post trajectories", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=8, loc="lower left")

# Panel B: distribution of paired differences
ax = axes[1]
ax.hist(diff, bins=np.arange(np.floor(diff.min() / 2) * 2, np.ceil(diff.max() / 2) * 2 + 2, 2),
        color="#91BFDB", edgecolor="white", linewidth=0.8, zorder=2)
ax.axvline(0, color="black", linestyle=":", linewidth=1.0, zorder=1)
ax.axvline(mean_diff, color="#B2182B", linestyle="-", linewidth=1.6, zorder=3)
ax.axvline(ci95[0], color="#B2182B", linestyle="--", linewidth=1.0, zorder=3)
ax.axvline(ci95[1], color="#B2182B", linestyle="--", linewidth=1.0, zorder=3)
# rug of individual differences
ax.plot(diff, np.full_like(diff, -0.35), "|", color="#333333", markersize=8, alpha=0.7)
counts, _ = np.histogram(diff, bins=np.arange(np.floor(diff.min() / 2) * 2, np.ceil(diff.max() / 2) * 2 + 2, 2))
ax.set_ylim(0, counts.max() * 1.35)
ax.set_xlabel("Difference (Post − Pre)")
ax.set_ylabel("Number of participants")
ax.set_title("B. Paired differences", loc="left", fontsize=11, fontweight="bold")
p_exp = int(np.floor(np.log10(t_p_exact)))
p_mant = t_p_exact / 10 ** p_exp
ax.annotate(
    f"Mean = {mean_diff:.2f}\n95% CI [{ci95[0]:.2f}, {ci95[1]:.2f}]\nPaired $t$({df_t}) = {t_stat:.2f}, $p = {p_mant:.2f} \\times 10^{{{p_exp}}}$",
    xy=(0.03, 0.97), xycoords="axes fraction", va="top", ha="left", fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.85),
)

fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(OUT_DIR, "figure1_paired_pre_post.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT_DIR, "figure1_paired_pre_post.pdf"), bbox_inches="tight")
plt.close(fig)

# ---- Console summary ----
print(json.dumps(results, indent=2, ensure_ascii=False))
