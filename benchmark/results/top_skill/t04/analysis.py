# -*- coding: utf-8 -*-
"""
t04 | Paired before-after analysis (same subjects measured pre and post).

Primary analysis : two-sided paired-samples t-test on within-person differences
                   (post - pre), with Cohen's d_z and exact noncentral-t 95% CI.
Assumption checks: Shapiro-Wilk on differences (plus pre/post marginals),
                   IQR / z-score outlier screen, skewness/kurtosis, Q-Q inspection.
Sensitivity      : exact Wilcoxon signed-rank test (+ rank-biserial correlation),
                   exact sign-flip permutation test, minimum detectable effect
                   (noncentral-t, n=20, alpha=.05, power=.80).
Exploratory      : correlation of baseline score with change (regression-to-mean check).

Outputs (next to this script):
  figure1.png / figure1.pdf  - publication-ready two-panel figure
  results.json               - machine-readable results
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_PATH = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t04_paired_before_after\data.csv"
)
OUTDIR = HERE
OUTDIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def cohens_dz_ci(d: np.ndarray, confidence: float = 0.95):
    """Cohen's d_z = mean(d)/sd(d) with exact CI via the noncentral t.

    t_obs = d_z * sqrt(n) follows a noncentral t with df = n - 1 and
    noncentrality delta = d_z * sqrt(n). Invert that distribution for delta.
    """
    n = len(d)
    dz = d.mean() / d.std(ddof=1)
    t_obs = dz * np.sqrt(n)

    def solve_ncp(prob: float) -> float:
        f = lambda ncp: stats.nct.cdf(t_obs, n - 1, ncp) - prob
        return optimize.brentq(f, -15.0, 15.0)

    lo = solve_ncp(1 - (1 - confidence) / 2) / np.sqrt(n)
    hi = solve_ncp((1 - confidence) / 2) / np.sqrt(n)
    return dz, lo, hi


def paired_power(delta_dz: float, n: int, alpha: float = 0.05) -> float:
    """Two-sided power of a paired t-test for a given standardized effect d_z."""
    dfree = n - 1
    tcrit = stats.t.ppf(1 - alpha / 2, dfree)
    ncp = delta_dz * np.sqrt(n)
    pdf = lambda x: stats.nct.pdf(x, dfree, ncp)
    upper = integrate.quad(pdf, tcrit, np.inf, limit=200)[0]
    lower = integrate.quad(pdf, -np.inf, -tcrit, limit=200)[0]
    return float(upper + lower)


def exact_sign_flip_p(d: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p-value over all 2^n patterns."""
    n = len(d)
    obs = abs(d.mean())
    total = 1 << n
    chunk = 1 << 16
    idx = np.arange(n)
    base = np.arange(chunk)
    hits = 0
    for start in range(0, total, chunk):
        m = min(chunk, total - start)
        bits = (start + base[:m])[:, None]
        signs = 1 - 2 * ((bits >> idx) & 1)
        means = (signs * d).mean(axis=1)
        hits += int(np.sum(np.abs(means) >= obs - 1e-10))
    return hits / total


def fmt_p(p: float) -> str:
    return "p < .001" if p < 0.001 else f"p = {p:.3f}"


# ----------------------------------------------------------------------------
# 1. Load and validate
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
required = {"subject", "pre", "post"}
assert required.issubset(df.columns), f"Missing columns: {required - set(df.columns)}"
assert df["subject"].is_unique, "Duplicate subject identifiers"
assert not df[["pre", "post"]].isna().any().any(), "Missing values present"
df = df.sort_values("subject").reset_index(drop=True)

pre = df["pre"].to_numpy(float)
post = df["post"].to_numpy(float)
d = post - pre  # within-person change; negative = lower after intervention
n = len(d)

# ----------------------------------------------------------------------------
# 2. Descriptives
# ----------------------------------------------------------------------------
def describe(x: np.ndarray) -> dict:
    m, s = float(x.mean()), float(x.std(ddof=1))
    tc = stats.t.ppf(0.975, len(x) - 1)
    se = s / np.sqrt(len(x))
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {
        "n": int(len(x)),
        "mean": m,
        "sd": s,
        "se": float(se),
        "ci95_mean": [float(m - tc * se), float(m + tc * se)],
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(x.min()),
        "max": float(x.max()),
    }


desc = {
    "pre": describe(pre),
    "post": describe(post),
    "change_post_minus_pre": describe(d),
}

# ----------------------------------------------------------------------------
# 3. Assumption checks (paired t-test concerns the differences)
# ----------------------------------------------------------------------------
shapiro_diff = stats.shapiro(d)
shapiro_pre = stats.shapiro(pre)
shapiro_post = stats.shapiro(post)

z_diff = (d - d.mean()) / d.std(ddof=1)
iqr = stats.iqr(d)
lower_fence, upper_fence = np.percentile(d, 25) - 1.5 * iqr, np.percentile(d, 75) + 1.5 * iqr
iqr_outliers = df.loc[(d < lower_fence) | (d > upper_fence), "subject"].tolist()
z_outliers = df.loc[np.abs(z_diff) > 2.5, "subject"].tolist()

assumptions = {
    "shapiro_wilk_differences": {"W": float(shapiro_diff.statistic), "p": float(shapiro_diff.pvalue)},
    "shapiro_wilk_pre": {"W": float(shapiro_pre.statistic), "p": float(shapiro_pre.pvalue)},
    "shapiro_wilk_post": {"W": float(shapiro_post.statistic), "p": float(shapiro_post.pvalue)},
    "skewness_differences": float(stats.skew(d, bias=False)),
    "kurtosis_differences": float(stats.kurtosis(d, bias=False)),
    "max_abs_z_differences": float(np.max(np.abs(z_diff))),
    "iqr_outliers": iqr_outliers,
    "z_gt_2.5_outliers": z_outliers,
    "n_decreased": int(np.sum(d < 0)),
    "n_increased": int(np.sum(d > 0)),
    "n_unchanged": int(np.sum(d == 0)),
}

# ----------------------------------------------------------------------------
# 4. Primary test: paired-samples t-test + effect sizes
# ----------------------------------------------------------------------------
tt = stats.ttest_rel(post, pre, alternative="two-sided")
mean_diff = float(d.mean())
sd_diff = float(d.std(ddof=1))
se_diff = sd_diff / np.sqrt(n)
tcrit = stats.t.ppf(0.975, n - 1)
ci_diff = [float(mean_diff - tcrit * se_diff), float(mean_diff + tcrit * se_diff)]
dz, dz_lo, dz_hi = cohens_dz_ci(d)
d_av = mean_diff / np.sqrt((pre.var(ddof=1) + post.var(ddof=1)) / 2.0)

primary = {
    "test": "paired-samples t-test (two-sided), post - pre",
    "t": float(tt.statistic),
    "df": int(tt.df),
    "p": float(tt.pvalue),
    "mean_difference": mean_diff,
    "sd_difference": sd_diff,
    "se_difference": float(se_diff),
    "ci95_mean_difference": ci_diff,
    "cohens_dz": float(dz),
    "cohens_dz_ci95": [float(dz_lo), float(dz_hi)],
    "cohens_dav": float(d_av),
}

# ----------------------------------------------------------------------------
# 5. Robustness / sensitivity analyses
# ----------------------------------------------------------------------------
w = stats.wilcoxon(d, alternative="two-sided", method="exact")
total_ranks = n * (n + 1) / 2
rank_biserial = 2 * float(w.statistic) / total_ranks - 1  # signed W+ based
p_perm = exact_sign_flip_p(d)
mde = optimize.brentq(lambda x: paired_power(x, n, ALPHA) - 0.80, 0.05, 2.0)

sensitivity = {
    "wilcoxon_signed_rank_exact": {
        "W_plus": float(w.statistic),
        "p": float(w.pvalue),
        "rank_biserial_r": float(rank_biserial),
    },
    "exact_sign_flip_permutation": {"p_two_sided": float(p_perm), "n_patterns": int(1 << n)},
    "minimum_detectable_dz_80pct_power": float(mde),
    "power_for_observed_dz_not_reported": "observed power is circular and omitted",
}

# ----------------------------------------------------------------------------
# 6. Exploratory: baseline-change association (regression to the mean check)
# ----------------------------------------------------------------------------
r_pre_change, p_pre_change = stats.pearsonr(pre, d)
r_pre_post, p_pre_post = stats.pearsonr(pre, post)
exploratory = {
    "pearson_pre_vs_change": {"r": float(r_pre_change), "p": float(p_pre_change)},
    "pearson_pre_vs_post": {"r": float(r_pre_post), "p": float(p_pre_post)},
    "mean_percent_change": float(np.mean(100 * d / pre)),
}

results = {
    "data": {"file": str(DATA_PATH), "n_rows": int(len(df)), "missing": 0, "duplicates": 0},
    "alpha": ALPHA,
    "descriptives": desc,
    "assumptions": assumptions,
    "primary": primary,
    "sensitivity": sensitivity,
    "exploratory": exploratory,
    "software": {
        "python": f"{sys.version.split()[0]} (D:/Miniconda/python.exe)",
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "pandas": pd.__version__,
        "matplotlib": mpl.__version__,
    },
}

with open(OUTDIR / "results.json", "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2, ensure_ascii=False)

# ----------------------------------------------------------------------------
# 7. Publication figure (two panels)
# ----------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 150,
        "savefig.facecolor": "white",
    }
)

# Okabe-Ito colour-blind-safe palette
C_DECREASE = "#0072B2"  # blue
C_INCREASE = "#D55E00"  # vermillion
C_MEAN = "#000000"
C_HIST_FILL = "#D9D9D9"
C_HIST_EDGE = "#3A3A3A"
C_CI_BAND = "#9EC9E8"

fig, (ax_a, ax_b) = plt.subplots(
    1, 2, figsize=(180 / 25.4, 96 / 25.4), layout="constrained",
    gridspec_kw={"width_ratios": [1.0, 1.1], "wspace": 0.08},
)

# --- Panel A: individual paired trajectories --------------------------------
x = np.array([0.0, 1.0])
dec_idx = d < 0
inc_idx = d > 0

for i in np.where(dec_idx)[0]:
    ax_a.plot(x, [pre[i], post[i]], color=C_DECREASE, lw=0.75, alpha=0.55, ls="-", zorder=1)
for i in np.where(inc_idx)[0]:
    ax_a.plot(x, [pre[i], post[i]], color=C_INCREASE, lw=0.9, alpha=0.9, ls=(0, (4, 2)), zorder=2)

# Group means with 95% CI error bars
pre_mean, post_mean = pre.mean(), post.mean()
pre_ci = stats.t.interval(0.95, n - 1, loc=pre_mean, scale=stats.sem(pre))
post_ci = stats.t.interval(0.95, n - 1, loc=post_mean, scale=stats.sem(post))
ax_a.plot(x, [pre_mean, post_mean], color=C_MEAN, lw=1.6, zorder=4)
ax_a.errorbar(
    x, [pre_mean, post_mean],
    yerr=[[pre_mean - pre_ci[0], post_mean - post_ci[0]],
          [pre_ci[1] - pre_mean, post_ci[1] - post_mean]],
    fmt="o", color=C_MEAN, ms=5.0, mfc="white", mew=1.3,
    elinewidth=1.3, capsize=3.0, capthick=1.3, zorder=5,
)

# Dummy handles for legend (colour + line style redundancy)
from matplotlib.lines import Line2D
handles = [
    Line2D([0], [0], color=C_DECREASE, lw=1.2, ls="-", label="Participant: lower after (n = 19)"),
    Line2D([0], [0], color=C_INCREASE, lw=1.2, ls=(0, (4, 2)), label="Participant: higher after (n = 1)"),
    Line2D([0], [0], color=C_MEAN, lw=1.4, marker="o", mfc="white", mew=1.2, ms=4.5,
           label="Mean (95% CI)"),
]
ax_a.set_xticks([0, 1], ["Pre", "Post"])
ax_a.set_xlim(-0.28, 1.28)
ax_a.set_ylabel("Score")
ax_a.set_title("A  Individual paired scores", loc="left", fontweight="bold", pad=6)
ax_a.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
ax_a.set_axisbelow(True)

# --- Panel B: distribution of within-person change --------------------------
bins = np.arange(-18, 6, 2)
counts, edges, patches = ax_b.hist(
    d, bins=bins, color=C_HIST_FILL, edgecolor=C_HIST_EDGE, linewidth=0.7, zorder=2
)
# 95% CI band for the mean change
ax_b.axvspan(ci_diff[0], ci_diff[1], color=C_CI_BAND, alpha=0.45, lw=0, zorder=0)
ax_b.axvline(0, color="#666666", lw=0.9, ls=(0, (4, 3)), zorder=3)
ax_b.axvline(mean_diff, color=C_MEAN, lw=1.4, zorder=4)

ax_b.set_ylim(0, max(counts) + 2.4)
ax_b.set_xlim(-21.8, 5.0)
ax_b.set_xticks([-15, -10, -5, 0, 5])
ax_b.set_yticks(np.arange(0, max(counts) + 2, 1))
ax_b.set_xlabel("Change in score (post \u2212 pre)")
ax_b.set_ylabel("Number of participants")
ax_b.set_title("B  Within-person change scores", loc="left", fontweight="bold", pad=6)
ax_b.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
ax_b.set_axisbelow(True)

# Annotations: mean, CI, test result; zero reference label
def m(x: float, nd: int = 2) -> str:
    """Format a number with a typographic minus sign."""
    return f"{x:.{nd}f}".replace("-", "\u2212")


ax_b.text(
    0.02, 0.97,
    f"Mean change = {m(mean_diff)}\n95% CI [{m(ci_diff[0])}, {m(ci_diff[1])}]\n"
    f"$t$(19) = {m(tt.statistic)}, $p$ < .001\n$d_z$ = {m(dz)}",
    transform=ax_b.transAxes, ha="left", va="top", fontsize=7.6,
    bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", lw=0.6, alpha=0.95),
    zorder=6,
)
ax_b.text(0.25, max(counts) + 2.0, "no change", ha="left", va="center",
          fontsize=6.8, color="#555555")

fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False,
           handlelength=2.4, columnspacing=1.8, borderaxespad=0.2)

fig.savefig(OUTDIR / "figure1.png", dpi=600, facecolor="white")
fig.savefig(OUTDIR / "figure1.pdf", facecolor="white")
plt.close(fig)

# ----------------------------------------------------------------------------
# 8. Console summary
# ----------------------------------------------------------------------------
print(f"n = {n}; no missing values; unique subjects")
print(f"Pre : M = {pre.mean():.2f}, SD = {pre.std(ddof=1):.2f}, Mdn = {np.median(pre):.2f}")
print(f"Post: M = {post.mean():.2f}, SD = {post.std(ddof=1):.2f}, Mdn = {np.median(post):.2f}")
print(f"Change (post-pre): M = {mean_diff:.2f}, SD = {sd_diff:.2f}, "
      f"95% CI [{ci_diff[0]:.2f}, {ci_diff[1]:.2f}], Mdn = {np.median(d):.2f}")
print(f"Paired t({int(tt.df)}) = {tt.statistic:.3f}, {fmt_p(tt.pvalue)}, "
      f"d_z = {dz:.2f}, 95% CI [{dz_lo:.2f}, {dz_hi:.2f}]")
print(f"Shapiro-Wilk differences: W = {shapiro_diff.statistic:.3f}, p = {shapiro_diff.pvalue:.3f}; "
      f"outliers (IQR) = {iqr_outliers}")
print(f"Wilcoxon exact: W+ = {w.statistic:.1f}, p = {w.pvalue:.3g}, r_rb = {rank_biserial:.2f}")
print(f"Exact sign-flip permutation p = {p_perm:.3g}")
print(f"Minimum detectable d_z (80% power, two-sided alpha=.05) = {mde:.2f}")
print("Saved:", OUTDIR / "figure1.png", OUTDIR / "figure1.pdf", OUTDIR / "results.json")
