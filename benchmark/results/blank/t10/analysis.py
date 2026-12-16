# -*- coding: utf-8 -*-
"""
t10: Small-sample 2x2 contingency table (treatment A vs B, response Yes/No)

Primary test: Fisher's exact test (two-sided), because the minimum expected
cell count is 4.5 (< 5) and n = 20 is small.

Secondary / sensitivity analyses:
  - Barnard's exact unconditional test (two-sided, difference in proportions)
  - Pearson chi-square (with and without Yates continuity correction)
  - Effect sizes: odds ratio (exact conditional 95% CI), risk difference
    (Newcombe method 10, 95% CI), risk ratio (Katz log CI), NNT
  - Group-wise proportions with Wilson score and Clopper-Pearson exact 95% CIs

Outputs:
  - figure1.png / figure1.pdf  (publication-ready two-panel figure)

Usage:
  D:/Miniconda/python.exe analysis.py [data.csv] [outdir]
"""

import json
import sys
from math import comb, log, exp, sqrt

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUTDIR = r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\blank\t10"
DATA = r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t10_categorical_fisher\data.csv"

if len(sys.argv) > 1:
    DATA = sys.argv[1]
if len(sys.argv) > 2:
    OUTDIR = sys.argv[2]


# ---------------------------------------------------------------------------
# Statistical helper functions
# ---------------------------------------------------------------------------
def wilson_ci(x, n, alpha=0.05):
    """Wilson score interval for a binomial proportion."""
    z = stats.norm.ppf(1 - alpha / 2)
    p = x / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def clopper_pearson_ci(x, n, alpha=0.05):
    """Exact Clopper-Pearson interval for a binomial proportion."""
    lo = 0.0 if x == 0 else stats.beta.ppf(alpha / 2, x, n - x + 1)
    hi = 1.0 if x == n else stats.beta.ppf(1 - alpha / 2, x + 1, n - x)
    return float(lo), float(hi)


def newcombe_rd_ci(x1, n1, x2, n2, alpha=0.05):
    """Newcombe (1998) method 10 hybrid Wilson interval for risk difference p1-p2."""
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson_ci(x1, n1, alpha)
    l2, u2 = wilson_ci(x2, n2, alpha)
    rd = p1 - p2
    lo = rd - sqrt((p1 - l1)**2 + (u2 - p2)**2)
    hi = rd + sqrt((u1 - p1)**2 + (p2 - l2)**2)
    return max(-1.0, lo), min(1.0, hi)


def noncentral_hypergeom_pmf(xs, n1, n2, total_success, log_theta):
    """Conditional distribution of X = successes in group 1 given margins.

    P(X=x | theta) proportional to C(n1,x) * C(n2, total_success - x) * theta^x,
    evaluated in log space for numerical stability.
    """
    xs = np.asarray(xs, dtype=int)
    valid = (xs >= 0) & (xs <= n1) & (total_success - xs >= 0) & (total_success - xs <= n2)
    pmf = np.zeros(len(xs), dtype=float)
    if not valid.any():
        return pmf
    xv = xs[valid]
    log_w = (np.array([log(comb(n1, int(x))) for x in xv])
             + np.array([log(comb(n2, int(total_success - x))) for x in xv])
             + xv * log_theta)
    log_w -= log_w.max()
    w = np.exp(log_w)
    pmf[valid] = w / w.sum()
    return pmf


def fisher_exact_conditional_p(x_obs, n1, n2, total_success, log_theta=0.0):
    """Two-sided Fisher exact p-value under odds ratio exp(log_theta)."""
    xs = np.arange(0, min(n1, total_success) + 1)
    pmf = noncentral_hypergeom_pmf(xs, n1, n2, total_success, log_theta)
    p_obs = pmf[int(x_obs)]
    # include outcomes with probability <= observed (small tolerance for ties)
    return float(pmf[pmf <= p_obs * (1 + 1e-9) + 1e-15].sum())


def exact_or_ci(x1, n1, x2, n2, alpha=0.05):
    """Exact conditional 95% CI for the odds ratio by inverting Fisher's exact test.

    Uses the noncentral hypergeometric distribution of X (successes in group 1),
    conditional on the observed margins. The CI is the set of theta for which the
    two-sided Fisher p-value > alpha.
    """
    from scipy.optimize import brentq

    total_success = x1 + x2
    x_obs = x1

    def pval(log_theta):
        return fisher_exact_conditional_p(x_obs, n1, n2, total_success, log_theta)

    # Scan in log(theta) space; the acceptance region is the contiguous set
    # where the two-sided Fisher p-value exceeds alpha.
    grid = np.linspace(-8, 10, 3601)
    vals = np.array([pval(g) for g in grid])
    above = np.where(vals > alpha)[0]
    assert len(above) > 0, "No theta values in acceptance region"
    i_lo, i_hi = int(above[0]), int(above[-1])
    # sanity: acceptance region should be contiguous
    assert np.all(vals[i_lo:i_hi + 1] > alpha), "Acceptance region is not contiguous"
    lower = exp(brentq(lambda g: pval(g) - alpha, grid[i_lo - 1], grid[i_lo])) if i_lo > 0 else 0.0
    upper = exp(brentq(lambda g: pval(g) - alpha, grid[i_hi], grid[i_hi + 1])) if i_hi < len(grid) - 1 else np.inf
    return lower, upper


def barnard_two_sided_p(x1, n1, x2, n2):
    """Barnard's exact unconditional test, two-sided, statistic = |p1 - p2|.

    Enumerates all tables with fixed group sizes and maximizes the tail
    probability over the common success probability p under H0.
    """
    xs = np.arange(0, n1 + 1)
    ys = np.arange(0, n2 + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    T_obs = abs(x1 / n1 - x2 / n2)
    T = np.abs(X / n1 - Y / n2)
    mask = T >= T_obs - 1e-12
    # log binomial coefficients for numerical stability
    log_cx = np.array([log(comb(n1, int(x))) for x in xs])
    log_cy = np.array([log(comb(n2, int(y))) for y in ys])
    log_cxy = log_cx[:, None] + log_cy[None, :]

    def tail_prob(p):
        if p <= 0 or p >= 1:
            return 0.0
        logp = log(p) if p > 0 else -np.inf
        logq = log(1 - p) if p < 1 else -np.inf
        log_prob = log_cxy + (X + Y) * logp + (n1 + n2 - X - Y) * logq
        return float(np.exp(log_prob[mask]).sum())

    # maximize over p in (0,1)
    grid = np.linspace(0.01, 0.99, 990)
    vals = np.array([tail_prob(p) for p in grid])
    best = grid[int(np.argmax(vals))]
    res = minimize_scalar(lambda p: -tail_prob(p), bounds=(max(0.001, best - 0.02), min(0.999, best + 0.02)), method="bounded")
    p_star = res.x if -res.fun >= tail_prob(best) else best
    return max(tail_prob(best), tail_prob(p_star)), p_star


# ---------------------------------------------------------------------------
# Load and validate data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA)
assert list(df.columns) == ["treatment", "response"], f"Unexpected columns: {df.columns.tolist()}"
assert df["treatment"].isin(["A", "B"]).all()
assert df["response"].isin(["Yes", "No"]).all()
assert df["treatment"].isin(["A", "B"]).sum() == len(df)

ct = pd.crosstab(df["treatment"], df["response"]).reindex(index=["A", "B"], columns=["No", "Yes"], fill_value=0)
a_no, a_yes = int(ct.loc["A", "No"]), int(ct.loc["A", "Yes"])
b_no, b_yes = int(ct.loc["B", "No"]), int(ct.loc["B", "Yes"])
nA, nB = a_yes + a_no, b_yes + b_no
n_total = nA + nB

table = np.array([[a_yes, a_no], [b_yes, b_no]])  # rows: A, B; cols: Yes, No

# ---------------------------------------------------------------------------
# Primary test: Fisher's exact test (two-sided)
# ---------------------------------------------------------------------------
or_mle, p_fisher_two = stats.fisher_exact(table, alternative="two-sided")
_, p_fisher_greater = stats.fisher_exact(table, alternative="greater")
_, p_fisher_less = stats.fisher_exact(table, alternative="less")

# ---------------------------------------------------------------------------
# Sensitivity: chi-square and Barnard
# ---------------------------------------------------------------------------
chi2_no_corr, p_chi2_no_corr, dof, expected = stats.chi2_contingency(table, correction=False)
chi2_yates, p_chi2_yates, _, _ = stats.chi2_contingency(table, correction=True)
min_expected = float(expected.min())
pct_expected_lt5 = float((expected < 5).mean() * 100)

p_barnard_two, barnard_p_star = barnard_two_sided_p(a_yes, nA, b_yes, nB)

# ---------------------------------------------------------------------------
# Effect sizes and CIs
# ---------------------------------------------------------------------------
or_exact_lo, or_exact_hi = exact_or_ci(a_yes, nA, b_yes, nB)

# Katz log CI for risk ratio
p1, p2 = a_yes / nA, b_yes / nB
rd = p1 - p2
rr = p1 / p2
se_log_rr = sqrt((1 - p1) / (nA * p1) + (1 - p2) / (nB * p2))
rr_lo = exp(log(rr) - stats.norm.ppf(0.975) * se_log_rr)
rr_hi = exp(log(rr) + stats.norm.ppf(0.975) * se_log_rr)

rd_lo, rd_hi = newcombe_rd_ci(a_yes, nA, b_yes, nB)
nnt = 1 / rd if rd != 0 else np.inf

wilson_A = wilson_ci(a_yes, nA)
wilson_B = wilson_ci(b_yes, nB)
cp_A = clopper_pearson_ci(a_yes, nA)
cp_B = clopper_pearson_ci(b_yes, nB)

# Fisher exact two-sided p from the conditional implementation (check against scipy)
p_fisher_cond = fisher_exact_conditional_p(a_yes, nA, nB, a_yes + b_yes, log_theta=0.0)

results = {
    "n_total": n_total,
    "table": {
        "A": {"Yes": a_yes, "No": a_no, "Total": nA, "prop_yes": p1},
        "B": {"Yes": b_yes, "No": b_no, "Total": nB, "prop_yes": p2},
    },
    "fisher_two_sided_p": float(p_fisher_two),
    "fisher_greater_p": float(p_fisher_greater),
    "fisher_less_p": float(p_fisher_less),
    "fisher_conditional_check_p": float(p_fisher_cond),
    "odds_ratio_mle": float(or_mle),
    "odds_ratio_exact_ci": [None if or_exact_lo is None else float(or_exact_lo),
                             None if or_exact_hi is None else float(or_exact_hi)],
    "risk_difference": float(rd),
    "risk_difference_newcombe_ci": [float(rd_lo), float(rd_hi)],
    "risk_ratio": float(rr),
    "risk_ratio_katz_ci": [float(rr_lo), float(rr_hi)],
    "nnt": float(nnt),
    "A_wilson_ci": [float(v) for v in wilson_A],
    "B_wilson_ci": [float(v) for v in wilson_B],
    "A_clopper_pearson_ci": [float(v) for v in cp_A],
    "B_clopper_pearson_ci": [float(v) for v in cp_B],
    "chi2_no_correction": {"stat": float(chi2_no_corr), "p": float(p_chi2_no_corr), "dof": int(dof)},
    "chi2_yates": {"stat": float(chi2_yates), "p": float(p_chi2_yates)},
    "expected_counts": expected.tolist(),
    "min_expected": min_expected,
    "pct_expected_lt5": pct_expected_lt5,
    "barnard_two_sided_p": float(p_barnard_two),
    "barnard_p_star": float(barnard_p_star),
}

print(json.dumps(results, indent=2, ensure_ascii=False))

with open(f"{OUTDIR}/results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# ---------------------------------------------------------------------------
# Figure: publication-ready, two panels
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

COL_YES = "#2B6CB0"   # blue
COL_NO = "#C53030"    # red
COL_CI = "#1A365D"
COL_BAR = ["#4A7FB5", "#8FB3D9"]

fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), gridspec_kw={"width_ratios": [1.0, 1.0]})

# ---- Panel A: 100% stacked bars with counts and percentages ----
ax = axes[0]
groups = ["Treatment A\n(n = 10)", "Treatment B\n(n = 10)"]
yes_counts = [a_yes, b_yes]
no_counts = [a_no, b_no]
totals = [nA, nB]
prop_yes = [y / t for y, t in zip(yes_counts, totals)]
prop_no = [n / t for n, t in zip(no_counts, totals)]

bar_w = 0.58
b1 = ax.bar([0, 1], prop_yes, width=bar_w, color=COL_YES, label="Yes", edgecolor="white", linewidth=0.6, zorder=3)
b2 = ax.bar([0, 1], prop_no, width=bar_w, bottom=prop_yes, color="#D9D9D9", label="No", edgecolor="white", linewidth=0.6, zorder=3)

for i in range(2):
    # Yes label above the bar (always readable, even for the small 10% segment)
    ax.text(i, 1.02, f"Yes: {yes_counts[i]}/{totals[i]} ({prop_yes[i]*100:.0f}%)",
            ha="center", va="bottom", color=COL_YES, fontsize=8.8, fontweight="bold")
    # No label centered in the grey segment
    ax.text(i, prop_yes[i] + prop_no[i] / 2, f"No: {no_counts[i]}/{totals[i]} ({prop_no[i]*100:.0f}%)",
            ha="center", va="center", color="#333333", fontsize=8.8, fontweight="bold")

ax.set_xticks([0, 1])
ax.set_xticklabels(groups)
ax.set_ylim(0, 1.16)
ax.set_yticks(np.arange(0, 1.01, 0.25))
ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_ylabel("Proportion of participants")
ax.set_title("A  Response composition", loc="left", fontsize=11, fontweight="bold")
ax.set_xlim(-0.55, 1.55)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, handlelength=1.2, columnspacing=1.5)
ax.grid(axis="y", color="#E6E6E6", linewidth=0.6, zorder=0)

# ---- Panel B: proportion Yes with 95% Wilson CI ----
ax = axes[1]
xpos = [0, 1]
y_h = [100 * prop_yes[0], 100 * prop_yes[1]]
err_lo = [100 * (prop_yes[i] - [wilson_A, wilson_B][i][0]) for i in range(2)]
err_hi = [100 * ([wilson_A, wilson_B][i][1] - prop_yes[i]) for i in range(2)]

ax.bar(xpos, y_h, width=bar_w, color=COL_BAR, edgecolor="none", zorder=3)
ax.errorbar(xpos, y_h, yerr=[err_lo, err_hi], fmt="none", ecolor=COL_CI, elinewidth=1.6, capsize=5, capthick=1.6, zorder=4)

# individual data points (jittered) to show small sample
rng = np.random.default_rng(20241216)
for i, (yes_c, tot) in enumerate(zip(yes_counts, totals)):
    vals = np.array([1.0] * yes_c + [0.0] * (tot - yes_c)) * 100
    jitter = rng.uniform(-0.12, 0.12, size=tot)
    ax.scatter(i + jitter, vals, s=18, color="#1A202C", alpha=0.55, zorder=5, linewidths=0)

ax.set_xticks([0, 1])
ax.set_xticklabels(groups)
ax.set_ylim(0, 105)
ax.set_ylabel("Proportion responding Yes (%)")
ax.set_title("B  Proportion responding Yes (95% CI)", loc="left", fontsize=11, fontweight="bold")
ax.set_xlim(-0.55, 1.55)
ax.grid(axis="y", color="#E6E6E6", linewidth=0.6, zorder=0)

# annotation: Fisher exact p
y_annot = 100.0
ax.plot([0, 0, 1, 1], [101.5, 104, 104, 101.5], color="#444444", linewidth=0.9, clip_on=False)
ax.text(0.5, 105.3, f"Fisher's exact p = {p_fisher_two:.4f}", ha="center", va="bottom", fontsize=9.5)
ax.set_ylim(0, 112)
ax.set_yticks(np.arange(0, 101, 25))

# caption-like footnote markers
# (Panel letters are provided in the panel titles.)

fig.tight_layout(w_pad=2.0)
fig.savefig(f"{OUTDIR}/figure1.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(f"{OUTDIR}/figure1.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)

print("\nSaved figure1.png and figure1.pdf")
print(f"Fisher p (two-sided) = {p_fisher_two:.6g}")
print(f"OR = {or_mle:.3f} (exact 95% CI {or_exact_lo:.3f} to {or_exact_hi:.3f})")
print(f"RD = {rd:.3f} (Newcombe 95% CI {rd_lo:.3f} to {rd_hi:.3f})")
print(f"RR = {rr:.3f} (Katz 95% CI {rr_lo:.3f} to {rr_hi:.3f})")
print(f"Barnard two-sided p = {p_barnard_two:.6g} (at p*={barnard_p_star:.4f})")
print(f"Chi2 (no corr) = {chi2_no_corr:.3f}, p = {p_chi2_no_corr:.6g}; Yates chi2 = {chi2_yates:.3f}, p = {p_chi2_yates:.6g}")
print(f"Wilson A: {wilson_A}, B: {wilson_B}")
print(f"Clopper-Pearson A: {cp_A}, B: {cp_B}")
