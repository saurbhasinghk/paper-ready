#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Task t10: Small-sample 2x2 contingency table (treatment A vs B, response Yes/No).

Primary analysis: two-sided Fisher's exact test (small sample; sparse expected
counts), with effect sizes (risk difference with Newcombe hybrid-score 95% CI,
odds ratio with exact conditional 95% CI, risk ratio) and an exact power
sensitivity analysis. A publication-ready figure is exported as PNG/PDF/SVG.

Run:  D:/Miniconda/python.exe analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, chi2_contingency, fisher_exact
from scipy.stats.contingency import odds_ratio

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
TASK_DIR = HERE.parent.parent.parent / "tasks" / "t10_categorical_fisher"
DATA_PATH = TASK_DIR / "data.csv"
OUT_DIR = HERE
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261216
ALPHA = 0.05

# Okabe-Ito colorblind-safe palette (with black/gray text and hatching as
# redundant encoding).
COL_YES = "#0072B2"   # blue
COL_NO = "#D55E00"    # vermillion
COL_DARK = "#1A1A1A"
COL_GRAY = "#6B6B6B"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def wilson_ci(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (via scipy)."""
    from scipy.stats import binomtest
    ci = binomtest(k, n).proportion_ci(confidence_level=conf, method="wilson")
    return float(ci.low), float(ci.high)


def newcombe_rd_ci(k1: int, n1: int, k2: int, n2: int,
                   conf: float = 0.95) -> tuple[float, float]:
    """Newcombe (1998) method 10 hybrid-score CI for p1 - p2."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_ci(k1, n1, conf)
    l2, u2 = wilson_ci(k2, n2, conf)
    d = p1 - p2
    lower = d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    upper = d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return float(lower), float(upper)


def katz_rr_ci(k1: int, n1: int, k2: int, n2: int,
               conf: float = 0.95) -> tuple[float, float]:
    """Katz log-normal (delta-method) CI for a risk ratio (approx.)."""
    from scipy.stats import norm
    p1, p2 = k1 / n1, k2 / n2
    rr = p1 / p2
    se_log = np.sqrt((1 - p1) / (k1) + (1 - p2) / (k2))
    z = norm.ppf(1 - (1 - conf) / 2)
    return float(np.exp(np.log(rr) - z * se_log)), float(
        np.exp(np.log(rr) + z * se_log))


def likelihood_ratio_g2(table: np.ndarray) -> tuple[float, float]:
    """G^2 likelihood-ratio chi-square statistic and its p-value (df=1)."""
    from scipy.stats import chi2
    obs = table.astype(float)
    row = obs.sum(axis=1, keepdims=True)
    col = obs.sum(axis=0, keepdims=True)
    exp = row @ col / obs.sum()
    g2 = 2.0 * np.sum(obs * np.log(obs / exp))
    return float(g2), float(chi2.sf(g2, df=1))


def exact_fisher_power(n1: int, n2: int, p1: float, p2: float,
                       alpha: float = 0.05) -> float:
    """Exact power of the two-sided Fisher exact test under independent
    binomial sampling with n1/n2 per arm and true rates p1/p2."""
    total = 0.0
    for x in range(n1 + 1):
        wx = binom.pmf(x, n1, p1)
        if wx == 0:
            continue
        for y in range(n2 + 1):
            w = wx * binom.pmf(y, n2, p2)
            if w == 0:
                continue
            _, p = fisher_exact([[x, n1 - x], [y, n2 - y]])
            if p < alpha:
                total += w
    return float(total)


# --------------------------------------------------------------------------
# 1. Load and validate data
# --------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH, dtype=str)
df.columns = [c.strip() for c in df.columns]

assert list(df.columns) == ["treatment", "response"], df.columns.tolist()
df["treatment"] = df["treatment"].str.strip()
df["response"] = df["response"].str.strip()

n_rows_raw = len(df)
df = df.dropna(subset=["treatment", "response"]).copy()
n_missing = n_rows_raw - len(df)

# Restrict to declared levels and report anything unexpected.
levels_t = ["A", "B"]
levels_r = ["Yes", "No"]
unexpected = df.loc[~df["treatment"].isin(levels_t) | ~df["response"].isin(levels_r)]
assert unexpected.empty, f"Unexpected category values:\n{unexpected}"

# 2x2 table: rows = treatment (A, B), columns = response (Yes, No)
table = pd.crosstab(df["treatment"], df["response"]).reindex(
    index=levels_t, columns=levels_r, fill_value=0
)
tab = table.to_numpy(dtype=int)  # [[a, b], [c, d]] = [[8, 2], [1, 9]]

n_A, n_B = tab.sum(axis=1)
n_yes = tab[:, 0].sum()
n_total = tab.sum()
a, b = int(tab[0, 0]), int(tab[0, 1])
c, d = int(tab[1, 0]), int(tab[1, 1])

# --------------------------------------------------------------------------
# 2. Descriptives
# --------------------------------------------------------------------------
p_A = a / n_A
p_B = c / n_B
ci_A = wilson_ci(a, n_A, 1 - ALPHA)
ci_B = wilson_ci(c, n_B, 1 - ALPHA)

desc = pd.DataFrame({
    "treatment": ["A", "B"],
    "Yes": [a, c],
    "No": [b, d],
    "n": [n_A, n_B],
    "proportion_yes": [p_A, p_B],
    "wilson_lo": [ci_A[0], ci_B[0]],
    "wilson_hi": [ci_A[1], ci_B[1]],
})

# --------------------------------------------------------------------------
# 3. Assumption checks / expected counts
# --------------------------------------------------------------------------
chi2_unc, p_chi2_unc, dof, expected = chi2_contingency(tab, correction=False)
chi2_yates, p_yates, _, _ = chi2_contingency(tab, correction=True)
g2, p_g2 = likelihood_ratio_g2(tab)
min_expected = float(expected.min())
n_expected_lt5 = int((expected < 5).sum())
pct_expected_lt5 = n_expected_lt5 / expected.size

# --------------------------------------------------------------------------
# 4. Primary test: Fisher's exact test (two-sided) + sensitivity variants
# --------------------------------------------------------------------------
fisher_res = fisher_exact(tab, alternative="two-sided")
fisher_greater = fisher_exact(tab, alternative="greater")
fisher_stat = float(fisher_res.statistic)  # sample odds ratio
p_fisher = float(fisher_res.pvalue)
p_fisher_one_sided = float(fisher_greater.pvalue)

# Exact conditional inference for the odds ratio (conditional MLE + exact CI)
or_cond = odds_ratio(tab, kind="conditional")
or_cond_mle = float(or_cond.statistic)
or_ci_exact = or_cond.confidence_interval(confidence_level=1 - ALPHA)
or_exact_lo, or_exact_hi = float(or_ci_exact.low), float(or_ci_exact.high)

# Woolf log-normal CI (for comparison only)
or_woolf = odds_ratio(tab, kind="sample")
or_woolf_ci = or_woolf.confidence_interval(confidence_level=1 - ALPHA)
or_woolf_lo, or_woolf_hi = float(or_woolf_ci.low), float(or_woolf_ci.high)

# Effect sizes: risk difference, risk ratio, Cramer's V / phi
rd = p_A - p_B
rd_lo, rd_hi = newcombe_rd_ci(a, n_A, c, n_B, 1 - ALPHA)
rr = p_A / p_B
rr_lo, rr_hi = katz_rr_ci(a, n_A, c, n_B, 1 - ALPHA)
phi = np.sqrt(chi2_unc / n_total)  # = Cramer's V for 2x2
cramers_v = phi

# Standardized (adjusted) residuals for descriptive completeness
row_tot = tab.sum(axis=1, keepdims=True)
col_tot = tab.sum(axis=0, keepdims=True)
std_resid = (tab - expected) / np.sqrt(
    expected * (1 - row_tot / n_total) * (1 - col_tot / n_total))

# --------------------------------------------------------------------------
# 5. Design sensitivity (exact power under specified alternatives)
# --------------------------------------------------------------------------
power_grid = {
    "80% vs 10%": exact_fisher_power(n_A, n_B, 0.80, 0.10, ALPHA),
    "80% vs 20%": exact_fisher_power(n_A, n_B, 0.80, 0.20, ALPHA),
    "70% vs 10%": exact_fisher_power(n_A, n_B, 0.70, 0.10, ALPHA),
    "90% vs 10%": exact_fisher_power(n_A, n_B, 0.90, 0.10, ALPHA),
}

# --------------------------------------------------------------------------
# 6. Figure: publication-ready, 2 panels
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

fig, (axA, axB) = plt.subplots(
    1, 2, figsize=(180 / 25.4, 82 / 25.4),
    gridspec_kw={"width_ratios": [1.12, 1.0]},
    layout="constrained",
)

# ---- Panel A: response distribution -------------------------------------
x = np.array([0.0, 1.0])
w = 0.34
yes_pct = np.array([p_A, p_B]) * 100
no_pct = 100 - yes_pct

bars_yes = axA.bar(
    x - w / 2, yes_pct, width=w, color=COL_YES, edgecolor=COL_DARK,
    linewidth=0.7, label="Yes", zorder=2,
)
bars_no = axA.bar(
    x + w / 2, no_pct, width=w, color=COL_NO, edgecolor=COL_DARK,
    linewidth=0.7, hatch="////", label="No", zorder=2,
)

# Wilson 95% CIs for the Yes proportion
yerr = np.vstack([
    yes_pct - np.array([ci_A[0], ci_B[0]]) * 100,
    np.array([ci_A[1], ci_B[1]]) * 100 - yes_pct,
])
axA.errorbar(
    x - w / 2, yes_pct, yerr=yerr, fmt="none", ecolor=COL_DARK,
    elinewidth=1.1, capsize=3.2, capthick=1.1, zorder=4,
)

# Direct labels: counts and percentages
for xi, k, n, pct, ci, no_val in [
    (0.0, a, n_A, yes_pct[0], ci_A, no_pct[0]),
    (1.0, c, n_B, yes_pct[1], ci_B, no_pct[1]),
]:
    axA.text(xi - w / 2, min(pct + (ci[1] * 100 - pct) + 3.0, 108),
             f"{k}/{n} ({pct:.0f}%)", ha="center", va="bottom", fontsize=7.8,
             color=COL_DARK, fontweight="bold")
    axA.text(xi + w / 2, no_val + 2.0,
             f"{n - k}/{n} ({no_val:.0f}%)", ha="center", va="bottom",
             fontsize=7.8, color=COL_DARK)

axA.set_xticks(x)
axA.set_xticklabels([f"Treatment A\n(n = {n_A})", f"Treatment B\n(n = {n_B})"])
axA.set_ylabel("Participants responding (%)")
axA.set_ylim(0, 118)
axA.set_yticks([0, 25, 50, 75, 100])
axA.set_xlim(-0.55, 1.55)
axA.spines["top"].set_visible(False)
axA.tick_params(axis="x", length=0, pad=4)

# Significance bracket (two-sided Fisher exact)
bracket_y = 112
axA.plot([0 - w / 2, 0 - w / 2, 1 - w / 2, 1 - w / 2],
         [bracket_y - 2.5, bracket_y, bracket_y, bracket_y - 2.5],
         color=COL_DARK, linewidth=0.7, clip_on=False)
p_label = "Fisher's exact p = .005" if p_fisher >= 0.001 else "Fisher's exact p < .001"
axA.text(0.5 - w / 2, bracket_y + 1.5, p_label, ha="center", va="bottom",
         fontsize=7.8, color=COL_DARK)

axA.legend(
    handles=[
        Patch(facecolor=COL_YES, edgecolor=COL_DARK, linewidth=0.6, label="Yes"),
        Patch(facecolor=COL_NO, edgecolor=COL_DARK, linewidth=0.6,
              hatch="////", label="No"),
        plt.Line2D([0], [0], color=COL_DARK, lw=1.1, marker="_",
                   markersize=5, label="95% Wilson CI"),
    ],
    loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3,
    frameon=False, handlelength=1.4, columnspacing=1.2,
)
axA.set_title("A  Response by treatment", loc="left", pad=8)

# ---- Panel B: risk difference with 95% CI -------------------------------
rd_pp = rd * 100
rd_lo_pp = rd_lo * 100
rd_hi_pp = rd_hi * 100
axB.axvline(0, color=COL_GRAY, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
axB.hlines(0, rd_lo_pp, rd_hi_pp, color=COL_YES, linewidth=1.8, zorder=2)
axB.plot([rd_lo_pp, rd_hi_pp], [0, 0], "|", color=COL_YES, markersize=8,
         markeredgewidth=1.6, zorder=3)
axB.plot(rd_pp, 0, "o", markersize=8, color=COL_YES, markeredgecolor=COL_DARK,
         markeredgewidth=0.8, zorder=4)
axB.text(rd_pp, 0.095, f"{rd_pp:.0f} pp", ha="center", va="bottom",
         fontsize=8.5, fontweight="bold", color=COL_DARK)
axB.text(rd_pp, -0.095,
         f"95% CI [{rd_lo_pp:.0f}, {rd_hi_pp:.0f}]",
         ha="center", va="top", fontsize=7.8, color=COL_DARK)

axB.set_xlim(-12, 105)
axB.set_ylim(-0.42, 0.42)
axB.set_yticks([])
axB.set_xlabel("Risk difference, A − B (percentage points)")
axB.set_xticks([0, 25, 50, 75, 100])
axB.spines["left"].set_visible(False)
axB.tick_params(axis="y", length=0)
axB.text(0.03, 0.94,
         f"OR = {fisher_stat:.1f} (exact 95% CI {or_exact_lo:.2f}–{or_exact_hi:.0f})\n"
         f"RR = {rr:.1f}",
         transform=axB.transAxes, ha="left", va="top", fontsize=7.8,
         color=COL_DARK, linespacing=1.35)
axB.set_title("B  Effect size (Newcombe 95% CI)", loc="left", pad=8)

fig.savefig(OUT_DIR / "figure1.png", dpi=600)
# Flatten to opaque RGB (explicit white background) for journal submission.
from PIL import Image
with Image.open(OUT_DIR / "figure1.png") as _im:
    _im.convert("RGB").save(OUT_DIR / "figure1.png", dpi=(600, 600))
fig.savefig(OUT_DIR / "figure1.pdf")
fig.savefig(OUT_DIR / "figure1.svg")
plt.close(fig)

# --------------------------------------------------------------------------
# 7. Save machine-readable results and print summary
# --------------------------------------------------------------------------
results = {
    "n_rows_raw": int(n_rows_raw),
    "n_missing": int(n_missing),
    "table": {"A": {"Yes": a, "No": b}, "B": {"Yes": c, "No": d}},
    "descriptives": desc.to_dict(orient="records"),
    "expected_counts": expected.tolist(),
    "min_expected": min_expected,
    "n_expected_lt5": n_expected_lt5,
    "pct_expected_lt5": pct_expected_lt5,
    "fisher_exact_two_sided_p": p_fisher,
    "fisher_exact_one_sided_greater_p": p_fisher_one_sided,
    "odds_ratio_sample": fisher_stat,
    "odds_ratio_conditional_mle": or_cond_mle,
    "odds_ratio_exact_ci95": [or_exact_lo, or_exact_hi],
    "odds_ratio_woolf_ci95": [or_woolf_lo, or_woolf_hi],
    "risk_difference": rd,
    "risk_difference_newcombe_ci95": [rd_lo, rd_hi],
    "risk_ratio": rr,
    "risk_ratio_katz_ci95": [rr_lo, rr_hi],
    "cramers_v_phi": float(cramers_v),
    "pearson_chi2": float(chi2_unc),
    "pearson_chi2_p": float(p_chi2_unc),
    "yates_chi2": float(chi2_yates),
    "yates_p": float(p_yates),
    "likelihood_ratio_g2": g2,
    "likelihood_ratio_p": p_g2,
    "standardized_residuals": std_resid.tolist(),
    "exact_power_sensitivity": power_grid,
}
with open(OUT_DIR / "results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# Console summary
print("=" * 68)
print("Task t10: 2x2 contingency table (treatment x response)")
print("=" * 68)
print(f"Rows raw: {n_rows_raw}; missing: {n_missing}")
print("\nObserved table (rows treatment, cols response):")
print(table.to_string())
print("\nExpected counts under independence:")
print(pd.DataFrame(expected, index=table.index, columns=table.columns).round(2).to_string())
print(f"Min expected = {min_expected:.2f}; cells with expected <5: "
      f"{n_expected_lt5}/{expected.size} ({pct_expected_lt5:.0%})")
print("\nDescriptives:")
print(desc.round(4).to_string(index=False))
print("\nPrimary test — Fisher's exact (two-sided):")
print(f"  OR = {fisher_stat:.2f}, p = {p_fisher:.6f}")
print(f"  one-sided (greater, A>B) p = {p_fisher_one_sided:.6f}")
print(f"  exact conditional OR = {or_cond_mle:.2f}, "
      f"95% CI [{or_exact_lo:.3f}, {or_exact_hi:.1f}]")
print(f"  Woolf 95% CI [{or_woolf_lo:.3f}, {or_woolf_hi:.1f}]")
print("\nEffect sizes:")
print(f"  Risk difference = {rd:.2f}, Newcombe 95% CI [{rd_lo:.3f}, {rd_hi:.3f}]")
print(f"  Risk ratio = {rr:.2f}, Katz 95% CI [{rr_lo:.3f}, {rr_hi:.2f}]")
print(f"  Cramer's V / phi = {cramers_v:.3f}")
print("\nSensitivity / comparison tests (not primary):")
print(f"  Pearson chi2(1) = {chi2_unc:.3f}, p = {p_chi2_unc:.6f}")
print(f"  Yates chi2(1)   = {chi2_yates:.3f}, p = {p_yates:.6f}")
print(f"  LR G2(1)        = {g2:.3f}, p = {p_g2:.6f}")
print("\nExact power of two-sided Fisher test (n=10/arm, alpha=.05):")
for k, v in power_grid.items():
    print(f"  {k}: {v:.3f}")
print("\nSaved: analysis.py, figure1.png/pdf/svg, results.json")
print("=" * 68)
