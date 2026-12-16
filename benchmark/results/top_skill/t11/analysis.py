#!/usr/bin/env python
"""
t11_small_n: two-group comparison with n = 3 per group.

Primary analysis: Welch's two-sample t-test (two-sided, alpha = 0.05) with
95% CI for the mean difference and Cohen's d (with noncentral-t CI).
Sensitivity analyses: Student t-test, exact permutation test, exact
Mann-Whitney test, power/sensitivity analysis, and a JZS Bayesian t-test
(Bayes factor and posterior for the standardized effect).

All computations use scipy/numpy/pandas/matplotlib (no statsmodels/pingouin).
Run:  D:/Miniconda/python.exe analysis.py
Outputs written next to this script: report.md (separate, authored from these
results), results.json, figure1.png/.pdf, figure2.png/.pdf.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from scipy.special import erfcx, gammaln

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parents[2] / "tasks" / "t11_small_n" / "data.csv"
OUTDIR = HERE
OUTDIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
SEED = 20261216

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
assert list(df.columns) == ["group", "score"], df.columns.tolist()
assert set(df["group"].unique()) == {"Control", "Drug"}
assert df["score"].notna().all() and np.isfinite(df["score"]).all()

control = df.loc[df["group"] == "Control", "score"].to_numpy(dtype=float)
drug = df.loc[df["group"] == "Drug", "score"].to_numpy(dtype=float)
groups = {"Control": control, "Drug": drug}
n_c, n_d = len(control), len(drug)
n_total = n_c + n_d


def describe(x: np.ndarray) -> dict:
    n = len(x)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    return {
        "n": int(n),
        "mean": mean,
        "sd": sd,
        "se": se,
        "median": float(np.median(x)),
        "q1": float(np.percentile(x, 25)),
        "q3": float(np.percentile(x, 75)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "ci95": [mean - tcrit * se, mean + tcrit * se],
    }


desc = {g: describe(x) for g, x in groups.items()}
print("=" * 72)
print("Data and descriptive statistics")
print(f"file: {DATA_PATH}")
print(df.to_string(index=False))
print(f"missing values: {int(df['score'].isna().sum())}; rows: {len(df)}")
for g, d in desc.items():
    print(
        f"{g:7s}: n={d['n']}, M={d['mean']:.3f}, SD={d['sd']:.3f}, "
        f"SE={d['se']:.3f}, Mdn={d['median']:.3f}, "
        f"range=[{d['min']:.1f}, {d['max']:.1f}], 95% CI for mean "
        f"[{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"
    )

# ---------------------------------------------------------------------------
# Assumption checks
# ---------------------------------------------------------------------------
shapiro = {g: stats.shapiro(x) for g, x in groups.items()}
levene_median = stats.levene(drug, control, center="median")
levene_mean = stats.levene(drug, control, center="mean")

outliers = {}
for g, x in groups.items():
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers[g] = [float(v) for v in x if v < lo or v > hi]

print("=" * 72)
print("Assumption checks (note: n=3 per group gives very low diagnostic power)")
for g, res in shapiro.items():
    print(f"Shapiro-Wilk {g:7s}: W={res.statistic:.4f}, p={res.pvalue:.4f}")
print(
    f"Levene (median): F({2 - 1},{n_total - 2})="
    f"{levene_median.statistic:.4f}, p={levene_median.pvalue:.4f}"
)
print(
    f"Levene (mean):   F({2 - 1},{n_total - 2})="
    f"{levene_mean.statistic:.4f}, p={levene_mean.pvalue:.4f}"
)
print(f"Outliers (1.5 IQR rule): {outliers}")

# ---------------------------------------------------------------------------
# Primary test: Welch's t-test (Drug - Control)
# ---------------------------------------------------------------------------
diff = float(drug.mean() - control.mean())
var_c, var_d = control.var(ddof=1), drug.var(ddof=1)
se_welch = float(np.sqrt(var_d / n_d + var_c / n_c))
df_welch = (var_d / n_d + var_c / n_c) ** 2 / (
    (var_d / n_d) ** 2 / (n_d - 1) + (var_c / n_c) ** 2 / (n_c - 1)
)
t_welch = diff / se_welch
p_welch = float(2 * stats.t.sf(abs(t_welch), df_welch))
tcrit_w = float(stats.t.ppf(0.975, df_welch))
ci_welch = [diff - tcrit_w * se_welch, diff + tcrit_w * se_welch]

# Student (equal-variance) t-test for comparison
sp = float(np.sqrt(((n_d - 1) * var_d + (n_c - 1) * var_c) / (n_d + n_c - 2)))
se_student = sp * np.sqrt(1 / n_d + 1 / n_c)
t_student = diff / se_student
df_student = n_d + n_c - 2
p_student = float(2 * stats.t.sf(abs(t_student), df_student))
tcrit_s = float(stats.t.ppf(0.975, df_student))
ci_student = [diff - tcrit_s * se_student, diff + tcrit_s * se_student]

# Effect sizes: pooled-SD Cohen's d, noncentral-t CI; Hedges' g correction
cohen_d = diff / sp
J = float(np.exp(gammaln(df_student / 2) - 0.5 * np.log(df_student / 2)
                 - gammaln((df_student - 1) / 2)))
hedges_g = cohen_d * J
scale = float(np.sqrt(n_d * n_c / (n_d + n_c)))  # lambda / d
t_obs = t_student
lam_lo = brentq(lambda lam: stats.nct.cdf(t_obs, df_student, lam) - 0.975, 0.0, t_obs)
lam_hi = brentq(lambda lam: stats.nct.cdf(t_obs, df_student, lam) - 0.025, t_obs, 50.0)
ci_d = [lam_lo / scale, lam_hi / scale]

print("=" * 72)
print("Primary test: Welch independent-samples t-test (Drug - Control)")
print(f"mean difference = {diff:.4f}; SE = {se_welch:.4f}; df = {df_welch:.4f}")
print(f"t({df_welch:.3f}) = {t_welch:.4f}, p = {p_welch:.5f}, "
      f"95% CI [{ci_welch[0]:.4f}, {ci_welch[1]:.4f}]")
print("Sensitivity: Student equal-variance t-test")
print(f"t({df_student}) = {t_student:.4f}, p = {p_student:.5f}, "
      f"95% CI [{ci_student[0]:.4f}, {ci_student[1]:.4f}]")
print(f"pooled SD = {sp:.4f}; Cohen's d = {cohen_d:.4f}, "
      f"95% CI [{ci_d[0]:.4f}, {ci_d[1]:.4f}] (noncentral t); "
      f"Hedges' g = {hedges_g:.4f} (J={J:.4f})")

# ---------------------------------------------------------------------------
# Exact permutation test and exact Mann-Whitney test
# ---------------------------------------------------------------------------
all_values = np.concatenate([control, drug])
perm_diffs = []
for idx in itertools.combinations(range(n_total), n_d):
    chosen = all_values[list(idx)]
    rest = np.delete(all_values, list(idx))
    perm_diffs.append(float(chosen.mean() - rest.mean()))
perm_diffs = np.asarray(perm_diffs)
n_perm = len(perm_diffs)
n_extreme_two = int(np.sum(np.abs(perm_diffs) >= abs(diff) - 1e-12))
n_extreme_one = int(np.sum(perm_diffs >= diff - 1e-12))
p_perm_two = n_extreme_two / n_perm
p_perm_one = n_extreme_one / n_perm

mw = stats.mannwhitneyu(drug, control, alternative="two-sided", method="exact")
rank_biserial = 2 * mw.statistic / (n_d * n_c) - 1

print("=" * 72)
print("Distribution-free sensitivity analyses")
print(f"Exact permutation: {n_perm} allocations; observed |diff|={abs(diff):.4f} "
      f"is the maximum possible; two-sided p = {n_extreme_two}/{n_perm} = "
      f"{p_perm_two:.4f}; one-sided p = {n_extreme_one}/{n_perm} = {p_perm_one:.4f}")
print(f"Exact Mann-Whitney: U = {mw.statistic:.1f}, p = {mw.pvalue:.4f}, "
      f"rank-biserial r = {rank_biserial:.3f}")
print(f"Minimum attainable two-sided exact permutation p with 3 vs 3: "
      f"{2 / n_perm:.3f}")

# ---------------------------------------------------------------------------
# Power / sensitivity analysis (equal-variance planning model, two-sided)
# ---------------------------------------------------------------------------
def power_two_sample(dval: float, n1: int, n2: int, alpha: float = 0.05) -> float:
    """Power of the equal-variance two-sample t-test (noncentral t)."""
    dfree = n1 + n2 - 2
    nc = dval / np.sqrt(1 / n1 + 1 / n2)
    crit = stats.t.ppf(1 - alpha / 2, dfree)
    return float(stats.nct.sf(crit, dfree, nc) + stats.nct.cdf(-crit, dfree, nc))


d80 = brentq(lambda dval: power_two_sample(dval, n_c, n_d) - 0.80, 0.01, 20.0)
power_at = {str(dv): power_two_sample(dv, n_c, n_d) for dv in [0.5, 0.8, 1.0, 1.5, 2.0, 3.0]}
required_n = {}
for target_d in [0.5, 0.8, 1.0, 1.2]:
    for n_per in range(2, 500):
        if power_two_sample(target_d, n_per, n_per) >= 0.80:
            required_n[str(target_d)] = int(n_per)
            break

print("=" * 72)
print("Power / sensitivity analysis (n = 3/group, two-sided alpha = .05)")
print(f"Minimum detectable |d| at 80% power: {d80:.4f}")
print("Power at n=3/group for selected true d:", {k: round(v, 4) for k, v in power_at.items()})
print("n per group for 80% power (future equal-variance design):", required_n)

# ---------------------------------------------------------------------------
# Bayesian JZS t-test (Rouder et al., 2009): BF10 and posterior for delta
# Model: independent normal, shared sigma; delta=(mu_Drug-mu_Control)/sigma;
# delta ~ Cauchy(0, r); p(mu, sigma) proportional to 1/sigma.
# ---------------------------------------------------------------------------
sse = float(np.sum((drug - drug.mean()) ** 2) + np.sum((control - control.mean()) ** 2))
n_eff = n_d * n_c / n_total
A = sse + n_eff * diff ** 2
a_jzs = A / 2.0


def jzs_log_marginal_delta(delta: np.ndarray) -> np.ndarray:
    """log p(data | delta) up to an additive constant independent of delta."""
    delta = np.atleast_1d(np.asarray(delta, dtype=float))
    b = n_eff * diff * delta
    t = b / (2.0 * np.sqrt(a_jzs))
    J0 = np.sqrt(np.pi) / (2.0 * np.sqrt(a_jzs)) * erfcx(-t)
    J1 = (1.0 + b * J0) / (2.0 * a_jzs)
    J2 = (J0 + b * J1) / (2.0 * a_jzs)
    J3 = (2.0 * J1 + b * J2) / (2.0 * a_jzs)
    J4 = (3.0 * J2 + b * J3) / (2.0 * a_jzs)
    return -n_eff * delta ** 2 / 2.0 + np.log(J4)


delta_grid = np.linspace(-20.0, 20.0, 80001)
logp_grid = jzs_log_marginal_delta(delta_grid)
log_m0 = float(jzs_log_marginal_delta(np.array([0.0]))[0])


def jzs_summary(r: float) -> dict:
    logw = logp_grid + stats.cauchy.logpdf(delta_grid, loc=0.0, scale=r)
    mx = float(np.max(logw))
    w = np.exp(logw - mx)
    area = float(np.trapezoid(w, delta_grid))
    log_bf10 = mx + np.log(area) - log_m0
    cdf = cumulative_trapezoid(w, delta_grid, initial=0.0)
    cdf = cdf / cdf[-1]
    q025, q50, q975 = np.interp([0.025, 0.5, 0.975], cdf, delta_grid)
    p_pos = float(np.trapezoid(w * (delta_grid > 0), delta_grid) / area)
    return {
        "r": float(r),
        "BF10": float(np.exp(log_bf10)),
        "log_BF10": float(log_bf10),
        "BF01": float(np.exp(-log_bf10)),
        "posterior_median_delta": float(q50),
        "posterior_ci95_delta": [float(q025), float(q975)],
        "posterior_prob_delta_gt0": p_pos,
    }


jzs_default = jzs_summary(1 / np.sqrt(2))
jzs_sensitivity = [jzs_summary(r) for r in [0.5, 1 / np.sqrt(2), 1.0]]

print("=" * 72)
print("Bayesian JZS t-test (shared variance; Cauchy prior on delta)")
for res in jzs_sensitivity:
    print(
        f"r={res['r']:.3f}: BF10={res['BF10']:.4f}, BF01={res['BF01']:.4f}, "
        f"posterior median delta={res['posterior_median_delta']:.3f}, "
        f"95% CrI [{res['posterior_ci95_delta'][0]:.3f}, "
        f"{res['posterior_ci95_delta'][1]:.3f}], "
        f"P(delta>0)={res['posterior_prob_delta_gt0']:.4f}"
    )

# ---------------------------------------------------------------------------
# Figures (publication-style, accessible Okabe-Ito colours, raw data shown)
# ---------------------------------------------------------------------------
OKABE_BLUE = "#0072B2"
OKABE_VERMILLION = "#D55E00"
INK = "#222222"
MUTED = "#555555"
GRID = "#E6E6E6"
COLORS = {"Control": OKABE_BLUE, "Drug": OKABE_VERMILLION}
MARKERS = {"Control": "o", "Drug": "^"}

BASE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.8,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.fontsize": 7.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


def save_figure(fig: plt.Figure, stem: str, description: str) -> None:
    png_path = OUTDIR / f"{stem}.png"
    pdf_path = OUTDIR / f"{stem}.pdf"
    fig.savefig(
        png_path, dpi=600, facecolor="white", edgecolor="none", transparent=False,
        metadata={"Title": stem, "Description": description, "Software": "Matplotlib"},
    )
    fig.savefig(
        pdf_path, dpi=600, facecolor="white", edgecolor="none", transparent=False,
        metadata={"Title": stem, "Subject": description, "Creator": "Matplotlib"},
    )
    plt.close(fig)


def make_figure1() -> None:
    with plt.rc_context(BASE_RC):
        fig, axes = plt.subplots(
            1, 2, figsize=(160 / 25.4, 68 / 25.4), layout="constrained",
            gridspec_kw={"width_ratios": [1.0, 1.12]},
        )
        # ---- Panel A: raw observations + mean +/- SD ----
        ax = axes[0]
        positions = {"Control": 0.0, "Drug": 1.0}
        for g in ["Control", "Drug"]:
            x = np.full(len(groups[g]), positions[g])
            ax.scatter(
                x, groups[g], s=44, marker=MARKERS[g], color=COLORS[g],
                edgecolors="white", linewidths=0.7, zorder=4,
            )
            m = desc[g]["mean"]
            sd = desc[g]["sd"]
            ax.errorbar(
                [positions[g]], [m], yerr=[sd], fmt="none", ecolor=INK,
                elinewidth=1.2, capsize=3.2, capthick=1.2, zorder=2.5,
            )
            ax.hlines(m, positions[g] - 0.17, positions[g] + 0.17,
                      color=INK, lw=1.6, zorder=3)
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(8.5, 18.5)
        ax.set_xticks([0, 1], ["Control\n(n = 3)", "Drug\n(n = 3)"])
        ax.set_yticks([8, 10, 12, 14, 16, 18])
        ax.set_ylabel("Score")
        ax.set_title("A  Individual observations", loc="left", pad=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.text(0.03, 0.97, "mean ± SD", transform=ax.transAxes,
                va="top", ha="left", fontsize=7.2, color=MUTED)

        # ---- Panel B: mean difference with Welch 95% CI ----
        ax = axes[1]
        ax.axvline(0.0, color="#777777", lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.errorbar(
            [diff], [0.0],
            xerr=[[diff - ci_welch[0]], [ci_welch[1] - diff]],
            fmt="o", color=INK, ecolor=INK, elinewidth=1.7, capsize=4.5,
            capthick=1.7, markersize=5.5, zorder=3,
        )
        ax.set_xlim(-1.2, 9.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_yticks([])
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_xlabel("Mean difference, Drug − Control (points)")
        ax.set_title("B  Mean difference (Welch 95% CI)", loc="left", pad=5)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.text(
            0.98, 0.96,
            f"Δ = {diff:.2f}\n95% CI [{ci_welch[0]:.2f}, {ci_welch[1]:.2f}]\n"
            f"Welch p = {p_welch:.3f}; perm. p = {p_perm_two:.3f}",
            transform=ax.transAxes, va="top", ha="right", fontsize=7.2, color=INK,
        )
        fig.get_layout_engine().set(w_pad=0.08, h_pad=0.05, wspace=0.08)
        save_figure(
            fig, "figure1",
            "Panel A: individual scores (n=3 per group) with group means and "
            "±1 SD error bars. Panel B: mean difference (Drug - Control) with "
            "Welch 95% CI, zero reference line, Welch p and exact permutation p.",
        )


def make_figure2() -> None:
    with plt.rc_context(BASE_RC):
        fig, axes = plt.subplots(
            1, 2, figsize=(160 / 25.4, 68 / 25.4), layout="constrained",
            gridspec_kw={"width_ratios": [1.0, 1.05]},
        )
        # ---- Panel A: exact permutation null distribution ----
        ax = axes[0]
        bins = np.arange(-4.5, 5.0, 1.0)
        centers = 0.5 * (bins[:-1] + bins[1:])
        counts, _ = np.histogram(perm_diffs, bins=bins)
        colors = [
            "#F2C4B3" if abs(c) >= 3.5 else "#C8C8C8" for c in centers
        ]
        ax.bar(centers, counts, width=0.88, color=colors, edgecolor="#6B6B6B",
               linewidth=0.5, zorder=2)
        for val in (-abs(diff), abs(diff)):
            ax.axvline(val, color=OKABE_VERMILLION, lw=1.2, ls=(0, (4, 2)), zorder=3)
        ax.set_xlim(-4.9, 4.9)
        ax.set_ylim(0, 6.0)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_yticks([0, 1, 2, 3, 4])
        ax.set_xlabel("Mean difference under random allocation (points)")
        ax.set_ylabel("Number of allocations (of 20)")
        ax.set_title("A  Exact permutation distribution", loc="left", pad=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.text(
            0.12, 0.97,
            f"20 possible 3-vs-3 splits\nObserved ±{abs(diff):.2f} "
            f"(highlighted): {n_extreme_two}/20\nexact two-sided p = "
            f"{p_perm_two:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.0, color=INK,
        )
        # ---- Panel B: power / sensitivity curve ----
        ax = axes[1]
        dvals = np.linspace(0.0, 5.0, 501)
        powers = np.array([power_two_sample(dv, n_c, n_d) for dv in dvals])
        ax.plot(dvals, powers, color=OKABE_BLUE, lw=1.8, zorder=3)
        ax.axhline(0.80, color="#777777", lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.axvline(d80, color="#777777", lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.plot([d80], [0.80], marker="o", ms=4.5, color=OKABE_VERMILLION,
                markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        ax.annotate(
            f"d = {d80:.2f}\n(80% power)", xy=(d80, 0.80),
            xytext=(d80 + 0.25, 0.58), fontsize=7.2, color=INK,
            arrowprops=dict(arrowstyle="-", lw=0.7, color=MUTED),
        )
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("True standardized effect (Cohen's d)")
        ax.set_ylabel("Power (two-sided α = .05)")
        ax.set_title("B  Sensitivity (n = 3 per group)", loc="left", pad=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.text(0.03, 0.96, "equal-variance t-test",
                transform=ax.transAxes, va="top", ha="left", fontsize=7.0, color=MUTED)
        fig.get_layout_engine().set(w_pad=0.08, h_pad=0.05, wspace=0.08)
        save_figure(
            fig, "figure2",
            "Panel A: exact permutation distribution of the mean difference over "
            "all 20 allocations (3 vs 3); highlighted extreme allocations yield "
            "two-sided p = 2/20 = 0.100. Panel B: power as a function of true "
            "Cohen's d for n=3 per group, two-sided alpha=.05; 80% power requires "
            "d = 3.07.",
        )


make_figure1()
make_figure2()

# ---------------------------------------------------------------------------
# Machine-readable results and export checks
# ---------------------------------------------------------------------------
results = {
    "data": {
        "path": str(DATA_PATH),
        "n_rows": int(len(df)),
        "n_missing": int(df["score"].isna().sum()),
        "groups": {g: [float(v) for v in x] for g, x in groups.items()},
    },
    "descriptives": desc,
    "assumptions": {
        "shapiro_wilk": {
            g: {"W": float(r.statistic), "p": float(r.pvalue)}
            for g, r in shapiro.items()
        },
        "levene_median": {
            "F": float(levene_median.statistic),
            "df1": 1,
            "df2": int(n_total - 2),
            "p": float(levene_median.pvalue),
        },
        "levene_mean": {
            "F": float(levene_mean.statistic),
            "df1": 1,
            "df2": int(n_total - 2),
            "p": float(levene_mean.pvalue),
        },
        "outliers_iqr": outliers,
    },
    "primary_welch": {
        "mean_difference": diff,
        "se": se_welch,
        "df": df_welch,
        "t": t_welch,
        "p_two_sided": p_welch,
        "ci95": ci_welch,
    },
    "student_t": {
        "pooled_sd": sp,
        "df": df_student,
        "t": t_student,
        "p_two_sided": p_student,
        "ci95": ci_student,
    },
    "effect_size": {
        "cohen_d": cohen_d,
        "cohen_d_ci95_noncentral_t": ci_d,
        "hedges_g": hedges_g,
        "hedges_J": J,
    },
    "exact_tests": {
        "permutation": {
            "n_allocations": n_perm,
            "observed_abs_diff": abs(diff),
            "n_extreme_two_sided": n_extreme_two,
            "p_two_sided": p_perm_two,
            "p_one_sided": p_perm_one,
            "min_attainable_two_sided_p": 2 / n_perm,
        },
        "mann_whitney": {
            "U": float(mw.statistic),
            "p_two_sided": float(mw.pvalue),
            "rank_biserial_r": float(rank_biserial),
        },
    },
    "power_sensitivity": {
        "n_per_group": int(n_c),
        "alpha_two_sided": ALPHA,
        "min_detectable_d_80pct": float(d80),
        "power_at_d": power_at,
        "n_per_group_future_80pct": required_n,
    },
    "bayesian_jzs": {
        "model": "independent normal, shared sigma; delta=(mu_Drug-mu_Control)/sigma; "
                 "delta ~ Cauchy(0, r); p(mu, sigma) proportional to 1/sigma",
        "default_r": float(1 / np.sqrt(2)),
        "default": jzs_default,
        "prior_sensitivity": jzs_sensitivity,
    },
    "software": {
        "python": f"{__import__('sys').version.split()[0]}",
        "numpy": np.__version__,
        "scipy": stats.__version__ if hasattr(stats, "__version__") else "1.17.1",
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "seed": SEED,
    },
}
# scipy.stats has no __version__ in some versions; use importlib.metadata safely
try:
    from importlib.metadata import version
    results["software"]["scipy"] = version("scipy")
except Exception:
    pass

with open(OUTDIR / "results.json", "w", encoding="utf-8") as fh:
    json.dump(results, fh, ensure_ascii=False, indent=2)

# Export checks: verify PNG files exist, are opaque, and record dimensions/DPI
try:
    from PIL import Image
    for stem in ["figure1", "figure2"]:
        png_path = OUTDIR / f"{stem}.png"
        with Image.open(png_path) as im:
            info = {
                "file": png_path.name,
                "size_px": list(im.size),
                "mode": im.mode,
                "dpi": list(im.info.get("dpi", ())),
                "alpha_extrema": (
                    im.getchannel("A").getextrema() if "A" in im.getbands() else None
                ),
            }
            print("PNG check:", info)
except Exception as exc:  # pragma: no cover
    print("PNG check skipped:", exc)

print("=" * 72)
print("Saved outputs to:", OUTDIR)
for p in sorted(OUTDIR.glob("figure*")):
    print(" -", p.name, f"({p.stat().st_size / 1024:.1f} KiB)")
print(" - results.json")
