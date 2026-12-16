#!/usr/bin/env python3
"""t11: Two-group comparison with very small samples (n = 3 per group).

Reads the task data, checks distributional assumptions, runs an exact
permutation test / exact Mann-Whitney test as the assumption-light primary
analysis, and reports parametric (Welch t) results and effect sizes with 95%
CIs as a sensitivity analysis. Produces a publication-ready two-panel figure.

Usage:
    python analysis.py [--data PATH] [--outdir PATH]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats, optimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTDIR = SCRIPT_DIR
DEFAULT_DATA = SCRIPT_DIR.parents[2] / "tasks" / "t11_small_n" / "data.csv"


def hedges_g(x: np.ndarray, y: np.ndarray) -> dict:
    """Standardized mean difference (Drug - Control) with small-sample correction."""
    n1, n2 = len(x), len(y)
    m1, m2 = x.mean(), y.mean()
    s1, s2 = x.std(ddof=1), y.std(ddof=1)
    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    d = (m2 - m1) / sp
    df = n1 + n2 - 2
    J = 1 - 3 / (4 * df - 1)
    g = d * J
    # 95% CI for d via noncentral t inversion; scale by J for g.
    se_factor = np.sqrt(1 / n1 + 1 / n2)
    t_obs = d / se_factor

    def cdf(delta):
        return stats.nct.cdf(t_obs, df, delta)

    lower_d = optimize.brentq(lambda delta: cdf(delta) - 0.975, 0.0, max(t_obs, 0.1))
    upper_d = optimize.brentq(lambda delta: cdf(delta) - 0.025, max(t_obs, 0.1), 20.0)
    return {
        "d": float(d),
        "d_ci_low": float(lower_d),
        "d_ci_high": float(upper_d),
        "J": float(J),
        "g": float(g),
        "g_ci_low": float(lower_d * J),
        "g_ci_high": float(upper_d * J),
        "sp": float(sp),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    assert list(df.columns) == ["group", "score"], df.columns
    assert df["group"].isin(["Control", "Drug"]).all()
    assert df["score"].notna().all()

    c = df.loc[df["group"] == "Control", "score"].to_numpy(float)
    d = df.loc[df["group"] == "Drug", "score"].to_numpy(float)
    n1, n2 = len(c), len(d)
    m1, m2 = c.mean(), d.mean()
    s1, s2 = c.std(ddof=1), d.std(ddof=1)
    diff = m2 - m1

    # --- Descriptives ---
    def desc(x):
        n = len(x)
        m = x.mean()
        s = x.std(ddof=1)
        se = s / np.sqrt(n)
        tcrit = stats.t.ppf(0.975, n - 1)
        return {
            "n": int(n),
            "mean": float(m),
            "sd": float(s),
            "median": float(np.median(x)),
            "min": float(x.min()),
            "max": float(x.max()),
            "ci_low": float(m - tcrit * se),
            "ci_high": float(m + tcrit * se),
        }

    desc_c, desc_d = desc(c), desc(d)

    # --- Assumption checks (all severely underpowered at n = 3/group) ---
    sh_c = stats.shapiro(c)
    sh_d = stats.shapiro(d)
    resid = np.concatenate([c - c.mean(), d - d.mean()])
    sh_resid = stats.shapiro(resid)
    lev = stats.levene(c, d, center="median")
    var_ratio = s2**2 / s1**2
    f_p = 2 * min(stats.f.cdf(var_ratio, n2 - 1, n1 - 1),
                  stats.f.sf(var_ratio, n2 - 1, n1 - 1))

    # --- Parametric sensitivity analysis: Welch t ---
    welch = stats.ttest_ind(c, d, equal_var=False)  # Control - Drug
    se_w = np.sqrt(s1**2 / n1 + s2**2 / n2)
    df_w = (s1**2 / n1 + s2**2 / n2) ** 2 / (
        (s1**2 / n1) ** 2 / (n1 - 1) + (s2**2 / n2) ** 2 / (n2 - 1)
    )
    tcrit_w = stats.t.ppf(0.975, df_w)
    diff_ci = (diff - tcrit_w * se_w, diff + tcrit_w * se_w)
    student = stats.ttest_ind(c, d, equal_var=True)

    eff = hedges_g(c, d)

    # --- Exact permutation test over all C(6,3)=20 allocations ---
    all_vals = np.concatenate([c, d])
    perm_diffs = []
    for idx in itertools.combinations(range(n1 + n2), n1):
        a = all_vals[list(idx)]
        b = np.delete(all_vals, list(idx))
        perm_diffs.append(b.mean() - a.mean())
    perm_diffs = np.array(perm_diffs)
    tol = 1e-9
    p_perm_two = float(np.mean(np.abs(perm_diffs) >= abs(diff) - tol))
    p_perm_one = float(np.mean(perm_diffs >= diff - tol))

    # --- Exact Mann-Whitney U (rank-based corroboration) ---
    mwu = stats.mannwhitneyu(c, d, alternative="two-sided", method="exact")
    rank_biserial = 1 - 2 * mwu.statistic / (n1 * n2)
    prob_superiority = float(np.mean([(b > a) for a in c for b in d]))

    # --- Minimum detectable effect (80% power, two-sided alpha=.05, n=3/group) ---
    df_s = n1 + n2 - 2
    tcrit_s = stats.t.ppf(0.975, df_s)

    def power_d(delta):
        ncp = delta * np.sqrt(n1 * n2 / (n1 + n2))
        return float(stats.nct.sf(tcrit_s, df_s, ncp) + stats.nct.cdf(-tcrit_s, df_s, ncp))

    mdes_d = optimize.brentq(lambda delta: power_d(delta) - 0.80, 0.0, 4.0)
    mdes_g = mdes_d * (1 - 3 / (4 * df_s - 1))

    # --- Bootstrap sensitivity (percentile CI; anti-conservative at n=3) ---
    rng = np.random.default_rng(20261216)
    B = 20000
    bc = rng.choice(c, size=(B, n1), replace=True)
    bd = rng.choice(d, size=(B, n2), replace=True)
    boot_diff = bd.mean(axis=1) - bc.mean(axis=1)
    boot_ci = np.percentile(boot_diff, [2.5, 97.5])

    summary = {
        "n_control": n1,
        "n_drug": n2,
        "control": desc_c,
        "drug": desc_d,
        "mean_difference_drug_minus_control": float(diff),
        "mean_difference_ci_welch_95": [float(diff_ci[0]), float(diff_ci[1])],
        "welch_t": float(welch.statistic),
        "welch_df": float(df_w),
        "welch_p": float(welch.pvalue),
        "student_t": float(student.statistic),
        "student_df": int(df_s),
        "student_p": float(student.pvalue),
        "shapiro_control": {"W": float(sh_c.statistic), "p": float(sh_c.pvalue)},
        "shapiro_drug": {"W": float(sh_d.statistic), "p": float(sh_d.pvalue)},
        "shapiro_residuals": {"W": float(sh_resid.statistic), "p": float(sh_resid.pvalue)},
        "levene_median": {"F": float(lev.statistic), "p": float(lev.pvalue)},
        "variance_ratio_drug_over_control": float(var_ratio),
        "variance_F_p_two_sided": float(f_p),
        "hedges_g": eff,
        "permutation": {
            "n_allocations": int(len(perm_diffs)),
            "observed_difference": float(diff),
            "p_two_sided": p_perm_two,
            "p_one_sided": p_perm_one,
            "min_attainable_two_sided_p": float(2 / len(perm_diffs)),
        },
        "mann_whitney": {
            "U_control": float(mwu.statistic),
            "p_exact_two_sided": float(mwu.pvalue),
            "rank_biserial": float(rank_biserial),
            "probability_of_superiority": prob_superiority,
        },
        "hodges_lehmann_shift": float(np.median([b - a for a in c for b in d])),
        "mdes_d_80pct_power": float(mdes_d),
        "mdes_g_80pct_power": float(mdes_g),
        "bootstrap_diff_ci_95_percentile": [float(boot_ci[0]), float(boot_ci[1])],
    }
    (args.outdir / "results_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # ------------------------- Figure -------------------------
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "legend.frameon": False,
    })
    col_c = "#0072B2"
    col_d = "#D55E00"
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [1, 1.05]},
        constrained_layout=True,
    )

    # Panel A: individual data points + mean and 95% CI of the mean
    jitter = np.array([-0.12, 0.0, 0.12])
    for xpos, vals, col, label in [(0, c, col_c, "Control"), (1, d, col_d, "Drug")]:
        order = np.argsort(vals)
        y = vals[order]
        m = vals.mean()
        s = vals.std(ddof=1)
        n = len(vals)
        tc = stats.t.ppf(0.975, n - 1)
        lo, hi = m - tc * s / np.sqrt(n), m + tc * s / np.sqrt(n)
        # Mean drawn as a horizontal bar with vertical 95% CI; points on top.
        ax1.errorbar(
            xpos, m, yerr=[[m - lo], [hi - m]], fmt="_", markersize=15,
            markeredgewidth=2.2, color="black", ecolor="black",
            elinewidth=1.4, capsize=6, capthick=1.4, zorder=2,
            label="Mean ± 95% CI" if xpos == 0 else None,
        )
        ax1.scatter(
            xpos + jitter[:len(y)], y, s=54, color=col, edgecolor="black",
            linewidth=0.6, zorder=4, alpha=0.95,
            label="Individual score" if xpos == 0 else None,
        )

    ax1.set_xticks([0, 1])
    ax1.set_xticklabels([f"Control\n(n = {n1})", f"Drug\n(n = {n2})"])
    ax1.set_xlim(-0.45, 1.45)
    ax1.set_ylim(7.6, 21.2)
    ax1.set_ylabel("Score (arbitrary units)")
    ax1.set_title("A  Individual data and group means", loc="left", fontweight="bold")
    ax1.grid(axis="y", color="0.88", linewidth=0.6, zorder=0)
    ax1.tick_params(axis="x", length=0, pad=4)
    ax1.legend(loc="upper left", fontsize=7.4, handletextpad=0.5, borderaxespad=0.2)
    ax1.text(
        0.99, 0.98,
        f"Welch t({df_w:.2f}) = {abs(welch.statistic):.2f}, p = {welch.pvalue:.3f}\n"
        f"Exact permutation p = {p_perm_two:.3f}",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="0.8", linewidth=0.6),
    )

    # Panel B: exact permutation null distribution
    bins = np.linspace(-5, 5, 11)
    counts, edges, patches = ax2.hist(
        perm_diffs, bins=bins, color="#BDBDBD", edgecolor="white", linewidth=0.8, zorder=2
    )
    # color extreme bins (two-sided p region)
    for patch, left, right in zip(patches, edges[:-1], edges[1:]):
        if abs(0.5 * (left + right)) >= abs(diff):
            patch.set_facecolor(col_d)
            patch.set_alpha(0.85)
    ax2.axvline(diff, color="#A02020", linestyle="--", linewidth=1.3, zorder=3)
    ax2.axvline(-diff, color="#A02020", linestyle="--", linewidth=1.0, zorder=3, alpha=0.7)
    ax2.annotate(
        f"observed\n+{diff:.2f}", xy=(diff, 1.1), xytext=(2.65, 3.55),
        arrowprops=dict(arrowstyle="->", color="#A02020", lw=0.9),
        ha="center", va="center", fontsize=7.5, color="#A02020",
    )
    ax2.set_xlim(-5, 5)
    ax2.set_ylim(0, max(counts) + 1.4)
    ax2.set_xlabel("Mean difference, Drug − Control (score units)")
    ax2.set_ylabel("Permutation allocations (count)")
    ax2.set_title("B  Exact permutation null distribution", loc="left", fontweight="bold")
    ax2.grid(axis="y", color="0.9", linewidth=0.6, zorder=0)
    ax2.text(
        0.02, 0.98,
        f"20 allocations; two-sided exact p = 2/20 = {p_perm_two:.3f}",
        transform=ax2.transAxes, ha="left", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="0.8", linewidth=0.6),
    )
    ax2.legend(
        handles=[
            Patch(facecolor="#BDBDBD", edgecolor="white", label="Other allocations"),
            Patch(facecolor=col_d, edgecolor="white", alpha=0.85, label="|difference| ≥ observed"),
        ],
        loc="upper left", bbox_to_anchor=(0.0, 0.87), fontsize=7.2,
        handlelength=1.0, borderaxespad=0.2,
    )

    fig.savefig(args.outdir / "figure1.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(args.outdir / "figure1.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Console summary
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
