# -*- coding: utf-8 -*-
"""Analysis for t10: small-sample 2x2 contingency table (treatment A/B x response Yes/No).

Primary test: Fisher's exact test (two-sided).
Effect sizes: odds ratio (conditional MLE with exact CI; sample OR with Woolf CI),
risk difference (Newcombe/Wilson 95% CI), relative risk (Katz log CI).
Outputs: figure1.png / figure1.pdf in this script's directory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats.contingency import odds_ratio

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t10_categorical_fisher\data.csv"
)

Z95 = stats.norm.ppf(0.975)


def wilson_ci(k: int, n: int, z: float = Z95):
    """Wilson score interval for a binomial proportion."""
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def main():
    df = pd.read_csv(DATA)

    # ---- Validate data ------------------------------------------------------
    assert list(df.columns) == ["treatment", "response"], df.columns
    assert set(df["treatment"].unique()) == {"A", "B"}
    assert set(df["response"].unique()) == {"Yes", "No"}
    assert not df.isna().any().any()

    # ---- Contingency table: rows A, B; columns Yes, No ----------------------
    tab = pd.crosstab(df["treatment"], df["response"]).reindex(
        index=["A", "B"], columns=["Yes", "No"], fill_value=0
    )
    table = tab.to_numpy()
    n_total = table.sum()
    print("Contingency table (rows = treatment, columns = response):")
    print(tab)
    print(f"Total n = {n_total}\n")

    # ---- Descriptive statistics --------------------------------------------
    desc = {}
    for group in ["A", "B"]:
        sub = df[df["treatment"] == group]
        n = len(sub)
        k = int((sub["response"] == "Yes").sum())
        p = k / n
        lo, hi = wilson_ci(k, n)
        desc[group] = dict(n=n, yes=k, no=n - k, pct=100 * p,
                           ci_lo=100 * lo, ci_hi=100 * hi)
        print(f"Treatment {group}: n={n}, Yes={k}, No={n-k}, "
              f"{100*p:.1f}% (95% Wilson CI {100*lo:.1f}%–{100*hi:.1f}%)")

    # ---- Assumption checks --------------------------------------------------
    chi2, p_chi2, dof, expected = stats.chi2_contingency(table, correction=False)
    min_expected = expected.min()
    print("\nAssumption checks for chi-square:")
    print("Expected cell counts:\n", np.round(expected, 2))
    print(f"Minimum expected count = {min_expected:.2f} "
          f"(Cochran rule: all expected >= 5 -> "
          f"{'met' if min_expected >= 5 else 'NOT met'})")
    print("Outcome is binary, so normality and variance-homogeneity tests are "
          "not applicable; the relevant assumption is adequate expected counts.")
    print(f"Pearson chi-square = {chi2:.4f}, df = {dof}, p = {p_chi2:.6f}")
    chi2_y, p_y, _, _ = stats.chi2_contingency(table, correction=True)
    print(f"Yates-corrected chi-square = {chi2_y:.4f}, p = {p_y:.6f}")

    # ---- Primary test: Fisher's exact test (two-sided) ----------------------
    fisher = stats.fisher_exact(table, alternative="two-sided")
    odds_ratio_stat = float(fisher.statistic)  # sample odds ratio (a*d)/(b*c)
    p_fisher = float(fisher.pvalue)
    fisher_less = stats.fisher_exact(table, alternative="less")
    fisher_greater = stats.fisher_exact(table, alternative="greater")
    print("\nFisher's exact test (two-sided):")
    print(f"  p = {p_fisher:.6f}")
    print(f"  one-sided (less, A<B): p = {fisher_less.pvalue:.6f}")
    print(f"  one-sided (greater, A>B): p = {fisher_greater.pvalue:.6f}")

    # ---- Effect sizes and 95% CIs ------------------------------------------
    # Odds ratio: conditional MLE (exact CI) and sample OR (Woolf CI)
    or_cond = odds_ratio(table, kind="conditional")
    or_cond_ci = or_cond.confidence_interval(0.95)
    a, b, c, d = [int(x) for x in table.ravel()]  # a=AYes, b=ANo, c=BYes, d=BNo
    se_log_or = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    or_woolf_lo = np.exp(np.log(odds_ratio_stat) - Z95 * se_log_or)
    or_woolf_hi = np.exp(np.log(odds_ratio_stat) + Z95 * se_log_or)

    # Risk difference with Newcombe hybrid Wilson-score interval
    pA, pB = desc["A"]["pct"] / 100, desc["B"]["pct"] / 100
    rd = pA - pB
    la, ua = wilson_ci(desc["A"]["yes"], desc["A"]["n"])
    lb, ub = wilson_ci(desc["B"]["yes"], desc["B"]["n"])
    rd_lo = rd - np.sqrt((pA - la) ** 2 + (ub - pB) ** 2)
    rd_hi = rd + np.sqrt((ua - pA) ** 2 + (pB - lb) ** 2)

    # Relative risk with Katz log interval
    rr = pA / pB
    se_log_rr = np.sqrt(1 / desc["A"]["yes"] - 1 / desc["A"]["n"]
                        + 1 / desc["B"]["yes"] - 1 / desc["B"]["n"])
    rr_lo = np.exp(np.log(rr) - Z95 * se_log_rr)
    rr_hi = np.exp(np.log(rr) + Z95 * se_log_rr)

    print("\nEffect sizes (A relative to B):")
    print(f"  Odds ratio (sample) = {odds_ratio_stat:.2f}, "
          f"Woolf 95% CI [{or_woolf_lo:.2f}, {or_woolf_hi:.2f}]")
    print(f"  Odds ratio (conditional MLE) = {float(or_cond.statistic):.2f}, "
          f"exact 95% CI [{float(or_cond_ci.low):.2f}, {float(or_cond_ci.high):.2f}]")
    print(f"  Risk difference = {100*rd:.1f} percentage points, "
          f"95% CI [{100*rd_lo:.1f}, {100*rd_hi:.1f}]")
    print(f"  Relative risk = {rr:.2f}, 95% CI [{rr_lo:.2f}, {rr_hi:.2f}]")

    # Two-sided randomization p-value based on |difference in proportions|
    # (fixed margins; hypergeometric distribution) as a robustness check.
    x_max = min(desc["A"]["n"], int(table[0].sum()))
    x_min = max(0, int(table[0].sum()) - desc["B"]["n"])
    xs = np.arange(x_min, x_max + 1)
    pmf = stats.hypergeom.pmf(xs, n_total, int(table[0].sum()), desc["A"]["n"])
    diffs = np.abs(xs / desc["A"]["n"] - (int(table[0].sum()) - xs) / desc["B"]["n"])
    p_perm = float(pmf[diffs >= abs(rd) - 1e-12].sum())
    print(f"\nRandomization/permutation two-sided p (|risk difference| >= observed) "
          f"= {p_perm:.6f}")

    # ---- Figure -------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.0, 4.2), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    groups = ["A", "B"]
    colors = {"A": "#4C72B0", "B": "#DD8452"}
    rng = np.random.default_rng(42)

    # Panel A: response rate with Wilson 95% CI and individual data points
    for i, g in enumerate(groups):
        d = desc[g]
        ax1.bar(i, d["pct"], width=0.55, color=colors[g], alpha=0.80,
                edgecolor="black", linewidth=0.8, zorder=2)
        ax1.errorbar(i, d["pct"],
                     yerr=[[d["pct"] - d["ci_lo"]], [d["ci_hi"] - d["pct"]]],
                     fmt="none", ecolor="black", elinewidth=1.4, capsize=5,
                     capthick=1.4, zorder=4)
        # Individual observations: Yes = 100%, No = 0%
        vals = np.where(df.loc[df["treatment"] == g, "response"].to_numpy() == "Yes",
                        100.0, 0.0)
        jitter = rng.uniform(-0.16, 0.16, size=len(vals))
        ax1.scatter(i + jitter, vals, s=26, facecolor="white", edgecolor="black",
                    linewidth=0.9, zorder=5)

    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["A", "B"])
    ax1.set_xlabel("Treatment group")
    ax1.set_ylabel("Response rate (% of patients with Yes)")
    ax1.set_ylim(-6, 122)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title("A  Response rate with 95% Wilson CI", loc="left",
                  fontweight="bold", pad=14)

    # Annotate counts: inside the bar when tall enough, otherwise just above it
    for i, g in enumerate(groups):
        d = desc[g]
        if d["pct"] >= 35:
            ax1.text(i, d["pct"] / 2, f"Yes {d['yes']}/{d['n']}", ha="center",
                     va="center", color="white", fontweight="bold", fontsize=9.5)
        else:
            ax1.text(i, d["pct"] + 4, f"Yes {d['yes']}/{d['n']}", ha="center",
                     va="bottom", fontsize=9.5, zorder=6,
                     bbox=dict(facecolor="white", edgecolor="none", pad=1.2))

    # Significance bracket
    y = 108
    ax1.plot([0, 0, 1, 1], [y, y + 3, y + 3, y], color="black", linewidth=0.9)
    ax1.text(0.5, y + 5.0, "Fisher exact p = 0.0055", ha="center", va="bottom",
             fontsize=9)

    ax1.legend(
        handles=[
            plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                       markeredgecolor="black", markersize=6,
                       label="Individual observation (Yes = 100%, No = 0%)"),
            plt.Line2D([], [], color="black", linewidth=1.4,
                       label="Error bars: 95% Wilson CI"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=1, frameon=False,
        fontsize=8.2, handletextpad=0.6,
    )

    # Panel B: stacked counts of Yes/No
    yes_counts = np.array([desc[g]["yes"] for g in groups])
    no_counts = np.array([desc[g]["no"] for g in groups])
    x = np.arange(2)
    ax2.bar(x, yes_counts, width=0.55, color="#55A868", edgecolor="black",
            linewidth=0.8, label="Yes", zorder=2)
    ax2.bar(x, no_counts, width=0.55, bottom=yes_counts, color="#C44E52",
            edgecolor="black", linewidth=0.8, label="No", zorder=2)
    for i, g in enumerate(groups):
        yc, nc = desc[g]["yes"], desc[g]["no"]
        ax2.text(i, yc / 2, str(yc), ha="center", va="center", color="white",
                 fontweight="bold", fontsize=10)
        ax2.text(i, yc + nc / 2, str(nc), ha="center", va="center", color="white",
                 fontweight="bold", fontsize=10)
        ax2.text(i, 10.35, f"n = {desc[g]['n']}", ha="center", va="bottom", fontsize=9)

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["A", "B"])
    ax2.set_xlabel("Treatment group")
    ax2.set_ylabel("Number of patients (count)")
    ax2.set_ylim(0, 12.2)
    ax2.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax2.set_title("B  Response counts", loc="left", fontweight="bold")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2,
               frameon=False, fontsize=8.5, handlelength=1.2)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30, wspace=0.30)
    fig.savefig(HERE / "figure1.png", dpi=300, bbox_inches="tight")
    fig.savefig(HERE / "figure1.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- Print summary values used in report -------------------------------
    summary = pd.DataFrame([
        {"treatment": g, "n": desc[g]["n"], "yes": desc[g]["yes"],
         "no": desc[g]["no"], "response_pct": round(desc[g]["pct"], 1),
         "wilson_lo": round(desc[g]["ci_lo"], 1),
         "wilson_hi": round(desc[g]["ci_hi"], 1)}
        for g in groups
    ])
    print("\nDescriptive summary:")
    print(summary.to_string(index=False))
    print("\nSaved figure1.png and figure1.pdf to", HERE)


if __name__ == "__main__":
    main()
