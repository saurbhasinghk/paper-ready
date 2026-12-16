"""t05_paired_nonnormal: paired pre-post analysis with outlying differences.

Reads data.csv (subject, pre, post) and produces:
  - descriptive statistics and assumption checks
  - Wilcoxon signed-rank test (primary, exact), Hodges-Lehmann estimate/CI
  - sign test, paired t-test, and sensitivity analysis excluding IQR outliers
  - figure1.png / figure1.pdf (publication-ready two-panel figure)
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


OUTDIR = Path(__file__).resolve().parent
DATA_PATH = OUTDIR.parents[2] / "tasks" / "t05_paired_nonnormal" / "data.csv"


def summarize(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)),
        "se": float(stats.sem(x)),
        "median": float(np.median(x)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def wilcoxon_distribution(n: int) -> tuple[np.ndarray, int]:
    """Exact null distribution of the Wilcoxon signed-rank positive-rank sum."""
    total_ranks = n * (n + 1) // 2
    counts = [0] * (total_ranks + 1)
    counts[0] = 1
    for k in range(1, n + 1):
        for s in range(total_ranks, k - 1, -1):
            counts[s] += counts[s - k]
    return np.asarray(counts, dtype=float), 2 ** n


def wilcoxon_details(post: np.ndarray, pre: np.ndarray, alpha: float = 0.05) -> dict:
    d = np.asarray(post, float) - np.asarray(pre, float)
    n = d.size
    ranks = stats.rankdata(np.abs(d))
    w_pos = float(ranks[d > 0].sum())
    w_neg = float(ranks[d < 0].sum())
    total_ranks = n * (n + 1) / 2
    w_min = min(w_pos, w_neg)

    counts, two_n = wilcoxon_distribution(n)
    cdf = np.cumsum(counts) / two_n
    p_exact = min(1.0, 2.0 * cdf[int(round(w_min))])

    # Largest critical value k with P(W+ <= k) <= alpha/2 (exact, conservative CI)
    k_crit = max(k for k in range(len(cdf)) if cdf[k] <= alpha / 2.0)

    # Hodges-Lehmann shift estimate: median of Walsh averages; exact distribution-free CI
    walsh = np.sort(np.array([(d[i] + d[j]) / 2.0 for i in range(n) for j in range(i, n)]))
    hl = float(np.median(walsh))
    hl_ci = (float(walsh[k_crit]), float(walsh[len(walsh) - 1 - k_crit]))

    return {
        "W_pos": w_pos,
        "W_neg": w_neg,
        "W_min": w_min,
        "total_ranks": total_ranks,
        "p_exact": float(p_exact),
        "rank_biserial": float((w_pos - w_neg) / total_ranks),
        "hl_estimate": hl,
        "hl_ci_low": hl_ci[0],
        "hl_ci_high": hl_ci[1],
        "k_crit": int(k_crit),
    }


def paired_t_details(post: np.ndarray, pre: np.ndarray) -> dict:
    d = np.asarray(post, float) - np.asarray(pre, float)
    n = d.size
    res = stats.ttest_rel(post, pre)
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = float(sd / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.975, n - 1))
    ci = (mean - tcrit * se, mean + tcrit * se)
    return {
        "mean": mean,
        "sd": sd,
        "se": se,
        "t": float(res.statistic),
        "df": int(n - 1),
        "p": float(res.pvalue),
        "ci_low": ci[0],
        "ci_high": ci[1],
        "dz": float(mean / sd),
    }


def sign_test_details(d: np.ndarray) -> dict:
    n_pos = int((d > 0).sum())
    n_neg = int((d < 0).sum())
    n_zero = int((d == 0).sum())
    res = stats.binomtest(n_pos, n_pos + n_neg, 0.5, alternative="two-sided")
    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_zero": n_zero,
        "p": float(res.pvalue),
        "proportion_negative": float(n_neg / (n_pos + n_neg)),
    }


def make_figure(df: pd.DataFrame, diff: np.ndarray, outliers: set[str],
                stats_for_plot: dict, out_png: Path, out_pdf: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    blue = "#4c78a8"
    blue_light = "#a9bdd2"
    orange = "#d94801"
    dark = "#1f2933"
    grid = "#e6e9ec"

    fig, axes = plt.subplots(
        1, 2, figsize=(7.6, 3.65),
        gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.30},
    )
    axA, axB = axes

    # ---------------- Panel A: paired trajectories ----------------
    pre = df["pre"].to_numpy(float)
    post = df["post"].to_numpy(float)
    is_out = df["subject"].isin(outliers).to_numpy()

    for i in range(len(df)):
        if is_out[i]:
            continue
        axA.plot([0, 1], [pre[i], post[i]], color=blue_light, lw=1.0, alpha=0.9, zorder=1)
        axA.scatter([0, 1], [pre[i], post[i]], s=13, color=blue, alpha=0.80,
                    edgecolors="white", linewidths=0.45, zorder=2)

    for i in np.where(is_out)[0]:
        axA.plot([0, 1], [pre[i], post[i]], color=orange, lw=1.9, alpha=0.95, zorder=4)
        axA.scatter([0, 1], [pre[i], post[i]], s=38, color=orange, alpha=1.0,
                    edgecolors="white", linewidths=0.6, zorder=5)
        axA.annotate(
            f"{df['subject'].iloc[i]} ({diff[i]:+.0f})",
            xy=(1, post[i]), xytext=(1.055, post[i]),
            va="center", ha="left", fontsize=7.6, color=orange, fontweight="bold",
            annotation_clip=False, zorder=6,
        )

    # Group medians
    med_pre, med_post = float(np.median(pre)), float(np.median(post))
    axA.plot([0, 1], [med_pre, med_post], color=dark, lw=2.4, zorder=7,
             marker="D", markersize=5.8, markerfacecolor="white",
             markeredgecolor=dark, markeredgewidth=1.2)

    axA.set_xlim(-0.18, 1.58)
    axA.set_ylim(101.0, 169.0)
    axA.set_xticks([0, 1], ["Pre", "Post"])
    axA.set_ylabel("Score (units)")
    axA.yaxis.set_major_locator(MultipleLocator(10))
    axA.grid(axis="y", color=grid, lw=0.6, zorder=0)
    axA.set_axisbelow(True)

    handles = [
        Line2D([0], [0], color=blue, lw=1.3, marker="o", markersize=4.5,
               markerfacecolor=blue, markeredgecolor="white", label=f"Non-outlier (n = {len(df) - len(outliers)})"),
        Line2D([0], [0], color=orange, lw=1.8, marker="o", markersize=5.5,
               markerfacecolor=orange, markeredgecolor="white", label=f"Outlier (n = {len(outliers)})"),
        Line2D([0], [0], color=dark, lw=2.2, marker="D", markersize=5.5,
               markerfacecolor="white", markeredgecolor=dark, label="Group median"),
    ]
    axA.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.8,
               borderaxespad=0.2, labelspacing=0.35)
    axA.text(-0.165, 1.035, "A", transform=axA.transAxes,
             fontsize=12.5, fontweight="bold", va="bottom", ha="left", color=dark)

    # ---------------- Panel B: distribution of differences ----------------
    rng = np.random.default_rng(20261216)
    jitter = rng.uniform(-0.105, 0.105, size=len(diff))
    x_pts = 0.14 + jitter

    bp = axB.boxplot(
        diff, positions=[-0.24], widths=0.26, patch_artist=True, showfliers=False,
        medianprops=dict(color=dark, linewidth=1.7),
        boxprops=dict(facecolor="#dfe7ef", edgecolor=blue, linewidth=1.0),
        whiskerprops=dict(color=blue, linewidth=1.0),
        capprops=dict(color=blue, linewidth=1.0, solid_capstyle="butt"),
    )
    # Individual points
    normal_mask = ~is_out
    axB.scatter(x_pts[normal_mask], diff[normal_mask], s=16, color=blue, alpha=0.78,
                edgecolors="white", linewidths=0.45, zorder=4)
    axB.scatter(x_pts[is_out], diff[is_out], s=38, color=orange, alpha=1.0,
                edgecolors="white", linewidths=0.6, zorder=5)

    for i in np.where(is_out)[0]:
        axB.annotate(
            f"{df['subject'].iloc[i]} ({diff[i]:+.0f})",
            xy=(x_pts[i], diff[i]), xytext=(0.40, diff[i]),
            va="center", ha="left", fontsize=7.6, color=orange, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=orange, lw=0.7,
                            shrinkA=0, shrinkB=2),
            annotation_clip=False, zorder=6,
        )

    axB.axhline(0, color="#7b8794", lw=0.9, ls=(0, (3, 2)), zorder=0.5)
    axB.set_xlim(-0.55, 0.98)
    axB.set_ylim(-10.5, 48.5)
    axB.set_xticks([])
    axB.set_ylabel("Post − Pre (units)")
    axB.yaxis.set_major_locator(MultipleLocator(10))
    axB.grid(axis="y", color=grid, lw=0.6, zorder=0)
    axB.set_axisbelow(True)

    stat_text = (
        f"Wilcoxon p = {stats_for_plot['wilcoxon_p']:.3f}\n"
        f"Sign test p = {stats_for_plot['sign_p']:.4f}\n"
        f"Paired t p = {stats_for_plot['t_p']:.3f}"
    )
    axB.text(0.30, -9.8, stat_text, fontsize=7.2, va="bottom", ha="left",
             color=dark, linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="white",
                       edgecolor="#cfd6dd", linewidth=0.6, alpha=0.96))
    axB.text(-0.17, 1.035, "B", transform=axB.transAxes,
             fontsize=12.5, fontweight="bold", va="bottom", ha="left", color=dark)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.13, top=0.89)
    fig.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(out_pdf, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    assert list(df.columns) == ["subject", "pre", "post"]
    assert len(df) == 24 and df["subject"].is_unique
    assert not df[["pre", "post"]].isna().any().any()

    pre = df["pre"].to_numpy(float)
    post = df["post"].to_numpy(float)
    diff = post - pre

    desc = {
        "pre": summarize(pre),
        "post": summarize(post),
        "diff": summarize(diff),
    }
    shapiro = {
        "diff": stats.shapiro(diff),
        "pre": stats.shapiro(pre),
        "post": stats.shapiro(post),
    }

    # Outlier diagnostics on paired differences
    q1, q3 = np.percentile(diff, [25, 75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_mask = (diff < lower) | (diff > upper)
    outliers = df.loc[iqr_mask, "subject"].tolist()
    med_diff = float(np.median(diff))
    mad = float(np.median(np.abs(diff - med_diff)))
    modified_z = 0.6745 * (diff - med_diff) / mad if mad > 0 else np.full_like(diff, np.nan)

    # Primary nonparametric test and comparisons
    wil = wilcoxon_details(post, pre)
    tt = paired_t_details(post, pre)
    sign = sign_test_details(diff)

    # Sensitivity: exclude IQR outliers
    keep = ~iqr_mask
    pre_s, post_s, diff_s = pre[keep], post[keep], diff[keep]
    wil_s = wilcoxon_details(post_s, pre_s)
    tt_s = paired_t_details(post_s, pre_s)
    sign_s = sign_test_details(diff_s)
    shapiro_s = stats.shapiro(diff_s)

    # Robust summaries
    trim10 = float(stats.trim_mean(diff, 0.10))
    trim20 = float(stats.trim_mean(diff, 0.20))

    results = {
        "n": int(len(df)),
        "descriptives": desc,
        "shapiro": {
            k: {"W": float(v.statistic), "p": float(v.pvalue)} for k, v in shapiro.items()
        },
        "skewness_diff": float(stats.skew(diff)),
        "excess_kurtosis_diff": float(stats.kurtosis(diff)),
        "iqr_bounds": {"q1": float(q1), "q3": float(q3), "iqr": float(iqr),
                       "lower": float(lower), "upper": float(upper)},
        "outliers_iqr": [
            {"subject": str(df.loc[i, "subject"]), "pre": float(pre[i]),
             "post": float(post[i]), "diff": float(diff[i]),
             "modified_z": float(modified_z[i])}
            for i in np.where(iqr_mask)[0]
        ],
        "mad": mad,
        "modified_z": {str(s): float(z) for s, z in zip(df["subject"], modified_z)},
        "wilcoxon": wil,
        "paired_t": tt,
        "sign_test": sign,
        "trimmed_mean_10": trim10,
        "trimmed_mean_20": trim20,
        "sensitivity_excluding_outliers": {
            "excluded": outliers,
            "n": int(keep.sum()),
            "descriptives": {"pre": summarize(pre_s), "post": summarize(post_s), "diff": summarize(diff_s)},
            "wilcoxon": wil_s,
            "paired_t": tt_s,
            "sign_test": sign_s,
            "shapiro_diff": {"W": float(shapiro_s.statistic), "p": float(shapiro_s.pvalue)},
        },
    }

    (OUTDIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    stats_for_plot = {
        "wilcoxon_p": wil["p_exact"],
        "sign_p": sign["p"],
        "t_p": tt["p"],
    }
    make_figure(df, diff, set(outliers), stats_for_plot,
                OUTDIR / "figure1.png", OUTDIR / "figure1.pdf")

    # Console summary
    print(f"Loaded {len(df)} subjects from {DATA_PATH}")
    for name, s in desc.items():
        print(f"{name:4s}: mean={s['mean']:.3f} SD={s['sd']:.3f} median={s['median']:.3f} "
              f"IQR=[{s['q1']:.3f}, {s['q3']:.3f}] min={s['min']:.2f} max={s['max']:.2f}")
    print("Shapiro-Wilk diff:", shapiro["diff"])
    print("IQR outliers:", outliers, "bounds:", lower, upper)
    print("Wilcoxon:", wil)
    print("Paired t:", tt)
    print("Sign test:", sign)
    print("Sensitivity n=", keep.sum(), "Wilcoxon:", wil_s)
    print("Sensitivity paired t:", tt_s)
    print("Sensitivity sign:", sign_s)


if __name__ == "__main__":
    main()
