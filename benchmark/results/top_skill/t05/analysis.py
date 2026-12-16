"""Paired pre-post analysis with non-normal, outlier-contaminated differences.

Task: t05 (paired non-normal)
Data: 24 subjects measured at pre and post; outcome is the within-subject change
      post - pre.

Primary analysis plan
---------------------
- Design: one paired sample (same 24 subjects at two time points), two-sided
  alpha = 0.05.
- Primary test: exact Wilcoxon signed-rank test on the 24 paired differences
  (robust to non-normal/heavy-tailed differences and preferred over the
  paired t-test when outliers are present).
- Effect sizes: matched-pairs rank-biserial correlation with a subject-level
  bootstrap 95% CI; Hodges-Lehmann pseudo-median with an exact 95% CI.
- Conventional comparator: paired t-test (mean difference, 95% CI, Cohen's d_z).
- Assumption checks: Shapiro-Wilk on the differences (and pre/post), IQR
  outlier screen, skewness/kurtosis, Q-Q visual check (described in report).
- Sensitivity analyses (exploratory/robustness, not separate confirmatory
  tests): exact sign test (does not require symmetry); 20% trimmed Yuen
  one-sample test; sign-flip permutation tests of mean and median; and an
  outlier-excluded re-analysis (n = 21) to show how the three extreme
  positive changes distort the mean and the paired t-test.

Author: research data analysis assistant
Python: D:/Miniconda/python.exe (numpy 2.4.2, scipy 1.17.1, pandas 2.3.3,
        matplotlib 3.10.8).  Random seed: 20261216.
"""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
DATA_PATH = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t05_paired_nonnormal\data.csv"
)
OUTDIR = Path(__file__).resolve().parent
OUTDIR.mkdir(parents=True, exist_ok=True)

SEED = 20261216
ALPHA = 0.05
N_BOOT = 20000
N_PERM = 200000

# Okabe-Ito colour-blind-safe palette (white background)
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_VERMILLION = "#D55E00"
C_GREY = "#4D4D4D"
C_LIGHT_GREY = "#B3B3B3"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def fmt_half_up(x: float, nd: int = 2) -> str:
    """Format with conventional round-half-away-from-zero (avoids -4.485 -> -4.48)."""
    q = Decimal("1." + "0" * nd)
    val = Decimal(str(abs(round(float(x), 6)))).quantize(q, rounding=ROUND_HALF_UP)
    sign = "-" if x < 0 else ""
    return f"{sign}{val}"


def describe(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "median": float(np.median(x)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "skewness": float(stats.skew(x, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(x, bias=False)),
    }


def iqr_outlier_mask(x: np.ndarray) -> np.ndarray:
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return (x < lo) | (x > hi)


def rank_biserial_from_diffs(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation: (W+ - W-) / (W+ + W-)."""
    ranks = stats.rankdata(np.abs(d))
    wp = float(ranks[d > 0].sum())
    wm = float(ranks[d < 0].sum())
    return (wp - wm) / (wp + wm)


def hodges_lehmann(d: np.ndarray, alpha: float = 0.05) -> dict:
    """Hodges-Lehmann pseudo-median of Walsh averages + exact CI.

    Walsh averages are (d_i + d_j) / 2 for all i <= j (n*(n+1)/2 values).
    The exact null distribution of the Wilcoxon signed-rank statistic W+ is
    obtained by DP over subsets of ranks 1..n.  For a two-sided 1-alpha CI,
    c is the largest integer with P(W+ <= c) <= alpha/2; the interval is
    [W_(c+1), W_(M-c)] in 1-based order statistics of the Walsh averages.
    """
    n = len(d)
    walsh = (d[:, None] + d[None, :])[np.triu_indices(n)] / 2.0
    walsh.sort()
    m = len(walsh)

    max_sum = n * (n + 1) // 2
    dp = np.zeros(max_sum + 1, dtype=object)
    dp[0] = 1
    for r in range(1, n + 1):
        for s in range(max_sum, r - 1, -1):
            dp[s] += dp[s - r]
    cdf = np.cumsum(np.asarray(dp, dtype=np.float64)) / float(2 ** n)

    c = max(k for k in range(len(cdf)) if cdf[k] <= alpha / 2.0)
    lo = float(walsh[c])          # (c + 1)-th smallest
    hi = float(walsh[m - 1 - c])  # (M - c)-th smallest
    return {
        "estimate": float(np.median(walsh)),
        "ci_low": lo,
        "ci_high": hi,
        "coverage": float(1.0 - 2.0 * cdf[c]),
        "n_walsh": int(m),
        "c": int(c),
    }


def yuen_trimmed_test(d: np.ndarray, trim: float = 0.2) -> dict:
    """One-sample Yuen trimmed t-test on paired differences."""
    x = np.sort(np.asarray(d, dtype=float))
    n = len(x)
    g = int(np.floor(trim * n))
    h = n - 2 * g
    trimmed_mean = float(x[g:n - g].mean())
    wins = x.copy()
    wins[:g] = x[g]
    wins[n - g:] = x[n - g - 1]
    wins_var = float(wins.var(ddof=1))
    t_stat = trimmed_mean / np.sqrt(wins_var / h)
    df = h - 1
    p_val = 2.0 * stats.t.sf(abs(t_stat), df)
    return {
        "trim": trim,
        "n_trimmed": int(h),
        "trimmed_mean": trimmed_mean,
        "t": float(t_stat),
        "df": int(df),
        "p": float(p_val),
    }


def bootstrap_cis(df: pd.DataFrame, seed: int, n_boot: int) -> dict:
    """Subject-level bootstrap (resample the 24 paired rows with replacement)."""
    d = (df["post"] - df["pre"]).to_numpy()
    n = len(d)
    rng = np.random.default_rng(seed)
    out = {"rank_biserial": [], "mean": [], "median": [], "hl": [], "dz": []}
    for _ in range(n_boot):
        db = d[rng.integers(0, n, n)]
        out["rank_biserial"].append(rank_biserial_from_diffs(db))
        out["mean"].append(db.mean())
        out["median"].append(np.median(db))
        out["dz"].append(db.mean() / db.std(ddof=1))
        w = (db[:, None] + db[None, :])[np.triu_indices(n)] / 2.0
        out["hl"].append(np.median(w))
    ci = {}
    for key, vals in out.items():
        lo, hi = np.percentile(vals, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        ci[key] = [float(lo), float(hi)]
    return ci


def sign_flip_permutation(d: np.ndarray, seed: int, n_perm: int) -> dict:
    """Monte Carlo sign-flip permutation tests for mean and median change."""
    rng = np.random.default_rng(seed)
    n = len(d)
    obs_mean = float(np.mean(d))
    obs_median = float(np.median(d))
    n_chunks = 20
    per_chunk = n_perm // n_chunks
    exceed_mean = 0
    exceed_median = 0
    for _ in range(n_chunks):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(per_chunk, n))
        signed = signs * d[None, :]
        perm_mean = signed.mean(axis=1)
        perm_median = np.median(signed, axis=1)
        exceed_mean += int(np.sum(np.abs(perm_mean) >= abs(obs_mean)))
        exceed_median += int(np.sum(np.abs(perm_median) >= abs(obs_median)))
    return {
        "observed_mean": obs_mean,
        "p_mean": float((exceed_mean + 1) / (n_perm + 1)),
        "observed_median": obs_median,
        "p_median": float((exceed_median + 1) / (n_perm + 1)),
        "n_perm": int(n_perm),
    }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def run_analysis() -> dict:
    df = pd.read_csv(DATA_PATH)
    expected = ["subject", "pre", "post"]
    if list(df.columns) != expected:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")
    if df[expected].isna().any().any():
        raise ValueError("Missing values found")
    if df["subject"].duplicated().any():
        raise ValueError("Duplicate subjects found")

    df = df.copy()
    df["diff"] = df["post"] - df["pre"]
    d = df["diff"].to_numpy(dtype=float)
    n = len(d)

    # --- descriptives ---
    desc = {
        "pre": describe(df["pre"].to_numpy()),
        "post": describe(df["post"].to_numpy()),
        "diff": describe(d),
        "n_rows": int(n),
        "n_missing": int(df[expected].isna().sum().sum()),
        "n_duplicate_subjects": int(df["subject"].duplicated().sum()),
    }

    # --- assumption checks ---
    shapiro_diff = stats.shapiro(d)
    shapiro_pre = stats.shapiro(df["pre"].to_numpy())
    shapiro_post = stats.shapiro(df["post"].to_numpy())
    outlier_mask = iqr_outlier_mask(d)
    q1, q3 = np.percentile(d, [25, 75])
    iqr = q3 - q1
    outliers = df.loc[outlier_mask, ["subject", "pre", "post", "diff"]].copy()
    outliers["pct_change_vs_pre"] = 100 * outliers["diff"] / outliers["pre"]

    assumptions = {
        "shapiro_diff": {"W": float(shapiro_diff.statistic), "p": float(shapiro_diff.pvalue)},
        "shapiro_pre": {"W": float(shapiro_pre.statistic), "p": float(shapiro_pre.pvalue)},
        "shapiro_post": {"W": float(shapiro_post.statistic), "p": float(shapiro_post.pvalue)},
        "iqr_lower_fence": float(q1 - 1.5 * iqr),
        "iqr_upper_fence": float(q3 + 1.5 * iqr),
        "n_outliers_iqr": int(outlier_mask.sum()),
        "outliers": outliers.to_dict(orient="records"),
        "n_positive_diff": int((d > 0).sum()),
        "n_negative_diff": int((d < 0).sum()),
        "n_zero_diff": int((d == 0).sum()),
        "ties_abs_diff": int(len(d) - len(np.unique(np.abs(d)))),
    }

    # --- primary: exact Wilcoxon signed-rank ---
    w_res = stats.wilcoxon(d, alternative="two-sided", method="exact")
    ranks = stats.rankdata(np.abs(d))
    wp = float(ranks[d > 0].sum())
    wm = float(ranks[d < 0].sum())
    r_rb = rank_biserial_from_diffs(d)
    hl = hodges_lehmann(d, alpha=ALPHA)
    z_asym = (wp - n * (n + 1) / 4.0) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)

    wilcoxon = {
        "W_plus": wp,
        "W_minus": wm,
        "statistic_scipy_min": float(w_res.statistic),
        "p_exact_two_sided": float(w_res.pvalue),
        "p_exact_one_sided_less": float(
            stats.wilcoxon(d, alternative="less", method="exact").pvalue
        ),
        "z_asymptotic_no_cc": float(z_asym),
        "p_asymptotic": float(2 * stats.norm.sf(abs(z_asym))),
        "n": int(n),
        "rank_biserial": float(r_rb),
        "hodges_lehmann": hl,
    }

    # --- conventional comparator: paired t-test ---
    t_res = stats.ttest_rel(df["post"], df["pre"])
    mean_diff = float(d.mean())
    sd_diff = float(d.std(ddof=1))
    se_diff = sd_diff / np.sqrt(n)
    t_crit = stats.t.ppf(1 - ALPHA / 2, n - 1)
    ci_mean = [mean_diff - t_crit * se_diff, mean_diff + t_crit * se_diff]
    dz = mean_diff / sd_diff
    paired_t = {
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "se_diff": float(se_diff),
        "t": float(t_res.statistic),
        "df": int(t_res.df),
        "p": float(t_res.pvalue),
        "ci_95_mean_diff": [float(ci_mean[0]), float(ci_mean[1])],
        "cohen_dz": float(dz),
        "cohen_dz_ci_95": [float(ci_mean[0] / sd_diff), float(ci_mean[1] / sd_diff)],
    }

    # --- sensitivity analyses ---
    sign_res = stats.binomtest(int((d > 0).sum()), n, 0.5, alternative="two-sided")
    sign_ci = stats.binomtest(int((d < 0).sum()), n).proportion_ci(
        confidence_level=1 - ALPHA, method="exact"
    )
    sign_test = {
        "n_positive": int((d > 0).sum()),
        "n_negative": int((d < 0).sum()),
        "p_exact_two_sided": float(sign_res.pvalue),
        "prop_negative": float((d < 0).sum() / n),
        "prop_negative_ci_95": [float(sign_ci.low), float(sign_ci.high)],
    }

    yuen20 = yuen_trimmed_test(d, trim=0.20)
    yuen10 = yuen_trimmed_test(d, trim=0.10)
    perm = sign_flip_permutation(d, seed=SEED, n_perm=N_PERM)

    clean = df.loc[~outlier_mask].copy()
    dc = clean["diff"].to_numpy(dtype=float)
    n_c = len(dc)
    t_clean = stats.ttest_rel(clean["post"], clean["pre"])
    w_clean = stats.wilcoxon(dc, alternative="two-sided", method="exact")
    shapiro_clean = stats.shapiro(dc)
    mean_c = float(dc.mean())
    sd_c = float(dc.std(ddof=1))
    se_c = sd_c / np.sqrt(n_c)
    tc_c = stats.t.ppf(1 - ALPHA / 2, n_c - 1)
    clean_out = {
        "n": int(n_c),
        "mean_diff": mean_c,
        "sd_diff": sd_c,
        "median_diff": float(np.median(dc)),
        "t": float(t_clean.statistic),
        "df": int(t_clean.df),
        "p_t": float(t_clean.pvalue),
        "ci_95_mean_diff": [float(mean_c - tc_c * se_c), float(mean_c + tc_c * se_c)],
        "cohen_dz": float(mean_c / sd_c),
        "wilcoxon_W_plus": float(
            stats.rankdata(np.abs(dc))[dc > 0].sum()
        ),
        "wilcoxon_p_exact": float(w_clean.pvalue),
        "rank_biserial": float(rank_biserial_from_diffs(dc)),
        "shapiro_W": float(shapiro_clean.statistic),
        "shapiro_p": float(shapiro_clean.pvalue),
        "n_positive": int((dc > 0).sum()),
        "n_negative": int((dc < 0).sum()),
    }

    boot = bootstrap_cis(df, seed=SEED, n_boot=N_BOOT)

    results = {
        "descriptives": desc,
        "assumptions": assumptions,
        "wilcoxon": wilcoxon,
        "paired_t": paired_t,
        "sign_test": sign_test,
        "yuen_20pct": yuen20,
        "yuen_10pct": yuen10,
        "permutation": perm,
        "outlier_excluded_sensitivity": clean_out,
        "bootstrap": {
            "seed": SEED,
            "n_boot": N_BOOT,
            "unit": "subject (paired rows resampled with replacement)",
            "ci_95": boot,
        },
    }
    return results, df, outlier_mask


# ---------------------------------------------------------------------------
# Figure 1: paired trajectories + change-score distribution
# ---------------------------------------------------------------------------
def make_figure(df: pd.DataFrame, outlier_mask: np.ndarray) -> None:
    d = df["diff"].to_numpy(dtype=float)
    is_out = outlier_mask

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(180 / 25.4, 82 / 25.4), layout="constrained",
        gridspec_kw={"width_ratios": [1.0, 1.05]},
    )
    ax_a, ax_b = axes

    # ---------------- Panel A: paired trajectories ----------------
    pre = df["pre"].to_numpy()
    post = df["post"].to_numpy()
    x_pre, x_post = 0.0, 1.0

    # Non-outlier subjects
    for i in np.where(~is_out)[0]:
        ax_a.plot(
            [x_pre, x_post], [pre[i], post[i]],
            color=C_BLUE, alpha=0.45, linewidth=0.75, zorder=1,
        )
    ax_a.scatter(
        np.full((~is_out).sum(), x_pre), pre[~is_out],
        s=13, facecolor="white", edgecolor=C_BLUE, linewidth=0.7, zorder=2,
        label=f"Non-outlier subject (n={(~is_out).sum()})",
    )
    ax_a.scatter(
        np.full((~is_out).sum(), x_post), post[~is_out],
        s=13, facecolor="white", edgecolor=C_BLUE, linewidth=0.7, zorder=2,
    )

    # Outlier subjects (all three increased strongly)
    for i in np.where(is_out)[0]:
        ax_a.plot(
            [x_pre, x_post], [pre[i], post[i]],
            color=C_VERMILLION, alpha=1.0, linewidth=1.5, zorder=4,
        )
    ax_a.scatter(
        np.full(is_out.sum(), x_pre), pre[is_out],
        marker="^", s=24, facecolor=C_VERMILLION, edgecolor=C_VERMILLION,
        linewidth=0.6, zorder=5, label=f"IQR outlier subject (n={is_out.sum()})",
    )
    ax_a.scatter(
        np.full(is_out.sum(), x_post), post[is_out],
        marker="^", s=24, facecolor=C_VERMILLION, edgecolor=C_VERMILLION,
        linewidth=0.6, zorder=5,
    )

    # Direct labels for the three outliers
    label_offsets = {}
    for i in np.where(is_out)[0]:
        label_offsets[i] = post[i]
    # sort by post value to set non-overlapping y positions
    order = sorted(np.where(is_out)[0], key=lambda i: post[i])
    placed = {}
    min_gap = 5.0
    y_positions = []
    for i in order:
        y = post[i]
        if y_positions and y - y_positions[-1] < min_gap:
            y = y_positions[-1] + min_gap
        y_positions.append(y)
        placed[i] = y
    for i in order:
        ax_a.annotate(
            f"{df.loc[i, 'subject']}  {d[i]:+.1f}",
            xy=(x_post, post[i]),
            xytext=(1.10, placed[i]),
            textcoords="data",
            fontsize=7.0, color=C_VERMILLION, va="center", ha="left",
            arrowprops=dict(
                arrowstyle="-", color=C_VERMILLION, linewidth=0.6,
                shrinkA=0, shrinkB=2,
            ),
            zorder=6,
        )

    # Group median and mean trajectories
    med_pre, med_post = np.median(pre), np.median(post)
    mean_pre, mean_post = pre.mean(), post.mean()
    ax_a.plot(
        [x_pre, x_post], [med_pre, med_post],
        color="black", linewidth=1.8, marker="s", markersize=4.5,
        markerfacecolor="black", markeredgecolor="black",
        label="Group median", zorder=7,
    )
    ax_a.plot(
        [x_pre, x_post], [mean_pre, mean_post],
        color=C_GREY, linewidth=1.4, linestyle=":", marker="D", markersize=4.0,
        markerfacecolor="white", markeredgecolor=C_GREY,
        label="Group mean", zorder=6,
    )

    ax_a.set_xlim(-0.22, 1.44)
    ax_a.set_xticks([0, 1])
    ax_a.set_xticklabels(["Pre", "Post"])
    ax_a.set_ylim(100, 166)
    ax_a.set_yticks(np.arange(100, 161, 10))
    ax_a.set_ylabel("Score")
    ax_a.set_title("Paired individual trajectories", loc="left", pad=6)
    ax_a.grid(axis="y", color="#E6E6E6", linewidth=0.5, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.legend(
        loc="upper left", frameon=False, handlelength=1.6,
        borderaxespad=0.2, labelspacing=0.35,
    )

    # ---------------- Panel B: change-score distribution ----------------
    bins = np.arange(-10, 48, 2)  # bin width 2
    counts, edges, _ = ax_b.hist(
        d, bins=bins, color=C_SKY, edgecolor="white", linewidth=0.8, zorder=2,
    )
    # Highlight bins containing the 3 outliers (counts == 1 and x > 0)
    for c, left, right in zip(counts, edges[:-1], edges[1:]):
        center = 0.5 * (left + right)
        if c > 0 and center > 1 and right > 20:
            ax_b.bar(
                center, c, width=(right - left), bottom=0,
                color=C_VERMILLION, edgecolor="white", linewidth=0.8,
                hatch="///", zorder=3,
            )

    # Individual observations (rug marks along the bottom)
    ax_b.scatter(
        d, np.full_like(d, 0.12), marker="|", s=34, color="black",
        linewidth=0.7, zorder=5, clip_on=False,
    )

    # Reference and summary lines
    line_zero = ax_b.axvline(
        0.0, color="#7F7F7F", linestyle=(0, (4, 3)), linewidth=1.0, zorder=1,
        label="No change (0)",
    )
    line_med = ax_b.axvline(
        np.median(d), color="black", linestyle="-", linewidth=1.4, zorder=4,
        label=f"Median = {fmt_half_up(np.median(d))}",
    )
    line_mean = ax_b.axvline(
        d.mean(), color=C_GREY, linestyle=":", linewidth=1.5, zorder=4,
        label=f"Mean = {d.mean():+.2f}",
    )

    # Outlier labels above their bars, staggered vertically to avoid overlap
    out_idx = sorted(np.where(is_out)[0], key=lambda i: d[i])
    label_y = {out_idx[0]: 1.9, out_idx[1]: 3.1, out_idx[2]: 4.3}
    label_x = {out_idx[0]: d[out_idx[0]] - 1.0,
               out_idx[1]: d[out_idx[1]],
               out_idx[2]: d[out_idx[2]] + 3.8}
    for i in out_idx:
        tx = label_x[i]
        ty = label_y[i]
        ha = "right" if i == out_idx[2] else ("center" if i == out_idx[1] else "left")
        ax_b.annotate(
            f"{df.loc[i, 'subject']} ({d[i]:+.0f})",
            xy=(d[i], 1.0),
            xytext=(tx, ty),
            ha=ha, va="bottom", fontsize=6.7, color=C_VERMILLION,
            arrowprops=dict(arrowstyle="-", color=C_VERMILLION, linewidth=0.5,
                            shrinkA=0, shrinkB=1),
            zorder=6,
        )

    ymax = max(counts.max() * 1.28, 8)
    ax_b.set_ylim(0, ymax)
    ax_b.legend(
        handles=[line_med, line_mean, line_zero],
        loc="upper right", frameon=False, handlelength=1.5,
        borderaxespad=0.2, labelspacing=0.35,
    )

    ax_b.set_xlim(-10, 47)
    ax_b.set_xticks([-10, 0, 10, 20, 30, 40])
    ax_b.set_xlabel("Change score (Post − Pre)")
    ax_b.set_ylabel("Number of subjects")
    ax_b.set_title("Distribution of paired changes", loc="left", pad=6)
    ax_b.grid(axis="y", color="#E6E6E6", linewidth=0.5, zorder=0)
    ax_b.set_axisbelow(True)

    # Panel labels
    for ax, lab in [(ax_a, "A"), (ax_b, "B")]:
        ax.text(
            -0.13, 1.06, lab, transform=ax.transAxes,
            fontsize=10.5, fontweight="bold", va="bottom", ha="left",
        )

    fig.savefig(OUTDIR / "figure1.png", dpi=600)
    fig.savefig(OUTDIR / "figure1.pdf")
    plt.close(fig)


def main() -> None:
    results, df, outlier_mask = run_analysis()
    make_figure(df, outlier_mask)

    with open(OUTDIR / "analysis_results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    # Console summary
    print("=" * 78)
    print("t05 paired non-normal: summary")
    print("=" * 78)
    print(f"n = {results['descriptives']['n_rows']}; missing = "
          f"{results['descriptives']['n_missing']}; duplicate subjects = "
          f"{results['descriptives']['n_duplicate_subjects']}")
    for k in ("pre", "post", "diff"):
        s = results["descriptives"][k]
        print(f"{k:>4}: M = {s['mean']:.2f}, SD = {s['sd']:.2f}, Mdn = {s['median']:.2f}, "
              f"IQR = [{s['q1']:.2f}, {s['q3']:.2f}], range = [{s['min']:.2f}, {s['max']:.2f}], "
              f"skew = {s['skewness']:.2f}, kurt = {s['excess_kurtosis']:.2f}")
    a = results["assumptions"]
    print(f"Shapiro-Wilk diff: W = {a['shapiro_diff']['W']:.3f}, p = {a['shapiro_diff']['p']:.3e}")
    print(f"Shapiro-Wilk pre:  W = {a['shapiro_pre']['W']:.3f}, p = {a['shapiro_pre']['p']:.3f}")
    print(f"Shapiro-Wilk post: W = {a['shapiro_post']['W']:.3f}, p = {a['shapiro_post']['p']:.3f}")
    print(f"IQR fences: [{a['iqr_lower_fence']:.2f}, {a['iqr_upper_fence']:.2f}]; "
          f"outliers = {a['n_outliers_iqr']}")
    for row in a["outliers"]:
        print(f"   {row['subject']}: pre = {row['pre']:.2f}, post = {row['post']:.2f}, "
              f"diff = {row['diff']:+.2f} ({row['pct_change_vs_pre']:+.1f}% vs pre)")
    print(f"Signs: +{a['n_positive_diff']} / -{a['n_negative_diff']} / 0:{a['n_zero_diff']}; "
          f"ties in |d| = {a['ties_abs_diff']}")
    w = results["wilcoxon"]
    print(f"Wilcoxon exact: W+ = {w['W_plus']:.0f}, W- = {w['W_minus']:.0f}, "
          f"p = {w['p_exact_two_sided']:.4f} (one-sided less p = {w['p_exact_one_sided_less']:.4f}), "
          f"r_rb = {w['rank_biserial']:.3f}")
    h = w["hodges_lehmann"]
    print(f"Hodges-Lehmann = {h['estimate']:.2f}, exact 95% CI "
          f"[{h['ci_low']:.2f}, {h['ci_high']:.2f}] (coverage {h['coverage']:.3f})")
    t = results["paired_t"]
    print(f"Paired t: mean diff = {t['mean_diff']:+.2f}, 95% CI "
          f"[{t['ci_95_mean_diff'][0]:.2f}, {t['ci_95_mean_diff'][1]:.2f}], "
          f"t({t['df']}) = {t['t']:.3f}, p = {t['p']:.3f}, d_z = {t['cohen_dz']:.3f} "
          f"(CI [{t['cohen_dz_ci_95'][0]:.2f}, {t['cohen_dz_ci_95'][1]:.2f}])")
    s = results["sign_test"]
    print(f"Sign test: {s['n_negative']}/{s['n_negative'] + s['n_positive']} negative "
          f"({s['prop_negative']:.1%}, 95% CI [{s['prop_negative_ci_95'][0]:.1%}, "
          f"{s['prop_negative_ci_95'][1]:.1%}]), p = {s['p_exact_two_sided']:.4f}")
    y = results["yuen_20pct"]
    print(f"Yuen 20% trimmed: trimmed M = {y['trimmed_mean']:.2f}, t({y['df']}) = {y['t']:.2f}, p = {y['p']:.3e}")
    p = results["permutation"]
    print(f"Sign-flip permutation ({p['n_perm']} draws): mean p = {p['p_mean']:.3f}; "
          f"median p = {p['p_median']:.3f}")
    c = results["outlier_excluded_sensitivity"]
    print(f"Outlier-excluded (n = {c['n']}): M = {c['mean_diff']:+.2f}, SD = {c['sd_diff']:.2f}, "
          f"Mdn = {c['median_diff']:.2f}, t({c['df']}) = {c['t']:.2f}, p = {c['p_t']:.2e}, "
          f"d_z = {c['cohen_dz']:.2f}, Wilcoxon p = {c['wilcoxon_p_exact']:.2e}, "
          f"r_rb = {c['rank_biserial']:.3f}, Shapiro p = {c['shapiro_p']:.3f}")
    b = results["bootstrap"]["ci_95"]
    print("Bootstrap 95% CIs:", {k: [round(v[0], 3), round(v[1], 3)] for k, v in b.items()})
    print(f"Saved: {OUTDIR / 'figure1.png'}, {OUTDIR / 'figure1.pdf'}, "
          f"{OUTDIR / 'analysis_results.json'}")


if __name__ == "__main__":
    main()
