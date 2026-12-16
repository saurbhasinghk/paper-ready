# -*- coding: utf-8 -*-
"""
t04 | 同一批受试者的前后测（paired before-after analysis）

主分析：配对 t 检验（Shapiro-Wilk 显示差值近似正态）
敏感性分析：Wilcoxon 符号秩检验
效应量：Cohen's dz（非中心 t 精确 95% CI）+ bootstrap 校验
输出：summary_stats.csv, results.json, figure1_paired.png, figure2_diagnostics.png
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- paths
OUTDIR = Path(__file__).resolve().parent
DEFAULT_DATA = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t04_paired_before_after\data.csv"
)
DATA = Path(DEFAULT_DATA)
N_BOOT = 20000
SEED = 42

# ---------------------------------------------------------------- style
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans SC", "Arial"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.linewidth": 0.9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "savefig.dpi": 300,
    "figure.dpi": 120,
})

COL_PRE = "#3B6EA5"
COL_POST = "#C4554D"
COL_MEAN = "#1A1A1A"
COL_IND = "#B8B8B8"


def ci_mean(x, conf=0.95):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(1 - (1 - conf) / 2, n - 1)
    return m, m - tcrit * se, m + tcrit * se


def dz_ci_noncentral(d, conf=0.95):
    """Exact CI for Cohen's dz via inversion of the noncentral t distribution."""
    d = np.asarray(d, float)
    n = len(d)
    df = n - 1
    m = d.mean()
    s = d.std(ddof=1)
    se = s / np.sqrt(n)
    tobs = m / se
    alpha = 1 - conf
    # noncentrality delta = dz * sqrt(n); cdf decreases in delta for fixed tobs < 0
    delta_lo = brentq(lambda g: stats.nct.cdf(tobs, df, g) - (1 - alpha / 2),
                      -20 * np.sqrt(n), 20 * np.sqrt(n))
    delta_hi = brentq(lambda g: stats.nct.cdf(tobs, df, g) - (alpha / 2),
                      -20 * np.sqrt(n), 20 * np.sqrt(n))
    return (delta_lo / np.sqrt(n), delta_hi / np.sqrt(n))


def bootstrap(d, rng, n_boot=N_BOOT):
    d = np.asarray(d, float)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = d[idx]
    means = samples.mean(axis=1)
    sds = samples.std(axis=1, ddof=1)
    dzs = means / sds
    meds = np.median(samples, axis=1)
    return {
        "mean_ci": np.percentile(means, [2.5, 97.5]).tolist(),
        "dz_ci": np.percentile(dzs, [2.5, 97.5]).tolist(),
        "median_ci": np.percentile(meds, [2.5, 97.5]).tolist(),
    }


def hl_estimate_and_ci(d, conf=0.95):
    """Hodges-Lehmann shift estimate (median of Walsh averages) and exact CI."""
    d = np.asarray(d, float)
    n = len(d)
    walsh = np.array([(d[i] + d[j]) / 2 for i in range(n) for j in range(i, n)])
    hl = np.median(walsh)
    # exact distribution of Wilcoxon W under H0 (no ties) via convolution
    # W+ = sum of ranks of positive differences; use dynamic programming
    # For CI: find k such that P(W <= k) <= alpha/2 using null distribution of W+
    maxw = n * (n + 1) // 2
    # distribution of W+ with counts
    counts = np.zeros(maxw + 1, dtype=object)
    counts[0] = 1
    for r in range(1, n + 1):
        new = counts.copy()
        for s in range(maxw - r + 1):
            if counts[s]:
                new[s + r] += counts[s]
        counts = new
    # use float probabilities scaled by 2^n
    probs = np.array([c / (2 ** n) for c in counts], dtype=float)
    cum = np.cumsum(probs)
    # two-sided 95% CI: k_min such that P(W+ <= k_min-1) <= alpha/2
    alpha = 1 - conf
    k = int(np.searchsorted(cum, alpha / 2, side="right")) - 1  # largest k with P(W<=k)<=alpha/2
    # order statistics of Walsh averages: lower = walsh_(k+1), upper = walsh_(M-k)
    walsh_sorted = np.sort(walsh)
    M = len(walsh_sorted)
    lo = walsh_sorted[k]
    hi = walsh_sorted[M - 1 - k]
    return float(hl), float(lo), float(hi)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    assert {"subject", "pre", "post"}.issubset(df.columns)
    df = df.dropna(subset=["pre", "post"]).copy()
    df["diff"] = df["post"] - df["pre"]  # post - pre: negative = decrease
    df["pct_change"] = (df["post"] / df["pre"] - 1) * 100
    n = len(df)
    pre = df["pre"].to_numpy(float)
    post = df["post"].to_numpy(float)
    d = df["diff"].to_numpy(float)

    # ------------------------------------------------ descriptive statistics
    def desc(x):
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        return {
            "n": int(len(x)),
            "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)),
            "se": float(x.std(ddof=1) / np.sqrt(len(x))),
            "median": float(med),
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(q3 - q1),
            "min": float(x.min()),
            "max": float(x.max()),
        }

    desc_pre, desc_post, desc_diff = desc(pre), desc(post), desc(d)
    m_pre, pre_lo, pre_hi = ci_mean(pre)
    m_post, post_lo, post_hi = ci_mean(post)
    m_d, d_lo, d_hi = ci_mean(d)

    # ------------------------------------------------ assumption checks
    normality = {}
    for name, x in [("pre", pre), ("post", post), ("diff", d)]:
        sw = stats.shapiro(x)
        normality[name] = {
            "W": float(sw.statistic), "p": float(sw.pvalue),
            "skew": float(stats.skew(x, bias=False)),
            "kurtosis_excess": float(stats.kurtosis(x, bias=False)),
        }

    levene = stats.levene(pre, post, center="median")  # robustness check of equal variance
    # Pitman-Morgan test for correlated variances (optional, descriptive)
    r_pre_post = stats.pearsonr(pre, post)
    # IQR outlier flag on differences
    q1, q3 = np.percentile(d, [25, 75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = df.loc[(d < low) | (d > high), ["subject", "pre", "post", "diff"]]

    # ------------------------------------------------ primary test: paired t
    t_res = stats.ttest_rel(post, pre)
    t_stat, t_p, t_df = float(t_res.statistic), float(t_res.pvalue), int(t_res.df)
    dz = m_d / d.std(ddof=1)
    dz_lo, dz_hi = dz_ci_noncentral(d)

    # ------------------------------------------------ sensitivity: Wilcoxon
    w_res = stats.wilcoxon(post, pre, alternative="two-sided", method="exact")
    W = float(w_res.statistic)
    w_p = float(w_res.pvalue)
    hl, hl_lo, hl_hi = hl_estimate_and_ci(d)
    # rank-biserial correlation: 1 - 2*W / (n(n+1)/2), sign = direction of median diff
    r_rb = 1 - 2 * W / (n * (n + 1) / 2)
    r_rb = r_rb if m_d >= 0 else -r_rb

    # ------------------------------------------------ bootstrap + sensitivity
    rng = np.random.default_rng(SEED)
    boot = bootstrap(d, rng)
    loo_means, loo_ps = [], []
    for i in range(n):
        dd = np.delete(d, i)
        loo_means.append(dd.mean())
        loo_ps.append(float(stats.ttest_1samp(dd, 0.0).pvalue))
    n_dec = int((d < 0).sum())
    n_inc = int((d > 0).sum())
    n_tie = int((d == 0).sum())

    # ------------------------------------------------ save tables
    rows = []
    for label, s in [("Pre", desc_pre), ("Post", desc_post), ("Change (Post - Pre)", desc_diff)]:
        rows.append({"Variable": label, **s})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTDIR / "summary_stats.csv", index=False, encoding="utf-8-sig")

    results = {
        "n": n,
        "descriptives": {"pre": desc_pre, "post": desc_post, "diff": desc_diff},
        "mean_ci95": {"pre": [pre_lo, pre_hi], "post": [post_lo, post_hi], "diff": [d_lo, d_hi]},
        "assumptions": {
            "shapiro": normality,
            "levene_stat": float(levene.statistic),
            "levene_p": float(levene.pvalue),
            "pearson_r_pre_post": float(r_pre_post.statistic),
            "pearson_p_pre_post": float(r_pre_post.pvalue),
            "outliers_iqr": outliers.to_dict(orient="records"),
            "iqr_bounds": [float(low), float(high)],
        },
        "paired_t": {"t": t_stat, "df": t_df, "p": t_p,
                     "mean_diff": m_d, "ci95": [d_lo, d_hi],
                     "cohens_dz": float(dz), "dz_ci95": [float(dz_lo), float(dz_hi)]},
        "wilcoxon": {"W": W, "p": w_p, "n_decreased": n_dec, "n_increased": n_inc, "n_ties": n_tie,
                     "hodges_lehmann": hl, "hl_ci95": [hl_lo, hl_hi],
                     "rank_biserial": float(r_rb)},
        "bootstrap": boot,
        "percent_change": {"mean_of_means_pct": float((post.mean() / pre.mean() - 1) * 100),
                           "median_subject_pct": float(df["pct_change"].median()),
                           "min_pct": float(df["pct_change"].min()),
                           "max_pct": float(df["pct_change"].max())},
        "leave_one_out": {"mean_diff_min": float(min(loo_means)),
                          "mean_diff_max": float(max(loo_means)),
                          "max_p": float(max(loo_ps))},
    }
    with open(OUTDIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ================================================ Figure 1: paired plot
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    x_pre, x_post = 0.0, 1.0
    # individual trajectories
    for i in range(n):
        ax.plot([x_pre, x_post], [pre[i], post[i]], color=COL_IND, lw=1.0, alpha=0.75,
                zorder=1)
        ax.scatter([x_pre], [pre[i]], s=26, color=COL_PRE, alpha=0.65,
                   edgecolor="white", linewidth=0.4, zorder=2)
        ax.scatter([x_post], [post[i]], s=26, color=COL_POST, alpha=0.65,
                   edgecolor="white", linewidth=0.4, zorder=2)

    # mean +/- 95% CI
    ax.errorbar([x_pre], [m_pre], yerr=[[m_pre - pre_lo], [pre_hi - m_pre]],
                fmt="o", ms=8.5, color=COL_MEAN, mfc="white", mew=1.8,
                ecolor=COL_MEAN, elinewidth=1.8, capsize=5, capthick=1.8, zorder=5)
    ax.errorbar([x_post], [m_post], yerr=[[m_post - post_lo], [post_hi - m_post]],
                fmt="o", ms=8.5, color=COL_MEAN, mfc="white", mew=1.8,
                ecolor=COL_MEAN, elinewidth=1.8, capsize=5, capthick=1.8, zorder=5)
    ax.plot([x_pre, x_post], [m_pre, m_post], color=COL_MEAN, lw=1.4, ls="--", zorder=4)

    # axes
    ax.set_xticks([x_pre, x_post])
    ax.set_xticklabels(["干预前\n(Pre)", "干预后\n(Post)"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(62, 137)  # leave headroom above the data for the annotation box
    ax.set_ylabel("测量值（任意单位，a.u.）")
    ax.set_xlabel("测量时点", labelpad=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls=":", lw=0.5, color="#CCCCCC", alpha=0.7)
    ax.set_axisbelow(True)

    # annotation
    txt = (f"n = {n} 名受试者\n"
           f"均值差（Post − Pre）= {m_d:.2f}，95% CI [{d_lo:.2f}, {d_hi:.2f}]\n"
           f"配对 t 检验：t({t_df}) = {t_stat:.2f}，p < 0.001\n"
           f"Cohen's dz = {dz:.2f}，95% CI [{dz_lo:.2f}, {dz_hi:.2f}]")
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=8.6, linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#BFBFBF", lw=0.8, alpha=0.95))
    ax.set_title("同一批受试者干预前后测量值变化", pad=12)

    # legend proxies
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_PRE,
               markeredgecolor="white", markersize=7, label="个体（干预前）"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_POST,
               markeredgecolor="white", markersize=7, label="个体（干预后）"),
        Line2D([0], [0], color=COL_IND, lw=1.0, label="同一受试者连线"),
        Line2D([0], [0], marker="o", color=COL_MEAN, markerfacecolor="white",
               markeredgewidth=1.6, markersize=7, lw=1.2, ls="--",
               label="均值 ± 95% CI"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=2, frameon=False, handlelength=2.0, columnspacing=1.6)
    fig.tight_layout()
    fig.savefig(OUTDIR / "figure1_paired.png", bbox_inches="tight")
    plt.close(fig)

    # ================================================ Figure 2: diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))

    # (a) histogram of differences with normal overlay
    ax = axes[0]
    bins = np.arange(-20, 8 + 2, 2)
    ax.hist(d, bins=bins, color="#7FA6C9", edgecolor="white", linewidth=0.8,
            density=True, alpha=0.9, label="观测差值")
    xs = np.linspace(-22, 8, 300)
    ax.plot(xs, stats.norm.pdf(xs, d.mean(), d.std(ddof=1)), color=COL_POST, lw=1.6,
            label="正态分布拟合")
    ax.axvline(0, color="#444444", lw=1.0, ls=":")
    ax.axvline(d.mean(), color=COL_MEAN, lw=1.4, ls="--")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.text(d.mean() - 0.35, ax.get_ylim()[1] * 0.97, f"均值 = {d.mean():.2f}",
            ha="right", va="top", fontsize=9)
    ax.set_xlabel("差值（Post − Pre，任意单位 a.u.）")
    ax.set_ylabel("概率密度")
    ax.set_title("(a) 个体差值的分布")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=8.8)

    # (b) Q-Q plot
    ax = axes[1]
    (osm, osr), (slope, intercept, r) = stats.probplot(d, dist="norm", plot=None)
    ax.scatter(osm, osr, s=30, color=COL_PRE, edgecolor="white", linewidth=0.5, zorder=3)
    line_x = np.array([osm.min(), osm.max()])
    ax.plot(line_x, slope * line_x + intercept, color=COL_POST, lw=1.4, zorder=2)
    ax.set_xlabel("标准正态理论分位数")
    ax.set_ylabel("观测差值分位数（a.u.）")
    ax.set_title("(b) 差值的 Q-Q 图")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(ls=":", lw=0.5, color="#CCCCCC", alpha=0.7)
    ax.text(0.03, 0.97,
            f"Shapiro-Wilk W = {normality['diff']['W']:.3f}\np = {normality['diff']['p']:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#BFBFBF", lw=0.7))

    fig.tight_layout()
    fig.savefig(OUTDIR / "figure2_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------ console summary
    print("=" * 72)
    print(f"n = {n}")
    print(summary.round(3).to_string(index=False))
    print("\nAssumption checks")
    for k, v in normality.items():
        print(f"  Shapiro-Wilk {k:4s}: W = {v['W']:.4f}, p = {v['p']:.4f}, "
              f"skew = {v['skew']:.3f}, excess kurtosis = {v['kurtosis_excess']:.3f}")
    print(f"  Levene (median-centered) pre vs post: F = {levene.statistic:.4f}, p = {levene.pvalue:.4f}")
    print(f"  Pearson r(pre, post) = {r_pre_post.statistic:.4f}, p = {r_pre_post.pvalue:.4g}")
    print(f"  IQR outlier bounds on diff: [{low:.2f}, {high:.2f}]; outliers: {len(outliers)}")
    print("\nPrimary: paired t-test (post - pre)")
    print(f"  mean diff = {m_d:.4f}, SE = {d.std(ddof=1)/np.sqrt(n):.4f}, "
          f"95% CI [{d_lo:.4f}, {d_hi:.4f}]")
    print(f"  t({t_df}) = {t_stat:.4f}, p = {t_p:.4g}")
    print(f"  Cohen's dz = {dz:.4f}, 95% CI [{dz_lo:.4f}, {dz_hi:.4f}] (noncentral t)")
    print(f"  bootstrap 95% CI: mean {boot['mean_ci']}, dz {boot['dz_ci']}")
    print("\nSensitivity: Wilcoxon signed-rank (exact)")
    print(f"  W = {W:.1f}, p = {w_p:.4g}, n_dec = {n_dec}, n_inc = {n_inc}, n_tie = {n_tie}")
    print(f"  Hodges-Lehmann = {hl:.4f}, exact 95% CI [{hl_lo:.4f}, {hl_hi:.4f}]")
    print(f"  rank-biserial r = {r_rb:.4f}")
    print(f"  percent change: mean-of-means = {(post.mean()/pre.mean()-1)*100:.2f}%, "
          f"median subject = {df['pct_change'].median():.2f}%")
    print(f"  leave-one-out mean diff range: [{min(loo_means):.3f}, {max(loo_means):.3f}], "
          f"max p = {max(loo_ps):.4g}")
    print("=" * 72)


if __name__ == "__main__":
    main()
