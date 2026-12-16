# -*- coding: utf-8 -*-
"""
Task t07: Three-group comparison with unequal variances.

Primary analysis:
  - Assumption checks: Shapiro-Wilk (normality within group), Levene/Brown-Forsythe
    (variance homogeneity), outlier screening (1.5*IQR rule).
  - Omnibus test: Welch's heteroscedastic one-way ANOVA (does not assume equal variance).
  - Post-hoc: Games-Howell pairwise comparisons (unequal-variance Tukey-type procedure).
  - Effect sizes: eta^2 and omega^2 for the omnibus effect (with bootstrap 95% CI for
    eta^2), Hedges' g for pairwise differences, plus Glass's delta where relevant.
  - Sensitivity analyses: classical one-way ANOVA and Kruskal-Wallis test.
  - Figure: (A) individual data points with group mean and 95% CI;
            (B) pairwise mean differences with 95% CI.

Run with:
  D:/Miniconda/python.exe -I analysis.py --data <path/to/data.csv> --outdir <output dir>
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

GROUPS = ["A", "B", "C"]
GROUP_COLORS = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}
GROUP_LABELS = {"A": "Group A", "B": "Group B", "C": "Group C"}
RNG_SEED = 20261216
N_BOOT = 10000


# ----------------------------------------------------------------------------- #
# Statistical helpers
# ----------------------------------------------------------------------------- #
def descriptive(x):
    x = np.asarray(x, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    return {
        "n": len(x),
        "mean": x.mean(),
        "sd": x.std(ddof=1),
        "se": x.std(ddof=1) / np.sqrt(len(x)),
        "median": np.median(x),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": x.min(),
        "max": x.max(),
        "skew": stats.skew(x, bias=False),
        "kurtosis": stats.kurtosis(x, bias=False),
        "ci_low": x.mean()
        - stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)),
        "ci_high": x.mean()
        + stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)),
    }


def welch_anova(xs):
    """Welch's heteroscedastic one-way ANOVA (Welch, 1951)."""
    k = len(xs)
    ns = np.array([len(x) for x in xs], dtype=float)
    means = np.array([np.mean(x) for x in xs])
    vars_ = np.array([np.var(x, ddof=1) for x in xs])
    w = ns / vars_
    sum_w = w.sum()
    weighted_mean = np.sum(w * means) / sum_w

    num = np.sum(w * (means - weighted_mean) ** 2) / (k - 1)
    tmp = np.sum((1.0 - w / sum_w) ** 2 / (ns - 1))
    denom = 1.0 + (2.0 * (k - 2) / (k ** 2 - 1)) * tmp
    f_stat = num / denom
    df_num = k - 1
    df_den = (k ** 2 - 1) / (3.0 * tmp)
    p_val = stats.f.sf(f_stat, df_num, df_den)
    return {
        "F": f_stat,
        "df_num": df_num,
        "df_den": df_den,
        "p": p_val,
    }


def classic_anova(xs):
    f_stat, p_val = stats.f_oneway(*xs)
    k = len(xs)
    ns = np.array([len(x) for x in xs], dtype=float)
    all_x = np.concatenate(xs)
    grand = all_x.mean()
    ss_between = np.sum(ns * (np.array([np.mean(x) for x in xs]) - grand) ** 2)
    ss_within = np.sum((all_x - grand) ** 2) - ss_between
    ss_total = np.sum((all_x - grand) ** 2)
    n_total = len(all_x)
    ms_within = ss_within / (n_total - k)
    eta2 = ss_between / ss_total
    omega2 = (ss_between - (k - 1) * ms_within) / (ss_total + ms_within)
    return {
        "F": f_stat,
        "df_num": k - 1,
        "df_den": n_total - k,
        "p": p_val,
        "eta2": eta2,
        "omega2": omega2,
        "ss_between": ss_between,
        "ss_within": ss_within,
        "ss_total": ss_total,
    }


def eta_squared(xs):
    k = len(xs)
    ns = np.array([len(x) for x in xs], dtype=float)
    all_x = np.concatenate(xs)
    grand = all_x.mean()
    ss_between = np.sum(ns * (np.array([np.mean(x) for x in xs]) - grand) ** 2)
    ss_total = np.sum((all_x - grand) ** 2)
    return ss_between / ss_total


def bootstrap_eta2_ci(xs, n_boot=N_BOOT, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    xs = [np.asarray(x, dtype=float) for x in xs]
    boot = np.empty(n_boot)
    for b in range(n_boot):
        sampled = [rng.choice(x, size=len(x), replace=True) for x in xs]
        boot[b] = eta_squared(sampled)
    return np.percentile(boot, [2.5, 97.5])


def hedges_g(x, y):
    """Hedges' g (small-sample bias-corrected standardized mean difference)."""
    nx, ny = len(x), len(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    s_pool = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    d = (np.mean(x) - np.mean(y)) / s_pool
    correction = 1.0 - 3.0 / (4.0 * (nx + ny) - 9.0)
    return d * correction


def glass_delta(x, y):
    """Glass's delta using the standard deviation of the reference group y."""
    return (np.mean(x) - np.mean(y)) / np.std(y, ddof=1)


def games_howell(x, y, k=3):
    """Games-Howell pairwise comparison for unequal variances and unequal n."""
    nx, ny = len(x), len(y)
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    diff = mx - my
    se = np.sqrt(vx / nx + vy / ny)
    q = abs(diff) / np.sqrt(0.5 * (vx / nx + vy / ny))
    df = (vx / nx + vy / ny) ** 2 / (
        (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)
    )
    p = stats.studentized_range.sf(q, k, df)
    t_crit = stats.t.ppf(0.975, df)
    ci_low = diff - t_crit * se
    ci_high = diff + t_crit * se
    return {
        "diff": diff,
        "se": se,
        "t": diff / se,
        "df": df,
        "q": q,
        "p": p,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "hedges_g": hedges_g(x, y),
        "glass_delta": glass_delta(x, y),
    }


def bootstrap_diff_ci(x, y, n_boot=N_BOOT, seed=RNG_SEED + 1):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        boot[b] = rng.choice(x, len(x), replace=True).mean() - rng.choice(
            y, len(y), replace=True
        ).mean()
    return np.percentile(boot, [2.5, 97.5])


# ----------------------------------------------------------------------------- #
# Plotting
# ----------------------------------------------------------------------------- #
def make_figure(df, desc, pairwise, outpath):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.dpi": 120,
            "savefig.dpi": 600,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )

    rng = np.random.default_rng(7)
    # ---- Panel A: individual points + mean with 95% CI ----------------------
    for i, g in enumerate(GROUPS):
        vals = df.loc[df["group"] == g, "response"].to_numpy(dtype=float)
        d = desc[g]
        # deterministic horizontal jitter (no points overlap exactly)
        jitter = rng.uniform(-0.16, 0.16, size=len(vals))
        ax1.scatter(
            i + jitter,
            vals,
            s=26,
            color=GROUP_COLORS[g],
            alpha=0.72,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        # mean marker with 95% CI error bar (t-based)
        ax1.errorbar(
            i,
            d["mean"],
            yerr=[[d["mean"] - d["ci_low"]], [d["ci_high"] - d["mean"]]],
            fmt="D",
            markersize=5.2,
            color="black",
            markerfacecolor="white",
            markeredgewidth=1.1,
            ecolor="black",
            elinewidth=1.2,
            capsize=4,
            capthick=1.2,
            zorder=5,
        )
        # annotate n
        ax1.text(
            i,
            0.985,
            f"n = {d['n']}",
            transform=ax1.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8,
            color="0.25",
        )

    ax1.set_xticks(range(len(GROUPS)))
    ax1.set_xticklabels([GROUP_LABELS[g] for g in GROUPS])
    ax1.set_xlim(-0.55, len(GROUPS) - 0.45)
    y_min = np.floor(df["response"].min() / 5) * 5 - 3
    y_max = np.ceil(df["response"].max() / 5) * 5 + 3
    ax1.set_ylim(y_min, y_max)
    ax1.set_ylabel("Response (arbitrary units)")
    ax1.set_xlabel("Group")
    ax1.set_title("A  Individual observations and group means", loc="left", fontsize=9.5, fontweight="bold")

    legend_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", markerfacecolor="0.35",
            markeredgecolor="white", markersize=5, label="Individual participant"
        ),
        Line2D(
            [0], [0], marker="D", linestyle="-", color="black",
            markerfacecolor="white", markersize=5, linewidth=1.2,
            label="Mean (95% CI)"
        ),
    ]
    ax1.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=False,
        fontsize=7.2,
        handlelength=1.4,
        borderaxespad=0.2,
    )

    # ---- Panel B: pairwise mean differences with 95% CI ---------------------
    pairs = [("A", "B"), ("A", "C"), ("B", "C")]
    ys = np.arange(len(pairs))[::-1]  # A-B on top
    for y, (g1, g2) in zip(ys, pairs):
        r = pairwise[(g1, g2)]
        ax2.errorbar(
            r["diff"],
            y,
            xerr=[[r["diff"] - r["ci_low"]], [r["ci_high"] - r["diff"]]],
            fmt="o",
            markersize=5.5,
            color=GROUP_COLORS[g1],
            ecolor="0.25",
            elinewidth=1.2,
            capsize=4,
            capthick=1.2,
            zorder=3,
        )
        p_txt = (
            f"p = {r['p']:.3f}"
            if r["p"] >= 0.001
            else "p < 0.001"
        )
        # place p-value label to the right of the upper CI, with room
        x_text = max(r["ci_high"], r["diff"]) + 0.35
        label_bbox = dict(facecolor="white", edgecolor="none", pad=0.6)
        ax2.text(
            x_text,
            y + 0.16,
            p_txt,
            fontsize=7.6,
            va="bottom",
            ha="left",
            color="0.15",
            bbox=label_bbox,
            zorder=4,
        )
        ax2.text(
            x_text,
            y - 0.18,
            f"g = {r['hedges_g']:+.2f}",
            fontsize=7.2,
            va="top",
            ha="left",
            color="0.45",
            bbox=label_bbox,
            zorder=4,
        )

    ax2.axvline(0, color="0.45", linestyle="--", linewidth=0.9, zorder=1)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([f"{g1} \u2212 {g2}" for g1, g2 in pairs])
    ax2.set_ylim(-0.65, len(pairs) - 0.35)
    x_lo = min(min(r["ci_low"] for r in pairwise.values()), -1) - 1.5
    x_hi = max(max(r["ci_high"] for r in pairwise.values()), 1) + 6.5
    ax2.set_xlim(x_lo, x_hi)
    ax2.set_xlabel("Mean difference (arbitrary units)")
    ax2.set_title("B  Pairwise differences (Games\u2013Howell 95% CI)", loc="left", fontsize=9.5, fontweight="bold")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(outpath, bbox_inches="tight", dpi=600, facecolor="white")
    plt.close(fig)


def make_figure_distribution(df, outpath):
    """Supplementary diagnostic figure: boxplot + jitter (optional)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 600,
        }
    )
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    rng = np.random.default_rng(11)
    data = [df.loc[df["group"] == g, "response"].to_numpy(dtype=float) for g in GROUPS]
    bp = ax.boxplot(
        data,
        positions=range(len(GROUPS)),
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.3},
        whiskerprops={"color": "0.3"},
        capprops={"color": "0.3"},
        boxprops={"edgecolor": "0.3", "linewidth": 0.9},
    )
    for patch, g in zip(bp["boxes"], GROUPS):
        patch.set_facecolor(GROUP_COLORS[g])
        patch.set_alpha(0.18)
    for i, (g, vals) in enumerate(zip(GROUPS, data)):
        jitter = rng.uniform(-0.13, 0.13, size=len(vals))
        ax.scatter(
            i + jitter, vals, s=20, color=GROUP_COLORS[g], alpha=0.8,
            edgecolor="white", linewidth=0.3, zorder=3,
        )
        ax.errorbar(
            i, np.mean(vals), yerr=stats.t.ppf(0.975, len(vals) - 1)
            * np.std(vals, ddof=1) / np.sqrt(len(vals)),
            fmt="D", markersize=4.5, color="black", markerfacecolor="white",
            ecolor="black", elinewidth=1.1, capsize=3.5, zorder=4,
        )
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([GROUP_LABELS[g] for g in GROUPS])
    ax.set_ylabel("Response (arbitrary units)")
    ax.set_xlabel("Group")
    ax.set_title("Distribution of response by group", loc="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight", dpi=600, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- #
# Main
# ----------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t07_three_group_unequal_var\data.csv",
    )
    parser.add_argument(
        "--outdir",
        default=r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\simple_prompt\t07",
    )
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.data)
    assert set(df["group"].unique()) == set(GROUPS)
    assert df["response"].notna().all()

    xs = {g: df.loc[df["group"] == g, "response"].to_numpy(dtype=float) for g in GROUPS}
    xs_list = [xs[g] for g in GROUPS]

    print("=" * 70)
    print("Data: n =", len(df), "| groups:", {g: len(xs[g]) for g in GROUPS})
    print("=" * 70)

    # ---- Descriptives -------------------------------------------------------
    desc = {g: descriptive(xs[g]) for g in GROUPS}
    print("\n--- Descriptive statistics ---")
    for g in GROUPS:
        d = desc[g]
        print(
            f"{g}: n={d['n']}, mean={d['mean']:.3f}, SD={d['sd']:.3f}, "
            f"SE={d['se']:.3f}, median={d['median']:.3f}, IQR={d['iqr']:.3f}, "
            f"range=[{d['min']:.2f}, {d['max']:.2f}], skew={d['skew']:.2f}, "
            f"kurt={d['kurtosis']:.2f}, 95% CI=[{d['ci_low']:.3f}, {d['ci_high']:.3f}]"
        )

    # ---- Assumption checks --------------------------------------------------
    print("\n--- Assumption checks ---")
    shapiro = {}
    for g in GROUPS:
        stat, p = stats.shapiro(xs[g])
        shapiro[g] = {"W": stat, "p": p}
        print(f"Shapiro-Wilk {g}: W={stat:.4f}, p={p:.4f}")
    levene_med = stats.levene(*xs_list, center="median")
    levene_mean = stats.levene(*xs_list, center="mean")
    bartlett = stats.bartlett(*xs_list)
    fligner = stats.fligner(*xs_list)
    print(f"Levene (median, Brown-Forsythe): F({2},{len(df)-3})={levene_med.statistic:.4f}, p={levene_med.pvalue:.3g}")
    print(f"Levene (mean): F={levene_mean.statistic:.4f}, p={levene_mean.pvalue:.3g}")
    print(f"Bartlett: chi2({2})={bartlett.statistic:.4f}, p={bartlett.pvalue:.3g}")
    print(f"Fligner-Killeen: chi2({2})={fligner.statistic:.4f}, p={fligner.pvalue:.3g}")
    outlier_info = {}
    for g in GROUPS:
        x = xs[g]
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out = x[(x < lo) | (x > hi)]
        outlier_info[g] = out.tolist()
        print(f"IQR outliers {g}: {out.tolist()} (bounds [{lo:.2f}, {hi:.2f}])")

    # ---- Primary omnibus: Welch ANOVA --------------------------------------
    welch = welch_anova(xs_list)
    print("\n--- Welch heteroscedastic one-way ANOVA ---")
    print(
        f"F({welch['df_num']:.0f}, {welch['df_den']:.2f}) = {welch['F']:.3f}, "
        f"p = {welch['p']:.3e}"
    )

    # ---- Effect sizes -------------------------------------------------------
    classic = classic_anova(xs_list)
    eta2_ci = bootstrap_eta2_ci(xs_list)
    print("\n--- Effect sizes (omnibus) ---")
    print(f"Classical one-way ANOVA: F({classic['df_num']:.0f}, {classic['df_den']:.0f}) = {classic['F']:.3f}, p = {classic['p']:.3f}")
    print(f"eta^2 = {classic['eta2']:.3f}, omega^2 = {classic['omega2']:.3f}, "
          f"bootstrap 95% CI for eta^2 = [{eta2_ci[0]:.3f}, {eta2_ci[1]:.3f}]")

    # ---- Sensitivity: Kruskal-Wallis ---------------------------------------
    kw = stats.kruskal(*xs_list)
    print(f"Kruskal-Wallis: H({2}) = {kw.statistic:.3f}, p = {kw.pvalue:.4f}")

    # ---- Post-hoc: Games-Howell --------------------------------------------
    print("\n--- Pairwise comparisons (Games-Howell) ---")
    pairwise = {}
    for i in range(len(GROUPS)):
        for j in range(i + 1, len(GROUPS)):
            g1, g2 = GROUPS[i], GROUPS[j]
            res = games_howell(xs[g1], xs[g2])
            res["boot_ci_low"], res["boot_ci_high"] = bootstrap_diff_ci(xs[g1], xs[g2])
            res["welch_t"], res["welch_p"] = stats.ttest_ind(xs[g1], xs[g2], equal_var=False)
            pairwise[(g1, g2)] = res
            print(
                f"{g1} - {g2}: diff = {res['diff']:+.3f}, SE = {res['se']:.3f}, "
                f"t({res['df']:.2f}) = {res['t']:.3f}, q = {res['q']:.3f}, "
                f"p = {res['p']:.4f}, 95% CI [{res['ci_low']:.3f}, {res['ci_high']:.3f}], "
                f"Hedges' g = {res['hedges_g']:+.3f}, Glass delta = {res['glass_delta']:+.3f}, "
                f"bootstrap 95% CI [{res['boot_ci_low']:.3f}, {res['boot_ci_high']:.3f}]"
            )

    # ---- Figures ------------------------------------------------------------
    fig1 = os.path.join(args.outdir, "figure1.png")
    fig2 = os.path.join(args.outdir, "figure2.png")
    make_figure(df, desc, pairwise, fig1)
    make_figure_distribution(df, fig2)
    print("\nSaved:", fig1)
    print("Saved:", fig2)

    # ---- Machine-readable summary ------------------------------------------
    import json

    summary = {
        "n_total": int(len(df)),
        "descriptives": {g: {k: float(v) for k, v in desc[g].items()} for g in GROUPS},
        "assumptions": {
            "shapiro_wilk": {g: {"W": float(shapiro[g]["W"]), "p": float(shapiro[g]["p"])} for g in GROUPS},
            "levene_median": {"F": float(levene_med.statistic), "p": float(levene_med.pvalue)},
            "levene_mean": {"F": float(levene_mean.statistic), "p": float(levene_mean.pvalue)},
            "bartlett": {"chi2": float(bartlett.statistic), "p": float(bartlett.pvalue)},
            "fligner_killeen": {"chi2": float(fligner.statistic), "p": float(fligner.pvalue)},
            "iqr_outliers": outlier_info,
        },
        "welch_anova": {k: float(v) for k, v in welch.items()},
        "classical_anova": {k: float(v) for k, v in classic.items()},
        "eta2_bootstrap_ci": [float(eta2_ci[0]), float(eta2_ci[1])],
        "kruskal_wallis": {"H": float(kw.statistic), "p": float(kw.pvalue)},
        "pairwise_games_howell": {
            f"{g1}-{g2}": {k: float(v) for k, v in res.items()}
            for (g1, g2), res in pairwise.items()
        },
    }
    with open(os.path.join(args.outdir, "results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Saved:", os.path.join(args.outdir, "results_summary.json"))


if __name__ == "__main__":
    main()
