# -*- coding: utf-8 -*-
"""
t06 | Three independent dose groups (Low / Medium / High) and continuous yield.

Primary analysis : one-way ANOVA + eta^2 / omega^2 + Tukey HSD
Robustness       : Welch ANOVA, Kruskal-Wallis, Games-Howell, Holm-adjusted Welch t
Diagnostics      : Shapiro-Wilk, Levene (mean & median), Bartlett, IQR outliers, Q-Q plots
Outputs          : figure1.png/.pdf (main paper figure), figure2.png/.pdf (diagnostics)

Run: D:/Miniconda/python.exe -I analysis.py
"""

from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import studentized_range, t as tdist, probplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ------------------------------------------------------------------------------
# Paths and constants
# ------------------------------------------------------------------------------
OUT_DIR = Path(__file__).resolve().parent
DATA_FILE = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t06_three_group_anova\data.csv"
)
GROUPS = ["Low", "Medium", "High"]
GROUP_COLORS = {"Low": "#0072B2", "Medium": "#E69F00", "High": "#009E73"}
ALPHA = 0.05
BOOT_N = 10000
RNG_SEED = 20261216


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def load_data():
    df = pd.read_csv(DATA_FILE)
    assert list(df.columns) == ["dose", "yield"], f"Unexpected columns: {df.columns}"
    assert set(df["dose"].unique()) == set(GROUPS), "Unexpected dose labels"
    n_missing = int(df.isna().sum().sum())
    n_dups = int(df.duplicated().sum())
    df = df.dropna()
    xs = {g: df.loc[df["dose"] == g, "yield"].to_numpy(dtype=float) for g in GROUPS}
    return df, xs, n_missing, n_dups


def mean_ci95(x):
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    h = tdist.ppf(1 - ALPHA / 2, n - 1) * se
    return x.mean() - h, x.mean() + h


def descriptive_table(xs):
    rows = []
    for g in GROUPS:
        x = xs[g]
        lo, hi = mean_ci95(x)
        q1, q3 = np.percentile(x, [25, 75])
        rows.append(
            {
                "group": g,
                "n": len(x),
                "mean": x.mean(),
                "sd": x.std(ddof=1),
                "se": x.std(ddof=1) / np.sqrt(len(x)),
                "ci_low": lo,
                "ci_high": hi,
                "median": np.median(x),
                "q1": q1,
                "q3": q3,
                "iqr": q3 - q1,
                "min": x.min(),
                "max": x.max(),
                "skew": stats.skew(x, bias=False),
                "kurtosis": stats.kurtosis(x, bias=False),
            }
        )
    return pd.DataFrame(rows)


def welch_anova(xs):
    """Welch's heteroscedastic one-way ANOVA (Welch, 1951)."""
    k = len(GROUPS)
    ni = np.array([len(xs[g]) for g in GROUPS], dtype=float)
    mi = np.array([xs[g].mean() for g in GROUPS])
    vi = np.array([xs[g].var(ddof=1) for g in GROUPS])
    wi = ni / vi
    W = wi.sum()
    m_w = (wi * mi).sum() / W
    a = ((1 - wi / W) ** 2 / (ni - 1)).sum()
    f_stat = (wi * (mi - m_w) ** 2).sum() / (k - 1) / (1 + 2 * (k - 2) / (k**2 - 1) * a)
    df1 = k - 1
    df2 = (k**2 - 1) / (3 * a)
    p_val = stats.f.sf(f_stat, df1, df2)
    return f_stat, df1, df2, p_val


def anova_table(xs):
    k = len(GROUPS)
    ni = np.array([len(xs[g]) for g in GROUPS], dtype=float)
    mi = np.array([xs[g].mean() for g in GROUPS])
    vi = np.array([xs[g].var(ddof=1) for g in GROUPS])
    grand = np.concatenate([xs[g] for g in GROUPS]).mean()
    ssb = (ni * (mi - grand) ** 2).sum()
    ssw = ((ni - 1) * vi).sum()
    sst = ssb + ssw
    dfb, dfw, dft = k - 1, int(ni.sum() - k), int(ni.sum() - 1)
    msb, msw = ssb / dfb, ssw / dfw
    f_stat = msb / msw
    p_val = stats.f.sf(f_stat, dfb, dfw)
    eta2 = ssb / sst
    omega2 = (ssb - dfb * msw) / (sst + msw)
    return dict(
        ssb=ssb, ssw=ssw, sst=sst, dfb=dfb, dfw=dfw, dft=dft,
        msb=msb, msw=msw, f=f_stat, p=p_val, eta2=eta2, omega2=omega2,
    )


def bootstrap_effect_sizes(xs, n_boot=BOOT_N, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    k = len(GROUPS)
    eta2_b, omega2_b = [], []
    for _ in range(n_boot):
        s = {g: rng.choice(xs[g], size=len(xs[g]), replace=True) for g in GROUPS}
        ni = np.array([len(s[g]) for g in GROUPS], dtype=float)
        mi = np.array([s[g].mean() for g in GROUPS])
        vi = np.array([s[g].var(ddof=1) for g in GROUPS])
        grand = np.concatenate([s[g] for g in GROUPS]).mean()
        ssb = (ni * (mi - grand) ** 2).sum()
        ssw = ((ni - 1) * vi).sum()
        sst = ssb + ssw
        msw = ssw / (ni.sum() - k)
        eta2_b.append(ssb / sst)
        omega2_b.append((ssb - (k - 1) * msw) / (sst + msw))
    eta2_b = np.array(eta2_b)
    omega2_b = np.array(omega2_b)
    return (
        np.percentile(eta2_b, [2.5, 97.5]),
        np.percentile(omega2_b, [2.5, 97.5]),
    )


def tukey_hsd(xs, msw, dfw):
    k = len(GROUPS)
    ni = np.array([len(xs[g]) for g in GROUPS], dtype=float)
    mi = np.array([xs[g].mean() for g in GROUPS])
    q_crit = studentized_range.ppf(1 - ALPHA, k, dfw)
    rows = []
    for i, j in itertools.combinations(range(k), 2):
        diff = mi[i] - mi[j]
        se = np.sqrt(msw / 2 * (1 / ni[i] + 1 / ni[j]))
        q_stat = abs(diff) / se
        p_adj = studentized_range.sf(q_stat, k, dfw)
        h = q_crit * se
        rows.append(
            {
                "pair": f"{GROUPS[i]} vs {GROUPS[j]}",
                "diff": diff,
                "se": se,
                "q": q_stat,
                "p_adj": p_adj,
                "ci_low": diff - h,
                "ci_high": diff + h,
            }
        )
    return pd.DataFrame(rows)


def games_howell(xs):
    k = len(GROUPS)
    rows = []
    for i, j in itertools.combinations(range(k), 2):
        a, b = GROUPS[i], GROUPS[j]
        xa, xb = xs[a], xs[b]
        na, nb = len(xa), len(xb)
        va, vb = xa.var(ddof=1), xb.var(ddof=1)
        diff = xa.mean() - xb.mean()
        se2 = 0.5 * (va / na + vb / nb)
        df_w = (va / na + vb / nb) ** 2 / (
            (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
        )
        q_stat = abs(diff) / np.sqrt(se2)
        p_adj = studentized_range.sf(q_stat, k, df_w)
        q_crit = studentized_range.ppf(1 - ALPHA, k, df_w)
        h = q_crit * np.sqrt(se2)
        rows.append(
            {
                "pair": f"{a} vs {b}",
                "diff": diff,
                "q": q_stat,
                "df": df_w,
                "p_adj": p_adj,
                "ci_low": diff - h,
                "ci_high": diff + h,
            }
        )
    return pd.DataFrame(rows)


def hedges_g(xs):
    rows = []
    for a, b in itertools.combinations(GROUPS, 2):
        xa, xb = xs[a], xs[b]
        n1, n2 = len(xa), len(xb)
        s1, s2 = xa.std(ddof=1), xb.std(ddof=1)
        sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
        d = (xa.mean() - xb.mean()) / sp
        j_corr = 1 - 3 / (4 * (n1 + n2) - 9)
        g = d * j_corr
        se_g = np.sqrt((n1 + n2) / (n1 * n2) + g**2 / (2 * (n1 + n2)))
        z = stats.norm.ppf(1 - ALPHA / 2)
        rows.append(
            {
                "pair": f"{a} vs {b}",
                "cohen_d": d,
                "hedges_g": g,
                "se_g": se_g,
                "ci_low": g - z * se_g,
                "ci_high": g + z * se_g,
            }
        )
    return pd.DataFrame(rows)


def welch_pairwise_holm(xs):
    rows = []
    for a, b in itertools.combinations(GROUPS, 2):
        xa, xb = xs[a], xs[b]
        na, nb = len(xa), len(xb)
        va, vb = xa.var(ddof=1), xb.var(ddof=1)
        diff = xa.mean() - xb.mean()
        se = np.sqrt(va / na + vb / nb)
        t_stat = diff / se
        df_w = (va / na + vb / nb) ** 2 / (
            (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
        )
        p_raw = 2 * tdist.sf(abs(t_stat), df_w)
        rows.append({"pair": f"{a} vs {b}", "diff": diff, "t": t_stat, "df": df_w, "p_raw": p_raw})
    # Holm step-down
    p = np.array([r["p_raw"] for r in rows])
    order = np.argsort(p)
    m = len(rows)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    return pd.DataFrame(rows)


def contrast_tests(xs, msw, dfw):
    """Orthogonal linear and quadratic contrasts for equally spaced doses (-1,0,1)/(1,-2,1)."""
    mi = np.array([xs[g].mean() for g in GROUPS])
    ni = np.array([len(xs[g]) for g in GROUPS], dtype=float)
    out = {}
    for name, c in [("linear", np.array([-1.0, 0.0, 1.0])), ("quadratic", np.array([1.0, -2.0, 1.0]))]:
        est = (c * mi).sum()
        se = np.sqrt(msw * (c**2 / ni).sum())
        t_stat = est / se
        p_val = 2 * tdist.sf(abs(t_stat), dfw)
        out[name] = dict(estimate=est, se=se, t=t_stat, p=p_val)
    return out


# ------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------
def set_pub_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def draw_bracket(ax, x1, x2, y, text, h=1.8):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.1, color="black", zorder=5)
    ax.text((x1 + x2) / 2, y + h + 0.8, text, ha="center", va="bottom", fontsize=9, zorder=5)


def make_figure1(xs, tukey_df, out_dir):
    set_pub_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.6), constrained_layout=True)
    rng = np.random.default_rng(RNG_SEED)

    for i, g in enumerate(GROUPS):
        x = xs[g]
        jitter = rng.uniform(-0.12, 0.12, size=len(x))
        ax.scatter(
            i + jitter, x, s=36, color=GROUP_COLORS[g], alpha=0.80,
            edgecolor="white", linewidth=0.6, zorder=3,
        )
        lo, hi = mean_ci95(x)
        mean = x.mean()
        ax.errorbar(
            i, mean, yerr=[[mean - lo], [hi - mean]], fmt="D", color="black",
            markerfacecolor="black", markeredgecolor="white", markeredgewidth=0.8,
            markersize=7.5, capsize=4.5, elinewidth=1.7, capthick=1.7, zorder=6,
        )

    # Tukey-adjusted pairwise annotations (only significant contrasts)
    p_map = dict(zip(tukey_df["pair"], tukey_df["p_adj"]))
    p_mh = p_map["Medium vs High"]
    p_lh = p_map["Low vs High"]
    draw_bracket(ax, 1, 2, 75.5, f"p = {p_mh:.4f}")
    draw_bracket(ax, 0, 2, 80.6, "p < 0.001" if p_lh < 0.001 else f"p = {p_lh:.4f}")

    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([f"{g}\n(n = {len(xs[g])})" for g in GROUPS])
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(23, 86)
    ax.set_yticks(np.arange(30, 81, 10))
    ax.set_xlabel("Dose group")
    ax.set_ylabel("Yield (a.u.)")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.7, color="#BBBBBB")

    point_handle = Line2D(
        [0], [0], marker="o", linestyle="none", markersize=7,
        markerfacecolor="#777777", markeredgecolor="white", label="Individual observation",
    )
    mean_handle = ax.errorbar(
        [np.nan], [np.nan], yerr=[1], fmt="D", color="black",
        markerfacecolor="black", markeredgecolor="white", markersize=7,
        capsize=4, elinewidth=1.6, label="Mean with 95% CI",
    )
    fig.legend(
        handles=[point_handle, mean_handle], loc="outside upper left",
        ncol=2, frameon=False, handletextpad=0.6, columnspacing=1.8,
        borderaxespad=0.2,
    )

    fig.savefig(out_dir / "figure1.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "figure1.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figure2(xs, out_dir):
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.8), constrained_layout=True)
    panels = [("(a)", "Low"), ("(b)", "Medium"), ("(c)", "High")]

    for ax, (label, g) in zip(axes.flat[:3], panels):
        x = xs[g]
        sw = stats.shapiro(x)
        (osm, osr), (slope, intercept, _r) = probplot(x, dist="norm")
        ax.scatter(osm, osr, s=26, color=GROUP_COLORS[g], alpha=0.85, edgecolor="white", linewidth=0.5, zorder=3)
        xx = np.array([osm.min(), osm.max()])
        ax.plot(xx, slope * xx + intercept, color="#333333", lw=1.1, zorder=2)
        ax.set_title(f"{g} (W = {sw.statistic:.3f}, p = {sw.pvalue:.3f})", fontsize=10)
        ax.set_xlabel("Theoretical normal quantiles")
        ax.set_ylabel("Sample quantiles (a.u.)")
        ax.text(-0.16, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=10.5, va="bottom")
        ax.grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
        ax.set_axisbelow(True)

    # Residual Q-Q (residuals from each group's mean, i.e. ANOVA residuals)
    res = np.concatenate([xs[g] - xs[g].mean() for g in GROUPS])
    sw_res = stats.shapiro(res)
    ax = axes.flat[3]
    (osm, osr), (slope, intercept, _r) = probplot(res, dist="norm")
    ax.scatter(osm, osr, s=26, color="#555555", alpha=0.85, edgecolor="white", linewidth=0.5, zorder=3)
    xx = np.array([osm.min(), osm.max()])
    ax.plot(xx, slope * xx + intercept, color="#333333", lw=1.1, zorder=2)
    ax.set_title(f"Residuals (W = {sw_res.statistic:.3f}, p = {sw_res.pvalue:.3f})", fontsize=10)
    ax.set_xlabel("Theoretical normal quantiles")
    ax.set_ylabel("Residual (a.u.)")
    ax.text(-0.16, 1.06, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=10.5, va="bottom")
    ax.grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
    ax.set_axisbelow(True)

    fig.savefig(out_dir / "figure2.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "figure2.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, xs, n_missing, n_dups = load_data()

    pd.set_option("display.width", 180)
    pd.set_option("display.max_columns", 30)

    print("=" * 78)
    print("DATA")
    print("=" * 78)
    print(f"n rows = {len(df)}, missing = {n_missing}, duplicated = {n_dups}")
    print(df["dose"].value_counts().reindex(GROUPS).to_string())

    # Outlier screening (1.5 IQR rule, within group)
    print("\nIQR outlier screening (1.5 x IQR within group):")
    for g in GROUPS:
        x = xs[g]
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        out = x[(x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)]
        print(f"  {g}: {list(np.round(out, 2)) if len(out) else 'none'}")

    print("\n" + "=" * 78)
    print("DESCRIPTIVE STATISTICS")
    print("=" * 78)
    desc = descriptive_table(xs)
    print(desc.round(3).to_string(index=False))

    print("\n" + "=" * 78)
    print("ASSUMPTION CHECKS")
    print("=" * 78)
    for g in GROUPS:
        sw = stats.shapiro(xs[g])
        print(f"Shapiro-Wilk {g:6s}: W = {sw.statistic:.4f}, p = {sw.pvalue:.4f}")
    res = np.concatenate([xs[g] - xs[g].mean() for g in GROUPS])
    sw_res = stats.shapiro(res)
    print(f"Shapiro-Wilk residuals: W = {sw_res.statistic:.4f}, p = {sw_res.pvalue:.4f}")
    print(f"Residual skewness = {stats.skew(res, bias=False):.3f}, excess kurtosis = {stats.kurtosis(res, bias=False):.3f}")

    lev_mean = stats.levene(*[xs[g] for g in GROUPS], center="mean")
    lev_med = stats.levene(*[xs[g] for g in GROUPS], center="median")
    bart = stats.bartlett(*[xs[g] for g in GROUPS])
    print(f"Levene (mean-centered)   : F({len(GROUPS)-1}, {len(df)-len(GROUPS)}) = {lev_mean.statistic:.4f}, p = {lev_mean.pvalue:.4f}")
    print(f"Brown-Forsythe (median)  : F({len(GROUPS)-1}, {len(df)-len(GROUPS)}) = {lev_med.statistic:.4f}, p = {lev_med.pvalue:.4f}")
    print(f"Bartlett                 : chi2({len(GROUPS)-1}) = {bart.statistic:.4f}, p = {bart.pvalue:.4f}")
    sds = [xs[g].std(ddof=1) for g in GROUPS]
    print(f"SD ratio (max/min) = {max(sds)/min(sds):.2f}; variance ratio = {(max(sds)/min(sds))**2:.2f}")

    print("\n" + "=" * 78)
    print("PRIMARY ANALYSIS: ONE-WAY ANOVA")
    print("=" * 78)
    a = anova_table(xs)
    print(f"SS_between = {a['ssb']:.3f} (df = {a['dfb']}), MS_between = {a['msb']:.3f}")
    print(f"SS_within  = {a['ssw']:.3f} (df = {a['dfw']}), MS_within  = {a['msw']:.3f}")
    print(f"SS_total   = {a['sst']:.3f} (df = {a['dft']})")
    print(f"F({a['dfb']}, {a['dfw']}) = {a['f']:.4f}, p = {a['p']:.6g}")
    print(f"eta^2 = {a['eta2']:.4f}, omega^2 = {a['omega2']:.4f}")
    eta_ci, omega_ci = bootstrap_effect_sizes(xs)
    print(f"eta^2 bootstrap 95% CI   = [{eta_ci[0]:.4f}, {eta_ci[1]:.4f}] (B = {BOOT_N}, seed = {RNG_SEED})")
    print(f"omega^2 bootstrap 95% CI = [{omega_ci[0]:.4f}, {omega_ci[1]:.4f}]")

    print("\n" + "=" * 78)
    print("ROBUSTNESS / SENSITIVITY ANALYSES")
    print("=" * 78)
    wf, wdf1, wdf2, wp = welch_anova(xs)
    print(f"Welch ANOVA: F({wdf1}, {wdf2:.2f}) = {wf:.4f}, p = {wp:.6g}")
    kw = stats.kruskal(*[xs[g] for g in GROUPS])
    eps2 = kw.statistic / (len(df) - 1)
    print(f"Kruskal-Wallis: H({len(GROUPS)-1}) = {kw.statistic:.4f}, p = {kw.pvalue:.6g}, epsilon^2 = {eps2:.4f}")

    print("\nTukey HSD (equal-variance assumption):")
    tk = tukey_hsd(xs, a["msw"], a["dfw"])
    print(tk.round(4).to_string(index=False))

    print("\nGames-Howell (unequal-variance robust):")
    gh = games_howell(xs)
    print(gh.round(4).to_string(index=False))

    print("\nWelch t-tests with Holm adjustment:")
    wt = welch_pairwise_holm(xs)
    print(wt.round(4).to_string(index=False))

    print("\nPairwise standardized mean differences (Hedges' g, positive = first group higher):")
    hg = hedges_g(xs)
    print(hg.round(3).to_string(index=False))

    print("\nExploratory orthogonal contrasts (equal-variance ANOVA error term, df = 51):")
    ct = contrast_tests(xs, a["msw"], a["dfw"])
    for name, v in ct.items():
        print(f"  {name:9s}: estimate = {v['estimate']:.3f}, SE = {v['se']:.3f}, t({a['dfw']}) = {v['t']:.3f}, p = {v['p']:.5g}")

    print("\n" + "=" * 78)
    print("FIGURES")
    print("=" * 78)
    make_figure1(xs, tk, OUT_DIR)
    make_figure2(xs, OUT_DIR)
    print("Saved:", OUT_DIR / "figure1.png", OUT_DIR / "figure1.pdf",
          OUT_DIR / "figure2.png", OUT_DIR / "figure2.pdf", sep="\n  ")


if __name__ == "__main__":
    main()
