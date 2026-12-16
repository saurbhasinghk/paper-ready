# -*- coding: utf-8 -*-
"""
t12 | 多个结局变量的组间比较 (Control vs Treatment, 5 outcomes)

Primary analysis : two-sided Welch's t-test per outcome (robust to unequal variance)
Sensitivity      : Mann-Whitney U test; Student's t-test
Multiplicity     : Benjamini-Hochberg FDR (q) and Holm-Bonferroni
Effect sizes     : Cohen's d (pooled SD) with 95% CI via noncentral t; Hedges' g
                   (and rank-biserial correlation for Mann-Whitney)
Outputs          : results_table.csv, figure1.png/pdf, figure2.png/pdf
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ----------------------------------------------------------------------------- paths
DATA = Path(r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
            r"\paper-ready\benchmark\tasks\t12_multiple_outcomes\data.csv")
OUTDIR = Path(__file__).resolve().parent
OUTDIR.mkdir(parents=True, exist_ok=True)

OUTCOMES = {
    "il6": ("IL-6", "pg/mL"),
    "tnf": ("TNF-$\\alpha$", "pg/mL"),
    "crp": ("CRP", "mg/L"),
    "bmi": ("BMI", "kg/m$^2$"),
    "heart_rate": ("Heart rate", "bpm"),
}
ORDER = list(OUTCOMES.keys())
ALPHA = 0.05

COL_CONTROL = "#0072B2"    # Okabe-Ito blue
COL_TREAT = "#D55E00"      # Okabe-Ito vermilion

# ----------------------------------------------------------------------------- helpers
def cohen_d_ci(diff, sp, n1, n2, df, alpha=0.05):
    """95% CI for Cohen's d via the noncentral t distribution (exact)."""
    k = np.sqrt(n1 * n2 / (n1 + n2))
    t_obs = diff / (sp / k)

    def solve(target_prob, lo, hi):
        f = lambda nc: stats.nct.ppf(target_prob, df, nc) - t_obs
        return brentq(f, lo, hi)

    try:
        # lower ncp solves t_obs = nct.ppf(1 - alpha/2, df, ncp)
        # upper ncp solves t_obs = nct.ppf(alpha/2, df, ncp)
        lo_nc = solve(1 - alpha / 2, -80, 80)
        hi_nc = solve(alpha / 2, -80, 80)
        return lo_nc / k, hi_nc / k
    except Exception:
        return np.nan, np.nan


def rank_biserial_ci(x_treat, x_ctrl, n_boot=5000, seed=20261216):
    """Rank-biserial correlation (positive = higher in Treatment) with bootstrap CI."""
    a, b = np.asarray(x_treat), np.asarray(x_ctrl)
    n1, n2 = len(a), len(b)
    rb = 2 * stats.mannwhitneyu(a, b).statistic / (n1 * n2) - 1
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        aa = rng.choice(a, n1, replace=True)
        bb = rng.choice(b, n2, replace=True)
        boots[i] = 2 * stats.mannwhitneyu(aa, bb).statistic / (n1 * n2) - 1
    return rb, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def holm_adjust(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def bh_adjust(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, p[idx] * m / (rank + 1))
        prev = min(prev, val)
        adj[idx] = prev
    return adj


def format_p(p):
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}" if p < 0.001 else f"{p:.3f}"


# ----------------------------------------------------------------------------- load & checks
df = pd.read_csv(DATA)
assert list(df.columns) == ["group"] + ORDER, df.columns.tolist()
assert df.isna().sum().sum() == 0
assert set(df["group"].unique()) == {"Control", "Treatment"}

ctrl = df[df["group"] == "Control"]
trt = df[df["group"] == "Treatment"]
n_c, n_t = len(ctrl), len(trt)

diag = {}
rows = []
for o in ORDER:
    xc = ctrl[o].to_numpy(float)
    xt = trt[o].to_numpy(float)
    n1, n2 = len(xc), len(xt)

    # --- assumptions
    sh_c = stats.shapiro(xc)
    sh_t = stats.shapiro(xt)
    lev = stats.levene(xc, xt, center="median")   # Brown-Forsythe
    bart = stats.bartlett(xc, xt)
    var_ratio = xt.var(ddof=1) / xc.var(ddof=1)
    skew_c, skew_t = stats.skew(xc), stats.skew(xt)
    kurt_c, kurt_t = stats.kurtosis(xc), stats.kurtosis(xt)
    diag[o] = dict(shapiro_C_W=sh_c.statistic, shapiro_C_p=sh_c.pvalue,
                   shapiro_T_W=sh_t.statistic, shapiro_T_p=sh_t.pvalue,
                   levene_p=lev.pvalue, bartlett_p=bart.pvalue, var_ratio=var_ratio,
                   skew_C=skew_c, skew_T=skew_t, kurt_C=kurt_c, kurt_T=kurt_t)

    # --- descriptives
    m_c, s_c = xc.mean(), xc.std(ddof=1)
    m_t, s_t = xt.mean(), xt.std(ddof=1)
    med_c, iqr_c = np.median(xc), np.subtract(*np.percentile(xc, [75, 25]))
    med_t, iqr_t = np.median(xt), np.subtract(*np.percentile(xt, [75, 25]))

    # --- primary: Welch's t-test, CI for mean difference
    diff = m_t - m_c
    se_w = np.sqrt(s_c ** 2 / n1 + s_t ** 2 / n2)
    df_w = (s_c ** 2 / n1 + s_t ** 2 / n2) ** 2 / (
        (s_c ** 2 / n1) ** 2 / (n1 - 1) + (s_t ** 2 / n2) ** 2 / (n2 - 1))
    t_crit = stats.t.ppf(1 - ALPHA / 2, df_w)
    ci_lo, ci_hi = diff - t_crit * se_w, diff + t_crit * se_w
    welch = stats.ttest_ind(xt, xc, equal_var=False)
    student = stats.ttest_ind(xt, xc, equal_var=True)
    mwu = stats.mannwhitneyu(xt, xc, alternative="two-sided")

    # --- effect size
    sp = np.sqrt(((n1 - 1) * s_c ** 2 + (n2 - 1) * s_t ** 2) / (n1 + n2 - 2))
    d = diff / sp
    g = d * (1 - 3 / (4 * (n1 + n2) - 9))
    d_lo, d_hi = cohen_d_ci(diff, sp, n1, n2, df_w)
    rb, rb_lo, rb_hi = rank_biserial_ci(xt, xc)

    rows.append(dict(
        outcome=o,
        n_Control=n1, mean_Control=m_c, sd_Control=s_c, median_Control=med_c, iqr_Control=iqr_c,
        n_Treatment=n2, mean_Treatment=m_t, sd_Treatment=s_t, median_Treatment=med_t, iqr_Treatment=iqr_t,
        mean_diff=diff, diff_ci_low=ci_lo, diff_ci_high=ci_hi,
        welch_t=welch.statistic, welch_df=df_w, welch_p=welch.pvalue,
        student_t=student.statistic, student_p=student.pvalue,
        mwu_U=mwu.statistic, mwu_p=mwu.pvalue, rank_biserial=rb,
        rank_biserial_ci_low=rb_lo, rank_biserial_ci_high=rb_hi,
        cohen_d=d, cohen_d_ci_low=d_lo, cohen_d_ci_high=d_hi, hedges_g=g,
        pooled_sd=sp,
    ))

res = pd.DataFrame(rows)
res["p_holm"] = holm_adjust(res["welch_p"])
res["p_bh"] = bh_adjust(res["welch_p"])
res.to_csv(OUTDIR / "results_table.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(diag).T.to_csv(OUTDIR / "assumption_checks.csv", encoding="utf-8-sig")

# ----------------------------------------------------------------------------- console report
print(f"N = {len(df)} (Control {n_c}, Treatment {n_t})")
print("\nAssumption checks")
print(pd.DataFrame(diag).T.round(4).to_string())
print("\nResults")
cols = ["outcome", "mean_Control", "sd_Control", "mean_Treatment", "sd_Treatment",
        "mean_diff", "diff_ci_low", "diff_ci_high", "welch_t", "welch_df", "welch_p",
        "p_bh", "p_holm", "cohen_d", "cohen_d_ci_low", "cohen_d_ci_high", "hedges_g",
        "mwu_p", "rank_biserial"]
print(res[cols].round(4).to_string(index=False))

# ----------------------------------------------------------------------------- figure 1
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 9.5,
    "axes.linewidth": 0.9,
    "savefig.dpi": 300,
})

rng = np.random.default_rng(7)
fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.4), constrained_layout=True)
axes = axes.ravel()

for i, o in enumerate(ORDER):
    ax = axes[i]
    r = res.iloc[i]
    name, unit = OUTCOMES[o]
    xc = ctrl[o].to_numpy(float)
    xt = trt[o].to_numpy(float)

    jit_c = rng.uniform(-0.11, 0.11, len(xc))
    jit_t = rng.uniform(-0.11, 0.11, len(xt))
    ax.scatter(np.zeros(len(xc)) + jit_c, xc, s=26, color=COL_CONTROL, alpha=0.80,
               edgecolor="white", linewidth=0.4, zorder=2)
    ax.scatter(np.ones(len(xt)) + jit_t, xt, s=26, color=COL_TREAT, alpha=0.80,
               edgecolor="white", linewidth=0.4, zorder=2)

    # mean +/- SD (black diamond, error bars = 1 SD)
    for xpos, m, s, col in [(0, r.mean_Control, r.sd_Control, COL_CONTROL),
                            (1, r.mean_Treatment, r.sd_Treatment, COL_TREAT)]:
        ax.errorbar(xpos, m, yerr=s, fmt="D", color="black", markerfacecolor="black",
                    markersize=6.5, elinewidth=1.5, capsize=6, capthick=1.5, zorder=5)

    # p annotation from Welch's t-test and BH q
    p_txt = f"$p_{{\\mathrm{{Welch}}}}$ = {format_p(r.welch_p)}"
    q_txt = f"$q_{{\\mathrm{{BH}}}}$ = {format_p(r.p_bh)}"
    ax.text(0.5, 0.965, p_txt + "\n" + q_txt, transform=ax.transAxes, ha="center", va="top",
            fontsize=8.8, color="#222222",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB",
                      linewidth=0.6, alpha=0.92))

    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Control\n(n = {n_c})", f"Treatment\n(n = {n_t})"])
    ax.set_ylabel(f"{name} ({unit})")
    ax.set_title(f"({'ABCDE'[i]}) {name}", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)

    # headroom for annotation box
    ymin, ymax = ax.get_ylim()
    span = ymax - ymin
    ax.set_ylim(ymin - 0.02 * span, ymax + 0.26 * span)

# 6th slot: legend + explanatory notes
ax = axes[5]
ax.axis("off")
handles = [
    Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=COL_CONTROL,
           markeredgecolor="white", markersize=8, label="Control (individual)"),
    Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=COL_TREAT,
           markeredgecolor="white", markersize=8, label="Treatment (individual)"),
    Line2D([0], [0], marker="D", linestyle="none", color="black", markerfacecolor="black",
           markersize=7, label="Mean $\\pm$ 1 SD (error bars)"),
]
leg = ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9.5,
                handletextpad=0.8, borderaxespad=0.2)
notes = (
    "Notes\n"
    "• Each dot = one participant; horizontal jitter added\n"
    "  only to reduce overlap.\n"
    "• Black diamond and error bars show group mean\n"
    "  $\\pm$ 1 standard deviation (SD).\n"
    "• $p_{Welch}$: two-sided Welch's t-test.\n"
    "• $q_{BH}$: Benjamini–Hochberg FDR-adjusted p across\n"
    "  the 5 outcomes.\n"
    "• Shaded box: $p$ = raw, $q$ = multiplicity-adjusted."
)
ax.text(0.0, 0.55, notes, transform=ax.transAxes, ha="left", va="top", fontsize=9.1,
        color="#222222", linespacing=1.45)

fig.suptitle("Individual-level outcomes by group: Control vs Treatment", fontsize=13.5,
             fontweight="bold", y=1.02)
fig.savefig(OUTDIR / "figure1.png", bbox_inches="tight", facecolor="white")
fig.savefig(OUTDIR / "figure1.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ----------------------------------------------------------------------------- figure 2
fig = plt.figure(figsize=(9.2, 4.7))
ax = fig.add_axes([0.155, 0.17, 0.825, 0.62])
ypos = np.arange(len(ORDER))[::-1]  # il6 at top

X_CI = 2.55    # column positions for the text table
X_P = 4.15
X_Q = 5.05

for i, o in enumerate(ORDER):
    r = res.iloc[i]
    y = ypos[i]
    sig = r.p_bh < ALPHA
    col = COL_TREAT if sig else "#6E6E6E"
    ax.errorbar(r.cohen_d, y, xerr=[[r.cohen_d - r.cohen_d_ci_low],
                                    [r.cohen_d_ci_high - r.cohen_d]],
                fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=5, capthick=1.4,
                markerfacecolor=col if sig else "white", markeredgecolor=col,
                markersize=8, markeredgewidth=1.5, zorder=4)
    ax.text(X_CI, y, f"{r.cohen_d:.2f} [{r.cohen_d_ci_low:.2f}, {r.cohen_d_ci_high:.2f}]",
            va="center", ha="left", fontsize=8.8, color="#222222")
    ax.text(X_P, y, format_p(r.welch_p), va="center", ha="left", fontsize=8.8, color="#222222")
    ax.text(X_Q, y, format_p(r.p_bh), va="center", ha="left", fontsize=8.8, color="#222222")

# column headers (in blended data-x / axes-y coordinates)
ax.text(X_CI, 1.035, "Cohen's d [95% CI]", transform=ax.get_yaxis_transform(),
        ha="left", va="bottom", fontsize=8.8, fontweight="bold", color="#333333")
ax.text(X_P, 1.035, "$p_{\\mathrm{Welch}}$", transform=ax.get_yaxis_transform(),
        ha="left", va="bottom", fontsize=8.8, fontweight="bold", color="#333333")
ax.text(X_Q, 1.035, "$q_{\\mathrm{BH}}$", transform=ax.get_yaxis_transform(),
        ha="left", va="bottom", fontsize=8.8, fontweight="bold", color="#333333")
ax.axvline(0, color="black", linestyle="--", linewidth=1.0, zorder=1)
ax.set_yticks(ypos)
ax.set_yticklabels([f"{OUTCOMES[o][0]}\n({OUTCOMES[o][1]})" for o in ORDER], fontsize=9.5)
fig.text(0.155, 0.955, "Effect sizes across the five outcomes", fontsize=12.5,
         fontweight="bold", ha="left", va="bottom")
for sp_ in ("top", "right"):
    ax.spines[sp_].set_visible(False)
ax.spines["left"].set_bounds(-0.5, len(ORDER) - 0.5)
ax.set_xlim(-1.25, 6.15)
ax.set_ylim(-0.6, len(ORDER) - 0.4)
ax.set_xticks([-1, 0, 1, 2])
ax.tick_params(axis="x", labelsize=9)
ax.set_xlabel("Cohen's d (Treatment − Control)", fontsize=10)

legend_elems = [
    Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=COL_TREAT,
           markeredgecolor=COL_TREAT, markersize=8, label="Significant after BH-FDR (q < 0.05)"),
    Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white",
           markeredgecolor="#6E6E6E", markeredgewidth=1.5, markersize=8,
           label="Not significant after BH-FDR"),
]
fig.legend(handles=legend_elems, loc="lower left", bbox_to_anchor=(0.155, 0.005),
           ncol=2, frameon=False, fontsize=8.4, handletextpad=0.4, columnspacing=1.6)
fig.text(0.155, 0.88, "Positive d = higher value in Treatment. Error bars: 95% CI of d (noncentral t).\n"
         "p: two-sided Welch's t-test; q: Benjamini–Hochberg FDR-adjusted p across the 5 outcomes.",
         fontsize=8.0, color="#444444", ha="left", va="bottom", linespacing=1.35)

fig.savefig(OUTDIR / "figure2.png", facecolor="white")
fig.savefig(OUTDIR / "figure2.pdf", facecolor="white")
plt.close(fig)

print("\nSaved:", [p.name for p in sorted(OUTDIR.iterdir())])
