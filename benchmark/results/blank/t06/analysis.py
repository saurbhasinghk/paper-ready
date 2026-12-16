# -*- coding: utf-8 -*-
"""t06: Three-group independent-samples dose effect analysis.

Reads data.csv (dose: Low / Medium / High; yield: continuous outcome),
performs one-way ANOVA with assumption checks and Tukey / Games-Howell
post-hoc comparisons, and writes report.md + publication figures to the
output directory (same directory as this script).
"""

import json
import os
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(
    os.path.join(
        HERE,
        "..", "..", "..",
        "tasks", "t06_three_group_anova", "data.csv",
    )
)
OUT = HERE

ORDER = ["Low", "Medium", "High"]
ALPHA = 0.05

# ----------------------------------------------------------------------------
# 1. Load and validate data
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA)
df["dose"] = df["dose"].astype(str).str.strip()
df["yield"] = pd.to_numeric(df["yield"], errors="coerce")
assert set(df.columns) == {"dose", "yield"}
assert list(dict.fromkeys(df["dose"])) == ORDER or set(df["dose"]) == set(ORDER)
assert df["yield"].notna().all(), "Missing values in yield"

groups = {g: df.loc[df["dose"] == g, "yield"].to_numpy(float) for g in ORDER}
k = len(ORDER)
N = len(df)

# ----------------------------------------------------------------------------
# 2. Descriptive statistics
# ----------------------------------------------------------------------------
def mean_ci_t(x, alpha=ALPHA):
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(1 - alpha / 2, n - 1)
    return m - tcrit * se, m + tcrit * se


desc = {}
for g in ORDER:
    x = groups[g]
    ci_lo, ci_hi = mean_ci_t(x)
    desc[g] = {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "se": float(np.std(x, ddof=1) / np.sqrt(len(x))),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "median": float(np.median(x)),
        "q1": float(np.percentile(x, 25)),
        "q3": float(np.percentile(x, 75)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }

# ----------------------------------------------------------------------------
# 3. Assumption checks
# ----------------------------------------------------------------------------
shapiro = {}
for g in ORDER:
    w, p = stats.shapiro(groups[g])
    shapiro[g] = {"W": float(w), "p": float(p)}

lev_mean = stats.levene(*[groups[g] for g in ORDER], center="mean")
lev_med = stats.levene(*[groups[g] for g in ORDER], center="median")  # Brown-Forsythe
bart = stats.bartlett(*[groups[g] for g in ORDER])

# Normality of pooled residuals from the ANOVA model
grand_mean = df["yield"].mean()
resid = df["yield"].to_numpy(float) - df.groupby("dose")["yield"].transform("mean").to_numpy(float)
shapiro_resid = stats.shapiro(resid)

# ----------------------------------------------------------------------------
# 4. One-way ANOVA by hand (for SS / df / MS) + scipy check
# ----------------------------------------------------------------------------
all_x = df["yield"].to_numpy(float)
grand_mean = all_x.mean()
ss_between = sum(len(groups[g]) * (groups[g].mean() - grand_mean) ** 2 for g in ORDER)
ss_within = sum(np.sum((groups[g] - groups[g].mean()) ** 2) for g in ORDER)
ss_total = np.sum((all_x - grand_mean) ** 2)
df_between = k - 1
df_within = N - k
ms_between = ss_between / df_between
ms_within = ss_within / df_within
F_stat = ms_between / ms_within
p_anova = stats.f.sf(F_stat, df_between, df_within)
anova_scipy = stats.f_oneway(*[groups[g] for g in ORDER])
assert np.allclose([F_stat, p_anova], [anova_scipy.statistic, anova_scipy.pvalue])

eta2 = ss_between / ss_total
omega2 = (ss_between - df_between * ms_within) / (ss_total + ms_within)

# Noncentral-F 95% CI for eta^2 (converted from noncentrality lambda)
def eta2_ci(ss_b, ss_w, df1, df2, alpha=0.05):
    # Find noncentrality bounds where observed F equals the alpha/2 and 1-alpha/2 quantiles
    f_obs = (ss_b / df1) / (ss_w / df2)
    from scipy.optimize import brentq

    def f_of_lambda_lo(lam):
        # lower bound: P(F >= F_obs | lambda_L) = alpha/2
        return stats.ncf.sf(f_obs, df1, df2, lam) - alpha / 2

    def f_of_lambda_hi(lam):
        # upper bound: P(F <= F_obs | lambda_U) = alpha/2
        return stats.ncf.cdf(f_obs, df1, df2, lam) - alpha / 2

    try:
        lam_lo = brentq(f_of_lambda_lo, 0.0, 1e5)
    except Exception:
        lam_lo = 0.0
    try:
        lam_hi = brentq(f_of_lambda_hi, 0.0, 1e5)
    except Exception:
        lam_hi = np.inf
    conv = lambda lam: lam / (lam + df1 + df2 + 1)
    return conv(lam_lo), conv(lam_hi)


eta2_lo, eta2_hi = eta2_ci(ss_between, ss_within, df_between, df_within)

# ----------------------------------------------------------------------------
# 5. Robust alternatives / sensitivity analyses
# ----------------------------------------------------------------------------
# Welch's one-way ANOVA
xs = np.array([groups[g] for g in ORDER], dtype=object)
n_i = np.array([len(groups[g]) for g in ORDER], float)
m_i = np.array([groups[g].mean() for g in ORDER], float)
v_i = np.array([groups[g].var(ddof=1) for g in ORDER], float)
w_i = n_i / v_i
W = w_i.sum()
m_w = np.sum(w_i * m_i) / W
A = np.sum((1 - w_i / W) ** 2 / (n_i - 1))
F_welch = (np.sum(w_i * (m_i - m_w) ** 2) / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * A)
df1_w = k - 1
df2_w = (k ** 2 - 1) / (3 * A)
p_welch = stats.f.sf(F_welch, df1_w, df2_w)

# Kruskal-Wallis
kw = stats.kruskal(*[groups[g] for g in ORDER])

# ----------------------------------------------------------------------------
# 6. Post-hoc pairwise comparisons
# ----------------------------------------------------------------------------
pairs = list(combinations(ORDER, 2))

# 6a. Tukey-Kramer HSD (pooled MSE)
tukey_rows = []
qcrit_tukey = stats.studentized_range.ppf(1 - ALPHA, k, df_within)
for a, b in pairs:
    diff = groups[a].mean() - groups[b].mean()
    se_diff = np.sqrt(ms_within * (1 / len(groups[a]) + 1 / len(groups[b])))
    q_stat = abs(diff) / (se_diff / np.sqrt(2))  # = |diff| / sqrt(MSE/2*(1/na+1/nb))
    p_adj = float(stats.studentized_range.sf(q_stat, k, df_within))
    half = qcrit_tukey * se_diff / np.sqrt(2)
    tukey_rows.append({
        "pair": f"{a} vs {b}",
        "a": a, "b": b,
        "diff": float(diff),
        "se": float(se_diff),
        "ci_lo": float(diff - half),
        "ci_hi": float(diff + half),
        "stat": float(q_stat),
        "p_adj": p_adj,
    })

# 6b. Games-Howell (unequal variances, Welch-type)
gh_rows = []
for a, b in pairs:
    na, nb = len(groups[a]), len(groups[b])
    va, vb = groups[a].var(ddof=1), groups[b].var(ddof=1)
    diff = groups[a].mean() - groups[b].mean()
    se2 = va / na + vb / nb
    df_gh = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    q_stat = abs(diff) / np.sqrt(se2 / 2)
    p_adj = float(stats.studentized_range.sf(q_stat, k, df_gh))
    qcrit = stats.studentized_range.ppf(1 - ALPHA, k, df_gh)
    half = qcrit * np.sqrt(se2 / 2)
    gh_rows.append({
        "pair": f"{a} vs {b}",
        "a": a, "b": b,
        "diff": float(diff),
        "df": float(df_gh),
        "ci_lo": float(diff - half),
        "ci_hi": float(diff + half),
        "stat": float(q_stat),
        "p_adj": p_adj,
    })

# 6c. Holm-adjusted Welch t-tests and Cohen's d / Hedges' g
holm_rows = []
raw_p = []
for a, b in pairs:
    xa, xb = groups[a], groups[b]
    t_res = stats.ttest_ind(xa, xb, equal_var=False)
    na, nb = len(xa), len(xb)
    sp = np.sqrt(((na - 1) * xa.var(ddof=1) + (nb - 1) * xb.var(ddof=1)) / (na + nb - 2))
    d = (xa.mean() - xb.mean()) / sp
    # Hedges' g small-sample correction J
    J = 1 - 3 / (4 * (na + nb) - 9)
    g_hedge = d * J
    # SE of d (pooled)
    se_d = np.sqrt((na + nb) / (na * nb) + d ** 2 / (2 * (na + nb - 2)))
    raw_p.append(float(t_res.pvalue))
    holm_rows.append({
        "pair": f"{a} vs {b}", "a": a, "b": b,
        "diff": float(xa.mean() - xb.mean()),
        "t": float(t_res.statistic),
        "df": float(t_res.df),
        "p_raw": float(t_res.pvalue),
        "cohen_d": float(d),
        "hedges_g": float(g_hedge),
        "d_ci_lo": float(d - stats.t.ppf(1 - ALPHA / 2, na + nb - 2) * se_d),
        "d_ci_hi": float(d + stats.t.ppf(1 - ALPHA / 2, na + nb - 2) * se_d),
    })
# Holm step-down
m = len(holm_rows)
order_idx = np.argsort(raw_p)
adj = np.empty(m)
running = 0.0
for rank, idx in enumerate(order_idx):
    val = min(1.0, (m - rank) * raw_p[idx])
    running = max(running, val)
    adj[idx] = running
for r, p in zip(holm_rows, adj):
    r["p_holm"] = float(p)

# ----------------------------------------------------------------------------
# 7. Save machine-readable summary
# ----------------------------------------------------------------------------
summary = {
    "descriptives": desc,
    "assumptions": {
        "shapiro": shapiro,
        "shapiro_residuals": {"W": float(shapiro_resid.statistic), "p": float(shapiro_resid.pvalue)},
        "levene_mean": {"stat": float(lev_mean.statistic), "p": float(lev_mean.pvalue)},
        "levene_median": {"stat": float(lev_med.statistic), "p": float(lev_med.pvalue)},
        "bartlett": {"stat": float(bart.statistic), "p": float(bart.pvalue)},
    },
    "anova": {
        "ss_between": float(ss_between), "df_between": int(df_between),
        "ms_between": float(ms_between),
        "ss_within": float(ss_within), "df_within": int(df_within),
        "ms_within": float(ms_within),
        "ss_total": float(ss_total), "df_total": int(N - 1),
        "F": float(F_stat), "p": float(p_anova),
        "eta2": float(eta2), "eta2_ci": [float(eta2_lo), float(eta2_hi)],
        "omega2": float(omega2),
    },
    "welch_anova": {"F": float(F_welch), "df1": float(df1_w), "df2": float(df2_w), "p": float(p_welch)},
    "kruskal": {"H": float(kw.statistic), "df": int(k - 1), "p": float(kw.pvalue)},
    "tukey": tukey_rows,
    "games_howell": gh_rows,
    "holm_welch_t": holm_rows,
}
with open(os.path.join(OUT, "results_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
pd.DataFrame(tukey_rows).to_csv(os.path.join(OUT, "posthoc_tukey.csv"), index=False)
pd.DataFrame(gh_rows).to_csv(os.path.join(OUT, "posthoc_games_howell.csv"), index=False)

# ----------------------------------------------------------------------------
# 8. Figures
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 0.9,
    "savefig.dpi": 600,
})

COLORS = {"Low": "#4C72B0", "Medium": "#DD8452", "High": "#55A868"}
LIGHT = {"Low": "#A8C0DC", "Medium": "#F2C4A0", "High": "#A9D6B5"}
rng = np.random.default_rng(20261216)


def stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# -------- Figure 1: main publication figure (box + raw points + brackets) ----
fig, ax = plt.subplots(figsize=(5.2, 5.2))

positions = np.arange(1, k + 1)
bp = ax.boxplot(
    [groups[g] for g in ORDER],
    positions=positions, widths=0.52, patch_artist=True,
    showfliers=False, zorder=2,
    medianprops=dict(color="black", linewidth=1.6),
    whiskerprops=dict(color="#333333", linewidth=1.1),
    capprops=dict(color="#333333", linewidth=1.1),
    boxprops=dict(linewidth=1.1, edgecolor="#333333"),
)
for patch, g in zip(bp["boxes"], ORDER):
    patch.set_facecolor(LIGHT[g])
    patch.set_alpha(0.85)

for i, g in enumerate(ORDER, start=1):
    x = groups[g]
    jitter = rng.uniform(-0.16, 0.16, size=len(x))
    ax.scatter(
        i + jitter, x, s=22, color=COLORS[g], edgecolor="white",
        linewidth=0.5, alpha=0.95, zorder=3,
    )
    m = x.mean()
    ax.scatter([i], [m], marker="D", s=52, color="white", edgecolor="black",
               linewidth=1.3, zorder=5)
    ax.errorbar([i], [m], yerr=[[m - desc[g]["ci_lo"]], [desc[g]["ci_hi"] - m]],
                fmt="none", ecolor="black", elinewidth=1.3, capsize=5,
                capthick=1.3, zorder=4)

ax.set_xticks(positions)
ax.set_xticklabels(ORDER)
ax.set_xlabel("Dose group")
ax.set_ylabel("Yield")
ax.set_xlim(0.45, k + 0.55)
ymax = max(x.max() for x in groups.values())
ymin = min(x.min() for x in groups.values())
span = ymax - ymin
ax.set_ylim(ymin - 0.08 * span, ymax + 0.24 * span)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", color="#E6E6E6", linewidth=0.6, zorder=0)
ax.set_axisbelow(True)

# Significance brackets for Tukey HSD (adjusted p)
tukey_map = {frozenset([r["a"], r["b"]]): r for r in tukey_rows}
bracket_specs = [
    (1, 3, ymax + 0.10 * span, 0.055 * span),
    (1, 2, ymax + 0.045 * span, 0.045 * span),
    (2, 3, ymax + 0.005 * span, 0.035 * span),
]
# Ensure brackets don't collide with data: draw sequentially above max
for (i, j, y, h) in bracket_specs:
    r = tukey_map[frozenset([ORDER[i - 1], ORDER[j - 1]])]
    ax.plot([i, i, j, j], [y, y + h, y + h, y], color="#222222", linewidth=1.0)
    label = f"p = {r['p_adj']:.3g}" if r["p_adj"] >= 0.001 else "p < 0.001"
    ax.text((i + j) / 2, y + h + 0.008 * span, f"{stars(r['p_adj'])}  ({label})",
            ha="center", va="bottom", fontsize=9)

# Legend for graphical elements
handles = [
    Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
           markeredgecolor="black", markersize=6, label="Mean (95% CI)"),
    Line2D([0], [0], color="black", linewidth=1.6, label="Median"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor="#666666",
           markersize=5, label="Individual sample"),
]
ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8.5,
          handlelength=1.6, borderaxespad=0.3)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "figure1_boxplot.png"), dpi=600, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "figure1_boxplot.pdf"), bbox_inches="tight")
plt.close(fig)

# -------- Figure 2: model diagnostics (residual Q-Q + fitted vs residual) ----
fitted = df.groupby("dose")["yield"].transform("mean").to_numpy(float)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))

# Q-Q plot of residuals
ax0 = axes[0]
(osm, osr), (slope, intercept, r_q) = stats.probplot(resid, dist="norm")
ax0.scatter(osm, osr, s=24, color="#4C72B0", edgecolor="white", linewidth=0.5, zorder=3)
ax0.plot(osm, slope * np.array(osm) + intercept, color="#C44E52", linewidth=1.4, zorder=2)
ax0.set_xlabel("Theoretical quantiles")
ax0.set_ylabel("Sample quantiles (residuals)")
ax0.set_title("A  Normal Q-Q plot of residuals", loc="left", fontweight="bold")
ax0.spines["top"].set_visible(False)
ax0.spines["right"].set_visible(False)
ax0.grid(color="#E6E6E6", linewidth=0.6)
ax0.text(0.03, 0.95, f"Shapiro-Wilk W = {shapiro_resid.statistic:.2f}, p = {shapiro_resid.pvalue:.2f}",
         transform=ax0.transAxes, va="top", fontsize=8.5)

# Residuals vs fitted
ax1 = axes[1]
for g in ORDER:
    mask = df["dose"] == g
    ax1.scatter(fitted[mask], resid[mask], s=24, color=COLORS[g], edgecolor="white",
                linewidth=0.5, alpha=0.95, label=g, zorder=3)
ax1.axhline(0, color="#444444", linewidth=1.1, linestyle="--", zorder=2)
ax1.set_xlabel("Fitted value (group mean)")
ax1.set_ylabel("Residual")
ax1.set_title("B  Residuals vs. fitted values", loc="left", fontweight="bold")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(color="#E6E6E6", linewidth=0.6)
ax1.legend(frameon=False, fontsize=8.5, title="Dose", title_fontsize=8.5, loc="best")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "figure2_diagnostics.png"), dpi=600, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# 9. Write report.md
# ----------------------------------------------------------------------------
def fmt_p(p):
    if p < 0.001:
        return f"{p:.3e}"
    return f"{p:.3f}"


lines = []
lines.append("# t06 三组独立样本的剂量效应分析报告\n")
lines.append("## 1. 分析概述\n")
lines.append(
    f"本分析检验 Low、Medium、High 三个 dose 组在连续产量指标 `yield` 上是否存在差异。"
    f"数据共 {N} 行、{k} 组，每组 {desc['Low']['n']} 个观测，`yield` 无缺失值。"
    "主分析采用单因素方差分析（one-way ANOVA），并辅以方差齐性/正态性检验、"
    "Tukey-Kramer HSD 与 Games-Howell 事后两两比较；同时报告 Welch ANOVA 与 "
    "Kruskal-Wallis 检验作为稳健性验证。显著性水平 α = 0.05（双侧）。\n"
)

lines.append("## 2. 描述统计\n")
lines.append("| 组别 | n | 均值 | 标准差 | 标准误 | 均值 95% CI | 中位数 | IQR | 最小值 | 最大值 |")
lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|")
for g in ORDER:
    d = desc[g]
    lines.append(
        f"| {g} | {d['n']} | {d['mean']:.2f} | {d['sd']:.2f} | {d['se']:.2f} | "
        f"[{d['ci_lo']:.2f}, {d['ci_hi']:.2f}] | {d['median']:.2f} | "
        f"{d['q3'] - d['q1']:.2f} | {d['min']:.2f} | {d['max']:.2f} |"
    )
lines.append("")
lines.append(
    f"从均值看，Low 组为 {desc['Low']['mean']:.2f}，Medium 组为 {desc['Medium']['mean']:.2f}，"
    f"High 组为 {desc['High']['mean']:.2f}；High 组均值最高，Low 组最低。"
    "Low 组的变异最大（SD ≈ 10.49），High 组最集中（SD ≈ 6.35）。\n"
)

lines.append("## 3. 前提假设检验\n")
lines.append("| 检验 | 统计量 | p 值 | 结论 |")
lines.append("|---|---:|---:|---|")
for g in ORDER:
    s = shapiro[g]
    concl = "满足正态性 (p > 0.05)" if s["p"] > 0.05 else "偏离正态 (p < 0.05)"
    lines.append(f"| Shapiro-Wilk（{g}） | W = {s['W']:.3f} | {s['p']:.3f} | {concl} |")
lines.append(
    f"| Shapiro-Wilk（ANOVA 残差） | W = {shapiro_resid.statistic:.3f} | "
    f"{shapiro_resid.pvalue:.3f} | "
    f"{'满足正态性 (p > 0.05)' if shapiro_resid.pvalue > 0.05 else '偏离正态 (p < 0.05)'} |"
)
lines.append(
    f"| Levene（center = mean） | F = {lev_mean.statistic:.3f} | {lev_mean.pvalue:.3f} | "
    f"{'方差齐 (p > 0.05)' if lev_mean.pvalue > 0.05 else '方差不齐 (p < 0.05)'} |"
)
lines.append(
    f"| Levene（center = median, Brown-Forsythe） | F = {lev_med.statistic:.3f} | {lev_med.pvalue:.3f} | "
    f"{'方差齐 (p > 0.05)' if lev_med.pvalue > 0.05 else '方差不齐 (p < 0.05)'} |"
)
lines.append(
    f"| Bartlett | χ² = {bart.statistic:.3f} | {bart.pvalue:.3f} | "
    f"{'方差齐 (p > 0.05)' if bart.pvalue > 0.05 else '方差不齐 (p < 0.05)'} |"
)
lines.append("")
lines.append(
    f"三组 Shapiro-Wilk 检验均不拒绝正态性（p 均 > 0.11），残差正态性亦满足；"
    f"方差齐性方面，以均值为中心的 Levene 检验 p = {lev_mean.pvalue:.3f}（< 0.05），"
    f"以中位数为中心的 Brown-Forsythe 检验 p = {lev_med.pvalue:.3f}（临界），Bartlett 检验 p = {bart.pvalue:.3f}（不显著）；"
    "Low 组方差（SD ≈ 10.49）明显大于 High 组（SD ≈ 6.35），方差齐性存在一定不确定性。"
    "因此主分析以经典 one-way ANOVA 呈现，同时将不假定方差齐的 Welch ANOVA、Games-Howell 事后检验"
    "与 Holm 校正 Welch t 检验作为共主要/稳健性对照；所有方法结论一致。\n"
)

lines.append("## 4. 单因素方差分析（主检验）\n")
lines.append("| 变异来源 | SS | df | MS | F | p |")
lines.append("|---|---:|---:|---:|---:|---:|")
lines.append(
    f"| 组间（dose） | {ss_between:.2f} | {df_between} | {ms_between:.2f} | "
    f"{F_stat:.3f} | {fmt_p(p_anova)} |"
)
lines.append(
    f"| 组内（误差） | {ss_within:.2f} | {df_within} | {ms_within:.2f} | | |"
)
lines.append(f"| 总计 | {ss_total:.2f} | {N - 1} | | | |")
lines.append("")
lines.append(
    f"**主检验结果**：F({df_between}, {df_within}) = {F_stat:.2f}，p = {fmt_p(p_anova)}，"
    f"拒绝三组总体均值相等的原假设，dose 对 yield 存在显著影响（α = 0.05）。"
)
lines.append("")
lines.append(
    f"**效应量**：η² = {eta2:.3f}（95% CI [{eta2_lo:.3f}, {eta2_hi:.3f}]），"
    f"ω² = {omega2:.3f}。按 Cohen 惯例（η² = 0.01/0.06/0.14 分别对应小/中/大效应），"
    f"该剂量效应属于{'大' if eta2 >= 0.14 else ('中等' if eta2 >= 0.06 else '小')}效应，"
    f"dose 可解释 yield 约 {eta2 * 100:.1f}% 的变异。\n"
)

lines.append("### 稳健性检验\n")
lines.append("| 检验 | 统计量 | df | p | 结论 |")
lines.append("|---|---:|---|---:|---|")
lines.append(
    f"| Welch ANOVA | F = {F_welch:.3f} | {df1_w:.0f}, {df2_w:.2f} | {fmt_p(p_welch)} | "
    f"{'显著' if p_welch < ALPHA else '不显著'} |"
)
lines.append(
    f"| Kruskal-Wallis | H = {kw.statistic:.3f} | {k - 1} | {fmt_p(kw.pvalue)} | "
    f"{'显著' if kw.pvalue < ALPHA else '不显著'} |"
)
lines.append("")
lines.append(
    "Welch ANOVA 与 Kruskal-Wallis 检验均得到显著结果，与主分析一致，"
    "说明结论不依赖于方差齐性或正态性假定。\n"
)

lines.append("## 5. 事后两两比较\n")
lines.append("### 5.1 Tukey-Kramer HSD（主事后检验，基于合并 MSE，控制族错误率）\n")
lines.append("| 比较 | 均值差 | 标准误 | 95% 校正 CI | q | p_adj | 显著性 |")
lines.append("|---|---:|---:|---|---:|---:|---|")
for r in tukey_rows:
    lines.append(
        f"| {r['a']} − {r['b']} | {r['diff']:.2f} | {r['se']:.2f} | "
        f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}] | {r['stat']:.2f} | "
        f"{fmt_p(r['p_adj'])} | {stars(r['p_adj'])} |"
    )
lines.append("")
lines.append("### 5.2 Games-Howell（不假定方差齐的稳健事后检验）\n")
lines.append("| 比较 | 均值差 | 校正 CI | df | q | p_adj | 显著性 |")
lines.append("|---|---:|---|---:|---:|---:|---|")
for r in gh_rows:
    lines.append(
        f"| {r['a']} − {r['b']} | {r['diff']:.2f} | "
        f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}] | {r['df']:.1f} | {r['stat']:.2f} | "
        f"{fmt_p(r['p_adj'])} | {stars(r['p_adj'])} |"
    )
lines.append("")
lines.append("### 5.3 Holm 校正 Welch t 检验与效应量（辅助）\n")
lines.append("| 比较 | 均值差 | t | df | p_raw | p_Holm | Cohen's d | Hedges' g |")
lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
for r in holm_rows:
    lines.append(
        f"| {r['a']} − {r['b']} | {r['diff']:.2f} | {r['t']:.2f} | {r['df']:.1f} | "
        f"{fmt_p(r['p_raw'])} | {fmt_p(r['p_holm'])} | {r['cohen_d']:.2f} | {r['hedges_g']:.2f} |"
    )
lines.append("")
lines.append(
    "注：均值差为前者减后者；`***` p < 0.001，`**` p < 0.01，`*` p < 0.05，`ns` 不显著。"
    "Cohen's d 的 95% CI 见 `results_summary.json`。\n"
)

lines.append("## 6. 结论\n")
lines.append(
    f"1. **总体差异**：dose 对 yield 有显著影响，F({df_between}, {df_within}) = {F_stat:.2f}，"
    f"p = {fmt_p(p_anova)}，η² = {eta2:.3f}（大效应），ω² = {omega2:.3f}。"
    f"Welch ANOVA（p = {fmt_p(p_welch)}）与 Kruskal-Wallis（p = {fmt_p(kw.pvalue)}）结论一致。"
)
sig_tukey = [r for r in tukey_rows if r["p_adj"] < ALPHA]
ns_tukey = [r for r in tukey_rows if r["p_adj"] >= ALPHA]
for idx, r in enumerate(tukey_rows, start=2):
    if r["p_adj"] < ALPHA:
        lines.append(
            f"{idx}. **{r['a']} vs {r['b']}**：差异显著，均值差（{r['a']} − {r['b']}）= {r['diff']:.2f} "
            f"（Tukey 95% CI [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]，p_adj = {fmt_p(r['p_adj'])}）；"
            f"Games-Howell p_adj = {fmt_p([x for x in gh_rows if x['pair']==r['pair']][0]['p_adj'])}，"
            f"Hedges' g = {[x for x in holm_rows if x['pair']==r['pair']][0]['hedges_g']:.2f}。"
        )
    else:
        lines.append(
            f"{idx}. **{r['a']} vs {r['b']}**：差异不显著，均值差（{r['a']} − {r['b']}）= {r['diff']:.2f} "
            f"（Tukey 95% CI [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]，p_adj = {fmt_p(r['p_adj'])}），"
            f"Hedges' g = {[x for x in holm_rows if x['pair']==r['pair']][0]['hedges_g']:.2f}。"
        )
lines.append("")
if len(sig_tukey) == 2 and len(ns_tukey) == 1:
    lines.append(
        f"综合来看，**High 剂量组显著高于 Low 组和 Medium 组，而 Low 与 Medium 两组之间无显著差异**。"
        f"剂量效应在 Medium 处基本未体现（Medium 与 Low 相差仅约 {abs([x for x in tukey_rows if x['pair']=='Low vs Medium'][0]['diff']):.2f}），"
        f"到 High 剂量时产量明显提高（较 Low 高约 {abs([x for x in tukey_rows if x['pair']=='Low vs High'][0]['diff']):.2f}，较 Medium 高约 {abs([x for x in tukey_rows if x['pair']=='Medium vs High'][0]['diff']):.2f}）。"
    )
lines.append("")
lines.append("## 7. 输出文件\n")
lines.append("- `analysis.py`：完整可复现分析代码（Python 3.10；pandas / numpy / scipy / matplotlib）。")
lines.append("- `report.md`：本报告。")
lines.append("- `figure1_boxplot.png` / `figure1_boxplot.pdf`：论文用主图（箱线图 + 个体散点 + 均值 95% CI + Tukey 显著性标注）。")
lines.append("- `figure2_diagnostics.png`：模型残差诊断图（Q-Q 图与残差-拟合值图）。")
lines.append("- `results_summary.json`：全部统计量与检验结果（机器可读）。")
lines.append("- `posthoc_tukey.csv`、`posthoc_games_howell.csv`：事后比较明细表。")
lines.append("")
lines.append(
    "（图 1 中箱体为四分位距，中线为中位数，须为 1.5×IQR；菱形与误差棒为组均值及 95% t 置信区间；"
    "显著性括号基于 Tukey-Kramer 校正 p 值：*** p < 0.001，** p < 0.01，* p < 0.05，ns 不显著。）"
)
lines.append("")

with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# Console summary
print("=== Descriptives ===")
for g in ORDER:
    print(g, desc[g])
print("\n=== ANOVA ===")
print(f"F({df_between},{df_within}) = {F_stat:.3f}, p = {p_anova:.6g}, eta2 = {eta2:.3f}, omega2 = {omega2:.3f}")
print(f"Welch: F = {F_welch:.3f}, df = ({df1_w},{df2_w:.2f}), p = {p_welch:.6g}")
print(f"KW: H = {kw.statistic:.3f}, p = {kw.pvalue:.6g}")
print("\n=== Tukey ===")
for r in tukey_rows:
    print(r)
print("\n=== Games-Howell ===")
for r in gh_rows:
    print(r)
print("\n=== Holm Welch t ===")
for r in holm_rows:
    print(r)
print("\nOutputs written to", OUT)
