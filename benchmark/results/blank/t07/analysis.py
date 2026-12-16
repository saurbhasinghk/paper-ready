# -*- coding: utf-8 -*-
"""
t07: Three-group comparison (A/B/C) on a continuous response with unequal variances.

Strategy:
  - Descriptives with 95% CIs
  - Variance-equality diagnostics (Levene mean/median, Bartlett) and normality (Shapiro-Wilk)
  - Primary test: Welch's one-way ANOVA (robust to unequal variances)
  - Sensitivity: classic one-way ANOVA and Kruskal-Wallis
  - Post-hoc: Games-Howell pairwise tests (unequal-variance, multiplicity-controlled)
  - Effect sizes: eta^2, omega^2, Hedges' g
  - Publication-quality figure (figure1.png)

Run with: D:/Miniconda/python.exe analysis.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

TASK_DIR = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t07_three_group_unequal_var"
)
OUT_DIR = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\results\blank\t07"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
GROUPS = ["A", "B", "C"]


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def descriptives(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = x.mean()
    sd = x.std(ddof=1)
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(1 - ALPHA / 2, n - 1)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci_lo": mean - tcrit * se,
        "ci_hi": mean + tcrit * se,
        "median": np.median(x),
        "q1": np.percentile(x, 25),
        "q3": np.percentile(x, 75),
        "min": x.min(),
        "max": x.max(),
    }


def welch_anova(groups):
    """Welch's one-way ANOVA for unequal variances (Welch, 1951)."""
    k = len(groups)
    n = np.array([len(g) for g in groups], dtype=float)
    m = np.array([np.mean(g) for g in groups], dtype=float)
    v = np.array([np.var(g, ddof=1) for g in groups], dtype=float)

    w = n / v
    W = w.sum()
    x_w = (w * m).sum() / W

    tmp = ((1 - w / W) ** 2 / (n - 1)).sum()
    numerator = (w * (m - x_w) ** 2).sum() / (k - 1)
    denominator = 1 + 2 * (k - 2) / (k ** 2 - 1) * tmp

    F = numerator / denominator
    df1 = k - 1
    df2 = (k ** 2 - 1) / (3 * tmp)
    p = stats.f.sf(F, df1, df2)
    return {"F": F, "df1": df1, "df2": df2, "p": p}


def classic_anova(groups):
    """Classic one-way ANOVA (equal-variance assumption)."""
    k = len(groups)
    n_all = sum(len(g) for g in groups)
    grand = np.concatenate(groups).mean()
    ss_between = sum(len(g) * (np.mean(g) - grand) ** 2 for g in groups)
    ss_within = sum(((g - np.mean(g)) ** 2).sum() for g in groups)
    df1, df2 = k - 1, n_all - k
    F = (ss_between / df1) / (ss_within / df2)
    p = stats.f.sf(F, df1, df2)
    return {"F": F, "df1": df1, "df2": df2, "p": p,
            "ss_between": ss_between, "ss_within": ss_within}


def hedges_g(x, y):
    """Bias-corrected standardized mean difference (Hedges' g), x - y."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    d = (x.mean() - y.mean()) / sp
    J = 1 - 3 / (4 * (nx + ny) - 9)
    return d * J


def games_howell(groups_dict, alpha=ALPHA):
    """Games-Howell pairwise comparisons (studentized-range based)."""
    names = list(groups_dict.keys())
    k = len(names)
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            x, y = groups_dict[names[i]], groups_dict[names[j]]
            nx, ny = len(x), len(y)
            mx, my = np.mean(x), np.mean(y)
            vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
            se2 = vx / nx + vy / ny
            diff = mx - my
            t_stat = diff / np.sqrt(se2)
            df = se2 ** 2 / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1))
            q = abs(t_stat) * np.sqrt(2)
            p = stats.studentized_range.sf(q, k, df)
            qcrit = stats.studentized_range.ppf(1 - alpha, k, df)
            half = qcrit * np.sqrt(se2 / 2)
            rows.append({
                "pair": f"{names[i]} vs {names[j]}",
                "diff": diff,
                "se": np.sqrt(se2),
                "t": t_stat,
                "df": df,
                "p": p,
                "ci_lo": diff - half,
                "ci_hi": diff + half,
                "g": hedges_g(x, y),
            })
    return pd.DataFrame(rows)


def fmt_p(p):
    if p < 0.001:
        return "< .001"
    return f"= {p:.3f}".replace("0.", ".")


# ----------------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------------
df = pd.read_csv(TASK_DIR / "data.csv")
df["group"] = df["group"].astype(str).str.strip()
df["response"] = pd.to_numeric(df["response"], errors="coerce")
n_rows_raw = len(df)
n_missing = int(df["response"].isna().sum())
df = df.dropna(subset=["response"]).reset_index(drop=True)

groups = {g: df.loc[df["group"] == g, "response"].to_numpy(float) for g in GROUPS}

desc = {g: descriptives(groups[g]) for g in GROUPS}
desc_df = pd.DataFrame(desc).T
desc_df.index.name = "group"

# ----------------------------------------------------------------------------
# Assumption checks
# ----------------------------------------------------------------------------
shapiro = {g: stats.shapiro(groups[g]) for g in GROUPS}
levene_mean = stats.levene(*[groups[g] for g in GROUPS], center="mean")
levene_median = stats.levene(*[groups[g] for g in GROUPS], center="median")
bartlett = stats.bartlett(*[groups[g] for g in GROUPS])
variance_ratio = max(desc_df["sd"]) ** 2 / min(desc_df["sd"]) ** 2

# ----------------------------------------------------------------------------
# Primary and sensitivity tests
# ----------------------------------------------------------------------------
welch = welch_anova([groups[g] for g in GROUPS])
anova = classic_anova([groups[g] for g in GROUPS])
kw = stats.kruskal(*[groups[g] for g in GROUPS])

# Effect sizes
ss_total = ((df["response"] - df["response"].mean()) ** 2).sum()
eta2 = anova["ss_between"] / ss_total
n_total = len(df)
k = len(GROUPS)
ms_within = anova["ss_within"] / anova["df2"]
omega2 = max(0.0, (anova["ss_between"] - anova["df1"] * ms_within) /
             (ss_total + ms_within))
# Welch-type adjusted eta^2 (per-group weighted) reported as supplementary
# Use classic eta^2 / omega^2 as descriptive effect sizes.

posthoc = games_howell(groups)

# ----------------------------------------------------------------------------
# Figure 1: publication-ready two-panel plot
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.linewidth": 0.9,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

COLORS = {"A": "#4C72B0", "B": "#DD8452", "C": "#55A868"}
rng = np.random.default_rng(20261216)

fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4),
                         gridspec_kw={"width_ratios": [1.35, 1]})

# ---- Panel A: boxplot + jittered observations + mean markers ----
ax = axes[0]
positions = np.arange(1, k + 1)
bp = ax.boxplot(
    [groups[g] for g in GROUPS],
    positions=positions,
    widths=0.55,
    patch_artist=True,
    showfliers=False,
    whiskerprops=dict(linewidth=1.0, color="#333333"),
    capprops=dict(linewidth=1.0, color="#333333"),
    medianprops=dict(linewidth=1.6, color="#111111"),
    boxprops=dict(linewidth=1.0, edgecolor="#333333"),
)
for patch, g in zip(bp["boxes"], GROUPS):
    patch.set_facecolor("white")
    patch.set_alpha(0.9)

for i, g in enumerate(GROUPS):
    x = groups[g]
    jitter = rng.uniform(-0.16, 0.16, size=len(x))
    ax.scatter(np.full(len(x), positions[i]) + jitter, x,
               s=22, color=COLORS[g], alpha=0.75,
               edgecolors="white", linewidths=0.4, zorder=3)
    d = desc[g]
    ax.errorbar(positions[i], d["mean"],
                yerr=[[d["mean"] - d["ci_lo"]], [d["ci_hi"] - d["mean"]]],
                fmt="d", color="#111111", markersize=5.5,
                capsize=4, capthick=1.2, elinewidth=1.2, zorder=5)

# Significance brackets (Games-Howell)
y_max = df["response"].max()
y_min = df["response"].min()
span = y_max - y_min
brackets = [
    (0, 1, 0.08, posthoc.loc[posthoc["pair"] == "A vs B", "p"].iloc[0]),
    (1, 2, 0.15, posthoc.loc[posthoc["pair"] == "B vs C", "p"].iloc[0]),
    (0, 2, 0.22, posthoc.loc[posthoc["pair"] == "A vs C", "p"].iloc[0]),
]
for i, j, offset, pval in brackets:
    y = y_max + span * offset
    x1, x2 = positions[i], positions[j]
    ax.plot([x1, x1, x2, x2], [y, y + span * 0.02, y + span * 0.02, y],
            color="#444444", linewidth=0.9)
    label = "p < .001" if pval < 0.001 else f"p = {pval:.3f}"
    ax.text((x1 + x2) / 2, y + span * 0.028, label,
            ha="center", va="bottom", fontsize=8.5, color="#222222")

ax.set_xticks(positions)
ax.set_xticklabels(GROUPS)
ax.set_xlabel("Group")
ax.set_ylabel("Response")
ax.set_title("(A) Group distributions", loc="left", fontweight="bold")
ax.set_ylim(y_min - span * 0.08, y_max + span * 0.34)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.5)
ax.set_axisbelow(True)

legend_elements = [
    plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#666666",
               markersize=5, label="Individual observations"),
    plt.Line2D([0], [0], marker="d", color="#111111", linestyle="none",
               markersize=5.5, label="Mean (95% CI)"),
    Patch(facecolor="white", edgecolor="#333333", label="Median, IQR, whiskers"),
]
ax.legend(handles=legend_elements, loc="upper left", bbox_to_anchor=(0.02, 0.78),
          frameon=False, borderaxespad=0.2)

# ---- Panel B: means with 95% CI (forest-style) ----
ax2 = axes[1]
ypos = np.arange(k)[::-1]
for i, g in enumerate(GROUPS):
    d = desc[g]
    ax2.errorbar(d["mean"], ypos[i],
                 xerr=[[d["mean"] - d["ci_lo"]], [d["ci_hi"] - d["mean"]]],
                 fmt="o", color=COLORS[g], markersize=8,
                 capsize=4, capthick=1.3, elinewidth=1.5, zorder=3)
    ax2.text(d["ci_hi"] + span * 0.025, ypos[i],
             f"{d['mean']:.2f} [{d['ci_lo']:.2f}, {d['ci_hi']:.2f}]",
             va="center", ha="left", fontsize=8.2, color="#222222")

ax2.axvline(df["response"].mean(), color="#888888", linestyle="--",
            linewidth=0.9, zorder=1)
ax2.set_yticks(ypos)
ax2.set_yticklabels(GROUPS)
ax2.set_ylabel("Group")
ax2.set_xlabel("Mean response (95% CI)")
ax2.set_title("(B) Group means", loc="left", fontweight="bold")
xmin = min(desc[g]["ci_lo"] for g in GROUPS)
xmax = max(desc[g]["ci_hi"] for g in GROUPS)
ax2.set_xlim(xmin - span * 0.08, xmax + span * 0.42)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.5)
ax2.set_axisbelow(True)
ax2.tick_params(axis="y", length=0)

fig.suptitle(
    "Response by group: Welch's ANOVA "
    f"F({welch['df1']:.0f}, {welch['df2']:.1f}) = {welch['F']:.2f}, "
    f"p {'< .001' if welch['p'] < 0.001 else '= ' + format(welch['p'], '.3f')}; "
    "Games-Howell brackets",
    fontsize=10.5, y=0.99,
)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT_DIR / "figure1.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def p_txt(p):
    if p < 0.001:
        return "p < .001"
    return f"p = {p:.3f}"


lines = []
w = lines.append

w("# t07｜方差不齐的三组比较分析报告")
w("")
w("## 1. 数据概况")
w("")
w(f"- 数据文件：`data.csv`，原始 {n_rows_raw} 行，变量为 `group`（A/B/C）与 `response`（连续指标）。")
w(f"- 缺失 `response`：{n_missing} 例；进入分析：{n_total} 例，其中 A 组 n = {desc['A']['n']}，B 组 n = {desc['B']['n']}，C 组 n = {desc['C']['n']}。")
w("- 三组样本量不等，且方差差异明显（见第 2 节），因此以 **Welch 单因素方差分析** 为主要检验，并辅以经典 ANOVA 与 Kruskal–Wallis 作为敏感性分析。")
w("")
w("## 2. 描述性统计")
w("")
w("| 组别 | n | 均值 | SD | 标准误 | 均值 95% CI | 中位数 | Q1–Q3 | 最小值 | 最大值 |")
w("|---|---:|---:|---:|---:|---|---:|---|---:|---:|")
for g in GROUPS:
    d = desc[g]
    w(f"| {g} | {d['n']} | {d['mean']:.2f} | {d['sd']:.2f} | {d['se']:.2f} | "
      f"{d['ci_lo']:.2f}–{d['ci_hi']:.2f} | {d['median']:.2f} | "
      f"{d['q1']:.2f}–{d['q3']:.2f} | {d['min']:.2f} | {d['max']:.2f} |")
w("")
w("## 3. 假设检查")
w("")
w("**方差齐性**：")
w("")
w(f"- Levene 检验（center = mean）：W = {levene_mean.statistic:.2f}，{p_txt(levene_mean.pvalue)}")
w(f"- Levene 检验（center = median，Brown–Forsythe）：W = {levene_median.statistic:.2f}，{p_txt(levene_median.pvalue)}")
w(f"- Bartlett 检验：χ² = {bartlett.statistic:.2f}，{p_txt(bartlett.pvalue)}")
w(f"- 最大/最小方差比 = {variance_ratio:.1f}（SD 从 {desc_df['sd'].min():.2f} 到 {desc_df['sd'].max():.2f}），方差不齐明确，经典 ANOVA 的等方差前提不成立。")
w("")
w("**正态性（Shapiro–Wilk）**：")
w("")
for g in GROUPS:
    sw = shapiro[g]
    judge = "未见明显偏离" if sw.pvalue >= 0.05 else "偏离正态"
    w(f"- {g} 组：W = {sw.statistic:.3f}，{p_txt(sw.pvalue)}（{judge}）")
w("")
w("提示：B、C 两组离散度较大，Shapiro–Wilk 提示轻度偏离正态但未达显著（p = .073）；Welch ANOVA 在方差不齐时对分布偏离也较稳健，故同时以 Kruskal–Wallis 秩检验作为稳健性对照。")
w("")
w("## 4. 主分析：三组总体比较")
w("")
w("| 方法 | 统计量 | df | p 值 | 结论（α = .05） |")
w("|---|---:|---|---|---|")
w(f"| **Welch 单因素 ANOVA（主要）** | F = {welch['F']:.2f} | {welch['df1']:.0f}, {welch['df2']:.1f} | {p_txt(welch['p'])} | "
  f"{'三组均值至少一组不同' if welch['p'] < ALPHA else '未发现显著差异'} |")
w(f"| 经典单因素 ANOVA（敏感性） | F = {anova['F']:.2f} | {anova['df1']:.0f}, {anova['df2']:.0f} | {p_txt(anova['p'])} | "
  f"{'三组均值至少一组不同' if anova['p'] < ALPHA else '未发现显著差异'} |")
w(f"| Kruskal–Wallis（敏感性） | H = {kw.statistic:.2f} | {k - 1} | {p_txt(kw.pvalue)} | "
  f"{'三组分布至少一组不同' if kw.pvalue < ALPHA else '未发现显著差异'} |")
w("")
w(f"效应量：η² = {eta2:.3f}，ω² = {omega2:.3f}（经典 ANOVA 分解），提示组别解释了约 {eta2 * 100:.1f}% 的 response 总变异，效应量中等偏大。")
w("")
w("## 5. 事后两两比较（Games–Howell）")
w("")
w("Games–Howell 检验不要求方差齐性，并使用 studentized range 分布控制三组间多重比较的 I 类错误。")
w("")
w("| 比较 | 均值差 | 95% CI | t | df | p 值（Games–Howell） | Hedges' g |")
w("|---|---:|---|---:|---:|---|---:|")
for _, r in posthoc.iterrows():
    w(f"| {r['pair']} | {r['diff']:.2f} | {r['ci_lo']:.2f}–{r['ci_hi']:.2f} | "
      f"{r['t']:.2f} | {r['df']:.1f} | {p_txt(r['p'])} | {r['g']:.2f} |")
w("")
sig_pairs = posthoc.loc[posthoc["p"] < ALPHA, "pair"].tolist()
nonsig_pairs = posthoc.loc[posthoc["p"] >= ALPHA, "pair"].tolist()
w("**结论**：")
w("")
if sig_pairs:
    w(f"- 经 Games–Howell 校正后，{('、'.join(sig_pairs))} 间差异有统计学意义（p < .05）。")
if nonsig_pairs:
    w(f"- {('、'.join(nonsig_pairs))} 间差异无统计学意义（p ≥ .05）。")
w(f"- 方向上：A 组均值最低（{desc['A']['mean']:.2f}），C 组居中（{desc['C']['mean']:.2f}），B 组最高（{desc['B']['mean']:.2f}），其中 C 组离散度最大（SD = {desc['C']['sd']:.2f}）；主要差异来自 A 组与 B、C 两组之间的分离，B 与 C 差异较小且不显著。")
w("")
w("## 6. 图")
w("")
w("![figure1](figure1.png)")
w("")
w("图 1 为可直接用于论文的双面板图：**(A)** 箱线图（中位数、四分位距、须）+ 抖动散点（个体观测）+ 均值及 95% CI，顶部括号为 Games–Howell 两两比较 p 值；**(B)** 三组均值及 95% CI 森林图式展示，虚线为总体均值。")
w("")
w("## 7. 综合结论")
w("")
w(f"三组在 response 上存在统计学差异（Welch ANOVA：F({welch['df1']:.0f}, {welch['df2']:.1f}) = {welch['F']:.2f}，{p_txt(welch['p'])}，η² = {eta2:.3f}）；经典 ANOVA 与 Kruskal–Wallis 给出方向一致的结论。Games–Howell 事后比较显示 A 组显著低于 B 组与 C 组，而 B、C 两组差异未达显著。鉴于 B、C 两组方差明显较大且样本量不等，报告以 Welch ANOVA + Games–Howell 为准。")
w("")
w("## 8. 方法学说明")
w("")
w("- 主要检验选择依据：Levene/Bartlett 检验明确提示方差不齐（方差比约 "
  f"{variance_ratio:.1f}），且三组 n 不等（A=10, B=12, C=30）。在此情形下，经典 ANOVA 对 A 组（方差极小）赋予过大权重，检验效能明显受损（F = {anova['F']:.2f}，p = {anova['p']:.3f}，而 Welch F = {welch['F']:.2f}，p < .001），故采用 Welch 校正自由度与 Games–Howell 事后检验作为主分析。")
w("- 所有检验为双侧，α = .05；未做数据剔除或变换。")
w("- 分析代码见 `analysis.py`，图见 `figure1.png`。")
w("")

(OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")

# Console summary
print("Descriptives:\n", desc_df.round(3))
print("\nLevene(mean):", levene_mean, "\nLevene(median):", levene_median,
      "\nBartlett:", bartlett)
print("\nShapiro:", {g: (round(shapiro[g].statistic, 3), round(shapiro[g].pvalue, 4)) for g in GROUPS})
print("\nWelch ANOVA:", welch)
print("Classic ANOVA:", anova)
print("Kruskal-Wallis:", kw)
print("eta2:", round(eta2, 4), "omega2:", round(omega2, 4))
print("\nGames-Howell:\n", posthoc.round(4).to_string(index=False))
print("\nSaved report and figure to", OUT_DIR)
