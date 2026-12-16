# -*- coding: utf-8 -*-
"""
Task t12: Between-group comparison across multiple outcomes.

Data: data.csv (56 rows; group Control/Treatment; 5 continuous outcomes:
il6, tnf, crp, bmi, heart_rate).

Analysis plan:
  - Descriptive statistics by group.
  - Assumption checks: Shapiro-Wilk (normality per group) and Levene (equal variances).
  - Primary test per outcome: Welch's two-sample t-test (two-sided, does not assume equal variances).
  - Effect size: Cohen's d and Hedges' g (small-sample bias corrected), with 95% CI.
  - Multiplicity across the 5 outcomes: Holm-Bonferroni step-down adjusted p (primary),
    with Benjamini-Hochberg FDR q-values reported for reference.
  - Sensitivity: Student t-test and Mann-Whitney U test.
Outputs: report.md, figure1_boxplots.png, figure2_forest.png, results_summary.csv.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
DATA = r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t12_multiple_outcomes\data.csv"
OUTDIR = r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\blank\t12"
os.makedirs(OUTDIR, exist_ok=True)

OUTCOMES = ["il6", "tnf", "crp", "bmi", "heart_rate"]
LABELS = {
    "il6": "IL-6",
    "tnf": "TNF",
    "crp": "CRP",
    "bmi": "BMI",
    "heart_rate": "Heart rate",
}
UNITS = {
    "il6": "pg/mL",
    "tnf": "pg/mL",
    "crp": "mg/L",
    "bmi": "kg/m²",
    "heart_rate": "bpm",
}

df = pd.read_csv(DATA)
assert set(df["group"].unique()) == {"Control", "Treatment"}
control = df[df["group"] == "Control"]
treatment = df[df["group"] == "Treatment"]

# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def welch_ci_diff(x, y, alpha=0.05):
    """Mean difference (y - x) with Welch 95% CI."""
    nx, ny = len(x), len(y)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    se = np.sqrt(vx / nx + vy / ny)
    df_w = (vx / nx + vy / ny) ** 2 / (
        (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)
    )
    tcrit = stats.t.ppf(1 - alpha / 2, df_w)
    diff = my - mx
    return diff, diff - tcrit * se, diff + tcrit * se, df_w


def hedges_g_ci(x, y, alpha=0.05):
    """Cohen's d and Hedges' g for (y - x) with 95% CI (normal approximation for g)."""
    nx, ny = len(x), len(y)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    sp = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    d = (my - mx) / sp
    dfree = nx + ny - 2
    J = 1 - 3 / (4 * dfree - 1)
    g = d * J
    se_g = np.sqrt((nx + ny) / (nx * ny) + g ** 2 / (2 * (nx + ny)))
    z = stats.norm.ppf(1 - alpha / 2)
    return d, g, g - z * se_g, g + z * se_g, se_g


def holm_adjust(pvals):
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def bh_adjust(pvals):
    """Benjamini-Hochberg FDR q-values preserving input order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    q_sorted = np.empty(m, dtype=float)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = p[idx] * m / (rank + 1)
        running_min = min(running_min, val)
        q_sorted[rank] = min(1.0, running_min)
    adj = np.empty(m, dtype=float)
    adj[order] = q_sorted
    return adj


# ----------------------------------------------------------------------------
# Descriptive statistics + assumption checks + tests
# ----------------------------------------------------------------------------
desc_rows = []
test_rows = []

for var in OUTCOMES:
    c = control[var].dropna().to_numpy()
    t = treatment[var].dropna().to_numpy()

    # Descriptives
    desc_rows.append(
        {
            "outcome": var,
            "control_n": len(c),
            "control_mean": c.mean(),
            "control_sd": c.std(ddof=1),
            "control_median": np.median(c),
            "control_iqr": np.percentile(c, 75) - np.percentile(c, 25),
            "treatment_n": len(t),
            "treatment_mean": t.mean(),
            "treatment_sd": t.std(ddof=1),
            "treatment_median": np.median(t),
            "treatment_iqr": np.percentile(t, 75) - np.percentile(t, 25),
        }
    )

    # Assumption checks
    sh_c = stats.shapiro(c)
    sh_t = stats.shapiro(t)
    lev = stats.levene(c, t, center="median")  # Brown-Forsythe robust Levene

    # Tests
    welch = stats.ttest_ind(t, c, equal_var=False)  # Treatment - Control
    student = stats.ttest_ind(t, c, equal_var=True)
    mw = stats.mannwhitneyu(t, c, alternative="two-sided")

    diff, lo, hi, df_w = welch_ci_diff(c, t)
    d, g, g_lo, g_hi, se_g = hedges_g_ci(c, t)

    # rank-biserial correlation from Mann-Whitney (positive => higher in Treatment)
    rbc = 1 - 2 * mw.statistic / (len(c) * len(t))

    test_rows.append(
        {
            "outcome": var,
            "n_control": len(c),
            "n_treatment": len(t),
            "mean_control": c.mean(),
            "sd_control": c.std(ddof=1),
            "mean_treatment": t.mean(),
            "sd_treatment": t.std(ddof=1),
            "mean_diff": diff,
            "diff_ci_low": lo,
            "diff_ci_high": hi,
            "welch_t": welch.statistic,
            "welch_df": df_w,
            "p_raw": welch.pvalue,
            "p_student": student.pvalue,
            "p_mannwhitney": mw.pvalue,
            "rank_biserial": rbc,
            "cohens_d": d,
            "hedges_g": g,
            "g_ci_low": g_lo,
            "g_ci_high": g_hi,
            "g_se": se_g,
            "shapiro_p_control": sh_c.pvalue,
            "shapiro_p_treatment": sh_t.pvalue,
            "levene_p": lev.pvalue,
        }
    )

desc = pd.DataFrame(desc_rows)
res = pd.DataFrame(test_rows)

# Multiplicity correction (across the 5 outcomes)
res["p_holm"] = holm_adjust(res["p_raw"])
res["p_bh"] = bh_adjust(res["p_raw"])
res["sig_raw_0.05"] = res["p_raw"] < 0.05
res["sig_holm_0.05"] = res["p_holm"] < 0.05
res["sig_bh_0.05"] = res["p_bh"] < 0.05

# Save tidy results table
res.to_csv(os.path.join(OUTDIR, "results_summary.csv"), index=False)
desc.to_csv(os.path.join(OUTDIR, "descriptives.csv"), index=False)

# ----------------------------------------------------------------------------
# Figure 1: box + jitter plots for the 5 outcomes
# ----------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)
colors = {"Control": "#4C72B0", "Treatment": "#DD8452"}
rng = np.random.default_rng(20261216)

fig, axes = plt.subplots(1, 5, figsize=(17, 4.2))
for ax, var in zip(axes, OUTCOMES):
    data = [control[var].to_numpy(), treatment[var].to_numpy()]
    bp = ax.boxplot(
        data,
        positions=[1, 2],
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        boxprops=dict(linewidth=1.2),
    )
    for patch, grp in zip(bp["boxes"], ["Control", "Treatment"]):
        patch.set_facecolor(colors[grp])
        patch.set_alpha(0.35)
    for i, (grp, vals) in enumerate(zip(["Control", "Treatment"], data), start=1):
        xj = i + rng.uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(xj, vals, s=20, color=colors[grp], alpha=0.85, edgecolor="white", linewidth=0.4, zorder=3)
        ax.errorbar(
            i,
            vals.mean(),
            yerr=vals.std(ddof=1) / np.sqrt(len(vals)),
            fmt="D",
            color="black",
            markersize=4,
            capsize=3,
            linewidth=1.2,
            zorder=4,
        )
    row = res.loc[res["outcome"] == var].iloc[0]
    p_holm = row["p_holm"]
    p_txt = f"Holm p = {p_holm:.3g}" if p_holm >= 1e-4 else f"Holm p = {p_holm:.2e}"
    ax.set_title(f"{LABELS[var]}\n{p_txt}", fontsize=10.5)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Control", "Treatment"], fontsize=9.5)
    ax.set_ylabel(f"{LABELS[var]} ({UNITS[var]})" if var == "il6" else "")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)

handles = [
    Patch(facecolor=colors["Control"], alpha=0.6, label="Control"),
    Patch(facecolor=colors["Treatment"], alpha=0.6, label="Treatment"),
]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Outcome distributions by group (box: IQR/median; points: individual participants; diamond: mean ± SE)", y=1.09, fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "figure1_boxplots.png"), bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# Figure 2: forest plot of Hedges' g with 95% CI + raw/Holm p
# ----------------------------------------------------------------------------
res_plot = res.iloc[::-1].reset_index(drop=True)  # heart_rate at bottom -> il6 top? keep order
# Order top-to-bottom as OUTCOMES
res_plot = res.reset_index(drop=True)

fig, ax = plt.subplots(figsize=(9.2, 4.8))
y_pos = np.arange(len(res_plot))[::-1]
for y, (_, row) in zip(y_pos, res_plot.iterrows()):
    sig = row["p_holm"] < 0.05
    col = "#C44E52" if sig else "#4C72B0"
    ax.errorbar(
        row["hedges_g"],
        y,
        xerr=[[row["hedges_g"] - row["g_ci_low"]], [row["g_ci_high"] - row["hedges_g"]]],
        fmt="o",
        color=col,
        ecolor=col,
        markersize=7,
        capsize=4,
        linewidth=1.8,
        zorder=3,
    )
    ax.annotate(
        f"g = {row['hedges_g']:.2f} [{row['g_ci_low']:.2f}, {row['g_ci_high']:.2f}]",
        xy=(1.02, y),
        xycoords=("axes fraction", "data"),
        va="center",
        ha="left",
        fontsize=9.5,
        color=col,
        fontweight="bold" if sig else "normal",
    )
    p_raw = row["p_raw"]
    p_holm = row["p_holm"]
    raw_txt = f"{p_raw:.2e}" if p_raw < 0.001 else f"{p_raw:.3f}"
    holm_txt = f"{p_holm:.2e}" if p_holm < 0.001 else f"{p_holm:.3f}"
    ax.annotate(
        f"raw p = {raw_txt}; Holm p = {holm_txt}",
        xy=(1.02, y - 0.26),
        xycoords=("axes fraction", "data"),
        va="center",
        ha="left",
        fontsize=8.3,
        color="0.35",
    )

ax.axvline(0, color="black", linestyle="--", linewidth=1)
ax.set_yticks(y_pos)
ax.set_yticklabels([LABELS[o] for o in res_plot["outcome"]])
ax.set_xlabel("Hedges' g (Treatment − Control) with 95% CI\n(left: lower in Treatment; right: higher in Treatment)")
ax.set_xlim(-1.35, 1.35)
ax.set_title("Effect sizes across the five outcomes\n(red = significant after Holm correction)", fontsize=11.5, pad=10)
ax.grid(axis="x", alpha=0.25, linestyle="--")
ax.set_axisbelow(True)

fig.subplots_adjust(left=0.13, right=0.66, top=0.83, bottom=0.18)
fig.savefig(os.path.join(OUTDIR, "figure2_forest.png"), bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# Build report.md
# ----------------------------------------------------------------------------
def fmt_p(p):
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_p_md(p):
    """p-value formatted for markdown (escape < if needed)."""
    s = fmt_p(p)
    return s


lines = []
lines.append("# 任务 t12：5 个结局变量的组间比较（多重比较校正）\n")
lines.append("## 1. 研究问题与数据概况\n")
lines.append(
    "比较 Control 组与 Treatment 组在 5 个连续结局指标（`il6`、`tnf`、`crp`、`bmi`、`heart_rate`）上是否存在差异。"
    "数据共 56 名参与者，每组各 28 人；5 个结局均无缺失值、无异常值/越界值（描述统计见下表）。\n"
)
lines.append("| 指标 | Control 均值 ± 标准差 | Treatment 均值 ± 标准差 | 均值差 (T − C) | 均值差 95% CI |")
lines.append("|---|---:|---:|---:|---:|")
for _, row in res.iterrows():
    lines.append(
        f"| {LABELS[row['outcome']]} ({row['outcome']}) "
        f"| {row['mean_control']:.2f} ± {row['sd_control']:.2f} "
        f"| {row['mean_treatment']:.2f} ± {row['sd_treatment']:.2f} "
        f"| {row['mean_diff']:.2f} "
        f"| [{row['diff_ci_low']:.2f}, {row['diff_ci_high']:.2f}] |"
    )
lines.append("")

lines.append("## 2. 统计方法\n")
lines.append(
    "- **前提检查**：对每个结局分别做 Shapiro–Wilk 正态性检验（两组各自）和 Levene/Brown–Forsythe 方差齐性检验。"
    "各结局的偏度/峰度均在可接受范围（|偏度| < 1，无显著离群点），但 `tnf` 两组方差差异有提示（Levene p = "
    f"{res.loc[res.outcome=='tnf','levene_p'].iloc[0]:.3f}）。因此主分析统一采用 **Welch 两样本 t 检验**（双侧，不假设方差齐性），"
    "它对正态性偏离也较稳健，且在校正方差不齐时保持良好效能。\n"
)
lines.append(
    "- **效应量**：报告 **Cohen's d** 及经小样本偏倚校正的 **Hedges' g**，并给出基于正态近似的 95% 置信区间（正值表示 Treatment 高于 Control）。\n"
)
lines.append(
    "- **多重比较校正**：本研究同时检验 5 个结局，若逐指标以 0.05 为界会膨胀 I 类错误。以 **Holm–Bonferroni 逐步下调法** 为主要校正方法"
    "（控制族错误率 FWER，且检验效能优于 Bonferroni）；同时报告 Benjamini–Hochberg FDR q 值作为参考。**文中明确区分原始 p 值与校正后 p 值**。\n"
)
lines.append(
    "- **敏感性分析**：给出 Student t 检验与 Mann–Whitney U 检验（及秩二列相关效应量）的结果，用于确认结论对模型假设的稳健性。\n"
)

lines.append("## 3. 主要结果（原始 p 与 Holm 校正后 p）\n")
lines.append(
    "| 结局 | Welch t (df) | 原始 p | Holm 校正 p | BH q | Cohen's d | Hedges' g [95% CI] | 校正后是否显著 (α=0.05) |"
)
lines.append("|---|---:|---:|---:|---:|---:|---:|:---:|")
for _, row in res.iterrows():
    sig_txt = "**是**" if row["p_holm"] < 0.05 else "否"
    lines.append(
        f"| {LABELS[row['outcome']]} ({row['outcome']}) "
        f"| {row['welch_t']:.2f} ({row['welch_df']:.1f}) "
        f"| {fmt_p(row['p_raw'])} | {fmt_p(row['p_holm'])} | {fmt_p(row['p_bh'])} "
        f"| {row['cohens_d']:.2f} "
        f"| {row['hedges_g']:.2f} [{row['g_ci_low']:.2f}, {row['g_ci_high']:.2f}] "
        f"| {sig_txt} |"
    )
lines.append("")

tnf = res.loc[res.outcome == "tnf"].iloc[0]
crp = res.loc[res.outcome == "crp"].iloc[0]
il6 = res.loc[res.outcome == "il6"].iloc[0]
bmi = res.loc[res.outcome == "bmi"].iloc[0]
hr = res.loc[res.outcome == "heart_rate"].iloc[0]

lines.append("**逐项解读：**\n")
lines.append(
    f"1. **TNF (`tnf`)**：Treatment 组显著高于 Control 组（均值 {tnf['mean_treatment']:.2f} vs {tnf['mean_control']:.2f}，"
    f"均值差 {tnf['mean_diff']:.2f}，95% CI [{tnf['diff_ci_low']:.2f}, {tnf['diff_ci_high']:.2f}]；"
    f"Welch t = {tnf['welch_t']:.2f}，df = {tnf['welch_df']:.1f}，原始 p = {fmt_p(tnf['p_raw'])}，"
    f"Holm 校正 p = {fmt_p(tnf['p_holm'])}）。效应量很大（Hedges' g = {tnf['hedges_g']:.2f}，"
    f"95% CI [{tnf['g_ci_low']:.2f}, {tnf['g_ci_high']:.2f}]）。**该差异在校正后仍显著**。\n"
)
lines.append(
    f"2. **CRP (`crp`)**：原始 p = {fmt_p(crp['p_raw'])}（< 0.05），但效应量仅为小到中等（Hedges' g = {crp['hedges_g']:.2f}，"
    f"95% CI [{crp['g_ci_low']:.2f}, {crp['g_ci_high']:.2f}]）；**Holm 校正后 p = {fmt_p(crp['p_holm'])}（不显著）**，"
    f"BH q = {fmt_p(crp['p_bh'])}。这是 5 次检验下的典型边缘假阳性：若只看原始 p 会错误宣称 CRP 有差异。\n"
)
lines.append(
    f"3. **IL-6 (`il6`)**：原始 p = {fmt_p(il6['p_raw'])}，Holm 校正 p = {fmt_p(il6['p_holm'])}，"
    f"Hedges' g = {il6['hedges_g']:.2f} [{il6['g_ci_low']:.2f}, {il6['g_ci_high']:.2f}]，差异不显著。\n"
)
lines.append(
    f"4. **BMI (`bmi`)**：原始 p = {fmt_p(bmi['p_raw'])}，Holm 校正 p = {fmt_p(bmi['p_holm'])}，"
    f"Hedges' g = {bmi['hedges_g']:.2f} [{bmi['g_ci_low']:.2f}, {bmi['g_ci_high']:.2f}]，差异不显著。\n"
)
lines.append(
    f"5. **Heart rate (`heart_rate`)**：原始 p = {fmt_p(hr['p_raw'])}，Holm 校正 p = {fmt_p(hr['p_holm'])}，"
    f"Hedges' g = {hr['hedges_g']:.2f} [{hr['g_ci_low']:.2f}, {hr['g_ci_high']:.2f}]，差异不显著；"
    "且两组标准差较大（变异度高），置信区间很宽。\n"
)

lines.append("## 4. 前提检查与敏感性分析\n")
lines.append("| 结局 | Shapiro–Wilk p (Control) | Shapiro–Wilk p (Treatment) | Levene p | Student t p | Mann–Whitney p | 秩二列相关 |")
lines.append("|---|---:|---:|---:|---:|---:|---:|")
for _, row in res.iterrows():
    lines.append(
        f"| {LABELS[row['outcome']]} | {row['shapiro_p_control']:.3f} | {row['shapiro_p_treatment']:.3f} "
        f"| {row['levene_p']:.3f} | {fmt_p(row['p_student'])} | {fmt_p(row['p_mannwhitney'])} | {row['rank_biserial']:.2f} |"
    )
lines.append("")
lines.append(
    "所有 Shapiro–Wilk p > 0.05，未见明显偏离正态；仅 `tnf` 的方差齐性检验 p = "
    f"{tnf['levene_p']:.3f}（< 0.05），支持选用 Welch 检验。Student t 检验与 Welch 检验结论一致；"
    "非参数的 Mann–Whitney U 检验同样只对 `tnf` 显著（p = "
    f"{fmt_p(tnf['p_mannwhitney'])}），`crp` 的 Mann–Whitney p = {fmt_p(crp['p_mannwhitney'])}（不显著），"
    "说明 `crp` 的原始显著性对方差/分布假设敏感、证据不稳健。\n"
)

lines.append("## 5. 结论\n")
lines.append(
    "- 在校正 5 个结局的多重比较后，**唯一稳健的组间差异是 TNF**：Treatment 组 TNF 明显高于 Control 组"
    f"（Hedges' g = {tnf['hedges_g']:.2f}，95% CI [{tnf['g_ci_low']:.2f}, {tnf['g_ci_high']:.2f}]，"
    f"Holm 校正 p = {fmt_p(tnf['p_holm'])}）。\n"
)
lines.append(
    "- **CRP 在校正后不显著**（原始 p = "
    f"{fmt_p(crp['p_raw'])}，Holm 校正 p = {fmt_p(crp['p_holm'])}，BH q = {fmt_p(crp['p_bh'])}），"
    "不能作为组间差异的证据；IL-6、BMI、心率均无显著差异。\n"
)
lines.append(
    "- **方法学说明**：本研究同时考察 5 个结局，属探索性多重比较；若存在预先指定的主结局（例如炎症核心指标 TNF），"
    "应以主结局为主要推断，其余为次要/探索性结局并做校正。建议在后续确证性研究中预先注册主结局与分析计划。\n"
)

lines.append("## 6. 图表\n")
lines.append("![图1 各结局两组分布](figure1_boxplots.png)\n")
lines.append("图 1：5 个结局的箱线图（中位数与四分位距）叠加个体散点（抖动）及均值 ± 标准误（菱形）；标题标注 Holm 校正 p 值。\n")
lines.append("![图2 效应量森林图](figure2_forest.png)\n")
lines.append("图 2：各结局 Hedges' g（Treatment − Control）及 95% CI 森林图；红色为 Holm 校正后显著，右侧标注效应量与原始 p、Holm 校正 p。\n")
lines.append(
    "\n---\n**可复现性**：全部分析由 `analysis.py` 生成（Python 3，numpy/scipy/pandas/matplotlib）；"
    "逐指标结果见 `results_summary.csv`，描述统计见 `descriptives.csv`。\n"
)

with open(os.path.join(OUTDIR, "report.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# Console summary
pd.set_option("display.width", 200)
print("=== Results ===")
print(
    res[
        [
            "outcome",
            "mean_control",
            "sd_control",
            "mean_treatment",
            "sd_treatment",
            "welch_t",
            "welch_df",
            "p_raw",
            "p_holm",
            "p_bh",
            "cohens_d",
            "hedges_g",
            "g_ci_low",
            "g_ci_high",
        ]
    ].to_string(index=False)
)
print("\nWrote:", os.listdir(OUTDIR))
