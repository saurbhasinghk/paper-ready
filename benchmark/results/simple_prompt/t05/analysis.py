# -*- coding: utf-8 -*-
"""
t05: Paired pre-post analysis with non-normal differences and outliers.

Primary test : two-sided exact Wilcoxon signed-rank test on post - pre
Effect sizes : matched-pairs rank-biserial correlation (bootstrap CI),
               Hodges-Lehmann shift (exact distribution-free CI),
               median difference (bootstrap CI), and (for comparison)
               mean difference / Cohen's dz with t-based CI.
Sensitivity  : sign test, sign-flip permutation tests, paired t-test,
               analysis excluding the three extreme positive changes.

Outputs (written next to this script):
  - report.md
  - figure1.png  (paired trajectories, difference distribution, Q-Q plot)
  - figure2.png  (forest plot of sensitivity estimates)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent
DATA = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t05_paired_nonnormal\data.csv"
)
RNG = np.random.default_rng(20261216)
B = 20000

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def rank_biserial_paired(d):
    """Matched-pairs rank-biserial correlation: (W+ - W-) / (W+ + W-)."""
    r = stats.rankdata(np.abs(d))
    wp = r[d > 0].sum()
    wm = r[d < 0].sum()
    return (wp - wm) / (wp + wm)


def bootstrap_stat(d, func, B=B, seed=20261216):
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(B, n))
    bs = d[idx]
    vals = np.array([func(row) for row in bs])
    return vals


def hl_shift(d):
    """Hodges-Lehmann estimator for paired data: median of Walsh averages."""
    n = len(d)
    w = [(d[i] + d[j]) / 2.0 for i in range(n) for j in range(i, n)]
    return float(np.median(w))


def hl_exact_ci(d, alpha=0.05):
    """Exact distribution-free CI for the HL shift by inverting the Wilcoxon
    signed-rank test over the ordered Walsh averages."""
    d = np.sort(np.asarray(d, dtype=float))
    n = len(d)
    w = np.sort([(d[i] + d[j]) / 2.0 for i in range(n) for j in range(i, n)])
    pvals = np.array(
        [
            stats.wilcoxon(d - delta, alternative="two-sided", method="exact").pvalue
            for delta in w
        ]
    )
    inside = np.where(pvals > alpha)[0]
    return float(w[inside[0]]), float(w[inside[-1]])


def grubbs_test(x, alpha=0.05):
    """Two-sided Grubbs test for a single outlier."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    m, s = x.mean(), x.std(ddof=1)
    G = np.max(np.abs(x - m)) / s
    t = np.sqrt(n * (n - 2) * G**2 / ((n - 1) ** 2 - n * G**2))
    p = min(1.0, 2 * n * (1 - stats.t.cdf(t, n - 2)))
    tcrit = stats.t.ppf(1 - alpha / (2 * n), n - 2)
    Gcrit = ((n - 1) / np.sqrt(n)) * np.sqrt(tcrit**2 / (n - 2 + tcrit**2))
    return G, Gcrit, p


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ----------------------------------------------------------------------------
# Data and descriptives
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA)
assert list(df.columns) == ["subject", "pre", "post"]
assert len(df) == 24 and df["subject"].is_unique and not df.isna().any().any()

df["diff"] = df["post"] - df["pre"]
d = df["diff"].to_numpy(dtype=float)
n = len(d)
pre = df["pre"].to_numpy(dtype=float)
post = df["post"].to_numpy(dtype=float)

desc = {}
for name, x in [("pre", pre), ("post", post), ("diff", d)]:
    q1, q3 = np.percentile(x, [25, 75])
    sw = stats.shapiro(x)
    desc[name] = dict(
        n=len(x),
        mean=x.mean(),
        sd=x.std(ddof=1),
        median=float(np.median(x)),
        q1=float(q1),
        q3=float(q3),
        iqr=float(q3 - q1),
        min=x.min(),
        max=x.max(),
        skew=stats.skew(x),
        kurt=stats.kurtosis(x, fisher=False),  # Pearson kurtosis (normal = 3)
        shapiro_W=sw.statistic,
        shapiro_p=sw.pvalue,
    )

# Assumption checks
lev = stats.levene(pre, post, center="median")  # Brown-Forsythe, robust
lev_mean = stats.levene(pre, post, center="mean")
q1, q3 = np.percentile(d, [25, 75])
iqr = q3 - q1
fence_lo, fence_hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
mad = np.median(np.abs(d - np.median(d)))
modz = 0.6745 * (d - np.median(d)) / mad
out_mask = np.abs(modz) > 3.5
out_rows = df.loc[out_mask, ["subject", "pre", "post", "diff"]].copy()
out_rows["modz"] = modz[out_mask]
G, Gcrit, Gp = grubbs_test(d)
# outlier status by IQR rule
iqr_out = (d < fence_lo) | (d > fence_hi)

# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
# Primary: exact two-sided Wilcoxon signed-rank test
wil = stats.wilcoxon(d, alternative="two-sided", method="exact", zero_method="wilcox")
r = stats.rankdata(np.abs(d))
Wp = r[d > 0].sum()
Wm = r[d < 0].sum()
r_rb = rank_biserial_paired(d)
rrb_bs = bootstrap_stat(d, rank_biserial_paired)
rrb_ci = np.percentile(rrb_bs, [2.5, 97.5])

# Location shift estimates
hl = hl_shift(d)
hl_lo, hl_hi = hl_exact_ci(d)
med = float(np.median(d))
med_bs = bootstrap_stat(d, np.median)
med_ci = np.percentile(med_bs, [2.5, 97.5])

# Mean-based (for comparison / sensitivity)
tt = stats.ttest_rel(post, pre)
mean_d = d.mean()
sd_d = d.std(ddof=1)
se_d = stats.sem(d)
tcrit = stats.t.ppf(0.975, n - 1)
mean_ci = (mean_d - tcrit * se_d, mean_d + tcrit * se_d)
dz = mean_d / sd_d
dz_bs = bootstrap_stat(d, lambda x: x.mean() / x.std(ddof=1))
dz_ci = np.percentile(dz_bs, [2.5, 97.5])

# Sign test (assumption-light)
n_pos = int((d > 0).sum())
n_neg = int((d < 0).sum())
n_zero = int((d == 0).sum())
sign = stats.binomtest(n_pos, n_pos + n_neg, 0.5, alternative="two-sided")

# Sign-flip permutation tests
perm_rng = np.random.default_rng(20261217)
S = 200000
signs = perm_rng.choice([-1.0, 1.0], size=(S, n))
perm_means = (signs * d).mean(axis=1)
perm_mean_p = (np.sum(np.abs(perm_means) >= abs(mean_d)) + 1) / (S + 1)
perm_medians = np.median(signs * d, axis=1)
perm_med_p = (np.sum(np.abs(perm_medians) >= abs(med)) + 1) / (S + 1)

# Sensitivity: exclude the 3 extreme positive outliers (keep n=21, incl. S17 +0.38)
ex = d[np.abs(d) < 20]
ex_mean = ex.mean()
ex_sd = ex.std(ddof=1)
ex_ci = stats.t.interval(0.95, len(ex) - 1, loc=ex_mean, scale=stats.sem(ex))
ex_t = stats.ttest_1samp(ex, 0.0)

# Pearson/Spearman pre-post association (descriptive)
pear = stats.pearsonr(pre, post)
spear = stats.spearmanr(pre, post)

# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "figure.dpi": 150,
    }
)

c_dec = "#4C72B0"
c_inc = "#C44E52"
c_zero = "#222222"
c_med = "#1B4965"
c_mean = "#D07D00"

fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))

# --- Panel A: paired trajectories -------------------------------------------
ax = axes[0]
jitter = np.linspace(-0.045, 0.045, n)
# shuffle jitter deterministically so it is not correlated with subject order
jitter = jitter[np.random.default_rng(7).permutation(n)]
x_pre, x_post = 0.0, 1.0
for i in range(n):
    color = c_inc if d[i] > 0 else c_dec
    lw = 1.6 if abs(d[i]) > 20 else 1.0
    alpha = 0.95 if abs(d[i]) > 20 else 0.55
    ax.plot(
        [x_pre + jitter[i], x_post + jitter[i]],
        [pre[i], post[i]],
        color=color,
        alpha=alpha,
        lw=lw,
        zorder=1,
    )
    ax.scatter(
        [x_pre + jitter[i], x_post + jitter[i]],
        [pre[i], post[i]],
        s=30,
        color=color,
        alpha=alpha,
        edgecolor="white",
        linewidth=0.4,
        zorder=2,
    )
# label the three extreme increases
for i in np.where(np.abs(d) > 20)[0]:
    ax.annotate(
        f"{df['subject'].iloc[i]} ({d[i]:+.1f})",
        xy=(x_post + jitter[i], post[i]),
        xytext=(8, 4),
        textcoords="offset points",
        fontsize=8,
        color=c_inc,
    )
# median with IQR error bars
for xpos, arr in [(x_pre, pre), (x_post, post)]:
    q1a, q3a = np.percentile(arr, [25, 75])
    m = np.median(arr)
    ax.errorbar(
        xpos,
        m,
        yerr=[[m - q1a], [q3a - m]],
        fmt="o",
        color="black",
        ms=7,
        capsize=4,
        lw=1.6,
        zorder=5,
    )
ax.plot(
    [x_pre, x_post],
    [np.median(pre), np.median(post)],
    ls="--",
    color="black",
    lw=1.2,
    zorder=4,
)
ax.set_xticks([x_pre, x_post])
ax.set_xticklabels(["Pre", "Post"])
ax.set_xlim(-0.32, 1.42)
ax.set_ylim(100, 178)
ax.set_ylabel("Measured value (a.u.)")
ax.set_title("A  Individual paired trajectories")
handles = [
    Line2D([0], [0], color=c_dec, marker="o", lw=1.2, ms=6, label="Decrease (post < pre)"),
    Line2D([0], [0], color=c_inc, marker="o", lw=1.2, ms=6, label="Increase (post > pre)"),
    Line2D(
        [0], [0], color="black", marker="o", ls="--", lw=1.2, ms=6,
        label="Median (error bar: IQR)",
    ),
]
ax.legend(handles=handles, loc="upper left", fontsize=8.2, handlelength=1.8,
          borderaxespad=0.2)

# --- Panel B: distribution of differences ----------------------------------
ax = axes[1]
bins = np.arange(-10, 47, 4)
counts, edges, patches = ax.hist(d, bins=bins, color="#B8C4D6", edgecolor="white", zorder=1)
# recolour outlier bins
for p, left in zip(patches, edges[:-1]):
    if left >= 20:
        p.set_facecolor("#E8A5A5")
        p.set_edgecolor("white")
# individual points jittered at the base of each bar
rng_j = np.random.default_rng(11)
y_j = rng_j.uniform(0.0, 0.9, size=n)
colors = np.where(d > 0, c_inc, c_dec)
ax.scatter(d, y_j, s=22, c=colors, alpha=0.9, edgecolor="white", linewidth=0.4, zorder=3)
ax.axvline(0, color=c_zero, ls="--", lw=1.1, zorder=2)
ax.axvline(med, color=c_med, ls="-", lw=1.8, zorder=4)
ax.axvline(mean_d, color=c_mean, ls=":", lw=1.8, zorder=4)
ax.set_xlabel("Post - Pre difference (a.u.)")
ax.set_ylabel("Number of subjects")
ax.set_title("B  Distribution of paired differences")
ax.set_xlim(-11, 47)
ax.set_ylim(0, max(counts) + 2.2)
# legend for lines only
line_handles = [
    Line2D([0], [0], color=c_zero, ls="--", lw=1.2, label="Zero (no change)"),
    Line2D([0], [0], color=c_med, ls="-", lw=1.8, label=f"Median = {med:.2f}"),
    Line2D([0], [0], color=c_mean, ls=":", lw=1.8, label=f"Mean = {mean_d:.2f}"),
]
ax.legend(handles=line_handles, loc="upper center", fontsize=8.0)
ax.text(
    0.98, 0.72,
    f"Shapiro-Wilk p = {desc['diff']['shapiro_p']:.1e}\n"
    f"Skewness = {desc['diff']['skew']:.2f}\n"
    f"3 outliers > +30",
    transform=ax.transAxes, ha="right", va="top", fontsize=8.2,
)

# --- Panel C: Q-Q plot of differences --------------------------------------
ax = axes[2]
osm, osr = stats.probplot(d, dist="norm", fit=False)
ax.scatter(osm, osr, s=30, c=np.where(np.sort(d) > 0, c_inc, c_dec),
           edgecolor="white", linewidth=0.4, zorder=3)
slope, intercept, rq = stats.probplot(d, dist="norm", fit=True)[1]
xs = np.array([min(osm) - 0.2, max(osm) + 0.2])
ax.plot(xs, slope * xs + intercept, color="black", lw=1.2, ls="--", zorder=2)
for i in np.where(np.abs(d) > 20)[0]:
    j = int(np.argmin(np.abs(osr - d[i])))
    ax.annotate(df["subject"].iloc[i], xy=(osm[j], osr[j]), xytext=(5, -10),
                textcoords="offset points", fontsize=8, color=c_inc)
ax.set_xlabel("Theoretical normal quantile")
ax.set_ylabel("Observed Post - Pre difference (a.u.)")
ax.set_title("C  Q-Q plot of differences")
ax.text(0.03, 0.97, "Outliers depart strongly\nfrom the normal line", transform=ax.transAxes,
        va="top", fontsize=8.5)

fig.tight_layout()
fig.savefig(OUTDIR / "figure1.png", bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# Figure 2: sensitivity forest plot
# ----------------------------------------------------------------------------
# Estimates on the difference scale (post - pre), each with 95% CI.
def fmt_p_eq(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


rows = [
    (
        "Paired t-test (mean)",
        mean_d, mean_ci[0], mean_ci[1], tt.pvalue, f"mean = {mean_d:.2f}, {fmt_p_eq(tt.pvalue)}",
    ),
    (
        "Mean, permutation (sign-flip)",
        mean_d, mean_ci[0], mean_ci[1], perm_mean_p, f"p = {perm_mean_p:.2f}",
    ),
    (
        "Mean, outliers excluded (n=21)",
        ex_mean, ex_ci[0], ex_ci[1], ex_t.pvalue, f"mean = {ex_mean:.2f}, {fmt_p_eq(ex_t.pvalue)}",
    ),
    (
        "Median difference (bootstrap CI)",
        med, med_ci[0], med_ci[1], perm_med_p, f"median = {med:.2f}, perm p = {perm_med_p:.3f}",
    ),
    (
        "Hodges-Lehmann shift (Wilcoxon)",
        hl, hl_lo, hl_hi, wil.pvalue, f"HL = {hl:.2f}, p = {wil.pvalue:.3f}",
    ),
]
fig, ax = plt.subplots(figsize=(7.4, 3.9))
ypos = np.arange(len(rows))[::-1]
for y, (label, est, lo, hi, pval, txt) in zip(ypos, rows):
    col = c_dec if hi < 0 else (c_mean if lo < 0 < hi else c_inc)
    ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o", color=col, ms=6,
                capsize=4, lw=1.7)
    ax.text(15.5, y, txt, va="center", ha="left", fontsize=8.5, color="#333333")
ax.axvline(0, color="black", ls="--", lw=1.1)
ax.set_yticks(ypos)
ax.set_yticklabels([r[0] for r in rows], fontsize=9)
ax.set_xlabel("Post - Pre difference (a.u.) with 95% CI")
ax.set_title("Sensitivity of the location-shift estimate to the analysis method")
ax.set_xlim(-10, 28)
ax.grid(axis="x", ls=":", lw=0.6, color="#cccccc", alpha=0.7)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUTDIR / "figure2.png", bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def row(name, v):
    return (
        f"| {name} | {v['n']} | {v['mean']:.2f} | {v['sd']:.2f} | "
        f"{v['median']:.2f} | {v['q1']:.2f} 至 {v['q3']:.2f} | "
        f"{v['skew']:.2f} | {v['kurt']:.2f} | {v['shapiro_W']:.3f} | {fmt_p(v['shapiro_p'])} |"
    )


out_list = "; ".join(
    f"{r.subject}: pre {r.pre:.2f}, post {r.post:.2f}, diff {r.diff:+.2f} (modified z = {r.modz:.1f})"
    for r in out_rows.itertuples()
)

report = f"""# t05｜前后测差值有离群点：统计分析报告

**数据**：`data.csv`（24 名受试者，`subject`、`pre`、`post`，无缺失、无重复，完整配对）  
**分析日期**：2026-12-16  
**分析脚本**：`analysis.py`（Python 3 / numpy / scipy / pandas / matplotlib）  
**图表**：`figure1.png`（主图）、`figure2.png`（敏感性分析）

> **单位说明**：`data.csv` 未提供测量指标名称与单位，因此图中坐标轴统一标注为 **a.u.（arbitrary units，任意单位）**；若实际指标有单位（如 mmHg），仅需替换轴标签，数值与统计结论不受影响。

---

## 摘要

24 名受试者的 post − pre 差值严重偏离正态（Shapiro-Wilk *W* = {desc['diff']['shapiro_W']:.3f}，*p* = {desc['diff']['shapiro_p']:.2e}），且存在 3 个强正离群值（S03 +38.00、S10 +30.00、S16 +42.00）。因此主分析采用**双侧精确 Wilcoxon 符号秩检验**，并辅以不依赖对称性的符号检验及多种敏感性分析。

主分析显示 post 相对 pre 的中位下降约为 **4.3–4.5 a.u.**：Wilcoxon 符号秩检验 *W*⁺ = {Wp:.0f}、*W*⁻ = {Wm:.0f}，*p* = {wil.pvalue:.3f}；Hodges-Lehmann 中位偏移 = {hl:.2f}（精确分布无关 95% CI {hl_lo:.2f} 至 {hl_hi:.2f}）；差值中位数 = {med:.2f}（bootstrap 95% CI {med_ci[0]:.2f} 至 {med_ci[1]:.2f}）；匹配对秩二列相关 *r*<sub>rb</sub> = {r_rb:.3f}（bootstrap 95% CI {rrb_ci[0]:.3f} 至 {rrb_ci[1]:.3f}）。24 人中有 {n_neg} 人下降（{n_neg/n*100:.1f}%），符号检验 *p* = {sign.pvalue:.4f}。

相反，配对 *t* 检验 *t*({n-1}) = {tt.statistic:.3f}，*p* = {tt.pvalue:.3f}，均值差 = {mean_d:.2f}（95% CI {mean_ci[0]:.2f} 至 {mean_ci[1]:.2f}，Cohen's *d*<sub>z</sub> = {dz:.2f}），因为 3 个大幅上升的个体把均值拉回至接近 0、并把标准差从约 2 放大到 14.2。**两种方法结论方向看似不一致，本质是估计目标不同**：数据支持“多数个体出现小幅下降”的稳健结论，但整体均值差接近 0，提示存在明显的个体异质性；不能将中位下降直接外推为所有个体的平均效应，也不能排除少数个体大幅上升是真实应答而非误差。详见“结论与局限”。

---

## 1. 方法

### 1.1 分析策略

| 步骤 | 内容 | 结果/用途 |
|---|---|---|
| 1 | 描述统计与图形检查 | 表 1、图 1A–B |
| 2 | 差值正态性（Shapiro-Wilk、偏度、峰度、Q-Q 图） | 差值严重非正态（图 1C） |
| 3 | 离群点识别（IQR 1.5×IQR 规则、MAD 修正 z、Grubbs） | 识别 3 个强正离群值 |
| 4 | 方差齐性（Levene / Brown-Forsythe） | 报告，非配对 *t* 的前提，仅作参考 |
| 5 | **主检验**：双侧精确 Wilcoxon 符号秩检验 | 不要求差值正态 |
| 6 | 效应量 + 95% CI | HL 偏移（精确 CI）、中位数差（bootstrap CI）、*r*<sub>rb</sub>（bootstrap CI） |
| 7 | 敏感性/假设更少的对照 | 符号检验、符号翻转置换检验、配对 *t*、剔除 3 个离群值后分析 |

**检验选择依据**：配对设计的 *t* 检验要求**差值**近似正态（而非 pre、post 各自的边际分布）；本数据差值偏度 {desc['diff']['skew']:.2f}、Pearson 峰度 {desc['diff']['kurt']:.2f}，Shapiro-Wilk *p* = {desc['diff']['shapiro_p']:.2e}，Q-Q 图尾部严重翘起，故 *t* 检验不满足前提，仅作对照。Wilcoxon 符号秩检验不要求正态，但要求差值分布近似对称；由于 3 个离群值破坏对称性，额外报告不要求对称性的**符号检验**和**符号翻转置换检验**，并报告对离群值不敏感的**中位数差**与 **Hodges-Lehmann 偏移**。

**效应量定义**：
- 匹配对秩二列相关：*r*<sub>rb</sub> = (*W*⁺ − *W*⁻)/(*W*⁺ + *W*⁻)，取值 [−1, 1]，负值表示 post < pre；95% CI 为个体重抽样 bootstrap（B = {B:,}，百分位法，随机种子 20261216）。
- Hodges-Lehmann 偏移：所有 Walsh 平均 (d<sub>i</sub> + d<sub>j</sub>)/2（i ≤ j）的中位数；95% CI 通过 Wilcoxon 符号秩检验在 Walsh 平均上反演得到（精确分布无关 CI）。
- 中位数差：差值中位数；95% CI 为 percentile bootstrap（B = {B:,}）。
- 均值差：配对 *t* 的 95% CI；Cohen's *d*<sub>z</sub> = mean(d)/SD(d)。

### 1.2 前提检查

**表 1　描述统计与正态性检验（n = 24）**

| 变量 | n | 均值 | SD | 中位数 | 四分位距（Q1–Q3） | 偏度 | 峰度<sup>a</sup> | Shapiro-Wilk W | p |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
{row("pre", desc['pre'])}
{row("post", desc['post'])}
{row("post − pre", desc['diff'])}

<sup>a</sup> Pearson 峰度（正态分布 = 3）。

- **pre** 与 **post** 的边际分布与正态无显著偏离（Shapiro-Wilk *p* = {desc['pre']['shapiro_p']:.3f}、{desc['post']['shapiro_p']:.3f}），但**配对差值**严重非正态（*W* = {desc['diff']['shapiro_W']:.3f}，*p* = {desc['diff']['shapiro_p']:.2e}）。这是选择 Wilcoxon 而非配对 *t* 的直接依据。
- **方差齐性**（仅作描述；配对设计不要求两组独立方差齐）：Levene 检验（均值中心）*F* = {lev_mean.statistic:.2f}，*p* = {lev_mean.pvalue:.3f}；Brown-Forsythe（中位数中心）*F* = {lev.statistic:.2f}，*p* = {lev.pvalue:.3f}。post 的离散度更大（SD {desc['post']['sd']:.2f} vs {desc['pre']['sd']:.2f}），主要由 3 个大幅上升者造成。
- **离群点**：差值 IQR = {desc['diff']['iqr']:.2f}，1.5×IQR 上界为 {fence_hi:.2f}、下界为 {fence_lo:.2f}；IQR 规则标记 {int(iqr_out.sum())} 个离群值。MAD = {mad:.2f}，修正 z 分数（|z| > 3.5）标记 {int(out_mask.sum())} 个强离群值：{out_list}。Grubbs 单离群点检验 *G* = {G:.3f}（临界值 {Gcrit:.3f}，*p* ≈ {Gp:.3f}），同样提示存在离群值。
- **线性关联（描述）**：pre 与 post 的 Pearson *r* = {pear.statistic:.3f}（*p* = {pear.pvalue:.3f}），Spearman *ρ* = {spear.statistic:.3f}（*p* = {spear.pvalue:.3f}）；关联较弱且部分受离群值影响，仅作参考。

---

## 2. 结果

### 2.1 主分析（Wilcoxon 符号秩检验）

- **检验统计量**：*W*⁺ = {Wp:.0f}（正差值秩和），*W*⁻ = {Wm:.0f}（负差值秩和），总秩和 300；双侧**精确** *p* = {wil.pvalue:.4f}（正态近似 *z* = {(Wp - n*(n+1)/4)/np.sqrt(n*(n+1)*(2*n+1)/24):.3f}，*p* ≈ 0.022）。
- **方向**：{n_neg}/{n}（{n_neg/n*100:.1f}%）受试者 post < pre，{n_pos}/{n}（{n_pos/n*100:.1f}%）post > pre；下降者的变化幅度集中在 −7.81 至 −1.12 a.u.（中位 {np.median(d[d<0]):.2f}）。
- **效应量**：匹配对秩二列相关 *r*<sub>rb</sub> = {r_rb:.3f}（95% bootstrap CI {rrb_ci[0]:.3f} 至 {rrb_ci[1]:.3f}），属中等偏大效应；CI 较宽（跨至接近 0），反映 4 个上升者（尤其 3 个大幅上升者）对秩分布的影响及 n = 24 的不确定性。
- **稳健位置偏移**：
  - Hodges-Lehmann 偏移 = **{hl:.2f} a.u.**（精确分布无关 95% CI **{hl_lo:.2f} 至 {hl_hi:.2f}**），即 post 相对 pre 的中位下降约 4.26 a.u.。
  - 差值中位数 = **{med:.2f} a.u.**（bootstrap 95% CI **{med_ci[0]:.2f} 至 {med_ci[1]:.2f}**）。
- **符号检验**（不要求对称性、对离群值完全稳健）：{n_pos}/{n} 为正，双侧 *p* = {sign.pvalue:.4f}。

### 2.2 敏感性分析与方法对比（图 2）

| 方法 | 估计量（a.u.） | 95% CI | p 值 | 说明 |
|---|---:|---|---:|---|
| 配对 *t* 检验 | 均值差 {mean_d:.2f} | {mean_ci[0]:.2f} 至 {mean_ci[1]:.2f} | {fmt_p(tt.pvalue)} | 受 3 个离群值强烈影响；Cohen's *d*<sub>z</sub> = {dz:.2f}（bootstrap 95% CI {dz_ci[0]:.2f} 至 {dz_ci[1]:.2f}） |
| 均值，符号翻转置换 | {mean_d:.2f} | — | {perm_mean_p:.3f} | 200,000 次符号翻转；与 *t* 一致 |
| 均值，剔除 3 个极端上升者（n = {len(ex)}） | {ex_mean:.2f} | {ex_ci[0]:.2f} 至 {ex_ci[1]:.2f} | {fmt_p(ex_t.pvalue)} | SD = {ex_sd:.2f}；*t*({len(ex)-1}) = {ex_t.statistic:.2f}；证明均值结果完全由 3 个离群值驱动 |
| 中位数差 | {med:.2f} | {med_ci[0]:.2f} 至 {med_ci[1]:.2f} | 置换 {perm_med_p:.3f} | 对离群值稳健 |
| Hodges-Lehmann 偏移（主分析） | {hl:.2f} | {hl_lo:.2f} 至 {hl_hi:.2f} | {wil.pvalue:.4f}（Wilcoxon） | 精确分布无关 CI |

**解读**：配对 *t* 检验与均值置换检验都不显著（*p* ≈ 0.85–0.88），但这是因为 3 个离群值把均值差从约 −4.6 拉至 +0.57，并把差值 SD 从 1.90（剔除后）放大至 14.16；*t* 的 95% CI（−5.41 至 6.55）几乎不能排除任何方向。中位数/HL/符号检验一致指向“多数个体小幅下降”，但效应存在明显个体异质性，3 个大幅上升者不应被简单当作数据错误删除。

---

## 3. 图

### 图 1　`figure1.png`

- **A（个体配对轨迹）**：每条线连接同一受试者的 pre 与 post；蓝线为下降者（n = {n_neg}），红线为上升者（n = {n_pos}，其中 3 个 |Δ| > 20 的个体加粗并标注）。**黑色圆点为组中位数，误差线为中位数到第 25/75 百分位的距离（即四分位距 IQR）**，黑色虚线连接两时点中位数。纵轴为测量值（a.u.）。
- **B（差值分布）**：post − pre 直方图（组距 4 a.u.，浅红柱为 > +20 的离群值）叠加个体散点；虚线为 0（无变化），实线为中位数（{med:.2f}），点线为均值（{mean_d:.2f}）。图中标注 Shapiro-Wilk *p*、偏度与离群值数量。
- **C（差值 Q-Q 图）**：差值对正态理论分位数作图；尾部 3 个点（S03、S10、S16）显著偏离参考线，对应偏度 {desc['diff']['skew']:.2f}、峰度 {desc['diff']['kurt']:.2f}，直观说明差值非正态。

### 图 2　`figure2.png`

不同方法的位置偏移估计及 95% CI 森林图（横轴：post − pre 差值，a.u.；虚线为 0）。蓝点表示 CI 完全位于 0 左侧（显著下降），橙点表示 CI 跨 0。可直观看到：均值类方法 CI 很宽且跨 0，而中位数/HL/Wilcoxon 类方法 CI 位于 0 左侧。

---

## 4. 结论与局限

### 4.1 结论

1. **主分析结论**：在 24 名受试者中，{n_neg} 名（{n_neg/n*100:.1f}%）post 低于 pre，post − pre 的 Hodges-Lehmann 中位偏移约 **−{abs(hl):.2f} a.u.**（95% CI {hl_lo:.2f} 至 {hl_hi:.2f}），Wilcoxon 符号秩检验 *p* = {wil.pvalue:.3f}，匹配对秩二列相关 *r*<sub>rb</sub> = {r_rb:.3f}。因此**多数受试者出现小幅下降**，不能认为“没有变化”；但效应量中等且置信区间较宽，需谨慎解读。
2. **均值 vs 中位数**：由于 S03、S10、S16 分别上升 +38.00、+30.00、+42.00 a.u.，整体均值差仅 {mean_d:.2f}（*p* = {tt.pvalue:.3f}，*d*<sub>z</sub> = {dz:.2f}）。**均值差不能代表典型个体的变化**；报告“平均无变化”会掩盖 83% 个体下降的事实。反之，也不应仅凭中位数显著就宣称“干预有效”：3 名大幅上升者可能是真实的应答异质性，而非测量误差。

### 4.2 局限

- **样本量小（n = 24）**：bootstrap CI 与秩二列相关 CI 均较宽； Wilcoxon 精确检验的效能有限，阴性均值结果不能当作等效性证据。
- **离群值的本质未知**：无法判断 S03、S10、S16 是真实高应答者、测量/录入错误还是混杂因素；主分析保留全部数据并用稳健方法，剔除后的敏感性分析仅用于说明均值结果的来源，**不应作为主要结论**。若确有数据质量依据，才可考虑剔除并说明理由。
- **对称性假设**：Wilcoxon 符号秩检验要求差值分布近似对称；本数据因离群值明显偏斜。因此同时报告了不要求对称的符号检验（*p* = {sign.pvalue:.4f}）与中位数差/HL 偏移，三者方向一致，但仍应以“中位下降”而非“均值下降”表述。
- **设计信息不足**：数据未说明测量指标、单位、干预内容、时间间隔、盲法与随机化，无法排除顺序效应、回归到均值（regression to the mean）、安慰剂/霍桑效应；前后测设计不能推断因果关系。
- **多重性**：本报告只做了一项主检验（Wilcoxon）及预先说明的多项敏感性对照，未进行多重比较校正；若把敏感性分析当确认性检验，需另行校正。
- **未考虑协变量/分层**：n 较小，无法检验离群者是否属于特定亚组（如基线严重度）；建议未来研究预注册主要终点，报告个体数据，并使用混合效应模型或稳健估计（如 M-estimator、bootstrap-t）在更大样本中验证。
"""

(OUTDIR / "report.md").write_text(report, encoding="utf-8")

# print key numbers for the console
print("Wilcoxon exact:", wil)
print("r_rb:", r_rb, "CI:", rrb_ci)
print("HL:", hl, "exact CI:", (hl_lo, hl_hi))
print("median:", med, "CI:", med_ci)
print("mean:", mean_d, "CI:", mean_ci, "t:", tt, "dz:", dz, dz_ci)
print("sign:", sign.pvalue, "n_pos:", n_pos, "n_neg:", n_neg)
print("perm mean p:", perm_mean_p, "perm median p:", perm_med_p)
print("excluded mean:", ex_mean, ex_ci, ex_t)
print("Grubbs:", G, Gcrit, Gp)
print("outliers:", out_list)
print("Files written to", OUTDIR)
