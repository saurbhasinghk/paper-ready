# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t07_three_group_unequal_var\data.csv` · 生成时间：2026-12-16 18:22:35

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t07_three_group_unequal_var\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t07' --unit ms
```

## 0. 结论速览

- **设计类型**：多组独立样本比较
- **主检验**：Welch's ANOVA → F(2, 23.2) = 17.5, p < 0.001
- **效应量**：eta squared (η²) = 0.134（95% CI NA）
- **统计结论**：α = 0.05 水平下，差异有统计学意义（拒绝 H0）。

## 1. 数据画像

- 样本量：52 行 × 2 列；重复行：0 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| group | categorical | 0 | 3 类；C:30, B:12, A:10 |
| response | numeric | 0 | n=52, mean±SD=56.8±9.01, median [IQR]=53.8 [49.2, 63.2], 范围 43.6–78.4, IQR离群点=0 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：3 个独立组（group: A / B / C），结局变量 response；双侧检验，α = 0.05
- 正态性（Shapiro-Wilk）：A: W=0.982, p=0.977；B: W=0.874, p=0.073；C: W=0.936, p=0.073；→ 假定正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.000 → 方差不齐
- 检验选择：k≥3 独立组 + 正态 + 方差不齐 → Welch ANOVA；事后两两比较用 Welch t + Holm 校正（Games-Howell 思路）。

### 前提检查
- 正态性（A，Shapiro-Wilk）：W = 0.982, p = 0.977 → 近似正态
- 正态性（B，Shapiro-Wilk）：W = 0.874, p = 0.073 → 近似正态
- 正态性（C，Shapiro-Wilk）：W = 0.936, p = 0.073 → 近似正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：统计量 = 10.2, p = < 0.001 → 方差不齐/无法判定

## 3. 统计结果

| 组 / 变量 | n | mean ± SD | median [IQR] | IQR 离群点 |
|---|---:|---|---|---:|
| A | 10 | 50.2 ± 1.36 | 50.2 [49.3, 50.9] | 0 |
| B | 12 | 59.2 ± 6.62 | 62.1 [54.5, 63.7] | 0 |
| C | 30 | 58 ± 10.3 | 57.3 [49.1, 64.5] | 0 |

- **总体检验**：Welch's ANOVA，F(2, 23.2) = 17.5, p < 0.001（α = 0.05，双侧）
- **效应量**：eta squared (η²) = 0.134（95% CI NA）；ω² = 0.0966
- **多重比较校正**：Holm (FWER) on pairwise Welch t-tests，比较次数 = 3

### 事后两两比较

| 比较 | 均值差 / 秩差 | 统计量 | p（原始） | p（校正） | 校正方法 | 显著 |
|---|---|---:|---:|---:|---|---|
| A vs B | -9.08 | -4.63 | < 0.001 | 0.001 | Holm | 是 |
| A vs C | -7.82 | -4.05 | < 0.001 | < 0.001 | Holm | 是 |
| B vs C | 1.26 | 0.468 | 0.643 | 0.643 | Holm | 否 |

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t07\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t07\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t07\figure1.svg`
- 图注：图 1. 3 组 response 比较（点 = 单个样本；误差线 = 均值 ± 标准差；各组 n 见图）。Welch's ANOVA：p < 0.001；eta squared (η²) = 0.134；事后显著比较：A vs B (p_adj = 0.00113)；A vs C (p_adj = 9.32e-04)。

### 图表自检

| 检查项 | 结果 | 说明 |
|---|---|---|
| 矢量输出 PDF/SVG | ✅ 通过 | figure1.pdf / figure1.svg |
| PNG 300 dpi | ✅ 通过 | figure1.png @300dpi |
| 字号 ≥ 7 pt | ✅ 通过 | 最小字号 7.5 pt |
| 色盲友好配色（Okabe-Ito） | ✅ 通过 | 使用 Okabe-Ito 调色板 |
| 展示个体数据点 | ✅ 通过 | 散点展示每个样本 |
| 误差线含义写明 | ✅ 通过 | 图注写明误差线 = 均值 ± SD 或中位数 [IQR] |
| 标注样本量 n | ✅ 通过 | 坐标轴 / 图注含 n |
| 坐标轴含单位 | ✅ 通过 | 已提供单位 |
| 无文字重叠 | ✅ 通过 | 未检出文字边界框重叠 |
| 去除顶部/右侧边框 | ✅ 通过 | top/right spines removed |

**自检合规率：100%**（通过 10 / 提醒 0 / 未通过 0 / 不适用 0）

## 5. 可直接写入论文的文字

### 方法（中文）

使用 Python 3（SciPy）进行统计分析。连续变量以均值 ± 标准差（mean ± SD）表示。先以 Shapiro-Wilk 检验评估各组正态性，Brown-Forsythe Levene 检验评估方差齐性；因方差不齐，多组总体比较采用 Welch's ANOVA，效应量为 eta squared (η²)；事后两两比较采用 Welch t 检验并以 Holm 法校正（Games-Howell 思路）。双侧检验，α = 0.05。

### 结果（中文）

response 的描述统计为：A（mean ± SD = 50.2 ± 1.36，n = 10）；B（mean ± SD = 59.2 ± 6.62，n = 12）；C（mean ± SD = 58 ± 10.3，n = 30）。总体比较（Welch's ANOVA）：F(2, 23.2) = 17.5, p < 0.001，eta squared (η²) = 0.134（95% CI NA）；在 α = 0.05 水平下，差异有统计学意义（拒绝 H0）。事后两两比较（Holm (FWER) on pairwise Welch t-tests）显示：A vs B（p_adj = 0.00113）；A vs C（p_adj = 9.32e-04） 差异有统计学意义，其余比较无统计学意义。

### Methods (English)

Statistical analyses were performed in Python 3 (SciPy). Continuous variables are presented as mean ± SD. Normality was assessed with the Shapiro-Wilk test and homogeneity of variance with the Brown-Forsythe Levene test. Because variances differed, the omnibus comparison used Welch's ANOVA with eta squared (η²) as the effect size; pairwise post-hoc comparisons used Welch t-tests with Holm correction (Games-Howell approach). Tests were two-sided with α = 0.05.

### Results (English)

Descriptive statistics for response: A (mean ± SD = 50.2 ± 1.36, n = 10); B (mean ± SD = 59.2 ± 6.62, n = 12); C (mean ± SD = 58 ± 10.3, n = 30). Omnibus test (Welch's ANOVA): F(2, 23.2) = 17.5, p < 0.001, eta squared (η²) = 0.134 (95% CI NA); at α = 0.05, the difference was statistically significant. Post-hoc pairwise comparisons (Holm (FWER) on pairwise Welch t-tests) showed significant differences for: A vs B (p_adj = 0.00113); A vs C (p_adj = 9.32e-04); other comparisons were not significant.

## 6. 审稿人视角自查

| 自查项 | 状态 | 说明 |
|---|---|---|
| 报告了效应量与置信区间 | ⚠️ | 部分非参数效应量仅有 bootstrap CI 或暂缺 CI，解释时需谨慎 |
| 报告了前提检查（正态性/方差齐性） | ✅ | 见第 2 节 |
| 多重比较已校正（如适用） | ✅ | 见第 3 节 |
| 报告了各组样本量 n | ✅ | 见第 1、3 节 |
| 未把“统计学显著”等同于“效应大/重要” | ✅ | 请结合效应量与实际意义解读 |
| 展示了个体数据点 | ✅ | 图中散点展示单个样本 |
| 明确误差线含义 | ✅ | 图注写明 均值 ± 标准差 |

### 局限与注意事项

- 无额外提醒。

## 7. 复现与溯源

- 结果文件：`results.json`（所有报告数字的唯一来源）
- 复现命令：

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t07_three_group_unequal_var\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t07' --unit ms
```

- 数字溯源校验：22/22 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
