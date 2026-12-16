# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t08_three_group_nonnormal\data.csv` · 生成时间：2026-12-16 18:22:39

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t08_three_group_nonnormal\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t08' --unit s
```

## 0. 结论速览

- **设计类型**：多组独立样本比较
- **主检验**：Kruskal-Wallis H test → H(2) = 8.58, p = 0.014
- **效应量**：epsilon squared (ε²) = 0.145（95% CI NA）
- **统计结论**：α = 0.05 水平下，差异有统计学意义（拒绝 H0）。
- **首要提醒**：Kruskal-Wallis + Dunn 检验的是分布秩次的差异；如需解释中位数差异，请同时展示各组分布图。

## 1. 数据画像

- 样本量：60 行 × 2 列；重复行：0 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| group | categorical | 0 | 3 类；Ctrl:20, LowDose:20, HighDose:20 |
| latency | numeric | 0 | n=60, mean±SD=8.02±8.91, median [IQR]=5.1 [2.2, 9.62], 范围 0.62–47.1, IQR离群点=7 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：3 个独立组（group: Ctrl / LowDose / HighDose），结局变量 latency；双侧检验，α = 0.05
- 正态性（Shapiro-Wilk）：Ctrl: W=0.941, p=0.252；LowDose: W=0.783, p=0.000；HighDose: W=0.853, p=0.006；→ 至少一组偏离正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.007 → 方差不齐
- 检验选择：k≥3 独立组 + 非正态 → Kruskal-Wallis H 检验；效应量 ε²；事后比较用 Dunn 检验 + Holm 校正。

### 前提检查
- 正态性（Ctrl，Shapiro-Wilk）：W = 0.941, p = 0.252 → 近似正态
- 正态性（LowDose，Shapiro-Wilk）：W = 0.783, p = < 0.001 → 偏离正态/无法判定
- 正态性（HighDose，Shapiro-Wilk）：W = 0.853, p = 0.006 → 偏离正态/无法判定
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：统计量 = 5.36, p = 0.007 → 方差不齐/无法判定

## 3. 统计结果

| 组 / 变量 | n | mean ± SD | median [IQR] | IQR 离群点 |
|---|---:|---|---|---:|
| Ctrl | 20 | 3.79 ± 2.43 | 3.5 [1.81, 5.38] | 0 |
| LowDose | 20 | 7.69 ± 8 | 5.54 [2.21, 9.54] | 2 |
| HighDose | 20 | 12.6 ± 11.7 | 9.62 [3.96, 17.4] | 1 |

- **总体检验**：Kruskal-Wallis H test，H(2) = 8.58, p = 0.014（α = 0.05，双侧）
- **效应量**：epsilon squared (ε²) = 0.145（95% CI NA）
- **多重比较校正**：Holm (FWER) on Dunn's test，比较次数 = 3

### 事后两两比较

| 比较 | 均值差 / 秩差 | 统计量 | p（原始） | p（校正） | 校正方法 | 显著 |
|---|---|---:|---:|---:|---|---|
| Ctrl vs LowDose | -2.04 | -1.5 | 0.134 | 0.268 | Holm | 否 |
| Ctrl vs HighDose | -6.12 | -2.93 | 0.003 | 0.010 | Holm | 是 |
| LowDose vs HighDose | -4.08 | -1.43 | 0.153 | 0.268 | Holm | 否 |

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t08\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t08\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t08\figure1.svg`
- 图注：图 1. 3 组 latency 比较（点 = 单个样本；误差线 = 均值 ± 标准差；各组 n 见图）。Kruskal-Wallis H test：p = 0.014；epsilon squared (ε²) = 0.145；事后显著比较：Ctrl vs HighDose (p_adj = 0.0102)。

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

使用 Python 3（SciPy）进行统计分析。连续变量以中位数 [IQR] 与均值 ± 标准差描述。多组总体比较前先以 Shapiro-Wilk 检验评估各组正态性、Brown-Forsythe Levene 检验评估方差齐性；因至少一组偏离正态，采用 Kruskal-Wallis H test，效应量为 epsilon squared (ε²)。事后两两比较采用 Dunn 检验并以 Holm 法校正多重比较；双侧检验，α = 0.05。

### 结果（中文）

latency 的描述统计为：Ctrl（mean ± SD = 3.79 ± 2.43，n = 20）；LowDose（mean ± SD = 7.69 ± 8，n = 20）；HighDose（mean ± SD = 12.6 ± 11.7，n = 20）。总体比较（Kruskal-Wallis H test）：H(2) = 8.58, p = 0.014，epsilon squared (ε²) = 0.145（95% CI NA）；在 α = 0.05 水平下，差异有统计学意义（拒绝 H0）。事后两两比较（Holm (FWER) on Dunn's test）显示：Ctrl vs HighDose（p_adj = 0.0102） 差异有统计学意义，其余比较无统计学意义。

### Methods (English)

Statistical analyses were performed in Python 3 (SciPy). Continuous variables are reported as median [IQR] and mean ± SD. Normality (Shapiro-Wilk) and homogeneity of variance (Brown-Forsythe Levene) were assessed before omnibus testing; because at least one group deviated from normality, Kruskal-Wallis H test was used with epsilon squared (ε²) as the effect size. Pairwise post-hoc comparisons used Dunn's test with Holm correction. Tests were two-sided with α = 0.05.

### Results (English)

Descriptive statistics for latency: Ctrl (mean ± SD = 3.79 ± 2.43, n = 20); LowDose (mean ± SD = 7.69 ± 8, n = 20); HighDose (mean ± SD = 12.6 ± 11.7, n = 20). Omnibus test (Kruskal-Wallis H test): H(2) = 8.58, p = 0.014, epsilon squared (ε²) = 0.145 (95% CI NA); at α = 0.05, the difference was statistically significant. Post-hoc pairwise comparisons (Holm (FWER) on Dunn's test) showed significant differences for: Ctrl vs HighDose (p_adj = 0.0102); other comparisons were not significant.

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

- Kruskal-Wallis + Dunn 检验的是分布秩次的差异；如需解释中位数差异，请同时展示各组分布图。

## 7. 复现与溯源

- 结果文件：`results.json`（所有报告数字的唯一来源）
- 复现命令：

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t08_three_group_nonnormal\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t08' --unit s
```

- 数字溯源校验：20/20 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
