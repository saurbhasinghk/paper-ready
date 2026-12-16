# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t03_two_group_skewed_outliers\data.csv` · 生成时间：2026-12-16 18:22:18

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t03_two_group_skewed_outliers\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t03'
```

## 0. 结论速览

- **设计类型**：两组独立样本比较
- **主检验**：Mann-Whitney U test → U = 372, p = 0.252
- **效应量**：rank-biserial correlation r = -0.173（95% CI [-0.445, 0.116]）
- **统计结论**：α = 0.05 水平下，差异无统计学意义（不拒绝 H0；不等于证明两组完全相同）。
- **首要提醒**：Mann-Whitney U 检验的是两组分布/随机优势（P(X>Y)），不只是中位数差异；报告时应说明这一含义。

## 1. 数据画像

- 样本量：60 行 × 2 列；重复行：0 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| group | categorical | 0 | 2 类；Control:30, Stress:30 |
| cortisol | numeric | 0 | n=60, mean±SD=7.87±9.7, median [IQR]=4.58 [3.12, 7.09], 范围 1.51–55.9, IQR离群点=9 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：2 个独立组（group: Control / Stress），结局变量 cortisol；双侧检验，α = 0.05
- 正态性（Shapiro-Wilk）：Control: W=0.784, p=0.000；Stress: W=0.682, p=0.000；→ 至少一组偏离正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.023 → 方差不齐
- 检验选择：至少一组偏离正态 → Mann-Whitney U 检验（秩和检验）；效应量 rank-biserial r。
- 多重比较：单次主检验，无需校正。

### 前提检查
- 正态性（Control，Shapiro-Wilk）：W = 0.784, p = < 0.001 → 偏离正态/无法判定
- 正态性（Stress，Shapiro-Wilk）：W = 0.682, p = < 0.001 → 偏离正态/无法判定
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：统计量 = 5.43, p = 0.023 → 方差不齐/无法判定

## 3. 统计结果

| 组 / 变量 | n | mean ± SD | median [IQR] | IQR 离群点 |
|---|---:|---|---|---:|
| Control | 30 | 5.14 ± 3.46 | 4.57 [3.1, 5.77] | 3 |
| Stress | 30 | 10.6 ± 12.8 | 4.6 [3.41, 12.2] | 3 |

- **主检验**：Mann-Whitney U test，U = 372, p = 0.252（α = 0.05，双侧）
- **效应量**：rank-biserial correlation r = -0.173（95% CI [-0.445, 0.116]）
- **均值差**：-5.44（95% CI [-10.4, -0.513]，方向 = Control - Stress）
- **敏感性分析**：Welch's t-test (sensitivity) → 统计量 = -2.25，p = 0.031
- **多重比较**：none (single primary test)

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t03\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t03\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t03\figure1.svg`
- 图注：图 1. Control 与 Stress 的 cortisol 比较（点 = 单个样本；误差线 = 均值 ± 标准差；n = 30/30）。Mann-Whitney U test：p = 0.252；rank-biserial correlation r = -0.173（95% CI [-0.445, 0.116]）。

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
| 坐标轴含单位 | ⚠️ 提醒 | 未提供单位，请用 --unit 指定 |
| 无文字重叠 | ✅ 通过 | 未检出文字边界框重叠 |
| 去除顶部/右侧边框 | ✅ 通过 | top/right spines removed |

**自检合规率：90%**（通过 9 / 提醒 1 / 未通过 0 / 不适用 0）

## 5. 可直接写入论文的文字

### 方法（中文）

使用 Python 3（SciPy）进行统计分析。连续变量以中位数 [四分位距]（median [IQR]）及均值 ± 标准差共同描述。先以 Shapiro-Wilk 检验评估正态性、Brown-Forsythe Levene 检验评估方差齐性；由于至少一组偏离正态，两组间比较采用Mann-Whitney U test（非参数检验），并以 rank-biserial r 作为效应量（bootstrap 95% CI）。双侧检验，α = 0.05。

### 结果（中文）

在 cortisol 上，Control 组（mean ± SD = 5.14 ± 3.46，n = 30；median [IQR] = 4.57 [3.1, 5.77]）与 Stress 组（mean ± SD = 10.6 ± 12.8，n = 30；median [IQR] = 4.6 [3.41, 12.2]）相比，U = 372, p = 0.252，rank-biserial correlation r = -0.173（95% CI [-0.445, 0.116]），均值差 = -5.44（95% CI [-10.4, -0.513]）；在 α = 0.05 水平下，差异无统计学意义（不拒绝 H0；不等于证明两组完全相同）。敏感性分析（Welch's t-test (sensitivity)）：-2.25，p = 0.031。

### Methods (English)

Statistical analyses were performed in Python 3 (SciPy). Continuous variables are reported as median [IQR] and mean ± SD. Normality was assessed with the Shapiro-Wilk test and homogeneity of variance with the Brown-Forsythe Levene test. Because at least one group deviated from normality, groups were compared using Mann-Whitney U test (a non-parametric test); the effect size is the rank-biserial correlation with a bootstrap 95% CI. Tests were two-sided with α = 0.05.

### Results (English)

For cortisol, the Control group (mean ± SD = 5.14 ± 3.46, n = 30) was compared with the Stress group (mean ± SD = 10.6 ± 12.8, n = 30): U = 372, p = 0.252; rank-biserial correlation r = -0.173 (95% CI [-0.445, 0.116]); mean difference = -5.44 (95% CI [-10.4, -0.513]). At α = 0.05, the difference was not statistically significant (this does not prove the groups are identical). Sensitivity analysis (Welch's t-test (sensitivity)): statistic = -2.25, p = 0.031.

## 6. 审稿人视角自查

| 自查项 | 状态 | 说明 |
|---|---|---|
| 报告了效应量与置信区间 | ✅ | 效应量已附 95% CI |
| 报告了前提检查（正态性/方差齐性） | ✅ | 见第 2 节 |
| 多重比较已校正（如适用） | ✅ | 见第 3 节 |
| 报告了各组样本量 n | ✅ | 见第 1、3 节 |
| 未把“统计学显著”等同于“效应大/重要” | ✅ | 请结合效应量与实际意义解读 |
| 展示了个体数据点 | ✅ | 图中散点展示单个样本 |
| 明确误差线含义 | ✅ | 图注写明 均值 ± 标准差 |

### 局限与注意事项

- Mann-Whitney U 检验的是两组分布/随机优势（P(X>Y)），不只是中位数差异；报告时应说明这一含义。
- IQR 规则检出离群点（Control: 3 个；Stress: 3 个）；请确认是否为录入错误，勿无故删除。

## 7. 复现与溯源

- 结果文件：`results.json`（所有报告数字的唯一来源）
- 复现命令：

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t03_two_group_skewed_outliers\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t03'
```

- 数字溯源校验：34/34 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
