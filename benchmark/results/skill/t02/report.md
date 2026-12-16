# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t02_two_group_unequal_var\data.csv` · 生成时间：2026-12-16 18:22:13

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t02_two_group_unequal_var\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t02'
```

## 0. 结论速览

- **设计类型**：两组独立样本比较
- **主检验**：Welch's t-test → t(46.3) = -3.71, p < 0.001
- **效应量**：Hedges' g = -0.678（95% CI [-1.08, -0.335]）
- **统计结论**：α = 0.05 水平下，差异有统计学意义（拒绝 H0）。
- **首要提醒**：两组样本量不等（n = 10 vs 40），均值对极端值更敏感，已采用稳健检验路径时仍建议检查离群点。

## 1. 数据画像

- 样本量：50 行 × 2 列；重复行：0 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| group | categorical | 0 | 2 类；Drug:40, Control:10 |
| biomarker | numeric | 0 | n=50, mean±SD=22.3±5.09, median [IQR]=21 [18.7, 24.6], 范围 13.3–34.6, IQR离群点=2 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：2 个独立组（group: Control / Drug），结局变量 biomarker；双侧检验，α = 0.05
- 正态性（Shapiro-Wilk）：Control: W=0.946, p=0.620；Drug: W=0.971, p=0.398；→ 假定正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.001 → 方差不齐
- 两组独立 + 正态 + 方差不齐 → Welch t 检验；效应量 Hedges' g（用合并 SD 标准化）。
- 多重比较：单次主检验，无需校正。

### 前提检查
- 正态性（Control，Shapiro-Wilk）：W = 0.946, p = 0.620 → 近似正态
- 正态性（Drug，Shapiro-Wilk）：W = 0.971, p = 0.398 → 近似正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：统计量 = 11.5, p = 0.001 → 方差不齐/无法判定

## 3. 统计结果

| 组 / 变量 | n | mean ± SD | median [IQR] | IQR 离群点 |
|---|---:|---|---|---:|
| Control | 10 | 19.5 ± 0.974 | 19.6 [18.7, 20.3] | 0 |
| Drug | 40 | 22.9 ± 5.47 | 23.2 [18.8, 26.4] | 0 |

- **主检验**：Welch's t-test，t(46.3) = -3.71, p < 0.001（α = 0.05，双侧）
- **效应量**：Hedges' g = -0.678（95% CI [-1.08, -0.335]）
- **均值差**：-3.41（95% CI [-5.26, -1.56]，方向 = Control - Drug）
- **敏感性分析**：Mann-Whitney U (sensitivity) → 统计量 = 119，p = 0.051
- **多重比较**：none (single primary test)

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t02\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t02\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t02\figure1.svg`
- 图注：图 1. Control 与 Drug 的 biomarker 比较（点 = 单个样本；误差线 = 均值 ± 标准差；n = 10/40）。Welch's t-test：p < 0.001；Hedges' g = -0.678（95% CI [-1.08, -0.335]）。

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

使用 Python 3（SciPy）进行统计分析。连续变量以均值 ± 标准差（mean ± SD）表示。先以 Shapiro-Wilk 检验评估各组正态性，并以 Brown-Forsythe（中位数中心）Levene 检验评估方差齐性；两组间比较采用Welch's t-test。效应量以 Hedges' g 及 95% 置信区间报告。双侧检验，α = 0.05。

### 结果（中文）

在 biomarker 上，Control 组（mean ± SD = 19.5 ± 0.974，n = 10；median [IQR] = 19.6 [18.7, 20.3]）与 Drug 组（mean ± SD = 22.9 ± 5.47，n = 40；median [IQR] = 23.2 [18.8, 26.4]）相比，t(46.3) = -3.71, p < 0.001，Hedges' g = -0.678（95% CI [-1.08, -0.335]），均值差 = -3.41（95% CI [-5.26, -1.56]）；在 α = 0.05 水平下，差异有统计学意义（拒绝 H0）。敏感性分析（Mann-Whitney U (sensitivity)）：119，p = 0.051。

### Methods (English)

Statistical analyses were performed in Python 3 (SciPy). Continuous variables are presented as mean ± SD. Normality within each group was assessed with the Shapiro-Wilk test, and homogeneity of variance with the Brown-Forsythe (median-centred) Levene test. Groups were compared using Welch's t-test. Effect sizes are reported as Hedges' g with 95% confidence intervals. Tests were two-sided with α = 0.05.

### Results (English)

For biomarker, the Control group (mean ± SD = 19.5 ± 0.974, n = 10) was compared with the Drug group (mean ± SD = 22.9 ± 5.47, n = 40): t(46.3) = -3.71, p < 0.001; Hedges' g = -0.678 (95% CI [-1.08, -0.335]); mean difference = -3.41 (95% CI [-5.26, -1.56]). At α = 0.05, the difference was statistically significant. Sensitivity analysis (Mann-Whitney U (sensitivity)): statistic = 119, p = 0.051.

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

- 两组样本量不等（n = 10 vs 40），均值对极端值更敏感，已采用稳健检验路径时仍建议检查离群点。

## 7. 复现与溯源

- 结果文件：`results.json`（所有报告数字的唯一来源）
- 复现命令：

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t02_two_group_unequal_var\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t02'
```

- 数字溯源校验：34/34 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
