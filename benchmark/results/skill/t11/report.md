# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t11_small_n\data.csv` · 生成时间：2026-12-16 18:22:51

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t11_small_n\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t11' --unit '分'
```

## 0. 结论速览

- **设计类型**：两组独立样本比较
- **主检验**：Student's independent samples t-test → t(4) = -4.19, p = 0.014
- **效应量**：Hedges' g = -2.73（95% CI [-8.43, -2.05]）
- **统计结论**：α = 0.05 水平下，差异有统计学意义（拒绝 H0）。
- **首要提醒**：每组样本量偏小（n = 3/3），正态性检验功效低、效应量 CI 不稳定；结论需谨慎并可考虑精确检验/更大样本。

## 1. 数据画像

- 样本量：6 行 × 2 列；重复行：0 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| group | categorical | 0 | 2 类；Control:3, Drug:3 |
| score | numeric | 0 | n=6, mean±SD=13.2±2.57, median [IQR]=13.2 [11.3, 14.9], 范围 10.1–16.8, IQR离群点=0 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：2 个独立组（group: Control / Drug），结局变量 score；双侧检验，α = 0.05
- 正态性（Shapiro-Wilk）：Control: W=0.989, p=0.800；Drug: W=0.989, p=0.797；→ 假定正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.798 → 方差齐
- 检验选择：两组独立 + 正态 + 方差齐 → Student t 检验；效应量 Hedges' g。
- 多重比较：单次主检验，无需校正。

### 前提检查
- 正态性（Control，Shapiro-Wilk）：W = 0.989, p = 0.800 → 近似正态
- 正态性（Drug，Shapiro-Wilk）：W = 0.989, p = 0.797 → 近似正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：统计量 = 0.0749, p = 0.798 → 方差齐

## 3. 统计结果

| 组 / 变量 | n | mean ± SD | median [IQR] | IQR 离群点 |
|---|---:|---|---|---:|
| Control | 3 | 11.1 ± 1.11 | 11 [10.6, 11.7] | 0 |
| Drug | 3 | 15.4 ± 1.36 | 15.2 [14.6, 16] | 0 |

- **主检验**：Student's independent samples t-test，t(4) = -4.19, p = 0.014（α = 0.05，双侧）
- **效应量**：Hedges' g = -2.73（95% CI [-8.43, -2.05]）
- **均值差**：-4.23（95% CI [-7.04, -1.43]，方向 = Control - Drug）
- **敏感性分析**：Welch's t-test (sensitivity) → 统计量 = -4.19，p = 0.015
- **多重比较**：none (single primary test)

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t11\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t11\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t11\figure1.svg`
- 图注：图 1. Control 与 Drug 的 score 比较（点 = 单个样本；误差线 = 均值 ± 标准差；n = 3/3）。Student's independent samples t-test：p = 0.014；Hedges' g = -2.73（95% CI [-8.43, -2.05]）。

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

使用 Python 3（SciPy）进行统计分析。连续变量以均值 ± 标准差（mean ± SD）表示。先以 Shapiro-Wilk 检验评估各组正态性，并以 Brown-Forsythe（中位数中心）Levene 检验评估方差齐性；两组间比较采用Student's independent samples t-test。效应量以 Hedges' g 及 95% 置信区间报告。双侧检验，α = 0.05。

### 结果（中文）

在 score 上，Control 组（mean ± SD = 11.1 ± 1.11，n = 3；median [IQR] = 11 [10.6, 11.7]）与 Drug 组（mean ± SD = 15.4 ± 1.36，n = 3；median [IQR] = 15.2 [14.6, 16]）相比，t(4) = -4.19, p = 0.014，Hedges' g = -2.73（95% CI [-8.43, -2.05]），均值差 = -4.23（95% CI [-7.04, -1.43]）；在 α = 0.05 水平下，差异有统计学意义（拒绝 H0）。敏感性分析（Welch's t-test (sensitivity)）：-4.19，p = 0.015。

### Methods (English)

Statistical analyses were performed in Python 3 (SciPy). Continuous variables are presented as mean ± SD. Normality within each group was assessed with the Shapiro-Wilk test, and homogeneity of variance with the Brown-Forsythe (median-centred) Levene test. Groups were compared using Student's independent samples t-test. Effect sizes are reported as Hedges' g with 95% confidence intervals. Tests were two-sided with α = 0.05.

### Results (English)

For score, the Control group (mean ± SD = 11.1 ± 1.11, n = 3) was compared with the Drug group (mean ± SD = 15.4 ± 1.36, n = 3): t(4) = -4.19, p = 0.014; Hedges' g = -2.73 (95% CI [-8.43, -2.05]); mean difference = -4.23 (95% CI [-7.04, -1.43]). At α = 0.05, the difference was statistically significant. Sensitivity analysis (Welch's t-test (sensitivity)): statistic = -4.19, p = 0.015.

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

- 每组样本量偏小（n = 3/3），正态性检验功效低、效应量 CI 不稳定；结论需谨慎并可考虑精确检验/更大样本。

## 7. 复现与溯源

- 结果文件：`results.json`（所有报告数字的唯一来源）
- 复现命令：

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t11_small_n\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t11' --unit '分'
```

- 数字溯源校验：34/34 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
