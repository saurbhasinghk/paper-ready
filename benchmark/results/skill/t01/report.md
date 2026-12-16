# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t01_two_group_normal_equal\data.csv` · 生成时间：2026-12-16 18:22:09

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t01_two_group_normal_equal\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t01' --unit '分'
```

## 0. 结论速览

- **设计类型**：两组独立样本比较
- **主检验**：Student's independent samples t-test → t(58) = -2.24, p = 0.029
- **效应量**：Hedges' g = -0.57（95% CI [-1.05, -0.107]）
- **统计结论**：α = 0.05 水平下，差异有统计学意义（拒绝 H0）。

## 1. 数据画像

- 样本量：60 行 × 2 列；重复行：0 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| treatment | categorical | 0 | 2 类；Control:30, Treated:30 |
| score | numeric | 0 | n=60, mean±SD=54.4±11.6, median [IQR]=54.2 [47.4, 60.4], 范围 25.5–87.8, IQR离群点=4 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：2 个独立组（treatment: Control / Treated），结局变量 score；双侧检验，α = 0.05
- 正态性（Shapiro-Wilk）：Control: W=0.980, p=0.830；Treated: W=0.938, p=0.080；→ 假定正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.330 → 方差齐
- 检验选择：两组独立 + 正态 + 方差齐 → Student t 检验；效应量 Hedges' g。
- 多重比较：单次主检验，无需校正。

### 前提检查
- 正态性（Control，Shapiro-Wilk）：W = 0.98, p = 0.830 → 近似正态
- 正态性（Treated，Shapiro-Wilk）：W = 0.938, p = 0.080 → 近似正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：统计量 = 0.964, p = 0.330 → 方差齐

## 3. 统计结果

| 组 / 变量 | n | mean ± SD | median [IQR] | IQR 离群点 |
|---|---:|---|---|---:|
| Control | 30 | 51.2 ± 12.2 | 51.8 [42.3, 59.3] | 0 |
| Treated | 30 | 57.6 ± 10.1 | 55 [51.6, 66.4] | 0 |

- **主检验**：Student's independent samples t-test，t(58) = -2.24, p = 0.029（α = 0.05，双侧）
- **效应量**：Hedges' g = -0.57（95% CI [-1.05, -0.107]）
- **均值差**：-6.49（95% CI [-12.3, -0.684]，方向 = Control - Treated）
- **敏感性分析**：Welch's t-test (sensitivity) → 统计量 = -2.24，p = 0.029
- **多重比较**：none (single primary test)

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t01\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t01\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t01\figure1.svg`
- 图注：图 1. Control 与 Treated 的 score 比较（点 = 单个样本；误差线 = 均值 ± 标准差；n = 30/30）。Student's independent samples t-test：p = 0.029；Hedges' g = -0.57（95% CI [-1.05, -0.107]）。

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

在 score 上，Control 组（mean ± SD = 51.2 ± 12.2，n = 30；median [IQR] = 51.8 [42.3, 59.3]）与 Treated 组（mean ± SD = 57.6 ± 10.1，n = 30；median [IQR] = 55 [51.6, 66.4]）相比，t(58) = -2.24, p = 0.029，Hedges' g = -0.57（95% CI [-1.05, -0.107]），均值差 = -6.49（95% CI [-12.3, -0.684]）；在 α = 0.05 水平下，差异有统计学意义（拒绝 H0）。敏感性分析（Welch's t-test (sensitivity)）：-2.24，p = 0.029。

### Methods (English)

Statistical analyses were performed in Python 3 (SciPy). Continuous variables are presented as mean ± SD. Normality within each group was assessed with the Shapiro-Wilk test, and homogeneity of variance with the Brown-Forsythe (median-centred) Levene test. Groups were compared using Student's independent samples t-test. Effect sizes are reported as Hedges' g with 95% confidence intervals. Tests were two-sided with α = 0.05.

### Results (English)

For score, the Control group (mean ± SD = 51.2 ± 12.2, n = 30) was compared with the Treated group (mean ± SD = 57.6 ± 10.1, n = 30): t(58) = -2.24, p = 0.029; Hedges' g = -0.57 (95% CI [-1.05, -0.107]); mean difference = -6.49 (95% CI [-12.3, -0.684]). At α = 0.05, the difference was statistically significant. Sensitivity analysis (Welch's t-test (sensitivity)): statistic = -2.24, p = 0.029.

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

- 无额外提醒。

## 7. 复现与溯源

- 结果文件：`results.json`（所有报告数字的唯一来源）
- 复现命令：

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t01_two_group_normal_equal\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t01' --unit '分'
```

- 数字溯源校验：35/35 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
