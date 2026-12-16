# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t12_multiple_outcomes\data.csv` · 生成时间：2026-12-16 18:22:56

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t12_multiple_outcomes\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t12' --group group --outcomes il6,tnf,crp,bmi,heart_rate
```

## 0. 结论速览

- **设计类型**：多结局变量比较
- **结局变量数**：5（跨结局 Holm 校正）
  - **il6**：Student's independent samples t-test，t(54) = -1.49, p = 0.141 → Holm 校正后 p = 0.424（无统计学意义）；Hedges' g = -0.393（95% CI [-0.904, 0.0931]）
  - **tnf**：Welch's t-test，t(45.8) = -5.45, p < 0.001 → Holm 校正后 p = 9.69e-06（有统计学意义）；Hedges' g = -1.44（95% CI [-2.17, -0.941]）
  - **crp**：Student's independent samples t-test，t(54) = -2.06, p = 0.044 → Holm 校正后 p = 0.177（无统计学意义）；Hedges' g = -0.543（95% CI [-1.1, -0.0378]）
  - **bmi**：Student's independent samples t-test，t(54) = 0.963, p = 0.340 → Holm 校正后 p = 0.68（无统计学意义）；Hedges' g = 0.254（95% CI [-0.282, 0.758]）
  - **heart_rate**：Student's independent samples t-test，t(54) = 0.552, p = 0.583 → Holm 校正后 p = 0.68（无统计学意义）；Hedges' g = 0.146（95% CI [-0.452, 0.655]）
- **首要提醒**：多结局分析须同时报告原始 p 与校正后 p；主结局应在分析前预先指定，避免事后挑选（p-hacking）。

## 1. 数据画像

- 样本量：56 行 × 6 列；重复行：0 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| group | categorical | 0 | 2 类；Control:28, Treatment:28 |
| il6 | numeric | 0 | n=56, mean±SD=7.91±2.23, median [IQR]=8.08 [6.26, 9.47], 范围 1.85–13.2, IQR离群点=0 |
| tnf | numeric | 0 | n=56, mean±SD=11.5±3.22, median [IQR]=10.9 [9.13, 13.6], 范围 5.79–18.9, IQR离群点=0 |
| crp | numeric | 0 | n=56, mean±SD=5.2±0.942, median [IQR]=5.25 [4.58, 5.75], 范围 3.06–7.34, IQR离群点=0 |
| bmi | numeric | 0 | n=56, mean±SD=21.8±1.89, median [IQR]=21.7 [20.3, 22.9], 范围 18.2–26.4, IQR离群点=0 |
| heart_rate | numeric | 0 | n=56, mean±SD=69.7±9.19, median [IQR]=69.1 [63, 76.1], 范围 41–91, IQR离群点=1 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：分组变量 group，5 个结局变量（il6, tnf, crp, bmi, heart_rate）。
- 对每个结局分别按独立组流程检验，再对跨结局的 p 值做 Holm 校正，避免多重比较导致的假阳性膨胀。

### 前提检查
- **il6** 正态性（Shapiro-Wilk）：Control: W=0.953, p=0.240；Treatment: W=0.985, p=0.951；方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.402
- **tnf** 正态性（Shapiro-Wilk）：Control: W=0.963, p=0.405；Treatment: W=0.96, p=0.356；方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.018
- **crp** 正态性（Shapiro-Wilk）：Control: W=0.971, p=0.614；Treatment: W=0.974, p=0.693；方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.562
- **bmi** 正态性（Shapiro-Wilk）：Control: W=0.927, p=0.051；Treatment: W=0.936, p=0.087；方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.784
- **heart_rate** 正态性（Shapiro-Wilk）：Control: W=0.928, p=0.056；Treatment: W=0.972, p=0.629；方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.127

## 3. 统计结果

| 结局 | 检验 | 统计量 | p（原始） | p（Holm 校正） | 效应量 | 校正后显著 |
|---|---|---|---:|---:|---|---|
| il6 | Student t | t(54) = -1.49, p = 0.141 | 0.141 | 0.424 | Hedges' g = -0.393 | 否 |
| tnf | Welch t | t(45.8) = -5.45, p < 0.001 | < 0.001 | < 0.001 | Hedges' g = -1.44 | 是 |
| crp | Student t | t(54) = -2.06, p = 0.044 | 0.044 | 0.177 | Hedges' g = -0.543 | 否 |
| bmi | Student t | t(54) = 0.963, p = 0.340 | 0.340 | 0.680 | Hedges' g = 0.254 | 否 |
| heart_rate | Student t | t(54) = 0.552, p = 0.583 | 0.583 | 0.680 | Hedges' g = 0.146 | 否 |

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t12\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t12\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t12\figure1.svg`
- 图注：图 1. il6: p = 0.141, p_adj = 0.424；tnf: p = 1.94e-06, p_adj = 9.69e-06；crp: p = 0.0444, p_adj = 0.177；bmi: p = 0.34, p_adj = 0.68；heart_rate: p = 0.583, p_adj = 0.68（点 = 单个样本；误差线 = 均值 ± 标准差；跨结局 p 值经 Holm 校正）。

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

使用 Python 3（SciPy）进行统计分析。共检验 5 个结局变量（il6, tnf, crp, bmi, heart_rate）；每个结局先按独立组流程选择适当检验（Student t / Welch t / Mann-Whitney U / ANOVA / Welch ANOVA / Kruskal-Wallis），并对跨结局的 p 值做 Holm 校正以控制多重比较；双侧检验，α = 0.05。

### 结果（中文）

il6：Student's independent samples t-test t(54) = -1.49, p = 0.141，校正后 p = 0.424，Hedges' g = -0.393（95% CI [-0.904, 0.0931]）；tnf：Welch's t-test t(45.8) = -5.45, p < 0.001，校正后 p = 9.69e-06，Hedges' g = -1.44（95% CI [-2.17, -0.941]）；crp：Student's independent samples t-test t(54) = -2.06, p = 0.044，校正后 p = 0.177，Hedges' g = -0.543（95% CI [-1.1, -0.0378]）；bmi：Student's independent samples t-test t(54) = 0.963, p = 0.340，校正后 p = 0.68，Hedges' g = 0.254（95% CI [-0.282, 0.758]）；heart_rate：Student's independent samples t-test t(54) = 0.552, p = 0.583，校正后 p = 0.68，Hedges' g = 0.146（95% CI [-0.452, 0.655]）。在 α = 0.05 水平下，Holm 校正后达到统计学意义的结局：tnf。

### Methods (English)

Statistical analyses were performed in Python 3 (SciPy). 5 outcome variables were tested (il6, tnf, crp, bmi, heart_rate). For each outcome, the appropriate independent-group test was chosen (Student t / Welch t / Mann-Whitney U / ANOVA / Welch ANOVA / Kruskal-Wallis); p-values were Holm-adjusted across outcomes to control multiplicity. Tests were two-sided with α = 0.05.

### Results (English)

il6: Student's independent samples t-test t(54) = -1.49, p = 0.141, adjusted p = 0.424, Hedges' g = -0.393 (95% CI [-0.904, 0.0931]); tnf: Welch's t-test t(45.8) = -5.45, p < 0.001, adjusted p = 9.69e-06, Hedges' g = -1.44 (95% CI [-2.17, -0.941]); crp: Student's independent samples t-test t(54) = -2.06, p = 0.044, adjusted p = 0.177, Hedges' g = -0.543 (95% CI [-1.1, -0.0378]); bmi: Student's independent samples t-test t(54) = 0.963, p = 0.340, adjusted p = 0.68, Hedges' g = 0.254 (95% CI [-0.282, 0.758]); heart_rate: Student's independent samples t-test t(54) = 0.552, p = 0.583, adjusted p = 0.68, Hedges' g = 0.146 (95% CI [-0.452, 0.655]). At α = 0.05, outcomes significant after Holm correction: tnf.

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

- 多结局分析须同时报告原始 p 与校正后 p；主结局应在分析前预先指定，避免事后挑选（p-hacking）。

## 7. 复现与溯源

- 结果文件：`results.json`（所有报告数字的唯一来源）
- 复现命令：

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t12_multiple_outcomes\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t12' --group group --outcomes il6,tnf,crp,bmi,heart_rate
```

- 数字溯源校验：62/62 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
