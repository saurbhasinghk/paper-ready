# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t05_paired_nonnormal\data.csv` · 生成时间：2026-12-16 18:22:26

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t05_paired_nonnormal\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t05'
```

## 0. 结论速览

- **设计类型**：配对样本比较
- **主检验**：Wilcoxon signed-rank test → W = 70, p = 0.021
- **效应量**：matched-pairs rank-biserial r = 0.533（95% CI [0.02, 0.993]）
- **统计结论**：α = 0.05 水平下，差异有统计学意义（拒绝 H0）。
- **首要提醒**：Wilcoxon 符号秩检验基于差值秩次，不等同于中位数检验；报告 Hodges-Lehmann 估计更稳健。

## 1. 数据画像

- 样本量：24 行 × 3 列；重复行：0 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| subject | categorical | 0 | 24 类；S01:1, S02:1, S03:1, S04:1, S05:1, S06:1 |
| pre | numeric | 0 | n=24, mean±SD=124±9.67, median [IQR]=124 [116, 129], 范围 109–145, IQR离群点=0 |
| post | numeric | 0 | n=24, mean±SD=124±14.9, median [IQR]=122 [114, 131], 范围 105–162, IQR离群点=2 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：配对设计（pre vs post，n = 24 对），分析差值（pre − post）；双侧检验，α = 0.05
- 差值正态性不满足或无法判定 → Wilcoxon 符号秩检验（配对非参数检验）
- 效应量：matched-pairs rank-biserial r（bootstrap 95% CI）。
- 多重比较：单次主检验，无需校正。

### 前提检查
- 差值正态性（Shapiro-Wilk）：W = 0.522, p = < 0.001 → 偏离正态/无法判定

## 3. 统计结果

| 组 / 变量 | n | mean ± SD | median [IQR] | IQR 离群点 |
|---|---:|---|---|---:|
| pre | 24 | 124 ± 9.67 | 124 [116, 129] | 0 |
| post | 24 | 124 ± 14.9 | 122 [114, 131] | 2 |
| difference | 24 | -0.567 ± 14.2 | 4.48 [3.2, 5.63] | 3 |

- **主检验**：Wilcoxon signed-rank test，W = 70, p = 0.021（α = 0.05，双侧）
- **效应量**：matched-pairs rank-biserial r = 0.533（95% CI [0.02, 0.993]）
- **均值差 / 95% CI**：-0.567（95% CI NA）
- **敏感性分析**：Paired t-test (sensitivity) → 统计量 = -0.196，p = 0.846

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t05\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t05\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t05\figure1.svg`
- 图注：图 1. pre 与 post 的配对比较（灰线连接同一受试者的两次测量；点 = 单个样本；误差线 = 均值 ± 标准差；n = 24 对）。Wilcoxon signed-rank test：p = 0.021；matched-pairs rank-biserial r = 0.533（95% CI [0.02, 0.993]）。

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

使用 Python 3（SciPy）进行统计分析。配对连续变量以中位数 [IQR] 与均值 ± 标准差描述。先对配对差值（pre − post）做 Shapiro-Wilk 正态性检验；因差值偏离正态，采用 Wilcoxon signed-rank test 检验，效应量为 matched-pairs rank-biserial r（bootstrap 95% CI），并报告 Hodges-Lehmann 中位差。双侧检验，α = 0.05。

### 结果（中文）

共纳入 n = 24 对配对观测：pre 为 mean ± SD = 124 ± 9.67，post 为 124 ± 14.9；差值（pre − post）为 -0.567 ± 14.2（95% CI NA 至 NA）。W = 70, p = 0.021，matched-pairs rank-biserial r = 0.533（95% CI [0.02, 0.993]）；在 α = 0.05 水平下，差异有统计学意义（拒绝 H0）。敏感性分析（Paired t-test (sensitivity)）：-0.196，p = 0.846。

### Methods (English)

Statistical analyses were performed in Python 3 (SciPy). Paired continuous variables are reported as median [IQR] and mean ± SD. The paired differences (pre − post) were tested for normality with the Shapiro-Wilk test; because the differences deviated from normality, Wilcoxon signed-rank test was used with matched-pairs rank-biserial r as the effect size (bootstrap 95% CI) and the Hodges-Lehmann estimate of the median difference. Tests were two-sided with α = 0.05.

### Results (English)

A total of 24 paired observations were analysed: pre mean ± SD = 124 ± 9.67, post mean ± SD = 124 ± 14.9; the difference (pre − post) was -0.567 ± 14.2 (95% CI NA to NA). W = 70, p = 0.021; matched-pairs rank-biserial r = 0.533 (95% CI [0.02, 0.993]); at α = 0.05, the difference was statistically significant. Sensitivity analysis (Paired t-test (sensitivity)): statistic = -0.196, p = 0.846.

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

- Wilcoxon 符号秩检验基于差值秩次，不等同于中位数检验；报告 Hodges-Lehmann 估计更稳健。

## 7. 复现与溯源

- 结果文件：`results.json`（所有报告数字的唯一来源）
- 复现命令：

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t05_paired_nonnormal\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t05'
```

- 数字溯源校验：22/22 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
