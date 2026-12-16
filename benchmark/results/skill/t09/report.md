# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t09_correlation_outlier\data.csv` · 生成时间：2026-12-16 18:22:43

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t09_correlation_outlier\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t09'
```

## 0. 结论速览

- **设计类型**：双变量相关分析
- **主检验**：Spearman rank correlation → ρ = 0.193, p = 0.298
- **效应量**：Spearman rho = 0.193（95% CI [-0.173, 0.512]）
- **统计结论**：α = 0.05 水平下，相关无统计学意义（不拒绝 H0；不等于证明两变量无关）。
- **首要提醒**：相关不等于因果：横断面相关分析无法排除混杂因素与反向因果；如需因果结论，应使用实验或准实验设计。

## 1. 数据画像

- 样本量：31 行 × 2 列；重复行：0 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| x | numeric | 0 | n=31, mean±SD=5.5±3.89, median [IQR]=4.94 [4.03, 6.21], 范围 2.24–25, IQR离群点=1 |
| y | numeric | 0 | n=31, mean±SD=3±6.33, median [IQR]=2.26 [0.2, 3.72], 范围 -2.15–35, IQR离群点=1 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：双连续变量相关分析（x vs y，n = 31），双侧检验，α = 0.05
- 正态性：至少一个变量偏离正态或无法判定 → Spearman 秩相关；附 Pearson 作为对照。
- 多重比较：单次主检验，无需校正。

### 前提检查
- x 正态性：W = 0.513, p = < 0.001 → 偏离正态/无法判定
- y 正态性：W = 0.494, p = < 0.001 → 偏离正态/无法判定

## 3. 统计结果

| 组 / 变量 | n | mean ± SD | median [IQR] | IQR 离群点 |
|---|---:|---|---|---:|
| x | 31 | 5.5 ± 3.89 | 4.94 [4.03, 6.21] | 1 |
| y | 31 | 3 ± 6.33 | 2.26 [0.2, 3.72] | 1 |

- **主检验**：Spearman rank correlation，ρ = 0.193, p = 0.298（α = 0.05，双侧）
- **效应量**：Spearman rho = 0.193（95% CI [-0.173, 0.512]）
- **敏感性分析**：Pearson r (sensitivity) → 统计量 = 0.89，p < 0.001

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t09\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t09\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t09\figure1.svg`
- 图注：图 1. x 与 y 的相关散点（n = 31；直线为最小二乘拟合）。Spearman rank correlation：rho = 0.193（95% CI [-0.173, 0.512]），p = 0.298。相关不等于因果。

### 图表自检

| 检查项 | 结果 | 说明 |
|---|---|---|
| 矢量输出 PDF/SVG | ✅ 通过 | figure1.pdf / figure1.svg |
| PNG 300 dpi | ✅ 通过 | figure1.png @300dpi |
| 字号 ≥ 7 pt | ✅ 通过 | 最小字号 7.5 pt |
| 色盲友好配色（Okabe-Ito） | ✅ 通过 | 使用 Okabe-Ito 调色板 |
| 展示个体数据点 | ✅ 通过 | 散点展示每个样本 |
| 误差线含义写明 | ➖ 不适用 | 该图形类型无误差线 |
| 标注样本量 n | ✅ 通过 | 坐标轴 / 图注含 n |
| 坐标轴含单位 | ⚠️ 提醒 | 未提供单位，请用 --unit 指定 |
| 无文字重叠 | ✅ 通过 | 未检出文字边界框重叠 |
| 去除顶部/右侧边框 | ✅ 通过 | top/right spines removed |

**自检合规率：89%**（通过 8 / 提醒 1 / 未通过 0 / 不适用 1）

## 5. 可直接写入论文的文字

### 方法（中文）

使用 Python 3（SciPy）进行双变量相关分析。连续变量以均值 ± 标准差与中位数 [IQR] 描述；先以 Shapiro-Wilk 检验评估两变量正态性，据此选择 Pearson 或 Spearman 相关，报告相关系数及其 95% 置信区间。双侧检验，α = 0.05。

### 结果（中文）

共纳入 n = 31 对完整观测。x 与 y 的 Spearman rank correlation 结果为 ρ = 0.193, p = 0.298，Spearman rho = 0.193（95% CI [-0.173, 0.512]）；在 α = 0.05 水平下，相关无统计学意义。相关不等于因果。敏感性分析（Pearson r (sensitivity)）：0.89，p < 0.001。

### Methods (English)

Bivariate correlation analysis was performed in Python 3 (SciPy). Continuous variables are summarised as mean ± SD and median [IQR]. Normality of both variables was assessed with the Shapiro-Wilk test; Pearson or Spearman correlation was chosen accordingly, with the correlation coefficient and its 95% CI reported. Tests were two-sided with α = 0.05.

### Results (English)

A total of 31 complete pairs were analysed. Spearman rank correlation between x and y: ρ = 0.193, p = 0.298; Spearman rho = 0.193 (95% CI [-0.173, 0.512]); at α = 0.05, the correlation was not statistically significant. Correlation does not imply causation. Sensitivity analysis (Pearson r (sensitivity)): statistic = 0.89, p < 0.001.

## 6. 审稿人视角自查

| 自查项 | 状态 | 说明 |
|---|---|---|
| 报告了效应量与置信区间 | ✅ | 效应量已附 95% CI |
| 报告了前提检查（正态性/方差齐性） | ✅ | 见第 2 节 |
| 多重比较已校正（如适用） | ✅ | 见第 3 节 |
| 报告了各组样本量 n | ✅ | 见第 1、3 节 |
| 未把“统计学显著”等同于“效应大/重要” | ✅ | 请结合效应量与实际意义解读 |
| 未从相关推断因果 | ✅ | 报告已标注“相关不等于因果” |
| 展示了个体数据点 | ✅ | 图中散点展示单个样本 |
| 明确误差线含义 | ✅ | 图注写明 均值 ± 标准差 |

### 局限与注意事项

- 相关不等于因果：横断面相关分析无法排除混杂因素与反向因果；如需因果结论，应使用实验或准实验设计。
- Pearson r (0.89) 与 Spearman rho (0.19) 相差较大，提示存在离群点或非线性关系，解释需谨慎。

## 7. 复现与溯源

- 结果文件：`results.json`（所有报告数字的唯一来源）
- 复现命令：

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t09_correlation_outlier\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t09'
```

- 数字溯源校验：14/14 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
