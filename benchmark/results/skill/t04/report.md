# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t04_paired_before_after\data.csv` · 生成时间：2026-12-16 18:22:22

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t04_paired_before_after\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t04'
```

## 0. 结论速览

- **设计类型**：配对样本比较
- **主检验**：Paired samples t-test → t(19) = 6.25, p < 0.001
- **效应量**：Cohen's d_z = 1.4（95% CI [0.781, 2.01]）
- **统计结论**：α = 0.05 水平下，差异有统计学意义（拒绝 H0）。

## 1. 数据画像

- 样本量：20 行 × 3 列；重复行：0 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| subject | categorical | 0 | 20 类；S01:1, S02:1, S03:1, S04:1, S05:1, S06:1 |
| pre | numeric | 0 | n=20, mean±SD=97.7±13.3, median [IQR]=95.7 [88.5, 110], 范围 76.2–116, IQR离群点=0 |
| post | numeric | 0 | n=20, mean±SD=90.5±14.8, median [IQR]=92 [76.3, 103], 范围 67.9–120, IQR离群点=0 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：配对设计（pre vs post，n = 20 对），分析差值（pre − post）；双侧检验，α = 0.05
- 差值正态性（Shapiro-Wilk）：W=0.976, p=0.868 → 差值近似正态
- 检验选择：配对设计 + 差值正态 → 配对 t 检验；效应量 Cohen's d_z。
- 多重比较：单次主检验，无需校正。

### 前提检查
- 差值正态性（Shapiro-Wilk）：W = 0.976, p = 0.868 → 近似正态

## 3. 统计结果

| 组 / 变量 | n | mean ± SD | median [IQR] | IQR 离群点 |
|---|---:|---|---|---:|
| pre | 20 | 97.7 ± 13.3 | 95.7 [88.5, 110] | 0 |
| post | 20 | 90.5 ± 14.8 | 92 [76.3, 103] | 0 |
| difference | 20 | 7.24 ± 5.19 | 8.19 [2.82, 10.1] | 0 |

- **主检验**：Paired samples t-test，t(19) = 6.25, p < 0.001（α = 0.05，双侧）
- **效应量**：Cohen's d_z = 1.4（95% CI [0.781, 2.01]）
- **均值差 / 95% CI**：7.24（95% CI [4.82, 9.67]）
- **敏感性分析**：Wilcoxon signed-rank (sensitivity) → 统计量 = 6，p < 0.001

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t04\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t04\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t04\figure1.svg`
- 图注：图 1. pre 与 post 的配对比较（灰线连接同一受试者的两次测量；点 = 单个样本；误差线 = 均值 ± 标准差；n = 20 对）。Paired samples t-test：p < 0.001；Cohen's d_z = 1.4（95% CI [0.781, 2.01]）。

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

使用 Python 3（SciPy）进行统计分析。配对连续变量以均值 ± 标准差（mean ± SD）描述。先对配对差值（pre − post）做 Shapiro-Wilk 正态性检验；差值近似正态，采用 Paired samples t-test，效应量为 Cohen's d_z 及 95% 置信区间。双侧检验，α = 0.05。

### 结果（中文）

共纳入 n = 20 对配对观测：pre 为 mean ± SD = 97.7 ± 13.3，post 为 90.5 ± 14.8；差值（pre − post）为 7.24 ± 5.19（95% CI 4.82 至 9.67）。t(19) = 6.25, p < 0.001，Cohen's d_z = 1.4（95% CI [0.781, 2.01]）；在 α = 0.05 水平下，差异有统计学意义（拒绝 H0）。敏感性分析（Wilcoxon signed-rank (sensitivity)）：6，p < 0.001。

### Methods (English)

Statistical analyses were performed in Python 3 (SciPy). Paired continuous variables are presented as mean ± SD. The paired differences (pre − post) were tested for normality with the Shapiro-Wilk test; with approximately normal differences, Paired samples t-test was used and the effect size is Cohen's d_z with a 95% CI. Tests were two-sided with α = 0.05.

### Results (English)

A total of 20 paired observations were analysed: pre mean ± SD = 97.7 ± 13.3, post mean ± SD = 90.5 ± 14.8; the difference (pre − post) was 7.24 ± 5.19 (95% CI 4.82 to 9.67). t(19) = 6.25, p < 0.001; Cohen's d_z = 1.4 (95% CI [0.781, 2.01]); at α = 0.05, the difference was statistically significant. Sensitivity analysis (Wilcoxon signed-rank (sensitivity)): statistic = 6, p < 0.001.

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
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t04_paired_before_after\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t04'
```

- 数字溯源校验：26/26 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
