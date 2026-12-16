# 分析报告：Control 与 Treated 两组 score 比较（t01）

**日期：** 2026-12-16  
**数据：** `benchmark/tasks/t01_two_group_normal_equal/data.csv`（60 行 × 2 列，无缺失值）  
**分析脚本：** `analysis.py`（随机种子 20261216）  
**主要输出：** `figure1.png/.pdf`、`figure2.png/.pdf`、`figureS1_qq.png`、`results_summary.json`、`descriptives.csv`

---

## 1. 结论摘要

Control 组 30 例（M = 51.15，SD = 12.23），Treated 组 30 例（M = 57.64，SD = 10.14）。两组数据均未拒绝正态性假设（Shapiro–Wilk p = .830 与 .080），方差齐性检验亦不拒绝方差相等（Levene p = .330），因此采用**双侧独立样本 Student's t 检验**作为主要检验。

结果显示，Treated 组 score 显著高于 Control 组，平均高 **6.49 分**（95% CI [0.68, 12.30]），**t(58) = 2.24，p = .029**；效应量为中等程度（**Cohen's d = 0.58**，95% CI [0.06, 1.09]；Hedges' g = 0.57）。该结论在 Welch t 检验（p = .029）、自助法置信区间（[0.96, 12.10]）和置换检验（p = .029）下保持一致。非参数 Mann–Whitney 检验未达 .05 显著水平（p = .059），提示证据强度中等，解释时应保持谨慎。

---

## 2. 研究问题与数据概况

- **研究问题：** Control 与 Treated 两组在连续评分 `score`（单位：分）上是否存在差异？
- **设计：** 两组独立样本，每组 n = 30，总样本量 N = 60；无缺失值，组间样本量均衡。
- **分组变量：** `treatment`（Control / Treated）；**结局变量：** `score`（连续型）。

### 表 1  各组描述统计

| 组别 | n | Mean | SD | Median | Q1 | Q3 | Min | Max | Mean 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Control | 30 | 51.15 | 12.23 | 51.84 | 42.31 | 59.34 | 25.46 | 81.26 | [46.58, 55.72] |
| Treated | 30 | 57.64 | 10.14 | 54.99 | 51.61 | 66.41 | 42.05 | 87.81 | [53.86, 61.43] |

注：Mean 的 95% CI 基于各组内 t 分布（df = 29）。Control 组偏度 = −0.07、峰度 = 0.30；Treated 组偏度 = 0.89、峰度 = 1.16。两组按 1.5×IQR 规则均无离群值。

---

## 3. 统计方法

分析计划如下（双侧检验，α = .05）：

1. **描述统计：** 分组计算 n、均值、标准差、中位数、四分位数、极值及均值的 95% 置信区间。
2. **假设检查：**
   - 正态性：分组 Shapiro–Wilk 检验，并辅以 Q–Q 图（图 S1）；
   - 方差齐性：中位数中心化的 Levene 检验（Brown–Forsythe）为主，均值中心化 Levene 与 Bartlett 检验作参考；
   - 离群值：分组 1.5×IQR 规则。
3. **主要检验：** 若正态性与方差齐性假设均可接受，采用**双侧独立样本 Student's t 检验**（等方差），并报告均值差的 95% CI；若方差不齐则改用 Welch t 检验。
4. **效应量：** 以合并标准差计算的 Cohen's d，并给出基于非中心 t 分布的精确 95% CI；同时报告小样本校正的 Hedges' g。
5. **稳健性/敏感性分析：** Welch t 检验、组内重抽样（B = 20,000）百分位自助法均值差 CI、10 万次标签置换检验（双侧），以及双侧 Mann–Whitney U 检验（不依赖正态性假设）。

**软件：** Python 3.13.11（NumPy 2.4.2、SciPy 1.17.1、pandas 2.3.3、Matplotlib 3.10.8）。

---

## 4. 假设检查结果

### 4.1 正态性（Shapiro–Wilk）

| 组别 | W | p | 判断 |
|---|---:|---:|---|
| Control | 0.980 | .830 | 未拒绝正态性 |
| Treated | 0.938 | .080 | 未拒绝正态性（临界） |

Treated 组 Shapiro–Wilk p = .080，处于 .05 边缘，Q–Q 图（图 S1）显示右尾略偏离直线，主要受一个较高观测值（87.81）影响；该值仍在 1.5×IQR 上界（88.61）之内，不构成离群值。整体上正态性假设可接受。

### 4.2 方差齐性

| 检验 | 统计量 | p | 判断 |
|---|---:|---:|---|
| Levene（中位数中心化） | F(1, 58) = 0.964 | .330 | 未拒绝方差相等 |
| Levene（均值中心化） | F(1, 58) = 0.865 | .356 | 未拒绝方差相等 |
| Bartlett | χ²(1) = 1.002 | .317 | 未拒绝方差相等 |

两组方差比（Control / Treated）= 1.46（SD 分别为 12.23 与 10.14），方差齐性假设合理。综合正态性与方差齐性检查，采用 Student's t 检验作为主要检验是合适的。

---

## 5. 主要结果

### 5.1 均值差与假设检验

以 **Treated − Control** 定义差值（正值表示 Treated 更高）：

| 方法 | 均值差（分） | 95% CI | 检验统计量 | p |
|---|---:|---|---:|---:|
| **Student's t（主要）** | **6.49** | **[0.68, 12.30]** | **t(58) = 2.24** | **.029** |
| Welch's t（敏感性） | 6.49 | [0.68, 12.30] | t(56.06) = 2.24 | .029 |
| 自助法（20,000 次） | 6.49 | [0.96, 12.10] | — | — |
| 置换检验（100,000 次，双侧） | 6.49 | — | — | .029 |
| Mann–Whitney U（双侧） | — | — | U = 322（Control vs Treated） | .059 |

注：Mann–Whitney 检验的 rank-biserial 相关 r = −0.28（Control 相对 Treated），方向与 t 检验一致（Treated 偏高），但 p = .059 未达 .05 显著水平。

### 5.2 效应量

| 指标 | 估计值 | 95% CI | 解释 |
|---|---:|---|---|
| Cohen's d | 0.58 | [0.06, 1.09] | 中等效应（按 Cohen 0.2/0.5/0.8 惯例） |
| Hedges' g | 0.57 | [0.06, 1.08] | 小样本校正后几乎不变 |

均值差 6.49 分约相当于 0.58 个合并标准差（合并 SD = 11.23）。效应量的 95% CI 下限（0.06）刚高于 0，与 p = .029 的结论一致，说明效应虽显著但估计精度有限。

### 5.3 结果解释

在 α = .05 的双侧检验下，Treated 组 score 显著高于 Control 组，平均差异为 6.49 分（95% CI [0.68, 12.30]），效应量为中等（d = 0.58）。参数检验结论在 Welch 校正、自助法与置换检验中均稳健（p ≈ .029）。然而：

- 95% CI 下限接近 0（0.68 分），说明若真实效应较小，当前样本（每组 30 例）的估计仍存在较大不确定性；
- 不依赖正态性假设的 Mann–Whitney 检验 p = .059，未达 .05 显著水平，且 Treated 组呈轻度右偏；
- 因此证据应表述为“中等强度的统计学显著差异”，不宜过度强调；6.49 分在实际情境中的重要性需结合量表的最小临床重要差异（MCID）判断；
- 若数据来自观察性研究而非随机分配，组间差异不能作因果解释。

---

## 6. 图

### 图 1（主图，`figure1.png` / `figure1.pdf`）

两组 score 分布比较。箱体表示中位数与四分位距（IQR），须线延伸至 1.5×IQR，散点为个体观测值（轻微抖动以避免重叠），菱形及误差线表示均值与其 95% CI。Treated 组均值高于 Control 组，双侧 Student's t 检验 p = .029。

**English caption:** *Figure 1. Comparison of scores between the Control and Treated groups (n = 30 per group). Boxes show the median and interquartile range; whiskers extend to 1.5 × IQR; points represent individual participants (jittered); diamonds and error bars show group means with 95% confidence intervals. The Treated group scored higher than the Control group (two-sided independent-samples t-test, p = .029).*

### 图 2（效应量图，`figure2.png` / `figure2.pdf`）

Treated − Control 的均值差及 95% CI，虚线为无效线（0）。图中标注均值差、95% CI、t 检验与 Cohen's d。

**English caption:** *Figure 2. Mean difference in score (Treated − Control) with 95% confidence interval. The dashed vertical line indicates no difference. The Treated group scored 6.49 points higher than the Control group (95% CI [0.68, 12.30], t(58) = 2.24, p = .029, Cohen's d = 0.58).*

### 图 S1（补充图，`figureS1_qq.png`）

分组正态 Q–Q 图，附 Shapiro–Wilk 检验结果。两组点基本沿参考线分布，无明显严重偏离。

**English caption:** *Figure S1. Normal Q–Q plots of scores for the Control and Treated groups, with Shapiro–Wilk test results. Points lie approximately along the reference line, supporting the normality assumption.*

---

## 7. 可直接用于论文的表述（英文）

> An independent-samples t-test was conducted to compare scores between the Control and Treated groups. The Treated group (M = 57.64, SD = 10.14, n = 30) scored significantly higher than the Control group (M = 51.15, SD = 12.23, n = 30), t(58) = 2.24, p = .029, mean difference = 6.49 points, 95% CI [0.68, 12.30], Cohen's d = 0.58, 95% CI [0.06, 1.09]. Normality (Shapiro–Wilk p ≥ .080) and homogeneity of variance (Levene's test, p = .330) were acceptable. Results were consistent with Welch's t-test (p = .029), bootstrap CI ([0.96, 12.10]), and a permutation test (p = .029); a Mann–Whitney U test did not reach conventional significance (p = .059).

---

## 8. 局限性

1. 每组 30 例，样本量对检测小效应有限；均值差 CI 较宽。
2. Treated 组轻度右偏且存在一个较高值（87.81），虽在 IQR 规则内，但使 Shapiro–Wilk p 降至 .080，非参数检验 p = .059，提示结论对分布假设有一定敏感性。
3. 未提供测量工具、量表范围及最小重要差异，无法判断 6.49 分的实际/临床意义。
4. 未提供研究设计细节；独立性假设按设计成立，若存在配对或聚类结构则需改用它法；非随机分组时不可作因果推断。

---

## 9. 输出文件清单与复现

| 文件 | 说明 |
|---|---|
| `report.md` | 本报告 |
| `analysis.py` | 完整分析代码（可复现全部数值与图） |
| `results_summary.json` | 全部统计结果（机器可读） |
| `descriptives.csv` | 分组描述统计表 |
| `figure1.png` / `figure1.pdf` | 主图：分布比较（600 dpi / 矢量） |
| `figure2.png` / `figure2.pdf` | 效应量图：均值差及 95% CI（600 dpi / 矢量） |
| `figureS1_qq.png` | 补充图：正态 Q–Q 图 |

复现命令（在输出目录下）：

```bash
D:/Miniconda/python.exe -I analysis.py
```
