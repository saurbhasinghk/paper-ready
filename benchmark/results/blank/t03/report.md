# 任务 t03 分析报告：偏态分布与离群点的两组比较

- **数据文件**：`data.csv`（60 行；列 `group`、`cortisol`；Control 30 例、Stress 30 例；无缺失值）
- **分析日期**：2026-12-16
- **分析代码**：`analysis.py`（Python 3.13.11；NumPy 2.4.2、SciPy 1.17.1、pandas 2.3.3、Matplotlib 3.10.8）
- **主要图表**：`figure1.png`（论文主图，另提供 `figure1.pdf`）；`figure2.png`（分布诊断图）

## 结论摘要

Control 与 Stress 两组的皮质醇**典型水平（中位数）几乎相同**（4.57 vs 4.60），双侧 Mann–Whitney U 检验未发现统计学显著差异（*U* = 372.0，*p* = 0.252；rank-biserial *r* = 0.173，95% CI −0.127 至 0.462）。但两组分布的**离散度和右尾形状明显不同**：Stress 组方差约为 Control 组的 13.7 倍（Brown–Forsythe *p* = 0.023），且有 5 例 >20（Control 组 0 例），最高达 55.93（Control 组最高 17.50）。少数高值把 Stress 组算术均值拉高至 10.59（Control 5.14），使原始均值的 Welch *t* 检验出现 *p* = 0.031；但该结果对尾部高度敏感——20% 截尾均值检验 *p* = 0.096、对数尺度检验 *p* = 0.059、中位数置换检验 *p* = 0.972。因此，数据**不支持“两组皮质醇典型水平存在稳健差异”**，能较明确观察到的只是 Stress 组更大的离散度/更重的右尾；均值差异只能作为脆弱、需谨慎解释的次要发现。未拒绝原假设也不等于等价：中位数差与 Hodges–Lehmann 位移的置信区间仍包含中等幅度的差异。

---

## 1. 数据与方法

### 1.1 数据检查

- 共 60 条记录，`group` 仅含 `Control` 与 `Stress`，各 30 例，平衡设计；`cortisol` 全部为正的连续数值，无缺失、无非法值。
- 两组为独立样本，无配对信息；分析中未剔除任何观测，离群点通过敏感性分析评估其影响。

### 1.2 分析策略

两组原始 cortisol 均呈明显右偏（偏度 2.12 与 2.28，超额峰度 5.43 与 5.18），Shapiro–Wilk 正态性检验均强烈拒绝正态（*p* < 0.001）；同时存在按 Tukey 1.5×IQR 规则识别的离群点，且两组方差明显不等（方差比 13.70）。因此：

1. **主分析**：双侧 Mann–Whitney U 检验（Wilcoxon 秩和检验），不依赖正态性，对离群点稳健；报告 rank-biserial 相关（等价于 Cliff's δ）、Hodges–Lehmann 中位差、*P*(Stress > Control) 及 bootstrap 置信区间。
2. **敏感性分析**：原始值 Welch *t* 检验、Yuen 20%（及 10%）截尾均值检验、对数变换后的 Welch *t* 检验、百分位 bootstrap、置换检验（均值/中位数/截尾均值）、Kruskal–Wallis 检验。
3. **分布形状与离散度**：Brown–Forsythe 检验（中位数中心化的 Levene 检验）、Fligner–Killeen 检验、Kolmogorov–Smirnov 检验，以及分位数比较。
4. 显著性水平 α = 0.05（双侧）；bootstrap 与置换重抽样次数 B = 10,000，随机种子 20261216。所有 *p* 值均来自 `analysis.py` 的实际运行结果。

---

## 2. 结果

### 2.1 描述统计与分布诊断

**表 1. 两组 cortisol 的描述统计与正态性诊断**

| 指标 | Control (n = 30) | Stress (n = 30) |
|---|---:|---:|
| 均值 (SD) | 5.14 (3.46) | 10.59 (12.82) |
| 均值标准误 | 0.63 | 2.34 |
| 中位数 (IQR) | 4.57 (3.11–5.77) | 4.60 (3.41–12.21) |
| 最小值–最大值 | 1.57–17.50 | 1.51–55.93 |
| 中位绝对偏差 (MAD) | 1.35 | 2.16 |
| 偏度 | 2.12 | 2.28 |
| 超额峰度 | 5.43 | 5.18 |
| Shapiro–Wilk *W* (*p*) | 0.784 (<0.001) | 0.682 (<0.001) |
| 对数尺度 Shapiro–Wilk *W* (*p*) | 0.958 (0.269) | 0.944 (0.115) |
| Tukey 离群点（1.5×IQR） | 10.24, 13.50, 17.50 | 36.87, 38.71, 55.93 |
| 观测值 >10 的例数 | 3 (10.0%) | 10 (33.3%) |
| 观测值 >20 的例数 | 0 (0%) | 5 (16.7%) |

两组的**中位数与四分位距中心几乎重合**（中位数差仅 0.025；下四分位数 3.11 vs 3.41），但 Stress 组上四分位数（12.21 vs 5.77）、极差和方差远大于 Control 组。对数变换后两组均不再拒绝正态性（*p* = 0.269 与 0.115），提示原始尺度的右偏主要来自乘性/尾部变异，而非严重违背对数正态的离群机制。

**离散度与分布形状检验**：

- SD 比（Stress/Control）= 3.70，方差比 = 13.70
- Brown–Forsythe 检验：*F* = 5.43，*p* = 0.023
- Fligner–Killeen 检验：χ² = 4.87，*p* = 0.027
- Kolmogorov–Smirnov 检验：*D* = 0.267，*p* = 0.239

即：有统计学证据表明 Stress 组的变异程度更大；整体分布形状的 KS 检验未达显著，部分原因是中心区域高度重叠、而差异主要集中在右尾。

### 2.2 主分析：Mann–Whitney U 检验

- *U*（Control vs Stress）= 372.0；等价地 *U*（Stress vs Control）= 528.0（共 30×30 = 900 对），*z* ≈ 1.15
- 双侧 *p* = 0.252
- rank-biserial *r* = Cliff's δ = 0.173（95% bootstrap CI −0.127 至 0.462）
- *P*(随机 Stress 个体 > 随机 Control 个体) = 0.587（含并列取 0.5）
- Hodges–Lehmann 中位差（Stress − Control）= 1.02（95% bootstrap CI −0.55 至 4.32）
- 中位数差 = 0.025（95% bootstrap CI −1.03 至 5.17）

两组的中位数几乎相同，秩分布仅有轻微向 Stress 偏移，差异未达统计学显著。效应量小且置信区间跨 0，包含从轻微反向到中等正向的位移。

### 2.3 敏感性分析：结果对分析选择的依赖

**表 2. 主分析与敏感性分析汇总（效应方向均为 Stress − Control）**

| 分析 | 效应量估计 | 95% CI | 检验统计量 | *p* |
|---|---|---:|---:|---:|
| **Mann–Whitney U（主分析，双侧）** | rank-biserial *r* = 0.173；HL 位移 = 1.02 | *r*: −0.127, 0.462；HL: −0.55, 4.32 | *U* = 372.0 | 0.252 |
| Welch *t*（原始值） | 均值差 = 5.44 | 0.51, 10.37 | *t*(33.2) = 2.25 | 0.031 |
| Yuen 截尾均值（20%） | 截尾均值差 = 1.85 | −0.45, 6.03（bootstrap） | *t*(19.4) = 1.75 | 0.096 |
| Yuen 截尾均值（10%） | 截尾均值差 = 3.03 | — | *t*(26.3) = 1.93 | 0.064 |
| Welch *t*（对数尺度） | 几何均值比 = 1.49 | 0.98, 2.24 | *t*(48.0) = 1.93 | 0.059 |
| 置换检验（均值差） | 5.44 | — | 10,000 次 | 0.017 |
| 置换检验（中位数差） | 0.025 | — | 10,000 次 | 0.972 |
| 置换检验（20% 截尾均值差） | 1.85 | — | 10,000 次 | 0.103 |
| Kruskal–Wallis | — | — | *H* = 1.33 | 0.249 |
| Brown–Forsythe（方差） | 方差比 = 13.70 | — | *F* = 5.43 | 0.023 |
| Fligner–Killeen（方差） | 方差比 = 13.70 | — | χ² = 4.87 | 0.027 |
| Kolmogorov–Smirnov | *D* = 0.267 | — | — | 0.239 |

注：bootstrap 区间除特别注明外，均值差区间 [1.24, 10.43] 为百分位 bootstrap；HL 与 rank-biserial 区间亦为百分位 bootstrap。Yuen 20% 的区间为截尾均值差的 bootstrap 区间，非 Yuen 检验自带区间；10% 截尾仅报告检验结果。

**结果模式非常一致**：

1. **基于原始算术均值的检验显著**：Welch *t*（差 5.44，95% CI 0.51–10.37，*p* = 0.031）与均值置换检验（*p* = 0.017）拒绝“均值相等”。
2. **所有对尾部/离群点稳健或对偏态更合理的检验均不显著**：Mann–Whitney（*p* = 0.252）、Kruskal–Wallis（*p* = 0.249）、中位数置换（*p* = 0.972）、20% 截尾 Yuen（*p* = 0.096）、20% 截尾置换（*p* = 0.103）、10% 截尾 Yuen（*p* = 0.064）、对数尺度 Welch（*p* = 0.059，几何均值比 1.49，95% CI 0.98–2.24）。
3. **均值差异由 Stress 组右尾少数高值驱动**：Stress 组 >20 的 5 例（20.36、23.70、36.87、38.71、55.93）占该组 16.7%，却贡献了该组总和的 55.3%（175.57 / 317.63）；Control 组无 >20 的观测。若仅看中心位置，两组几乎完全一致（中位数 4.57 vs 4.60）。
4. **离散度差异是更稳健的信号**：Stress 组 SD 为 Control 组 3.70 倍，方差比 13.70，Brown–Forsythe 与 Fligner–Killeen 检验均显示显著（*p* = 0.023 / 0.027）；图 1B 的 Q–Q 图显示中心 50% 紧贴 *y* = *x*，而 Stress 上尾急剧抬升。

### 2.4 图形结果

- **图 1（`figure1.png` / `figure1.pdf`）**：
  - **A**：两组箱线图（箱体 = IQR；粗线 = 中位数；须 = 1.5×IQR）叠加抖动个体观测点（每组 *n* = 30）与空心菱形均值。蓝色 Control 的均值菱形略高于中位数；橙色 Stress 的均值菱形被右尾高值明显拉高至 10 附近，而中位数线与 Control 几乎齐平。图中标注双侧 Mann–Whitney *p* = 0.252、Brown–Forsythe *p* = 0.023。
  - **B**：Stress 分位数对 Control 分位数的 Q–Q 图，虚线为恒等线 *y* = *x*。低分位与中心区域（约 0–6）紧贴恒等线，上尾（>15）明显位于恒等线上方，直观显示“中心位置相同、上尾更重”的分布差异。
- **图 2（`figure2.png`）**：两组原始值的正态 Q–Q 图及正态参考线（过样本均值与 SD）。上尾点显著上翘，配合偏度 2.12 / 2.28 与 Shapiro–Wilk *p* < 0.001，说明原始尺度正态/等方差 *t* 检验的前提不成立，支持采用秩检验或稳健方法。

---

## 3. 结论与解释

1. **主要结论（典型水平）**：在偏态分布与离群点情形下，以双侧 Mann–Whitney U 检验为主要分析，未发现 Control 与 Stress 两组皮质醇水平存在统计学显著差异（*p* = 0.252；rank-biserial *r* = 0.173，Cliff's δ 95% CI −0.127 至 0.462；HL 位移 1.02，95% CI −0.55 至 4.32）。两组中位数相差仅 0.025。
2. **分布差异（离散度/右尾）**：Stress 组存在更重的右尾和更大的个体间变异（方差比 13.70；Brown–Forsythe *p* = 0.023；>20 的观测 5 例 vs 0 例）。这是本数据中最清晰的分布差异。
3. **关于均值检验的显著结果**：原始均值 Welch *t* 检验 *p* = 0.031，表面显示 Stress 均值更高（差 5.44，95% CI 0.51–10.37）。但该显著性完全依赖于少数高值：改用 20% 截尾均值（*p* = 0.096）、对数尺度（*p* = 0.059）、中位数/秩检验（*p* = 0.252 / 0.972）后均不显著，且均值置换 *p* = 0.017 与中位数置换 *p* = 0.972 的鲜明对比进一步说明均值差异由尾部驱动。因此，**不能把 *p* = 0.031 作为“Stress 组皮质醇更高”的稳健证据**；它至多提示均值/对数均值方向上的弱信号（对数尺度几何均值比 1.49，95% CI 0.98–2.24，处于临界）。
4. **不能宣称“无差异”**：本研究每组仅 30 例，中位数差与 HL 位移的 95% CI 上限仍达 4–5 个单位，无法排除临床/生物学上可能有意义的中等差异；Mann–Whitney *p* = 0.252 只是“没有足够证据拒绝”，属于统计功效不足与效应异质性并存的典型情形。
5. **报告建议**：论文中应以中位数（IQR）与个体数据点图（图 1）为主描述，并同时报告均值（SD）以透明呈现尾部影响；统计推断报告 Mann–Whitney U 与效应量置信区间，辅以稳健截尾/对数敏感性与方差检验，避免把原始 *t* 检验的显著 *p* 值作为唯一结论依据。若研究目标确实是均值差异，需预先指定分析方案并扩大样本（尤其考虑 Stress 组右尾高值的来源、是否为真实生物学亚组或测量误差）。

---

## 4. 图注（可直接用于论文）

**Figure 1. Cortisol distribution in the Control and Stress groups.** (A) Boxplots (box: interquartile range; bold horizontal line: median; whiskers: 1.5 × IQR) overlaid with jittered individual observations (*n* = 30 per group; blue: Control, orange: Stress). Open diamonds show arithmetic means. Two-sided Mann–Whitney U *p* = 0.252 and Brown–Forsythe *p* = 0.023 are annotated. (B) Quantile–quantile plot of Stress quantiles against Control quantiles; the dashed line is the identity line (*y* = *x*). Central quantiles align closely with the identity line, whereas the upper tail of the Stress group is substantially heavier.

**Figure 2. Normal Q–Q plots of raw cortisol values by group.** Points depart upward from the normal reference lines (dashed) in the upper tail, indicating right skew and heavy tails (Control: skewness 2.12, Shapiro–Wilk *W* = 0.78, *p* < 0.001; Stress: skewness 2.28, Shapiro–Wilk *W* = 0.68, *p* < 0.001). These diagnostics motivate the Mann–Whitney U test as the primary analysis.

---

## 5. 产出文件

| 文件 | 内容 |
|---|---|
| `report.md` | 本报告 |
| `analysis.py` | 完整可复现分析代码（读取 `data.csv`，输出全部统计量与图 1、图 2） |
| `figure1.png` / `figure1.pdf` | 论文主图（A：箱线 + 个体点 + 均值；B：Q–Q 分位数对比） |
| `figure2.png` | 正态 Q–Q 诊断图（说明偏态与离群点） |

复现命令：`D:/Miniconda/python.exe analysis.py`（默认读取任务目录 `data.csv`，也可将数据路径作为第一个命令行参数传入；所有输出写入脚本所在目录）。
