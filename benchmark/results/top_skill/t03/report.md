# 任务 t03 分析报告：偏态分布与离群点下的两组比较（Control vs. Stress）

**数据文件**：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t03_two_group_skewed_outliers\data.csv`
**输出目录**：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\top_skill\t03`
**分析代码**：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\top_skill\t03\analysis.py`（可完整复现本报告与全部图表）

---

## 摘要

本研究比较 Control 与 Stress 两组（各 n = 30，无缺失）的皮质醇（cortisol）水平。数据呈明显右偏并含离群点：Control 组 M = 5.14（SD = 3.46），Mdn = 4.57（IQR = 2.66）；Stress 组 M = 10.59（SD = 12.82），Mdn = 4.60（IQR = 8.80）。

- **按分析计划，主要均值比较采用双侧 Welch t 检验**：Stress 组均值高于 Control 组，均值差（Control − Stress）= -5.44，95% CI [-10.37, -0.51]，t(33.21) = -2.25，p = 0.031，Hedges' g = -0.57，95% CI [-1.08, -0.06]。等价地，Stress 比 Control 平均高 5.44 个单位（95% CI [0.51, 10.37]）。
- **但该结果完全依赖右尾与离散度，不是典型水平（位置）的稳健差异**：两组中位数几乎相同（4.57 vs. 4.60，差 -0.03，bootstrap 95% CI [-5.22, 1.07]）；20% 截尾均值差 = -1.85，95% CI [-4.73, 1.04]，p = 0.196；Mann-Whitney U = 372，p = 0.254，rank-biserial r = -0.173；Hodges-Lehmann 位移 = -1.02，95% CI [-3.86, 0.58]；log 变换后 Welch p = 0.059。
- **结论**：没有可靠证据表明 Stress 组皮质醇的典型水平（中位数、截尾均值或秩分布）高于 Control 组；原始尺度上显著的均值检验结果由 Stress 组更重的右尾/更大方差驱动（方差比 Stress/Control = 13.7，Levene p = 0.023）。因此不能把 p = 0.031 解读为“Stress 稳健地升高皮质醇”；应同时报告均值差与稳健分析，并将结论限定为“分布右尾/离散度存在差异，位置差异证据不足”。

---

## 1 数据与方法

### 1.1 数据检查

- 共 60 行、2 列：`group`（Control / Stress，各 n = 30）与 `cortisol`（连续指标，原始单位未注明）。
- 缺失值：0；所有数值有限；未删除或修改任何原始观测，所有离群点均保留在主分析中。
- 分析单位为独立个体（两组独立样本）；未提供配对或重复测量信息，故按独立两样本处理。
- 显著性水平 α = .05（双侧）。仅有一个主要比较，不做多重比较校正；所有敏感性分析均标注为探索性，不用于挑选显著结果。

### 1.2 分析策略（遵循 statistical-analysis skill）

1. 先检查数据分布、离群点与方差齐性（Shapiro-Wilk、Levene、Bartlett、IQR/MAD/z 规则），并绘图。
2. 主要推断（预设）：采用 **Welch t 检验** 比较两组均值（独立样本、不假定方差相等），同时报告均值差 95% CI 与 Hedges' g。
3. 由于正态性假设被严重违反且存在离群点，按预设的敏感性分析框架报告多种稳健方法，而非在假设检验失败后静默更换检验：
   - **Yuen 截尾均值检验**（10%、20%、25% 截尾，Welch 型自由度），估计截尾均值差并给出 95% CI；
   - **Mann-Whitney U 检验**（精确双侧），报告 rank-biserial 相关与 Hodges-Lehmann 位移及 95% CI；
   - **Kolmogorov-Smirnov 双样本检验**（分布差异）；
   - **log 变换 Welch t 检验**（方差稳定化，估计几何均值比）；
   - **百分位 bootstrap**（10,000 次重抽样，seed = 20260723）与 **置换检验**（20,000 次置换，seed = 20260724）分别对均值、中位数与 20% 截尾均值差进行推断；
   - **事后离群点敏感性分析**：剔除 1.5×IQR 规则或 |z| > 3 标记的观测后重做 Welch 检验（明确标注为 post hoc，不作为主要结论依据）。
4. 报告全部计划内结果（包括不显著结果），并说明非显著结果不等于无差异；给出设计敏感性（80% 检验力可检测的效应量）。

### 1.3 软件与可复现性

- Python 3.13（Anaconda），numpy 2.4.2，scipy 1.17.1，pandas 2.3.3，matplotlib 3.10.8；未使用 pingouin/statsmodels，所有检验均以 scipy/numpy 实现。
- 随机种子：bootstrap 20260723；置换检验 20260724。脚本 `analysis.py` 运行后生成 `report.md`、`figure1.png/pdf`、`figure2.png/pdf` 与 `results.json`。

---

## 2 描述统计与假设检查

### 表 1 各组皮质醇描述统计

| 指标 | Control (n = 30) | Stress (n = 30) |
|---|---:|---:|
| 缺失值 | 0 | 0 |
| 均值 (M) | 5.14 | 10.59 |
| 标准差 (SD) | 3.46 | 12.82 |
| 中位数 (Mdn) | 4.57 | 4.60 |
| Q1, Q3 | 3.10, 5.77 | 3.41, 12.21 |
| IQR | 2.66 | 8.80 |
| 最小值, 最大值 | 1.57, 17.50 | 1.51, 55.93 |
| 10% 截尾均值 | 4.50 | 7.53 |
| 20% 截尾均值 | 4.51 | 6.36 |
| 偏度 (Skewness) | 2.01 | 2.17 |
| 峰度 (Kurtosis, excess) | 4.37 | 4.17 |
| IQR 规则离群点 (1.5×IQR) | 10.24, 13.50, 17.50（3 个） | 36.87, 38.71, 55.93（3 个） |

补充：Control 组均值 95% CI 为 [3.85, 6.44]，Stress 组为 [5.80, 15.37]。3×IQR 极端离群点：Control 为 17.50；Stress 为 38.71, 55.93。基于 MAD 的 modified z > 3.5：Control 为 13.50, 17.50；Stress 为 20.36, 23.70, 36.87, 38.71, 55.93（该规则对偏态数据过于敏感，仅作参考）。|z| > 3：Control 为 17.50；Stress 为 55.93。

### 表 2 假设检查

| 检查 | 结果 | 判断 |
|---|---|---|
| Shapiro-Wilk 正态性（原始尺度）Control | W = 0.784, p < .001 | 拒绝正态性 |
| Shapiro-Wilk 正态性（原始尺度）Stress | W = 0.682, p < .001 | 拒绝正态性 |
| Shapiro-Wilk（log 尺度）Control | W = 0.958, p = 0.269 | 未拒绝（但 log 尺度仍为偏态/尾部敏感） |
| Shapiro-Wilk（log 尺度）Stress | W = 0.944, p = 0.115 | 未拒绝 |
| Levene 方差齐性（中位数中心化） | F(1, 58) = 5.43, p = 0.023 | 方差不齐 |
| Levene（均值中心化） | F = 14.33, p < .001 | 方差不齐 |
| Bartlett 方差齐性 | χ²(1) = 39.11, p < .001 | 方差不齐 |
| 方差比 (Stress / Control) | 13.70（SD 比 3.70），F 检验 p < .001；bootstrap 95% CI [2.74, 63.78] | Stress 组离散度大得多 |
| 离群点（1.5×IQR 规则） | 每组 3 个（各占 10%）：Control 10.24, 13.50, 17.50；Stress 36.87, 38.71, 55.93 | 存在离群点，且两组右尾长度不同 |

**假设检查结论**：两组均严重右偏（偏度 > 2），Shapiro-Wilk 强烈拒绝正态性；方差明显不齐（Stress 方差约为 Control 的 13.7 倍）。因此，依赖正态性/等方差的经典参数检验（尤其是 Student t 检验）不适用；Welch t 检验仅解决方差不齐，不能解决偏态与离群点，其均值推断对尾部观测高度敏感。图 1 的 Q-Q 图与 ECDF 直观展示了右偏、离群点及两组上尾差异。

---

## 3 主要结果

### 表 3 主要检验与稳健敏感性分析（效应量均以 Control − Stress 定义；负值表示 Control 较低）

| 方法 | 统计量 / 自由度 | p（双侧） | 位置差估计 (95% CI) | 效应量 |
|---|---|---:|---|---|
| **Welch t（原始均值，预设主要检验）** | t(33.21) = -2.25 | 0.031 | -5.44 [-10.37, -0.51] | Hedges' g = -0.57，95% CI [-1.08, -0.06] |
| **Yuen 20% 截尾均值** | t(19.36) = -1.34 | 0.196 | -1.85 [-4.73, 1.04] | 截尾均值：4.51 vs 6.36 |
| Yuen 10% 截尾均值 | t(26.28) = -1.72 | 0.097 | -3.03 [-6.66, 0.59] | 截尾均值：4.50 vs 7.53 |
| Yuen 25% 截尾均值 | t(17.42) = -1.14 | 0.268 | -1.62 [-4.60, 1.36] | 截尾均值：4.52 vs 6.13 |
| **Mann-Whitney U（精确）** | U = 372 | 0.254 | Hodges-Lehmann 位移 -1.02 [-3.86, 0.58] | rank-biserial r = -0.173；P(Stress > Control) = 0.587 |
| Kolmogorov-Smirnov | D = 0.267 | 0.239 | — | — |
| Welch t（log 尺度） | t(48.04) = -1.93 | 0.059 | log 均值差 -0.396，95% CI [-0.808, 0.016] | 几何均值：4.33 vs 6.43；比值 Stress/Control = 1.49，95% CI [0.98, 2.24] |
| Bootstrap 均值差（10,000 次） | — | — | -5.44 [-10.51, -1.19] | — |
| Bootstrap 中位数差 | — | — | -0.03 [-5.22, 1.07] | — |
| Bootstrap 20% 截尾均值差 | — | — | -1.85 [-6.02, 0.46] | — |
| 置换检验（20,000 次） | — | 均值 p = 0.019；中位数 p = 0.968；20% 截尾 p = 0.106 | — | — |

**表 3 的关键对比**：

- 均值上，Welch t 检验（-5.44，95% CI [-10.37, -0.51]，p = 0.031）与均值置换检验（p = 0.019）方向一致，提示 Stress 组均值较高；bootstrap 均值差 95% CI [-10.51, -1.19] 同样不包含 0。
- 但所有针对“典型水平/整体位置”的稳健指标均不显著，且点估计远小于均值差：20% 截尾均值差 -1.85（p = 0.196）、Hodges-Lehmann 位移 -1.02（p = 0.254）、中位数差 -0.03（bootstrap CI [-5.22, 1.07]；置换 p = 0.968）、log 几何均值比 1.49（p = 0.059）。Yuen 检验在不同截尾比例下均不显著（10%: p = 0.097；20%: p = 0.196；25%: p = 0.268）。
- Kolmogorov-Smirnov 检验未发现整体分布差异（D = 0.267, p = 0.239），与两组中位数几乎相同的结果一致。

### 表 4 离群点/尾部敏感性分析（post hoc，仅用于诊断，不作为主要推断）

| 分析 | n (Control / Stress) | 组均值（Control / Stress） | Welch t (df) | p | 均值差 (95% CI, Control − Stress) |
|---|---|---:|---:|---:|---|
| 全部数据（主分析） | 30 / 30 | 5.14 / 10.59 | -2.25 (33.21) | 0.031 | -5.44 [-10.37, -0.51] |
| 剔除 1.5×IQR 离群点 | 27 / 27 | 4.19 / 6.89 | -2.35 (30.50) | 0.026 | -2.71 [-5.06, -0.35] |
| 剔除 \|z\| > 3 离群点 | 29 / 29 | 4.72 / 9.02 | -2.31 (32.01) | 0.028 | -4.31 [-8.11, -0.51] |

- 剔除的 1.5×IQR 离群点：Control 10.24, 13.50, 17.50；Stress 36.87, 38.71, 55.93。剔除后两组中位数仍几乎相同（4.36 vs 4.40），但 Stress 组仍保留更长的右尾（如 11.55、12.43、13.35、14.50、20.36、23.70 等），因此 Welch 检验仍给出 p ≈ 0.026。
- 特别说明：这不是“删除 3 个离群点后显著结果就消失”的情形——恰恰相反，剔除 IQR 离群点后均值差仍显著（-2.71, p = 0.026）。这说明原始均值的显著性并非仅由 6 个最极端点造成，而是由 Stress 组整体更重、更分散的右尾造成；与此同时，中心位置（中位数/截尾均值/秩）没有稳健差异。均值与中位数结论的分离正是偏态数据中“均值对尾部敏感”的体现。

### 设计敏感性（检验力）

在 n = 30/组、α = .05（双侧）、80% 检验力下，可检测的最小标准化均值差约为 |d| = 0.74。因此，本数据对中等偏小效应（|d| < 0.7）检验力有限；非显著的稳健检验不能证明两组完全相同，只能说明当前数据不足以支持存在稳健差异。

---

## 4 图表

### 图 1（`figure1.png` / `figure1.pdf`）

多面板论文图：

- **A**：原始观测散点（确定性抖动，Control 蓝色圆点，Stress 朱红三角）+ 箱线图（中位线、IQR 箱体、1.5×IQR 须）+ 组均值（白色菱形）及其 95% t 置信区间。所有离群点均显示，未隐藏或截断。
- **B、C**：Control 与 Stress 的正态 Q-Q 图（参考线通过下、上四分位数），标注 Shapiro-Wilk 与偏度，显示明显右偏与重尾。
- **D**：两组经验累积分布函数（ECDF；实线/圆点 = Control，虚线/三角 = Stress），标注 KS 与 Levene 结果；虚线为 y = 0.5（中位数参考），可见两组中位数几乎重合而 Stress 的 ECDF 在右尾缓慢上升。

![图1](figure1.png)

**图 1 说明（caption）**：Cortisol levels in Control and Stress groups (n = 30 each). (A) Individual observations (jittered; circles = Control, triangles = Stress), boxplots (median, IQR, 1.5×IQR whiskers), and group means with 95% t confidence intervals (white diamonds). All observations, including outliers, are shown. (B, C) Normal Q-Q plots with quartile-based reference lines; both groups are strongly right-skewed (Shapiro-Wilk p < .001). (D) Empirical cumulative distribution functions; the dashed horizontal line marks the 50th percentile. Medians are nearly identical (4.57 vs. 4.60), whereas the Stress distribution has a heavier right tail. Points are raw data; no observations were excluded. Data source: `data.csv`.

### 图 2（`figure2.png` / `figure2.pdf`）

敏感性森林图：展示各方法对“Control − Stress”位置差的点估计与 95% CI；虚线为 0（无差异）。上方三行为均值类检验（Welch 原始、剔除 IQR 离群点、剔除 |z| > 3），下方三行为稳健位置检验（Yuen 20% 截尾均值、Hodges-Lehmann 位移、中位数差）。右侧给出对应双侧 p 值。该图直观显示：均值类检验的 CI 位于 0 左侧且显著，而稳健位置检验的 CI 均跨过 0，说明显著均值结果依赖尾部/离散度。

![图2](figure2.png)

**图 2 说明（caption）**：Sensitivity of the group comparison to the choice of estimator (Control − Stress difference in cortisol; negative values indicate lower Control). Squares are point estimates and horizontal lines are 95% confidence intervals (Welch t intervals for mean rows; Yuen t interval for the 20% trimmed mean; normal-approximation interval for the Hodges-Lehmann shift; percentile bootstrap interval for the median difference). The dashed vertical line marks zero difference. p values (two-sided) are shown at right (median row: permutation test; Hodges-Lehmann row: exact Mann-Whitney U test). Data are shown on the raw scale; the log-scale Welch test is reported in the text (p = .059).

---

## 5 结论与解释

1. **直接回答研究问题**：在本数据中，**没有稳健的统计证据表明 Stress 组与 Control 组的皮质醇典型水平存在差异**。两组中位数几乎完全一致（4.57 vs 4.60），Mann-Whitney（U = 372, p = 0.254）、Yuen 20% 截尾均值（p = 0.196）、log 变换（p = 0.059）及中位数置换检验（p = 0.968）均不显著；95% CI 同时包含“无差异”和不可忽略的双向差异（例如截尾均值差 CI [-4.73, 1.04]），因此也不能宣称两组等价。
2. **如何理解显著的 Welch 结果**：原始均值的 Welch t 检验 p = 0.031（均值差 -5.44，95% CI [-10.37, -0.51]；Stress 平均高 5.44，95% CI [0.51, 10.37]）在名义上显著，且均值置换检验 p = 0.019 与之呼应（但置换检验同样依赖可交换性假设，在方差不齐时仅作参考）。该显著性由 Stress 组更重的右尾和约 13.7 倍的方差驱动，而非整体位置移动：均值对少数大值敏感，而中位数、截尾均值与秩检验均无差异；剔除极端点后均值检验仍显著，进一步说明“尾部更重/更分散”是数据的主要特征。若研究问题关注“平均水平”，应如实报告 Welch 均值差及其不确定性，同时必须附带这一尾部依赖说明，避免把它当作整体升高的证据。
3. **建议报告方式**：
   - 主文报告两组的 M (SD)、Mdn (IQR)，并同时给出 Welch 均值差（95% CI）与稳健位置估计（如 Hodges-Lehmann 位移或 20% 截尾均值差，附 CI）；
   - 明确说明数据右偏、存在离群点、方差不齐，并报告敏感性分析结果（本报告表 3–4 与图 2）；
   - 将结论表述为：“数据提示 Stress 组皮质醇分布具有更重的右尾和更大的个体间变异；没有稳健证据支持两组中位数/典型水平不同。均值差异的显著性依赖于尾部观测，应谨慎解释。”
   - 未来研究方向：预先注册主要估计目标（均值 vs 中位数/截尾均值）；若关注均值且分布右偏，可考虑 log-normal/gamma 类模型或 bootstrap；样本量 n = 30/组对 |d| ≈ 0.74 以下的效应检验力不足，需要更大样本或重复验证。
4. **局限性**：数据仅 60 行，未提供测量单位、实验设计与抽样方式信息；无法判断离群点是否为记录错误（本研究未删除任何点）；所有敏感性分析为探索性，p 值不应作为确证性证据；非显著结果不能证明两组无差异（需等价性检验或贝叶斯方法进一步量化）。

---

## 附：输出文件

- `report.md`：本报告
- `analysis.py`：完整可复现分析代码（默认读取任务 `data.csv`，输出到脚本所在目录）
- `figure1.png` / `figure1.pdf`：主图（原始数据 + 箱线图 + 均值 CI；Q-Q 图；ECDF）
- `figure2.png` / `figure2.pdf`：敏感性森林图
- `results.json`：全部计算结果的机器可读版本（便于核对）

*分析遵循 K-Dense-AI/scientific-agent-skills 的 statistical-analysis 与 scientific-visualization 指南；所有图表均保留原始观测并使用颜色与形状双重编码。*
