# t11｜极小样本的两组比较：Control 与 Drug 的 score 差异分析

**数据类型**：横断面、两组独立样本，`group`（Control / Drug）× `score`（连续指标）
**样本量**：共 6 行，Control n = 3，Drug n = 3；无缺失值，无排除，全部 6 行均纳入分析
**分析日期**：2026-12-16
**分析脚本**：`analysis.py`；机器可读结果：`results.json`

---

## 0. 一句话结论

Drug 组 3 个观测值（14.1、15.2、16.8）全部高于 Control 组 3 个观测值（10.1、11.0、12.3），均值差为 **4.23 分**；在预先指定的双侧 **Welch t 检验**下差异有统计学意义，**t(3.84) = 4.19，p = .015，95% CI [1.38, 7.09]**，效应量 **Cohen's d = 3.42（95% CI [0.59, 6.15]）**。但每组仅 3 例：正态性/方差齐性无法检验，精确置换检验双侧 **p = .100**（3 vs 3 时双侧最小可能 p 就是 .10），80% 把握度只能检出 |d| ≥ 3.07 的极大效应，JZS 贝叶斯因子 **BF10 = 4.18**（中等证据）。因此结论应表述为：**数据提示 Drug 可能提高 score，但证据是初步/提示性的，不足以作为确证性结论，需要更大样本重复验证。**

---

## 1. 分析计划（先于结果陈述）

- **研究问题**：Control 与 Drug 两组在连续指标 `score` 上是否存在差异？
- **估计目标（estimand）**：两组总体均值之差 μ_Drug − μ_Control（以及标准化均值差 δ = (μ_Drug − μ_Control)/σ）。
- **原假设与备择假设**：H0: μ_Drug = μ_Control；H1: μ_Drug ≠ μ_Control；双侧检验，α = .05。
- **设计与独立性**：两组独立样本；数据中没有受试者编号或配对信息，故按行间相互独立（独立受试者、简单随机分组）处理。若实际为配对/重复测量，则本分析不适用。
- **主检验**：**Welch 独立样本 t 检验**（不要求方差相等；按统计规范，连续型独立均值比较优先预设 Welch）。同时报告等方差 Student t 检验作为参照。
- **效应量与区间**：均值差的 Welch 95% CI；Cohen's d（合并 SD 标准化）及基于非中心 t 分布的 95% CI；Hedges' g（小样本偏差校正）。
- **稳健性/敏感性分析**：精确置换检验（枚举全部 3 vs 3 分配）、精确 Mann–Whitney 检验、功效/敏感性分析、JZS 贝叶斯 t 检验（含先验敏感性）。
- **多重比较**：仅一个预先计划的两组比较，无需多重校正。
- **缺失数据与排除**：无缺失值、无离群值排除、无数据变换；全部 6 行均纳入。
- **探索性部分**：所有超出主检验的分析（Student t、置换、Mann–Whitney、功效、贝叶斯）均定位为敏感性/可靠性评估，不用于“挑选显著结果”。

---

## 2. 描述统计

| 组别 | n | 均值 | SD | SE | 中位数 | 最小值–最大值 | 均值的 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 3 | 11.13 | 1.11 | 0.64 | 11.00 | 10.1–12.3 | [8.39, 13.88] |
| Drug | 3 | 15.37 | 1.36 | 0.78 | 15.20 | 14.1–16.8 | [11.99, 18.74] |

原始观测值：Control = {10.1, 12.3, 11.0}；Drug = {15.2, 16.8, 14.1}。两组分布完全分离（Drug 最小值 14.1 > Control 最大值 12.3）。两组均值差（Drug − Control）= **4.23 分**，合并 SD = **1.24**。

---

## 3. 假设检查与诊断

| 检查 | 结果 | 解释与限制 |
|---|---|---|
| 缺失值 | 0 / 6 | 无需缺失数据处理 |
| Shapiro–Wilk 正态性（Control） | W = .989, p = .800 | 不拒绝正态，但 n = 3 时检验力几乎为零，**不能证明正态** |
| Shapiro–Wilk 正态性（Drug） | W = .989, p = .797 | 同上；n = 3 无法可靠评估尾部/形状 |
| Levene 方差齐性（中位数中心化） | F(1, 4) = 0.075, p = .798 | 不拒绝等方差，但 n = 3 时检验力极低，**不能证明等方差** |
| Levene 方差齐性（均值中心化） | F(1, 4) = 0.120, p = .746 | 同上 |
| 离群值（1.5 × IQR 规则） | Control：无；Drug：无 | n = 3 时 IQR/离群值筛查本身非常不稳定 |
| 独立性 | 按设计假设 | 数据无法检验独立性；依赖于抽样/分组设计 |

**结论**：诊断检验均不显著，但这是 n = 3 时“无法检出偏离”的预期结果，不能作为正态性/方差齐性的证据。因此主分析采用不要求等方差的 Welch t 检验，并用不依赖正态性的精确置换检验和贝叶斯方法评估稳健性；同时明确所有基于 t 分布的推断都建立在“独立、近似正态、方差有限”的模型假设上。

---

## 4. 主分析：Welch t 检验与效应量

**均值差（Drug − Control）**：4.23 分（SE = 1.01，Welch–Satterthwaite df = 3.84）

- **Welch t 检验（双侧）**：**t(3.84) = 4.19，p = .015**，95% CI **[1.38, 7.09]**
- **Student 等方差 t 检验（参照）**：t(4) = 4.19，p = .014，95% CI [1.43, 7.04]（两组 n 相等时 t 值相同，仅自由度与 p 略有差异；合并 SD = 1.24）
- **Cohen's d**（合并 SD 标准化）：**d = 3.42，95% CI [0.59, 6.15]**（非中心 t 反演法；点估计远超常规“大效应”阈值 0.80）
- **Hedges' g**（小样本偏差校正，J = 0.798）：**g = 2.73**

按常规效应量基准（0.20 / 0.50 / 0.80），点估计属于极大效应；但 95% CI 非常宽（d 从 0.59 到 6.15，均值差 CI 宽度约 5.7 分），说明**效应的方向较一致，但真实幅度极不确定**。此外，小样本中达到显著的结果往往高估真实效应（winner's curse），不应将 d = 3.42 直接当作真实效应大小。

---

## 5. 分布无关的稳健性分析：精确置换与 Mann–Whitney

| 方法 | 统计量 | 双侧 p | 说明 |
|---|---|---:|---|
| 精确置换检验（均值差） | 观测 \|Δ\| = 4.23 为全部 20 种 3 vs 3 分配中的最大值 | **.100**（2/20） | 单侧 p = 1/20 = .050；3 vs 3 时双侧最小可能 p = 2/20 = .10 |
| 精确 Mann–Whitney 检验 | U = 9.00（完全分离），rank-biserial r = 1.00 | **.100** | 检验秩/随机优势，不是均值检验；同样受 n = 3 的离散性限制 |

**如何理解两种检验的差异**：Welch t 检验 p = .015，而精确置换检验 p = .100。二者并不矛盾：

1. t 检验利用正态分布/方差模型，并借由参数分布外推尾部，因此在 n = 3 时可得到 p = .015；
2. 精确置换检验不做分布假设，但在 3 vs 3 时只有 C(6,3) = 20 种分配，**双侧检验能达到的最小 p 值就是 .10**，因此无论两组分离得多完美，双侧 α = .05 的置换检验都不可能拒绝 H0；
3. 所以精确检验 p = .10 不是“没有差异”的证据，而是“在 n = 3 下分布无关检验没有足够的分辨率”。它提醒我们：**p = .015 的显著性依赖于参数模型假设，若对正态性/等方差存疑，证据并不稳健。**

---

## 6. 结果有多可靠：功效、敏感性与贝叶斯证据

### 6.1 功效/敏感性分析（不是 post-hoc observed power）

在等方差两样本 t 检验规划模型下（n = 3/组，双侧 α = .05，非中心 t 分布）：

- **80% 把握度可检出的最小标准化效应：|d| = 3.07**（极大效应；等价地，均值差约 3.8 分）
- 不同真实效应下的把握度：

| 真实 Cohen's d | 0.5 | 0.8 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---:|---:|---:|---:|---:|---:|
| 把握度（n = 3/组） | .077 | .119 | .159 | .293 | .463 | .783 |

- 换言之，对于常见的中等/大效应（d = 0.5–0.8），本研究只有 8%–12% 的把握度；只有真实效应极大（d ≥ 3.07）时才有 80% 把握度。因此统计不显著不能解释为“无效应”，而显著结果也很可能是效应量被高估的极端样本。
- 未来研究样本量规划（等方差两样本 t 检验，双侧 α = .05，80% 把握度）：若目标是 d = 0.5 需约 **64 例/组**；d = 0.8 需约 **26 例/组**；d = 1.0 需约 **17 例/组**；d = 1.2 需约 **12 例/组**。应基于“最小感兴趣效应”而非本次膨胀的观测 d 来规划。

### 6.2 贝叶斯 JZS t 检验（补充证据）

模型：独立正态、共享方差 σ；标准化效应 δ = (μ_Drug − μ_Control)/σ；先验 δ ~ Cauchy(0, r)，p(μ, σ) ∝ 1/σ（JZS 先验；Rouder et al., 2009）。采用数值积分精确计算边际似然与后验（非 MCMC，无抽样误差）。

| 先验尺度 r | BF10（H1:H0） | BF01（H0:H1） | δ 后验中位数 | δ 95% CrI | P(δ > 0 \| data) |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 3.45 | 0.29 | 1.81 | [−0.17, 5.21] | .950 |
| **0.707（默认）** | **4.18** | **0.24** | **2.06** | **[−0.08, 5.32]** | **.968** |
| 1.00 | 4.99 | 0.20 | 2.29 | [0.06, 5.43] | .979 |

- 默认先验下 **BF10 = 4.18**（数据在 H1 下比 H0 下约 4.2 倍更可能），属于中等/积极证据（moderate/positive），**不足以称为强证据**；先验尺度从 0.5 变到 1.0 时 BF10 在 3.45–4.99 之间，结论方向一致但强度有限。
- 后验中位 δ = 2.06，95% 等尾可信区间 [−0.08, 5.32] 勉强跨过 0；P(δ > 0 | data) = .968。均说明“方向很可能为正，但不确定性很大”。
- 该模型假设等方差与正态似然；n = 3 时这些假设同样不可验证。贝叶斯结果是在明确先验和模型下的补充，不替代主分析，也不应被解读为“确证”。

### 6.3 综合可靠性评估

| 维度 | 评估 |
|---|---|
| 方向一致性 | 强：3 个 Drug 全部 > 3 个 Control，完全分离 |
| 参数检验 | Welch p = .015（显著），但依赖近似正态/等方差假设 |
| 分布无关检验 | 精确置换 p = .100，Mann–Whitney p = .100；3 vs 3 时双侧最小可能 p = .10 |
| 效应量精度 | 极低：d 95% CI [0.59, 6.15]；均值差 95% CI [1.38, 7.09] |
| 统计功效 | 极低：仅对 d ≥ 3.07 有 80% 把握度；d = 0.8 时仅 12% |
| 贝叶斯证据 | 中等（BF10 = 4.18；先验敏感性 3.45–4.99） |
| 可重复性风险 | 高：小样本显著结果效应量易高估；需独立重复 |

---

## 7. 结论与建议

1. **描述层面**：Drug 组 score 高于 Control 组，3 个观测完全分离；均值差 4.23 分，Cohen's d ≈ 3.4，方向一致且幅度很大。
2. **推断层面**：在预设的 Welch t 检验下，差异有统计学意义（t(3.84) = 4.19，p = .015，95% CI [1.38, 7.09]）。但该显著性依赖于 n = 3 时无法验证的正态/等方差假设；不依赖分布的精确置换与 Mann–Whitney 检验均只能给出 p = .100（且 3 vs 3 时双侧 p 值下限就是 .10）。JZS 贝叶斯因子 4.18 仅提供中等证据。
3. **可靠性结论**：这组数据**提示** Drug 可能提高 score，但属于**初步、提示性证据**，不足以作为确证性结论；不能宣称“已证明 Drug 有效”，也不能因精确检验 p = .10 就宣称“无差异”（研究严重欠功效）。
4. **建议**：在论文中完整报告原始数据点、均值差及 95% CI、效应量及 CI、假设检查限制和敏感性分析；将本结果表述为探索性/预实验发现。后续应基于最小感兴趣效应做样本量规划（例如检测 d = 0.8 约需 26 例/组），预注册分析方案并独立重复；若实际设计存在配对/重复测量，应采用相应的配对或混合模型重新分析。

---

## 8. 图表与文件说明

### 图 1（主图，`figure1.png` / `figure1.pdf`）

- **内容**：A 面板为全部个体观测值（Control = 蓝色圆点，Drug = 朱红色三角形；同时用颜色和形状编码，色盲友好 Okabe–Ito 配色），黑色水平线为组均值，误差线为 ±1 SD（n = 3/组）；B 面板为均值差（Drug − Control）及 Welch 95% CI（点 = 4.23，误差线 [1.38, 7.09]），竖直虚线为 0 参考线，并标注 Welch p = 0.015 与精确置换 p = 0.100。
- **图注建议**：*Figure 1. Individual scores (A) and mean difference (B) for Control and Drug groups (n = 3 per group). Points show raw observations; horizontal bars and error bars show group means ± 1 SD. In B, the point and error bar show the mean difference (Drug − Control) and its Welch 95% CI; the dashed line marks zero. The exact permutation test (all 20 allocations) gives two-sided p = .100 because 2 of 20 allocations are at least as extreme as observed. Dimensions are a provisional general-purpose size; verify target-journal figure requirements before submission.*
- **Alt text（可访问性描述）**：A two-panel figure. Panel A is a dot plot of six scores: Control (10.1, 11.0, 12.3) and Drug (14.1, 15.2, 16.8), with group means and ±1 SD bars; all Drug values exceed all Control values. Panel B shows a mean difference of 4.23 points with a Welch 95% CI from 1.38 to 7.09 and a zero reference line.

### 图 S1（补充图，`figure2.png` / `figure2.pdf`）

- **内容**：A 面板为精确置换零分布（全部 20 种 3 vs 3 分配；阴影为 |Δ| ≥ 4.23 的两个极端分配，2/20，双侧 p = 0.100；橙色虚线标出 ±4.23）；B 面板为 n = 3/组时等方差两样本 t 检验（双侧 α = .05）的功效曲线，水平虚线为 80% 功效，竖直虚线/点标出最小可检出 d = 3.07。
- **图注建议**：*Figure S1. Reliability of the n = 3 per group comparison. (A) Exact permutation distribution of the mean difference over all 20 allocations (3 vs 3); highlighted bars are the two most extreme allocations (|difference| ≥ 4.23), giving a two-sided p = 2/20 = .100. (B) Power of an equal-variance two-sample t-test (two-sided α = .05) as a function of true Cohen's d for n = 3 per group; 80% power requires d = 3.07.*
- **Alt text**：A two-panel reliability figure. Panel A is a histogram of 20 permutation mean differences from −4.23 to 4.23 with the two extreme values highlighted and two-sided p = .100. Panel B is a power curve rising from .05 at d = 0 to about 1 at d = 5, crossing 80% power at d = 3.07.

### 图表规范与可重复性

- 图形由 Matplotlib 3.10.8 使用面向对象 API 与 constrained layout 生成；字体 DejaVu Sans；PNG 为 600 dpi、3779 × 1606 px、不透明白色背景（RGBA，alpha 全为 255）；PDF 为矢量输出并设置 `pdf.fonttype = 42` 以嵌入 TrueType 字体。图形尺寸（160 mm × 68 mm）为通用 provisional 规格，**并非针对某本期刊的合规声明**；投稿前请按目标期刊的宽度、字号、格式与色彩要求复核。
- 所有数值由 `analysis.py` 从原始 `data.csv` 直接计算，无数据变换、无排除；精确置换枚举 20 种分配，JZS 为确定性数值积分（无随机模拟），脚本记录 `SEED = 20261216` 以便扩展复现。软件版本：Python 3.13.11、NumPy 2.4.2、SciPy 1.17.1、pandas 2.3.3、Matplotlib 3.10.8。
- 输出文件清单：`report.md`（本报告）、`analysis.py`（分析代码）、`results.json`（机器可读结果）、`figure1.png`、`figure1.pdf`、`figure2.png`、`figure2.pdf`。

---

## 参考方法

- Rouder, J. N., Speckman, P. L., Sun, D., Morey, R. D., & Iverson, G. (2009). Bayesian t tests for accepting and rejecting the null hypothesis. *Psychonomic Bulletin & Review, 16*(2), 225–237. https://doi.org/10.3758/PBR.16.2.225
- Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065
