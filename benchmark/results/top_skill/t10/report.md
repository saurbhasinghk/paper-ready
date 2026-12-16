# 任务 t10 分析报告：treatment A 与 B 的 response（Yes/No）比例比较

## 1. 研究问题与分析计划

- **研究问题**：treatment A 与 treatment B 的 response（Yes/No）比例是否存在差异？
- **设计**：两组独立样本的 2×2 列联表；结局为二分类变量（Yes/No），分组变量为 treatment（A/B）。每行代表一名独立受试者。
- **主要检验**：双侧 **Fisher 精确检验**（Fisher's exact test）。
  - 选择依据：总样本量仅 20 例（每组 10 例）。独立性假设下，2×2 表的期望频数为 4.5、5.5、4.5、5.5，其中 2/4 个格子（50%）的期望频数 < 5，不满足 Pearson χ² 检验的常规条件（期望频数 < 5 的格子不应超过 20%），因此以 Fisher 精确检验作为主要推断方法。Pearson χ²（含/不含 Yates 连续性校正）与似然比 G² 仅作为敏感性/一致性参考，不用于主要结论。
- **效应量**：同时报告风险差（risk difference, RD，附 Newcombe 混合得分 95% CI）、比值比（odds ratio, OR，附精确条件 95% CI）与风险比（risk ratio, RR，附 Katz 近似 95% CI）、Cramér's V（= φ，2×2 表）。p 值只反映与零假设的不相容程度，结论以效应量及其不确定性为主。
- **显著性水平**：α = .05，双侧；仅进行一次假设检验，无多重比较需要校正。
- **探索性/敏感性分析**：χ² 类检验、单侧 Fisher 检验、以及 n = 10/组时双侧 Fisher 精确检验的设计敏感性（精确功效）。所有结论方向一致；未进行任何基于结果的检验更换或数据删改。

## 2. 数据核查

- 原始文件：`data.csv`，共 **20 行**、2 列（`treatment`, `response`）。
- 缺失值：**0**；无未预期类别（treatment 仅 A/B，response 仅 Yes/No）；每组 **10 例**。
- 观测列联表：

| treatment | Yes | No | 合计 |
|---|---:|---:|---:|
| A | 8 | 2 | 10 |
| B | 1 | 9 | 10 |
| 合计 | 9 | 11 | 20 |

- 独立性由研究设计假定；数据文件不含受试者 ID 或重复测量标识，无法从文件本身验证，故按独立二分类观测处理。未发现需要排除的异常值或逻辑矛盾（二分类数据中的重复取值属于正常观测）。
- 期望频数（独立性下）：A/Yes = 4.5，A/No = 5.5，B/Yes = 4.5，B/No = 5.5；**期望频数 < 5 的格子为 2/4（50%）**，最小期望频数 4.5。

## 3. 描述统计

**表 1. 各 treatment 组的 response 分布（n = 10/组）**

| treatment | Yes, n (%) | No, n (%) | Yes 比例 [95% Wilson CI] |
|---|---:|---:|---:|
| A | 8 (80.0%) | 2 (20.0%) | 80.0% [49.0%, 94.3%] |
| B | 1 (10.0%) | 9 (90.0%) | 10.0% [1.8%, 40.4%] |

## 4. 主分析结果

**Fisher 精确检验（双侧）**：*p* = .0055（单侧“A > B” *p* = .0027）。在 α = .05 下拒绝独立/相等比例的零假设，treatment A 的 Yes 比例显著高于 treatment B。

**表 2. 效应量与检验结果**

| 指标 | 估计值 | 95% CI | 说明 |
|---|---:|---:|---|
| 风险差 RD（A − B） | 70.0 个百分点 | [26.6, 86.5] | Newcombe (1998) 方法 10 混合得分 CI |
| 比值比 OR（样本） | 36.0 | [2.06, 1767] | 精确条件 95% CI（基于非中心超几何分布反演） |
| 条件 MLE OR | 27.3 | [2.06, 1767] | 精确条件推断的点估计（供参考） |
| 风险比 RR（A/B） | 8.0 | [1.21, 52.7] | Katz 对数正态近似 CI |
| Cramér's V (= φ) | .70 | — | 2×2 表；按惯例属大效应 |
| Pearson χ²(1) | 9.90 | — | *p* = .0017（敏感性参考，期望频数偏小） |
| Yates 校正 χ²(1) | 7.27 | — | *p* = .0070（敏感性参考） |
| 似然比 G²(1) | 11.02 | — | *p* < .001（敏感性参考） |

**APA 风格结果表述**：

> Treatment A 的 response 比例（8/10，80.0%，95% Wilson CI [49.0%, 94.3%]）高于 treatment B（1/10，10.0%，95% Wilson CI [1.8%, 40.4%]），双侧 Fisher 精确检验 *p* = .0055，OR = 36.0（精确条件 95% CI [2.06, 1767]），风险差 = 70.0 个百分点（95% Newcombe CI [26.6, 86.5]），RR = 8.0（Katz 95% CI [1.21, 52.7]），Cramér's V = .70。

**一致性与敏感性**：Pearson χ²、Yates 校正 χ²、似然比 G² 与单侧 Fisher 检验均给出同一方向且 *p* < .05 的结论；但鉴于期望频数偏小，主要推断以 Fisher 精确检验为准。

**设计敏感性（精确功效）**：在每组 n = 10、双侧 Fisher 精确检验、α = .05 的条件下，对真实比例 80% vs 10% 的功效为 84.1%；对 80% vs 20% 为 63.5%；对 70% vs 10% 为 66.7%；对 90% vs 10% 为 95.8%。即该样本量对很大的组间差异有中等偏上的检出能力，但对中等差异（如 80% vs 20%）功效不足。

## 5. 结果解读与局限

1. **方向与幅度**：在该样本中，treatment A 的 Yes 比例比 treatment B 高 70 个百分点（80% vs 10%），样本 OR 为 36，属于很大的关联；Fisher 精确检验 *p* = .0055。
2. **精度有限**：n = 10/组属于小样本，OR 的精确条件 95% CI 上限高达 1767，RD 的 95% CI 为 [26.6, 86.5] 个百分点，RR 的 CI 也较宽。点估计很大但不确定性很大，不能据此精确估计真实效应幅度。
3. **因果解释的前提**：只有在 treatment 被随机分配、两组除 treatment 外可比且观测相互独立时，才能作因果解释；仅凭观测数据只能支持“关联”表述。
4. **零假设与等效性**：本分析拒绝的是“两组 response 比例相等”的零假设，并未检验等效性；小样本下未达显著也不能解释为无差异（本研究为显著结果，但 CI 仍提示可能为中等至很大差异）。
5. **未校正/未纳入的因素**：数据无双盲、依从性、基线协变量或分层信息，无法评估混杂与选择偏倚；未做多重比较（仅一个主要检验）。

## 6. 图

![Figure 1](figure1.png)

**Figure 1. Response to treatment A versus B (n = 10 per group).** (A) Percentage of participants responding Yes and No; bar labels show counts/n (%), and error bars are 95% Wilson score CIs for the Yes proportion. (B) Risk difference (A − B) in percentage points with 95% Newcombe hybrid-score CI; dashed line marks zero difference. Two-sided Fisher's exact *p* = .0055; OR = 36.0 (exact conditional 95% CI 2.06–1767); RR = 8.0. Blue/vermillion (Okabe–Ito) plus hatching provide redundant color encoding. Source data: `data.csv`; code: `analysis.py`.

**图的替代文本（alt text）**：分组柱状图与效应量图。左侧面板显示 treatment A 的 Yes 比例为 80%（8/10，95% CI 49.0–94.3%）、treatment B 为 10%（1/10，95% CI 1.8–40.4%）；右侧面板显示风险差为 70 个百分点（95% CI 26.6–86.5），Fisher 精确检验 p = .0055。

## 7. 可复现性

- 分析脚本：`analysis.py`（Python 3.13.11；numpy 2.4.2、scipy 1.17.1、pandas 2.3.3、matplotlib 3.10.8）。
- 随机种子：脚本中保留 `SEED = 20261216`；本分析全部为解析/精确计算，不含随机模拟，结果不依赖随机种子。
- 输出文件：`report.md`、`analysis.py`、`figure1.png`（600 dpi）、`figure1.pdf`、`figure1.svg`、`results.json`（机器可读结果）。
- 复现命令：`D:/Miniconda/python.exe analysis.py`。
- 说明：环境未安装 pingouin/statsmodels，因此 Fisher 精确检验、精确条件 OR 置信区间、Wilson/Newcombe CI 等均使用 `scipy.stats`/`scipy.stats.contingency` 实现。
