# 两组独立样本得分比较：统计分析报告

**任务**：比较 Control 与 Treated 两组在 `score`（连续评分，单位：分）上的差异。

## 1. 数据概况

- 数据文件：`data.csv`，共 60 行、2 列（`treatment`、`score`）。
- 分组：Control 30 例，Treated 30 例；无缺失值，无异常分组标签。
- 分析方向定义为 **Treated − Control**（正值表示 Treated 得分更高）。
- 显著性水平：双侧 α = 0.05。本次仅有一个预先设定的比较，未做多重比较校正。

## 2. 描述统计

| 组别 | n | 均值 | 标准差 (SD) | 标准误 (SE) | 均值 95% CI | 中位数 | Q1–Q3 (IQR) | 最小值–最大值 | 偏度 | 超额峰度 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 30 | 51.15 | 12.23 | 2.23 | [46.58, 55.72] | 51.84 | 42.31–59.34 (17.03) | 25.46–81.26 | −0.07 | 0.30 |
| Treated | 30 | 57.64 | 10.14 | 1.85 | [53.86, 61.43] | 54.99 | 51.61–66.41 (14.80) | 42.05–87.81 | 0.89 | 1.16 |

均值的 95% CI 由各组内 `mean ± t(0.975, n−1) × SE` 计算。Treated 分布略呈右偏（有一个较高值 87.81），Control 分布近似对称。

## 3. 统计前提检查

| 检查项目 | 方法 | 结果 | 判断（α = 0.05） |
|---|---|---|---|
| 正态性（Control） | Shapiro–Wilk | W = 0.980, p = 0.830 | 未拒绝正态 |
| 正态性（Treated） | Shapiro–Wilk | W = 0.938, p = 0.080 | 未拒绝正态（但略右偏，见下） |
| 方差齐性 | Levene（中心 = 均值） | W = 0.865, p = 0.356 | 未拒绝方差齐性 |
| 方差齐性（稳健） | Brown–Forsythe（中心 = 中位数） | W = 0.964, p = 0.330 | 未拒绝方差齐性 |
| 方差比 | s²_Control / s²_Treated | 1.46（F 检验 p = 0.317） | 方差相近 |
| 离群值 | IQR 1.5 倍规则 | 两组均无离群值 | — |
| 独立性 | 设计假设 | 数据无法检验；按两组独立样本处理 | 假设成立 |

补充说明：

- Treated 组偏度为 0.89、超额峰度为 1.16，Shapiro–Wilk p = 0.080 处于边缘但未低于 0.05；Q–Q 图（图 2c）显示除最大值 87.81 附近轻度偏离外基本贴合正态线。
- 鉴于两组样本量均为 30，t 检验对轻度偏离正态具有一定稳健性，且方差齐性良好。因此按预先设定的决策规则，选择 **双侧独立样本 Student's t 检验** 作为主分析；同时报告 Welch t 检验、置换检验、Bootstrap 与 Mann–Whitney U 检验作为敏感性分析。

## 4. 主分析结果

**双侧独立样本 Student's t 检验（Treated − Control）**

| 指标 | 结果 |
|---|---|
| 均值差（Treated − Control） | **6.49 分** |
| 均值差标准误 | 2.90 分 |
| t 统计量（df = 58） | **t(58) = 2.237** |
| p 值（双侧） | **p = 0.029** |
| 均值差 95% CI | **[0.68, 12.30] 分** |
| 合并标准差（pooled SD） | 11.23 分 |
| Cohen's d（合并 SD） | **0.58**，95% CI [0.06, 1.09] |
| Hedges' g（小样本校正） | 0.57 |
| 共同语言效应量 P(Treated > Control) | 0.64（64.2%） |

结果解读：Treated 组平均得分比 Control 组高 6.49 分，差异具有统计学意义（p = 0.029），95% CI 下限略高于 0（0.68 分）。效应量为中等程度（d = 0.58），但 95% CI 较宽（0.06–1.09），不能排除较小的效应。

## 5. 敏感性分析

| 方法 | 结果 | 与主分析是否一致 |
|---|---|---|
| Welch t 检验（不假定方差齐性） | t(56.06) = 2.237, p = 0.029, 均值差 95% CI [0.68, 12.30] | 一致 |
| 置换检验（100,000 次，双侧） | p = 0.0289 | 一致 |
| Bootstrap（20,000 次，百分位法） | 均值差 95% CI [0.89, 12.12]；d 95% CI [0.09, 1.10] | 一致 |
| Mann–Whitney U 检验（双侧） | U = 578, p = 0.059；秩二列相关 = 0.28 | **不一致（未达 0.05）** |

说明：非参数检验 p = 0.059，与参数检验结论不完全一致。这可能与非参数检验在正态、方差齐性数据上效能略低，以及 Treated 组轻度右偏/高分端值有关；提示该差异处于显著性边界，稳健性有限，不宜过度解读。

## 6. 论文用图

### 图 1（主图）：`figure1_group_comparison.png`（同时提供 `.pdf`，600 dpi）

- **A 面板**：散点展示每组的全部个体观测值（n = 30/组；为避免重叠做了水平方向轻微抖动，纵向位置为真实得分）；黑色菱形为组均值；误差线为**均值的 95% 置信区间**（`mean ± t(0.975, 29) × SE`）；纵轴为 `Score (points)`（分），横轴为组别。顶部括号标注双侧独立样本 t 检验 p = 0.029。
- **B 面板**：均值差（Treated − Control）点估计及 95% 置信区间；虚线为 0（无差异）；横轴为 `Difference in score (Treated − Control, points)`（分）。图中标注 Δ = 6.49 分、95% CI [0.68, 12.30]、p = 0.029、Cohen's d = 0.58。

**建议图注（中文）**：
> 图 1. Control 与 Treated 两组 `score` 比较。(A) 每个圆点代表一名参与者（每组 n = 30，水平方向轻微抖动以显示重叠点）；黑色菱形为组均值，误差线为均值的 95% 置信区间（`均值 ± t(0.975, n−1) × 标准误`）。(B) Treated 与 Control 的均值差及 95% 置信区间（基于合并方差的 Student's t 检验）；竖直虚线表示差值为 0。得分为连续变量，单位为分（points）。

**建议图注（English）**：
> Figure 1. Comparison of scores between the Control and Treated groups. (A) Each dot represents one participant (n = 30 per group; horizontally jittered for visibility). Diamonds indicate group means; error bars represent 95% confidence intervals of the mean (mean ± t(0.975, n−1) × SE). (B) Mean difference (Treated − Control) with its 95% confidence interval from a pooled-variance Student's t-test; the dashed vertical line marks zero difference. Scores are in points.

### 图 2（诊断图，供补充材料/审稿）：`figure2_assumptions.png`（300 dpi）

- (a) 两组得分直方图及对应正态密度拟合曲线；
- (b)(c) Control 与 Treated 的正态 Q–Q 图（附 Shapiro–Wilk 统计量与 p 值）。
- 显示两组方差相近、无严重离群点；Treated 组仅在高端有轻度右偏。

## 7. 结论

在本样本中，Treated 组 `score` 均值为 57.64 分（SD = 10.14），Control 组为 51.15 分（SD = 12.23）；两组均值差为 **6.49 分（95% CI 0.68–12.30 分）**，双侧独立样本 t 检验 **t(58) = 2.237, p = 0.029**，效应量 **Cohen's d = 0.58（95% CI 0.06–1.09）**。数据满足近似正态与方差齐性前提，Welch t 检验和置换检验结果一致，但 Mann–Whitney U 检验 p = 0.059，且均值差置信区间较宽，说明证据处于显著性边界、效应估计不精确。总体而言，结果提示 Treated 组得分可能略高于 Control 组，效应为中等程度，但应谨慎解读，需独立样本重复验证后才能用于更强结论。

## 8. 研究局限

1. **抽样与设计信息不足**：仅获得 60 行两组数据，未提供随机分组、盲法、采样框、测量工具信效度等信息；独立样本假设无法从数据检验，也不能做因果推断。
2. **样本量有限**：每组 n = 30，均值差 95% CI 较宽（0.68–12.30 分），Cohen's d 的 95% CI 下限接近 0（0.06），真实效应可能较小，估计精度有限。
3. **分布轻度偏离**：Treated 组偏度 0.89（Shapiro–Wilk p = 0.080），且存在较高端值 87.81；虽然 t 检验、Welch、置换检验结论一致，但非参数 Mann–Whitney 检验 p = 0.059（不显著），说明结论对方法选择/分布形态较敏感，稳健性有限。
4. **显著性处于边界**：p = 0.029 仅略低于 0.05，95% CI 下限 0.68 接近 0；额外数据或不同分析策略可能改变显著性判断，不应将结果表述为“确证”Treated 更优。
5. **实际意义未知**：未提供 `score` 的最小临床/实践重要差异（MCID），统计显著不等于实践重要；且单一比较未涉及多重性，若后续增加结局或亚组分析，应校正多重比较。
6. **外部推广性有限**：研究人群、干预内容和测量情境未说明，结论仅适用于本样本，外推需谨慎。

## 9. 可复现性与输出文件

- 分析代码：`analysis.py`（Python 3，numpy / scipy / pandas / matplotlib；随机种子 20241216）。
- 主图：`figure1_group_comparison.png`、`figure1_group_comparison.pdf`。
- 诊断图：`figure2_assumptions.png`。
- 数值结果：`statistics_summary.json`、`descriptive_statistics.csv`。
- 运行方式：`D:/Miniconda/python.exe -I analysis.py`。
