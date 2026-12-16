# t08｜偏态数据的三组比较：Ctrl / LowDose / HighDose 的 latency

**分析日期**：2026-12-16
**数据文件**：`benchmark/tasks/t08_three_group_nonnormal/data.csv`（60 行，无缺失值；每组 n = 20，独立样本设计）
**分析代码**：`analysis.py`（Python 3 + numpy 2.4.2 / pandas 2.3.3 / scipy 1.17.1 / matplotlib 3.10.8；随机种子 20261216）
**输出图表**：`figure1.png`（600 dpi）、`figure1.pdf`、`figure1.svg`

---

## 1. 结论摘要

三组 latency 存在显著差异（Kruskal–Wallis H(2) = 8.58，p = .014，ε² = .115）。Holm 校正后的 Dunn 事后检验显示，**HighDose 组的 latency 显著高于 Ctrl 组**（z = −2.93，经 Holm 校正 p = .010，rank-biserial r = −.54）；LowDose 与 Ctrl（校正 p = .268）、LowDose 与 HighDose（校正 p = .268）之间差异均未达到统计学显著。三组中位数呈单调上升趋势（Ctrl 3.51 → LowDose 5.54 → HighDose 9.62），但 LowDose 处于中间位置且不确定性较大。Welch ANOVA 与 Games–Howell 敏感性分析给出一致结论（总体 p = .003；仅 Ctrl vs HighDose 显著，p = .009）。

---

## 2. 描述统计

| 组别 | n | 均值 (SD) | 中位数 | IQR | 最小值–最大值 | 偏度 | Shapiro–Wilk W (p) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ctrl | 20 | 3.79 (2.43) | 3.51 | 3.56 | 0.62–9.51 | 0.59 | 0.941 (.252) |
| LowDose | 20 | 7.69 (8.00) | 5.54 | 7.33 | 0.69–28.41 | 1.73 | 0.783 (< .001) |
| HighDose | 20 | 12.57 (11.66) | 9.62 | 13.48 | 0.64–47.12 | 1.53 | 0.853 (.006) |

- 三组均为右偏分布；LowDose 与 HighDose 的偏度约为 1.5–1.7，且 Shapiro–Wilk 检验拒绝正态性（p < .001 与 p = .006）。Ctrl 组正态性未被拒绝（p = .252），但样本量小，不能据此确认正态。
- 方差齐性不满足：Levene 检验（中位数中心化）F(2, 57) = 5.36，p = .007；LowDose、HighDose 的方差远大于 Ctrl（SD 2.43 vs 8.00 vs 11.66）。
- 按 1.5×IQR 规则识别出的离群值：LowDose 2 个（约 27.4、28.4），HighDose 1 个（47.1），Ctrl 0 个。这些观测为真实测量的右尾极值，**未删除任何数据**；离群值筛查仅作描述，主分析采用对偏态和离群值稳健的秩检验。

## 3. 检验选择

- 设计：三组独立样本，连续结局变量 latency，每组 n = 20。
- 正态性（两组拒绝）与方差齐性（拒绝）同时不满足，且存在右尾离群值，因此选择**不依赖正态与等方差假设的 Kruskal–Wallis 秩检验**作为主分析，并用**Dunn 检验（含结校正）+ Holm 校正**进行 3 对两两比较。
- 由于 Kruskal–Wallis 检验的是分布/秩的差异而非严格的中位数差异，报告分布描述（中位数、IQR）与秩效应量，并辅以中位数差值的 bootstrap 95% CI。
- 敏感性分析：Welch ANOVA + Games–Howell 两两比较（针对不等的组方差），以及两两 Mann–Whitney U 检验（Holm 校正）与 rank-biserial 相关，检验结论对方法选择的稳健性。

## 4. 主分析结果

### 4.1 总体检验：Kruskal–Wallis

- H(2) = 8.58，**p = .014**（双侧）。
- 效应量：ε² = (H − k + 1)/(N − k) = **.115**；H-based η² = H/(N − 1) = .145。按常用基准属于中等偏大的效应。
- 效应量精度：bootstrap（5,000 次重抽样）95% CI 为 [.000, .327]，提示 n = 20/组 时效应量估计不确定性较大。
- 平均秩：Ctrl 22.35，LowDose 30.63，HighDose 38.53（秩和分别为 447.0、612.5、770.5），呈单调递增。

### 4.2 事后两两比较：Dunn 检验（Holm 校正，3 对检验族）

| 比较 | 秩均值差 | z | 未校正 p | Holm 校正 p | 显著（α = .05） |
|---|---:|---:|---:|---:|---|
| Ctrl vs LowDose | −8.28 | −1.50 | .134 | .268 | 否 |
| Ctrl vs HighDose | −16.18 | −2.93 | .0034 | **.010** | **是** |
| LowDose vs HighDose | −7.90 | −1.43 | .153 | .268 | 否 |

补充两两秩效应量（Mann–Whitney U，方向为前一组 − 后一组；负值表示前一组更低）：

| 比较 | U | 未校正 p | MWU Holm 校正 p | rank-biserial r |
|---|---:|---:|---:|---:|
| Ctrl vs LowDose | 145.0 | .140 | .281 | −.275 |
| Ctrl vs HighDose | 92.0 | .0036 | **.011** | **−.540** |
| LowDose vs HighDose | 147.5 | .160 | .281 | −.262 |

### 4.3 中位数差值及 bootstrap 95% CI（20,000 次重抽样，百分位法）

| 比较 | 中位数差（前 − 后） | 95% CI |
|---|---:|---:|
| Ctrl − LowDose | −2.04 | [−5.52, +1.83] |
| Ctrl − HighDose | **−6.12** | **[−11.90, −0.48]** |
| LowDose − HighDose | −4.08 | [−10.62, +2.09] |

仅 Ctrl 与 HighDose 的中位数差值 CI 不含 0，与 Dunn 检验结论一致。

## 5. 敏感性分析：Welch ANOVA + Games–Howell

- Welch ANOVA：F(2, 28.42) = 7.06，**p = .003**，拒绝三组均值相等的原假设（不要求方差齐性）。
- Games–Howell 两两比较（Welch–Satterthwaite 自由度；Hedges' g，方向为前一组 − 后一组）：

| 比较 | 均值差 | t (df) | Games–Howell p | Hedges' g |
|---|---:|---:|---:|---:|
| Ctrl vs LowDose | −3.91 | −2.09 (22.5) | .115 | −0.65 |
| Ctrl vs HighDose | −8.78 | −3.30 (20.7) | **.009** | **−1.02** |
| LowDose vs HighDose | −4.87 | −1.54 (33.6) | .285 | −0.48 |

结论与主分析一致：仅 Ctrl vs HighDose 在控制族错误率后显著；LowDose 相对 Ctrl 的效应方向一致（g = −0.65）但检验效能不足。Welch ANOVA 的总体 p 值略小于 Kruskal–Wallis，但两两事后结论相同。

## 6. 科研解释与局限

1. **主要发现**：HighDose 组 latency 明显高于 Ctrl 组，中位数高约 6.1 个单位（约为 Ctrl 中位数的 1.7 倍），秩效应量大（r = −.54；Hedges' g = −1.02）。
2. **剂量趋势**：三组中位数/平均秩呈 Ctrl < LowDose < HighDose 的单调顺序，但 LowDose 与相邻两组的差异均不显著；当前每组 n = 20、数据高度偏态且方差大，不能据此断言 LowDose 无效，也不能排除非线性剂量效应。
3. **稳健性**：主分析（Kruskal–Wallis + Dunn–Holm）与参数敏感性分析（Welch ANOVA + Games–Howell）在总体检验和唯一显著的两两比较上完全一致。
4. **报告注意**：Kruskal–Wallis 与 Dunn 检验针对分布/秩的差异；若三组分布形状不同，显著结果不应简单表述为"中位数不同"。本数据中三组均右偏、形状相近，且中位数差值与秩检验结论一致，支持"HighDose 的 latency 分布整体右移"的解释。
5. **未做**：未删除任何观测、未做插补（无缺失）。未进行先验功效分析；以 n = 20/组 和 α = .05，对中等效应（如 g ≈ 0.65）的两两比较效能有限，非显著比较应谨慎解读为"未检出差异"而非"无差异"。

## 7. 论文用图

**Figure 1.** Ctrl、LowDose、HighDose 三组 latency 的分布（每组 n = 20）。**(A)** 箱线图（粗线为中位数，箱体为 IQR，须为 1.5×IQR 范围内的极值）叠加全部原始观测的抖动散点（点形与颜色双重编码组别；白色菱形为均值）。上方横线标注唯一显著的 Dunn 事后比较（Holm 校正 p = .010），左上角给出总体 Kruskal–Wallis 检验结果。**(B)** 三组经验累积分布函数（ECDF），直观显示 HighDose 分布相对 Ctrl 整体右移。所有观测均保留，未剔除离群值；y 轴为线性刻度。

- 文件：`figure1.png`（600 dpi）、`figure1.pdf`、`figure1.svg`（矢量，字体嵌入）。
- 配色：Okabe–Ito 色盲友好色（Ctrl `#0072B2` 圆点、LowDose `#E69F00` 方块、HighDose `#D55E00` 三角），并以线型/点形作为颜色之外的第二编码。

## 8. 可复现性

- 运行：`D:/Miniconda/python.exe -I analysis.py`，所有数值结果同时输出到 `analysis_output.txt`。
- 主分析仅依赖 `scipy.stats.kruskal`、`scipy.stats.rankdata`、`scipy.stats.norm`；Dunn 检验与 Holm 校正按标准公式手工实现（含结校正），Games–Howell 使用 `scipy.stats.studentized_range`；bootstrap 与绘图抖动均固定种子 20261216。
- 本分析遵循 K-Dense-AI/scientific-agent-skills 的 `statistical-analysis` 与 `scientific-visualization` 指南（假设检查 → 检验选择 → 效应量 + 区间 → APA 式报告；图件保留原始数据、冗余编码、显式导出元数据）。
