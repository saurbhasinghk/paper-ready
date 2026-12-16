# 效应量与置信区间（effect_sizes）

> 所有值由 `scripts/pr_stats.py` 计算并写入 `results.json`；报告文字不再二次计算。

## 本 Skill 使用/报告的效应量

| 设计 | 效应量 | 公式 | 95% CI 方法 |
|---|---|---|---|
| 两组独立（t 检验） | Hedges' g | d = (M₁−M₂)/s_pooled；g = d·J，J = 1 − 3/(4(n₁+n₂)−9) | bootstrap 百分位（1000 次，固定种子） |
| 两组独立（Mann-Whitney） | rank-biserial r | r = 2U/(n₁n₂) − 1 | bootstrap 百分位（1000 次） |
| 配对（配对 t） | Cohen's d_z | d_z = mean(差值)/SD(差值) | 近似：SE = √(1/n + d_z²/(2n))，±1.96·SE |
| 配对（Wilcoxon） | matched-pairs rank-biserial r | (W₊ − W₋)/(W₊ + W₋) | bootstrap 百分位；另报 Hodges-Lehmann 中位差 |
| 单因素/Welch ANOVA | η²、ω² | η² = SS_between/SS_total；ω² = (SS_b−(k−1)MS_w)/(SS_t+MS_w) | 点估计（η² 未给 CI，报告中注明） |
| Kruskal-Wallis | ε² | ε² = H/(N−1) | 点估计 |
| 相关/Pearson | r | — | Fisher z：tanh(atanh(r) ± 1.96/√(n−3)) |
| 相关/Spearman | ρ | — | Fisher z 近似 |
| 列联表 | Cramér's V | V = √(χ²/(n·(min(r,c)−1)))；2×2 附 OR | 点估计 |

## 解释阈值（仅作参考，务必看 CI 与实际意义）

| 效应量 | 小 | 中 | 大 |
|---|---|---|---|
| Cohen's d / Hedges' g | 0.2 | 0.5 | 0.8 |
| Cohen's d_z | 0.2 | 0.5 | 0.8 |
| rank-biserial r | 0.1 | 0.3 | 0.5 |
| Pearson r / Spearman ρ | 0.1 | 0.3 | 0.5 |
| η² / ε² | 0.01 | 0.06 | 0.14 |
| Cramér's V（2×2） | 0.1 | 0.3 | 0.5 |

> ⚠️ 阈值是惯例而非定律：小效应在临床上可能很重要，大效应在小样本中 CI 可能很宽。
> **必须同时报告效应量 + 95% CI + 样本量**，不要只凭 p 值或阈值判断。

## 置信区间与多重比较

- 主效应 CI 为双侧 95%。
- 多组/多结局：同时报告**原始 p** 与**校正后 p**（Tukey HSD / Holm），不把原始 p 当结论。
- 多重比较校正只调整 p 值/CI 的结论，不改变效应量点估计；解释时以校正后 p 为准。

## 报告模板（中英文）

**中文**：`检验：t(58) = −2.24，p = 0.029；Hedges' g = −0.57（95% CI −1.09 ~ −0.05）；均值差 = −6.49（95% CI −12.3 ~ −0.68）。`

**English**：`t(58) = −2.24, p = 0.029; Hedges' g = −0.57 (95% CI −1.09 to −0.05); mean difference = −6.49 (95% CI −12.3 to −0.68).`
