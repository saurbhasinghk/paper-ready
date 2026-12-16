# 检验选择决策树与前提检查（test_selection）

> 由 `scripts/pr_stats.py` 实现；本文件供人工核对/审稿时查阅。

## 1. 先看设计

1. **两组独立样本**：分组列 2 个水平，不同受试者。
2. **多组独立样本**：分组列 ≥3 个水平。
3. **配对样本**：同一受试者两次测量（pre/post、t0/t1、干预前后）。
4. **相关**：两列连续变量，无分组。
5. **列联表**：两列分类变量。
6. **多结局**：一个分组 + 多个结局（每个结局按独立组决策树，最后跨结局 Holm 校正）。

> 常见错误：把配对样本当独立两组（损失配对信息、功效大降）；把多组拆成多次两组 t 检验（假阳性膨胀）。

## 2. 前提检查

- **正态性**：Shapiro-Wilk（3 ≤ n ≤ 5000）；n > 5000 用 D'Agostino K²；n < 3 无法检验 → 按不满足处理并提示。
- **方差齐性**：Brown-Forsythe（中位数中心 Levene 检验）。对偏态/离群更稳健。
- 读结果时注意：
  - n 很小（< 10/组）时正态性检验功效低，p > 0.05 不代表一定正态 → 加小样本提示；
  - 大样本时 Shapiro 对微小偏离也显著 → 看 QQ/直方图与稳健性（本 Skill 附敏感性分析）。

## 3. 决策表

| 设计 | 前提 | 主检验 | 效应量 | 事后比较 / 多重校正 |
|---|---|---|---|---|
| 2 组独立 | 正态 + 方差齐 | Student t（`ttest_ind(equal_var=True)`） | Hedges' g（bootstrap 95% CI） | 单次无需校正 |
| 2 组独立 | 正态 + 方差不齐/未知 | Welch t（`ttest_ind(equal_var=False)`） | Hedges' g | 单次无需校正 |
| 2 组独立 | 至少一组非正态/无法判定 | Mann-Whitney U（`mannwhitneyu`） | rank-biserial r（bootstrap CI） | 附 Welch t 敏感性分析 |
| 配对 | 差值正态 | 配对 t（`ttest_rel`） | Cohen's d_z（bootstrap CI） | 附 Wilcoxon 敏感性分析 |
| 配对 | 差值非正态 | Wilcoxon 符号秩（`wilcoxon`） | matched-pairs rank-biserial r + Hodges-Lehmann | 附配对 t 敏感性分析 |
| k≥3 组 | 正态 + 方差齐 | 单因素 ANOVA（`f_oneway`） | η²、ω² | Tukey HSD（FWER 控制） |
| k≥3 组 | 正态 + 方差不齐 | Welch ANOVA（Welch 1951） | η²、ω² | pairwise Welch t + Holm（Games-Howell 思路） |
| k≥3 组 | 非正态 | Kruskal-Wallis（`kruskal`） | ε² = H/(N−1) | Dunn 检验 + Holm |
| 相关 | 两变量正态 | Pearson r（Fisher z 95% CI） | r | 附 Spearman |
| 相关 | 任一方非正态/无法判定 | Spearman ρ（Fisher z 近似 CI） | ρ | 附 Pearson |
| 列联表 2×2 | 最小期望频数 < 5 | Fisher 精确检验（双侧） | Cramér's V、OR | — |
| 列联表其他 | 期望频数足够 | Pearson χ²（`correction=False`） | Cramér's V | — |
| 多结局 | 各结局自行判定 | 各结局独立决策树 | 各结局效应量 | 跨结局 Holm（同时报告原始/校正 p） |

## 4. 多次比较校正

- **Holm-Bonferroni**（默认，FWER）：`p_(i) 排序后 × (m − i + 1)`，单调化并截断到 1。
- **Tukey HSD**：所有两两比较，内置 FWER 控制（`scipy.stats.tukey_hsd`）。
- **BH-FDR**：`bh_adjust` 已实现，供自定义脚本使用（CLI 默认 Holm，更保守）。

## 5. 常见误用（审稿人最爱挑）

1. 只做 Shapiro 不查方差齐，直接 Student t（应优先 Welch t / 或展示方差检验）。
2. 多组做多次 t 检验不校正。
3. 多结局只报最显著那个（p-hacking）。
4. 把 `p > 0.05` 写成“无差异 / 相同”（应为“未发现统计学显著差异”）。
5. 不知道"配对"就用独立样本检验。
6. 看到离群点就删；或对偏态数据硬用均值±SD 和 t 检验。
7. 只报 p，不报效应量、CI、样本量。
8. 相关性写成因果。
9. 把统计显著当作“效应大/临床重要”。
10. n=3 做正态性/方差检验后强行下结论。
