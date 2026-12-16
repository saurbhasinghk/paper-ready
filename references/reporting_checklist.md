# 审稿人视角自查清单（reporting_checklist）

每次输出报告前逐条检查（`report.md` 第 6 节自动显示部分结果）。

## 必查 8 条

1. **研究设计是否说清**：独立/配对、组数、样本量 n、结局变量与单位。
2. **前提检查是否做了并报告**：正态性（Shapiro-Wilk）与方差齐性（Brown-Forsythe Levene）；小样本/无法检验要说明。
3. **检验选择是否有理由**：为什么用 Student t / Welch t / Mann-Whitney / Welch ANOVA / Kruskal-Wallis / Spearman / Fisher。
4. **效应量 + 95% CI**：每个主检验/主结局都要有；不能只报 p。
5. **描述统计**：各组 n、mean ± SD（或 median [IQR]）；离群点数量/处理方式。
6. **多重比较**：多组事后比较、多结局必须校正，同时报告原始 p 与校正后 p；主结局是否预先指定。
7. **结论措辞**：p≥0.05 只能说“未发现统计学显著差异”，不能说“无差异/相同”；显著 ≠ 重要；相关 ≠ 因果。
8. **局限**：样本量、前提、设计缺陷、外推性。

## 加分项

- 敏感性分析（如非参数 vs 参数结果并列）。
- 报告检验统计量与自由度：t(df)、F(df1, df2)、H(df)、χ²(df)、U、W。
- 保留可复现资产：`results.json`、分析命令、数据画像、图表文件。
- 多结局同时列出所有结局，不选择性报告。

## 图表 10 条自检（由 `pr_figures._audit_and_save` 自动打分）

- [ ] 矢量输出 PDF/SVG + 300 dpi PNG
- [ ] 字号 ≥ 7 pt
- [ ] 色盲友好（Okabe-Ito）
- [ ] 展示个体数据点（非仅柱状）
- [ ] 误差线含义写明（均值 ± SD / 中位数 [IQR]）
- [ ] 标注样本量 n
- [ ] 坐标轴含单位
- [ ] 无文字重叠
- [ ] 去除顶部/右侧边框
- [ ] 图注自洽、可独立读懂（图题、n、检验名、p、效应量）

## 常见审稿意见 → 修复动作

| 审稿意见 | 修复 |
|---|---|
| “should use Welch's t-test / variance not equal” | 重跑：决策树会自动选 Welch t；报告方差检验结果 |
| “multiple comparisons not corrected” | 多组用 Tukey HSD / Holm；多结局跨结局 Holm |
| “report effect sizes and CIs” | 见 `effect_sizes.md`，附 CI |
| “n=3 too small, no normality test” | 明示局限、不夸大、报 CI；考虑补数据 |
| “outlier drives the result” | 展示散点、报告离群点、Spearman/稳健敏感性分析 |
| “significant ≠ meaningful” | 加效应量+CI 解释，避免只用“显著”措辞 |
