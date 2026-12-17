---
name: paper-ready
description: >-
  科研数据统计体检 + 投稿级作图。输入 CSV/TSV/Excel 实验数据，自动完成数据画像、正态性/方差齐性等前提检查、
  统计检验决策树选型（Student/Welch t、配对 t、Wilcoxon 符号秩、单因素/Welch ANOVA、Kruskal-Wallis、
  Spearman/Pearson、OLS/Logistic 回归、Fisher 精确/卡方、跨结局 Holm 校正）、效应量与 95% 置信区间、事后两两比较（Tukey/Dunn/
  Holm）、Okabe-Ito 投稿级图表（含自动图表自检）以及可直接写入论文的中英文方法/结果段落；报告中每个数字
  都可追溯到 results.json，避免统计幻觉。适用于“帮我做统计检验 / 这组数据用什么检验 / 算效应量 / 画论文图 /
  审稿人挑错 / 多组比较 / 多重比较校正”等科研数据分析场景。
---

# paper-ready｜科研数据统计体检 + 投稿级作图

把“拿到实验数据 → 选对检验 → 报全指标 → 画能投稿的图 → 写出可放进论文的方法与结果段”做成一条可复现的流水线。
所有数字由脚本计算并写入 `results.json`，报告文字从 JSON 渲染，杜绝“统计幻觉”。

## 环境要求

- Python ≥ 3.10，依赖：`numpy`、`scipy`、`pandas`、`matplotlib`、`openpyxl`
- 安装：`pip install -e .`（推荐，安装后可直接运行 `paper-ready analyze ...`）；或 `pip install -r requirements.txt` 后运行 `python scripts/paper_ready.py analyze ...`
- 自测：`pip install -e ".[dev]" && pytest -q`
- 环境自检：`paper-ready doctor`；查看支持的设计：`paper-ready list-designs`
- 批量分析：`paper-ready batch --manifest manifest.json --outdir out`（JSON 数组或 `{"analyses": [...]}`）
- 无需 API Key、无需联网（生成本地文件）

## 何时使用

当用户说：帮我做统计检验 / 这组数据用什么检验 / 比较两组有没有差异 / 前后测分析 / 算 p 值、效应量、置信区间 /
画论文图 / 审稿人说统计有问题 / 多个结局怎么校正 等，都加载本 Skill。

## 工作流（5 步）

### 1. 先确认研究设计（最关键）

从用户描述或列名推断；**如果"独立还是配对 / 谁是主结局"不明确，必须先问用户**：

| 设计 | 识别要点 | 传参 |
|---|---|---|
| 两组独立样本 | 一个分组列（2 水平）+ 一个数值列 | `--group G --outcome Y` |
| 多组独立样本 | 一个分组列（≥3 水平）+ 一个数值列 | `--group G --outcome Y`（自动） |
| 配对设计（宽表） | 同一受试者两次测量两列（前/后、t0/t1、pre/post） | `--paired-cols PRE,POST` |
| 配对设计（长表） | 受试者 ID 列 + 条件/时间列 + 结局列 | `--subject-col ID --condition-col TIME --outcome Y` |
| 双变量相关 | 两列连续变量 | `--x-col X --y-col Y` |
| 线性回归（OLS） | 一个连续结局 + 一个或多个连续预测变量 | `--design linear_regression --outcome Y --predictors X1,X2`（异方差可选 `--robust-se hc3`） |
| Logistic 回归 | 一个二分类结局 + 一个或多个预测变量 | `--design logistic_regression --outcome Y --predictors X1,X2`（可用 `--event-level` 指定事件；异方差可选 `--robust-se hc3`） |
| 分类列联表 | 两列分类变量 | `--cat-cols A,B` |
| 多结局比较 | 一个分组列 + 多个数值结局列 | `--group G --outcomes Y1,Y2,Y3` |

有单位时务必加上 `--unit`（会写进图轴与图注）；可用 `--title` 设置报告标题。

### 2. 运行一条命令

```bash
python scripts/paper_ready.py analyze \
  --data <数据文件.csv> --outdir <输出目录> \
  [--group 分组列 --outcome 结局列] [--paired-cols 列A,列B] \
  [--x-col X --y-col Y] [--cat-cols A,B] [--outcomes Y1,Y2,Y3] \
  [--unit 单位] [--title "标题"] [--alpha 0.05] [--no-figures] [--redact-paths]
```

脚本会按固定决策树自动选检验，不需要你手算：

| 条件（前提检查结果） | 选用的检验 | 效应量 | 事后比较 |
|---|---|---|---|
| 2 独立组，正态 + 方差齐 | Student t | Hedges' g + 95% CI | — |
| 2 独立组，正态 + 方差不齐/无法判定 | Welch t | Hedges' g + 95% CI | — |
| 2 独立组，任一非正态/小样本 | Mann-Whitney U（附 Welch t 敏感性分析） | rank-biserial r + bootstrap CI | — |
| 配对，差值正态 | 配对 t | Cohen's d_z + 95% CI | — |
| 配对，差值非正态 | Wilcoxon 符号秩（附 Hodges-Lehmann） | matched-pairs rank-biserial r | — |
| ≥3 组，正态 + 方差齐 | 单因素 ANOVA | η²、ω² | Tukey HSD |
| ≥3 组，正态 + 方差不齐 | Welch ANOVA | η²、ω² | pairwise Welch t + Holm |
| ≥3 组，非正态 | Kruskal-Wallis | ε² | Dunn + Holm |
| 两个连续变量 | 正态→Pearson；否则→Spearman（另一个作敏感性分析） | r/ρ + Fisher z CI | — |
| 线性回归（OLS） | 连续结局 + 预测变量 | 各系数 β + 95% CI、p；整体 F、R²、调整 R²；可选 HC3 稳健 SE/Wald | —（单个模型；VIF/残差诊断） |
| Logistic 回归 | 二分类结局 + 预测变量 | 各系数 β、OR + 95% CI、p；整体 LR χ²、McFadden 伪 R²、AUC；可选 HC3 稳健 SE/Wald | —（单个模型；VIF/EPV/分离诊断） |
| 2×2 且最小期望频数 <5 | Fisher 精确检验 | Cramér's V、OR | — |
| 列联表其他 | Pearson 卡方（不做 Yates 校正） | Cramér's V | — |
| 多结局 | 各结局分别按独立组决策树；跨结局 Holm 校正 | 各结局效应量 | — |

### 3. 读产物并检查

输出目录会包含：

- `report.md` / `report.html`：数据画像、检验选择路径、前提检查、结果、图表与自检、中英文 Methods/Results 段落、审稿人自查、复现命令（HTML 为离线单文件，内嵌图）
- `results.json`：所有数字的唯一来源（含假设检验、效应量、CI、描述统计、溯源校验结果）
- `figure1.pdf` / `figure1.png`（300 dpi）/ `figure1.svg`：投稿级图

必须打开 `report.md` 检查：
1. **第 2 节 前提检查** 与 **判定路径** 是否符合你的研究设计；
2. **caveats / warnings**（小样本、离群点、方差、多重比较等）；
3. **图表自检** 是否有 ⚠️/❌（无单位、缺 n、文字重叠等）。

### 4. 向用户汇报（固定格式）

```
结论：<一句话：在 α=0.05 下，主检验是什么、p 多少、效应量多少、是否显著>
检验：<检验名>，<统计量(df)>，p = ...
效应量：<效应量名> = ...（95% CI [...]）
样本：<各组 n>，<mean ± SD 或 median [IQR]>
图：<path>
注意：<至少一条来自 caveats 的局限/提醒>
```

**只引用 `results.json` 里的数字**；用户追问或需要改设计时，改参数重新运行脚本，不手改报告。

### 5. 遇到不支持的设计

本 Skill 支持上表的设计（含 OLS 与二分类 Logistic 回归）；若用户需要 Cox 回归/生存分析、重复测量混合模型、
多分类/有序 Logistic、贝叶斯、多重插补、倾向性评分等：明确说明超出范围，不要用 t 检验硬凑；
可给出 R/Python 方案建议。

## 铁律（不可违反）

1. **不跳过前提检查**：任何两组/多组比较必须先看正态性与方差齐性（脚本已内建，汇报时要提及）。
2. **不只报 p 值**：必须同时报效应量 + 95% CI + 各组 n；不把 `p ≥ 0.05` 说成“两组相同/没有差异”，
   正确说法是“未发现统计学显著差异（不等于证明无差异）”。
3. **多重比较必须校正**：多组事后比较、多结局必须校正（Tukey / Holm），同时报告原始 p 与校正后 p；
   主结局应在分析前指定，禁止事后挑显著的结局（p-hacking）。
4. **小样本谨慎**：任一组 n < 10 必须提示“检验功效低、CI 不稳定”，n = 3 绝不能下强结论。
5. **离群点不擅自删除**：报告并说明；若敏感，用非参数/稳健方法做敏感性分析。
6. **相关不等于因果**：横断面相关不得写“导致/引起”。
7. **数字零幻觉**：报告与回答中的数字必须来自 `results.json`（`traceability.rate` 应为 1.0）。
8. **图表规范**：个体数据点必须展示；误差线含义必须写明（均值 ± SD 或中位数 [IQR]）；轴标签含单位；
   色盲友好 Okabe-Ito 调色板；输出矢量 PDF/SVG + 300 dpi PNG；字号 ≥ 7 pt。

## 常见问法 → 命令速查

| 用户说 | 命令参数 |
|---|---|
| “比较 treatment 和 control 的 score” | `--group treatment --outcome score` |
| “A/B/C 三组有没有差异” | `--group dose --outcome yield`（自动 ANOVA/Welch/KW） |
| “同一批人前后测” | `--paired-cols pre,post` 或长表 `--subject-col id --condition-col time --outcome y` |
| “x 和 y 相关吗” | `--x-col x --y-col y` |
| “用 x1、x2 预测 y” | `--design linear_regression --outcome y --predictors x1,x2`（异方差加 `--robust-se hc3`） |
| “用 x1、x2 预测二分类结局 y” | `--design logistic_regression --outcome y --predictors x1,x2`（`--event-level` 指定阳性；异方差加 `--robust-se hc3`） |
| “男女患病率有差异吗” | `--cat-cols sex,disease` |
| “这几个指标两组间有差异吗” | `--group group --outcomes y1,y2,y3` |
| 不知道参数 | 先 `--design auto`（仍需能推断出列）；报错时按提示补参数 |

## 参考文档

- `references/test_selection.md`：决策树细节、公式与常见误用
- `references/effect_sizes.md`：效应量/CI 公式与解释阈值
- `references/reporting_checklist.md`：审稿人视角 12 条自查
- `references/figure_style.md`：投稿级图表规范

## 设计说明与边界

- 所有 p 值、统计量、效应量、CI 均由 SciPy 函数与本 Skill 内公式计算，结果写入 `results.json`；
  报告文字由 `pr_report.py` 仅从 `results.json` 渲染，`pr_verify.py` 会校验文字中的小数数字 100% 可溯源。
- 不支持的：Cox/生存分析、混合模型、多分类/有序 Logistic、贝叶斯、缺失值多重插补；这些请使用 statsmodels/R 等专业工具。
- OLS 与 Logistic 回归均支持 `--robust-se hc3`（HC3 异方差稳健标准误 + 稳健 Wald 检验；经典推断保留在 `classical_*` 字段）。
- Logistic 可用 `--event-level` 显式指定事件/阳性类别；回归会报告原始行数、完整案例数与排除行数，非数值预测变量不再被静默剔除。
- 方法学参考：Welch (1951) Welch ANOVA；Dunn (1964) Dunn's test；Holm (1979) Holm correction；
  Tukey HSD（SciPy `tukey_hsd`）；Hedges' g；Okabe & Ito (2008) 色盲友好配色。详见 README 引用与致敬。
