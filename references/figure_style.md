# 投稿级图表规范与自检（figure_style）

`scripts/pr_figures.py` 按以下规则生成图并自动审计。

## 规范

| 项目 | 规则 |
|---|---|
| 输出 | `figure1.pdf`（矢量，字体嵌入 Type 42）、`figure1.svg`（文字保留为 text）、`figure1.png`（300 dpi） |
| 尺寸 | 单栏约 3.2–3.5 in（~89 mm）；多组按组数加宽，最大 7.2 in（183 mm 双栏） |
| 字体 | Microsoft YaHei / SimHei / DejaVu Sans 回退；正文 8–8.5 pt，刻度 ≥ 7.5 pt（≥ 7 pt 硬指标） |
| 配色 | Okabe-Ito 8 色（`#0072B2 #D55E00 #009E73 #CC79A7 #E69F00 #56B4E9 #000000 #F0E442`），色盲友好 |
| 数据点 | 始终展示个体样本（抖动散点），不只画柱子 |
| 误差线 | 写明含义：**均值 ± 标准差**（参数路径）或 **中位数 [IQR]**（非参数路径），图注注明 |
| 坐标轴 | 去除顶部/右侧边框；轴标签含单位（如 `cortisol (nmol/L)`）；刻度里标注每组 n（如 `Control\n(n=30)`） |
| 标注 | 图标题 loc="left" 写出检验名 + p + 效应量，避免遮挡数据 |
| 配对图 | 同一受试者两点连线（灰色半透明）+ 组均值/误差线 |
| 多组图 | 点图 + 均值 ± SD；事后显著比较写进图注 |
| 相关图 | 散点 + 最小二乘直线；图注注明“相关不等于因果” |
| 列联表 | 100% 堆叠柱 + 柱内标注百分比与 n，图例在右侧 |

## 自动自检（10 项）

`results.json → figure.audit` 与 `report.md` 第 4 节：

1. 矢量输出 PDF/SVG
2. PNG 300 dpi
3. 字号 ≥ 7 pt
4. 色盲友好配色（Okabe-Ito）
5. 展示个体数据点
6. 误差线含义写明
7. 标注样本量 n
8. 坐标轴含单位（没提供 `--unit` 会给 ⚠️ 提醒）
9. 无文字重叠（matplotlib renderer 边界框两两相交检测）
10. 去除顶部/右侧边框

合规率 = 通过 /（通过 + 提醒 + 未通过）。正常使用 `--unit` 时应为 100%。

## 口径与引用

- Okabe, M. & Ito, K. (2008). Color universal design (CUD): How to make figures and presentations that are friendly to colorblind people.
- 字体嵌入、PDF Type 42 与去除边框等属通用出版规范；Nature 系列单/双栏宽度（89/183 mm）为常用经验值，投稿前请以目标期刊最新 Author Guidelines 为准（本 Skill 不替代期刊格式校对）。
