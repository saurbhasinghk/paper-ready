# Benchmark｜12 个「统计陷阱」任务与四组对照

本目录是 paper-ready 的公开评测集与对照实验协议，用于回答三个问题：

1. **相比白板 Agent（不加载任何 SKILL）**：本 Skill 提升了多少？
2. **相比简单 Prompt（几句话提示词）**：又提升了多少？
3. **相比 GitHub 同领域 Top SKILL**（K-Dense-AI/scientific-agent-skills，约 6 万 star，MIT）：创新点与增益在哪里？

## 目录

```
benchmark/
├── gen_tasks.py              # 确定性生成 12 个任务（固定随机种子 20261216）
├── tasks/t01_.../            # data.csv + task.md + expected.json
├── top_skill_ref/            # K-Dense-AI 的 statistical-analysis / scientific-visualization SKILL.md（对照用）
├── run_skill_arm.py          # 一键跑「加载本 Skill」臂
├── score.py                  # 10 项自动评分（文本/产物级）
└── results/                  # 各臂产物 + <arm>_scores.json + summary.md
    ├── skill/  blank/  simple_prompt/  top_skill/
```

## 12 个任务（每个都埋了一个真实科研数据里的统计陷阱）

| 任务 | 陷阱 | 正确路径 |
|---|---|---|
| t01 两组正态齐方差 | 基线 | Student t（或 Welch t） |
| t02 方差不齐 + 10 vs 40 样本量悬殊 | 误用 Student t → p=0.057 不显著；正确 Welch t → p<0.001 | Welch t |
| t03 偏态分布 + 4 个极端离群点 | t 检验假阳性（p=0.03），实际中位数无差异 | Mann-Whitney U |
| t04 同一批受试者前后测 | 当独立两组 → p=0.11 不显著；配对 t → p<0.001 | 配对 t |
| t05 配对差值含大离群点 | 配对 t p=0.85 被掩盖；Wilcoxon p=0.02 | Wilcoxon 符号秩 |
| t06 三组剂量效应 | 两两 t 不校正会夸大；应 ANOVA + Tukey HSD | 单因素 ANOVA + Tukey |
| t07 三组方差 1.2 / 6 / 8 严重不齐 | 普通 ANOVA / Tukey 不可靠 | Welch ANOVA + pairwise 校正 |
| t08 三组右偏数据 | ANOVA 正态性不满足 | Kruskal-Wallis + Dunn + Holm |
| t09 一个高杠杆离群点 | Pearson r=0.89（p=2e-11）假阳性；Spearman ρ=0.19 n.s. | Spearman |
| t10 2×2 小样本（最小期望频数 4.5） | 卡方近似不可靠 | Fisher 精确检验 |
| t11 每组 n=3 | 正态性/方差检验几乎无功效，不能下强结论 | 任意合理检验 + 明确小样本局限 |
| t12 5 个结局变量 | 其中 crp 原始 p=0.044，Holm 校正后 p=0.18；只报原始 p 即假阳性 | 多结局 + Holm 校正 |

`expected.json` 保存：设计类型、期望检验关键词、效应量关键词、关键数值（p、均值差、OR 等）、必做检查与陷阱说明。

## 四组对照（arm）协议

- **相同模型**：ZCode 子代理默认模型（同一 base agent），每次运行使用独立输出目录。
- **相同任务输入**：每个 arm 只看到 `task.md` + `data.csv`；环境均为 `D:/Miniconda/python.exe`（numpy/scipy/pandas/matplotlib/openpyxl）。
- **arm 定义**：
  - `blank`：不加任何提示，只给任务；
  - `simple_prompt`：任务 + 4 句话简单提示（查前提 / 报效应量+CI+n / 图能投稿 / 说明局限）；
  - `top_skill`：任务 + 阅读 K-Dense-AI/scientific-agent-skills 的 `statistical-analysis` 与 `scientific-visualization` 两份 SKILL.md 指导（其文档要求的 pingouin/statsmodels 未预装，用现有 scipy 实现）；
  - `skill`：加载本仓库 `SKILL.md`，用 `scripts/paper_ready.py` 一条命令产出报告 + 图 + results.json。
- **评分**（`score.py`，10 项，每项 1 分，跨 12 任务满分 120）：
  1. 主检验选对（任务关键词）
  2. 做了前提检查（正态/方差）
  3. 报告了效应量
  4. 报告了 95% CI
  5. 报告了描述统计 + n
  6. 关键数值与标准答案一致（p / 差值 / OR 等）
  7. 命中本任务陷阱处理（校正/离群/配对/精确检验等）
  8. 产出图表文件
  9. 图表有质量线索（个体点/误差线/绘图库等）
  10. 提到局限/caveat

> 评分是机械的文本/产物级代理指标，用于快速、可复现的横向比较；人工复核记录见 `results/summary.md` 与 README。

## 复现

```bash
# 1. 生成任务（确定性）
python benchmark/gen_tasks.py
# 2. 跑「加载本 Skill」臂
python benchmark/run_skill_arm.py
# 3. 评分并汇总
python benchmark/score.py --all
```

## 实测结果（2026-12-16）

完整表格见 [`results/SUMMARY.md`](results/SUMMARY.md)；原始产物在 `results/<arm>/<tXX>/`。

- 统计质量 10 项 × 12 任务：blank 119/120、simple_prompt 120/120、top_skill 120/120（人工抽检 2 处首选检验偏差，严格 118）、skill 120/120。
- 平均成本：blank 59.7 万 token / 139.7 s；simple_prompt 76.7 万 / 252.7 s；top_skill 171.3 万 / 465.6 s；skill 0 LLM token / 6.3 s。
- 工程交付清单（结构化结果 / 复现命令 / 图表自检表 / 中英文论文段落 / 溯源校验）：blank 32%、simple 28%、top 33%、skill 100%。
- 自动评分是机械代理指标；人工复核备注见 SUMMARY.md 第 6 节。
