# paper-ready｜科研数据统计体检 + 投稿级作图

> **一句话**：输入一份实验数据表，一条命令输出「选对检验、报全指标、能投稿的图、可直接写进论文的中英文方法/结果段」的统计报告；每个数字都可溯源到 `results.json`。
>
> 作者：牛旭东 ｜ 版本：1.2.0 ｜ 领域：科研数据分析 / 统计规范 / 科研绘图 ｜ 作品链接：`https://github.com/saurbhasinghk/paper-ready`

**结论先行**：12 个统计陷阱任务、同模型同环境对照——paper-ready 自动评分 **120/120**；白板 Agent 119/120、简单 Prompt 120/120、GitHub 同领域 Top SKILL（K-Dense-AI/scientific-agent-skills，~6 万★，MIT）120/120（人工复核其 2 处首选检验有偏差，严格为 118/120）。更大的差距在成本与可审计：三组 LLM 臂平均 **60–171 万 token / 140–466 秒**/任务，本 Skill **0 LLM token / 6.3 秒**，且输出确定性可复算、数字溯源 100%、图表自检 10 项。

## 第一部分｜Must Have（必须提供）

### 一、好任务

#### 1.1 解决什么问题？

科研人员拿到实验数据后最常见的不是“不会算”，而是**很自信地算错**：方差严重不齐仍用 Student t（t02 中 p 从 0.00055 错成 0.057）、把同一批人的前后测当独立两组（t04 中 p 从 6e-6 错成 0.11）、多组两两 t 不校正、5 个结局挑原始 p<0.05 的报（t12 的 crp 原始 p=0.044，Holm 校正后 0.18）、偏态+离群点硬上 t（t03 假阳性）、n=3 强行下结论；同时普遍只报 p 不报效应量/CI，图缺单位/误差线/个体点。白板 Agent 能写对不少题，但每任务要 140 秒、60 万 token，且无数字一致性与图表自检机制。**适合**：做组间比较、相关、列联表、多结局分析的科研人员与研究生。

#### 1.2 具体任务是什么？

`benchmark/tasks/` 有 12 个可复测任务（`task.md` + `data.csv` + `expected.json` 标准答案，固定种子合成）：t01 基线；t02 方差不齐+样本量悬殊；t03 偏态+离群点；t04 配对前后测；t05 配对差值非正态；t06 三组+多重比较；t07 三组方差严重不齐；t08 三组偏态；t09 高杠杆离群点相关；t10 小样本 2×2 列联表；t11 每组 n=3；t12 5 个结局变量。每个任务只给自然用户口吻的 prompt（不泄露统计清单），按 10 项评分（选对检验 / 前提检查 / 效应量 / 95% CI / 描述统计+n / 关键数值一致 / 陷阱处理 / 出图 / 图表质量 / 局限声明）。

### 二、好作品

#### 2.1 实际做出了什么？

离线 Skill（Python 3.10+，仅 numpy/scipy/pandas/matplotlib/openpyxl，无需 API Key）：

```
paper-ready/
├── SKILL.md              # 工作流 + 决策表 + 9 条铁律
├── scripts/
│   ├── paper_ready.py    # 一条命令入口
│   ├── pr_stats.py       # 数据画像 + 前提检查 + 检验决策树 + 效应量/校正
│   ├── pr_figures.py     # 投稿级作图 + 10 项图表自动自检
│   ├── pr_report.py      # 报告与中英文段落
│   ├── pr_html.py        # HTML 报告
│   ├── pr_verify.py      # 报告数字 vs results.json 溯源校验
│   └── pr_util.py
├── references/           # 决策树、效应量、审稿人清单、图表规范
├── benchmark/            # 12 陷阱任务 + 4 臂对照 + 评分脚本
└── examples/demo/        # 一键示例
```

用法：`python scripts/paper_ready.py analyze --data data.csv --outdir out --unit mg`（加 `--group G --outcome Y` / `--paired-cols pre,post` / `--x-col X --y-col Y` / `--cat-cols A,B` / `--outcomes Y1,Y2,Y3`）。产物：`report.md`、`report.html`、`results.json`、`figure1.pdf/png/svg`；支持 `batch` 批处理、HC3 稳健标准误与 OLS/Logistic 回归。

![示例：两组独立样本比较](examples/demo/out/figure1.png)

#### 2.2 有什么好方法？

1. **透明决策树**而非“凭模型感觉”：Shapiro-Wilk + Brown-Forsythe Levene → Student/Welch t、配对 t、Wilcoxon、ANOVA/Welch ANOVA、Kruskal-Wallis、Pearson/Spearman、Fisher/卡方、多结局 Holm 全部固化在代码里，报告写出每一步判定理由。
2. **效应量+95% CI 强制随行**：Hedges' g、Cohen's d_z、rank-biserial r、η²/ω²/ε²、Cramér's V；非参数/小样本用 bootstrap CI。
3. **事后比较与多重校正**：Tukey HSD、pairwise Welch t + Holm、Dunn + Holm、跨结局 Holm，同时给原始 p 与校正后 p。
4. **图表自检闭环**：Okabe-Ito 色盲友好、个体点、误差线、n、单位、字号≥7pt、文字重叠、边框、矢量 PDF/SVG + 300 dpi PNG，10 项自动审计写入报告。
5. **数字零幻觉**：文字只从 `results.json` 渲染，`pr_verify.py` 校验小数溯源（12/12 任务、331/331 个数字 100% 命中）。
6. **中英文可粘贴段落**：Methods/Results 中英双版本进论文。

### 三、好效果

#### 3.1 效果怎么样？

**协议**：12 任务 × 4 臂，同一模型/环境/提示词（`benchmark/arm_prompts.md`）；`skill` 臂按 SKILL.md 调用确定性 CLI，其余三臂由同一 base agent 子代理完成（[完整数据](benchmark/results/SUMMARY.md)，原始产物在 `benchmark/results/`）。

| Arm | 自动评分 /120 | 工程交付清单 | 平均 token/任务 | 平均耗时/任务 |
|---|---:|---:|---:|---:|
| 白板 Agent（不加载任何 SKILL） | 119（99.2%） | 32% | 59.7 万 | 139.7 s |
| 简单 Prompt（4 句话） | 120（100%） | 28% | 76.7 万 | 252.7 s |
| GitHub Top SKILL（K-Dense 两份 SKILL.md） | 120（100%）※ | 33% | 171.3 万 | 465.6 s |
| **paper-ready（本 Skill）** | **120（100%）** | **100%** | **0（本地脚本）** | **6.3 s** |

※ 人工复核：Top SKILL 在 t03（偏态+离群点仍以 Welch t 为主分析）与 t09（以 Pearson 为主分析，后经离群诊断改判）首选检验与期望路径不符，严格计 118/120；自动评分“提到关键词即得分”对 LLM 臂偏宽（见 3.3）。

**三组增益**

- **相比白板 Agent**：自动评分 +0.8 分（99.2%→100%，唯一失分 t06 缺局限声明）；**token 100% 节省、耗时 22×**；工程交付 32%→100%；12/12 结果确定性一致。
- **相比简单 Prompt**：统计质量同为 100%（强 base agent 已饱和）；**token 76.7 万→0、耗时 40×**；工程交付 28%→100%。
- **相比 GitHub 同领域 Top SKILL**：统计质量同为 120（人工严格复核 118→120）；**token 171.3 万→0、耗时 74×**；工程交付 33%→100%。它强在方法学指南（假设检查、效应量、APA 报告、出版级图原则），但仍是“文档指导+模型现场写代码”：需 pingouin/statsmodels/PyMC 等重依赖（本环境只能退化实现），缺确定性决策树、数字溯源、图表自动审计、中英文论文段落与机器可读结果。创新=把指南固化为**一条命令的确定性引擎 + 数字可溯源 + 10 项图表自检 + 双语句段 + 12 陷阱评测集**。

**个案**：t02 方差不齐（Control n=10 SD≈1；Drug n=40 SD≈6）：误用 Student t 得 p=0.057（错判不显著），正确 Welch t 得 t(46.3)=−3.71，p<0.001，Hedges' g=−0.68；白板/简单 Prompt 各耗 0.9/0.65M token，Skill 6 秒。

#### 3.2 亮点是什么？

1. **把统计规范变成可执行、可复算的工程资产**：同一输入永远同一输出（固定 bootstrap 种子），任何人重跑结果一致——LLM 自由发挥做不到。
2. **零幻觉**：报告数字 100% 来自 `results.json` 并由脚本校验；审稿人问“这个数怎么来的”，直接给复现命令。
3. **把“图表自检”量化**：10 项审计直接写进报告（12 任务平均合规 94.9%，无 fail；warn 均因任务未给单位）。
4. **极轻、零 API**：5 个 Python 依赖，无网络、无 Key。
5. **实证驱动**：12 个陷阱来自误用，有标准答案与自动判分；实验反过来改引擎。

#### 3.3 遗憾是什么？

- **自动评分饱和，区分度不足**：10 项机械指标上四条臂几乎都满分（仅 blank t06 少一句局限）；关键词匹配会高估 LLM 臂（Top SKILL 的 t03/t09 首选检验偏差被“提到即得分”掩盖）。真正稳定拉开差距的是**成本、确定性、可审计与交付完备度**，不是“能不能做对”。
- **覆盖设计有限**：支持常见组间比较/相关/列联表/多结局，含 OLS/二分类 Logistic 回归；不支持 Cox/生存、混合模型、重复测量(>2次)、多分类/有序 Logistic、贝叶斯、多重插补。
- **部分效应量 CI 为 bootstrap 近似**，η²/ε²/V 只给点估计。
- **Top SKILL 对照非其原生环境**（缺 pingouin/statsmodels/PyMC，用 scipy 近似），可能低估其真实表现。
- 尚未完成真实课题组/用户试用验证。

## 第二部分｜Nice to Have（鼓励提供）

### 四、行业研究与见贤思齐

同领域代表是 **K-Dense-AI/scientific-agent-skills**（60,701★，MIT，177 个技能）。仅取其 `statistical-analysis` 与 `scientific-visualization` 两份 SKILL.md 作对照（未复制代码；借鉴其“查前提→效应量+CI→APA 报告→出版级图”的方法学）。但它们仍是“说得多、执行靠模型”：同一输入结果不稳、无数字溯源、无机器可读图表审计、中文论文写作弱、重依赖难装——这些空白就是 paper-ready 的切口。

### 五、开发心得与失败尝试

- **真 bug**：Mann-Whitney 分支引用未定义的 `ci` → t03 直接崩溃；补 Welch 均值差 CI 修复。多分支决策树必须 12 任务全量回归。
- **统计细节**：Hedges' g 用正态近似 CI 时 t02 出现 p<0.001 但 g 的 CI 跨 0 → 改 bootstrap CI，CI 与 p 一致。
- **图表审计**：配对图灰线 `#7F7F7F` 被色板检查判 fail；相关/列联表本无误差线却被 warn → 引入 `na` 状态、连线改黑色半透明。
- **取舍**：放弃 statsmodels/pingouin，手写 Welch ANOVA、Dunn、Games-Howell、Holm；报告只从 JSON 渲染；评分用机械规则保证可复现，承认它只是代理指标。
- **评测纠偏**：第一版 `task.md` 把“要效应量+CI+前提检查”写进了任务本身（白板 Agent 被泄题）→ 改成自然用户口吻，让差异来自 Skill 而不是题目（`benchmark/arm_prompts.md` 留档）。

### 六、真实用户反馈

暂无。请在 GitHub / Gitee 评论区留反馈并附**玻尔学术码**：`8aifbchk`。有效反馈赠 10,000 光子，高质量赠 30,000 光子。

## 引用与致敬

- **原创**：决策树引擎、报告渲染与中英文段落、数字溯源校验、10 项图表自检、12 个陷阱任务与机械评分。
- **借鉴**：K-Dense-AI/scientific-agent-skills（MIT）的 `statistical-analysis`、`scientific-visualization` 的假设检查/效应量+CI/APA/出版级图审计思想（未复制代码）；Welch (1951)、Dunn (1964)、Holm (1979)、Hedges (1981)、Cohen (1988)、Tukey HSD、Okabe & Ito (2008) 色盲友好配色；SciPy/NumPy/pandas/Matplotlib；玻尔科研工坊提交模板与 kb-steward 范文。
- **声明**：无第三方闭源代码；测试数据由 `benchmark/gen_tasks.py` 固定种子合成，不含真实个人数据。
