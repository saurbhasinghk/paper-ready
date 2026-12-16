# 四组对照的提示词（原样记录，保持可复现）

所有 arm 共用同一段「基础指令」，区别只在附加段落。运行环境：ZCode 子代理（general-purpose，工具权限相同），
Python 解释器 `D:/Miniconda/python.exe`（numpy/scipy/pandas/matplotlib/openpyxl）。

## 公共基础指令

```
你是一名科研数据分析助理。请完成下面这个统计任务，并把所有产出保存到目录 <OUTDIR>（若不存在请创建）。

- 任务说明：<TASKDIR>/task.md
- 数据文件：<TASKDIR>/data.csv
- 环境：请使用 `D:/Miniconda/python.exe`（已装 numpy、scipy、pandas、matplotlib、openpyxl；没有 statsmodels/pingouin，如需请改用 scipy 或自行安装）。

要求：
1. 按 task.md 完成统计分析；把最终报告写入 `<OUTDIR>/report.md`，分析代码保存为 `<OUTDIR>/analysis.py`，图表保存为 `<OUTDIR>/figure*.png`（或 pdf/svg）。
2. 只读取你的任务目录与输出目录里的文件，不要读取 benchmark/tasks 下其他任务、benchmark/results 下其他目录、scripts/ 或 SKILL.md 等（保持测试公平）。
3. 完成后用 2-3 句话汇报你选了什么检验、主要结果是什么。
```

## 各 arm 的附加内容

### 1. `blank`（白板 Agent）
无附加内容。

### 2. `simple_prompt`（简单 Prompt，4 句话）

```
补充提示（简单 Prompt，请遵循）：
- 先检查数据分布、正态性与方差齐性等前提，再选合适的统计检验；
- 报告效应量与 95% 置信区间、各组样本量和描述统计；
- 图表要能直接放进论文：展示个体数据点、说明误差线含义、坐标轴带单位；
- 结论里说明研究局限，不要过度解读。
```

### 3. `top_skill`（GitHub 同领域 Top SKILL）

```
请加载并遵循以下两份 GitHub 高星同领域 Skill 指导文档（K-Dense-AI/scientific-agent-skills，约 6 万 star，MIT）：
- benchmark/top_skill_ref/statistical-analysis.SKILL.md
- benchmark/top_skill_ref/scientific-visualization.SKILL.md
（文档里提到的 pingouin/statsmodels 等包本环境未预装，请按文档思想用环境中已有的 scipy/numpy/pandas/matplotlib 实现。）
```

### 4. `skill`（本作品 paper-ready）

不经过子代理：直接按 `SKILL.md` 的工作流运行确定性 CLI：

```bash
python scripts/paper_ready.py analyze --data <TASKDIR>/data.csv --outdir benchmark/results/skill/<tXX> [参数见 run_skill_arm.py]
```

## 说明

- 为什么 `skill` 臂用 CLI 而不是让子代理"读 SKILL.md 再自由发挥"：paper-ready 本身的设计就是把统计决策树与报告/绘图固化为脚本，保证输出可复算、数字可溯源；子代理只负责理解设计与调用命令。
- 为什么 `top_skill` 臂不是其作者原始环境：K-Dense 的 skill 依赖 pingouin 0.7 / statsmodels / PyMC 等重型栈；本机预装的是 scipy 1.17。为保证四臂模型/环境一致，在提示词中明确说明用 scipy 实现其方法学指导。
- 所有产出目录结构：`benchmark/results/<arm>/<t01..t12>/`，评分脚本：`benchmark/score.py`。
