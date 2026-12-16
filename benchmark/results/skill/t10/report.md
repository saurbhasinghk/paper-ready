# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t10_categorical_fisher\data.csv` · 生成时间：2026-12-16 18:22:47

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t10_categorical_fisher\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t10'
```

## 0. 结论速览

- **设计类型**：分类变量列联表分析
- **主检验**：Fisher's exact test → OR = 0.0278, p = 0.005
- **效应量**：Cramér's V = 0.704（95% CI NA）
- **统计结论**：α = 0.05 水平下，两变量关联有统计学意义。

## 1. 数据画像

- 样本量：20 行 × 2 列；重复行：16 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| treatment | categorical | 0 | 2 类；A:10, B:10 |
| response | categorical | 0 | 2 类；No:11, Yes:9 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：两个分类变量列联表（treatment × response，n = 20，2×2），双侧检验，α = 0.05
- 2×2 表最小期望频数 4.50 < 5 → Fisher 精确检验（双侧）；效应量 Cramér's V；附 OR。
- 多重比较：单次主检验，无需校正。

### 前提检查
- 最小期望频数：4.5；期望频数 < 5 的格子占比：0.5

## 3. 统计结果

**列联表（频数）**

| 行 \ 列 | A | B |
|---|---:|---:|
| No | 2 | 9 |
| Yes | 8 | 1 |

- **主检验**：Fisher's exact test，OR = 0.0278, p = 0.005（α = 0.05，双侧）
- **效应量**：Cramér's V = 0.704（95% CI NA）；OR = 0.0278

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t10\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t10\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t10\figure1.svg`
- 图注：图 1. treatment 与 response 的构成比比较（柱内标注组内百分比与样本量；n = 20）。Fisher's exact test：p = 0.005；Cramér's V = 0.704。

### 图表自检

| 检查项 | 结果 | 说明 |
|---|---|---|
| 矢量输出 PDF/SVG | ✅ 通过 | figure1.pdf / figure1.svg |
| PNG 300 dpi | ✅ 通过 | figure1.png @300dpi |
| 字号 ≥ 7 pt | ✅ 通过 | 最小字号 7.5 pt |
| 色盲友好配色（Okabe-Ito） | ✅ 通过 | 使用 Okabe-Ito 调色板 |
| 展示个体数据点 | ➖ 不适用 | 该图形类型不适用 |
| 误差线含义写明 | ➖ 不适用 | 该图形类型无误差线 |
| 标注样本量 n | ✅ 通过 | 坐标轴 / 图注含 n |
| 坐标轴含单位 | ✅ 通过 | 已提供单位 |
| 无文字重叠 | ✅ 通过 | 未检出文字边界框重叠 |
| 去除顶部/右侧边框 | ✅ 通过 | top/right spines removed |

**自检合规率：100%**（通过 8 / 提醒 0 / 未通过 0 / 不适用 2）

## 5. 可直接写入论文的文字

### 方法（中文）

使用 Python 3（SciPy）进行列联表分析。分类变量以频数与构成比表示；根据期望频数选择 Fisher's exact test，效应量为 Cramér's V。双侧检验，α = 0.05。

### 结果（中文）

列联表分析（treatment × response，n = 20）显示：OR = 0.0278, p = 0.005，Cramér's V = 0.704；在 α = 0.05 水平下，两变量关联有统计学意义。

### Methods (English)

Contingency table analysis was performed in Python 3 (SciPy). Categorical variables are presented as counts and proportions; Fisher's exact test was used according to expected cell counts, with Cramér's V as the effect size. Tests were two-sided with α = 0.05.

### Results (English)

Contingency table analysis (treatment × response, n = 20): OR = 0.0278, p = 0.005, Cramér's V = 0.704; at α = 0.05, the association was statistically significant.

## 6. 审稿人视角自查

| 自查项 | 状态 | 说明 |
|---|---|---|
| 报告了效应量与置信区间 | ⚠️ | 部分非参数效应量仅有 bootstrap CI 或暂缺 CI，解释时需谨慎 |
| 报告了前提检查（正态性/方差齐性） | ✅ | 见第 2 节 |
| 多重比较已校正（如适用） | ✅ | 见第 3 节 |
| 报告了各组样本量 n | ✅ | 见第 1、3 节 |
| 未把“统计学显著”等同于“效应大/重要” | ✅ | 请结合效应量与实际意义解读 |
| 展示了个体数据点 | ⚠️ | 图中散点展示单个样本 |
| 明确误差线含义 | ✅ | 图注写明 均值 ± 标准差 |

### 局限与注意事项

- 无额外提醒。

## 7. 复现与溯源

- 结果文件：`results.json`（所有报告数字的唯一来源）
- 复现命令：

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t10_categorical_fisher\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t10'
```

- 数字溯源校验：8/8 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
