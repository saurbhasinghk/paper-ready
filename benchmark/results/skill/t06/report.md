# 统计分析报告

> 由 **paper-ready v1.0.0** 生成 · 输入文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t06_three_group_anova\data.csv` · 生成时间：2026-12-16 18:22:30

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t06_three_group_anova\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t06' --unit kg
```

## 0. 结论速览

- **设计类型**：多组独立样本比较
- **主检验**：One-way ANOVA (Fisher) → F(2, 51) = 9.31, p < 0.001
- **效应量**：eta squared (η²) = 0.267（95% CI NA）
- **统计结论**：α = 0.05 水平下，差异有统计学意义（拒绝 H0）。

## 1. 数据画像

- 样本量：54 行 × 2 列；重复行：0 行

| 列名 | 类型 | 缺失 | 描述 |
|---|---|---:|---|
| dose | categorical | 0 | 3 类；Low:18, Medium:18, High:18 |
| yield | numeric | 0 | n=54, mean±SD=54.1±9.54, median [IQR]=55.1 [46.8, 61.4], 范围 28–72.3, IQR离群点=0 |

## 2. 检验选择与前提检查

### 判定路径
- 设计识别：3 个独立组（dose: Low / Medium / High），结局变量 yield；双侧检验，α = 0.05
- 正态性（Shapiro-Wilk）：Low: W=0.918, p=0.117；Medium: W=0.955, p=0.501；High: W=0.967, p=0.743；→ 假定正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：p = 0.055 → 方差齐
- 检验选择：k≥3 独立组 + 正态 + 方差齐 → 单因素 ANOVA；效应量 η²（附 ω²）；事后检验 Tukey HSD。

### 前提检查
- 正态性（Low，Shapiro-Wilk）：W = 0.918, p = 0.117 → 近似正态
- 正态性（Medium，Shapiro-Wilk）：W = 0.955, p = 0.501 → 近似正态
- 正态性（High，Shapiro-Wilk）：W = 0.967, p = 0.743 → 近似正态
- 方差齐性（Brown-Forsythe (Levene, median-centred)）：统计量 = 3.08, p = 0.055 → 方差齐

## 3. 统计结果

| 组 / 变量 | n | mean ± SD | median [IQR] | IQR 离群点 |
|---|---:|---|---|---:|
| Low | 18 | 49.9 ± 10.5 | 48.1 [41.3, 60] | 0 |
| Medium | 18 | 51.5 ± 7.58 | 52.2 [46.2, 57] | 0 |
| High | 18 | 61 ± 6.35 | 61.2 [56.2, 64.9] | 0 |

- **总体检验**：One-way ANOVA (Fisher)，F(2, 51) = 9.31, p < 0.001（α = 0.05，双侧）
- **效应量**：eta squared (η²) = 0.267（95% CI NA）；ω² = 0.235
- **多重比较校正**：Tukey HSD (FWER)，比较次数 = 3

### 事后两两比较

| 比较 | 均值差 / 秩差 | 统计量 | p（原始） | p（校正） | 校正方法 | 显著 |
|---|---|---:|---:|---:|---|---|
| Low vs Medium | -1.66 | -1.66 | NA | 0.822 | Tukey HSD | 否 |
| Low vs High | -11.1 | -11.1 | NA | < 0.001 | Tukey HSD | 是 |
| Medium vs High | -9.44 | -9.44 | NA | 0.004 | Tukey HSD | 是 |

## 4. 图表

- 文件：`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t06\figure1.pdf`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t06\figure1.png`、`C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t06\figure1.svg`
- 图注：图 1. 3 组 yield 比较（点 = 单个样本；误差线 = 均值 ± 标准差；各组 n 见图）。One-way ANOVA (Fisher)：p < 0.001；eta squared (η²) = 0.267；事后显著比较：Low vs High (p_adj = 5.92e-04)；Medium vs High (p_adj = 0.00369)。

### 图表自检

| 检查项 | 结果 | 说明 |
|---|---|---|
| 矢量输出 PDF/SVG | ✅ 通过 | figure1.pdf / figure1.svg |
| PNG 300 dpi | ✅ 通过 | figure1.png @300dpi |
| 字号 ≥ 7 pt | ✅ 通过 | 最小字号 7.5 pt |
| 色盲友好配色（Okabe-Ito） | ✅ 通过 | 使用 Okabe-Ito 调色板 |
| 展示个体数据点 | ✅ 通过 | 散点展示每个样本 |
| 误差线含义写明 | ✅ 通过 | 图注写明误差线 = 均值 ± SD 或中位数 [IQR] |
| 标注样本量 n | ✅ 通过 | 坐标轴 / 图注含 n |
| 坐标轴含单位 | ✅ 通过 | 已提供单位 |
| 无文字重叠 | ✅ 通过 | 未检出文字边界框重叠 |
| 去除顶部/右侧边框 | ✅ 通过 | top/right spines removed |

**自检合规率：100%**（通过 10 / 提醒 0 / 未通过 0 / 不适用 0）

## 5. 可直接写入论文的文字

### 方法（中文）

使用 Python 3（SciPy）进行统计分析。连续变量以均值 ± 标准差（mean ± SD）表示。先以 Shapiro-Wilk 检验评估各组正态性，Brown-Forsythe Levene 检验评估方差齐性；满足正态性与方差齐性后，多组总体比较采用 One-way ANOVA (Fisher)，效应量为 eta squared (η²)（同时报告 ω²）；事后两两比较采用 Tukey HSD。双侧检验，α = 0.05。

### 结果（中文）

yield 的描述统计为：Low（mean ± SD = 49.9 ± 10.5，n = 18）；Medium（mean ± SD = 51.5 ± 7.58，n = 18）；High（mean ± SD = 61 ± 6.35，n = 18）。总体比较（One-way ANOVA (Fisher)）：F(2, 51) = 9.31, p < 0.001，eta squared (η²) = 0.267（95% CI NA）；在 α = 0.05 水平下，差异有统计学意义（拒绝 H0）。事后两两比较（Tukey HSD (FWER)）显示：Low vs High（p_adj = 5.92e-04）；Medium vs High（p_adj = 0.00369） 差异有统计学意义，其余比较无统计学意义。

### Methods (English)

Statistical analyses were performed in Python 3 (SciPy). Continuous variables are presented as mean ± SD. Normality (Shapiro-Wilk) and homogeneity of variance (Brown-Forsythe Levene) were assessed. With assumptions satisfied, groups were compared using One-way ANOVA (Fisher) with eta squared (η²) (and ω²) as effect sizes; pairwise post-hoc comparisons used Tukey HSD. Tests were two-sided with α = 0.05.

### Results (English)

Descriptive statistics for yield: Low (mean ± SD = 49.9 ± 10.5, n = 18); Medium (mean ± SD = 51.5 ± 7.58, n = 18); High (mean ± SD = 61 ± 6.35, n = 18). Omnibus test (One-way ANOVA (Fisher)): F(2, 51) = 9.31, p < 0.001, eta squared (η²) = 0.267 (95% CI NA); at α = 0.05, the difference was statistically significant. Post-hoc pairwise comparisons (Tukey HSD (FWER)) showed significant differences for: Low vs High (p_adj = 5.92e-04); Medium vs High (p_adj = 0.00369); other comparisons were not significant.

## 6. 审稿人视角自查

| 自查项 | 状态 | 说明 |
|---|---|---|
| 报告了效应量与置信区间 | ⚠️ | 部分非参数效应量仅有 bootstrap CI 或暂缺 CI，解释时需谨慎 |
| 报告了前提检查（正态性/方差齐性） | ✅ | 见第 2 节 |
| 多重比较已校正（如适用） | ✅ | 见第 3 节 |
| 报告了各组样本量 n | ✅ | 见第 1、3 节 |
| 未把“统计学显著”等同于“效应大/重要” | ✅ | 请结合效应量与实际意义解读 |
| 展示了个体数据点 | ✅ | 图中散点展示单个样本 |
| 明确误差线含义 | ✅ | 图注写明 均值 ± 标准差 |

### 局限与注意事项

- 无额外提醒。

## 7. 复现与溯源

- 结果文件：`results.json`（所有报告数字的唯一来源）
- 复现命令：

```bash
python scripts/paper_ready.py analyze --data 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\tasks\t06_three_group_anova\data.csv' --outdir 'C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496\paper-ready\benchmark\results\skill\t06' --unit kg
```

- 数字溯源校验：20/20 个小数数字可在 results.json 中找到（匹配率 100%）。
- 软件环境：python 3.13.11; numpy 2.4.2; scipy 1.17.1; pandas 2.3.3; matplotlib 3.10.8
