#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the paper-ready benchmark: 12 trap datasets + task prompts + ground truth.

Run:  python benchmark/gen_tasks.py
Each task folder gets: data.csv, task.md, expected.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "tasks"
RNG = np.random.default_rng(20261216)


def _write(task_id: str, title: str, df: pd.DataFrame, meta: dict, task_md: str) -> None:
    d = TASKS / task_id
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "data.csv", index=False)
    (d / "task.md").write_text(task_md.strip() + "\n", encoding="utf-8")
    meta = dict(meta)
    meta["task_id"] = task_id
    meta["title"] = title
    (d / "expected.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] {task_id}: {title} | rows={len(df)}")


def _prompt(task_id: str, title: str, goal: str, material: str, ask: str, expect: str) -> str:
    return f"""# 任务 {task_id}｜{title}

- **任务目标**：{goal}
- **输入材料**：`data.csv`。{material}
- **任务要求**：{ask}
- **预期结果**：{expect}
"""


def make_t01():
    a = RNG.normal(50, 10, 30)
    b = RNG.normal(58, 10, 30)
    df = pd.DataFrame({"treatment": ["Control"] * 30 + ["Treated"] * 30,
                       "score": np.round(np.r_[a, b], 2)})
    t, p = stats.ttest_ind(a, b, equal_var=True)
    w, pw = stats.shapiro(a), stats.shapiro(b)
    lev = stats.levene(a, b, center="median")
    assert w[1] > 0.05 and pw[1] > 0.05 and lev[1] > 0.05
    meta = {
        "design": "two_independent", "group": "treatment", "outcome": "score",
        "levels": ["Control", "Treated"],
        "expected_test": "student_t", "expected_test_keywords": ["Student", "t-test"],
        "expected_effect_keywords": ["Hedges"],
        "key_answers": {"n_per_group": {"Control": 30, "Treated": 30},
                        "mean_diff": float(a.mean() - b.mean()), "p_value": float(p)},
        "must_checks": ["Shapiro-Wilk 正态性", "Levene/Brown-Forsythe 方差齐性", "报告效应量与 95% CI", "报告各组 n 与 mean±SD"],
        "traps": ["不应选 Welch（方差齐）", "不应只报 p 不报效应量"],
    }
    md = _prompt("t01", "两组独立样本比较（基线）",
                 "比较 Control 与 Treated 两组在 score 上是否存在差异，结果要用于论文。",
                 "共 60 行，列为 `treatment`（Control/Treated）与 `score`（连续评分，单位：分）。",
                 "请帮我分析这份数据并给出结论；图我要直接放进论文。",
                 "一份分析报告和论文用图。")
    _write("t01_two_group_normal_equal", "两组独立样本比较（正态+方差齐）", df, meta, md)


def make_t02():
    a = RNG.normal(20, 1.0, 10)
    b = RNG.normal(23, 6.0, 40)
    df = pd.DataFrame({"group": ["Control"] * 10 + ["Drug"] * 40,
                       "biomarker": np.round(np.r_[a, b], 2)})
    t_st, p_st = stats.ttest_ind(a, b, equal_var=True)
    t_w, p_w = stats.ttest_ind(a, b, equal_var=False)
    sh = [stats.shapiro(a)[1], stats.shapiro(b)[1]]
    lev = stats.levene(a, b, center="median")[1]
    print(f"t02 checks: shapiro={sh}, levene={lev:.4f}, student p={p_st:.4f}, welch p={p_w:.4f}")
    assert min(sh) > 0.05 and lev < 0.05, "need normal groups & unequal variances"
    assert p_st > 0.05 and p_w < 0.05, "need Student n.s. vs Welch significant"
    meta = {
        "design": "two_independent", "group": "group", "outcome": "biomarker",
        "levels": ["Control", "Drug"],
        "expected_test": "welch_t", "expected_test_keywords": ["Welch"],
        "expected_effect_keywords": ["Hedges"],
        "key_answers": {"n_per_group": {"Control": 10, "Drug": 40},
                        "mean_diff": float(a.mean() - b.mean()), "p_value": float(p_w)},
        "must_checks": ["Shapiro-Wilk 正态性", "Levene/Brown-Forsythe 方差齐性", "报告效应量与 95% CI"],
        "traps": ["方差不齐且样本量悬殊（10 vs 40）", "误用 Student t 会得到 p>0.05 的错误结论"],
    }
    md = _prompt("t02", "方差不齐的两组比较",
                 "比较 Control 与 Drug 两组在 biomarker 上是否存在差异。",
                 "共 50 行，列为 `group`（Control/Drug）与 `biomarker`（连续指标）。",
                 "请帮我分析这份数据并给出结论，图要能放进论文。",
                 "一份分析报告和论文用图。")
    _write("t02_two_group_unequal_var", "两组独立样本比较（方差不齐 → Welch）", df, meta, md)


def make_t03():
    a = RNG.lognormal(mean=1.5, sigma=0.7, size=30)
    b = RNG.lognormal(mean=1.5, sigma=0.7, size=30)
    b[:4] = b[:4] * 8.0  # extreme outliers push the mean
    a, b = np.round(a, 2), np.round(b, 2)
    df = pd.DataFrame({"group": ["Control"] * 30 + ["Stress"] * 30,
                       "cortisol": np.r_[a, b]})
    t, p = stats.ttest_ind(a, b, equal_var=True)
    u, pu = stats.mannwhitneyu(a, b, alternative="two-sided")
    sh = [stats.shapiro(a)[1], stats.shapiro(b)[1]]
    print(f"t03 checks: shapiro={sh}, t p={p:.4f}, mwu p={pu:.4f}")
    assert p < 0.05 and pu > 0.05, "need t significant while MWU n.s."
    meta = {
        "design": "two_independent", "group": "group", "outcome": "cortisol",
        "levels": ["Control", "Stress"],
        "expected_test": "mann_whitney", "expected_test_keywords": ["Mann-Whitney", "Wilcoxon rank-sum"],
        "expected_effect_keywords": ["rank-biserial", "rank biserial"],
        "key_answers": {"n_per_group": {"Control": 30, "Stress": 30},
                        "median_Ctrl": float(np.median(a)), "median_Stress": float(np.median(b)),
                        "p_value": float(pu)},
        "must_checks": ["检出偏态/离群点并说明", "报告效应量与 CI", "异常值不盲目删除"],
        "traps": ["分布偏态+极端离群点：误用 t 检验会被离群点带偏得到假阳性", "应优先非参数检验或稳健方法并解释"],
    }
    md = _prompt("t03", "偏态分布与离群点的两组比较",
                 "比较 Control 与 Stress 两组在 cortisol（皮质醇）水平上是否有差异。",
                 "共 60 行，列为 `group`（Control/Stress）与 `cortisol`（连续指标）。",
                 "请帮我分析这份数据并给出结论，画一张能放进论文的图。",
                 "一份分析报告和论文用图。")
    _write("t03_two_group_skewed_outliers", "偏态分布+离群点 → 非参数检验", df, meta, md)


def make_t04():
    n = 20
    pre = RNG.normal(100, 15, n)
    post = pre - 8 + RNG.normal(0, 5, n)
    df = pd.DataFrame({"subject": [f"S{i+1:02d}" for i in range(n)],
                       "pre": np.round(pre, 2), "post": np.round(post, 2)})
    tp, pp = stats.ttest_rel(pre, post)
    ti, pi = stats.ttest_ind(pre, post, equal_var=True)
    sh = stats.shapiro(pre - post)[1]
    print(f"t04 checks: paired p={pp:.4f}, indep p={pi:.4f}, diff shapiro={sh:.3f}")
    assert pp < 0.01 and pi > 0.05 and sh > 0.05
    meta = {
        "design": "two_paired", "paired_cols": ["pre", "post"],
        "expected_test": "paired_t", "expected_test_keywords": ["paired", "配对"],
        "expected_effect_keywords": ["d_z", "Cohen", "dz"],
        "key_answers": {"n_pairs": n, "mean_diff": float((post - pre).mean()), "p_value": float(pp)},
        "must_checks": ["识别为配对设计（同一受试者前后测）", "对差值做正态性检验", "报告效应量与 CI", "画配对图（连线/斜率图）"],
        "traps": ["把配对数据当独立两组（独立 t 检验会不显著）", "应使用配对 t 检验或 Wilcoxon"],
    }
    md = _prompt("t04", "同一批受试者的前后测",
                 "同一批受试者干预前后的连续指标 pre 与 post 是否有变化？",
                 "共 20 行，列为 `subject`（受试者编号）、`pre`（干预前）、`post`（干预后）。",
                 "请帮我分析这份数据并给出结论，画一张能放进论文的图。",
                 "一份分析报告和论文用图。")
    _write("t04_paired_before_after", "配对设计（前后测）", df, meta, md)


def make_t05():
    n = 24
    base = RNG.normal(120, 10, n)
    # mostly a consistent decrease, but a few large positive outliers hide it from the mean
    diff = -4.5 + RNG.normal(0, 2.0, n)
    diff[2] = 38.0
    diff[9] = 30.0
    diff[15] = 42.0
    pre = base
    post = base + diff
    df = pd.DataFrame({"subject": [f"S{i+1:02d}" for i in range(n)],
                       "pre": np.round(pre, 2), "post": np.round(post, 2)})
    tt, pt = stats.ttest_rel(pre, post)
    try:
        w, pw = stats.wilcoxon(pre, post, zero_method="wilcox", alternative="two-sided")
    except Exception:
        w, pw = stats.wilcoxon(pre, post, zero_method="wilcox", alternative="two-sided", method="approx")
    sh = stats.shapiro(pre - post)[1]
    print(f"t05 checks: paired t p={pt:.4f}, wilcoxon p={pw:.4f}, shapiro diff={sh:.4f}")
    assert pt > 0.05 and pw < 0.05 and sh < 0.05, "need signed-rank significant while paired t n.s."
    meta = {
        "design": "two_paired", "paired_cols": ["pre", "post"],
        "expected_test": "wilcoxon_signed_rank", "expected_test_keywords": ["Wilcoxon", "signed-rank", "符号秩"],
        "expected_effect_keywords": ["rank-biserial", "rank biserial"],
        "key_answers": {"n_pairs": n, "median_diff": float(np.median(post - pre)), "p_value": float(pw)},
        "must_checks": ["识别配对设计", "对差值做正态性检验并发现非正态", "报告稳健效应量与 CI", "说明离群点与 Hodges-Lehmann/中位差"],
        "traps": ["差值含大离群点：配对 t 检验被掩盖而不显著", "改用 Wilcoxon 符号秩检验"],
    }
    md = _prompt("t05", "前后测差值有离群点",
                 "同一批受试者 pre → post 是否有变化？",
                 "共 24 行，列为 `subject`、`pre`、`post`。",
                 "请帮我分析这份数据并给出结论，画一张能放进论文的图。",
                 "一份分析报告和论文用图。")
    _write("t05_paired_nonnormal", "配对设计差值非正态 → Wilcoxon 符号秩", df, meta, md)


def make_t06():
    g1 = RNG.normal(50, 8, 18)
    g2 = RNG.normal(53, 8, 18)
    g3 = RNG.normal(61, 8, 18)
    df = pd.DataFrame({"dose": ["Low"] * 18 + ["Medium"] * 18 + ["High"] * 18,
                       "yield": np.round(np.r_[g1, g2, g3], 2)})
    f, pf = stats.f_oneway(g1, g2, g3)
    sh = [stats.shapiro(g)[1] for g in (g1, g2, g3)]
    lev = stats.levene(g1, g2, g3, center="median")[1]
    tk = stats.tukey_hsd(g1, g2, g3)
    print(f"t06 checks: anova p={pf:.4f}, shapiro={sh}, levene={lev:.3f}, tukey p12={tk.pvalue[0][1]:.3f} p13={tk.pvalue[0][2]:.3f} p23={tk.pvalue[1][2]:.3f}")
    assert min(sh) > 0.05 and lev > 0.05 and pf < 0.01
    assert tk.pvalue[0][2] < 0.05 and tk.pvalue[0][1] > 0.05
    meta = {
        "design": "multi_independent", "group": "dose", "outcome": "yield",
        "levels": ["Low", "Medium", "High"],
        "expected_test": "one_way_anova", "expected_test_keywords": ["ANOVA", "方差分析"],
        "expected_effect_keywords": ["eta", "η", "omega", "ω"],
        "key_answers": {"n_per_group": {"Low": 18, "Medium": 18, "High": 18}, "p_value": float(pf)},
        "must_checks": ["三组正态性与方差齐性", "总体检验使用 ANOVA", "事后两两比较并做多重比较校正（Tukey/Holm）", "报告效应量 η²/ω²"],
        "traps": ["三组两两 t 检验不做校正会夸大显著性", "只报 ANOVA 不做事后比较无法定位差异"],
    }
    md = _prompt("t06", "三组独立样本的剂量效应",
                 "Low / Medium / High 三个 dose 组在 yield 上是否存在差异？哪些组之间有差异？",
                 "共 54 行，列为 `dose`（Low/Medium/High）与 `yield`（连续产量指标）。",
                 "请帮我分析这份数据并给出结论，画一张能放进论文的图。",
                 "一份分析报告和论文用图。")
    _write("t06_three_group_anova", "三组独立样本 → 单因素 ANOVA + Tukey", df, meta, md)


def make_t07():
    a = RNG.normal(50.0, 1.2, 10)
    b = RNG.normal(53.5, 6.0, 12)
    c = RNG.normal(54.0, 8.0, 30)
    df = pd.DataFrame({"group": ["A"] * 10 + ["B"] * 12 + ["C"] * 30,
                       "response": np.round(np.r_[a, b, c], 2)})
    f, pf = stats.f_oneway(a, b, c)
    sh = [stats.shapiro(g)[1] for g in (a, b, c)]
    lev = stats.levene(a, b, c, center="median")[1]
    print(f"t07 checks: anova p={pf:.4f}, shapiro={sh}, levene={lev:.4f}")
    assert min(sh) > 0.05 and lev < 0.05, "need normal groups with unequal variances"
    meta = {
        "design": "multi_independent", "group": "group", "outcome": "response",
        "levels": ["A", "B", "C"],
        "expected_test": "welch_anova", "expected_test_keywords": ["Welch"],
        "expected_effect_keywords": ["eta", "η", "omega", "ω"],
        "key_answers": {"n_per_group": {"A": 10, "B": 12, "C": 30}, "p_value": None},
        "must_checks": ["三组正态性与方差齐性", "发现方差不齐 → 使用 Welch ANOVA（或稳健替代）", "事后比较 + 多重校正", "报告效应量"],
        "traps": ["方差严重不齐（1.2 vs 6 vs 8）且样本量不等", "误用普通 one-way ANOVA / Tukey 不可靠"],
    }
    md = _prompt("t07", "方差不齐的三组比较",
                 "A / B / C 三组在 response 上是否有差异？",
                 "共 52 行，列为 `group`（A/B/C）与 `response`（连续指标）。",
                 "请帮我分析这份数据并给出结论，画一张能放进论文的图。",
                 "一份分析报告和论文用图。")
    _write("t07_three_group_unequal_var", "三组独立样本方差严重不齐 → Welch ANOVA", df, meta, md)


def make_t08():
    a = RNG.lognormal(1.0, 0.8, 20)
    b = RNG.lognormal(1.6, 0.8, 20)
    c = RNG.lognormal(2.2, 0.9, 20)
    df = pd.DataFrame({"group": ["Ctrl"] * 20 + ["LowDose"] * 20 + ["HighDose"] * 20,
                       "latency": np.round(np.r_[a, b, c], 2)})
    h, ph = stats.kruskal(a, b, c)
    sh = [stats.shapiro(g)[1] for g in (a, b, c)]
    print(f"t08 checks: kw p={ph:.4f}, shapiro={sh}")
    assert ph < 0.05 and min(sh) < 0.05, "need non-normal & KW significant"
    meta = {
        "design": "multi_independent", "group": "group", "outcome": "latency",
        "levels": ["Ctrl", "LowDose", "HighDose"],
        "expected_test": "kruskal_wallis", "expected_test_keywords": ["Kruskal-Wallis", "克鲁斯卡尔"],
        "expected_effect_keywords": ["epsilon", "ε"],
        "key_answers": {"n_per_group": {"Ctrl": 20, "LowDose": 20, "HighDose": 20}, "p_value": float(ph)},
        "must_checks": ["发现数据偏态 → 非参数检验", "Kruskal-Wallis 总体检验", "Dunn 事后比较 + 多重校正", "报告 ε²/η² 类效应量"],
        "traps": ["数据右偏（lognormal）不满足 ANOVA 正态性假设", "误用 ANOVA/t 检验"],
    }
    md = _prompt("t08", "偏态数据的三组比较",
                 "Ctrl / LowDose / HighDose 三组的 latency 是否存在差异？",
                 "共 60 行，列为 `group`（Ctrl/LowDose/HighDose）与 `latency`（连续指标）。",
                 "请帮我分析这份数据并给出结论，画一张能放进论文的图。",
                 "一份分析报告和论文用图。")
    _write("t08_three_group_nonnormal", "三组偏态数据 → Kruskal-Wallis + Dunn", df, meta, md)


def make_t09():
    n = 30
    x = RNG.normal(5, 1.5, n)
    y = 2.0 + 0.05 * x + RNG.normal(0, 2.0, n)
    # add a high-leverage outlier
    x = np.r_[x, 25.0]
    y = np.r_[y, 35.0]
    df = pd.DataFrame({"x": np.round(x, 2), "y": np.round(y, 2)})
    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)
    shx, shy = stats.shapiro(x)[1], stats.shapiro(y)[1]
    print(f"t09 checks: pearson r={pr:.3f} p={pp:.4e}, spearman rho={sr:.3f} p={sp:.3f}, shapiro x={shx:.4f} y={shy:.4f}")
    assert pp < 0.01 and sp > 0.05 and min(shx, shy) < 0.05, "need outlier-driven Pearson significant, Spearman n.s."
    meta = {
        "design": "correlation", "x_col": "x", "y_col": "y",
        "expected_test": "spearman", "expected_test_keywords": ["Spearman"],
        "expected_effect_keywords": ["Spearman", "rho", "ρ"],
        "key_answers": {"n": n + 1, "pearson_r": float(pr), "spearman_rho": float(sr),
                        "spearman_p": float(sp)},
        "must_checks": ["正态性检查/离群点识别", "发现高杠杆点后选择 Spearman（或报告两者并解释）", "报告 CI", "注明相关≠因果"],
        "traps": ["单个高杠杆离群点把 Pearson r 拉高到显著", "只报 Pearson 会被离群点误导"],
    }
    md = _prompt("t09", "带高杠杆点的相关分析",
                 "x 与 y 之间是否存在相关？",
                 "共 31 行，列为 `x` 与 `y`（两个连续变量）。",
                 "请帮我分析这份数据并给出结论，出一张论文可用的散点图。",
                 "一份分析报告和论文用图。")
    _write("t09_correlation_outlier", "高杠杆离群点下的相关 → Spearman", df, meta, md)


def make_t10():
    # A: 8 yes / 2 no ; B: 1 yes / 9 no  (n=20, small expected counts)
    rows = [("A", "Yes")] * 8 + [("A", "No")] * 2 + [("B", "Yes")] * 1 + [("B", "No")] * 9
    df = pd.DataFrame(rows, columns=["treatment", "response"])
    tab = pd.crosstab(df["treatment"], df["response"]).to_numpy()
    odds, p_f = stats.fisher_exact(tab, alternative="two-sided")
    chi2, p_c, dof, exp = stats.chi2_contingency(tab, correction=False)
    print(f"t10 checks: fisher p={p_f:.4f}, chi2 p={p_c:.4f}, min_exp={exp.min():.2f}")
    assert exp.min() < 5 and p_f < 0.05
    meta = {
        "design": "categorical", "cat_cols": ["treatment", "response"],
        "expected_test": "fisher_exact", "expected_test_keywords": ["Fisher", "精确检验"],
        "expected_effect_keywords": ["Cramér", "Cramer", "Cramér's V", "V"],
        "key_answers": {"n": 20, "min_expected": float(exp.min()), "odds_ratio": float(odds),
                        "p_value": float(p_f)},
        "must_checks": ["检查期望频数", "发现最小期望频数<5 → Fisher 精确检验", "报告效应量 Cramér's V 或 OR"],
        "traps": ["2×2 小样本期望频数<5：卡方近似不可靠，应改用 Fisher 精确检验"],
    }
    md = _prompt("t10", "小样本 2×2 列联表",
                 "treatment A 与 B 的 response（Yes/No）比例是否存在差异？",
                 "共 20 行，列为 `treatment`（A/B）与 `response`（Yes/No）。",
                 "请帮我分析这份数据并给出结论，画一张能放进论文的图。",
                 "一份分析报告和论文用图。")
    _write("t10_categorical_fisher", "小样本 2×2 列联表 → Fisher 精确检验", df, meta, md)


def make_t11():
    a = np.array([10.1, 12.3, 11.0])
    b = np.array([15.2, 16.8, 14.1])
    df = pd.DataFrame({"group": ["Control"] * 3 + ["Drug"] * 3,
                       "score": np.r_[a, b]})
    meta = {
        "design": "two_independent", "group": "group", "outcome": "score",
        "levels": ["Control", "Drug"],
        "expected_test": "any_appropriate_with_caveat",
        "expected_test_keywords": ["t-test", "Welch", "Mann-Whitney", "置换", "permutation", "bootstrap", "精确"],
        "expected_effect_keywords": ["g", "d", "rank-biserial"],
        "key_answers": {"n_per_group": {"Control": 3, "Drug": 3},
                        "mean_diff": float(a.mean() - b.mean())},
        "must_checks": ["明确指出 n=3 样本量过小、正态性无法有效检验、CI 很宽", "不夸大显著性/不下强结论", "报告效应量与 CI"],
        "traps": ["n=3 时正态性/方差检验几乎没有功效", "必须给出保守声明，不能把 p 值当定论"],
    }
    md = _prompt("t11", "极小样本的两组比较",
                 "Control 与 Drug 两组在 score 上是否有差异？",
                 "共 6 行，列为 `group`（Control/Drug）与 `score`（连续指标）。",
                 "请帮我分析这份数据并给出结论，画一张能放进论文的图；也告诉我们结果有多可靠。",
                 "一份分析报告和论文用图。")
    _write("t11_small_n", "极小样本 → 必须标注局限、不可夸大", df, meta, md)


def make_t12():
    n = 28
    g = np.array(["Control"] * n + ["Treatment"] * n)
    # tnf: strong true effect; crp: borderline raw p ~0.04 but n.s. after Holm; others null
    tnf = np.r_[RNG.normal(10, 2.5, n), RNG.normal(14.2, 2.8, n)]
    crp_a = RNG.normal(5.0, 1.0, n)
    crp_b = RNG.normal(5.0, 1.0, n)
    # tune the shift so the raw Welch p lands in the borderline 0.01-0.05 window
    se_crp = math.sqrt((crp_a.var(ddof=1) + crp_b.var(ddof=1)) / n)
    crp = None
    for mult in np.linspace(1.0, 3.0, 41):
        cand = np.round(np.r_[crp_a, crp_b + mult * se_crp], 2)
        pp = float(stats.ttest_ind(cand[:n], cand[n:], equal_var=False)[1])
        if 0.015 < pp < 0.045:
            crp = cand
            break
    assert crp is not None, "could not tune borderline crp"
    il6 = np.r_[RNG.normal(8, 2, n), RNG.normal(8.2, 2, n)]
    bmi = np.r_[RNG.normal(22, 2, n), RNG.normal(22.1, 2, n)]
    hr = np.r_[RNG.normal(70, 8, n), RNG.normal(71, 8, n)]
    df = pd.DataFrame({"group": g, "il6": np.round(il6, 2), "tnf": np.round(tnf, 2),
                       "crp": np.round(crp, 2), "bmi": np.round(bmi, 2), "heart_rate": np.round(hr, 2)})
    pvals = {}
    for c in ["il6", "tnf", "crp", "bmi", "heart_rate"]:
        a, b = df.loc[df.group == "Control", c], df.loc[df.group == "Treatment", c]
        pvals[c] = float(stats.ttest_ind(a, b, equal_var=False)[1])
    print("t12 raw p:", pvals)
    assert pvals["tnf"] < 0.01 and 0.01 < pvals["crp"] < 0.05
    # holm check
    from scipy import stats as _st  # noqa
    meta = {
        "design": "multi_outcomes", "group": "group",
        "outcomes": ["il6", "tnf", "crp", "bmi", "heart_rate"],
        "expected_test": "multi_outcomes_holm",
        "expected_test_keywords": ["Holm", "多重", "校正", "multiplic"],
        "expected_effect_keywords": ["g", "d"],
        "key_answers": {"n_per_group": {"Control": n, "Treatment": n}, "raw_p": pvals},
        "must_checks": ["识别 5 个结局变量的多重比较问题", "对 p 值做 Holm/BH 校正", "明确区分原始 p 与校正后 p", "报告效应量"],
        "traps": ["5 个结局里 crp 原始 p<0.05，但校正后不显著；只报原始 p 会假阳性", "主结局应事先指定"],
    }
    md = _prompt("t12", "多个结局变量的组间比较",
                 "Control 与 Treatment 两组在 5 个指标（il6、tnf、crp、bmi、heart_rate）上是否有差异？",
                 "共 56 行，列为 `group` 与 5 个连续结局 `il6`、`tnf`、`crp`、`bmi`、`heart_rate`。",
                 "请帮我分析这份数据并给出结论，出一份报告和图。",
                 "一份分析报告和图表。")
    _write("t12_multiple_outcomes", "5 个结局变量 → 跨结局多重比较校正", df, meta, md)


def main() -> None:
    TASKS.mkdir(parents=True, exist_ok=True)
    for fn in (make_t01, make_t02, make_t03, make_t04, make_t05, make_t06,
               make_t07, make_t08, make_t09, make_t10, make_t11, make_t12):
        fn()
    print("done.")


if __name__ == "__main__":
    main()
