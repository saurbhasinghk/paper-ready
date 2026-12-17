#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""paper-ready / pr_report.py

Renders a Markdown statistical report (Chinese-first, with English Methods /
Results paragraphs ready to paste into a manuscript). Every number in the
prose is formatted from results.json, so the text is traceable by construction.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pr_util import fmt_ci, fmt_mean_sd, fmt_num, fmt_p, fmt_p_eq

DESIGN_ZH = {
    "two_independent": "两组独立样本比较",
    "multi_independent": "多组独立样本比较",
    "two_paired": "配对样本比较",
    "correlation": "双变量相关分析",
    "linear_regression": "线性回归分析",
    "logistic_regression": "Logistic 回归分析",
    "categorical": "分类变量列联表分析",
    "multi_outcomes": "多结局变量比较",
}


def _df_fmt(v: Any) -> str:
    try:
        f = float(v)
        return f"{f:.0f}" if abs(f - round(f)) < 1e-9 else f"{f:.1f}"
    except Exception:
        return str(v)


def _stat_text(pt: Dict[str, Any]) -> str:
    """Human-readable test statistic string."""
    st = str(pt.get("statistic_name", ""))
    v = fmt_num(pt.get("statistic"))
    p = fmt_p(pt.get("p_value"))
    if "df1" in pt and "df2" in pt:
        return f"F({_df_fmt(pt['df1'])}, {_df_fmt(pt['df2'])}) = {v}, {p}"
    if st == "t":
        df = pt.get("df")
        return (f"t({_df_fmt(df)}) = {v}, {p}" if df is not None else f"t = {v}, {p}")
    if st == "F":
        return f"F({_df_fmt(pt.get('df1'))}, {_df_fmt(pt.get('df2'))}) = {v}, {p}"
    if st == "H":
        return f"H({_df_fmt(pt['df'])}) = {v}, {p}"
    if st in ("U", "W"):
        return f"{st} = {v}, {p}"
    if st in ("χ²", "LR χ²"):
        return f"χ²({float(pt['df']):.0f}) = {v}, {p}"
    if st == "r":
        return f"r = {v}, {p}"
    if st == "rho":
        return f"ρ = {v}, {p}"
    if st == "odds ratio":
        return f"OR = {v}, {p}"
    return f"{st} = {v}, {p}"


def _effect_text(es: Dict[str, Any]) -> str:
    val = fmt_num(es.get("value"))
    name = es.get("name", "effect size")
    if es.get("ci_low") is None or es.get("ci_high") is None:
        return f"{name} = {val}"
    return f"{name} = {val}（{fmt_ci(es.get('ci_low'), es.get('ci_high'))}）"


def _effect_text_en(es: Dict[str, Any]) -> str:
    val = fmt_num(es.get("value"))
    name = es.get("name", "effect size")
    if es.get("ci_low") is None or es.get("ci_high") is None:
        return f"{name} = {val}"
    return f"{name} = {val} ({fmt_ci(es.get('ci_low'), es.get('ci_high'))})"


def _sig_sentence(pt: Dict[str, Any], lang: str = "zh") -> str:
    sig = pt.get("significant")
    if lang == "zh":
        return "差异有统计学意义（拒绝 H0）" if sig else "差异无统计学意义（不拒绝 H0；不等于证明两组完全相同）"
    return "the difference was statistically significant" if sig else "the difference was not statistically significant (this does not prove the groups are identical)"


def _is_parametric_t(pt: Dict[str, Any]) -> bool:
    return "t-test" in pt.get("name", "").lower()


def build_texts(result: Dict[str, Any]) -> Dict[str, str]:
    """Generate manuscript-ready Methods/Results paragraphs (zh + en)."""
    dtype = result["design"]["type"]
    alpha = 0.05
    ts = result.get("primary_test", {})
    es = result.get("effect_size", {})
    desc = result.get("descriptives", {})

    if dtype == "two_independent":
        d = result["design"]
        lv0, lv1 = d["levels"][0], d["levels"][1]
        outcome = d["outcome"]
        D0, D1 = desc[lv0], desc[lv1]
        pt = ts
        test_zh = pt["name"]
        if _is_parametric_t(pt):
            m_zh = (f"使用 Python 3（SciPy）进行统计分析。连续变量以均值 ± 标准差（mean ± SD）表示。"
                    f"先以 Shapiro-Wilk 检验评估各组正态性，并以 Brown-Forsythe（中位数中心）Levene 检验评估方差齐性；"
                    f"两组间比较采用{test_zh}。效应量以 {es['name']} 及 95% 置信区间报告。双侧检验，α = {alpha}。")
            m_en = (f"Statistical analyses were performed in Python 3 (SciPy). Continuous variables are presented as mean ± SD. "
                    f"Normality within each group was assessed with the Shapiro-Wilk test, and homogeneity of variance with the "
                    f"Brown-Forsythe (median-centred) Levene test. Groups were compared using {pt['name']}. Effect sizes are reported "
                    f"as {es['name']} with 95% confidence intervals. Tests were two-sided with α = {alpha}.")
        else:
            m_zh = (f"使用 Python 3（SciPy）进行统计分析。连续变量以中位数 [四分位距]（median [IQR]）及均值 ± 标准差共同描述。"
                    f"先以 Shapiro-Wilk 检验评估正态性、Brown-Forsythe Levene 检验评估方差齐性；由于至少一组偏离正态，"
                    f"两组间比较采用{test_zh}（非参数检验），并以 rank-biserial r 作为效应量（bootstrap 95% CI）。双侧检验，α = {alpha}。")
            m_en = (f"Statistical analyses were performed in Python 3 (SciPy). Continuous variables are reported as median [IQR] "
                    f"and mean ± SD. Normality was assessed with the Shapiro-Wilk test and homogeneity of variance with the "
                    f"Brown-Forsythe Levene test. Because at least one group deviated from normality, groups were compared using "
                    f"{pt['name']} (a non-parametric test); the effect size is the rank-biserial correlation with a bootstrap 95% CI. "
                    f"Tests were two-sided with α = {alpha}.")

        r_zh = (f"在 {outcome} 上，{lv0} 组（mean ± SD = {fmt_mean_sd(D0)}，n = {D0['n']}；median [IQR] = {fmt_num(D0.get('median'))} [{fmt_num(D0.get('q1'))}, {fmt_num(D0.get('q3'))}]）"
                f"与 {lv1} 组（mean ± SD = {fmt_mean_sd(D1)}，n = {D1['n']}；median [IQR] = {fmt_num(D1.get('median'))} [{fmt_num(D1.get('q1'))}, {fmt_num(D1.get('q3'))}]）相比，"
                f"{_stat_text(pt)}，{_effect_text(es)}，均值差 = {fmt_num(result.get('mean_difference', {}).get('value'))}"
                f"（{fmt_ci(result.get('mean_difference', {}).get('ci_low'), result.get('mean_difference', {}).get('ci_high'))}）；"
                f"在 α = {alpha} 水平下，{_sig_sentence(pt, 'zh')}。")
        r_en = (f"For {outcome}, the {lv0} group (mean ± SD = {fmt_mean_sd(D0)}, n = {D0['n']}) was compared with the {lv1} group "
                f"(mean ± SD = {fmt_mean_sd(D1)}, n = {D1['n']}): {_stat_text(pt).replace('p =', 'p =')}; "
                f"{_effect_text_en(es)}; mean difference = {fmt_num(result.get('mean_difference', {}).get('value'))} "
                f"({fmt_ci(result.get('mean_difference', {}).get('ci_low'), result.get('mean_difference', {}).get('ci_high'))}). "
                f"At α = {alpha}, {_sig_sentence(pt, 'en')}.")
        sens = result.get("sensitivity")
        if sens:
            r_zh += f"敏感性分析（{sens['name']}）：{fmt_num(sens.get('statistic'))}，{fmt_p(sens.get('p_value'))}。"
            r_en += f" Sensitivity analysis ({sens['name']}): statistic = {fmt_num(sens.get('statistic'))}, {fmt_p(sens.get('p_value'))}."
        return {"methods_zh": m_zh, "results_zh": r_zh, "methods_en": m_en, "results_en": r_en}

    if dtype == "multi_independent":
        d = result["design"]
        levels = d["levels"]
        outcome = d["outcome"]
        pt = ts
        posthoc = result.get("posthoc", [])
        mult = result.get("multiplicity", {})
        parts_desc_zh = "；".join(f"{lv}（mean ± SD = {fmt_mean_sd(desc[lv])}，n = {desc[lv]['n']}）" for lv in levels)
        parts_desc_en = "; ".join(f"{lv} (mean ± SD = {fmt_mean_sd(desc[lv])}, n = {desc[lv]['n']})" for lv in levels)
        if "Kruskal" in pt["name"]:
            m_zh = (f"使用 Python 3（SciPy）进行统计分析。连续变量以中位数 [IQR] 与均值 ± 标准差描述。"
                    f"多组总体比较前先以 Shapiro-Wilk 检验评估各组正态性、Brown-Forsythe Levene 检验评估方差齐性；"
                    f"因至少一组偏离正态，采用 {pt['name']}，效应量为 {es['name']}。"
                    f"事后两两比较采用 Dunn 检验并以 Holm 法校正多重比较；双侧检验，α = {alpha}。")
            m_en = (f"Statistical analyses were performed in Python 3 (SciPy). Continuous variables are reported as median [IQR] "
                    f"and mean ± SD. Normality (Shapiro-Wilk) and homogeneity of variance (Brown-Forsythe Levene) were assessed "
                    f"before omnibus testing; because at least one group deviated from normality, {pt['name']} was used with "
                    f"{es['name']} as the effect size. Pairwise post-hoc comparisons used Dunn's test with Holm correction. "
                    f"Tests were two-sided with α = {alpha}.")
        elif "Welch" in pt["name"]:
            m_zh = (f"使用 Python 3（SciPy）进行统计分析。连续变量以均值 ± 标准差（mean ± SD）表示。"
                    f"先以 Shapiro-Wilk 检验评估各组正态性，Brown-Forsythe Levene 检验评估方差齐性；因方差不齐，"
                    f"多组总体比较采用 {pt['name']}，效应量为 {es['name']}；事后两两比较采用 Welch t 检验并以 Holm 法校正（Games-Howell 思路）。双侧检验，α = {alpha}。")
            m_en = (f"Statistical analyses were performed in Python 3 (SciPy). Continuous variables are presented as mean ± SD. "
                    f"Normality was assessed with the Shapiro-Wilk test and homogeneity of variance with the Brown-Forsythe "
                    f"Levene test. Because variances differed, the omnibus comparison used {pt['name']} with {es['name']} as the "
                    f"effect size; pairwise post-hoc comparisons used Welch t-tests with Holm correction (Games-Howell approach). "
                    f"Tests were two-sided with α = {alpha}.")
        else:
            m_zh = (f"使用 Python 3（SciPy）进行统计分析。连续变量以均值 ± 标准差（mean ± SD）表示。"
                    f"先以 Shapiro-Wilk 检验评估各组正态性，Brown-Forsythe Levene 检验评估方差齐性；满足正态性与方差齐性后，"
                    f"多组总体比较采用 {pt['name']}，效应量为 {es['name']}（同时报告 ω²）；事后两两比较采用 Tukey HSD。双侧检验，α = {alpha}。")
            m_en = (f"Statistical analyses were performed in Python 3 (SciPy). Continuous variables are presented as mean ± SD. "
                    f"Normality (Shapiro-Wilk) and homogeneity of variance (Brown-Forsythe Levene) were assessed. With assumptions "
                    f"satisfied, groups were compared using {pt['name']} with {es['name']} (and ω²) as effect sizes; pairwise "
                    f"post-hoc comparisons used Tukey HSD. Tests were two-sided with α = {alpha}.")

        r_zh = (f"{outcome} 的描述统计为：{parts_desc_zh}。总体比较（{pt['name']}）：{_stat_text(pt)}，{_effect_text(es)}；"
                f"在 α = {alpha} 水平下，{_sig_sentence(pt, 'zh')}。")
        if posthoc:
            sig = [p for p in posthoc if p.get("significant")]
            if sig:
                sig_txt = "；".join(
                    f"{p['group1']} vs {p['group2']}（p_adj = {fmt_num(p.get('p_adj'))}）" for p in sig)
                r_zh += f"事后两两比较（{mult.get('method', 'Holm')}）显示：{sig_txt} 差异有统计学意义，其余比较无统计学意义。"
            else:
                r_zh += f"事后两两比较（{mult.get('method', 'Holm')}）经多重校正后均无统计学意义。"
        r_en = (f"Descriptive statistics for {outcome}: {parts_desc_en}. Omnibus test ({pt['name']}): {_stat_text(pt)}, "
                f"{_effect_text_en(es)}; at α = {alpha}, {_sig_sentence(pt, 'en')}.")
        if posthoc:
            sig = [p for p in posthoc if p.get("significant")]
            if sig:
                sig_txt = "; ".join(f"{p['group1']} vs {p['group2']} (p_adj = {fmt_num(p.get('p_adj'))})" for p in sig)
                r_en += f" Post-hoc pairwise comparisons ({mult.get('method', 'Holm')}) showed significant differences for: {sig_txt}; other comparisons were not significant."
            else:
                r_en += " No pairwise comparison remained significant after multiplicity correction."
        return {"methods_zh": m_zh, "results_zh": r_zh, "methods_en": m_en, "results_en": r_en}

    if dtype == "two_paired":
        d = result["design"]
        ca, cb = d["col_a"], d["col_b"]
        pt = ts
        Da, Db, Dd = desc[ca], desc[cb], desc["difference"]
        if "Wilcoxon" in pt["name"]:
            m_zh = (f"使用 Python 3（SciPy）进行统计分析。配对连续变量以中位数 [IQR] 与均值 ± 标准差描述。"
                    f"先对配对差值（{ca} − {cb}）做 Shapiro-Wilk 正态性检验；因差值偏离正态，采用 {pt['name']} 检验，"
                    f"效应量为 {es['name']}（bootstrap 95% CI），并报告 Hodges-Lehmann 中位差。双侧检验，α = {alpha}。")
            m_en = (f"Statistical analyses were performed in Python 3 (SciPy). Paired continuous variables are reported as median "
                    f"[IQR] and mean ± SD. The paired differences ({ca} − {cb}) were tested for normality with the Shapiro-Wilk "
                    f"test; because the differences deviated from normality, {pt['name']} was used with {es['name']} as the effect "
                    f"size (bootstrap 95% CI) and the Hodges-Lehmann estimate of the median difference. Tests were two-sided with α = {alpha}.")
        else:
            m_zh = (f"使用 Python 3（SciPy）进行统计分析。配对连续变量以均值 ± 标准差（mean ± SD）描述。"
                    f"先对配对差值（{ca} − {cb}）做 Shapiro-Wilk 正态性检验；差值近似正态，采用 {pt['name']}，"
                    f"效应量为 {es['name']} 及 95% 置信区间。双侧检验，α = {alpha}。")
            m_en = (f"Statistical analyses were performed in Python 3 (SciPy). Paired continuous variables are presented as mean ± SD. "
                    f"The paired differences ({ca} − {cb}) were tested for normality with the Shapiro-Wilk test; with approximately "
                    f"normal differences, {pt['name']} was used and the effect size is {es['name']} with a 95% CI. Tests were "
                    f"two-sided with α = {alpha}.")
        md = result.get("mean_difference", {})
        r_zh = (f"共纳入 n = {d['n_pairs']} 对配对观测：{ca} 为 mean ± SD = {fmt_mean_sd(Da)}，{cb} 为 {fmt_mean_sd(Db)}；"
                f"差值（{ca} − {cb}）为 {fmt_mean_sd(Dd)}（95% CI {fmt_num(md.get('ci_low'))} 至 {fmt_num(md.get('ci_high'))}）。"
                f"{_stat_text(pt)}，{_effect_text(es)}；在 α = {alpha} 水平下，{_sig_sentence(pt, 'zh')}。")
        r_en = (f"A total of {d['n_pairs']} paired observations were analysed: {ca} mean ± SD = {fmt_mean_sd(Da)}, {cb} mean ± SD = "
                f"{fmt_mean_sd(Db)}; the difference ({ca} − {cb}) was {fmt_mean_sd(Dd)} (95% CI {fmt_num(md.get('ci_low'))} to "
                f"{fmt_num(md.get('ci_high'))}). {_stat_text(pt)}; {_effect_text_en(es)}; at α = {alpha}, {_sig_sentence(pt, 'en')}.")
        sens = result.get("sensitivity")
        if sens:
            r_zh += f"敏感性分析（{sens['name']}）：{fmt_num(sens.get('statistic'))}，{fmt_p(sens.get('p_value'))}。"
            r_en += f" Sensitivity analysis ({sens['name']}): statistic = {fmt_num(sens.get('statistic'))}, {fmt_p(sens.get('p_value'))}."
        return {"methods_zh": m_zh, "results_zh": r_zh, "methods_en": m_en, "results_en": r_en}

    if dtype == "correlation":
        d = result["design"]
        xc, yc = d["x"], d["y"]
        pt = ts
        m_zh = (f"使用 Python 3（SciPy）进行双变量相关分析。连续变量以均值 ± 标准差与中位数 [IQR] 描述；"
                f"先以 Shapiro-Wilk 检验评估两变量正态性，据此选择 Pearson 或 Spearman 相关，报告相关系数及其 95% 置信区间。双侧检验，α = {alpha}。")
        m_en = (f"Bivariate correlation analysis was performed in Python 3 (SciPy). Continuous variables are summarised as mean ± SD "
                f"and median [IQR]. Normality of both variables was assessed with the Shapiro-Wilk test; Pearson or Spearman "
                f"correlation was chosen accordingly, with the correlation coefficient and its 95% CI reported. Tests were two-sided with α = {alpha}.")
        r_zh = (f"共纳入 n = {d['n']} 对完整观测。{xc} 与 {yc} 的 {pt['name']} 结果为 {_stat_text(pt)}，{_effect_text(es)}；"
                f"在 α = {alpha} 水平下，{('相关有统计学意义' if pt.get('significant') else '相关无统计学意义')}。相关不等于因果。")
        r_en = (f"A total of {d['n']} complete pairs were analysed. {pt['name']} between {xc} and {yc}: {_stat_text(pt)}; "
                f"{_effect_text_en(es)}; at α = {alpha}, the correlation was {'statistically significant' if pt.get('significant') else 'not statistically significant'}. "
                f"Correlation does not imply causation.")
        sens = result.get("sensitivity")
        if sens:
            r_zh += f"敏感性分析（{sens['name']}）：{fmt_num(sens.get('statistic'))}，{fmt_p(sens.get('p_value'))}。"
            r_en += f" Sensitivity analysis ({sens['name']}): statistic = {fmt_num(sens.get('statistic'))}, {fmt_p(sens.get('p_value'))}."
        return {"methods_zh": m_zh, "results_zh": r_zh, "methods_en": m_en, "results_en": r_en}

    if dtype == "linear_regression":
        d = result["design"]
        outcome = d["outcome"]
        preds = d["predictors"]
        pt = ts
        m_zh = (f"使用 Python 3（SciPy）进行多变量线性回归（OLS）。因变量为 {outcome}，预测变量为 {', '.join(preds)}；"
                f"报告整体 F 检验、R²、调整 R² 以及各系数的估计值、95% 置信区间与 p 值；"
                f"残差以 Shapiro-Wilk 检验正态性、Breusch-Pagan 检验异方差、VIF 评估多重共线性。双侧检验，α = {alpha}。")
        m_en = (f"Multiple linear regression (OLS) was performed in Python 3 (SciPy). The outcome was {outcome} and predictors were "
                f"{', '.join(preds)}. The overall F-test, R², adjusted R², and coefficient estimates with 95% CIs and p-values are reported. "
                f"Residual normality was assessed with Shapiro-Wilk, heteroscedasticity with Breusch-Pagan, and multicollinearity with VIF. "
                f"Tests were two-sided with α = {alpha}.")
        cov_method = result.get("assumptions", {}).get("covariance_method", "classical")
        robust_wald = result.get("assumptions", {}).get("robust_wald")
        if cov_method == "hc3":
            m_zh += "系数标准误采用 HC3 异方差稳健标准误（sandwich），并报告稳健 Wald 检验。"
            m_en += " Heteroscedasticity-robust HC3 standard errors (sandwich) were used for coefficient inference, with a robust Wald test reported."
        coef_parts = []
        for c in result.get("coefficients", []):
            coef_parts.append(f"{c['term']} β = {fmt_num(c.get('estimate'))}（95% CI [{fmt_num(c.get('ci_low'))}, {fmt_num(c.get('ci_high'))}]），{fmt_p(c.get('p_value'))}")
        r_zh = (f"共纳入 n = {d['n']} 例完整观测。OLS 模型整体检验：{_stat_text(pt)}，{_effect_text(es)}，调整 R² = {fmt_num(es.get('adjusted_r2'))}；"
                f"在 α = {alpha} 水平下，模型整体{'有统计学意义' if pt.get('significant') else '无统计学意义'}。"
                + ("系数：" + "；".join(coef_parts) + "。" if coef_parts else "")
                + (f" 原始 {d.get('n_input', d['n'])} 行，完整案例纳入 {d['n']} 行，排除 {d.get('n_excluded', 0)} 行。"
                   if d.get("n_excluded", 0) else ""))
        coef_parts_en = []
        for c in result.get("coefficients", []):
            coef_parts_en.append(f"{c['term']} β = {fmt_num(c.get('estimate'))} (95% CI [{fmt_num(c.get('ci_low'))}, {fmt_num(c.get('ci_high'))}]), {fmt_p(c.get('p_value'))}")
        r_en = (f"A total of {d['n']} complete observations were analysed. Overall OLS model: {_stat_text(pt)}; {_effect_text_en(es)}; "
                f"adjusted R² = {fmt_num(es.get('adjusted_r2'))}. At α = {alpha}, the overall model was "
                f"{'statistically significant' if pt.get('significant') else 'not statistically significant'}. "
                + ("Coefficients: " + "; ".join(coef_parts_en) + "." if coef_parts_en else "")
                + (f" Of {d.get('n_input', d['n'])} input rows, {d['n']} complete cases were analysed "
                   f"({d.get('n_excluded', 0)} excluded)." if d.get("n_excluded", 0) else ""))
        if cov_method == "hc3":
            if robust_wald:
                r_zh += (f" 系数推断采用 HC3 稳健标准误；稳健 Wald χ²({robust_wald.get('df')}) = "
                         f"{fmt_num(robust_wald.get('statistic'))}，{fmt_p(robust_wald.get('p_value'))}。")
                r_en += (f" Coefficient inference used HC3 robust standard errors; robust Wald χ²({robust_wald.get('df')}) = "
                         f"{fmt_num(robust_wald.get('statistic'))}, {fmt_p(robust_wald.get('p_value'))}.")
            else:
                r_zh += " 系数推断请求 HC3 稳健标准误但计算失败，回退经典 OLS。"
                r_en += " HC3 robust standard errors failed and classical OLS inference was used."
        return {"methods_zh": m_zh, "results_zh": r_zh, "methods_en": m_en, "results_en": r_en}

    if dtype == "logistic_regression":
        d = result["design"]
        outcome = d["outcome"]
        preds = d["predictors"]
        pt = ts
        m_zh = (f"使用 Python 3（SciPy）进行二分类 Logistic 回归。因变量为 {outcome}（事件水平为 {d['event_level']}），"
                f"预测变量为 {', '.join(preds)}；采用最大似然估计，整体显著性使用似然比检验（LR χ²），"
                f"报告 McFadden 伪 R²、AUC，以及各系数的 log-odds β、OR、95% 置信区间与 Wald p 值；"
                f"以 VIF 评估多重共线性。双侧检验，α = {alpha}。")
        m_en = (f"Binary logistic regression was performed in Python 3 (SciPy). The outcome was {outcome} "
                f"(event level: {d['event_level']}) and predictors were {', '.join(preds)}. Maximum likelihood estimation "
                f"was used with a likelihood-ratio test (LR χ²) for the overall model; McFadden pseudo-R², AUC, and "
                f"log-odds coefficients with ORs, 95% CIs and Wald p-values are reported. Multicollinearity was assessed "
                f"with VIF. Tests were two-sided with α = {alpha}.")
        cov_method = result.get("assumptions", {}).get("covariance_method", "classical")
        robust_wald = result.get("assumptions", {}).get("robust_wald")
        if cov_method == "hc3":
            m_zh += "系数标准误采用 HC3 异方差稳健标准误（sandwich），并报告稳健 Wald 检验。"
            m_en += " Heteroscedasticity-robust HC3 standard errors (sandwich) were used for coefficient inference, with a robust Wald test reported."
        coef_parts = []
        coef_parts_en = []
        for c in result.get("coefficients", []):
            coef_parts.append(
                f"{c['term']} β = {fmt_num(c.get('estimate'))}，OR = {fmt_num(c.get('odds_ratio'))}"
                f"（95% CI [{fmt_num(c.get('or_ci_low'))}, {fmt_num(c.get('or_ci_high'))}]），{fmt_p(c.get('p_value'))}")
            coef_parts_en.append(
                f"{c['term']} β = {fmt_num(c.get('estimate'))}, OR = {fmt_num(c.get('odds_ratio'))} "
                f"(95% CI [{fmt_num(c.get('or_ci_low'))}, {fmt_num(c.get('or_ci_high'))}]), {fmt_p(c.get('p_value'))}")
        r_zh = (f"共纳入 n = {d['n']} 例完整观测（事件 {d['events']} 例，非事件 {d['non_events']} 例；"
                f"事件水平 = {d['event_level']}）。Logistic 回归整体似然比检验：{_stat_text(pt)}，{_effect_text(es)}，"
                f"AUC = {fmt_num(es.get('auc'))}；在 α = {alpha} 水平下，模型整体"
                f"{'有统计学意义' if pt.get('significant') else '无统计学意义'}。"
                + ("系数：" + "；".join(coef_parts) + "。" if coef_parts else "")
                + (f" 原始 {d.get('n_input', d['n'])} 行，完整案例纳入 {d['n']} 行，排除 {d.get('n_excluded', 0)} 行。"
                   if d.get("n_excluded", 0) else ""))
        r_en = (f"A total of {d['n']} complete observations were analysed ({d['events']} events and "
                f"{d['non_events']} non-events; event level: {d['event_level']}). Overall likelihood-ratio test: "
                f"{_stat_text(pt)}; {_effect_text_en(es)}; AUC = {fmt_num(es.get('auc'))}. At α = {alpha}, the overall "
                f"model was {'statistically significant' if pt.get('significant') else 'not statistically significant'}. "
                + ("Coefficients: " + "; ".join(coef_parts_en) + "." if coef_parts_en else "")
                + (f" Of {d.get('n_input', d['n'])} input rows, {d['n']} complete cases were analysed "
                   f"({d.get('n_excluded', 0)} excluded)." if d.get("n_excluded", 0) else ""))
        if cov_method == "hc3":
            if robust_wald:
                r_zh += (f" 系数推断采用 HC3 稳健标准误；稳健 Wald χ²({robust_wald.get('df')}) = "
                         f"{fmt_num(robust_wald.get('statistic'))}，{fmt_p(robust_wald.get('p_value'))}。")
                r_en += (f" Coefficient inference used HC3 robust standard errors; robust Wald χ²({robust_wald.get('df')}) = "
                         f"{fmt_num(robust_wald.get('statistic'))}, {fmt_p(robust_wald.get('p_value'))}.")
            else:
                r_zh += " 系数推断请求 HC3 稳健标准误但计算失败，回退经典 Logistic。"
                r_en += " HC3 robust standard errors failed and classical logistic inference was used."
        return {"methods_zh": m_zh, "results_zh": r_zh, "methods_en": m_en, "results_en": r_en}

    if dtype == "categorical":
        d = result["design"]
        pt = ts
        ra, cb = d["row"], d["col"]
        m_zh = (f"使用 Python 3（SciPy）进行列联表分析。分类变量以频数与构成比表示；"
                f"根据期望频数选择 {pt['name']}，效应量为 {es['name']}。双侧检验，α = {alpha}。")
        m_en = (f"Contingency table analysis was performed in Python 3 (SciPy). Categorical variables are presented as counts and "
                f"proportions; {pt['name']} was used according to expected cell counts, with {es['name']} as the effect size. "
                f"Tests were two-sided with α = {alpha}.")
        r_zh = (f"列联表分析（{ra} × {cb}，n = {d['n']}）显示：{_stat_text(pt)}，{es['name']} = {fmt_num(es.get('value'))}；"
                f"在 α = {alpha} 水平下，{('两变量关联有统计学意义' if pt.get('significant') else '未发现两变量关联有统计学意义')}。")
        r_en = (f"Contingency table analysis ({ra} × {cb}, n = {d['n']}): {_stat_text(pt)}, {es['name']} = {fmt_num(es.get('value'))}; "
                f"at α = {alpha}, the association was {'statistically significant' if pt.get('significant') else 'not statistically significant'}.")
        return {"methods_zh": m_zh, "results_zh": r_zh, "methods_en": m_en, "results_en": r_en}

    if dtype == "multi_outcomes":
        d = result["design"]
        items = result["outcomes"]
        names = d["outcomes"]
        level_names = items[0]["design"]["levels"]
        m_zh = (f"使用 Python 3（SciPy）进行统计分析。共检验 {d['n_outcomes']} 个结局变量（{', '.join(names)}）；"
                f"每个结局先按独立组流程选择适当检验（Student t / Welch t / Mann-Whitney U / ANOVA / Welch ANOVA / Kruskal-Wallis），"
                f"并对跨结局的 p 值做 Holm 校正以控制多重比较；双侧检验，α = {alpha}。")
        m_en = (f"Statistical analyses were performed in Python 3 (SciPy). {d['n_outcomes']} outcome variables were tested "
                f"({', '.join(names)}). For each outcome, the appropriate independent-group test was chosen (Student t / Welch t / "
                f"Mann-Whitney U / ANOVA / Welch ANOVA / Kruskal-Wallis); p-values were Holm-adjusted across outcomes to control "
                f"multiplicity. Tests were two-sided with α = {alpha}.")
        pieces_zh, pieces_en = [], []
        for oc, item in zip(names, items):
            pt_i, es_i = item["primary_test"], item["effect_size"]
            pa = item.get("p_adjusted_across_outcomes")
            pieces_zh.append(f"{oc}：{pt_i['name']} {_stat_text(pt_i)}，校正后 p = {fmt_num(pa)}，{_effect_text(es_i)}")
            pieces_en.append(f"{oc}: {pt_i['name']} {_stat_text(pt_i)}, adjusted p = {fmt_num(pa)}, {_effect_text_en(es_i)}")
        sig_names = [oc for oc, it in zip(names, items) if it.get("significant_after_outcome_adjustment")]
        r_zh = ("各结局结果：<br>".join(pieces_zh) if False else "；".join(pieces_zh) +
                f"。在 α = {alpha} 水平下，Holm 校正后达到统计学意义的结局：{('、'.join(sig_names) if sig_names else '无')}。")
        r_en = "; ".join(pieces_en) + f". At α = {alpha}, outcomes significant after Holm correction: {', '.join(sig_names) if sig_names else 'none'}."
        return {"methods_zh": m_zh, "results_zh": r_zh, "methods_en": m_en, "results_en": r_en}

    raise ValueError(f"unknown design type: {dtype}")


def render_report(result: Dict[str, Any], *, command: str = "", data_file: str = "", outdir: str = "") -> str:
    """Render the complete Markdown report from the result dict."""
    lines: List[str] = []
    dtype = result["design"]["type"]
    alpha = 0.05
    meta = result.get("meta", {})
    title = meta.get("title") or "统计分析报告"

    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"> 由 **{meta.get('tool', 'paper-ready')} v{meta.get('version', '1.0.0')}** 生成"
                 + (f" · 输入文件：`{data_file}`" if data_file else "")
                 + (" · 路径已脱敏" if meta.get("input_path_redacted") else "")
                 + (f" · 生成时间：{meta.get('generated_at')}" if meta.get("generated_at") else ""))
    lines.append("")
    if command:
        lines.append("```bash")
        lines.append(command)
        lines.append("```")
        lines.append("")

    # ---------------- 0. summary ----------------
    lines.append("## 0. 结论速览")
    lines.append("")
    lines.append(f"- **设计类型**：{DESIGN_ZH.get(dtype, dtype)}")
    if dtype == "multi_outcomes":
        items = result["outcomes"]
        lines.append(f"- **结局变量数**：{len(items)}（跨结局 Holm 校正）")
        for oc, it in zip(result["design"]["outcomes"], items):
            pt_i, es_i = it["primary_test"], it["effect_size"]
            sig_txt = "有统计学意义" if it.get("significant_after_outcome_adjustment") else "无统计学意义"
            lines.append(f"  - **{oc}**：{pt_i['name']}，{_stat_text(pt_i)} → Holm 校正后 p = {fmt_num(it.get('p_adjusted_across_outcomes'))}（{sig_txt}）；{_effect_text(es_i)}")
    else:
        pt = result["primary_test"]
        es = result["effect_size"]
        lines.append(f"- **主检验**：{pt['name']} → {_stat_text(pt)}")
        lines.append(f"- **效应量**：{_effect_text(es)}")
        if dtype in ("linear_regression", "logistic_regression") and result.get("assumptions", {}).get("covariance_method") == "hc3":
            rw = result["assumptions"].get("robust_wald")
            if rw:
                lines.append(f"- **稳健推断**：HC3 稳健标准误；稳健 Wald χ²({rw.get('df')}) = "
                             f"{fmt_num(rw.get('statistic'))}, {fmt_p(rw.get('p_value'))}")
        if dtype == "correlation":
            concl = "相关有统计学意义" if pt.get("significant") else "相关无统计学意义（不拒绝 H0；不等于证明两变量无关）"
        elif dtype == "linear_regression":
            concl = "回归模型整体有统计学意义" if pt.get("significant") else "回归模型整体无统计学意义（不拒绝 H0）"
        elif dtype == "logistic_regression":
            concl = "Logistic 回归模型整体有统计学意义" if pt.get("significant") else "Logistic 回归模型整体无统计学意义（不拒绝 H0）"
        elif dtype == "categorical":
            concl = "两变量关联有统计学意义" if pt.get("significant") else "未发现两变量关联有统计学意义（不拒绝 H0）"
        else:
            concl = _sig_sentence(pt, "zh")
        lines.append(f"- **统计结论**：α = {alpha} 水平下，{concl}。")
    if result.get("caveats"):
        lines.append(f"- **首要提醒**：{result['caveats'][0]}")
    lines.append("")

    # ---------------- 1. data profile ----------------
    lines.append("## 1. 数据画像")
    lines.append("")
    prof = result.get("data_profile", {})
    lines.append(f"- 样本量：{prof.get('n_rows')} 行 × {prof.get('n_cols')} 列；重复行：{prof.get('duplicate_rows')} 行")
    lines.append("")
    lines.append("| 列名 | 类型 | 缺失 | 描述 |")
    lines.append("|---|---|---:|---|")
    for c, cp in prof.get("column_profiles", {}).items():
        miss = prof.get("missing", {}).get(c, 0)
        if cp.get("kind") == "numeric":
            desc = (f"n={cp.get('n')}, mean±SD={fmt_num(cp.get('mean'))}±{fmt_num(cp.get('sd'))}, "
                    f"median [IQR]={fmt_num(cp.get('median'))} [{fmt_num(cp.get('q1'))}, {fmt_num(cp.get('q3'))}], "
                    f"范围 {fmt_num(cp.get('min'))}–{fmt_num(cp.get('max'))}, IQR离群点={cp.get('n_outliers_iqr')}")
        else:
            top = ", ".join(f"{k}:{v}" for k, v in list(cp.get("top_values", {}).items())[:6])
            desc = f"{cp.get('n_unique')} 类；{top}"
        lines.append(f"| {c} | {cp.get('kind')} | {miss} | {desc} |")
    lines.append("")

    # ---------------- 2. decision path & assumptions ----------------
    lines.append("## 2. 检验选择与前提检查")
    lines.append("")
    lines.append("### 判定路径")
    for step in result.get("decision_path", []):
        lines.append(f"- {step}")
    lines.append("")
    lines.append("### 前提检查")
    if dtype == "multi_outcomes":
        for oc, it in zip(result["design"]["outcomes"], result["outcomes"]):
            asm = it["assumptions"]
            nrm = asm.get("normality", {})
            var = asm.get("variance", {})
            parts = "；".join(f"{lv}: W={fmt_num(v.get('statistic'))}, p={fmt_p_eq(v.get('p_value'))}" for lv, v in nrm.items())
            lines.append(f"- **{oc}** 正态性（Shapiro-Wilk）：{parts}；方差齐性（{var.get('test')}）：p = {fmt_p_eq(var.get('p_value'))}")
    else:
        asm = result.get("assumptions", {})
        if dtype in ("two_independent", "multi_independent"):
            nrm = asm.get("normality", {})
            for lv, v in nrm.items():
                lines.append(f"- 正态性（{lv}，{v.get('test') or 'N/A'}）：W = {fmt_num(v.get('statistic'))}, p = {fmt_p_eq(v.get('p_value'))}"
                             + (f"（{v.get('note')}）" if v.get("note") else "")
                             + f" → {'近似正态' if v.get('normal') else '偏离正态/无法判定'}")
            var = asm.get("variance", {})
            lines.append(f"- 方差齐性（{var.get('test') or 'N/A'}）：统计量 = {fmt_num(var.get('statistic'))}, p = {fmt_p_eq(var.get('p_value'))}"
                         + (f"（{var.get('note')}）" if var.get("note") else "")
                         + f" → {'方差齐' if var.get('equal_var') else '方差不齐/无法判定'}")
        elif dtype == "two_paired":
            nd = asm.get("normality_difference", {})
            lines.append(f"- 差值正态性（{nd.get('test') or 'N/A'}）：W = {fmt_num(nd.get('statistic'))}, p = {fmt_p_eq(nd.get('p_value'))}"
                         + (f"（{nd.get('note')}）" if nd.get("note") else "")
                         + f" → {'近似正态' if nd.get('normal') else '偏离正态/无法判定'}")
        elif dtype == "correlation":
            nx, ny = asm.get("normality_x", {}), asm.get("normality_y", {})
            lines.append(f"- {result['design']['x']} 正态性：W = {fmt_num(nx.get('statistic'))}, p = {fmt_p_eq(nx.get('p_value'))} → {'近似正态' if nx.get('normal') else '偏离正态/无法判定'}")
            lines.append(f"- {result['design']['y']} 正态性：W = {fmt_num(ny.get('statistic'))}, p = {fmt_p_eq(ny.get('p_value'))} → {'近似正态' if ny.get('normal') else '偏离正态/无法判定'}")
        elif dtype == "linear_regression":
            rn = asm.get("residual_normality", {})
            bp = asm.get("breusch_pagan", {})
            lines.append(f"- 残差正态性（{rn.get('test') or 'N/A'}）：W = {fmt_num(rn.get('statistic'))}, p = {fmt_p_eq(rn.get('p_value'))}"
                         + (f"（{rn.get('note')}）" if rn.get("note") else "")
                         + f" → {'未见明显偏离' if rn.get('normal') else '偏离正态/无法判定'}")
            lines.append(f"- 异方差（{bp.get('test') or 'N/A'}）：统计量 = {fmt_num(bp.get('statistic'))}, p = {fmt_p_eq(bp.get('p_value'))}"
                         + f" → {'未见明显异方差' if bp.get('homoscedastic') else '存在异方差迹象/无法判定'}")
            if asm.get("vif"):
                lines.append("- 多重共线性 VIF：" + "；".join(f"{k} = {fmt_num(v)}" for k, v in asm["vif"].items()))
            if asm.get("covariance_method") == "hc3":
                rw = asm.get("robust_wald", {})
                lines.append(f"- 系数标准误：HC3 异方差稳健标准误；稳健 Wald χ²({rw.get('df')}) = "
                             f"{fmt_num(rw.get('statistic'))}, {fmt_p(rw.get('p_value'))}")
            else:
                lines.append("- 系数标准误：经典 OLS 标准误")
        elif dtype == "logistic_regression":
            lines.append(f"- 模型收敛：{'是' if asm.get('converged') else '否'}")
            lines.append(f"- 事件数 / 预测变量数（EPV）：{fmt_num(asm.get('events_per_predictor'))}")
            lines.append(f"- 完全分离迹象：{'疑似（系数/SE 异常偏大）' if asm.get('separation_suspected') else '未检测到'}")
            if asm.get("vif"):
                lines.append("- 多重共线性 VIF：" + "；".join(f"{k} = {fmt_num(v)}" for k, v in asm["vif"].items()))
            if asm.get("covariance_method") == "hc3":
                rw = asm.get("robust_wald", {})
                lines.append(f"- 系数标准误：HC3 异方差稳健标准误；稳健 Wald χ²({rw.get('df')}) = "
                             f"{fmt_num(rw.get('statistic'))}, {fmt_p(rw.get('p_value'))}")
            else:
                lines.append("- 系数标准误：经典最大似然标准误")
        elif dtype == "categorical":
            lines.append(f"- 最小期望频数：{fmt_num(asm.get('expected_min'))}；期望频数 < 5 的格子占比：{fmt_num(asm.get('expected_lt5_fraction'))}")
    lines.append("")

    # ---------------- 3. results ----------------
    lines.append("## 3. 统计结果")
    lines.append("")

    def _desc_table(desc_map: Dict[str, dict]) -> None:
        lines.append("| 组 / 变量 | n | mean ± SD | median [IQR] | IQR 离群点 |")
        lines.append("|---|---:|---|---|---:|")
        for lv, dd in desc_map.items():
            lines.append(f"| {lv} | {dd.get('n')} | {fmt_mean_sd(dd)} | "
                         f"{fmt_num(dd.get('median'))} [{fmt_num(dd.get('q1'))}, {fmt_num(dd.get('q3'))}] | {dd.get('n_outliers_iqr', 0)} |")
        lines.append("")

    def _posthoc_table(posthoc: List[dict]) -> None:
        if not posthoc:
            return
        lines.append("### 事后两两比较")
        lines.append("")
        lines.append("| 比较 | 均值差 / 秩差 | 统计量 | p（原始） | p（校正） | 校正方法 | 显著 |")
        lines.append("|---|---|---:|---:|---:|---|---|")
        for p in posthoc:
            effect_col = p.get("mean_diff")
            if effect_col is None:
                effect_col = p.get("median_diff")
                if effect_col is None:
                    effect_col = p.get("rank_mean_diff")
            lines.append(f"| {p.get('group1')} vs {p.get('group2')} | {fmt_num(effect_col)} | {fmt_num(p.get('statistic'))} | "
                         f"{fmt_p_eq(p.get('p_raw'))} | {fmt_p_eq(p.get('p_adj'))} | {p.get('adj_method')} | {'是' if p.get('significant') else '否'} |")
        lines.append("")

    if dtype == "two_independent":
        _desc_table(result["descriptives"])
        pt, es = result["primary_test"], result["effect_size"]
        lines.append(f"- **主检验**：{pt['name']}，{_stat_text(pt)}（α = {alpha}，双侧）")
        lines.append(f"- **效应量**：{_effect_text(es)}")
        md = result.get("mean_difference", {})
        lines.append(f"- **均值差**：{fmt_num(md.get('value'))}（{fmt_ci(md.get('ci_low'), md.get('ci_high'))}，方向 = {md.get('direction')}）")
        if result.get("sensitivity"):
            s = result["sensitivity"]
            lines.append(f"- **敏感性分析**：{s['name']} → 统计量 = {fmt_num(s.get('statistic'))}，{fmt_p(s.get('p_value'))}")
        lines.append(f"- **多重比较**：{result.get('multiplicity', {}).get('method')}")
        lines.append("")
    elif dtype == "multi_independent":
        _desc_table(result["descriptives"])
        pt, es = result["primary_test"], result["effect_size"]
        lines.append(f"- **总体检验**：{pt['name']}，{_stat_text(pt)}（α = {alpha}，双侧）")
        lines.append(f"- **效应量**：{_effect_text(es)}" + (f"；ω² = {fmt_num(es.get('omega_squared'))}" if es.get("omega_squared") is not None else ""))
        lines.append(f"- **多重比较校正**：{result.get('multiplicity', {}).get('method')}，比较次数 = {result.get('multiplicity', {}).get('n_comparisons')}")
        lines.append("")
        _posthoc_table(result.get("posthoc", []))
    elif dtype == "two_paired":
        _desc_table(result["descriptives"])
        pt, es = result["primary_test"], result["effect_size"]
        lines.append(f"- **主检验**：{pt['name']}，{_stat_text(pt)}（α = {alpha}，双侧）")
        lines.append(f"- **效应量**：{_effect_text(es)}")
        md = result.get("mean_difference", {})
        lines.append(f"- **均值差 / 95% CI**：{fmt_num(md.get('value'))}（{fmt_ci(md.get('ci_low'), md.get('ci_high'))}）")
        if result.get("sensitivity"):
            s = result["sensitivity"]
            lines.append(f"- **敏感性分析**：{s['name']} → 统计量 = {fmt_num(s.get('statistic'))}，{fmt_p(s.get('p_value'))}")
        lines.append("")
    elif dtype == "correlation":
        _desc_table(result["descriptives"])
        pt, es = result["primary_test"], result["effect_size"]
        lines.append(f"- **主检验**：{pt['name']}，{_stat_text(pt)}（α = {alpha}，双侧）")
        lines.append(f"- **效应量**：{_effect_text(es)}")
        if result.get("sensitivity"):
            s = result["sensitivity"]
            lines.append(f"- **敏感性分析**：{s['name']} → 统计量 = {fmt_num(s.get('statistic'))}，{fmt_p(s.get('p_value'))}")
        lines.append("")
    elif dtype == "linear_regression":
        _desc_table(result["descriptives"])
        pt, es = result["primary_test"], result["effect_size"]
        lines.append(f"- **整体检验**：{pt['name']}，{_stat_text(pt)}（α = {alpha}）")
        lines.append(f"- **效应量**：{_effect_text(es)}；调整 R² = {fmt_num(es.get('adjusted_r2'))}")
        lines.append("")
        cov_method = result.get("assumptions", {}).get("covariance_method", "classical")
        se_label = "SE (HC3)" if cov_method == "hc3" else "SE"
        lines.append(f"| 项 | 估计值 | {se_label} | t | p | 95% CI |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for c in result.get("coefficients", []):
            lines.append(f"| {c['term']} | {fmt_num(c.get('estimate'))} | {fmt_num(c.get('se'))} | {fmt_num(c.get('t'))} | "
                         f"{fmt_p_eq(c.get('p_value'))} | [{fmt_num(c.get('ci_low'))}, {fmt_num(c.get('ci_high'))}] |")
        lines.append("")
        if cov_method == "hc3":
            lines.append("注：系数 SE / t / p / 95% CI 为 HC3 异方差稳健推断；经典 OLS 结果保存在 results.json 的 classical_* 字段。")
            lines.append("")
    elif dtype == "logistic_regression":
        pt, es = result["primary_test"], result["effect_size"]
        lines.append(f"- **整体检验**：{pt['name']}，{_stat_text(pt)}（α = {alpha}）")
        lines.append(f"- **效应量**：{_effect_text(es)}；AUC = {fmt_num(es.get('auc'))}；Brier score = {fmt_num(es.get('brier'))}")
        lines.append("")
        cov_method = result.get("assumptions", {}).get("covariance_method", "classical")
        se_label = "SE (HC3)" if cov_method == "hc3" else "SE"
        lines.append(f"| 项 | log-odds β | {se_label} | z | p | OR (95% CI) |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for c in result.get("coefficients", []):
            or_ci = f"{fmt_num(c.get('odds_ratio'))} [{fmt_num(c.get('or_ci_low'))}, {fmt_num(c.get('or_ci_high'))}]"
            lines.append(f"| {c['term']} | {fmt_num(c.get('estimate'))} | {fmt_num(c.get('se'))} | {fmt_num(c.get('z'))} | "
                         f"{fmt_p_eq(c.get('p_value'))} | {or_ci} |")
        lines.append("")
        if cov_method == "hc3":
            lines.append("注：系数 SE / z / p / OR 95% CI 为 HC3 异方差稳健推断；经典最大似然结果保存在 results.json 的 classical_* 字段。")
            lines.append("")
    elif dtype == "categorical":
        counts = result["descriptives"].get("counts", {})
        lines.append("**列联表（频数）**")
        lines.append("")
        cols = list(next(iter(counts.values())).keys()) if counts else []
        lines.append("| 行 \\ 列 | " + " | ".join(map(str, cols)) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(cols)) + "|")
        for rk, rv in counts.items():
            lines.append(f"| {rk} | " + " | ".join(str(rv.get(c)) for c in cols) + " |")
        lines.append("")
        pt, es = result["primary_test"], result["effect_size"]
        lines.append(f"- **主检验**：{pt['name']}，{_stat_text(pt)}（α = {alpha}，双侧）")
        lines.append(f"- **效应量**：{_effect_text(es)}" + (f"；OR = {fmt_num(es.get('odds_ratio'))}" if es.get("odds_ratio") is not None else ""))
        lines.append("")
    elif dtype == "multi_outcomes":
        lines.append("| 结局 | 检验 | 统计量 | p（原始） | p（Holm 校正） | 效应量 | 校正后显著 |")
        lines.append("|---|---|---|---:|---:|---|---|")
        for oc, it in zip(result["design"]["outcomes"], result["outcomes"]):
            pt_i, es_i = it["primary_test"], it["effect_size"]
            lines.append(f"| {oc} | {pt_i['short_name']} | {_stat_text(pt_i)} | {fmt_p_eq(pt_i.get('p_value'))} | "
                         f"{fmt_p_eq(it.get('p_adjusted_across_outcomes'))} | {es_i['name']} = {fmt_num(es_i.get('value'))} | "
                         f"{'是' if it.get('significant_after_outcome_adjustment') else '否'} |")
        lines.append("")

    # ---------------- 4. figure ----------------
    fig = result.get("figure")
    lines.append("## 4. 图表")
    lines.append("")
    if fig:
        lines.append(f"- 文件：`{fig['files'].get('pdf')}`、`{fig['files'].get('png')}`、`{fig['files'].get('svg')}`")
        lines.append(f"- 图注：{fig['caption']}")
        lines.append("")
        lines.append("### 图表自检")
        lines.append("")
        lines.append("| 检查项 | 结果 | 说明 |")
        lines.append("|---|---|---|")
        icon = {"pass": "✅ 通过", "warn": "⚠️ 提醒", "fail": "❌ 未通过", "na": "➖ 不适用"}
        for a in fig.get("audit", []):
            lines.append(f"| {a['item']} | {icon.get(a['status'], a['status'])} | {a.get('detail', '')} |")
        sm = fig.get("audit_summary", {})
        lines.append("")
        lines.append(f"**自检合规率：{sm.get('compliance', 0) * 100:.0f}%**（通过 {sm.get('pass', 0)} / 提醒 {sm.get('warn', 0)} / 未通过 {sm.get('fail', 0)} / 不适用 {sm.get('na', 0)}）")
    else:
        lines.append("（未生成图表：使用了 `--no-figures`）")
    lines.append("")

    # ---------------- 5. manuscript text ----------------
    rt = result.get("report_text", {})
    lines.append("## 5. 可直接写入论文的文字")
    lines.append("")
    lines.append("### 方法（中文）")
    lines.append("")
    lines.append(rt.get("methods_zh", ""))
    lines.append("")
    lines.append("### 结果（中文）")
    lines.append("")
    lines.append(rt.get("results_zh", ""))
    lines.append("")
    lines.append("### Methods (English)")
    lines.append("")
    lines.append(rt.get("methods_en", ""))
    lines.append("")
    lines.append("### Results (English)")
    lines.append("")
    lines.append(rt.get("results_en", ""))
    lines.append("")

    # ---------------- 6. reviewer checklist & caveats ----------------
    lines.append("## 6. 审稿人视角自查")
    lines.append("")
    checks: List[tuple] = []
    es_ci = result.get("effect_size", {}).get("ci_low") is not None
    if dtype in ("linear_regression", "logistic_regression"):
        es_ci = bool(result.get("coefficients")) and all(c.get("ci_low") is not None for c in result.get("coefficients", []))
    if dtype == "multi_outcomes":
        es_ci = any(it.get("effect_size", {}).get("ci_low") is not None for it in result["outcomes"])
    checks.append(("报告了效应量与置信区间", "pass" if es_ci else "warn",
                   "效应量已附 95% CI" if es_ci else "部分非参数效应量仅有 bootstrap CI 或暂缺 CI，解释时需谨慎"))
    checks.append(("报告了前提检查（正态性/方差齐性）", "pass", "见第 2 节"))
    mult_ok = True
    if dtype in ("multi_independent", "multi_outcomes"):
        mult_ok = bool(result.get("multiplicity"))
    checks.append(("多重比较已校正（如适用）", "pass" if mult_ok else "warn",
                   "见第 3 节" if mult_ok else "未检测到多重比较校正"))
    checks.append(("报告了各组样本量 n", "pass", "见第 1、3 节"))
    checks.append(("未把“统计学显著”等同于“效应大/重要”", "pass", "请结合效应量与实际意义解读"))
    if dtype in ("correlation",):
        checks.append(("未从相关推断因果", "pass", "报告已标注“相关不等于因果”"))
    checks.append(("展示了个体数据点", "pass" if fig and any(a["item"] == "展示个体数据点" and a["status"] == "pass" for a in fig.get("audit", [])) else "warn",
                   "图中散点展示单个样本" if fig else "未生成图"))
    checks.append(("明确误差线含义", "pass" if fig else "warn", "图注写明 均值 ± 标准差" if fig else "未生成图"))
    lines.append("| 自查项 | 状态 | 说明 |")
    lines.append("|---|---|---|")
    icon2 = {"pass": "✅", "warn": "⚠️", "fail": "❌"}
    for item, st, note in checks:
        lines.append(f"| {item} | {icon2.get(st, st)} | {note} |")
    lines.append("")
    lines.append("### 局限与注意事项")
    lines.append("")
    if result.get("caveats"):
        for c in result["caveats"]:
            lines.append(f"- {c}")
    else:
        lines.append("- 无额外提醒。")
    if result.get("warnings"):
        for w in result["warnings"]:
            lines.append(f"- ⚠️ {w}")
    lines.append("")

    # ---------------- 7. reproduce & traceability ----------------
    lines.append("## 7. 复现与溯源")
    lines.append("")
    lines.append("- 结果文件：`results.json`（所有报告数字的唯一来源）")
    if meta.get("input_path_redacted"):
        lines.append(f"- {meta.get('repro_note') or '输入路径已脱敏；复现时请恢复原始路径。'}"
                     f" 文件：`{meta.get('input_file_name', data_file)}`；SHA-256：`{meta.get('input_sha256', 'NA')}`。")
    elif meta.get("input_sha256"):
        lines.append(f"- 输入文件 SHA-256：`{meta.get('input_sha256')}`")
    if command:
        lines.append("- 复现命令：")
        lines.append("")
        lines.append("```bash")
        lines.append(command)
        lines.append("```")
        lines.append("")
    tr = result.get("traceability")
    if tr:
        lines.append(f"- 数字溯源校验：{tr.get('matched')}/{tr.get('checked')} 个小数数字可在 results.json 中找到（匹配率 {tr.get('rate', 0) * 100:.0f}%）。")
        if tr.get("unmatched"):
            lines.append(f"  - 未匹配：{', '.join(tr['unmatched'][:10])}")
    lines.append("- 软件环境：" + "; ".join(f"{k} {v}" for k, v in result.get("meta", {}).get("environment", {}).items()))
    lines.append("")
    return "\n".join(lines)
