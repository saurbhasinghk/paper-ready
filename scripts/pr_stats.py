#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""paper-ready / pr_stats.py

Statistical audit engine for experimental data.

Given a tabular dataset and a study design, it:
  1. profiles the data (missingness, duplicates, outliers, per-group descriptives);
  2. checks test assumptions (normality, homogeneity of variance);
  3. selects a primary test using a transparent decision tree;
  4. reports effect sizes with confidence intervals;
  5. performs post-hoc comparisons with multiplicity control;
  6. emits a fully traceable result dictionary (results.json).

Depends only on numpy, scipy, pandas (no statsmodels / no pingouin).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit

TOOL_NAME = "paper-ready"
TOOL_VERSION = "1.5.0"
RNG_SEED = 20261216
BOOTSTRAP_N = 1000

# Okabe-Ito colour-blind safe palette
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return None if (math.isnan(v) or math.isinf(v)) else v
    except Exception:
        return None


def _clean(x: Sequence[Any]) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(list(x)), errors="coerce").to_numpy(dtype=float)
    return arr[~np.isnan(arr)]


def _rng() -> np.random.Generator:
    return np.random.default_rng(RNG_SEED)


def _welch_df(s1: np.ndarray, s2: np.ndarray) -> float:
    n1, n2 = len(s1), len(s2)
    v1, v2 = s1.var(ddof=1) / n1, s2.var(ddof=1) / n2
    if v1 + v2 == 0:
        return float(n1 + n2 - 2)
    return float((v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1)))


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values (FWER)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return [float(v) for v in adj]


def bh_adjust(pvals: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg FDR adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = p[idx] * m / (rank + 1)
        running = min(running, val)
        adj[idx] = min(1.0, running)
    return [float(v) for v in adj]


# ---------------------------------------------------------------------------
# descriptives & assumption checks
# ---------------------------------------------------------------------------
def describe(x: Sequence[Any]) -> Dict[str, Any]:
    arr = _clean(x)
    n = int(len(arr))
    if n == 0:
        return {"n": 0}
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out_mask = (arr < lo) | (arr > hi)
    sd = float(arr.std(ddof=1)) if n > 1 else None
    return {
        "n": n,
        "mean": float(arr.mean()),
        "sd": sd,
        "sem": (float(sd / math.sqrt(n)) if sd is not None else None),
        "median": float(np.median(arr)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "skew": (float(stats.skew(arr, bias=False)) if n > 2 and sd not in (None, 0.0) else None),
        "n_outliers_iqr": int(out_mask.sum()),
        "outlier_values": [float(v) for v in arr[out_mask][:8]],
    }


def normality_check(x: Sequence[Any]) -> Dict[str, Any]:
    arr = _clean(x)
    n = int(len(arr))
    if n < 3:
        return {"test": None, "statistic": None, "p_value": None, "normal": None, "n": n,
                "note": "n < 3: normality cannot be tested"}
    if float(np.ptp(arr)) == 0.0:
        return {"test": None, "statistic": None, "p_value": None, "normal": None, "n": n,
                "note": "constant values: test undefined"}
    try:
        if n <= 5000:
            s, p = stats.shapiro(arr)
            name = "Shapiro-Wilk"
        else:
            s, p = stats.normaltest(arr)
            name = "D'Agostino K^2"
        return {"test": name, "statistic": _f(s), "p_value": _f(p),
                "normal": bool(p > 0.05), "n": n, "note": None}
    except Exception as exc:  # pragma: no cover - defensive
        return {"test": None, "statistic": None, "p_value": None, "normal": None, "n": n,
                "note": f"normality test failed: {exc}"}


def variance_check(groups: Sequence[np.ndarray]) -> Dict[str, Any]:
    usable = [g for g in groups if len(g) >= 2 and np.ptp(g) > 0]
    if len(usable) < 2:
        return {"test": None, "statistic": None, "p_value": None, "equal_var": None,
                "note": "fewer than two variable groups: variance test skipped"}
    try:
        s, p = stats.levene(*usable, center="median")
        return {"test": "Brown-Forsythe (Levene, median-centred)", "statistic": _f(s),
                "p_value": _f(p), "equal_var": bool(p > 0.05), "note": None}
    except Exception as exc:  # pragma: no cover
        return {"test": None, "statistic": None, "p_value": None, "equal_var": None,
                "note": f"variance test failed: {exc}"}


# ---------------------------------------------------------------------------
# effect sizes
# ---------------------------------------------------------------------------
def hedges_g(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    n1, n2 = len(a), len(b)
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    sp = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2)) if (n1 + n2 - 2) > 0 else float("nan")
    if sp == 0 or math.isnan(sp):
        return {"name": "Hedges' g", "value": None, "ci_low": None, "ci_high": None,
                "ci_method": "bootstrap percentile (1000 resamples)", "note": "zero pooled SD"}

    def _calc(x: np.ndarray, y: np.ndarray) -> Optional[float]:
        m1, m2 = len(x), len(y)
        if m1 < 2 or m2 < 2:
            return None
        v1, v2 = x.var(ddof=1), y.var(ddof=1)
        sp2 = math.sqrt(((m1 - 1) * v1 + (m2 - 1) * v2) / (m1 + m2 - 2))
        if sp2 == 0:
            return None
        dd = float((x.mean() - y.mean()) / sp2)
        jj = 1.0 - 3.0 / (4.0 * (m1 + m2) - 9.0) if (4.0 * (m1 + m2) - 9.0) != 0 else 1.0
        return float(dd * jj)

    d = float((a.mean() - b.mean()) / sp)
    j = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0) if (4.0 * (n1 + n2) - 9.0) != 0 else 1.0
    g_calc = _calc(a, b)
    g = float(g_calc if g_calc is not None else d * j)
    lo, hi = _boot_ci(_calc, a, b)
    return {"name": "Hedges' g", "value": g, "ci_low": lo, "ci_high": hi,
            "ci_method": "bootstrap percentile (1000 resamples)", "cohens_d": d}


def cohens_dz(diff: np.ndarray) -> Dict[str, Any]:
    n = len(diff)
    sd = diff.std(ddof=1) if n > 1 else float("nan")
    if sd == 0 or math.isnan(sd):
        return {"name": "Cohen's d_z", "value": None, "ci_low": None, "ci_high": None,
                "ci_method": "normal approximation", "note": "zero SD of differences"}
    dz = float(diff.mean() / sd)
    se = math.sqrt(1.0 / n + dz ** 2 / (2.0 * n))
    return {"name": "Cohen's d_z", "value": dz, "ci_low": float(dz - 1.96 * se),
            "ci_high": float(dz + 1.96 * se), "ci_method": "normal approximation"}


def _boot_ci(stat_fn, *arrays, seed: int = RNG_SEED, n_boot: int = BOOTSTRAP_N) -> Tuple[Optional[float], Optional[float]]:
    rng = _rng()
    vals = []
    try:
        for _ in range(n_boot):
            boots = [a[rng.integers(0, len(a), len(a))] for a in arrays]
            v = stat_fn(*boots)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                vals.append(v)
    except Exception:
        return None, None
    if len(vals) < n_boot * 0.5:
        return None, None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def rank_biserial_independent(a: np.ndarray, b: np.ndarray, u_stat: float) -> Dict[str, Any]:
    n1, n2 = len(a), len(b)
    r = 2.0 * u_stat / (n1 * n2) - 1.0
    lo, hi = _boot_ci(lambda x, y: 2.0 * stats.mannwhitneyu(x, y, alternative="two-sided").statistic / (len(x) * len(y)) - 1.0, a, b)
    return {"name": "rank-biserial correlation r", "value": float(r), "ci_low": lo, "ci_high": hi,
            "ci_method": "bootstrap percentile (1000 resamples)"}


def rank_biserial_paired(diff: np.ndarray) -> Dict[str, Any]:
    d = diff[diff != 0]
    if len(d) == 0:
        return {"name": "matched-pairs rank-biserial r", "value": None, "ci_low": None,
                "ci_high": None, "ci_method": "bootstrap percentile (1000 resamples)", "note": "all differences are zero"}
    ranks = stats.rankdata(np.abs(d))
    w_pos = float(ranks[d > 0].sum())
    w_neg = float(ranks[d < 0].sum())
    total = w_pos + w_neg
    r = (w_pos - w_neg) / total if total else None

    def _stat(x: np.ndarray) -> float:
        dd = x[x != 0]
        if len(dd) == 0:
            return float("nan")
        rr = stats.rankdata(np.abs(dd))
        wp = rr[dd > 0].sum()
        wn = rr[dd < 0].sum()
        return float((wp - wn) / (wp + wn)) if (wp + wn) else float("nan")

    lo, hi = _boot_ci(_stat, d)
    return {"name": "matched-pairs rank-biserial r", "value": (float(r) if r is not None else None),
            "ci_low": lo, "ci_high": hi, "ci_method": "bootstrap percentile (1000 resamples)"}


def eta_squared_anova(groups: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Return (eta^2, omega^2) for a one-way design."""
    allv = np.concatenate(groups)
    n_total = len(allv)
    k = len(groups)
    grand = allv.mean()
    ss_between = float(sum(len(g) * (g.mean() - grand) ** 2 for g in groups))
    ss_total = float(((allv - grand) ** 2).sum())
    ss_within = ss_total - ss_between
    ms_within = ss_within / (n_total - k) if n_total > k else float("nan")
    eta2 = ss_between / ss_total if ss_total > 0 else float("nan")
    omega2 = (ss_between - (k - 1) * ms_within) / (ss_total + ms_within) if (ss_total + ms_within) > 0 else float("nan")
    return float(eta2), float(omega2)


def epsilon_squared_kw(h: float, n_total: int) -> float:
    return float(h / (n_total - 1)) if n_total > 1 else float("nan")


def cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    denom = n * (min(r, c) - 1)
    return float(math.sqrt(chi2 / denom)) if denom > 0 else float("nan")


# ---------------------------------------------------------------------------
# cores for each design
# ---------------------------------------------------------------------------
def _levels(s: pd.Series) -> List[str]:
    vals = []
    for v in pd.unique(s.dropna()):
        vals.append(str(v))
    return vals


def _group_array(df: pd.DataFrame, group_col: str, outcome_col: str, level: str) -> np.ndarray:
    sub = df.loc[df[group_col].astype(str) == level, outcome_col]
    return _clean(sub)


def _independent_core(df: pd.DataFrame, group_col: str, outcome_col: str, alpha: float = 0.05) -> Dict[str, Any]:
    """Two or more independent groups: pick test, run it, produce result dict."""
    sub = df[[group_col, outcome_col]].copy()
    sub[outcome_col] = pd.to_numeric(sub[outcome_col], errors="coerce")
    sub = sub.dropna()
    sub[group_col] = sub[group_col].astype(str)
    levels = _levels(sub[group_col])
    levels = [lv for lv in levels if len(sub[sub[group_col] == lv]) > 0]
    if len(levels) < 2:
        raise ValueError(f"group column '{group_col}' needs at least 2 levels, found {levels}")
    groups = {lv: _group_array(sub, group_col, outcome_col, lv) for lv in levels}
    groups = {k: v for k, v in groups.items() if len(v) > 0}

    desc = {lv: describe(g) for lv, g in groups.items()}
    norm = {lv: normality_check(g) for lv, g in groups.items()}
    var = variance_check(list(groups.values()))

    decision: List[str] = []
    caveats: List[str] = []
    warnings: List[str] = []

    k = len(groups)
    decision.append(f"设计识别：{k} 个独立组（{group_col}: {' / '.join(levels)}），结局变量 {outcome_col}；双侧检验，α = {alpha}")
    all_normal = all(norm[lv].get("normal") is True for lv in levels) and all(norm[lv].get("normal") is not None for lv in levels)
    any_none = any(norm[lv].get("normal") is None for lv in levels)
    if any_none:
        decision.append("正态性：部分组样本量过小或为常数，Shapiro-Wilk 无法判定；按不满足正态处理并加保守提示。")
    else:
        parts = [f"{lv}: W={norm[lv]['statistic']:.3f}, p={norm[lv]['p_value']:.3f}" for lv in levels]
        decision.append("正态性（Shapiro-Wilk）：" + "；".join(parts) + ("；→ 假定正态" if all_normal else "；→ 至少一组偏离正态"))
    if var.get("p_value") is not None:
        decision.append(f"方差齐性（{var['test']}）：p = {var['p_value']:.3f} → " + ("方差齐" if var["equal_var"] else "方差不齐"))
    else:
        decision.append("方差齐性：样本不足或组内无变异，无法检验；按方差不齐的稳健方法处理。")

    if k == 2:
        lv0, lv1 = levels[0], levels[1]
        a, b = groups[lv0], groups[lv1]
        n1, n2 = len(a), len(b)
        mean_diff = float(a.mean() - b.mean())
        # --- decide ---
        if all_normal and var.get("equal_var") is True:
            test_key = "student_t"
        elif all_normal and var.get("equal_var") is False:
            test_key = "welch_t"
        elif all_normal and var.get("equal_var") is None:
            test_key = "welch_t"
        else:
            test_key = "mann_whitney"

        if test_key == "student_t":
            t, p = stats.ttest_ind(a, b, equal_var=True)
            df_ = float(n1 + n2 - 2)
            sp = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
            se = sp * math.sqrt(1 / n1 + 1 / n2)
            ci = (mean_diff - stats.t.ppf(0.975, df_) * se, mean_diff + stats.t.ppf(0.975, df_) * se)
            primary = {"name": "Student's independent samples t-test", "short_name": "Student t",
                       "statistic_name": "t", "statistic": _f(t), "df": df_, "p_value": _f(p),
                       "significant": bool(p < alpha), "alpha": alpha, "alternative": "two-sided"}
            effect = hedges_g(a, b)
            decision.append("检验选择：两组独立 + 正态 + 方差齐 → Student t 检验；效应量 Hedges' g。")
            # sensitivity
            sens_t, sens_p = stats.ttest_ind(a, b, equal_var=False)
            sensitivity = {"name": "Welch's t-test (sensitivity)", "statistic": _f(sens_t), "df": _welch_df(a, b), "p_value": _f(sens_p)}
        elif test_key == "welch_t":
            t, p = stats.ttest_ind(a, b, equal_var=False)
            df_ = _welch_df(a, b)
            se = math.sqrt(a.var(ddof=1) / n1 + b.var(ddof=1) / n2)
            ci = (mean_diff - stats.t.ppf(0.975, df_) * se, mean_diff + stats.t.ppf(0.975, df_) * se)
            primary = {"name": "Welch's t-test", "short_name": "Welch t",
                       "statistic_name": "t", "statistic": _f(t), "df": df_, "p_value": _f(p),
                       "significant": bool(p < alpha), "alpha": alpha, "alternative": "two-sided"}
            effect = hedges_g(a, b)
            why = "两组独立 + 正态 + 方差不齐 → Welch t 检验" if var.get("equal_var") is False else "两组独立 + 正态 + 无法确认方差齐 → Welch t 检验"
            decision.append(why + "；效应量 Hedges' g（用合并 SD 标准化）。")
            u, up = stats.mannwhitneyu(a, b, alternative="two-sided")
            sensitivity = {"name": "Mann-Whitney U (sensitivity)", "statistic": _f(u), "p_value": _f(up)}
        else:
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            n1n2 = n1 * n2
            n_total = n1 + n2
            rank_biserial = rank_biserial_independent(a, b, float(u))
            primary = {"name": "Mann-Whitney U test", "short_name": "Mann-Whitney U",
                       "statistic_name": "U", "statistic": _f(u), "df": None, "p_value": _f(p),
                       "significant": bool(p < alpha), "alpha": alpha, "alternative": "two-sided",
                       "n1": n1, "n2": n2}
            effect = rank_biserial
            decision.append("检验选择：至少一组偏离正态 → Mann-Whitney U 检验（秩和检验）；效应量 rank-biserial r。")
            t2, p2 = stats.ttest_ind(a, b, equal_var=False)
            sensitivity = {"name": "Welch's t-test (sensitivity)", "statistic": _f(t2), "df": _welch_df(a, b), "p_value": _f(p2)}
            df_ci = _welch_df(a, b)
            se_ci = math.sqrt(a.var(ddof=1) / n1 + b.var(ddof=1) / n2)
            ci = (mean_diff - stats.t.ppf(0.975, df_ci) * se_ci, mean_diff + stats.t.ppf(0.975, df_ci) * se_ci)
            caveats.append("Mann-Whitney U 检验的是两组分布/随机优势（P(X>Y)），不只是中位数差异；报告时应说明这一含义。")

        # small-n caveats
        if min(n1, n2) < 10:
            caveats.append(f"每组样本量偏小（n = {n1}/{n2}），正态性检验功效低、效应量 CI 不稳定；结论需谨慎并可考虑精确检验/更大样本。")
        if n1 != n2:
            caveats.append(f"两组样本量不等（n = {n1} vs {n2}），均值对极端值更敏感，已采用稳健检验路径时仍建议检查离群点。")
        if desc[lv0]["n_outliers_iqr"] or desc[lv1]["n_outliers_iqr"]:
            caveats.append(f"IQR 规则检出离群点（{lv0}: {desc[lv0]['n_outliers_iqr']} 个；{lv1}: {desc[lv1]['n_outliers_iqr']} 个）；请确认是否为录入错误，勿无故删除。")
        if k == 2:
            decision.append("多重比较：单次主检验，无需校正。")

        return {
            "design": {"type": "two_independent", "group": group_col, "outcome": outcome_col,
                       "levels": levels, "n_per_group": {lv: int(len(groups[lv])) for lv in levels},
                       "n_total": int(sum(len(g) for g in groups.values()))},
            "descriptives": desc,
            "assumptions": {"normality": norm, "variance": var},
            "primary_test": primary,
            "effect_size": effect,
            "mean_difference": {"value": mean_diff, "ci_low": float(ci[0]), "ci_high": float(ci[1]),
                                "ci_method": "t distribution (95%)", "direction": f"{lv0} - {lv1}"},
            "sensitivity": sensitivity,
            "posthoc": [],
            "multiplicity": {"method": "none (single primary test)", "n_comparisons": 0},
            "decision_path": decision,
            "caveats": caveats,
            "warnings": warnings,
        }

    # ---- k >= 3 groups ----
    if all_normal and var.get("equal_var") is True:
        f_stat, p = stats.f_oneway(*[groups[lv] for lv in levels])
        df1, df2 = k - 1, sum(len(g) for g in groups.values()) - k
        eta2, omega2 = eta_squared_anova([groups[lv] for lv in levels])
        primary = {"name": "One-way ANOVA (Fisher)", "short_name": "One-way ANOVA",
                   "statistic_name": "F", "statistic": _f(f_stat), "df1": df1, "df2": df2,
                   "p_value": _f(p), "significant": bool(p < alpha), "alpha": alpha}
        effect = {"name": "eta squared (η²)", "value": eta2, "omega_squared": omega2,
                  "ci_low": None, "ci_high": None, "ci_method": None,
                  "note": "η² 是样本估计；ω² 为更保守的总体效应量估计"}
        decision.append("检验选择：k≥3 独立组 + 正态 + 方差齐 → 单因素 ANOVA；效应量 η²（附 ω²）；事后检验 Tukey HSD。")
        # Tukey HSD
        res = stats.tukey_hsd(*[groups[lv] for lv in levels])
        posthoc = []
        for i in range(k):
            for j in range(i + 1, k):
                padj = float(res.pvalue[i][j])
                posthoc.append({
                    "group1": levels[i], "group2": levels[j],
                    "mean_diff": float(groups[levels[i]].mean() - groups[levels[j]].mean()),
                    "statistic": float(res.statistic[i][j]), "p_raw": None, "p_adj": padj,
                    "adj_method": "Tukey HSD", "significant": bool(padj < alpha),
                })
        mult = {"method": "Tukey HSD (FWER)", "n_comparisons": len(posthoc)}
    elif all_normal and var.get("equal_var") is not True:
        # Welch ANOVA (Welch 1951)
        arrs = [groups[lv] for lv in levels]
        ns = np.array([len(g) for g in arrs], dtype=float)
        means = np.array([g.mean() for g in arrs], dtype=float)
        vars_ = np.array([g.var(ddof=1) for g in arrs], dtype=float)
        w = ns / vars_
        W = w.sum()
        xbar_w = (w * means).sum() / W
        a_term = (w * (means - xbar_w) ** 2).sum() / (k - 1)
        b_term = 1.0 + (2.0 * (k - 2) / (k * k - 1.0)) * (((1 - w / W) ** 2) / (ns - 1)).sum()
        f_stat = a_term / b_term
        df2 = (k * k - 1.0) / (3.0 * (((1 - w / W) ** 2) / (ns - 1)).sum())
        p = float(stats.f.sf(f_stat, k - 1, df2))
        eta2, omega2 = eta_squared_anova(arrs)
        primary = {"name": "Welch's ANOVA", "short_name": "Welch ANOVA",
                   "statistic_name": "F", "statistic": _f(f_stat), "df1": k - 1, "df2": float(df2),
                   "p_value": _f(p), "significant": bool(p < alpha), "alpha": alpha}
        effect = {"name": "eta squared (η²)", "value": eta2, "omega_squared": omega2,
                  "ci_low": None, "ci_high": None, "ci_method": None,
                  "note": "Welch ANOVA 下 η² 仅为描述性效应量，建议结合两两比较解读"}
        decision.append("检验选择：k≥3 独立组 + 正态 + 方差不齐 → Welch ANOVA；事后两两比较用 Welch t + Holm 校正（Games-Howell 思路）。")
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        p_raws = []
        stats_pair = []
        for i, j in pairs:
            a, b = arrs[i], arrs[j]
            t_ij, p_ij = stats.ttest_ind(a, b, equal_var=False)
            df_ij = _welch_df(a, b)
            p_raws.append(float(p_ij))
            stats_pair.append((t_ij, df_ij, p_ij, float(a.mean() - b.mean())))
        adj = holm_adjust(p_raws)
        posthoc = []
        for (i, j), (t_ij, df_ij, p_ij, md), padj in zip(pairs, stats_pair, adj):
            posthoc.append({
                "group1": levels[i], "group2": levels[j], "mean_diff": md,
                "statistic": float(t_ij), "df": float(df_ij), "p_raw": float(p_ij),
                "p_adj": float(padj), "adj_method": "Holm", "significant": bool(padj < alpha),
            })
        mult = {"method": "Holm (FWER) on pairwise Welch t-tests", "n_comparisons": len(posthoc)}
    else:
        arrs = [groups[lv] for lv in levels]
        h_stat, p = stats.kruskal(*arrs)
        n_total = sum(len(g) for g in arrs)
        eps2 = epsilon_squared_kw(float(h_stat), n_total)
        primary = {"name": "Kruskal-Wallis H test", "short_name": "Kruskal-Wallis",
                   "statistic_name": "H", "statistic": _f(h_stat), "df": k - 1,
                   "p_value": _f(p), "significant": bool(p < alpha), "alpha": alpha}
        effect = {"name": "epsilon squared (ε²)", "value": eps2, "ci_low": None,
                  "ci_high": None, "ci_method": None,
                  "note": "ε² = H/(N-1)，用于 Kruskal-Wallis 的秩效应量"}
        decision.append("检验选择：k≥3 独立组 + 非正态 → Kruskal-Wallis H 检验；效应量 ε²；事后比较用 Dunn 检验 + Holm 校正。")
        # Dunn's test
        allv = np.concatenate(arrs)
        N = len(allv)
        ranks_all = stats.rankdata(allv)
        # split ranks back by group
        idx = 0
        r_sums, r_means = [], []
        for g in arrs:
            r = ranks_all[idx:idx + len(g)]
            r_sums.append(float(r.sum()))
            r_means.append(float(r.mean()))
            idx += len(g)
        counts = pd.Series(allv).value_counts()
        tie_sum = float(((counts.values.astype(float) ** 3) - counts.values.astype(float)).sum())
        sigma2 = (N * (N + 1) / 12.0) - tie_sum / (12.0 * (N - 1))
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        p_raws, zs, seps = [], [], []
        for i, j in pairs:
            se_ij = math.sqrt(sigma2 * (1.0 / len(arrs[i]) + 1.0 / len(arrs[j])))
            z_ij = (r_means[i] - r_means[j]) / se_ij if se_ij > 0 else 0.0
            p_ij = float(2.0 * stats.norm.sf(abs(z_ij)))
            p_raws.append(p_ij)
            zs.append(float(z_ij))
            seps.append(float(r_means[i] - r_means[j]))
        adj = holm_adjust(p_raws)
        posthoc = []
        for (i, j), z_ij, rd, p_ij, padj in zip(pairs, zs, seps, p_raws, adj):
            posthoc.append({
                "group1": levels[i], "group2": levels[j],
                "median_diff": float(np.median(arrs[i]) - np.median(arrs[j])),
                "rank_mean_diff": rd,
                "statistic": z_ij, "p_raw": float(p_ij), "p_adj": float(padj),
                "adj_method": "Holm", "significant": bool(padj < alpha),
            })
        mult = {"method": "Holm (FWER) on Dunn's test", "n_comparisons": len(posthoc)}
        caveats.append("Kruskal-Wallis + Dunn 检验的是分布秩次的差异；如需解释中位数差异，请同时展示各组分布图。")
        sens_f, sens_p = stats.f_oneway(*arrs)
        primary["sensitivity_anova_f"] = _f(sens_f)
        primary["sensitivity_anova_p"] = _f(sens_p)

    if min(len(g) for g in groups.values()) < 10:
        caveats.append("存在样本量 < 10 的组，正态性检验功效低、事后比较不确定性大，请谨慎下结论。")
    if any(len(g) == 1 for g in groups.values()):
        warnings.append("存在只有 1 个观测的组，组内方差不可估计；结果稳定性差。")

    return {
        "design": {"type": "multi_independent", "group": group_col, "outcome": outcome_col,
                   "levels": levels, "n_per_group": {lv: int(len(groups[lv])) for lv in levels},
                   "n_total": int(sum(len(g) for g in groups.values()))},
        "descriptives": desc,
        "assumptions": {"normality": norm, "variance": var},
        "primary_test": primary,
        "effect_size": effect,
        "posthoc": posthoc,
        "multiplicity": mult,
        "decision_path": decision,
        "caveats": caveats,
        "warnings": warnings,
    }


def analyze_two_paired(df: pd.DataFrame, col_a: str, col_b: str, alpha: float = 0.05) -> Dict[str, Any]:
    sub = df[[col_a, col_b]].apply(pd.to_numeric, errors="coerce").dropna()
    a = sub[col_a].to_numpy(dtype=float)
    b = sub[col_b].to_numpy(dtype=float)
    n = len(a)
    if n < 2:
        raise ValueError("paired analysis needs at least 2 complete pairs")
    diff = a - b
    desc_a, desc_b, desc_d = describe(a), describe(b), describe(diff)
    norm_diff = normality_check(diff)
    norm_a, norm_b = normality_check(a), normality_check(b)
    decision = [f"设计识别：配对设计（{col_a} vs {col_b}，n = {n} 对），分析差值（{col_a} − {col_b}）；双侧检验，α = {alpha}"]
    caveats: List[str] = []
    if norm_diff.get("normal") is True:
        decision.append(f"差值正态性（Shapiro-Wilk）：W={norm_diff['statistic']:.3f}, p={norm_diff['p_value']:.3f} → 差值近似正态")
        t, p = stats.ttest_rel(a, b)
        df_ = n - 1
        md = float(diff.mean())
        se = float(diff.std(ddof=1) / math.sqrt(n))
        ci = (md - stats.t.ppf(0.975, df_) * se, md + stats.t.ppf(0.975, df_) * se)
        primary = {"name": "Paired samples t-test", "short_name": "Paired t",
                   "statistic_name": "t", "statistic": _f(t), "df": float(df_), "p_value": _f(p),
                   "significant": bool(p < alpha), "alpha": alpha, "alternative": "two-sided"}
        effect = cohens_dz(diff)
        decision.append("检验选择：配对设计 + 差值正态 → 配对 t 检验；效应量 Cohen's d_z。")
        try:
            w, wp = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            sensitivity = {"name": "Wilcoxon signed-rank (sensitivity)", "statistic": _f(w), "p_value": _f(wp)}
        except Exception:
            sensitivity = None
    else:
        decision.append("差值正态性不满足或无法判定 → Wilcoxon 符号秩检验（配对非参数检验）")
        try:
            w, p = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        except Exception:
            w, p = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="approx")
        primary = {"name": "Wilcoxon signed-rank test", "short_name": "Wilcoxon signed-rank",
                   "statistic_name": "W", "statistic": _f(w), "df": None, "p_value": _f(p),
                   "significant": bool(p < alpha), "alpha": alpha, "alternative": "two-sided"}
        effect = rank_biserial_paired(diff)
        decision.append("效应量：matched-pairs rank-biserial r（bootstrap 95% CI）。")
        # Hodges-Lehmann estimator for paired median difference
        walsh = (diff[:, None] + diff[None, :]) / 2.0
        hl = float(np.median(walsh[np.triu_indices(n)]))
        primary["hodges_lehmann_median_diff"] = hl
        t2, p2 = stats.ttest_rel(a, b)
        sensitivity = {"name": "Paired t-test (sensitivity)", "statistic": _f(t2), "df": float(n - 1), "p_value": _f(p2)}
        caveats.append("Wilcoxon 符号秩检验基于差值秩次，不等同于中位数检验；报告 Hodges-Lehmann 估计更稳健。")

    if n < 10:
        caveats.append(f"配对样本量偏小（n = {n}），结论不确定，建议报告效应量 CI 并扩大样本。")
    if n == 2:
        caveats.append("n = 2 时配对检验几乎没有统计功效，p 值仅供参考，不应作为主要推断依据。")
    decision.append("多重比较：单次主检验，无需校正。")
    return {
        "design": {"type": "two_paired", "col_a": col_a, "col_b": col_b, "n_pairs": int(n)},
        "descriptives": {col_a: desc_a, col_b: desc_b, "difference": desc_d},
        "assumptions": {"normality_difference": norm_diff, "normality_a": norm_a, "normality_b": norm_b},
        "primary_test": primary,
        "effect_size": effect,
        "mean_difference": {"value": float(diff.mean()), "ci_low": float(ci[0]) if norm_diff.get("normal") is True else None,
                            "ci_high": float(ci[1]) if norm_diff.get("normal") is True else None,
                            "ci_method": "t distribution (95%)" if norm_diff.get("normal") is True else None,
                            "direction": f"{col_a} - {col_b}"},
        "sensitivity": sensitivity,
        "posthoc": [],
        "multiplicity": {"method": "none (single primary test)", "n_comparisons": 0},
        "decision_path": decision,
        "caveats": caveats,
        "warnings": [],
    }


def analyze_correlation(df: pd.DataFrame, x_col: str, y_col: str, alpha: float = 0.05) -> Dict[str, Any]:
    sub = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    x = sub[x_col].to_numpy(dtype=float)
    y = sub[y_col].to_numpy(dtype=float)
    n = len(x)
    if n < 3:
        raise ValueError("correlation needs at least 3 complete pairs")
    norm_x, norm_y = normality_check(x), normality_check(y)
    decision = [f"设计识别：双连续变量相关分析（{x_col} vs {y_col}，n = {n}），双侧检验，α = {alpha}"]
    both_normal = norm_x.get("normal") is True and norm_y.get("normal") is True
    # Pearson & Spearman both computed
    pr, pp = stats.pearsonr(x, y)
    sr, sp_ = stats.spearmanr(x, y)

    def _fisher_ci(r: float) -> Tuple[float, float]:
        n_ = len(x)
        z = math.atanh(max(min(r, 0.999999), -0.999999))
        se = 1.0 / math.sqrt(n_ - 3)
        return float(math.tanh(z - 1.96 * se)), float(math.tanh(z + 1.96 * se))

    if both_normal:
        lo, hi = _fisher_ci(float(pr))
        primary = {"name": "Pearson correlation", "short_name": "Pearson r", "statistic_name": "r",
                   "statistic": _f(pr), "df": n - 2, "p_value": _f(pp), "significant": bool(pp < alpha),
                   "alpha": alpha, "alternative": "two-sided"}
        effect = {"name": "Pearson r", "value": _f(pr), "ci_low": lo, "ci_high": hi,
                  "ci_method": "Fisher z (95%)"}
        decision.append(f"正态性：两变量均近似正态（{x_col} p={norm_x['p_value']:.3f}；{y_col} p={norm_y['p_value']:.3f}）→ Pearson 相关；附 Spearman 作为稳健性对照。")
        sensitivity = {"name": "Spearman rho (sensitivity)", "statistic": _f(sr), "p_value": _f(sp_)}
    else:
        lo, hi = _fisher_ci(float(sr))
        primary = {"name": "Spearman rank correlation", "short_name": "Spearman rho", "statistic_name": "rho",
                   "statistic": _f(sr), "df": None, "p_value": _f(sp_), "significant": bool(sp_ < alpha),
                   "alpha": alpha, "alternative": "two-sided"}
        effect = {"name": "Spearman rho", "value": _f(sr), "ci_low": lo, "ci_high": hi,
                  "ci_method": "Fisher z approximation (95%)"}
        decision.append("正态性：至少一个变量偏离正态或无法判定 → Spearman 秩相关；附 Pearson 作为对照。")
        sensitivity = {"name": "Pearson r (sensitivity)", "statistic": _f(pr), "p_value": _f(pp)}

    caves = ["相关不等于因果：横断面相关分析无法排除混杂因素与反向因果；如需因果结论，应使用实验或准实验设计。"]
    if abs(float(pr) - float(sr)) > 0.15:
        caves.append(f"Pearson r ({pr:.2f}) 与 Spearman rho ({sr:.2f}) 相差较大，提示存在离群点或非线性关系，解释需谨慎。")
    if n < 30:
        caves.append(f"样本量 n = {n} 偏小，相关系数估计不稳定。")
    decision.append("多重比较：单次主检验，无需校正。")
    return {
        "design": {"type": "correlation", "x": x_col, "y": y_col, "n": int(n)},
        "descriptives": {x_col: describe(x), y_col: describe(y)},
        "assumptions": {"normality_x": norm_x, "normality_y": norm_y},
        "primary_test": primary,
        "effect_size": effect,
        "sensitivity": sensitivity,
        "posthoc": [],
        "multiplicity": {"method": "none (single primary test)", "n_comparisons": 0},
        "multiplicity_placeholder": None,
        "decision_path": decision,
        "caveats": caves,
        "warnings": [],
    }


def analyze_linear_regression(df: pd.DataFrame, outcome_col: str, predictor_cols: Sequence[str],
                              alpha: float = 0.05, robust_se: str = "classical") -> Dict[str, Any]:
    """OLS multiple linear regression with overall F-test, coefficient CIs and diagnostics."""
    if robust_se not in ("classical", "hc3"):
        raise ValueError("robust_se must be 'classical' or 'hc3'")
    predictors = [c for c in predictor_cols if c]
    if not predictors:
        raise ValueError("linear_regression requires at least one predictor column")
    cols = [outcome_col, *predictors]
    raw_n = len(df)
    coerced = df[cols].apply(pd.to_numeric, errors="coerce")
    nonnumeric = {c: int((df[c].notna() & coerced[c].isna()).sum()) for c in cols}
    bad_cols = {c: count for c, count in nonnumeric.items() if count > 0}
    if bad_cols:
        raise ValueError(f"linear_regression 检测到非数值内容，拒绝静默剔除: {bad_cols}")
    sub = coerced.dropna()
    n = int(len(sub))
    n_excluded = raw_n - n
    k = len(predictors)
    if n < k + 2:
        raise ValueError(f"linear_regression needs at least {k + 2} complete rows, got {n}")
    y = sub[outcome_col].to_numpy(dtype=float)
    X = np.column_stack([np.ones(n)] + [sub[c].to_numpy(dtype=float) for c in predictors])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    resid = y - fitted
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    df_model = k
    df_res = n - k - 1
    r2 = (1.0 - sse / sst) if sst > 0 else float("nan")
    adj_r2 = (1.0 - (1.0 - r2) * (n - 1) / df_res) if df_res > 0 and not math.isnan(r2) else float("nan")
    if df_res > 0 and sse > 0 and sst > 0:
        f_stat = ((sst - sse) / df_model) / (sse / df_res)
        p_f = float(stats.f.sf(f_stat, df_model, df_res))
    else:
        f_stat, p_f = float("nan"), float("nan")
    sigma2 = sse / df_res if df_res > 0 else float("nan")
    try:
        xtx_inv = np.linalg.inv(X.T @ X)
        cov = sigma2 * xtx_inv
        se_classical = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except Exception:
        xtx_inv = None
        se_classical = np.full(k + 1, float("nan"))
    warnings: List[str] = []
    robust_info: Dict[str, Any] | None = None
    if robust_se == "hc3":
        try:
            if xtx_inv is None:
                raise ValueError("design matrix is singular")
            leverage = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
            denom = 1.0 - leverage
            if bool(np.any(denom <= 1e-8)):
                warnings.append("部分观测杠杆值接近 1，HC3 标准误可能不稳定")
                denom = np.clip(denom, 1e-8, None)
            weights = (resid ** 2) / (denom ** 2)
            cov_hc3 = xtx_inv @ (X.T * weights) @ X @ xtx_inv
            se_robust = np.sqrt(np.maximum(np.diag(cov_hc3), 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                t_robust = beta / se_robust
            p_robust = 2.0 * stats.t.sf(np.abs(t_robust), df_res)
            b_slope = beta[1:]
            v_slope = cov_hc3[1:, 1:]
            wald_stat = float(b_slope @ np.linalg.pinv(v_slope) @ b_slope) if k else float("nan")
            wald_p = float(stats.chi2.sf(wald_stat, k)) if k else float("nan")
            robust_info = {
                "method": "HC3", "se": se_robust, "t": t_robust, "p": p_robust,
                "wald_statistic": _f(wald_stat), "wald_df": k, "wald_p_value": _f(wald_p),
            }
        except Exception as exc:  # noqa: BLE001 - fall back to classical inference with a warning
            warnings.append(f"HC3 稳健标准误计算失败，已回退经典 OLS 推断: {exc}")
    if robust_info is not None:
        se = robust_info["se"]
        t_vals = robust_info["t"]
        p_vals = robust_info["p"]
    else:
        se = se_classical
        with np.errstate(divide="ignore", invalid="ignore"):
            t_vals = beta / se
        p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df_res)
    tcrit = float(stats.t.ppf(0.975, df_res))
    names = ["(Intercept)", *predictors]
    coefficients = []
    for i, term in enumerate(names):
        entry = {
            "term": term, "estimate": _f(beta[i]), "se": _f(se[i]), "t": _f(t_vals[i]),
            "p_value": _f(p_vals[i]), "ci_low": _f(beta[i] - tcrit * se[i]),
            "ci_high": _f(beta[i] + tcrit * se[i]),
        }
        if robust_se == "hc3":
            with np.errstate(divide="ignore", invalid="ignore"):
                classical_t = beta[i] / se_classical[i] if se_classical[i] else float("nan")
            classical_p = 2.0 * stats.t.sf(abs(classical_t), df_res) if not math.isnan(classical_t) else float("nan")
            entry.update({
                "classical_se": _f(se_classical[i]), "classical_t": _f(classical_t),
                "classical_p_value": _f(classical_p),
                "classical_ci_low": _f(beta[i] - tcrit * se_classical[i]),
                "classical_ci_high": _f(beta[i] + tcrit * se_classical[i]),
            })
        coefficients.append(entry)
    norm_res = normality_check(resid)
    # Breusch-Pagan test: regress squared residuals on the design matrix
    bp = {"test": "Breusch-Pagan", "statistic": None, "df": df_model, "p_value": None, "homoscedastic": None}
    try:
        e2 = resid ** 2
        b_aux, *_ = np.linalg.lstsq(X, e2, rcond=None)
        fit_aux = X @ b_aux
        sst_aux = float(np.sum((e2 - e2.mean()) ** 2))
        sse_aux = float(np.sum((e2 - fit_aux) ** 2))
        r2_aux = 1.0 - sse_aux / sst_aux if sst_aux > 0 else 0.0
        lm = n * r2_aux
        p_bp = float(stats.chi2.sf(lm, df_model))
        bp = {"test": "Breusch-Pagan", "statistic": _f(lm), "df": df_model,
              "p_value": _f(p_bp), "homoscedastic": bool(p_bp > alpha)}
    except Exception:
        pass
    vifs = {}
    if k > 1:
        for col in predictors:
            others = [c for c in predictors if c != col]
            Xo = np.column_stack([np.ones(n)] + [sub[c].to_numpy(dtype=float) for c in others])
            yo = sub[col].to_numpy(dtype=float)
            bo, *_ = np.linalg.lstsq(Xo, yo, rcond=None)
            res_o = yo - Xo @ bo
            sst_o = float(np.sum((yo - yo.mean()) ** 2))
            r2_o = 1.0 - float(np.sum(res_o ** 2)) / sst_o if sst_o > 0 else 0.0
            vifs[col] = None if r2_o >= 0.9999 else _f(1.0 / (1.0 - r2_o))

    decision = [f"设计识别：线性回归（因变量 {outcome_col}；预测变量 {', '.join(predictors)}；n = {n}）",
                "模型：y = β0 + Σβj·xj + ε，OLS 估计；整体显著性使用 F 检验，系数报告 95% CI。",
                f"完整案例：原始 {raw_n} 行，纳入 {n} 行，排除 {n_excluded} 行（缺失值；非数值内容已拒绝）。"]
    if robust_se == "hc3":
        if robust_info is not None:
            decision.append("系数推断：HC3 异方差稳健标准误（sandwich）；稳健 Wald χ² = "
                            f"{robust_info['wald_statistic']:.3f}（df = {k}），p = {robust_info['wald_p_value']:.3f}；"
                            "经典 OLS 系数推断同时保留在 results.json 的 classical_* 字段。")
        else:
            decision.append("系数推断：请求 HC3 稳健标准误但计算失败，已回退经典 OLS 推断。")
    if norm_res.get("p_value") is None:
        decision.append("残差正态性无法检验（n 过小或残差为常数）；按需谨慎解释。")
    else:
        decision.append(f"残差正态性（Shapiro-Wilk）：W = {norm_res['statistic']:.3f}, p = {norm_res['p_value']:.3f} → "
                        + ("未见明显偏离" if norm_res.get("normal") else "残差偏离正态，关注系数 CI 与稳健性"))
    if bp.get("p_value") is not None:
        decision.append(f"异方差（Breusch-Pagan）：LM = {bp['statistic']:.3f}, p = {bp['p_value']:.3f} → "
                        + ("未见明显异方差" if bp.get("homoscedastic") else "存在异方差迹象，系数标准误需谨慎"))
    if vifs:
        decision.append("多重共线性（VIF）：" + "；".join(
            f"{c}: {v:.2f}" if v is not None else f"{c}: NA" for c, v in vifs.items()))
    decision.append("多重比较：单个回归模型，无需额外校正。")

    caveats = ["线性回归假设线性关系、独立观测、同方差与残差近似正态；观察性数据不能推断因果。",
               "应检查高杠杆点/离群点；必要时使用稳健回归或广义线性模型。"]
    if norm_res.get("normal") is False:
        caveats.append("残差偏离正态：小样本下系数 p 值和 CI 可能不稳健。")
    if bp.get("homoscedastic") is False:
        if robust_se == "hc3" and robust_info is not None:
            caveats.append("Breusch-Pagan 提示异方差；本报告系数推断使用 HC3 稳健标准误（经典 OLS 结果仍可对照）。")
        else:
            caveats.append("Breusch-Pagan 提示异方差：考虑稳健标准误（HC3）或变量变换。")
    if vifs and any(v is not None and v > 5 for v in vifs.values()):
        caveats.append("存在 VIF > 5 的预测变量，提示多重共线性；解释单个系数时应谨慎。")
    if n_excluded > 0:
        caveats.append(f"完整案例分析排除了 {n_excluded}/{raw_n} 行（缺失值）；请确认缺失机制并做敏感性分析。")

    assumptions: Dict[str, Any] = {"residual_normality": norm_res, "breusch_pagan": bp, "vif": vifs,
                                  "covariance_method": robust_se}
    if robust_se == "hc3" and robust_info is not None:
        assumptions["robust_wald"] = {
            "test": "HC3 robust Wald", "statistic": robust_info["wald_statistic"],
            "df": robust_info["wald_df"], "p_value": robust_info["wald_p_value"],
        }
    return {
        "design": {"type": "linear_regression", "outcome": outcome_col, "predictors": predictors,
                   "n": n, "n_input": raw_n, "n_complete": n, "n_excluded": n_excluded},
        "descriptives": {c: describe(sub[c].to_numpy(dtype=float)) for c in cols},
        "assumptions": assumptions,
        "primary_test": {"name": "OLS linear regression (overall F-test)", "short_name": "OLS regression",
                         "statistic_name": "F", "statistic": _f(f_stat), "df1": df_model, "df2": df_res,
                         "p_value": _f(p_f), "significant": bool(p_f < alpha) if not math.isnan(p_f) else False,
                         "alpha": alpha},
        "effect_size": {"name": "R squared (R²)", "value": _f(r2), "adjusted_r2": _f(adj_r2),
                        "ci_low": None, "ci_high": None, "ci_method": None},
        "coefficients": coefficients,
        "posthoc": [],
        "multiplicity": {"method": "none (single regression model)", "n_comparisons": 0},
        "decision_path": decision,
        "caveats": caveats,
        "warnings": warnings,
    }



def _encode_binary_target(series: pd.Series, name: str,
                          event_level: Optional[str] = None) -> Tuple[pd.Series, List[Any], str, Optional[Dict[str, float]]]:
    """Encode a two-level outcome to 0/1; default event is the sorted upper level."""
    s = series.dropna()
    if s.empty:
        raise ValueError(f"logistic_regression outcome '{name}' has no non-missing values")
    num = pd.to_numeric(s, errors="coerce")
    if bool(num.notna().all()):
        levels = sorted({float(v) for v in num.unique()})
        if len(levels) != 2:
            raise ValueError(f"logistic_regression requires a binary outcome; '{name}' has {len(levels)} numeric levels")
        event = levels[1]
        if event_level is not None:
            try:
                requested = float(event_level)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"event level {event_level!r} is not numeric; available levels: {levels}") from exc
            if requested not in levels:
                raise ValueError(f"event level {event_level!r} not found; available levels: {levels}")
            event = requested
        encoded = series.map(lambda v: np.nan if pd.isna(v) else (1.0 if float(v) == event else 0.0))
        return encoded.astype(float), levels, str(event), None
    levels = sorted({str(v) for v in s.astype(str).unique()})
    if len(levels) != 2:
        raise ValueError(f"logistic_regression requires a binary outcome; '{name}' has {len(levels)} levels")
    event = levels[1]
    if event_level is not None:
        requested = str(event_level)
        if requested not in levels:
            raise ValueError(f"event level {event_level!r} not found; available levels: {levels}")
        event = requested
    mapping = {level: (1.0 if level == event else 0.0) for level in levels}
    encoded = series.map(lambda v: np.nan if pd.isna(v) else mapping.get(str(v), np.nan))
    return encoded.astype(float), levels, event, mapping


def _encode_logistic_predictor(series: pd.Series, name: str) -> Tuple[pd.Series, Optional[Dict[str, float]]]:
    """Numeric predictors pass through; binary string predictors are encoded 0/1."""
    nonnull = series.dropna()
    num = pd.to_numeric(nonnull, errors="coerce")
    if bool(num.notna().all()):
        return pd.to_numeric(series, errors="coerce").astype(float), None
    levels = sorted({str(v) for v in nonnull.astype(str).unique()})
    if len(levels) == 2:
        mapping = {levels[0]: 0.0, levels[1]: 1.0}
        encoded = series.map(lambda v: np.nan if pd.isna(v) else mapping.get(str(v), np.nan))
        return encoded.astype(float), mapping
    raise ValueError(
        f"logistic_regression predictor '{name}' must be numeric or binary; "
        f"got {len(levels)} non-numeric levels (create dummy variables first)"
    )


def _auc_score(y: np.ndarray, prob: np.ndarray) -> Optional[float]:
    pos = prob[y == 1]
    neg = prob[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return _f(float(u) / (len(pos) * len(neg)))


def analyze_logistic_regression(df: pd.DataFrame, outcome_col: str, predictor_cols: Sequence[str],
                                alpha: float = 0.05, robust_se: str = "classical",
                                event_level: Optional[str] = None) -> Dict[str, Any]:
    """Binary logistic regression with likelihood-ratio test, OR/95% CI, AUC and VIF."""
    if robust_se not in ("classical", "hc3"):
        raise ValueError("robust_se must be 'classical' or 'hc3'")
    predictors = [c for c in predictor_cols if c]
    if not predictors:
        raise ValueError("logistic_regression requires at least one predictor column")
    raw_n = len(df)
    y_encoded, out_levels, event_level, outcome_mapping = _encode_binary_target(
        df[outcome_col], outcome_col, event_level=event_level
    )
    encoded_predictors: Dict[str, Dict[str, float]] = {}
    encoded_cols: Dict[str, pd.Series] = {}
    for c in predictors:
        enc, mapping = _encode_logistic_predictor(df[c], c)
        if mapping:
            encoded_predictors[c] = mapping
        encoded_cols[c] = enc
    sub = pd.DataFrame({"__y": y_encoded, **encoded_cols}).dropna()
    n = int(len(sub))
    n_excluded = raw_n - n
    k = len(predictors)
    if n < k + 2:
        raise ValueError(f"logistic_regression needs at least {k + 2} complete rows, got {n}")
    y = sub["__y"].to_numpy(dtype=float)
    n_events = int(y.sum())
    if n_events == 0 or n_events == n:
        raise ValueError("logistic_regression requires both events and non-events in complete rows")
    X = np.column_stack([np.ones(n)] + [sub[c].to_numpy(dtype=float) for c in predictors])

    p0 = float(n_events / n)
    beta0 = np.zeros(k + 1)
    beta0[0] = math.log(p0 / (1.0 - p0))

    def _nll(b: np.ndarray) -> float:
        eta = X @ b
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    def _grad(b: np.ndarray) -> np.ndarray:
        return X.T @ (expit(X @ b) - y)

    opt = optimize.minimize(_nll, beta0, jac=_grad, method="BFGS",
                            options={"maxiter": 500, "gtol": 1e-8})
    beta = np.asarray(opt.x, dtype=float)
    eta = X @ beta
    prob = expit(eta)
    ll_model = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    ll_null = float(n_events * math.log(p0) + (n - n_events) * math.log(1.0 - p0))
    lr_stat = max(0.0, 2.0 * (ll_model - ll_null))
    p_lr = float(stats.chi2.sf(lr_stat, k))
    mcfadden = (1.0 - ll_model / ll_null) if ll_null != 0 else float("nan")
    auc = _auc_score(y, prob)
    brier = float(np.mean((prob - y) ** 2))

    w = np.clip(prob * (1.0 - prob), 1e-12, None)
    hessian = X.T @ (X * w[:, None])
    try:
        cov = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(hessian)
    se_classical = np.sqrt(np.maximum(np.diag(cov), 0.0))
    warnings: List[str] = []
    robust_info: Dict[str, Any] | None = None
    if robust_se == "hc3":
        try:
            hat = w * np.einsum("ij,jk,ik->i", X, cov, X)
            denom = 1.0 - hat
            if bool(np.any(denom <= 1e-8)):
                warnings.append("部分观测杠杆值接近 1，HC3 标准误可能不稳定")
                denom = np.clip(denom, 1e-8, None)
            meat = X.T @ (X * (((y - prob) ** 2) / (denom ** 2))[:, None])
            cov_hc3 = cov @ meat @ cov
            se_robust = np.sqrt(np.maximum(np.diag(cov_hc3), 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                z_robust = beta / se_robust
            p_robust = 2.0 * stats.norm.sf(np.abs(z_robust))
            b_slope = beta[1:]
            v_slope = cov_hc3[1:, 1:]
            wald_stat = float(b_slope @ np.linalg.pinv(v_slope) @ b_slope) if k else float("nan")
            wald_p = float(stats.chi2.sf(wald_stat, k)) if k else float("nan")
            robust_info = {
                "method": "HC3", "se": se_robust, "z": z_robust, "p": p_robust,
                "wald_statistic": _f(wald_stat), "wald_df": k, "wald_p_value": _f(wald_p),
            }
        except Exception as exc:  # noqa: BLE001 - fall back to classical inference with a warning
            warnings.append(f"HC3 稳健标准误计算失败，已回退经典 Logistic 推断: {exc}")
    if robust_info is not None:
        se = robust_info["se"]
        z_vals = robust_info["z"]
        p_vals = robust_info["p"]
    else:
        se = se_classical
        with np.errstate(divide="ignore", invalid="ignore"):
            z_vals = beta / se
        p_vals = 2.0 * stats.norm.sf(np.abs(z_vals))
    zcrit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    names = ["(Intercept)", *predictors]
    coefficients = []
    for i, term in enumerate(names):
        lo = beta[i] - zcrit * se[i]
        hi = beta[i] + zcrit * se[i]
        entry = {
            "term": term, "estimate": _f(beta[i]), "se": _f(se[i]), "z": _f(z_vals[i]),
            "p_value": _f(p_vals[i]), "ci_low": _f(lo), "ci_high": _f(hi),
            "odds_ratio": _f(math.exp(beta[i])) if abs(beta[i]) < 700 else None,
            "or_ci_low": _f(math.exp(lo)) if abs(lo) < 700 else None,
            "or_ci_high": _f(math.exp(hi)) if abs(hi) < 700 else None,
        }
        if robust_se == "hc3":
            with np.errstate(divide="ignore", invalid="ignore"):
                classical_z = beta[i] / se_classical[i] if se_classical[i] else float("nan")
            classical_p = 2.0 * stats.norm.sf(abs(classical_z)) if not math.isnan(classical_z) else float("nan")
            c_lo = beta[i] - zcrit * se_classical[i]
            c_hi = beta[i] + zcrit * se_classical[i]
            entry.update({
                "classical_se": _f(se_classical[i]), "classical_z": _f(classical_z),
                "classical_p_value": _f(classical_p),
                "classical_ci_low": _f(c_lo), "classical_ci_high": _f(c_hi),
                "classical_or_ci_low": _f(math.exp(c_lo)) if abs(c_lo) < 700 else None,
                "classical_or_ci_high": _f(math.exp(c_hi)) if abs(c_hi) < 700 else None,
            })
        coefficients.append(entry)

    vifs: Dict[str, Optional[float]] = {}
    if k > 1:
        for col in predictors:
            others = [c for c in predictors if c != col]
            Xo = np.column_stack([np.ones(n)] + [sub[c].to_numpy(dtype=float) for c in others])
            yo = sub[col].to_numpy(dtype=float)
            bo, *_ = np.linalg.lstsq(Xo, yo, rcond=None)
            res_o = yo - Xo @ bo
            sst_o = float(np.sum((yo - yo.mean()) ** 2))
            r2_o = 1.0 - float(np.sum(res_o ** 2)) / sst_o if sst_o > 0 else 0.0
            vifs[col] = None if r2_o >= 0.9999 else _f(1.0 / (1.0 - r2_o))

    converged = bool(opt.success) and bool(np.all(np.isfinite(beta))) and bool(np.all(np.isfinite(se)))
    separation = (not converged) or bool(np.any(np.abs(beta) > 10.0)) or bool(np.any(se > 10.0))
    epv = n_events / k

    decision = [f"设计识别：二分类 Logistic 回归（因变量 {outcome_col}，事件水平 = {event_level}；"
                f"预测变量 {', '.join(predictors)}；n = {n}，事件数 = {n_events}）",
                "模型：logit(P(Y=1)) = β0 + Σβj·xj，最大似然估计；整体显著性使用似然比检验（LR χ²），"
                "系数同时报告 log-odds β 与 OR（95% CI）。"]
    decision.append(f"完整案例：原始 {raw_n} 行，纳入 {n} 行，排除 {n_excluded} 行（缺失值；非数值预测变量已拒绝）。")
    decision.append(f"模型收敛：{'是' if converged else '否（解释需谨慎）'}；事件数/预测变量数（EPV）= {epv:.1f}。")
    if robust_se == "hc3":
        if robust_info is not None:
            decision.append("系数推断：HC3 异方差稳健标准误（sandwich）；稳健 Wald χ² = "
                            f"{robust_info['wald_statistic']:.3f}（df = {k}），p = {robust_info['wald_p_value']:.3f}；"
                            "经典最大似然系数推断同时保留在 results.json 的 classical_* 字段。")
        else:
            decision.append("系数推断：请求 HC3 稳健标准误但计算失败，已回退经典 Logistic 推断。")
    if vifs:
        decision.append("多重共线性（VIF）：" + "；".join(
            f"{c}: {v:.2f}" if v is not None else f"{c}: NA" for c, v in vifs.items()))
    decision.append("多重比较：单个回归模型，无需额外校正。")

    caveats = ["Logistic 回归假设观测独立、logit 线性、无完全分离；OR 不是风险比（RR），横断面/观察性数据不能推断因果。",
               "应检查连续预测变量的 logit 线性与高杠杆/强影响点；必要时使用惩罚回归或 Firth logistic。"]
    if separation:
        caveats.append("检测到完全分离或模型未收敛的迹象（系数或 SE 异常偏大）；OR 与 CI 可能不可靠，建议使用 Firth/惩罚回归。")
    if epv < 10:
        caveats.append(f"事件数/预测变量数 = {epv:.1f} < 10，模型可能过拟合，OR 与 CI 不稳定。")
    if vifs and any(v is not None and v > 5 for v in vifs.values()):
        caveats.append("存在 VIF > 5 的预测变量，提示多重共线性；解释单个系数时应谨慎。")
    if encoded_predictors:
        caveats.append("部分预测变量为二分类文本编码（0 = 低/排序在前水平，1 = 高/排序在后水平）："
                       + "；".join(f"{c}: {m}" for c, m in encoded_predictors.items()))
    if robust_se == "hc3" and robust_info is not None:
        caveats.append("HC3 稳健标准误依赖大样本近似；小样本或完全分离时仍可能不稳定。")
    if n_excluded > 0:
        caveats.append(f"完整案例分析排除了 {n_excluded}/{raw_n} 行（缺失值）；请确认缺失机制并做敏感性分析。")

    if not converged:
        warnings.append(f"Logistic 回归优化未正常收敛：{opt.message}")
    if separation:
        warnings.append("可能存在完全分离/系数不稳定（|β| 或 SE 异常偏大）")

    return {
        "design": {"type": "logistic_regression", "outcome": outcome_col, "predictors": predictors,
                   "n": n, "n_input": raw_n, "n_complete": n, "n_excluded": n_excluded,
                   "events": n_events, "non_events": n - n_events, "event_level": event_level,
                   "levels": out_levels, "encoded_predictors": encoded_predictors,
                   "outcome_mapping": outcome_mapping},
        "descriptives": {outcome_col: describe(sub["__y"].to_numpy(dtype=float)),
                         **{c: describe(sub[c].to_numpy(dtype=float)) for c in predictors}},
        "assumptions": {"vif": vifs, "converged": converged, "separation_suspected": separation,
                        "events_per_predictor": _f(epv), "covariance_method": robust_se,
                        **({"robust_wald": {"test": "HC3 robust Wald",
                                            "statistic": robust_info["wald_statistic"],
                                            "df": robust_info["wald_df"],
                                            "p_value": robust_info["wald_p_value"]}}
                           if robust_se == "hc3" and robust_info is not None else {})},
        "primary_test": {"name": "Logistic regression (likelihood ratio test)", "short_name": "Logistic regression",
                         "statistic_name": "LR χ²", "statistic": _f(lr_stat), "df": k, "df1": k,
                         "p_value": _f(p_lr), "significant": bool(p_lr < alpha), "alpha": alpha},
        "effect_size": {"name": "McFadden pseudo-R²", "value": _f(mcfadden), "ci_low": None, "ci_high": None,
                        "ci_method": None, "auc": auc, "brier": _f(brier),
                        "log_likelihood": _f(ll_model), "null_log_likelihood": _f(ll_null)},
        "coefficients": coefficients,
        "posthoc": [],
        "multiplicity": {"method": "none (single regression model)", "n_comparisons": 0},
        "decision_path": decision,
        "caveats": caveats,
        "warnings": warnings,
    }


def analyze_paired_long(df: pd.DataFrame, subject_col: str, condition_col: str, outcome_col: str,
                        alpha: float = 0.05) -> Dict[str, Any]:
    """Paired analysis for long-format data: one row per subject × condition."""
    cols = [subject_col, condition_col, outcome_col]
    sub = df[cols].copy()
    sub[outcome_col] = pd.to_numeric(sub[outcome_col], errors="coerce")
    sub = sub.dropna(subset=cols)
    if sub.empty:
        raise ValueError("paired_long has no complete rows")
    sub[subject_col] = sub[subject_col].astype(str)
    sub[condition_col] = sub[condition_col].astype(str)
    levels = list(pd.unique(sub[condition_col]))
    if len(levels) != 2:
        raise ValueError(f"paired_long requires exactly 2 conditions, got {levels}")
    piv = sub.pivot_table(index=subject_col, columns=condition_col, values=outcome_col, aggfunc="mean")
    piv = piv[[levels[0], levels[1]]].dropna().reset_index()
    if len(piv) < 2:
        raise ValueError("paired_long needs at least 2 subjects with both conditions")
    result = analyze_two_paired(piv, levels[0], levels[1], alpha=alpha)
    result["design"]["long_format"] = {"subject_col": subject_col, "condition_col": condition_col,
                                       "outcome": outcome_col, "levels": levels}
    result["decision_path"].insert(
        0, f"设计识别：长表配对数据（subject={subject_col}, condition={condition_col}, outcome={outcome_col}, "
           f"n={len(piv)} 对；条件={levels[0]} vs {levels[1]}）")
    return result


def analyze_categorical(df: pd.DataFrame, col_a: str, col_b: str, alpha: float = 0.05) -> Dict[str, Any]:
    sub = df[[col_a, col_b]].dropna().astype(str)
    tab = pd.crosstab(sub[col_a], sub[col_b])
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        raise ValueError(f"cross-tab of {col_a} × {col_b} needs at least 2×2 levels, got {tab.shape}")
    chi2, p_chi, dof, exp = stats.chi2_contingency(tab.to_numpy(), correction=False)
    n = int(tab.to_numpy().sum())
    min_exp = float(exp.min())
    frac_lt5 = float((exp < 5).mean())
    rows, cols = tab.shape
    decision = [f"设计识别：两个分类变量列联表（{col_a} × {col_b}，n = {n}，{rows}×{cols}），双侧检验，α = {alpha}"]
    caveats: List[str] = []
    is_fisher = (rows == 2 and cols == 2 and (min_exp < 5))
    if is_fisher:
        try:
            odds, p = stats.fisher_exact(tab.to_numpy(), alternative="two-sided")
            primary = {"name": "Fisher's exact test", "short_name": "Fisher exact",
                       "statistic_name": "odds ratio", "statistic": _f(odds), "df": None, "p_value": _f(p),
                       "significant": bool(p < alpha), "alpha": alpha, "alternative": "two-sided"}
            decision.append(f"2×2 表最小期望频数 {min_exp:.2f} < 5 → Fisher 精确检验（双侧）；效应量 Cramér's V；附 OR。")
            effect = {"name": "Cramér's V", "value": cramers_v(float(chi2), n, rows, cols), "ci_low": None,
                      "ci_high": None, "ci_method": None, "odds_ratio": _f(odds)}
        except Exception as exc:
            raise ValueError(f"Fisher exact failed: {exc}")
    else:
        primary = {"name": "Pearson chi-square test", "short_name": "Chi-square",
                   "statistic_name": "χ²", "statistic": _f(chi2), "df": int(dof), "p_value": _f(p_chi),
                   "significant": bool(p_chi < alpha), "alpha": alpha, "alternative": "two-sided"}
        effect = {"name": "Cramér's V", "value": cramers_v(float(chi2), n, rows, cols), "ci_low": None,
                  "ci_high": None, "ci_method": None}
        decision.append("期望频数满足要求 → Pearson 卡方检验（不做 Yates 连续性校正）；效应量 Cramér's V。")
        if min_exp < 5:
            caveats.append(f"存在期望频数 < 5 的格子（最小 {min_exp:.2f}，{frac_lt5:.0%} 的格子 < 5）；卡方近似可能不可靠，建议合并类别或改用精确检验。")
    decision.append("多重比较：单次主检验，无需校正。")
    # cell percentages
    row_pct = tab.div(tab.sum(axis=1), axis=0)
    return {
        "design": {"type": "categorical", "row": col_a, "col": col_b, "n": n, "table_shape": [rows, cols]},
        "descriptives": {"counts": tab.to_dict(), "row_percent": row_pct.round(4).to_dict()},
        "assumptions": {"expected_min": min_exp, "expected_lt5_fraction": frac_lt5,
                        "expected": pd.DataFrame(exp, index=tab.index, columns=tab.columns).round(2).to_dict()},
        "primary_test": primary,
        "effect_size": effect,
        "posthoc": [],
        "multiplicity": {"method": "none (single primary test)", "n_comparisons": 0},
        "decision_path": decision,
        "caveats": caveats,
        "warnings": [],
    }


def analyze_multi_outcomes(df: pd.DataFrame, group_col: str, outcome_cols: Sequence[str], alpha: float = 0.05) -> Dict[str, Any]:
    """Run the appropriate independent-group test for several outcomes, then Holm-adjust across outcomes."""
    items = []
    pvals = []
    for oc in outcome_cols:
        r = _independent_core(df, group_col, oc, alpha=alpha)
        items.append(r)
        pvals.append(float(r["primary_test"]["p_value"]))
    adj = holm_adjust(pvals)
    for r, pa in zip(items, adj):
        r["p_adjusted_across_outcomes"] = float(pa)
        r["significant_after_outcome_adjustment"] = bool(pa < alpha)
        r["decision_path"].append(
            f"多重结局校正：{len(outcome_cols)} 个结局变量共同检验，Holm 校正后 p = {pa:.3f}（原始 p = {r['primary_test']['p_value']:.3f}）。"
        )
    return {
        "design": {"type": "multi_outcomes", "group": group_col, "outcomes": list(outcome_cols), "n_outcomes": len(outcome_cols)},
        "outcomes": items,
        "multiplicity": {"method": "Holm across outcomes (FWER)", "n_comparisons": len(outcome_cols),
                         "adjusted_p": {oc: float(pa) for oc, pa in zip(outcome_cols, adj)}},
        "decision_path": [
            f"设计识别：分组变量 {group_col}，{len(outcome_cols)} 个结局变量（{', '.join(outcome_cols)}）。",
            "对每个结局分别按独立组流程检验，再对跨结局的 p 值做 Holm 校正，避免多重比较导致的假阳性膨胀。",
        ],
        "caveats": ["多结局分析须同时报告原始 p 与校正后 p；主结局应在分析前预先指定，避免事后挑选（p-hacking）。"],
        "warnings": [],
    }


# ---------------------------------------------------------------------------
# data profiling + auto detection
# ---------------------------------------------------------------------------
def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    prof: Dict[str, Any] = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns": list(map(str, df.columns)),
        "missing": {str(c): int(df[c].isna().sum()) for c in df.columns},
        "duplicate_rows": int(df.duplicated().sum()),
        "column_profiles": {},
    }
    for c in df.columns:
        s = df[c]
        num = pd.to_numeric(s, errors="coerce")
        numeric_ratio = float(num.notna().sum() / max(1, s.notna().sum()))
        if numeric_ratio >= 0.9 and s.notna().sum() > 0:
            prof["column_profiles"][str(c)] = {"kind": "numeric", **describe(num.dropna().to_numpy())}
        else:
            vc = s.astype(str).value_counts(dropna=True)
            prof["column_profiles"][str(c)] = {
                "kind": "categorical", "n_unique": int(vc.size),
                "top_values": {str(k): int(v) for k, v in vc.head(8).items()},
            }
    return prof


def _numeric_like_columns(df: pd.DataFrame) -> List[str]:
    out = []
    for c in df.columns:
        s = df[c]
        num = pd.to_numeric(s, errors="coerce")
        nonnull = s.notna().sum()
        if nonnull > 0 and float(num.notna().sum() / nonnull) >= 0.9:
            out.append(c)
    return out


def infer_columns_and_design(df: pd.DataFrame, *, design: str = "auto", outcome: Optional[str] = None,
                             group: Optional[str] = None, paired_cols: Optional[Sequence[str]] = None,
                             x_col: Optional[str] = None, y_col: Optional[str] = None,
                             cat_cols: Optional[Sequence[str]] = None,
                             outcomes: Optional[Sequence[str]] = None,
                             predictors: Optional[Sequence[str]] = None,
                             subject_col: Optional[str] = None,
                             condition_col: Optional[str] = None) -> Dict[str, Any]:
    """Resolve user intent + heuristics into a concrete design and column mapping."""
    if design == "auto":
        if subject_col and condition_col and outcome:
            design = "paired_long"
        elif paired_cols:
            design = "two_paired"
        elif predictors and outcome:
            out_vals = df[outcome].dropna()
            design = "logistic_regression" if out_vals.nunique() == 2 else "linear_regression"
        elif outcomes:
            design = "multi_outcomes"
        elif cat_cols:
            design = "categorical"
        elif x_col and y_col:
            design = "correlation"
        elif group and outcome:
            lv = df[group].dropna().astype(str).nunique()
            design = "two_independent" if lv == 2 else "multi_independent"
        elif group and outcomes:
            design = "multi_outcomes"
        else:
            num_cols = _numeric_like_columns(df)
            cat_candidates = [c for c in df.columns if c not in num_cols and 2 <= df[c].nunique(dropna=True) <= 10]
            if group and outcome:
                pass
            elif len(cat_candidates) >= 1 and len(num_cols) >= 1:
                # pick most plausible: categorical with smallest nunique>=2 as group, first numeric as outcome
                group = group or cat_candidates[0]
                outcome = outcome or num_cols[0]
                lv = df[group].dropna().astype(str).nunique()
                design = "two_independent" if lv == 2 else "multi_independent"
            elif len(num_cols) == 2 and not cat_candidates:
                # paired if names suggest it
                a, b = num_cols
                low = (str(a) + " " + str(b)).lower()
                if any(tok in low for tok in ["pre", "post", "before", "after", "t0", "t1", "前", "后"]):
                    paired_cols = [a, b]
                    design = "two_paired"
                else:
                    x_col, y_col = num_cols
                    design = "correlation"
            elif len(cat_candidates) >= 2 and not num_cols:
                cat_cols = cat_candidates[:2]
                design = "categorical"
            else:
                raise ValueError(
                    "无法自动推断设计。请显式指定：--design {two_independent,multi_independent,two_paired,paired_long,correlation,linear_regression,logistic_regression,categorical,multi_outcomes} "
                    "以及 --group/--outcome、--paired-cols、--x-col/--y-col 或 --cat-cols。"
                )

    if design in ("two_independent", "multi_independent"):
        if not group or not outcome:
            raise ValueError(f"design '{design}' 需要 --group 与 --outcome")
    elif design == "two_paired":
        if not paired_cols or len(paired_cols) != 2:
            raise ValueError("design 'two_paired' 需要 --paired-cols col1,col2")
    elif design == "paired_long":
        if not subject_col or not condition_col or not outcome:
            raise ValueError("design 'paired_long' 需要 --subject-col、--condition-col 与 --outcome")
    elif design == "correlation":
        if not x_col or not y_col:
            raise ValueError("design 'correlation' 需要 --x-col 与 --y-col")
    elif design == "linear_regression":
        if not outcome or not predictors:
            raise ValueError("design 'linear_regression' 需要 --outcome 与 --predictors col1,col2,...")
    elif design == "logistic_regression":
        if not outcome or not predictors:
            raise ValueError("design 'logistic_regression' 需要 --outcome 与 --predictors col1,col2,...")
    elif design == "categorical":
        if not cat_cols or len(cat_cols) != 2:
            raise ValueError("design 'categorical' 需要 --cat-cols col1,col2")
    elif design == "multi_outcomes":
        if not group or not outcomes:
            raise ValueError("design 'multi_outcomes' 需要 --group 与 --outcomes col1,col2,...")
        if df[group].dropna().astype(str).nunique() < 2:
            raise ValueError("multi_outcomes 需要分组变量至少 2 个水平")
    else:
        raise ValueError(f"unknown design: {design}")

    # validate columns exist
    cols_to_check = [c for c in [outcome, group, x_col, y_col, subject_col, condition_col] if c]
    if paired_cols:
        cols_to_check += list(paired_cols)
    if predictors:
        cols_to_check += list(predictors)
    if cat_cols:
        cols_to_check += list(cat_cols)
    if outcomes:
        cols_to_check += list(outcomes)
    missing_cols = [c for c in cols_to_check if c not in df.columns]
    if missing_cols:
        raise ValueError(f"列不存在: {missing_cols}; 可用列: {list(df.columns)}")

    return {"design": design, "outcome": outcome, "group": group, "paired_cols": paired_cols,
            "x_col": x_col, "y_col": y_col, "cat_cols": cat_cols, "outcomes": outcomes,
            "predictors": predictors, "subject_col": subject_col, "condition_col": condition_col}


def analyze(df: pd.DataFrame, *, design: str = "auto", outcome: Optional[str] = None,
            group: Optional[str] = None, paired_cols: Optional[Sequence[str]] = None,
            x_col: Optional[str] = None, y_col: Optional[str] = None,
            cat_cols: Optional[Sequence[str]] = None, outcomes: Optional[Sequence[str]] = None,
            predictors: Optional[Sequence[str]] = None,
            subject_col: Optional[str] = None, condition_col: Optional[str] = None,
            alpha: float = 0.05, robust_se: str = "classical",
            event_level: Optional[str] = None) -> Dict[str, Any]:
    """Top-level analysis entry: returns the complete result dict (minus figures)."""
    spec = infer_columns_and_design(df, design=design, outcome=outcome, group=group,
                                    paired_cols=paired_cols, x_col=x_col, y_col=y_col,
                                    cat_cols=cat_cols, outcomes=outcomes, predictors=predictors,
                                    subject_col=subject_col, condition_col=condition_col)
    d = spec["design"]
    if robust_se not in ("classical", "hc3"):
        raise ValueError("robust_se must be 'classical' or 'hc3'")
    if robust_se != "classical" and d not in ("linear_regression", "logistic_regression"):
        raise ValueError(f"--robust-se {robust_se} 仅支持 linear_regression / logistic_regression，当前设计为 '{d}'")
    if event_level is not None and d != "logistic_regression":
        raise ValueError(f"--event-level 仅支持 logistic_regression，当前设计为 '{d}'")
    if d == "two_independent":
        body = _independent_core(df, spec["group"], spec["outcome"], alpha=alpha)
        design = body.pop("design")
    elif d == "multi_independent":
        n_lv = df[spec["group"]].dropna().astype(str).nunique()
        if n_lv == 2:
            body = _independent_core(df, spec["group"], spec["outcome"], alpha=alpha)
            body["design"]["type"] = "multi_independent"
            design = body.pop("design")
        else:
            body = _independent_core(df, spec["group"], spec["outcome"], alpha=alpha)
            design = body.pop("design")
    elif d == "two_paired":
        body = analyze_two_paired(df, spec["paired_cols"][0], spec["paired_cols"][1], alpha=alpha)
        design = body.pop("design")
    elif d == "paired_long":
        body = analyze_paired_long(df, spec["subject_col"], spec["condition_col"], spec["outcome"], alpha=alpha)
        design = body.pop("design")
    elif d == "correlation":
        body = analyze_correlation(df, spec["x_col"], spec["y_col"], alpha=alpha)
        design = body.pop("design")
    elif d == "linear_regression":
        body = analyze_linear_regression(df, spec["outcome"], spec["predictors"], alpha=alpha, robust_se=robust_se)
        design = body.pop("design")
    elif d == "logistic_regression":
        body = analyze_logistic_regression(df, spec["outcome"], spec["predictors"], alpha=alpha,
                                           robust_se=robust_se, event_level=event_level)
        design = body.pop("design")
    elif d == "categorical":
        body = analyze_categorical(df, spec["cat_cols"][0], spec["cat_cols"][1], alpha=alpha)
        design = body.pop("design")
    elif d == "multi_outcomes":
        body = analyze_multi_outcomes(df, spec["group"], spec["outcomes"], alpha=alpha)
        design = body.pop("design")
    else:
        raise ValueError(d)

    result: Dict[str, Any] = {
        "meta": {"tool": TOOL_NAME, "version": TOOL_VERSION},
        "input": {"n_rows": int(len(df)), "n_cols": int(df.shape[1]), "columns": list(map(str, df.columns))},
        "design": design,
        "data_profile": profile_dataframe(df),
    }
    result.update(body)
    result.setdefault("warnings", [])
    result.setdefault("caveats", [])
    return result
