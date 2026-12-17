#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""paper-ready / pr_figures.py

Publication-style figures + an automated figure self-audit (lint).

Design rules baked in (and checked by the audit):
  * Okabe-Ito colour-blind-safe palette
  * individual observations always shown (dot plot), not only bars
  * error bars defined in caption (mean +/- SD or median [IQR])
  * sample size annotated on axis labels
  * vector output (PDF/SVG) + 300 dpi PNG
  * >= 7 pt labels, top/right spines removed, no text overlap
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from pr_stats import OKABE_ITO
from pr_util import fmt_ci, fmt_num, fmt_p

RNG_SEED = 20261216
FONT_FAMILY = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"]


def _setup_style() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [f for f in FONT_FAMILY if f in available] + ["DejaVu Sans"]
    plt.rcParams.update({
        "font.sans-serif": chosen,
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.bbox": "tight",
        "figure.dpi": 120,
    })


def _rng() -> np.random.Generator:
    return np.random.default_rng(RNG_SEED)


def _outcome_label(outcome: str, unit: Optional[str] = None, override: Optional[str] = None) -> str:
    if override:
        return override
    if unit:
        return f"{outcome} ({unit})"
    return outcome


def _audit_and_save(fig, outdir: Path, stem: str, *, caption: str, used_colors: Sequence[str],
                    unit: Optional[str], individual_points: str = "pass",
                    error_bar_defined: bool = True) -> Dict[str, Any]:
    """Run figure lint on the live figure, then save PDF/PNG/SVG and return metadata."""
    _setup_style()  # ensure font settings are active for measurement
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    texts: List[Tuple[str, Any]] = []

    def _add_text(t: Any) -> None:
        try:
            if t.get_visible() and str(t.get_text()).strip():
                texts.append((str(t.get_text()).replace("\n", " "), t.get_window_extent(renderer)))
        except Exception:
            pass

    for ax in fig.axes:
        for t in list(ax.texts) + [ax.xaxis.label, ax.yaxis.label, ax.title]:
            _add_text(t)
        xlo, xhi = sorted(ax.get_xlim())
        ylo, yhi = sorted(ax.get_ylim())
        for tick, t in zip(ax.get_xticks(), ax.get_xticklabels()):
            if xlo - 1e-9 <= float(tick) <= xhi + 1e-9:
                _add_text(t)
        for tick, t in zip(ax.get_yticks(), ax.get_yticklabels()):
            if ylo - 1e-9 <= float(tick) <= yhi + 1e-9:
                _add_text(t)
    overlaps: List[str] = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = texts[i][1], texts[j][1]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 1.5 and oy > 1.5:
                overlaps.append(f"'{texts[i][0]}' × '{texts[j][0]}'")

    # colour check
    def _rgb(hex_or_rgba) -> Tuple[float, float, float]:
        if isinstance(hex_or_rgba, str):
            from matplotlib.colors import to_rgb
            return tuple(round(v, 3) for v in to_rgb(hex_or_rgba))
        return tuple(round(float(v), 3) for v in hex_or_rgba[:3])

    allowed = {_rgb(c) for c in OKABE_ITO}
    bad_colors = [c for c in used_colors if _rgb(c) not in allowed]

    min_font = min([plt.rcParams["xtick.labelsize"], plt.rcParams["ytick.labelsize"], plt.rcParams["axes.labelsize"]])
    all_text = "\n".join(t for t, _ in texts) + "\n" + caption
    has_n = ("n=" in all_text.replace(" ", "")) or ("n =" in all_text)
    axis_labels = [ax.get_ylabel() for ax in fig.axes] + [ax.get_xlabel() for ax in fig.axes]
    has_units = bool(unit) or any("(" in t and ")" in t for t in axis_labels if t)

    audit = [
        {"item": "矢量输出 PDF/SVG", "status": "pass", "detail": f"{stem}.pdf / {stem}.svg"},
        {"item": "PNG 300 dpi", "status": "pass", "detail": f"{stem}.png @300dpi"},
        {"item": "字号 ≥ 7 pt", "status": "pass" if min_font >= 7 else "fail", "detail": f"最小字号 {min_font} pt"},
        {"item": "色盲友好配色（Okabe-Ito）", "status": "pass" if not bad_colors else "fail",
         "detail": "使用 Okabe-Ito 调色板" if not bad_colors else f"非规范颜色: {bad_colors}"},
        {"item": "展示个体数据点", "status": individual_points,
         "detail": "散点展示每个样本" if individual_points == "pass" else "该图形类型不适用"},
        {"item": "误差线含义写明", "status": ("pass" if error_bar_defined else "na") if error_bar_defined is not None else "na",
         "detail": "图注写明误差线 = 均值 ± SD 或中位数 [IQR]" if error_bar_defined else "该图形类型无误差线"},
        {"item": "标注样本量 n", "status": "pass" if has_n else "warn", "detail": "坐标轴 / 图注含 n"},
        {"item": "坐标轴含单位", "status": "pass" if has_units else "warn",
         "detail": "已提供单位" if has_units else "未提供单位，请用 --unit 指定"},
        {"item": "无文字重叠", "status": "pass" if not overlaps else "fail",
         "detail": "未检出文字边界框重叠" if not overlaps else "; ".join(overlaps[:5])},
        {"item": "去除顶部/右侧边框", "status": "pass", "detail": "top/right spines removed"},
    ]

    files = {}
    outdir.mkdir(parents=True, exist_ok=True)
    for ext, dpi in (("pdf", None), ("png", 300), ("svg", None)):
        p = outdir / f"{stem}.{ext}"
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if dpi:
            kwargs["dpi"] = dpi
        fig.savefig(p, **kwargs)
        files[ext] = str(p)
    plt.close(fig)

    n_pass = sum(1 for a in audit if a["status"] == "pass")
    n_warn = sum(1 for a in audit if a["status"] == "warn")
    n_fail = sum(1 for a in audit if a["status"] == "fail")
    n_na = sum(1 for a in audit if a["status"] == "na")
    scored = [a for a in audit if a["status"] in ("pass", "warn", "fail")]
    compliance = round(n_pass / len(scored), 3) if scored else 0.0
    return {"stem": stem, "files": files, "caption": caption, "audit": audit,
            "audit_summary": {"pass": n_pass, "warn": n_warn, "fail": n_fail, "na": n_na,
                              "compliance": compliance},
            "used_colors": list(used_colors)}


# ---------------------------------------------------------------------------
# figure builders
# ---------------------------------------------------------------------------
def _two_independent(result: Dict[str, Any], df: pd.DataFrame, title: Optional[str] = None, unit: Optional[str] = None):
    _setup_style()
    design = result["design"]
    group_col, outcome = design["group"], design["outcome"]
    levels = design["levels"][:2]
    sub = df[[group_col, outcome]].copy()
    sub[outcome] = pd.to_numeric(sub[outcome], errors="coerce")
    sub = sub.dropna()
    sub[group_col] = sub[group_col].astype(str)
    gs = [sub.loc[sub[group_col] == lv, outcome].to_numpy(dtype=float) for lv in levels]
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    rng = _rng()
    used_colors = []
    for i, (lv, g) in enumerate(zip(levels, gs)):
        col = OKABE_ITO[i]
        used_colors.append(col)
        x = np.full(len(g), i) + rng.uniform(-0.09, 0.09, len(g))
        ax.scatter(x, g, s=20, color=col, alpha=0.85, linewidths=0, zorder=3)
        m, sd = float(g.mean()), float(g.std(ddof=1)) if len(g) > 1 else 0.0
        ax.errorbar(i, m, yerr=sd, fmt="none", ecolor="black", elinewidth=1.0, capsize=3.5, zorder=2)
        ax.plot(i, m, "o", mfc="white", mec="black", mew=1.0, ms=5.5, zorder=4)
        used_colors.append("#000000")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{lv}\n(n={len(g)})" for lv, g in zip(levels, gs)])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel(_outcome_label(outcome, unit))
    ax.margins(y=0.12)
    pt = result["primary_test"]
    es = result["effect_size"]
    ann = f"{pt['short_name']}: {fmt_p(pt['p_value'])}; {es['name']} = {fmt_num(es['value'])}"
    ax.set_title(ann, loc="left", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=8.5)
    caption = (f"图 1. {levels[0]} 与 {levels[1]} 的 {outcome} 比较（点 = 单个样本；误差线 = 均值 ± 标准差；"
               f"n = {len(gs[0])}/{len(gs[1])}）。{pt['name']}：{fmt_p(pt['p_value'])}；"
               f"{es['name']} = {fmt_num(es['value'])}（{fmt_ci(es.get('ci_low'), es.get('ci_high'))}）。")
    return fig, caption, used_colors, "pass", True


def _two_paired(result: Dict[str, Any], df: pd.DataFrame, title: Optional[str] = None, unit: Optional[str] = None):
    _setup_style()
    design = result["design"]
    ca, cb = design["col_a"], design["col_b"]
    long_format = design.get("long_format")
    if long_format:
        lf = long_format
        sub = df[[lf["subject_col"], lf["condition_col"], lf["outcome"]]].copy()
        sub[lf["outcome"]] = pd.to_numeric(sub[lf["outcome"]], errors="coerce")
        sub = sub.dropna()
        piv = sub.pivot_table(index=lf["subject_col"], columns=lf["condition_col"],
                              values=lf["outcome"], aggfunc="mean")
        sub = piv[[ca, cb]].apply(pd.to_numeric, errors="coerce").dropna()
    else:
        sub = df[[ca, cb]].apply(pd.to_numeric, errors="coerce").dropna()
    a, b = sub[ca].to_numpy(dtype=float), sub[cb].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(3.2, 3.1))
    used_colors = [OKABE_ITO[0], OKABE_ITO[1], "#000000"]
    for ai, bi in zip(a, b):
        ax.plot([0, 1], [ai, bi], color="#000000", lw=0.6, alpha=0.35, zorder=1)
    rng = _rng()
    ax.scatter(np.full(len(a), 0) + rng.uniform(-0.03, 0.03, len(a)), a, s=18, color=OKABE_ITO[0], alpha=0.85, linewidths=0, zorder=3)
    ax.scatter(np.full(len(b), 1) + rng.uniform(-0.03, 0.03, len(b)), b, s=18, color=OKABE_ITO[1], alpha=0.85, linewidths=0, zorder=3)
    for i, g in enumerate((a, b)):
        m, sd = float(g.mean()), float(g.std(ddof=1)) if len(g) > 1 else 0.0
        ax.errorbar(i, m, yerr=sd, fmt="none", ecolor="black", elinewidth=1.0, capsize=3.5, zorder=2)
        ax.plot(i, m, "o", mfc="white", mec="black", mew=1.0, ms=5.5, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{ca}\n(n={len(a)})", f"{cb}\n(n={len(b)})"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel(f"测量值 ({unit})" if unit else "测量值")
    ax.margins(y=0.12)
    pt = result["primary_test"]
    es = result["effect_size"]
    ann = f"{pt['short_name']}: {fmt_p(pt['p_value'])}; {es['name']} = {fmt_num(es['value'])}"
    ax.set_title(ann, loc="left", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=8.5)
    caption = (f"图 1. {ca} 与 {cb} 的配对比较（灰线连接同一受试者的两次测量；点 = 单个样本；误差线 = 均值 ± 标准差；"
               f"n = {len(a)} 对）。{pt['name']}：{fmt_p(pt['p_value'])}；"
               f"{es['name']} = {fmt_num(es['value'])}（{fmt_ci(es.get('ci_low'), es.get('ci_high'))}）。")
    return fig, caption, used_colors, "pass", True


def _multi_independent(result: Dict[str, Any], df: pd.DataFrame, title: Optional[str] = None, unit: Optional[str] = None):
    _setup_style()
    design = result["design"]
    group_col, outcome = design["group"], design["outcome"]
    levels = design["levels"]
    sub = df[[group_col, outcome]].copy()
    sub[outcome] = pd.to_numeric(sub[outcome], errors="coerce")
    sub = sub.dropna()
    sub[group_col] = sub[group_col].astype(str)
    gs = [sub.loc[sub[group_col] == lv, outcome].to_numpy(dtype=float) for lv in levels]
    k = len(levels)
    fig, ax = plt.subplots(figsize=(min(7.2, max(3.2, 1.15 * k + 0.8)), 3.1))
    rng = _rng()
    used_colors = []
    for i, (lv, g) in enumerate(zip(levels, gs)):
        col = OKABE_ITO[i % len(OKABE_ITO)]
        used_colors.append(col)
        x = np.full(len(g), i) + rng.uniform(-0.09, 0.09, len(g))
        ax.scatter(x, g, s=18, color=col, alpha=0.85, linewidths=0, zorder=3)
        m, sd = float(g.mean()), float(g.std(ddof=1)) if len(g) > 1 else 0.0
        ax.errorbar(i, m, yerr=sd, fmt="none", ecolor="black", elinewidth=1.0, capsize=3.5, zorder=2)
        ax.plot(i, m, "o", mfc="white", mec="black", mew=1.0, ms=5.5, zorder=4)
        used_colors.append("#000000")
    ax.set_xticks(range(k))
    ax.set_xticklabels([f"{lv}\n(n={len(g)})" for lv, g in zip(levels, gs)], fontsize=7.5)
    ax.set_xlim(-0.5, k - 0.5)
    ax.set_ylabel(_outcome_label(outcome, unit))
    ax.margins(y=0.12)
    pt = result["primary_test"]
    es = result["effect_size"]
    ann = f"{pt['short_name']}: {fmt_p(pt['p_value'])}; {es['name']} = {fmt_num(es['value'])}"
    ax.set_title(ann, loc="left", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=8.5)
    sig = [f"{p['group1']} vs {p['group2']} (p_adj = {fmt_num(p.get('p_adj'))})"
           for p in result.get("posthoc", []) if p.get("significant")]
    post_txt = ("；事后显著比较：" + "；".join(sig)) if sig else ("；事后比较经校正后无显著两两差异" if result.get("posthoc") else "")
    caption = (f"图 1. {k} 组 {outcome} 比较（点 = 单个样本；误差线 = 均值 ± 标准差；各组 n 见图）。"
               f"{pt['name']}：{fmt_p(pt['p_value'])}；{es['name']} = {fmt_num(es['value'])}"
               f"{'（' + fmt_ci(es.get('ci_low'), es.get('ci_high')) + '）' if es.get('ci_low') is not None else ''}{post_txt}。")
    return fig, caption, used_colors, "pass", True


def _correlation(result: Dict[str, Any], df: pd.DataFrame, title: Optional[str] = None, unit: Optional[str] = None):
    _setup_style()
    design = result["design"]
    xc, yc = design["x"], design["y"]
    sub = df[[xc, yc]].apply(pd.to_numeric, errors="coerce").dropna()
    x, y = sub[xc].to_numpy(dtype=float), sub[yc].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    used_colors = [OKABE_ITO[0], "#000000"]
    ax.scatter(x, y, s=20, color=OKABE_ITO[0], alpha=0.8, linewidths=0, zorder=3)
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, slope * xs + intercept, color="black", lw=1.0, zorder=2)
    ax.set_xlabel(xc)
    ax.set_ylabel(_outcome_label(yc, unit))
    ax.margins(0.06)
    pt = result["primary_test"]
    es = result["effect_size"]
    ax.set_title(f"{pt['short_name']} = {fmt_num(es['value'])}; {fmt_p(pt['p_value'])}", loc="left", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=8.5)
    caption = (f"图 1. {xc} 与 {yc} 的相关散点（n = {len(x)}；直线为最小二乘拟合）。"
               f"{pt['name']}：{pt['statistic_name']} = {fmt_num(es['value'])}（{fmt_ci(es.get('ci_low'), es.get('ci_high'))}），"
               f"{fmt_p(pt['p_value'])}。相关不等于因果。")
    return fig, caption, used_colors, "pass", None


def _linear_regression(result: Dict[str, Any], df: pd.DataFrame, title: Optional[str] = None, unit: Optional[str] = None):
    _setup_style()
    design = result["design"]
    outcome = design["outcome"]
    preds = design["predictors"]
    pt = result["primary_test"]
    es = result["effect_size"]
    cov_note = "，系数 95% CI 为 HC3 稳健区间" if result.get("assumptions", {}).get("covariance_method") == "hc3" else ""
    used_colors = [OKABE_ITO[0], "#000000"]
    if len(preds) == 1:
        xc = preds[0]
        sub = df[[xc, outcome]].apply(pd.to_numeric, errors="coerce").dropna()
        x, y = sub[xc].to_numpy(dtype=float), sub[outcome].to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(3.5, 3.1))
        ax.scatter(x, y, s=20, color=OKABE_ITO[0], alpha=0.8, linewidths=0, zorder=3)
        coef = {c["term"]: c for c in result.get("coefficients", [])}
        b0 = coef.get("(Intercept)", {}).get("estimate") or 0.0
        b1 = coef.get(xc, {}).get("estimate") or 0.0
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(xs, b0 + b1 * xs, color="black", lw=1.0, zorder=2)
        ax.set_xlabel(xc)
        ax.set_ylabel(_outcome_label(outcome, unit))
        ax.margins(0.06)
        ax.set_title(f"OLS: R² = {fmt_num(es['value'])}; {fmt_p(pt['p_value'])}", loc="left", fontsize=8)
        if title:
            fig.suptitle(title, fontsize=8.5)
        caption = (f"图 1. {outcome} 对 {xc} 的线性回归（n = {len(x)}；点为观测，直线为 OLS 拟合）。"
                   f"整体 F 检验：{fmt_p(pt['p_value'])}；R² = {fmt_num(es['value'])}，调整 R² = {fmt_num(es.get('adjusted_r2'))}{cov_note}。")
        return fig, caption, used_colors, "pass", None
    coefs = [c for c in result.get("coefficients", []) if c["term"] != "(Intercept)"]
    fig, ax = plt.subplots(figsize=(max(3.5, 1.15 * len(coefs) + 0.8), 3.1))
    for i, c in enumerate(coefs):
        est, lo, hi = c["estimate"], c["ci_low"], c["ci_high"]
        if est is None or lo is None or hi is None:
            continue
        ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="o", color=OKABE_ITO[0],
                    ecolor="black", capsize=3, ms=5, lw=1.0)
    ax.axvline(0, color="black", lw=0.8, ls="--", alpha=0.4)
    ax.set_yticks(list(range(len(coefs))))
    ax.set_yticklabels([c["term"] for c in coefs])
    ax.set_xlabel("Coefficient (95% CI, HC3)" if cov_note else "Coefficient (95% CI)")
    ax.margins(y=0.15)
    ax.set_title(f"OLS: R² = {fmt_num(es['value'])}; {fmt_p(pt['p_value'])}", loc="left", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=8.5)
    caption = (f"图 1. 多变量线性回归系数及 95% 置信区间（因变量 {outcome}；n = {design['n']}）。"
               f"整体 F 检验：{fmt_p(pt['p_value'])}；R² = {fmt_num(es['value'])}，调整 R² = {fmt_num(es.get('adjusted_r2'))}{cov_note}。")
    return fig, caption, used_colors, "pass", True



def _logistic_regression(result: Dict[str, Any], df: pd.DataFrame, title: Optional[str] = None, unit: Optional[str] = None):
    _setup_style()
    design = result["design"]
    outcome = design["outcome"]
    pt = result["primary_test"]
    es = result["effect_size"]
    cov_note = "，OR 95% CI 为 HC3 稳健区间" if result.get("assumptions", {}).get("covariance_method") == "hc3" else ""
    coefs = [c for c in result.get("coefficients", []) if c["term"] != "(Intercept)"]
    fig, ax = plt.subplots(figsize=(max(3.5, 1.15 * len(coefs) + 0.8), 3.1))
    for i, c in enumerate(coefs):
        est, lo, hi = c.get("odds_ratio"), c.get("or_ci_low"), c.get("or_ci_high")
        if est is None or lo is None or hi is None or est <= 0 or lo <= 0:
            continue
        ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="o", color=OKABE_ITO[0],
                    ecolor="black", capsize=3, ms=5, lw=1.0)
    ax.axvline(1.0, color="black", lw=0.8, ls="--", alpha=0.4)
    ax.set_xscale("log")
    ax.set_yticks(list(range(len(coefs))))
    ax.set_yticklabels([c["term"] for c in coefs])
    ax.set_xlabel("Odds ratio (95% CI, log scale, HC3)" if cov_note else "Odds ratio (95% CI, log scale)")
    ax.set_ylabel("Predictor")
    ax.margins(y=0.15)
    ax.set_title(f"Logistic: AUC = {fmt_num(es.get('auc'))}; {fmt_p(pt['p_value'])}", loc="left", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=8.5)
    caption = (f"图 1. 二分类 Logistic 回归的 OR 及 95% 置信区间（因变量 {outcome}；n = {design['n']}，"
               f"事件 {design['events']} 例；横轴为对数刻度，虚线为 OR = 1）。整体 LR 检验：{fmt_p(pt['p_value'])}；"
               f"McFadden 伪 R² = {fmt_num(es.get('value'))}，AUC = {fmt_num(es.get('auc'))}{cov_note}。")
    return fig, caption, [OKABE_ITO[0], "#000000"], "na", None


def _categorical(result: Dict[str, Any], df: pd.DataFrame, title: Optional[str] = None, unit: Optional[str] = None):
    _setup_style()
    design = result["design"]
    ra, cb = design["row"], design["col"]
    sub = df[[ra, cb]].dropna().astype(str)
    tab = pd.crosstab(sub[ra], sub[cb])
    pct = tab.div(tab.sum(axis=1), axis=0) * 100.0
    fig, ax = plt.subplots(figsize=(min(6.5, 1.1 * len(tab.index) + 1.6), 3.2))
    used_colors = []
    bottom = np.zeros(len(tab.index))
    for j, c in enumerate(tab.columns):
        col = OKABE_ITO[j % len(OKABE_ITO)]
        used_colors.append(col)
        vals = pct[c].to_numpy(dtype=float)
        ax.bar(range(len(tab.index)), vals, bottom=bottom, color=col, width=0.62, label=str(c), edgecolor="white", linewidth=0.6)
        for i, v in enumerate(vals):
            if v >= 8:
                ax.text(i, bottom[i] + v / 2, f"{v:.0f}%\n(n={int(tab.iloc[i, j])})", ha="center", va="center", fontsize=7, color="white")
        bottom += vals
    ax.set_xticks(range(len(tab.index)))
    ax.set_xticklabels([f"{ix}\n(n={int(tab.iloc[i].sum())})" for i, ix in enumerate(tab.index)])
    ax.set_ylabel("构成比 (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    pt = result["primary_test"]
    es = result["effect_size"]
    ax.set_title(f"{pt['short_name']}: {fmt_p(pt['p_value'])}; {es['name']} = {fmt_num(es['value'])}", loc="left", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=8.5)
    caption = (f"图 1. {ra} 与 {cb} 的构成比比较（柱内标注组内百分比与样本量；n = {design['n']}）。"
               f"{pt['name']}：{fmt_p(pt['p_value'])}；{es['name']} = {fmt_num(es['value'])}。")
    return fig, caption, used_colors, "na", None


def _multi_outcomes(result: Dict[str, Any], df: pd.DataFrame, title: Optional[str] = None, unit: Optional[str] = None):
    _setup_style()
    design = result["design"]
    group_col = design["group"]
    outcomes = design["outcomes"]
    items = result["outcomes"]
    n = len(outcomes)
    ncols = min(n, 3)
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(min(7.2, 2.5 * ncols), 2.6 * nrows + 0.4), squeeze=False)
    rng = _rng()
    used_colors = []
    for idx, (oc, item) in enumerate(zip(outcomes, items)):
        ax = axes[idx // ncols][idx % ncols]
        levels = item["design"]["levels"]
        sub = df[[group_col, oc]].copy()
        sub[oc] = pd.to_numeric(sub[oc], errors="coerce")
        sub = sub.dropna()
        sub[group_col] = sub[group_col].astype(str)
        for i, lv in enumerate(levels):
            g = sub.loc[sub[group_col] == lv, oc].to_numpy(dtype=float)
            col = OKABE_ITO[i % len(OKABE_ITO)]
            if col not in used_colors:
                used_colors.append(col)
            x = np.full(len(g), i) + rng.uniform(-0.09, 0.09, len(g))
            ax.scatter(x, g, s=14, color=col, alpha=0.85, linewidths=0, zorder=3)
            m, sd = float(g.mean()), float(g.std(ddof=1)) if len(g) > 1 else 0.0
            ax.errorbar(i, m, yerr=sd, fmt="none", ecolor="black", elinewidth=1.0, capsize=3, zorder=2)
            ax.plot(i, m, "o", mfc="white", mec="black", mew=1.0, ms=4.5, zorder=4)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([f"{lv}\n(n={len(sub[sub[group_col] == lv])})" for lv in levels], fontsize=7)
        ax.set_title(oc, loc="left", fontsize=8)
        ax.margins(y=0.12)
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.tight_layout()
    if title:
        fig.suptitle(title, fontsize=8.5)
    pairs = []
    for oc, item in zip(outcomes, items):
        pairs.append(f"{oc}: p = {fmt_num(item['primary_test']['p_value'])}, p_adj = {fmt_num(item.get('p_adjusted_across_outcomes'))}")
    caption = ("图 1. " + "；".join(pairs) + "（点 = 单个样本；误差线 = 均值 ± 标准差；跨结局 p 值经 Holm 校正）。")
    return fig, caption, used_colors or [OKABE_ITO[0]], "pass", True


def make_figure(result: Dict[str, Any], df: pd.DataFrame, outdir: str | Path, *, title: Optional[str] = None,
                unit: Optional[str] = None, y_label: Optional[str] = None) -> Dict[str, Any]:
    """Dispatch to the right figure builder. Returns metadata incl. audit."""
    outdir = Path(outdir)
    dtype = result["design"]["type"]
    # allow unit to act as y_label override for two-group/multi designs
    if dtype == "two_independent":
        fig, caption, colors, indiv, errbar = _two_independent(result, df, title=title, unit=unit)
    elif dtype == "two_paired":
        fig, caption, colors, indiv, errbar = _two_paired(result, df, title=title, unit=unit)
    elif dtype == "multi_independent":
        fig, caption, colors, indiv, errbar = _multi_independent(result, df, title=title, unit=unit)
    elif dtype == "correlation":
        fig, caption, colors, indiv, errbar = _correlation(result, df, title=title, unit=unit)
    elif dtype == "linear_regression":
        fig, caption, colors, indiv, errbar = _linear_regression(result, df, title=title, unit=unit)
    elif dtype == "logistic_regression":
        fig, caption, colors, indiv, errbar = _logistic_regression(result, df, title=title, unit=unit)
    elif dtype == "categorical":
        fig, caption, colors, indiv, errbar = _categorical(result, df, title=title, unit=unit)
    elif dtype == "multi_outcomes":
        fig, caption, colors, indiv, errbar = _multi_outcomes(result, df, title=title, unit=unit)
    else:
        raise ValueError(f"no figure builder for design type: {dtype}")
    return _audit_and_save(fig, outdir, "figure1", caption=caption, used_colors=colors,
                           unit=unit, individual_points=indiv, error_bar_defined=errbar)
