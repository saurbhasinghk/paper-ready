#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Formatting helpers shared by report and figure modules."""
from __future__ import annotations

from typing import Optional


def fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "p = NA"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def fmt_p_eq(p: Optional[float]) -> str:
    """Explicit p for tables / prose where 'p = ...' is required."""
    if p is None:
        return "NA"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def fmt_num(x: Optional[float], sig: int = 3) -> str:
    if x is None:
        return "NA"
    try:
        v = float(x)
    except Exception:
        return str(x)
    if v != v:  # NaN
        return "NA"
    if v == 0:
        return "0"
    av = abs(v)
    if av >= 1e4 or av < 1e-3:
        return f"{v:.2e}"
    return f"{v:.{sig}g}"


def fmt_ci(lo: Optional[float], hi: Optional[float], level: int = 95) -> str:
    if lo is None or hi is None:
        return f"{level}% CI NA"
    return f"{level}% CI [{fmt_num(lo)}, {fmt_num(hi)}]"


def fmt_mean_sd(desc: dict) -> str:
    if not desc or desc.get("n", 0) == 0:
        return "NA"
    sd = desc.get("sd")
    if sd is None:
        return f"{fmt_num(desc.get('mean'))} (n=1)"
    return f"{fmt_num(desc.get('mean'))} ± {fmt_num(sd)}"


def fmt_median_iqr(desc: dict) -> str:
    if not desc or desc.get("n", 0) == 0:
        return "NA"
    return f"{fmt_num(desc.get('median'))} [{fmt_num(desc.get('q1'))}, {fmt_num(desc.get('q3'))}]"
