#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""paper-ready / pr_verify.py

Traceability check: every decimal number in the generated Results prose must
exist in results.json (within rounding tolerance). This is the guard against
hallucinated statistics.
"""
from __future__ import annotations

import math
import re
from typing import Any, List, Set

_NUM_RE = re.compile(r"-?\d+\.\d+(?:[eE][+-]?\d+)?")


def flatten_numbers(obj: Any, out: List[float] | None = None) -> List[float]:
    if out is None:
        out = []
    if isinstance(obj, dict):
        for v in obj.values():
            flatten_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            flatten_numbers(v, out)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        try:
            f = float(obj)
            if not (math.isnan(f) or math.isinf(f)):
                out.append(f)
        except Exception:
            pass
    return out


def trace_check(text: str, result: Any, rel_tol: float = 0.015, abs_tol: float = 0.0015) -> dict:
    """Check each decimal token in ``text`` against numeric values in ``result``."""
    allowed = flatten_numbers(result)
    tokens = []
    for m in _NUM_RE.finditer(text):
        prefix = text[max(0, m.start() - 4):m.start()]
        # skip threshold expressions like 'p < 0.001'
        if "<" in prefix:
            continue
        tokens.append(m.group(0))
    matched = 0
    unmatched: List[str] = []
    for tok in tokens:
        try:
            v = float(tok)
        except Exception:
            unmatched.append(tok)
            continue
        ok = False
        for a in allowed:
            if math.isclose(v, a, rel_tol=rel_tol, abs_tol=abs_tol):
                ok = True
                break
            # allow sign-flipped z/t statistics (direction arbitrary in prose)
            if math.isclose(v, -a, rel_tol=rel_tol, abs_tol=abs_tol):
                ok = True
                break
        if ok:
            matched += 1
        else:
            unmatched.append(tok)
    checked = len(tokens)
    return {"checked": checked, "matched": matched,
            "rate": (matched / checked if checked else 1.0),
            "unmatched": unmatched[:20]}
