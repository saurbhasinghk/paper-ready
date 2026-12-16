#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Engineering-deliverability checklist (separate from the 10-item statistical rubric).

Checks, per arm/task output folder:
  1. structured_results : a machine-readable results JSON (besides charts/source data)
  2. repro_command       : report/code states how to reproduce (command or script entry)
  3. figure_audit        : report contains an explicit figure self-audit / compliance table
  4. bilingual_paragraph : both Chinese and English manuscript paragraphs (Methods/Results)
  5. traceability_claim  : a numeric traceability check is present (e.g. traceability rate)

Usage: python benchmark/audit_extras.py
Writes benchmark/results/extras.json + extras.md
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "benchmark" / "tasks"
RESULTS_DIR = ROOT / "benchmark" / "results"


def _texts(out_dir: Path) -> Dict[str, str]:
    out = {}
    if not out_dir.exists():
        return out
    for p in out_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".md", ".txt", ".py", ".json", ".ipynb"} and p.stat().st_size < 800_000:
            try:
                out[str(p.relative_to(out_dir))] = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                pass
    return out


def check_task(out_dir: Path) -> Dict[str, bool]:
    files = _texts(out_dir)
    all_text = "\n".join(files.values())
    low = all_text.lower()
    md_text = "\n".join(v for k, v in files.items() if k.lower().endswith((".md", ".txt")))
    md_low = md_text.lower()

    # 1. structured results JSON: a results-like json (not just source data)
    json_files = [k for k in files if k.lower().endswith(".json")]
    results_like = [k for k in json_files if any(tok in k.lower() for tok in ("result", "summary", "stats", "analysis"))]
    if not results_like and json_files:
        # any json that parses to a dict containing p-value-ish keys
        for k in json_files:
            try:
                obj = json.loads(files[k])
                s = json.dumps(obj)[:20000].lower()
                if "p_value" in s or '"p"' in s or "pvalue" in s or "coef" in s:
                    results_like.append(k)
                    break
            except Exception:
                pass
    structured = bool(results_like)

    # 2. reproducibility: mentions a runnable command or script entry
    repro = bool(re.search(r"(python\s+\S+\.py|复现|reproduce|reproduction|运行命令|analysis\.py)", md_text + "\n" + all_text, flags=re.I))

    # 3. figure audit / compliance table in report
    fig_audit = bool(re.search(r"(图表自检|自检合规|合规率|audit.*figure|figure.*audit|compliance)", md_text, flags=re.I))

    # 4. bilingual manuscript paragraphs (Chinese Methods/Results + English Methods/Results)
    has_zh_methods = bool(re.search(r"(方法（中文）|方法\(中文\)|方法：|方法:)", md_text))
    has_en_methods = bool(re.search(r"(methods\s*\(english\)|methods\s*\(en\)|statistical analyses were performed|statistical analysis was performed|were compared using|was performed in python)", md_low))
    has_results_section_en = bool(re.search(r"(results\s*\(english\)|results\s*\(en\))", md_low)) and has_en_methods
    bilingual = bool(has_zh_methods and (has_results_section_en or has_en_methods))

    # 5. traceability check present
    trace = bool(re.search(r"(溯源|traceability)", md_text + "\n" + all_text, flags=re.I))

    return {
        "structured_results_json": structured,
        "repro_command": repro,
        "figure_audit_table": fig_audit,
        "bilingual_manuscript_paragraphs": bilingual,
        "traceability_check": trace,
    }


def main() -> int:
    arms: List[str] = [p.name for p in sorted(RESULTS_DIR.iterdir()) if p.is_dir() and not p.name.startswith(("_", "skill_scores"))]
    arm_results: Dict[str, Any] = {}
    for arm in arms:
        arm_dir = RESULTS_DIR / arm
        per = []
        for td in sorted(TASKS_DIR.iterdir()):
            tid = td.name.split("_")[0]
            out = arm_dir / tid
            if not out.is_dir():
                continue
            per.append({"task": tid, **check_task(out)})
        if not per:
            continue
        dims = list(per[0].keys())[1:]
        arm_results[arm] = {
            "tasks": len(per),
            "per_task": per,
            "dimension_pass_pct": {d: round(100.0 * sum(1 for r in per if r[d]) / len(per), 1) for d in dims},
            "overall_pct": round(100.0 * sum(1 for r in per for d in dims if r[d]) / (len(per) * len(dims)), 1),
        }
    (RESULTS_DIR / "extras.json").write_text(json.dumps(arm_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # markdown
    lines = ["# Engineering-deliverability checklist (%)", ""]
    dims = list(next(iter(arm_results.values()))["dimension_pass_pct"].keys()) if arm_results else []
    lines.append("| Dimension | " + " | ".join(arm_results.keys()) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(arm_results)) + "|")
    for d in dims:
        lines.append(f"| {d} | " + " | ".join(f"{arm_results[a]['dimension_pass_pct'][d]:.0f}" for a in arm_results) + " |")
    lines.append("| **Overall** | " + " | ".join(f"**{arm_results[a]['overall_pct']:.0f}**" for a in arm_results) + " |")
    lines.append("")
    (RESULTS_DIR / "extras.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
