#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the paper-ready CLI on all benchmark tasks (the 'with skill' arm).

Usage: python benchmark/run_skill_arm.py [--tasks t01,t02] [--outdir benchmark/results/skill]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "benchmark" / "tasks"

TASK_ARGS = {
    "t01_two_group_normal_equal": ["--unit", "分"],
    "t02_two_group_unequal_var": [],
    "t03_two_group_skewed_outliers": [],
    "t04_paired_before_after": [],
    "t05_paired_nonnormal": [],
    "t06_three_group_anova": ["--unit", "kg"],
    "t07_three_group_unequal_var": ["--unit", "ms"],
    "t08_three_group_nonnormal": ["--unit", "s"],
    "t09_correlation_outlier": [],
    "t10_categorical_fisher": [],
    "t11_small_n": ["--unit", "分"],
    "t12_multiple_outcomes": ["--group", "group", "--outcomes", "il6,tnf,crp,bmi,heart_rate"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="", help="comma-separated task ids or prefixes (default: all)")
    ap.add_argument("--outdir", default=str(ROOT / "benchmark" / "results" / "skill"))
    args = ap.parse_args()
    wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out_root = Path(args.outdir)

    failures = 0
    for task_dir in sorted(TASKS_DIR.iterdir()):
        if not task_dir.is_dir():
            continue
        tid = task_dir.name
        if wanted and not any(tid.startswith(w) for w in wanted):
            continue
        short = tid.split("_")[0]
        outdir = out_root / short
        cmd = [sys.executable, str(ROOT / "scripts" / "paper_ready.py"), "analyze",
               "--data", str(task_dir / "data.csv"), "--outdir", str(outdir)] + TASK_ARGS.get(tid, [])
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        ok = p.returncode == 0
        if not ok:
            failures += 1
        summary = ""
        if ok:
            try:
                j = json.loads(p.stdout[p.stdout.find("{"):])
                rs = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
                pt = rs.get("primary_test", {}).get("name") if rs["design"]["type"] != "multi_outcomes" else "multi_outcomes"
                summary = f"{pt} | trace={j['traceability_rate']:.2f}"
            except Exception as e:
                summary = f"(parse failed: {e})"
        print(f"[{'OK' if ok else 'FAIL'}] {tid}: {summary}")
        if not ok:
            print((p.stderr or "")[-800:])
    print(f"done. failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
