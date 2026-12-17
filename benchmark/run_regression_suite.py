#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the extension regression tasks t13-t15 (Logistic / HC3 / separation).

These tasks cover capabilities added after the original 12-task four-arm benchmark:
  t13 logistic regression with HC3 robust inference
  t14 small-sample complete separation guard
  t15 OLS regression with heteroscedastic errors and HC3 robust inference

Usage:
  python benchmark/run_regression_suite.py
  python benchmark/run_regression_suite.py --out benchmark/results/regression_suite.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASKS_DIR = HERE / "regression_tasks"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from score import score_task  # noqa: E402

TASK_ARGS: dict[str, list[str]] = {
    "t13_logistic_hc3": ["--design", "logistic_regression", "--outcome", "readmission",
                         "--predictors", "age,biomarker,prior_event", "--robust-se", "hc3",
                         "--title", "Logistic HC3 regression"],
    "t14_logistic_separation": ["--design", "logistic_regression", "--outcome", "response",
                                "--predictors", "treatment,age",
                                "--title", "Small-sample separation diagnostics"],
    "t15_ols_hc3": ["--design", "linear_regression", "--outcome", "symptom_score",
                    "--predictors", "dose,age", "--robust-se", "hc3",
                    "--title", "Heteroscedastic OLS with HC3"],
}


def _contract_checks(task_id: str, result: dict[str, Any], report_md: str, html_exists: bool) -> dict[str, bool]:
    assumptions = result.get("assumptions", {})
    pt_name = str(result.get("primary_test", {}).get("name", ""))
    traceability = result.get("traceability", {}).get("rate")
    figure_fail = result.get("figure", {}).get("audit_summary", {}).get("fail")
    checks = {
        "exit_ok": True,
        "traceability_1.0": traceability == 1.0,
        "html_report": html_exists,
        "figure_no_fail": figure_fail == 0,
    }
    if task_id.startswith("t13"):
        checks.update({
            "primary_logistic": "Logistic regression" in pt_name,
            "hc3_covariance": assumptions.get("covariance_method") == "hc3",
            "robust_wald_present": "robust_wald" in assumptions,
            "report_mentions_hc3": "HC3" in report_md and "Wald" in report_md,
        })
    elif task_id.startswith("t14"):
        checks.update({
            "primary_logistic": "Logistic regression" in pt_name,
            "separation_detected": assumptions.get("separation_suspected") is True,
            "report_warns_separation": ("分离" in report_md and "Firth" in report_md),
        })
    elif task_id.startswith("t15"):
        checks.update({
            "primary_ols": "OLS linear regression" in pt_name,
            "hc3_covariance": assumptions.get("covariance_method") == "hc3",
            "robust_wald_present": "robust_wald" in assumptions,
            "report_mentions_hc3": "HC3" in report_md and "Wald" in report_md,
        })
    return checks


def run_suite(out_path: Path | None) -> dict[str, Any]:
    rows = []
    failures = 0
    for task_dir in sorted(p for p in TASKS_DIR.iterdir() if p.is_dir()):
        task_id = task_dir.name
        args = TASK_ARGS.get(task_id)
        if args is None:
            continue
        with tempfile.TemporaryDirectory(prefix=f"pr-reg-{task_id}-") as tmp:
            outdir = Path(tmp) / "out"
            cmd = [sys.executable, str(ROOT / "scripts" / "paper_ready.py"), "analyze",
                   "--data", str(task_dir / "data.csv"), "--outdir", str(outdir), *args]
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", check=False)
            if proc.returncode != 0:
                failures += 1
                rows.append({"task": task_id, "ok": False, "error": proc.stderr[-1000:]})
                continue
            result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
            report_md = (outdir / "report.md").read_text(encoding="utf-8")
            html_exists = (outdir / "report.html").exists()
            graded = score_task(task_dir, outdir)
            contracts = _contract_checks(task_id, result, report_md, html_exists)
            full_score = graded["score"] == graded["max"]
            ok = full_score and all(contracts.values())
            if not ok:
                failures += 1
            rows.append({
                "task": task_id, "ok": ok, "score": graded["score"], "max": graded["max"],
                "rubric_checks": {k: v["pass"] for k, v in graded["checks"].items()},
                "contract_checks": contracts,
                "primary_test": result.get("primary_test", {}).get("name"),
                "traceability_rate": result.get("traceability", {}).get("rate"),
                "figure_audit_summary": result.get("figure", {}).get("audit_summary"),
            })
    summary = {"total": len(rows), "failed": failures, "tasks": rows}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run extension regression tasks t13-t15")
    parser.add_argument("--out", default=str(HERE / "results" / "regression_suite.json"),
                        help="path to write the JSON summary")
    args = parser.parse_args(argv)
    summary = run_suite(Path(args.out))
    for row in summary["tasks"]:
        if row.get("ok"):
            print(f"[OK] {row['task']}: rubric {row['score']}/{row['max']}")
        else:
            print(f"[FAIL] {row['task']}: {row.get('error') or row.get('rubric_checks') or row.get('contract_checks')}")
    print(f"done. failed={summary['failed']} / {summary['total']}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
