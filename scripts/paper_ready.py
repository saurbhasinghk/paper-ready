#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""paper-ready CLI.

Usage examples:
  python scripts/paper_ready.py analyze --data data.csv --group treatment --outcome score --outdir out
  python scripts/paper_ready.py analyze --data data.csv --design auto --outdir out --unit mg
  python scripts/paper_ready.py analyze --data paired.csv --paired-cols pre,post --outdir out
  python scripts/paper_ready.py analyze --data data.csv --x-col x --y-col y --outdir out
  python scripts/paper_ready.py analyze --data survey.csv --cat-cols sex,outcome --outdir out
  python scripts/paper_ready.py analyze --data multi.csv --group treatment --outcomes y1,y2,y3 --outdir out
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib
import json
import platform
import shlex
import sys
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pandas as pd
import scipy

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pr_report
import pr_stats
import pr_verify


def _split_cols(s: Optional[str]) -> Optional[List[str]]:
    if not s:
        return None
    return [c.strip() for c in s.split(",") if c.strip()]


def load_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"数据文件不存在: {p}")
    suf = p.suffix.lower()
    if suf in (".csv", ".txt", ".tsv"):
        try:
            if suf == ".tsv":
                df = pd.read_csv(p, sep="\t")
            else:
                df = pd.read_csv(p)
            if df.shape[1] == 1:
                df2 = pd.read_csv(p, sep=None, engine="python")
                if df2.shape[1] > 1:
                    df = df2
            return df
        except Exception:
            return pd.read_csv(p, sep=None, engine="python")
    if suf in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(p)
    raise ValueError(f"不支持的数据格式: {suf}（支持 .csv / .tsv / .txt / .xlsx）")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy types & non-string keys."""
    if isinstance(obj, dict):
        return {(str(k) if not isinstance(k, str) else k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    return obj


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="paper-ready", description="科研数据统计体检 + 投稿级作图 Skill")
    parser.add_argument("--version", action="version", version=f"paper-ready {pr_stats.TOOL_VERSION}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="运行统计分析、生成图表与报告")
    p.add_argument("--data", required=True, help="数据文件（CSV/TSV/XLSX）")
    p.add_argument("--outdir", default="paper-ready-out", help="输出目录")
    p.add_argument("--design", default="auto",
                   choices=["auto", "two_independent", "multi_independent", "two_paired",
                            "correlation", "linear_regression", "categorical", "multi_outcomes"])
    p.add_argument("--outcome", help="结局/数值变量列名")
    p.add_argument("--group", help="分组列名")
    p.add_argument("--paired-cols", help="配对两列，逗号分隔，如 pre,post")
    p.add_argument("--x-col", help="相关分析 X 列")
    p.add_argument("--y-col", help="相关分析 Y 列")
    p.add_argument("--predictors", help="线性回归预测变量列名，逗号分隔，如 age,bmi,sex")
    p.add_argument("--cat-cols", help="列联表两列，逗号分隔，如 sex,outcome")
    p.add_argument("--outcomes", help="多结局列名，逗号分隔，如 y1,y2,y3")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--unit", help="结局变量的单位（写入图轴与图注，如 mg/dL）")
    p.add_argument("--y-label", help="直接覆盖 Y 轴标签")
    p.add_argument("--title", help="报告标题")
    p.add_argument("--no-figures", action="store_true", help="不生成图表")

    d = sub.add_parser("doctor", help="检查 Python、依赖包与输出目录是否可用")
    d.add_argument("--outdir", default="paper-ready-out", help="用于写入测试的目录")

    sub.add_parser("list-designs", help="列出支持的研究设计及对应参数")
    return parser


def cmd_doctor(args: argparse.Namespace) -> int:
    checks = []

    def add(name: str, ok: bool, detail: str, required: bool = True) -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail, "required": required})

    add("python", sys.version_info >= (3, 10), platform.python_version())
    for mod_name in ("numpy", "scipy", "pandas", "matplotlib", "openpyxl"):
        try:
            mod = importlib.import_module(mod_name)
            add(mod_name, True, str(getattr(mod, "__version__", "installed")))
        except Exception as exc:  # noqa: BLE001 - diagnostic records import failures
            add(mod_name, False, str(exc))
    outdir = Path(args.outdir)
    try:
        outdir.mkdir(parents=True, exist_ok=True)
        probe = outdir / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        add("outdir_writable", True, str(outdir))
    except Exception as exc:  # noqa: BLE001 - diagnostic records write failures
        add("outdir_writable", False, str(exc))
    ok = all(c["pass"] for c in checks if c["required"])
    print(json.dumps({"ok": ok, "tool": "paper-ready", "version": pr_stats.TOOL_VERSION, "checks": checks},
                     ensure_ascii=False, indent=2))
    return 0 if ok else 1


DESIGN_HELP = [
    ("two_independent", "2 个独立组比较", "--group G --outcome Y"),
    ("multi_independent", "≥3 个独立组比较（自动 ANOVA/Welch/Kruskal）", "--group G --outcome Y"),
    ("two_paired", "同一批受试者前后测（配对）", "--paired-cols pre,post"),
    ("correlation", "两个连续变量相关", "--x-col X --y-col Y"),
    ("linear_regression", "线性回归（OLS，多预测变量）", "--outcome Y --predictors X1,X2"),
    ("categorical", "两个分类变量列联表", "--cat-cols A,B"),
    ("multi_outcomes", "多个结局变量 + 跨结局 Holm 校正", "--group G --outcomes Y1,Y2,Y3"),
]


def cmd_list_designs(args: argparse.Namespace) -> int:
    print("paper-ready 支持的统计设计：")
    for key, desc, flags in DESIGN_HELP:
        print(f"  {key:<18} {desc:<38} {flags}")
    print("\n示例：paper-ready analyze --data data.csv --group treatment --outcome score --unit mg --outdir out")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    df = load_table(args.data)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    result: dict = pr_stats.analyze(
        df, design=args.design, outcome=args.outcome, group=args.group,
        paired_cols=_split_cols(args.paired_cols), x_col=args.x_col, y_col=args.y_col,
        cat_cols=_split_cols(args.cat_cols), outcomes=_split_cols(args.outcomes),
        predictors=_split_cols(args.predictors), alpha=args.alpha,
    )

    env = {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "pandas": pd.__version__}
    try:
        import matplotlib
        env["matplotlib"] = matplotlib.__version__
    except Exception:
        pass
    result.setdefault("meta", {})
    result["meta"].update({
        "generated_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "environment": env,
        "title": args.title or "统计分析报告",
        "input_file": str(Path(args.data).resolve()),
    })

    if not args.no_figures:
        try:
            import pr_figures
            fig = pr_figures.make_figure(result, df, outdir, title=args.title,
                                         unit=args.unit, y_label=args.y_label)
            result["figure"] = fig
        except Exception as exc:  # figures should not kill the analysis
            result["warnings"] = list(result.get("warnings", [])) + [f"图表生成失败: {exc}"]

    # manuscript text + traceability
    result["report_text"] = pr_report.build_texts(result)
    trace_text = result["report_text"].get("results_zh", "") + "\n" + result["report_text"].get("results_en", "")
    result["traceability"] = pr_verify.trace_check(trace_text, result)

    cmd = "python scripts/paper_ready.py " + " ".join(shlex.quote(a) for a in sys.argv[1:])
    md = pr_report.render_report(result, command=cmd, data_file=str(Path(args.data)), outdir=str(outdir))

    (outdir / "results.json").write_text(
        json.dumps(_json_safe(result), ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    (outdir / "report.md").write_text(md, encoding="utf-8")

    brief = {
        "design": result["design"]["type"],
        "primary_test": result.get("primary_test", {}).get("name") if result["design"]["type"] != "multi_outcomes" else "multi_outcomes",
        "report": str(outdir / "report.md"),
        "results_json": str(outdir / "results.json"),
        "figure": result.get("figure", {}).get("files") if result.get("figure") else None,
        "traceability_rate": result["traceability"]["rate"],
        "warnings": result.get("warnings", []),
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "analyze":
        return cmd_analyze(args)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    if args.cmd == "list-designs":
        return cmd_list_designs(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
