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
import hashlib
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


def _portable_path(value: str | Path, *, redact: bool = False) -> str:
    """Return a shareable path: basename when redacted, relative when under cwd, else basename."""
    p = Path(value)
    if redact:
        return p.name
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.name


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_is_under_cwd(path: str | Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path.cwd().resolve())
        return True
    except ValueError:
        return False


def _split_cols(s: Any) -> Optional[List[str]]:
    if not s:
        return None
    if isinstance(s, (list, tuple)):
        return [str(c).strip() for c in s if str(c).strip()]
    return [c.strip() for c in str(s).split(",") if c.strip()]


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
                   choices=["auto", "two_independent", "multi_independent", "two_paired", "paired_long",
                            "correlation", "linear_regression", "logistic_regression", "categorical", "multi_outcomes"])
    p.add_argument("--outcome", help="结局/数值变量列名")
    p.add_argument("--group", help="分组列名")
    p.add_argument("--paired-cols", help="配对两列，逗号分隔，如 pre,post")
    p.add_argument("--subject-col", help="长表配对数据的受试者 ID 列")
    p.add_argument("--condition-col", help="长表配对数据的条件/时间点列")
    p.add_argument("--x-col", help="相关分析 X 列")
    p.add_argument("--y-col", help="相关分析 Y 列")
    p.add_argument("--predictors", help="线性回归预测变量列名，逗号分隔，如 age,bmi,sex")
    p.add_argument("--cat-cols", help="列联表两列，逗号分隔，如 sex,outcome")
    p.add_argument("--outcomes", help="多结局列名，逗号分隔，如 y1,y2,y3")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--robust-se", default="classical", choices=["classical", "hc3"],
                   help="回归系数标准误：classical（默认）或 hc3 异方差稳健标准误")
    p.add_argument("--event-level", help="Logistic 回归的事件/阳性类别；默认取排序后的较大类别")
    p.add_argument("--unit", help="结局变量的单位（写入图轴与图注，如 mg/dL）")
    p.add_argument("--y-label", help="直接覆盖 Y 轴标签")
    p.add_argument("--title", help="报告标题")
    p.add_argument("--no-figures", action="store_true", help="不生成图表")
    p.add_argument("--redact-paths", action="store_true",
                   help="报告中只保留输入/输出文件名（默认保留相对路径，避免泄露本机绝对路径）")

    d = sub.add_parser("doctor", help="检查 Python、依赖包与输出目录是否可用")
    d.add_argument("--outdir", default="paper-ready-out", help="用于写入测试的目录")

    sub.add_parser("list-designs", help="列出支持的研究设计及对应参数")

    b = sub.add_parser("batch", help="按 manifest 批量运行多个分析（同一进程，适合多数据集/多结局）")
    b.add_argument("--manifest", required=True, help="JSON manifest 路径（数组或 {'analyses': [...]}）")
    b.add_argument("--outdir", default="paper-ready-batch", help="批量输出根目录")
    b.add_argument("--no-figures", action="store_true", help="所有任务都不生成图表")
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
    ("two_paired", "同一批受试者前后测（宽表两列）", "--paired-cols pre,post"),
    ("paired_long", "同一批受试者多次测量（长表）", "--subject-col id --condition-col time --outcome Y"),
    ("correlation", "两个连续变量相关", "--x-col X --y-col Y"),
    ("linear_regression", "线性回归（OLS，多预测变量；可选 HC3 稳健 SE）", "--outcome Y --predictors X1,X2 [--robust-se hc3]"),
    ("logistic_regression", "二分类 Logistic 回归（OR/95% CI）", "--outcome Y --predictors X1,X2"),
    ("categorical", "两个分类变量列联表", "--cat-cols A,B"),
    ("multi_outcomes", "多个结局变量 + 跨结局 Holm 校正", "--group G --outcomes Y1,Y2,Y3"),
]


def cmd_list_designs(args: argparse.Namespace) -> int:
    print("paper-ready 支持的统计设计：")
    for key, desc, flags in DESIGN_HELP:
        print(f"  {key:<18} {desc:<38} {flags}")
    print("\n示例：paper-ready analyze --data data.csv --group treatment --outcome score --unit mg --outdir out")
    return 0


def cmd_analyze(args: argparse.Namespace, command_override: Optional[str] = None) -> int:
    df = load_table(args.data)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    result: dict = pr_stats.analyze(
        df, design=args.design, outcome=args.outcome, group=args.group,
        paired_cols=_split_cols(args.paired_cols), x_col=args.x_col, y_col=args.y_col,
        cat_cols=_split_cols(args.cat_cols), outcomes=_split_cols(args.outcomes),
        predictors=_split_cols(args.predictors), subject_col=args.subject_col,
        condition_col=args.condition_col, alpha=args.alpha,
        robust_se=getattr(args, "robust_se", "classical"),
        event_level=getattr(args, "event_level", None),
    )

    env = {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "pandas": pd.__version__}
    try:
        import matplotlib
        env["matplotlib"] = matplotlib.__version__
    except Exception:
        pass
    redact = bool(getattr(args, "redact_paths", False))
    data_display = _portable_path(args.data, redact=redact)
    outdir_display = _portable_path(outdir, redact=redact)
    input_path_redacted = redact or not _path_is_under_cwd(args.data)
    input_sha256 = _sha256_file(args.data)
    repro_note = "输入路径已脱敏；复现时请恢复原始路径，并用 SHA-256 核对文件。" if input_path_redacted else ""
    result.setdefault("meta", {})
    result["meta"].update({
        "generated_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "environment": env,
        "title": args.title or "统计分析报告",
        "input_file": data_display,
        "input_file_name": Path(args.data).name,
        "input_sha256": input_sha256,
        "input_path_redacted": input_path_redacted,
        "repro_note": repro_note,
    })

    if not args.no_figures:
        try:
            import pr_figures
            fig = pr_figures.make_figure(result, df, outdir, title=args.title,
                                         unit=args.unit, y_label=args.y_label)
            if isinstance(fig.get("files"), dict):
                fig["files"] = {k: _portable_path(v, redact=redact) for k, v in fig["files"].items()}
            result["figure"] = fig
        except Exception as exc:  # figures should not kill the analysis
            result["warnings"] = list(result.get("warnings", [])) + [f"图表生成失败: {exc}"]

    # manuscript text + traceability
    result["report_text"] = pr_report.build_texts(result)
    trace_text = result["report_text"].get("results_zh", "") + "\n" + result["report_text"].get("results_en", "")
    result["traceability"] = pr_verify.trace_check(trace_text, result)

    if command_override:
        cmd = command_override
    else:
        spec = {k: getattr(args, k, ANALYZE_DEFAULTS.get(k)) for k in ANALYZE_DEFAULTS}
        if redact:
            spec["redact_paths"] = True
        cmd = build_analyze_command(spec, Path(args.data), outdir, redact=redact)
    md = pr_report.render_report(result, command=cmd, data_file=data_display, outdir=outdir_display)

    (outdir / "results.json").write_text(
        json.dumps(_json_safe(result), ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    (outdir / "report.md").write_text(md, encoding="utf-8")
    html_path = None
    try:
        import pr_html
        html_path = pr_html.render_html(md, result, outdir, title=args.title, command=cmd,
                                        data_file=data_display)
    except Exception as exc:
        result["warnings"] = list(result.get("warnings", [])) + [f"HTML 报告生成失败: {exc}"]
        (outdir / "results.json").write_text(
            json.dumps(_json_safe(result), ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )

    brief = {
        "design": result["design"]["type"],
        "primary_test": result.get("primary_test", {}).get("name") if result["design"]["type"] != "multi_outcomes" else "multi_outcomes",
        "report": str(outdir / "report.md"),
        "html_report": str(html_path) if html_path else None,
        "results_json": str(outdir / "results.json"),
        "figure": result.get("figure", {}).get("files") if result.get("figure") else None,
        "traceability_rate": result["traceability"]["rate"],
        "warnings": result.get("warnings", []),
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0


ANALYZE_DEFAULTS: dict[str, Any] = {
    "design": "auto", "outcome": None, "group": None, "paired_cols": None, "subject_col": None,
    "condition_col": None, "x_col": None, "y_col": None, "cat_cols": None, "outcomes": None,
    "predictors": None, "alpha": 0.05, "robust_se": "classical", "event_level": None,
    "unit": None, "y_label": None, "title": None, "no_figures": False,
    "redact_paths": False,
}


MULTI_VALUE_FIELDS = ("paired_cols", "cat_cols", "outcomes", "predictors")
CLI_FLAG_FIELDS = [
    ("outcome", "--outcome"), ("group", "--group"), ("paired_cols", "--paired-cols"),
    ("subject_col", "--subject-col"), ("condition_col", "--condition-col"),
    ("x_col", "--x-col"), ("y_col", "--y-col"), ("predictors", "--predictors"),
    ("cat_cols", "--cat-cols"), ("outcomes", "--outcomes"),
    ("unit", "--unit"), ("y_label", "--y-label"), ("title", "--title"), ("event_level", "--event-level"),
]


def build_analyze_command(spec: dict[str, Any], data_path: Path, outdir: Path, *, redact: bool = False) -> str:
    """Serialize the effective analyze parameters so batch reports are fully reproducible."""
    redact = redact or bool(spec.get("redact_paths"))
    argv = ["python", "scripts/paper_ready.py", "analyze",
            "--data", _portable_path(data_path, redact=redact),
            "--outdir", _portable_path(outdir, redact=redact)]
    if spec.get("design") and spec.get("design") != "auto":
        argv += ["--design", str(spec["design"])]
    for key, flag in CLI_FLAG_FIELDS:
        value = spec.get(key)
        if value is None or value == "":
            continue
        if isinstance(value, (list, tuple)):
            value = ",".join(str(v) for v in value)
        argv += [flag, str(value)]
    alpha = spec.get("alpha")
    if alpha is not None and float(alpha) != 0.05:
        argv += ["--alpha", str(alpha)]
    if spec.get("robust_se") not in (None, "", "classical"):
        argv += ["--robust-se", str(spec["robust_se"])]
    if spec.get("no_figures"):
        argv.append("--no-figures")
    if spec.get("redact_paths"):
        argv.append("--redact-paths")
    return " ".join(shlex.quote(a) for a in argv)


def cmd_batch(args: argparse.Namespace) -> int:
    import contextlib
    import io

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"manifest 不存在: {manifest_path}", file=sys.stderr)
        return 1
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = payload.get("analyses") if isinstance(payload, dict) else payload
    if not isinstance(items, list) or not items:
        print("manifest 需要是非空数组，或包含非空 analyses 数组的对象", file=sys.stderr)
        return 1
    base_dir = manifest_path.parent
    base_out = Path(args.outdir)
    base_out.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    failures = 0
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict) or not item.get("data"):
            failures += 1
            summaries.append({"index": i, "error": "missing data path"})
            continue
        spec = dict(ANALYZE_DEFAULTS)
        spec.update(item)
        for key in MULTI_VALUE_FIELDS:
            if isinstance(spec.get(key), (list, tuple)):
                spec[key] = ",".join(str(v) for v in spec[key])
        if args.no_figures:
            spec["no_figures"] = True
        data_path = Path(spec["data"])
        if not data_path.is_absolute():
            data_path = base_dir / data_path
        out_value = spec.get("outdir")
        if out_value:
            outdir = Path(out_value)
            if not outdir.is_absolute():
                outdir = base_out / outdir
        else:
            outdir = base_out / f"{i:02d}_{data_path.stem}"
        ns_fields = {k: v for k, v in spec.items() if k not in ("data", "outdir")}
        ns = argparse.Namespace(data=str(data_path), outdir=str(outdir), **ns_fields)
        cmd_str = build_analyze_command(spec, data_path, outdir)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cmd_analyze(ns, command_override=cmd_str)
            result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
            summaries.append({
                "index": i, "data": str(data_path), "report": str(outdir / "report.md"),
                "design": result["design"]["type"],
                "primary_test": result.get("primary_test", {}).get("name") if result["design"]["type"] != "multi_outcomes" else "multi_outcomes",
                "traceability_rate": result.get("traceability", {}).get("rate"),
                "ok": True,
            })
        except Exception as exc:  # noqa: BLE001 - batch continues and reports per-item failure
            failures += 1
            summaries.append({"index": i, "data": str(data_path), "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    summary = {"manifest": str(manifest_path), "total": len(items), "failed": failures, "items": summaries}
    (base_out / "batch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, ensure_ascii=False, indent=2))
    return 0 if failures == 0 else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "analyze":
        return cmd_analyze(args)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    if args.cmd == "list-designs":
        return cmd_list_designs(args)
    if args.cmd == "batch":
        return cmd_batch(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
