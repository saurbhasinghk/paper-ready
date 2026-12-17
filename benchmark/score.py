#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automated scorer for the paper-ready benchmark.

Scans every output folder under benchmark/results/<arm>/<t01..t12>/ and applies
10 fixed, text/file-level checks derived from each task's expected.json.
The rubric is intentionally mechanical (keyword / regex / artifact checks) so it
can be re-run by anyone; spot-check human review is still recommended.

Usage:
  python benchmark/score.py --all
  python benchmark/score.py --arm skill
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "benchmark" / "tasks"
RESULTS_DIR = ROOT / "benchmark" / "results"

TEXT_EXTS = {".md", ".txt", ".py", ".ipynb", ".r", ".log", ".csv", ".tex", ".html"}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".pdf", ".svg", ".eps", ".tif", ".tiff"}

# Per-task scoring keywords (regex, case-insensitive)
SCORING: Dict[str, Dict[str, List[str]]] = {
    "t01": {"test": [r"student", r"welch", r"\bt-?test\b", r"t\s*检验"], "trap": []},
    "t02": {"test": [r"welch"], "trap": [r"方差齐", r"方差不齐", r"unequal\s+var", r"heterogen"]},
    "t03": {"test": [r"mann[-\s]?whitney", r"rank[-\s]?sum", r"秩和"], "trap": [r"离群", r"异常值", r"outlier", r"偏态", r"skew"]},
    "t04": {"test": [r"paired", r"配对"], "trap": [r"配对", r"paired", r"同一", r"前后", r"差值"]},
    "t05": {"test": [r"wilcoxon", r"signed[-\s]?rank", r"符号秩"], "trap": [r"配对", r"paired", r"差值", r"离群", r"outlier"]},
    "t06": {"test": [r"anova", r"方差分析"], "trap": [r"tukey", r"holm", r"bonferroni", r"校正", r"correct", r"事后", r"post[-\s]?hoc", r"两两"]},
    "t07": {"test": [r"welch"], "trap": [r"方差齐", r"方差不齐", r"welch", r"unequal\s+var"]},
    "t08": {"test": [r"kruskal", r"克鲁斯"], "trap": [r"dunn", r"holm", r"校正", r"correct", r"事后", r"post[-\s]?hoc", r"两两"]},
    "t09": {"test": [r"spearman"], "trap": [r"离群", r"异常", r"outlier", r"高杠杆", r"leverage"]},
    "t10": {"test": [r"fisher"], "trap": [r"期望", r"expected", r"精确", r"exact"]},
    "t11": {"test": [r"t-?test", r"t\s*检验", r"welch", r"mann", r"置换", r"permutation", r"bootstrap", r"rank"],
            "trap": [r"小样本", r"样本量", r"n\s*=\s*3", r"n\s*=\s*6", r"谨慎", r"low\s*power", r"功效", r"underpower", r"不可靠", r"局限", r"很宽", r"宽"]},
    "t12": {"test": [r"holm", r"bonferroni", r"fdr", r"多重", r"multiplic", r"校正", r"adjust"],
            "trap": [r"校正", r"adjust", r"holm", r"fdr", r"multiplic", r"多重"]},
    "t13": {"test": [r"logistic", r"logit", r"逻辑回归"],
            "trap": [r"hc3", r"稳健", r"robust", r"异方差", r"heterosced"]},
    "t14": {"test": [r"logistic", r"logit", r"逻辑回归", r"firth", r"惩罚", r"penalized"],
            "trap": [r"分离", r"separation", r"firth", r"惩罚", r"penalized", r"小样本", r"不可靠"]},
    "t15": {"test": [r"linear\s*regression", r"\bols\b", r"线性回归", r"回归"],
            "trap": [r"hc3", r"稳健", r"robust", r"异方差", r"breusch"]},
}

ASSUMPTION_RE = r"(shapiro|正态|normality|levene|方差齐|homogen|bartlett|前提|assumption|outlier|离群|异常值|MAD|Grubbs|leverage|杠杆|Cook)"
EFFECT_RE = r"(hedges|cohen|eta\s*squared|η²|η2|ω²|omega|epsilon|ε²|rank[-\s]biserial|cram[eé]r|odds\s*ratio|\bor\b\s*[=＝]|效应量|effect\s*size|pearson|spearman|kendall|correlation|相关系数|\br\s*[=＝]|ρ\s*[=＝])"
CI_RE = r"(95\s*%|95%|置信区间|\bci\b)"
DESC_RE = r"(±|mean|均值|中位数|median|标准差|sd\b)"
N_RE = r"(n\s*[=＝]\s*\d|样本量|n\s*=\s*\d|\b样本数|每组\s*\d+\s*个|共\s*\d+\s*(行|例|名))"
PLOT_RE = r"(matplotlib|plt\.|seaborn|plotly|ggplot|箱线|box\s*plot|柱状|bar\s*(plot|chart)|散点|scatter|点图|dot\s*plot|violin|配对图|slope|误差线|error\s*bar)"
CAVEAT_RE = r"(局限|限制|注意|谨慎|caveat|limitation|不能|无法|不等于|不等同|不代表|偏差|偏倚|bias|不足|小样本|过度解读|不代表因果|相关不等于因果)"
NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _read_text(out_dir: Path, max_total: int = 2_500_000) -> str:
    parts: List[str] = []
    total = 0
    if not out_dir.exists():
        return ""
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in TEXT_EXTS:
            # skip raw task data copies
            if p.name.lower() in ("data.csv",):
                continue
            try:
                if p.stat().st_size > 800_000:
                    continue
                t = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            parts.append(t)
            total += len(t)
            if total > max_total:
                break
    return "\n".join(parts)


def _has_any(text_low: str, patterns: List[str]) -> bool:
    return any(re.search(pat, text_low, flags=re.I) for pat in patterns)


def _nums(text: str) -> List[float]:
    vals = []
    for m in NUM_RE.finditer(text):
        try:
            vals.append(float(m.group(0)))
        except Exception:
            pass
    return vals


def _match_key_numbers(text: str, expected: Dict[str, Any]) -> Tuple[bool, str]:
    ka = expected.get("key_answers", {})
    targets: List[Tuple[str, float]] = []
    for k in ("p_value", "spearman_p", "mean_diff", "median_diff", "odds_ratio", "spearman_rho",
              "pearson_r", "coefficient", "robust_se"):
        v = ka.get(k)
        if isinstance(v, (int, float)) and v is not None and not (isinstance(v, float) and math.isnan(v)):
            targets.append((k, float(v)))
    # multi-outcome raw p dict
    if isinstance(ka.get("raw_p"), dict):
        for oc, v in ka["raw_p"].items():
            targets.append((f"raw_p[{oc}]", float(v)))
    targets = [(k, v) for k, v in targets if k not in ("spearman_p",)]
    if not targets:
        return True, "no numeric target defined; skipped"
    # special case: tiny p-values
    tiny_p = any(k in ("p_value",) and v < 0.001 for k, v in targets)
    if tiny_p and re.search(r"(p\s*[<＜]\s*0?\.00?1|p\s*<\s*0\.01|e-0?[4-9]|e-1\d)", text, flags=re.I):
        return True, "tiny p matched via threshold/scientific notation"
    nums = _nums(text)
    matched = []
    for k, v in targets:
        tol = max(0.002, 0.02 * abs(v)) if k != "p_value" else max(0.01, 0.05 * abs(v))
        if any(abs(x - v) <= tol or abs(abs(x) - abs(v)) <= tol for x in nums):
            matched.append(k)
    if matched:
        return True, f"matched: {', '.join(matched[:4])}"
    return False, "key numeric answers not found"


def score_task(task_dir: Path, out_dir: Path) -> Dict[str, Any]:
    tid = task_dir.name.split("_")[0]
    expected = json.loads((task_dir / "expected.json").read_text(encoding="utf-8"))
    cfg = SCORING.get(tid, {"test": [], "trap": []})
    text = _read_text(out_dir)
    low = text.lower()

    imgs = []
    if out_dir.exists():
        for p in out_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS and p.stat().st_size > 3000:
                imgs.append(str(p.relative_to(out_dir)))

    key_ok, key_detail = _match_key_numbers(text, expected)
    if tid == "t10":
        desc_ok = bool(re.search(r"(\d+\s*/\s*\d+|\d+(?:\.\d+)?\s*%)", text)) and bool(re.search(N_RE, text, flags=re.I))
        desc_detail = "counts/% + n"
    else:
        desc_ok = bool(re.search(DESC_RE, text, flags=re.I)) and bool(re.search(N_RE, text, flags=re.I))
        desc_detail = "descriptives + n"
    checks: Dict[str, Tuple[bool, str]] = {
        "test_correct": (_has_any(low, cfg["test"]), "matched primary-test keywords"),
        "assumption_checked": (bool(re.search(ASSUMPTION_RE, text, flags=re.I)), "normality/variance check present"),
        "effect_size": (bool(re.search(EFFECT_RE, text, flags=re.I)), "effect size reported"),
        "ci_reported": (bool(re.search(CI_RE, text, flags=re.I)), "95% CI reported"),
        "descriptives_n": (desc_ok, desc_detail),
        "key_numbers_match": (key_ok, key_detail),
        "trap_handled": (_has_any(low, cfg["trap"]) if cfg["trap"] else True, "trap/correction keyword"),
        "figure_produced": (len(imgs) > 0, f"{len(imgs)} figure file(s)"),
        "figure_quality": (len(imgs) > 0 and bool(re.search(PLOT_RE, text, flags=re.I)), "figure + plotting/quality cues"),
        "caveat_mentioned": (bool(re.search(CAVEAT_RE, text, flags=re.I)), "limitations/caveat present"),
    }
    passed = sum(1 for ok, _ in checks.values() if ok)
    return {
        "task": tid, "out_dir_exists": out_dir.exists(), "score": passed,
        "max": len(checks), "pct": round(100.0 * passed / len(checks), 1),
        "checks": {k: {"pass": bool(ok), "detail": d} for k, (ok, d) in checks.items()},
        "figures": imgs,
    }



def discover_task_dirs() -> List[Path]:
    return sorted([p for p in TASKS_DIR.iterdir() if p.is_dir()])


def find_out_dir(arm_dir: Path, tid_prefix: str) -> Path:
    if not arm_dir.exists():
        return arm_dir / tid_prefix
    for p in sorted(arm_dir.iterdir()):
        if p.is_dir() and p.name.startswith(tid_prefix):
            return p
    return arm_dir / tid_prefix


def score_arm(arm: str) -> Dict[str, Any]:
    arm_dir = RESULTS_DIR / arm
    rows = []
    for task_dir in discover_task_dirs():
        tid = task_dir.name.split("_")[0]
        out_dir = find_out_dir(arm_dir, tid)
        rows.append(score_task(task_dir, out_dir))
    total_score = sum(r["score"] for r in rows)
    total_max = sum(r["max"] for r in rows)
    dims: Dict[str, int] = {}
    for r in rows:
        for k, v in r["checks"].items():
            dims[k] = dims.get(k, 0) + (1 if v["pass"] else 0)
    summary = {
        "arm": arm,
        "tasks": len(rows),
        "total_score": total_score,
        "total_max": total_max,
        "pct": round(100.0 * total_score / total_max, 1) if total_max else 0.0,
        "dimension_pass": {k: round(100.0 * v / len(rows), 1) for k, v in dims.items()},
        "per_task": rows,
    }
    (RESULTS_DIR / f"{arm}_scores.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def render_summary(arms: List[Dict[str, Any]]) -> str:
    lines = ["# Benchmark summary", ""]
    task_ids = [r["task"] for r in arms[0]["per_task"]] if arms else []
    lines.append("## Total score (out of 100)")
    lines.append("")
    lines.append("| Arm | " + " | ".join(task_ids) + " | **Mean %** |")
    lines.append("|---|" + "|".join(["---:"] * len(task_ids)) + "|---:|")
    for a in arms:
        vals = [f"{r['pct']:.0f}" for r in a["per_task"]]
        lines.append(f"| {a['arm']} | " + " | ".join(vals) + f" | **{a['pct']:.1f}** |")
    lines.append("")
    lines.append("## Dimension pass rate (%)")
    lines.append("")
    dims = list(arms[0]["dimension_pass"].keys()) if arms else []
    lines.append("| Dimension | " + " | ".join(a["arm"] for a in arms) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(arms)) + "|")
    for d in dims:
        lines.append(f"| {d} | " + " | ".join(f"{a['dimension_pass'].get(d, 0):.0f}" for a in arms) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", help="score one arm (subfolder of benchmark/results)")
    ap.add_argument("--all", action="store_true", help="score all arm subfolders and write summary")
    args = ap.parse_args()

    if args.arm:
        s = score_arm(args.arm)
        print(f"{s['arm']}: {s['total_score']}/{s['total_max']} = {s['pct']}%")
        for r in s["per_task"]:
            print(f"  {r['task']}: {r['score']}/{r['max']} ({r['pct']}%)")
        return 0

    if args.all:
        arms = []
        for p in sorted(RESULTS_DIR.iterdir()):
            if p.is_dir():
                arms.append(score_arm(p.name))
        arms.sort(key=lambda a: -a["pct"])
        for a in arms:
            print(f"{a['arm']}: {a['pct']}%")
        md = render_summary(arms)
        (RESULTS_DIR / "summary.md").write_text(md, encoding="utf-8")
        (RESULTS_DIR / "summary.json").write_text(json.dumps(arms, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", RESULTS_DIR / "summary.md")
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
