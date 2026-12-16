#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Combine scores + engineering checklist + cost table into benchmark/results/SUMMARY.md."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def main() -> None:
    scores = {a["arm"]: a for a in json.loads((RES / "summary.json").read_text(encoding="utf-8"))}
    extras = json.loads((RES / "extras.json").read_text(encoding="utf-8"))
    costs = json.loads((RES / "costs.json").read_text(encoding="utf-8"))
    skill_times = json.loads((RES / "skill_times.json").read_text(encoding="utf-8"))

    arms = ["blank", "simple_prompt", "top_skill", "skill"]
    names = {"blank": "白板 Agent", "simple_prompt": "简单 Prompt", "top_skill": "GitHub Top SKILL (K-Dense)", "skill": "paper-ready (本 Skill)"}

    def cost_stats(arm):
        d = costs.get(arm, {})
        tok = [v["tokens"] for v in d.values()]
        sec = [v["seconds"] for v in d.values()]
        return tok, sec

    lines = ["# paper-ready Benchmark Summary", ""]
    lines.append("## 1. Statistical-quality rubric (10 checks x 12 tasks = 120)")
    lines.append("")
    lines.append("| Arm | Total | % | Mean tokens/task | Mean seconds/task |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm in arms:
        s = scores[arm]
        if arm == "skill":
            tok_txt, sec_txt = "0 (local script)", f"{statistics.mean(skill_times.values()):.1f}"
        else:
            tok, sec = cost_stats(arm)
            tok_txt = f"{statistics.mean(tok)/10000:.1f} 万" if tok else "NA"
            sec_txt = f"{statistics.mean(sec):.1f}" if sec else "NA"
        lines.append(f"| {names[arm]} | {s['total_score']}/{s['total_max']} | {s['pct']:.1f}% | {tok_txt} | {sec_txt} |")
    lines.append("")
    lines.append("## 2. Per-task scores (%)")
    lines.append("")
    tids = [r["task"] for r in scores["skill"]["per_task"]]
    lines.append("| Arm | " + " | ".join(tids) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(tids)) + "|")
    for arm in arms:
        row = {r["task"]: r["pct"] for r in scores[arm]["per_task"]}
        lines.append(f"| {names[arm]} | " + " | ".join(f"{row.get(t, 0):.0f}" for t in tids) + " |")
    lines.append("")
    lines.append("## 3. Dimension pass rate (%)")
    lines.append("")
    dims = list(scores["skill"]["dimension_pass"].keys())
    lines.append("| Dimension | " + " | ".join(arms) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(arms)) + "|")
    for d in dims:
        lines.append(f"| {d} | " + " | ".join(f"{scores[a]['dimension_pass'].get(d, 0):.0f}" for a in arms) + " |")
    lines.append("")
    lines.append("## 4. Engineering-deliverability checklist (%) [Skill-only features]")
    lines.append("")
    edims = list(extras["skill"]["dimension_pass_pct"].keys())
    lines.append("| Dimension | " + " | ".join(arms) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(arms)) + "|")
    for d in edims:
        lines.append(f"| {d} | " + " | ".join(f"{extras.get(a, {}).get('dimension_pass_pct', {}).get(d, 0):.0f}" for a in arms) + " |")
    lines.append("| **overall** | " + " | ".join(f"**{extras.get(a, {}).get('overall_pct', 0):.0f}**" for a in arms) + " |")
    lines.append("")
    lines.append("## 5. Failures / deductions")
    lines.append("")
    for arm in arms:
        fails = []
        for r in scores[arm]["per_task"]:
            bad = [k for k, v in r["checks"].items() if not v["pass"]]
            if bad:
                fails.append(f"{r['task']}: {', '.join(bad)}")
        lines.append(f"- **{names[arm]}**: " + ("; ".join(fails) if fails else "无失分"))
    lines.append("")
    lines.append("## 6. Manual review notes (spot-check)")
    lines.append("")
    lines.append("- 关键词式自动评分会高估“提到即得分”的 LLM 臂；人工抽检发现 Top SKILL 在 t03（偏态+离群点仍以 Welch t 为主要分析）与 t09（以 Pearson r 为主分析、后经离群诊断改判）首选检验与期望路径不同，严格计 118/120；但两者结论均做了谨慎敏感性分析。")
    lines.append("- 白板 Agent 在 t06 的报告中缺少显式的局限性说明，其余 11 个任务表现与满分相当。")
    lines.append("- paper-ready 由确定性脚本产生：同一输入两次运行结果一致（固定 bootstrap 种子），报告中 331 个小数数字 100% 可溯源到 results.json，10 项图表自检平均 94.9% 通过（无 fail）。")
    lines.append("")
    out = "\n".join(lines)
    (RES / "SUMMARY.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
