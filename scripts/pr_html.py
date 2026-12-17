#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""paper-ready / pr_html.py

Render a standalone, offline HTML version of the Markdown report.
No external CDN or JavaScript is used; the figure PNG is embedded as base64 so
the file can be shared as a single self-contained document.
"""
from __future__ import annotations

import base64
import html
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _inline(text: str) -> str:
    t = html.escape(text)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    return t


def _split_row(line: str) -> List[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [c.strip() for c in stripped.split("|")]


def _render_list(lines: List[str]) -> str:
    parts: List[str] = []
    stack: List[int] = []
    for line in lines:
        m = re.match(r"^(\s*)- (.*)$", line)
        if not m:
            continue
        indent = len(m.group(1))
        content = _inline(m.group(2))
        while stack and indent < stack[-1]:
            stack.pop()
            parts.append("</li></ul>")
        if not stack or indent > stack[-1]:
            parts.append("<ul>")
            stack.append(indent)
        else:
            parts.append("</li>")
        parts.append(f"<li>{content}")
    while stack:
        stack.pop()
        parts.append("</li></ul>")
    return "".join(parts)


def markdown_to_html(md: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Convert the report Markdown subset to HTML and collect h2 headings for a TOC."""
    lines = md.splitlines()
    out: List[str] = []
    toc: List[Tuple[str, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            code: List[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            out.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:|-]+\|?\s*$", lines[i + 1]) and "-" in lines[i + 1]:
            header = _split_row(line)
            aligns_raw = _split_row(lines[i + 1])
            aligns = []
            for a in aligns_raw:
                if a.startswith(":") and a.endswith(":"):
                    aligns.append("center")
                elif a.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows: List[List[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            parts = ['<div class="table-wrap"><table>', "<thead><tr>"]
            for j, cell in enumerate(header):
                align = aligns[j] if j < len(aligns) else "left"
                parts.append(f'<th style="text-align:{align}">{_inline(cell)}</th>')
            parts.append("</tr></thead><tbody>")
            for row in rows:
                parts.append("<tr>")
                for j, cell in enumerate(row):
                    align = aligns[j] if j < len(aligns) else "left"
                    parts.append(f'<td style="text-align:{align}">{_inline(cell)}</td>')
                parts.append("</tr>")
            parts.append("</tbody></table></div>")
            out.append("".join(parts))
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            if level == 2:
                anchor = f"sec-{len(toc) + 1}"
                toc.append((anchor, text))
                out.append(f'<h2 id="{anchor}">{_inline(text)}</h2>')
            else:
                out.append(f"<h{level}>{_inline(text)}</h{level}>")
            i += 1
            continue

        if stripped.startswith("> "):
            quoted: List[str] = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                quoted.append(lines[i].strip()[2:])
                i += 1
            out.append("<blockquote><p>" + _inline(" ".join(quoted)) + "</p></blockquote>")
            continue

        if re.match(r"^\s*- ", line):
            block: List[str] = []
            while i < len(lines) and re.match(r"^\s*- ", lines[i]):
                block.append(lines[i])
                i += 1
            out.append(_render_list(block))
            continue

        if not stripped:
            i += 1
            continue

        para: List[str] = []
        while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(("#", "|", "```", "> ")) and not re.match(r"^\s*- ", lines[i]):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + _inline(" ".join(para)) + "</p>")
    return "\n".join(out), toc


STYLE = """
:root { color-scheme: light; --ink:#1f2933; --muted:#52606d; --line:#d9e2ec; --accent:#0072B2; --bg:#f5f7fa; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Segoe UI", Arial, sans-serif;
       line-height:1.65; }
.page { max-width: 1040px; margin: 0 auto; padding: 32px 24px 56px; }
header.hero { background:#fff; border:1px solid var(--line); border-radius:12px; padding:22px 26px; margin-bottom:18px; }
header.hero h1 { margin:0 0 8px; font-size:1.7rem; }
header.hero .meta { color:var(--muted); font-size:0.9rem; }
.layout { display:grid; grid-template-columns: 220px minmax(0, 1fr); gap:18px; align-items:start; }
nav.toc { position:sticky; top:16px; background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px 16px; font-size:0.88rem; }
nav.toc strong { display:block; margin-bottom:6px; }
nav.toc a { display:block; color:var(--accent); text-decoration:none; padding:3px 0; }
nav.toc a:hover { text-decoration:underline; }
main { background:#fff; border:1px solid var(--line); border-radius:12px; padding:8px 28px 28px; min-width:0; }
h2 { border-bottom:1px solid var(--line); padding-bottom:6px; margin-top:28px; font-size:1.25rem; }
h3 { margin-top:22px; font-size:1.05rem; }
blockquote { margin:12px 0; padding:8px 14px; border-left:4px solid var(--accent); background:#f0f7fc; color:var(--muted); border-radius:4px; }
code { background:#eef2f7; padding:1px 5px; border-radius:4px; font-family:Consolas, "SFMono-Regular", Menlo, monospace; font-size:0.9em; }
pre { background:#0f172a; color:#e2e8f0; padding:12px 14px; border-radius:8px; overflow-x:auto; }
pre code { background:transparent; color:inherit; padding:0; }
.table-wrap { overflow-x:auto; margin:12px 0; }
table { border-collapse:collapse; width:100%; font-size:0.9rem; }
th, td { border:1px solid var(--line); padding:7px 9px; vertical-align:top; }
th { background:#f0f4f8; }
tbody tr:nth-child(even) { background:#fafcff; }
figure { margin:16px 0; text-align:center; }
figure img { max-width:100%; height:auto; border:1px solid var(--line); border-radius:8px; background:#fff; }
figcaption { color:var(--muted); font-size:0.88rem; margin-top:8px; }
ul { padding-left:22px; }
li { margin:4px 0; }
@media (max-width: 820px) { .layout { grid-template-columns: 1fr; } nav.toc { position:static; } main { padding:8px 16px 22px; } }
@media print { body { background:#fff; } .page { max-width:none; padding:0; } nav.toc { display:none; } .layout { display:block; } main { border:none; padding:0; } }
"""


def render_html(md_text: str, result: Dict[str, Any], outdir: str | Path, *, title: Optional[str] = None,
                command: str = "", data_file: str = "") -> Path:
    """Write report.html next to report.md and return its path."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    meta = result.get("meta", {})
    page_title = title or meta.get("title") or "统计分析报告"
    body, toc = markdown_to_html(md_text)
    # The hero header already shows the title and metadata line; drop the duplicate h1/blockquote.
    body = re.sub(r"^\s*<h1>.*?</h1>\s*", "", body, count=1)
    body = re.sub(r"^\s*<blockquote>.*?</blockquote>\s*", "", body, count=1)
    nav_items = "".join(f'<a href="#{anchor}">{html.escape(text)}</a>' for anchor, text in toc)
    nav = f'<nav class="toc"><strong>目录</strong>{nav_items}</nav>' if toc else ""

    fig_html = ""
    fig = result.get("figure")
    if fig and fig.get("files", {}).get("png"):
        raw_png = Path(fig["files"]["png"])
        candidates = [raw_png, raw_png if raw_png.is_absolute() else outdir / raw_png.name,
                      outdir / "figure1.png"]
        png_path = next((cand for cand in candidates if cand.exists()), None)
        if png_path is not None:
            b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
            caption = html.escape(fig.get("caption", ""))
            fig_html = (f'<figure><img alt="figure1" src="data:image/png;base64,{b64}">'
                        f"<figcaption>{caption}</figcaption></figure>")

    meta_parts = [f"paper-ready v{meta.get('version', '')}"]
    if data_file:
        meta_parts.append(f"输入：{html.escape(Path(data_file).name)}")
    if meta.get("generated_at"):
        meta_parts.append(f"生成时间：{html.escape(str(meta['generated_at']))}")
    meta_line = " · ".join(p for p in meta_parts if p)
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(page_title)}</title>
<style>{STYLE}</style>
</head>
<body>
<div class="page">
<header class="hero">
<h1>{html.escape(page_title)}</h1>
<div class="meta">{meta_line}</div>
</header>
<div class="layout">
{nav}
<main>
{fig_html}
{body}
</main>
</div>
</div>
</body>
</html>
"""
    dest = outdir / "report.html"
    dest.write_text(doc, encoding="utf-8")
    return dest
