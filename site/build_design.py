#!/usr/bin/env python3
"""把 DESIGN.md 转成带锚点的 DESIGN.html（仅标准库，零依赖）。

用法：python build_design.py
源文件 DESIGN.md 变更（例如 M0 实测回填）后重跑一次即可。
"""
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "DESIGN.md"
OUT = ROOT / "DESIGN.html"


def slug(text):
    s = text.strip().lower()
    s = re.sub(r"[^\w\u4e00-\u9fff\- ]", "", s, flags=re.UNICODE)
    return s.replace(" ", "-") or "section"


def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def is_sep(line):
    return "-" in line and bool(re.fullmatch(r"\|?[\s:|-]+\|?", line))


def convert(text):
    lines = text.splitlines()
    out, para = [], []

    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            flush()
            i += 1
            continue

        if stripped.startswith("```"):
            flush()
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(html.escape(lines[i]))
                i += 1
            i += 1
            out.append("<pre><code>" + "\n".join(buf) + "</code></pre>")
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            flush()
            lvl = len(m.group(1))
            title = m.group(2).strip()
            anchor = slug(title)
            extra = ""
            mnum = re.match(r"^(\d+)\.\s", title)
            if mnum:
                extra = f'<span id="{mnum.group(1)}"></span>'
            out.append(f'{extra}<h{lvl} id="{anchor}">{inline(title)}</h{lvl}>')
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and is_sep(lines[i + 1].strip()):
            flush()
            head = cells(stripped)
            i += 2
            body = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                body.append(cells(lines[i]))
                i += 1
            out.append("<table><thead><tr>" +
                       "".join(f"<th>{inline(c)}</th>" for c in head) +
                       "</tr></thead><tbody>")
            for row in body:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>")
            out.append("</tbody></table>")
            continue

        if stripped.startswith(">"):
            flush()
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append("<blockquote>" + inline(" ".join(buf)) + "</blockquote>")
            continue

        if re.match(r"^[-*]\s+", stripped):
            flush()
            buf = []
            while i < len(lines) and re.match(r"^[-*]\s+", lines[i].strip()):
                buf.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(b)}</li>" for b in buf) + "</ul>")
            continue

        if re.match(r"^\d+\.\s+", stripped):
            flush()
            buf = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].strip()):
                buf.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                i += 1
            out.append("<ol>" + "".join(f"<li>{inline(b)}</li>" for b in buf) + "</ol>")
            continue

        if re.match(r"^---+$", stripped):
            flush()
            out.append("<hr>")
            i += 1
            continue

        para.append(stripped)
        i += 1

    flush()
    return "\n".join(out)


body = convert(SRC.read_text(encoding="utf-8"))
head = (
    '<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width,initial-scale=1">'
    '<title>DESIGN.md · P2P LLM</title>'
    '<link rel="stylesheet" href="/styles.css">'
    "<style>"
    "body{line-height:1.7}.doc{max-width:980px;margin:0 auto;padding:40px 28px 80px}"
    ".doc h1{font-size:30px;margin-top:36px}"
    ".doc h2{font-size:21px;margin-top:32px;padding-top:20px;border-top:1px solid var(--line2)}"
    ".doc h3{font-size:16px;margin-top:24px}"
    ".doc pre{background:var(--panel2);border:1px solid var(--line);padding:14px;overflow-x:auto;"
    "font-family:var(--mono);font-size:12px;border-radius:3px}"
    ".doc table{font-size:12px;margin:14px 0}"
    ".doc blockquote{border-left:2px solid var(--accent);margin:14px 0;padding:6px 16px;"
    "background:var(--panel);color:#aab6bd}"
    ".doc code{font-family:var(--mono)}.doc hr{border:0;border-top:1px solid var(--line)}"
    "</style></head>"
)
OUT.write_text(
    head + '<body><main class="doc"><p><a href="/">← 返回实验主页</a></p>' +
    body + "</main></body></html>",
    encoding="utf-8",
)
print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
