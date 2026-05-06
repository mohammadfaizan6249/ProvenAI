"""Render report deliverables from the polished ProvenAI markdown draft."""

from __future__ import annotations

import argparse
import re
import subprocess
from html import escape as html_escape
from pathlib import Path


def escape_latex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def escape_rtf(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def convert_inline_latex(text: str) -> str:
    text = escape_latex(text)
    text = re.sub(r"`([^`]+)`", r"\\texttt{\1}", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"\*([^*]+)\*", r"\\emph{\1}", text)
    return text


def convert_inline_rtf(text: str) -> str:
    text = escape_rtf(text)
    text = re.sub(r"`([^`]+)`", lambda m: r"{\f1 " + m.group(1) + "}", text)
    text = re.sub(r"\*\*([^*]+)\*\*", lambda m: r"{\b " + m.group(1) + "}", text)
    text = re.sub(r"\*([^*]+)\*", lambda m: r"{\i " + m.group(1) + "}", text)
    return text


def convert_inline_html(text: str) -> str:
    text = html_escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    return text


def convert_inline_pdf(text: str) -> str:
    text = html_escape(text)
    text = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    return text


def parse_blocks(markdown_text: str) -> list[tuple[str, object]]:
    lines = markdown_text.splitlines()
    blocks: list[tuple[str, object]] = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```"):
            fence_lang = stripped[3:].strip()
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i].rstrip("\n"))
                i += 1
            i += 1
            blocks.append(("code", (fence_lang, code_lines)))
            continue
        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].rstrip())
                i += 1
            blocks.append(("table", table_lines))
            continue
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading_match:
            level = len(heading_match.group(1))
            blocks.append(("heading", (level, heading_match.group(2).strip())))
            i += 1
            continue
        if stripped == "---":
            blocks.append(("rule", None))
            i += 1
            continue
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^[-*]\s+", lines[i].strip()):
                items.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                i += 1
            blocks.append(("bullet_list", items))
            continue
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].strip()):
                items.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                i += 1
            blocks.append(("numbered_list", items))
            continue
        paragraph_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt:
                break
            if (
                nxt.startswith("```")
                or nxt.startswith("|")
                or nxt == "---"
                or re.match(r"^(#{1,6})\s+", nxt)
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            paragraph_lines.append(nxt)
            i += 1
        blocks.append(("paragraph", " ".join(paragraph_lines)))
    return blocks


def render_html(markdown_text: str, title: str) -> str:
    blocks = parse_blocks(markdown_text)
    body_parts = []
    for kind, payload in blocks:
        if kind == "heading":
            level, text = payload
            level = min(level + 1, 6)
            body_parts.append(f"<h{level}>{convert_inline_html(text)}</h{level}>")
        elif kind == "paragraph":
            body_parts.append(f"<p>{convert_inline_html(payload)}</p>")
        elif kind == "bullet_list":
            items = "".join(f"<li>{convert_inline_html(item)}</li>" for item in payload)
            body_parts.append(f"<ul>{items}</ul>")
        elif kind == "numbered_list":
            items = "".join(f"<li>{convert_inline_html(item)}</li>" for item in payload)
            body_parts.append(f"<ol>{items}</ol>")
        elif kind == "rule":
            body_parts.append("<hr />")
        elif kind == "code":
            lang, code_lines = payload
            classes = f' class="language-{html_escape(lang)}"' if lang else ""
            code = html_escape("\n".join(code_lines))
            body_parts.append(f"<pre><code{classes}>{code}</code></pre>")
        elif kind == "table":
            rows = [row.strip().strip("|") for row in payload]
            cells = [re.split(r"\s*\|\s*", row) for row in rows]
            if len(cells) >= 2 and all(set(cell) <= {"", "-", ":"} for cell in cells[1]):
                header = cells[0]
                data_rows = cells[2:]
            else:
                header = cells[0]
                data_rows = cells[1:]
            thead = "".join(f"<th>{convert_inline_html(cell.strip())}</th>" for cell in header)
            tbody_rows = []
            for row in data_rows:
                tbody_rows.append(
                    "<tr>" + "".join(f"<td>{convert_inline_html(cell.strip())}</td>" for cell in row) + "</tr>"
                )
            body_parts.append(
                "<table><thead><tr>"
                + thead
                + "</tr></thead><tbody>"
                + "".join(tbody_rows)
                + "</tbody></table>"
            )
    style = """
body { font-family: 'Times New Roman', Georgia, serif; max-width: 900px; margin: 48px auto; line-height: 1.55; color: #111; }
h1, h2, h3, h4 { font-family: 'Times New Roman', Georgia, serif; color: #111; }
h1 { text-align: center; font-size: 28px; margin-bottom: 0.3em; }
h2 { font-size: 22px; margin-top: 1.6em; border-bottom: 1px solid #ccc; padding-bottom: 0.2em; }
h3 { font-size: 17px; margin-top: 1.2em; }
p, li { font-size: 12pt; text-align: justify; }
table { width: 100%; border-collapse: collapse; margin: 1em 0; font-size: 11pt; }
th, td { border: 1px solid #777; padding: 6px 8px; vertical-align: top; }
th { background: #f2f2f2; }
pre { background: #f7f7f7; padding: 12px; overflow-x: auto; border: 1px solid #ddd; }
code { font-family: 'Courier New', monospace; }
hr { border: 0; border-top: 1px solid #bbb; margin: 1.5em 0; }
"""
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html_escape(title)}</title><style>{style}</style></head><body>"
        + "".join(body_parts)
        + "</body></html>"
    )


def render_rtf(markdown_text: str, title: str) -> str:
    blocks = parse_blocks(markdown_text)
    parts = [
        r"{\rtf1\ansi\deff0",
        r"{\fonttbl{\f0 Times New Roman;}{\f1 Courier New;}}",
        r"\paperw12240\paperh15840\margl1440\margr1440\margt1440\margb1440",
        r"\fs24",
    ]
    for kind, payload in blocks:
        if kind == "heading":
            level, text = payload
            size = {1: 34, 2: 30, 3: 26}.get(level, 24)
            align = r"\qc" if level == 1 else r"\ql"
            parts.append(rf"\pard{align}\sa240\b\fs{size} " + convert_inline_rtf(text) + r"\b0\fs24\par")
        elif kind == "paragraph":
            parts.append(r"\pard\qj\sa180 " + convert_inline_rtf(payload) + r"\par")
        elif kind == "bullet_list":
            for item in payload:
                parts.append(r"\pard\fi-360\li720\sa120 " + r"\u8226?\tab " + convert_inline_rtf(item) + r"\par")
        elif kind == "numbered_list":
            for idx, item in enumerate(payload, start=1):
                parts.append(rf"\pard\fi-360\li720\sa120 {idx}.\tab " + convert_inline_rtf(item) + r"\par")
        elif kind == "rule":
            parts.append(r"\pard\sa120\brdrb\brdrs\brdrw10\brsp20\par")
        elif kind == "code":
            _, code_lines = payload
            parts.append(r"\pard\sa120\li360\f1 " + escape_rtf("\n".join(code_lines)).replace("\n", r"\line ") + r"\f0\par")
        elif kind == "table":
            rows = [row.strip().strip("|") for row in payload]
            cells = [re.split(r"\s*\|\s*", row) for row in rows]
            if len(cells) >= 2 and all(set(cell) <= {"", "-", ":"} for cell in cells[1]):
                header = cells[0]
                data_rows = cells[2:]
            else:
                header = cells[0]
                data_rows = cells[1:]
            parts.append(r"\pard\sa120\b " + r"\tab ".join(convert_inline_rtf(cell.strip()) for cell in header) + r"\b0\par")
            for row in data_rows:
                parts.append(r"\pard\sa120 " + r"\tab ".join(convert_inline_rtf(cell.strip()) for cell in row) + r"\par")
    parts.append("}")
    return "".join(parts)


def render_latex(markdown_text: str, title: str, author: str) -> str:
    blocks = parse_blocks(markdown_text)
    parts = [
        r"\documentclass[12pt]{report}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{longtable}",
        r"\usepackage{array}",
        r"\usepackage{hyperref}",
        r"\usepackage{enumitem}",
        r"\usepackage{fancyvrb}",
        r"\setlist{nosep}",
        rf"\title{{{escape_latex(title)}}}",
        rf"\author{{{escape_latex(author)}}}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"\tableofcontents",
        r"\clearpage",
    ]
    first_h1_consumed = False
    for kind, payload in blocks:
        if kind == "heading":
            level, text = payload
            text_latex = convert_inline_latex(text)
            if level == 1 and not first_h1_consumed:
                first_h1_consumed = True
                continue
            if level <= 2:
                parts.append(rf"\chapter*{{{text_latex}}}")
                parts.append(rf"\addcontentsline{{toc}}{{chapter}}{{{text_latex}}}")
            elif level == 3:
                parts.append(rf"\section*{{{text_latex}}}")
                parts.append(rf"\addcontentsline{{toc}}{{section}}{{{text_latex}}}")
            elif level == 4:
                parts.append(rf"\subsection*{{{text_latex}}}")
                parts.append(rf"\addcontentsline{{toc}}{{subsection}}{{{text_latex}}}")
            else:
                parts.append(rf"\paragraph{{{text_latex}}}")
        elif kind == "paragraph":
            parts.append(convert_inline_latex(payload) + "\n")
        elif kind == "bullet_list":
            parts.append(r"\begin{itemize}")
            for item in payload:
                parts.append(r"\item " + convert_inline_latex(item))
            parts.append(r"\end{itemize}")
        elif kind == "numbered_list":
            parts.append(r"\begin{enumerate}")
            for item in payload:
                parts.append(r"\item " + convert_inline_latex(item))
            parts.append(r"\end{enumerate}")
        elif kind == "rule":
            parts.append(r"\noindent\rule{\textwidth}{0.4pt}")
        elif kind == "code":
            _, code_lines = payload
            parts.append(r"\begin{Verbatim}[fontsize=\small]")
            parts.append("\n".join(code_lines))
            parts.append(r"\end{Verbatim}")
        elif kind == "table":
            rows = [row.strip().strip("|") for row in payload]
            cells = [re.split(r"\s*\|\s*", row) for row in rows]
            if len(cells) >= 2 and all(set(cell) <= {"", "-", ":"} for cell in cells[1]):
                header = cells[0]
                data_rows = cells[2:]
            else:
                header = cells[0]
                data_rows = cells[1:]
            cols = len(header)
            spec = "|".join(["p{0.15\\textwidth}"] * cols)
            parts.append(rf"\begin{{longtable}}{{|{spec}|}}")
            parts.append(r"\hline")
            parts.append(" & ".join(convert_inline_latex(cell.strip()) for cell in header) + r" \\ \hline")
            for row in data_rows:
                parts.append(" & ".join(convert_inline_latex(cell.strip()) for cell in row) + r" \\ \hline")
            parts.append(r"\end{longtable}")
    parts.append(r"\end{document}")
    return "\n".join(parts)


def render_pdf(markdown_text: str, pdf_path: Path, title: str, author: str) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        HRFlowable,
        ListFlowable,
        ListItem,
        PageBreak,
        Paragraph,
        Preformatted,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    blocks = parse_blocks(markdown_text)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCenter",
        parent=styles["Title"],
        fontName="Times-Bold",
        fontSize=18,
        leading=22,
        alignment=TA_CENTER,
        spaceAfter=16,
    )
    heading1 = ParagraphStyle(
        "Heading1Custom",
        parent=styles["Heading1"],
        fontName="Times-Bold",
        fontSize=15,
        leading=18,
        spaceBefore=14,
        spaceAfter=8,
    )
    heading2 = ParagraphStyle(
        "Heading2Custom",
        parent=styles["Heading2"],
        fontName="Times-Bold",
        fontSize=13,
        leading=16,
        spaceBefore=10,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "BodyJustify",
        parent=styles["BodyText"],
        fontName="Times-Roman",
        fontSize=11,
        leading=15,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
    )
    code_style = ParagraphStyle(
        "CodeBlock",
        parent=styles["BodyText"],
        fontName="Courier",
        fontSize=8.5,
        leading=10,
        leftIndent=18,
        spaceBefore=6,
        spaceAfter=6,
    )
    story = [Paragraph(html_escape(title), title_style), Paragraph(html_escape(author), body), Spacer(1, 0.15 * inch)]

    for kind, payload in blocks:
        if kind == "heading":
            level, text = payload
            if level == 1:
                story.append(Paragraph(convert_inline_pdf(text), heading1))
            elif level == 2:
                story.append(Paragraph(convert_inline_pdf(text), heading1))
            else:
                story.append(Paragraph(convert_inline_pdf(text), heading2))
        elif kind == "paragraph":
            story.append(Paragraph(convert_inline_pdf(payload), body))
        elif kind == "bullet_list":
            items = [ListItem(Paragraph(convert_inline_pdf(item), body)) for item in payload]
            story.append(ListFlowable(items, bulletType="bullet", leftIndent=18))
            story.append(Spacer(1, 0.05 * inch))
        elif kind == "numbered_list":
            items = [ListItem(Paragraph(convert_inline_pdf(item), body)) for item in payload]
            story.append(ListFlowable(items, bulletType="1", leftIndent=18))
            story.append(Spacer(1, 0.05 * inch))
        elif kind == "rule":
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.grey))
            story.append(Spacer(1, 0.08 * inch))
        elif kind == "code":
            _, code_lines = payload
            story.append(Preformatted("\n".join(code_lines), code_style))
        elif kind == "table":
            rows = [row.strip().strip("|") for row in payload]
            cells = [re.split(r"\s*\|\s*", row) for row in rows]
            if len(cells) >= 2 and all(set(cell) <= {"", "-", ":"} for cell in cells[1]):
                header = cells[0]
                data_rows = cells[2:]
            else:
                header = cells[0]
                data_rows = cells[1:]
            table_data = [[Paragraph(convert_inline_pdf(cell.strip()), body) for cell in header]]
            for row in data_rows:
                table_data.append([Paragraph(convert_inline_pdf(cell.strip()), body) for cell in row])
            col_count = max(len(row) for row in table_data)
            width = 7.0 * inch / max(col_count, 1)
            table = Table(table_data, colWidths=[width] * col_count, repeatRows=1)
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f0f0")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(table)
            story.append(Spacer(1, 0.08 * inch))

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=LETTER,
        leftMargin=0.9 * inch,
        rightMargin=0.9 * inch,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
        title=title,
        author=author,
    )
    doc.build(story)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render report assets from markdown.")
    parser.add_argument("input", type=Path, help="Input markdown report")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--title", default="ProvenAI Final Submission", help="Document title")
    parser.add_argument("--author", default="[Your Name]", help="Document author")
    args = parser.parse_args()

    markdown_text = args.input.read_text(encoding="utf-8")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    html_path = args.output_dir / "PROVENAI_FINAL_SUBMISSION.html"
    rtf_path = args.output_dir / "PROVENAI_FINAL_SUBMISSION.rtf"
    tex_path = args.output_dir / "PROVENAI_THESIS.tex"
    pdf_path = args.output_dir / "PROVENAI_FINAL_SUBMISSION.pdf"

    html_path.write_text(render_html(markdown_text, args.title), encoding="utf-8")
    rtf_path.write_text(render_rtf(markdown_text, args.title), encoding="utf-8")
    tex_path.write_text(render_latex(markdown_text, args.title, args.author), encoding="utf-8")
    render_pdf(markdown_text, pdf_path, args.title, args.author)

    docx_path = args.output_dir / "PROVENAI_WORD_READY.docx"
    subprocess.run(
        [
            "textutil",
            "-convert",
            "docx",
            str(rtf_path),
            "-output",
            str(docx_path),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
