"""把 reports/report.md 构建为不超过 15 页的中文学术风格 PDF。

本脚本只依赖 ReportLab 和 Markdown 源文，不需要联网。它支持本项目使用的标题、
段落、列表、三线表、代码块、图片和显式分页标记。报告数字来自已提交的正式
实验结果；若重新运行实验，请同步更新 report.md 中的摘要表和分析文字。
"""

from __future__ import annotations

import html
import os
from pathlib import Path
import re
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "report.md"
OUTPUT = ROOT / "Wander_Join_复现报告.pdf"


def register_fonts() -> tuple[str, str]:
    """使用运行时确定的 TrueType 中文字体，避免 CFF 字体与 ReportLab 不兼容。"""
    regular = os.environ.get("DAIMON_CJK_FONT_REGULAR")
    bold = os.environ.get("DAIMON_CJK_FONT_BOLD")
    if not regular or not bold:
        raise RuntimeError("未找到 DAIMON_CJK_FONT_REGULAR/BOLD 中文字体环境变量")
    pdfmetrics.registerFont(TTFont("DaimonCJK", regular))
    pdfmetrics.registerFont(TTFont("DaimonCJK-Bold", bold))
    pdfmetrics.registerFontFamily("DaimonCJK", normal="DaimonCJK",
                                  bold="DaimonCJK-Bold", italic="DaimonCJK",
                                  boldItalic="DaimonCJK-Bold")
    return "DaimonCJK", "DaimonCJK-Bold"


def make_styles(font: str, bold: str) -> dict[str, ParagraphStyle]:
    """定义紧凑但可读的中文版式，以便在 15 页限制内保留技术细节。"""
    base = getSampleStyleSheet()
    # 字体和文字颜色在字典创建后统一赋值，避免与个别样式的显式参数重复。
    common = dict(wordWrap="CJK", splitLongWords=True)
    styles = {
        "title": ParagraphStyle("CNTitle", parent=base["Title"], **common,
                                fontSize=21, leading=31,
                                alignment=TA_CENTER, spaceBefore=2.2*cm, spaceAfter=18),
        "subtitle": ParagraphStyle("CNSubtitle", parent=base["Heading2"], **common,
                                   fontSize=13, leading=21, alignment=TA_CENTER,
                                   textColor=colors.HexColor("#394b64"), spaceAfter=22),
        "h1": ParagraphStyle("CNH1", parent=base["Heading1"], **common,
                             fontSize=14.5, leading=21,
                             textColor=colors.HexColor("#17365d"), spaceBefore=2,
                             spaceAfter=9, keepWithNext=True),
        "h2": ParagraphStyle("CNH2", parent=base["Heading2"], **common,
                             fontSize=11, leading=16,
                             textColor=colors.HexColor("#24476b"), spaceBefore=7,
                             spaceAfter=5, keepWithNext=True),
        "body": ParagraphStyle("CNBody", parent=base["BodyText"], **common,
                               fontSize=9.35, leading=14.2, alignment=TA_JUSTIFY,
                               firstLineIndent=18.7, spaceAfter=5),
        "body_no_indent": ParagraphStyle("CNBodyNoIndent", parent=base["BodyText"], **common,
                                         fontSize=9.35, leading=14.2, alignment=TA_LEFT,
                                         spaceAfter=5),
        "bullet": ParagraphStyle("CNBullet", parent=base["BodyText"], **common,
                                 fontSize=9.2, leading=13.8, leftIndent=16,
                                 firstLineIndent=0, spaceAfter=3),
        "code": ParagraphStyle("CNCode", parent=base["Code"], **common,
                               fontSize=8.1, leading=11.2, leftIndent=8, rightIndent=8,
                               backColor=colors.HexColor("#f4f6f8"), borderPadding=7,
                               spaceBefore=4, spaceAfter=7),
        "table": ParagraphStyle("CNTable", parent=base["BodyText"], **common,
                                fontSize=7.65, leading=10.1, alignment=TA_LEFT),
        "table_head": ParagraphStyle("CNTableHead", parent=base["BodyText"], **common,
                                     fontSize=7.65, leading=10.1,
                                     alignment=TA_LEFT),
        "caption": ParagraphStyle("CNCaption", parent=base["BodyText"], **common,
                                  fontSize=8.3, leading=12, alignment=TA_CENTER,
                                  textColor=colors.HexColor("#555555"), spaceAfter=7),
        "reference": ParagraphStyle("CNReference", parent=base["BodyText"], **common,
                                    fontSize=8.25, leading=12.2, leftIndent=20,
                                    firstLineIndent=-20, spaceAfter=4),
    }
    for name, style in styles.items():
        style.fontName = bold if name in {"title", "h1", "h2", "table_head"} else font
        if name not in {"subtitle", "h1", "h2", "caption"}:
            style.textColor = colors.HexColor("#252a34")
    return styles


def inline_markup(text: str) -> str:
    """转换报告用到的少量 Markdown 行内标记，并转义 XML 特殊字符。"""
    text = html.escape(text.strip())
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r'<font color="#8b2e3b">\1</font>', text)
    text = re.sub(r"\[(\d+)\]", r"<super>[\1]</super>", text)
    return text


def header_footer(canvas, doc) -> None:
    """后续页添加朴素页眉、细分隔线和页码；封面不调用本函数。"""
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(colors.HexColor("#a8b0ba"))
    canvas.setLineWidth(0.45)
    canvas.line(1.65*cm, height-1.03*cm, width-1.65*cm, height-1.03*cm)
    canvas.setFont("DaimonCJK", 7.8)
    canvas.setFillColor(colors.HexColor("#5d6570"))
    canvas.drawString(1.65*cm, height-0.82*cm, "Wander Join 论文复现")
    canvas.drawRightString(width-1.65*cm, 0.78*cm, f"第 {doc.page} 页")
    canvas.restoreState()


def image_flowable(source: Path, caption: str, styles) -> list:
    """按可用宽度等比例插入 PNG，防止图片超出版心或遮挡正文。"""
    from reportlab.lib.utils import ImageReader
    reader = ImageReader(str(source))
    pixel_width, pixel_height = reader.getSize()
    width = 16.7*cm
    # GROUP BY 图较窄，适当缩小以为文字留出空间；其余图保持版心宽。
    if "group_by" in source.name:
        width = 12.7*cm
    elif "scalability" in source.name:
        width = 13.5*cm
    height = width * pixel_height / pixel_width
    return [Image(str(source), width=width, height=height),
            Paragraph(inline_markup(caption), styles["caption"])]


def parse_markdown(text: str, styles: dict[str, ParagraphStyle]) -> list:
    """将本报告的受控 Markdown 子集转换为 ReportLab flowables。"""
    lines = text.splitlines()
    story: list = []
    paragraph_lines: list[str] = []
    in_code = False
    code_lines: list[str] = []
    first_h1 = True

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if not paragraph_lines:
            return
        content = "<br/>".join(inline_markup(line.rstrip()) for line in paragraph_lines)
        # 参考文献使用悬挂缩进；封面元信息和普通段落不做首行缩进。
        raw = " ".join(line.strip() for line in paragraph_lines)
        if re.match(r"^\[\d+\]", raw):
            style = styles["reference"]
        elif raw.startswith("**") or first_h1:
            style = styles["body_no_indent"]
        else:
            style = styles["body"]
        story.append(Paragraph(content, style))
        paragraph_lines = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_paragraph()
            if in_code:
                story.append(Preformatted("\n".join(code_lines), styles["code"]))
                code_lines = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_lines.append(line)
            i += 1
            continue
        if stripped == "<!-- pagebreak -->":
            flush_paragraph()
            story.append(PageBreak())
            first_h1 = False
            i += 1
            continue
        if not stripped:
            flush_paragraph()
            i += 1
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?\s*:?-+", lines[i+1].strip()):
            flush_paragraph()
            rows = []
            header = [cell.strip() for cell in stripped.strip("|").split("|")]
            rows.append(header)
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([cell.strip() for cell in lines[i].strip().strip("|").split("|")])
                i += 1
            column_count = len(header)
            rendered = [[Paragraph(inline_markup(cell), styles["table_head" if row_id == 0 else "table"])
                         for cell in row] for row_id, row in enumerate(rows)]
            # 第一列通常是计划/指标名称，分配更多宽度；数字列均分余量。
            if column_count >= 3:
                first = 3.5*cm if column_count <= 5 else 3.1*cm
                widths = [first] + [(17.0*cm-first)/(column_count-1)]*(column_count-1)
            else:
                widths = [17.0*cm/column_count]*column_count
            table = Table(rendered, colWidths=widths, repeatRows=1, hAlign="CENTER")
            table.setStyle(TableStyle([
                ("LINEABOVE", (0,0), (-1,0), 1.0, colors.HexColor("#222222")),
                ("LINEBELOW", (0,0), (-1,0), 0.6, colors.HexColor("#222222")),
                ("LINEBELOW", (0,-1), (-1,-1), 1.0, colors.HexColor("#222222")),
                ("VALIGN", (0,0), (-1,-1), "TOP"),
                ("TOPPADDING", (0,0), (-1,-1), 3.2),
                ("BOTTOMPADDING", (0,0), (-1,-1), 3.2),
                ("LEFTPADDING", (0,0), (-1,-1), 3),
                ("RIGHTPADDING", (0,0), (-1,-1), 3),
            ]))
            story.extend([table, Spacer(1, 6)])
            continue
        image_match = re.match(r"^!\[(.+?)\]\((.+?)\)$", stripped)
        if image_match:
            flush_paragraph()
            source = (ROOT / image_match.group(2)).resolve()
            story.extend(image_flowable(source, image_match.group(1), styles))
            i += 1
            continue
        if stripped.startswith("# "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[2:]), styles["title"]))
            i += 1
            continue
        if stripped.startswith("## "):
            flush_paragraph()
            heading = stripped[3:]
            style = styles["subtitle"] if first_h1 else styles["h1"]
            story.append(Paragraph(inline_markup(heading), style))
            i += 1
            continue
        if stripped.startswith("### "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[4:]), styles["h2"]))
            i += 1
            continue
        bullet = re.match(r"^[-*]\s+(.+)$", stripped)
        numbered = re.match(r"^(\d+)\.\s+(.+)$", stripped)
        if bullet or numbered:
            flush_paragraph()
            marker = "•" if bullet else numbered.group(1) + "."
            content = bullet.group(1) if bullet else numbered.group(2)
            story.append(Paragraph(inline_markup(content), styles["bullet"], bulletText=marker))
            i += 1
            continue
        paragraph_lines.append(line)
        i += 1
    flush_paragraph()
    return story


def main() -> None:
    font, bold = register_fonts()
    styles = make_styles(font, bold)
    story = parse_markdown(SOURCE.read_text(encoding="utf-8"), styles)
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, rightMargin=1.65*cm, leftMargin=1.65*cm,
        topMargin=1.4*cm, bottomMargin=1.35*cm,
        title="Wander Join：基于随机游走的在线聚合复现",
        author="Wander Join Reproduction Contributors",
        subject="SIGMOD 2016 论文核心算法 Python 复现与实验验证",
    )
    doc.build(story, onFirstPage=lambda canvas, doc: None, onLaterPages=header_footer)
    # 页数是交付约束，构建后立即结构检查；视觉检查使用技能统一 inspect 命令。
    from pypdf import PdfReader
    pages = len(PdfReader(str(OUTPUT)).pages)
    if pages > 15:
        raise RuntimeError(f"报告共 {pages} 页，超过 15 页限制")
    print(f"已生成 {OUTPUT}，共 {pages} 页")


if __name__ == "__main__":
    main()
