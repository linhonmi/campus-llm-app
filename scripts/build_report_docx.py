"""把 docs/实验报告.md 转为排版后的 Word 文档 docs/实验报告.docx。

使用 python-docx(随环境自带), 支持: 标题、段落内 **加粗** 与 `等宽`、列表、
表格、代码块、图片(相对 docs/ 解析)、页脚页码。建议用带 python-docx 的 Python 运行。
"""
import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = os.path.join(ROOT, "docs", "实验报告.md")
OUT = os.path.join(ROOT, "docs", "实验报告.docx")


def set_style_font(style, name_cn="宋体", name_en="Times New Roman", size=None, bold=None, color=None):
    style.font.name = name_en
    style.font.bold = bold
    if size:
        style.font.size = Pt(size)
    if color:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name_cn)
    rfonts.set(qn("w:ascii"), name_en)
    rfonts.set(qn("w:hAnsi"), name_en)


def add_runs(paragraph, text, size=None, color=None):
    """处理 **加粗** 与 `等宽` 内联标记。"""
    parts = re.split(r"(\*\*.+?\*\*|`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            run.font.size = Pt((size or 10.5) - 1)
        else:
            run = paragraph.add_run(part)
        if size and not (part.startswith("`") and part.endswith("`")):
            run.font.size = Pt(size)
        if color:
            run.font.color.rgb = color


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def add_table(doc, rows):
    header = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    body = []
    for line in rows[2:]:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < len(header):
            cells += [""] * (len(header) - len(cells))
        body.append(cells[:len(header)])
    table = doc.add_table(rows=1 + len(body), cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for j, text in enumerate(header):
        cell = table.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
        shade(cell, "E8EEF7")
    for i, row in enumerate(body, 1):
        for j, text in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            add_runs(p, text, size=8.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def main():
    with open(MD, encoding="utf-8") as f:
        lines = f.read().splitlines()
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.0)
    normal = doc.styles["Normal"]
    set_style_font(normal, "宋体", "Times New Roman", size=10.5)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(4)
    for name, size in [("Title", 22), ("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)]:
        st = doc.styles[name]
        set_style_font(st, "微软雅黑", "Arial", size=size, bold=True, color=RGBColor(0x1F, 0x3A, 0x5F))
        st.paragraph_format.space_before = Pt(10 if name != "Title" else 0)
        st.paragraph_format.space_after = Pt(6)
    for name in ("List Bullet", "List Number"):
        set_style_font(doc.styles[name], "宋体", "Times New Roman", size=10.5)

    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = footer.add_run("校园社群大模型推荐与内容审核平台 · 实验报告    ")
    r.font.size = Pt(8)
    r.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
    add_page_number(footer)

    i = 0
    n = len(lines)
    first_title = True
    while i < n:
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.strip() == "---":
            i += 1
            continue
        if line.startswith("```"):
            i += 1
            code = []
            while i < n and not lines[i].startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            for cl in code:
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.left_indent = Cm(0.5)
                run = p.add_run(cl if cl else " ")
                run.font.name = "Consolas"
                run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
                run.font.size = Pt(8.5)
                run.font.color.rgb = RGBColor(0x22, 0x33, 0x44)
                pPr = p._p.get_or_add_pPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), "F3F5F8")
                pPr.append(shd)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue
        m = re.match(r"^!\[(.*?)\]\((.+?)\)\s*$", line)
        if m:
            alt, rel = m.group(1), m.group(2)
            path = os.path.normpath(os.path.join(os.path.dirname(MD), rel))
            if os.path.exists(path):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(path, width=Cm(15.5))
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cr = cap.add_run("图：" + alt)
                cr.font.size = Pt(9)
                cr.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < n and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            if len(rows) >= 2:
                add_table(doc, rows)
            continue
        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            if level == 1 and first_title:
                p = doc.add_paragraph(style="Title")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_runs(p, text)
                first_title = False
            elif level == 2 and i <= 2:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run(text)
                run.bold = True
                run.font.size = Pt(15)
                run.font.name = "微软雅黑"
                run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
                run.font.color.rgb = RGBColor(0x33, 0x44, 0x55)
                p.paragraph_format.space_after = Pt(10)
            else:
                doc.add_heading(text, level=min(level - 1, 3) if level > 1 else 1)
            i += 1
            continue
        m = re.match(r"^-\s+(.*)$", line)
        if m:
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, m.group(1))
            i += 1
            continue
        m = re.match(r"^\d+\.\s+(.*)$", line)
        if m:
            p = doc.add_paragraph(style="List Number")
            add_runs(p, m.group(1))
            i += 1
            continue
        # 普通段落: 允许连续非空行合并为一个段落(例如多行公式/说明)
        para_lines = [line.strip()]
        i += 1
        while i < n and lines[i].strip() and not re.match(r"^(#{1,3}\s|\||```|!\[|-\s|\d+\.\s|---$)", lines[i].strip()):
            para_lines.append(lines[i].strip())
            i += 1
        text = "".join(para_lines) if len(para_lines) > 1 else para_lines[0]
        p = doc.add_paragraph()
        if text.startswith("成员：") or text.startswith("日期：") or text.startswith("源码仓库：") or text.startswith("独立完成："):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(p, text)
    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
