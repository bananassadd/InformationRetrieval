"""Builds phase2_report.docx, the editable version of phase2_report.pdf.   Usage: python make_word_report.py

It walks the content list of make_phase2_report.py, so text and numbers are the same in both files.
"""
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, Table

from make_phase2_report import E as CONTENT

FONT, WINE, INK = "Calibri", RGBColor(0x8C, 0x2D, 0x4A), RGBColor(0x26, 0x1B, 0x20)
WIDTH = 17.2          # text width in cm
ALT = {"chart_ltr_queries.png": "nDCG@10 of fusion and learned ranking for each of the 20 queries",
       "chart_ltr_features.png": "Average contribution of each of the 21 features"}

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.9)
sec.top_margin = sec.bottom_margin = Cm(2)
doc.core_properties.title, doc.core_properties.author = "Phase 2 - Does learning to rank help?", ""


def style(name, size, before, after, bold=False, color=INK, keep=False):
    s = doc.styles[name]
    s.font.name, s.font.size, s.font.bold, s.font.italic, s.font.color.rgb = FONT, Pt(size), bold, False, color
    fonts = s.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn("w:" + a), None)
    f = s.paragraph_format
    f.space_before, f.space_after, f.keep_with_next = Pt(before), Pt(after), keep


style("Normal", 11, 0, 6)
style("Title", 22, 0, 6, True, WINE)
for line in doc.styles["Title"].element.pPr.findall(qn("w:pBdr")):       # the default blue rule under the title
    doc.styles["Title"].element.pPr.remove(line)
style("Heading 1", 16, 16, 6, True, WINE, True)
style("Heading 2", 13, 12, 4, True, INK, True)
style("Caption", 9.5, 8, 4, True, INK, True)
style("List Bullet", 11, 0, 4)


def add(parent, tag, **attrs):
    el = OxmlElement(tag)
    for k, v in attrs.items():
        el.set(qn("w:" + k), str(v))
    parent.append(el)
    return el


def runs(p, frags, size=None):
    for f in frags:
        if getattr(f, "lineBreak", False):
            p.add_run().add_break()
        text = f.text.replace(" > ", " \u2192 ")      # the PDF font has no arrow
        if not text:
            continue
        r = p.add_run(text)
        name = f.fontName.lower()
        r.bold = ("bold" in name) or None
        r.italic = ("oblique" in name or "italic" in name) or None
        if "courier" in name:
            r.font.name, r.font.size = "Consolas", Pt((size or 11) - 1)
        elif size:
            r.font.size = Pt(size)


def lines(frags):
    out = [[]]
    for f in frags:
        out.append([]) if getattr(f, "lineBreak", False) else out[-1].append(f)
    return [x for x in out if x]


def paragraph(x):
    name, text = x.style.name, "".join(f.text for f in x.frags)
    if text.startswith("- "):
        for part in lines(x.frags):
            part[0].text = part[0].text.lstrip("- ")
            runs(doc.add_paragraph(style="List Bullet"), part)
        return
    caption = text.startswith(("Table ", "Figure ")) and name in ("SM", "T1")
    word = {"H1": "Title", "H2": "Heading 1", "H3": "Heading 2"}.get(name, "Caption" if caption else "Normal")
    p = doc.add_paragraph(style=word)
    if name == "KEEP":
        p.paragraph_format.keep_with_next = True
    runs(p, x.frags, 9.5 if name == "SM" and not caption else None)


def table(x):
    rows, widths = x._cellvalues, [w / cm for w in x._argW]
    widths = [w * WIDTH / sum(widths) for w in widths] if sum(widths) > 14 else widths
    t = doc.add_table(rows=len(rows), cols=len(widths))
    t.style, t.alignment, t.autofit = "Table Grid", WD_TABLE_ALIGNMENT.LEFT, False
    borders = add(t._tbl.tblPr, "w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        add(borders, "w:" + side, val="single", sz=4, space=0, color="CCAAB5")
    for c, w in enumerate(widths):
        t.columns[c].width = Cm(w)
    for r, row in enumerate(rows):
        props = t.rows[r]._tr.get_or_add_trPr()
        add(props, "w:cantSplit")
        if r == 0:
            add(props, "w:tblHeader")
        for c, value in enumerate(row):
            cell, look = t.cell(r, c), x._cellStyles[r][c]
            cell.width = Cm(widths[c])
            fill = "8C2D4A" if r == 0 else "FCEEF2" if r % 2 == 0 else None
            if fill:
                add(cell._tc.get_or_add_tcPr(), "w:shd", val="clear", color="auto", fill=fill)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = len(rows) <= 12 and r < len(rows) - 1
            if look.alignment == "CENTER":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if isinstance(value, Paragraph):
                runs(p, value.frags, 9)
            else:
                run = p.add_run(str(value).replace(" > ", " \u2192 "))
                run.font.size, run.bold = Pt(9), r == 0 or "Bold" in look.fontname
                if r == 0:
                    run.font.color.rgb = RGBColor(255, 255, 255)
    gap = doc.add_paragraph()
    gap.paragraph_format.space_after = Pt(0)
    gap.paragraph_format.line_spacing = Pt(8)


for item in CONTENT:
    if isinstance(item, Paragraph):
        paragraph(item)
    elif isinstance(item, Table):
        table(item)
    elif isinstance(item, Image):
        p = doc.add_paragraph()
        shape = p.add_run().add_picture(item.filename, width=Cm(min(item.drawWidth / cm, 15)))
        shape._inline.docPr.set("descr", ALT[item.filename])

foot = sec.footer.paragraphs[0]
foot.alignment = WD_ALIGN_PARAGRAPH.RIGHT
for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
    r = foot.add_run()
    if kind:
        add(r._r, "w:fldChar", fldCharType=kind)
    else:
        add(r._r, "w:instrText").text = text
doc.save("phase2_report.docx")
print("phase2_report.docx written")
