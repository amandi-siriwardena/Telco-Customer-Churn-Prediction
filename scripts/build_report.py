"""Build report/CM2604_Coursework_Report.docx.

Steps
1. Collect all source code into report/appendix_source_code.md (build_appendix.py).
2. Convert report.md + the appendix to Word with pandoc, using a reference document that sets
   the required formatting: Times New Roman, body text 12 pt, sub-headings 14 pt,
   section headings 16 pt, line spacing 1.15.
3. Put the IIT/RGU cover page (report/cover_page.docx) in front, add page numbers and table
   borders.

Needs pandoc (https://pandoc.org) and:  pip install python-docx docxcompose
Run from anywhere:  python scripts/build_report.py
"""
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from docxcompose.composer import Composer

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
COVER = REPORT_DIR / "cover_page.docx"
OUT = REPORT_DIR / "CM2604_Coursework_Report.docx"
BUILD = ROOT / "report" / "_build"

FONT = "Times New Roman"
LINE_SPACING = 1.15
SIZES = {"body": 12, "heading1": 16, "heading2": 14, "heading3": 12, "code": 9}


def set_font(style, size, bold=None, italic=None, font=FONT):
    style.font.name = font
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), font)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rfonts.attrib.pop(qn(attr), None)


def make_reference_doc(path):
    """Create a pandoc reference.docx with the required fonts, sizes and spacing."""
    data = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                          check=True, capture_output=True).stdout
    path.write_bytes(data)
    doc = Document(path)
    apply_styles(doc, include_normal=True)
    doc.save(path)


def apply_styles(doc, include_normal):
    """Set report fonts, sizes and spacing on the styles pandoc uses.

    include_normal=False is used on the final document so the cover page (which uses the
    Normal, Title and Subtitle styles) keeps its original look.
    """
    styles = {s.name: s for s in doc.styles}

    body_styles = ("Body Text", "First Paragraph", "Compact", "Block Text",
                   "Footnote Text", "Bibliography", "Abstract", "Date", "Author")
    if include_normal:
        body_styles = ("Normal",) + body_styles
    for name in body_styles:
        if name in styles:
            set_font(styles[name], SIZES["body"])
            pf = styles[name].paragraph_format
            pf.line_spacing = LINE_SPACING
            if name in ("Body Text", "First Paragraph", "Normal"):
                pf.space_before = Pt(0)
                pf.space_after = Pt(6)
    for name in ("Caption", "Image Caption", "Table Caption"):
        if name in styles:
            set_font(styles[name], SIZES["body"], italic=True)
            styles[name].paragraph_format.line_spacing = LINE_SPACING
    for name, size in (("Heading 1", SIZES["heading1"]), ("Heading 2", SIZES["heading2"]),
                       ("Heading 3", SIZES["heading3"]), ("TOC Heading", SIZES["heading1"])):
        if name in styles:
            set_font(styles[name], size, bold=True, italic=False)
            pf = styles[name].paragraph_format
            pf.line_spacing = LINE_SPACING
            pf.space_before = Pt(12 if name == "Heading 1" else 10)
            pf.space_after = Pt(6)
    if "Hyperlink" in styles:
        styles["Hyperlink"].font.name = FONT
        rfonts = styles["Hyperlink"].element.get_or_add_rPr().find(qn("w:rFonts"))
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(attr), FONT)
    for name in ("Source Code", "Verbatim Char"):
        if name in styles:
            set_font(styles[name], SIZES["code"], font="Courier New")
    for name in [n for n in styles if n.lower().startswith("toc ") and n != "TOC Heading"]:
        set_font(styles[name], SIZES["body"])


def add_table_borders(doc):
    for table in doc.tables:
        tbl_pr = table._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "4")
            el.set(qn("w:color"), "808080")
            borders.append(el)
        tbl_pr.append(borders)
        for cell in table.rows[0].cells:          # bold header row
            for p in cell.paragraphs:
                for r in p.runs:
                    r.bold = True


def add_page_number_footer(section):
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            fld = OxmlElement("w:fldChar")
            fld.set(qn("w:fldCharType"), tag)
            run._r.append(fld)
        else:
            instr = OxmlElement("w:instrText")
            instr.set(qn("xml:space"), "preserve")
            instr.text = text
            run._r.append(instr)
    run.font.name = FONT
    run.font.size = Pt(SIZES["body"])


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_appendix.py")], check=True)

    ref = BUILD / "reference.docx"
    make_reference_doc(ref)

    body = BUILD / "body.docx"
    subprocess.run(["pandoc", "report.md", "appendix_source_code.md",
                    f"--resource-path=.{':' if sys.platform != 'win32' else ';'}..",
                    "--reference-doc", str(ref), "--toc", "--toc-depth=2",
                    "-M", "toc-title=Table of Contents", "--highlight-style=tango",
                    "-o", str(body)], check=True, cwd=REPORT_DIR)

    body_doc = Document(body)
    add_table_borders(body_doc)
    body_doc.save(body)

    # Cover page: pin its runs to the cover's own font (Calibri) so restyling cannot change it
    cover = Document(COVER)
    for para in cover.paragraphs:
        for run in para.runs:
            if run._r.rPr is None or run._r.rPr.rFonts is None:
                run.font.name = "Calibri"
    cover_last_p = cover.paragraphs[-1]._p

    composer = Composer(cover)
    composer.append(body_doc)
    final = composer.doc
    apply_styles(final, include_normal=False)

    # Section break after the cover page: the cover keeps the logo header,
    # the report body gets an empty header and page numbers in the footer.
    body_sect = final.sections[-1]._sectPr
    cover_sect = deepcopy(body_sect)
    cover_last_p.get_or_add_pPr().append(cover_sect)
    for ref in body_sect.findall(qn("w:headerReference")) + body_sect.findall(qn("w:footerReference")):
        body_sect.remove(ref)
    body_section = final.sections[-1]
    body_section.header.is_linked_to_previous = False   # creates a new, empty header
    add_page_number_footer(body_section)

    # Ask Word to refresh the Table of Contents when the file is opened
    settings = final.settings.element
    upd = OxmlElement("w:updateFields")
    upd.set(qn("w:val"), "true")
    settings.append(upd)
    final.save(OUT)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
