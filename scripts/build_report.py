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
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor, Twips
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
        # add borders, then keep <w:tblPr> children in the order the Word schema requires
        for old in tbl_pr.findall(qn("w:tblBorders")):
            tbl_pr.remove(old)
        tbl_pr.append(borders)
        order = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
                 "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders",
                 "shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription"]
        children = list(tbl_pr)
        children.sort(key=lambda el: order.index(el.tag.split("}")[1])
                      if el.tag.split("}")[1] in order else len(order))
        for el in children:
            tbl_pr.remove(el)
            tbl_pr.append(el)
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


TOC_LEVELS = {"Heading 1": 1, "Heading 2": 2}
TEXT_WIDTH_TWIPS = 9026          # A4 width minus 1-inch margins


def collect_headings(doc):
    """(level, text, bookmark name) for every Heading 1/2 paragraph."""
    out = []
    for p in doc.paragraphs:
        level = TOC_LEVELS.get(p.style.name)
        if level and p.text.strip():
            bm = p._p.find(qn("w:bookmarkStart"))
            out.append((level, p.text.strip(), bm.get(qn("w:name")) if bm is not None else None))
    return out


def _run(parent, text=None, fld=None, instr=None, tab=False):
    r = OxmlElement("w:r")
    if fld:
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), fld)
        r.append(el)
    elif instr:
        el = OxmlElement("w:instrText")
        el.set(qn("xml:space"), "preserve")
        el.text = instr
        r.append(el)
    elif tab:
        r.append(OxmlElement("w:tab"))
    else:
        el = OxmlElement("w:t")
        el.set(qn("xml:space"), "preserve")
        el.text = text
        r.append(el)
    parent.append(r)
    return r


def _para(style_id):
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    ps = OxmlElement("w:pStyle")
    ps.set(qn("w:val"), style_id)
    ppr.append(ps)
    p.append(ppr)
    return p


def setup_toc_styles(doc):
    """Bold top-level entries, indented sub-entries, dotted leader to right-aligned page numbers."""
    styles = doc.styles
    for name in ("TOC Heading", "toc 1", "toc 2"):
        try:
            styles[name]
        except KeyError:
            styles.add_style(name, 1).base_style = styles["Normal"]
    for name, indent in (("toc 1", 0), ("toc 2", 360)):
        st = styles[name]
        set_font(st, SIZES["body"], bold=(name == "toc 1"))
        pf = st.paragraph_format
        pf.line_spacing = LINE_SPACING
        pf.space_after = Pt(3)
        ppr = st.element.get_or_add_pPr()
        for old in ppr.findall(qn("w:tabs")) + ppr.findall(qn("w:ind")):
            ppr.remove(old)
        pf.tab_stops.add_tab_stop(Twips(TEXT_WIDTH_TWIPS), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        pf.left_indent = Twips(indent)
        pf.first_line_indent = Twips(0)


def insert_toc(doc, headings, pages):
    """Insert a filled-in Table of Contents (a real Word TOC field, so it can still be
    updated with right-click > Update Field) before the first paragraph of the body."""
    setup_toc_styles(doc)
    styles = doc.styles
    first = doc.paragraphs[0]._p
    title = _para(styles["TOC Heading"].style_id)
    _run(title, "Table of Contents")
    first.addprevious(title)

    for i, (level, text, bookmark) in enumerate(headings):
        p = _para(styles[f"toc {level}"].style_id)
        if i == 0:
            _run(p, fld="begin")
            _run(p, instr=' TOC \\o "1-2" \\h \\z \\u ')
            _run(p, fld="separate")
        target = p
        if bookmark:
            target = OxmlElement("w:hyperlink")
            target.set(qn("w:anchor"), bookmark)
            target.set(qn("w:history"), "1")
            p.append(target)
        _run(target, text)
        _run(target, tab=True)
        _run(target, str(pages[i]) if pages and pages[i] else "")
        if i == len(headings) - 1:
            _run(p, fld="end")
        first.addprevious(p)

    brk = OxmlElement("w:p")
    r = OxmlElement("w:r")
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "page")
    r.append(br)
    brk.append(r)
    first.addprevious(brk)


def find_pages(docx_path, headings):
    """Render the document to PDF with LibreOffice and look up the page of every heading.
    Returns None when LibreOffice or pdftotext is not installed (Word then fills the numbers
    when the field is updated)."""
    import re
    import shutil
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice or not shutil.which("pdftotext"):
        return None
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(BUILD),
                    str(docx_path)], check=True, capture_output=True)
    pdf = BUILD / (docx_path.stem + ".pdf")
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True,
                          capture_output=True, text=True).stdout
    norm = lambda t: re.sub(r"\s+", " ", t).strip().lower()
    pages = [norm(pg) for pg in text.split("\f")]
    # the report body starts on the page with the repository link, after the TOC pages
    current = next(i for i, pg in enumerate(pages) if "github repository:" in pg)
    result = []
    for _, title, _ in headings:
        key = norm(title)[:40]
        for i in range(current, len(pages)):
            if key in pages[i]:
                result.append(i + 1)
                current = i
                break
        else:
            result.append(None)
    return result


RESTYLED = {"Body Text", "First Paragraph", "Compact", "Heading 1", "Heading 2", "Heading 3",
            "Caption", "Image Caption", "Table Caption", "Hyperlink", "TOC Heading"}


def isolate_cover_styles(cover):
    """Give cover paragraphs private copies of any style the report restyles (e.g. Body Text),
    so the cover page keeps exactly the look it was designed with."""
    styles_el = cover.styles.element
    renamed = {}
    for para in cover.paragraphs:
        style = para.style
        if style is None or style.name not in RESTYLED:
            continue
        if style.style_id not in renamed:
            new = deepcopy(style.element)
            new_id = "Cover" + style.style_id
            new.set(qn("w:styleId"), new_id)
            new.find(qn("w:name")).set(qn("w:val"), "Cover " + style.name)
            styles_el.append(new)
            renamed[style.style_id] = new_id
        para._p.get_or_add_pPr().get_or_add_pStyle().set(qn("w:val"), renamed[style.style_id])


def build(pages):
    body = BUILD / "body.docx"
    subprocess.run(["pandoc", "report.md", "appendix_source_code.md",
                    f"--resource-path=.{':' if sys.platform != 'win32' else ';'}..",
                    "--reference-doc", str(BUILD / "reference.docx"),
                    "--highlight-style=tango", "-o", str(body)], check=True, cwd=REPORT_DIR)

    body_doc = Document(body)
    add_table_borders(body_doc)
    headings = collect_headings(body_doc)
    insert_toc(body_doc, headings, pages)
    body_doc.save(body)

    # Cover page: pin its runs to the cover's own font (Calibri) so restyling cannot change it
    cover = Document(COVER)
    for para in cover.paragraphs:
        for run in para.runs:
            if run._r.rPr is None or run._r.rPr.rFonts is None:
                run.font.name = "Calibri"
    isolate_cover_styles(cover)
    cover_last_p = cover.paragraphs[-1]._p

    composer = Composer(cover)
    composer.append(body_doc)
    final = composer.doc
    apply_styles(final, include_normal=False)
    setup_toc_styles(final)

    # Section break after the cover page: the cover keeps the logo header,
    # the report body gets an empty header and page numbers in the footer.
    body_sect = final.sections[-1]._sectPr
    cover_sect = deepcopy(body_sect)
    cover_last_p.get_or_add_pPr().append(cover_sect)
    for ref in body_sect.findall(qn("w:headerReference")) + body_sect.findall(qn("w:footerReference")):
        body_sect.remove(ref)
    for border in body_sect.findall(qn("w:pgBorders")):
        body_sect.remove(border)
    body_section = final.sections[-1]
    body_section.page_width, body_section.page_height = Mm(210), Mm(297)     # A4
    for side in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(body_section, side, Inches(1))
    body_section.header_distance = body_section.footer_distance = Inches(0.5)
    body_section.header.is_linked_to_previous = False   # creates a new, empty header
    add_page_number_footer(body_section)
    final.save(OUT)
    return headings


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_appendix.py")], check=True)
    make_reference_doc(BUILD / "reference.docx")

    # Pass 1 builds the layout, pass 2 writes the page numbers into the Table of Contents
    headings = build(pages=None)
    pages = find_pages(OUT, headings)
    if pages:
        build(pages=pages)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
