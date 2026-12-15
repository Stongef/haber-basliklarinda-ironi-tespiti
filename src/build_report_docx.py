"""Convert docs/teknik_rapor.md into a styled, figure-embedded Word document (docs/teknik_rapor.docx)."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

from src.config import DOCS_DIR

NAVY_HEX = "0F172A"
BLUE_HEX = "1E3A8A"
ALT_ROW_HEX = "F1F5F9"
FORMULA_BG_HEX = "F8FAFC"
BORDER_HEX = "CBD5E1"

NAVY_RGB = RGBColor(15, 23, 42)
BLUE_RGB = RGBColor(30, 58, 138)
TEAL_RGB = RGBColor(14, 165, 233)
TEXT_RGB = RGBColor(30, 41, 59)
MUTED_RGB = RGBColor(100, 116, 139)
WHITE_RGB = RGBColor(255, 255, 255)

FONT_MAIN = "Segoe UI"
FONT_MONO = "Consolas"

_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")
_INLINE_TOKEN_RE = re.compile(
    r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$)"
)


def _latex_to_unicode(expr: str) -> str:
    """Convert LaTeX math expressions in the report to clean readable Unicode math."""
    s = expr.strip()
    replacements = [
        (r"\frac{\exp(v^\top u_t) \cdot m_t}{\sum_{j=1}^{T} \exp(v^\top u_j) \cdot m_j}", "exp(vᵀ uₜ) · mₜ / Σⱼ₌₁ᵀ exp(vᵀ uⱼ) · mⱼ"),
        (r"\frac{\alpha}{r}", "(α / r)"),
        (r"\sum_{t=1}^{T}", "Σₜ₌₁ᵀ"),
        (r"\sum_{j=1}^{T}", "Σⱼ₌₁ᵀ"),
        (r"\qquad", "     "),
        (r"\quad", "   "),
        (r"\text{dropout}", "dropout"),
        (r"\text{lr}", "lr"),
        (r"\text{epoch}", "epoch"),
        (r"\tanh", "tanh"),
        (r"\exp", "exp"),
        (r"\cdot", "·"),
        (r"\times", "×"),
        (r"\in", "∈"),
        (r"\mathbb{R}^{2H}", "ℝ²ᴴ"),
        (r"\Delta W", "ΔW"),
        (r"\alpha_t", "αₜ"),
        (r"\alpha", "α"),
        (r"\dots", "…"),
        (r"v^\top", "vᵀ"),
        (r"10^{-4}", "10⁻⁴"),
        (r"\{0, 1\}", "{0, 1}"),
        (r"x_1", "x₁"),
        (r"x_T", "xₜ"),
        (r"h_t", "hₜ"),
        (r"u_t", "uₜ"),
        (r"m_t", "mₜ"),
        (r"W_0", "W₀"),
        (r"\ ", " "),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s.replace("{", "").replace("}", "")


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top: int = 70, bottom: int = 70, left: int = 95, right: int = 95) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for edge, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color_hex: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_paragraph_bottom_border(paragraph, color_hex: str = BLUE_HEX, sz: str = "10") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/>'
        "</w:pBdr>"
    )
    pPr.append(pBdr)


def _set_paragraph_shading(paragraph, fill_hex: str = FORMULA_BG_HEX) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    pPr.append(shd)


def _add_page_number_field(paragraph) -> None:
    run1 = paragraph.add_run("Sayfa ")
    run1.font.name = FONT_MAIN
    run1.font.size = Pt(8.5)
    run1.font.color.rgb = MUTED_RGB

    fld_begin = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld_sep = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld_end = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    r_num = paragraph.add_run()
    r_num.font.name = FONT_MAIN
    r_num.font.size = Pt(8.5)
    r_num.font.color.rgb = MUTED_RGB
    r_num._r.append(fld_begin)
    r_num._r.append(instr)
    r_num._r.append(fld_sep)
    r_num._r.append(fld_end)


def _append_inline_markdown(
    paragraph,
    text: str,
    base_pt: float = 10.5,
    base_color: RGBColor = TEXT_RGB,
    force_bold: bool = False,
) -> None:
    """Render **bold**, *italic*, `code`, and $math$ cleanly into Word runs."""
    parts = _INLINE_TOKEN_RE.split(text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            inner = part[2:-2]
            _append_inline_markdown(paragraph, inner, base_pt=base_pt, base_color=base_color, force_bold=True)
        elif part.startswith("*") and part.endswith("*"):
            run = paragraph.add_run(part[1:-1])
            run.italic = True
            run.bold = force_bold
            run.font.name = FONT_MAIN
            run.font.size = Pt(base_pt)
            run.font.color.rgb = base_color
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.bold = force_bold
            run.font.name = FONT_MONO
            run.font.size = Pt(max(base_pt - 1.0, 8.0))
            run.font.color.rgb = BLUE_RGB
        elif part.startswith("$") and part.endswith("$"):
            run = paragraph.add_run(_latex_to_unicode(part[1:-1]))
            run.italic = True
            run.bold = force_bold
            run.font.name = "Cambria Math"
            run.font.size = Pt(base_pt)
            run.font.color.rgb = NAVY_RGB
        else:
            run = paragraph.add_run(part)
            run.bold = force_bold
            run.font.name = FONT_MAIN
            run.font.size = Pt(base_pt)
            run.font.color.rgb = base_color


def _add_styled_table(doc: Document, md_lines: list[str]) -> None:
    """Parse a markdown pipe table and add a styled Word table."""
    raw_rows = []
    for line in md_lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        raw_rows.append(cells)

    if len(raw_rows) < 2:
        return
    headers = raw_rows[0]
    body_rows = [r for r in raw_rows[2:] if len(r) == len(headers)]
    n_cols = len(headers)

    table = doc.add_table(rows=1 + len(body_rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    _set_table_borders(table)

    # Compact font for wide 11-column benchmark table
    font_pt = 7.6 if n_cols >= 9 else (9.2 if n_cols >= 5 else 9.5)
    pad_lr = 45 if n_cols >= 9 else 85

    # Header row
    trPr = table.rows[0]._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for c_idx, text in enumerate(headers):
        cell = table.cell(0, c_idx)
        _set_cell_shading(cell, NAVY_HEX)
        _set_cell_margins(cell, top=65, bottom=65, left=pad_lr, right=pad_lr)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
        _append_inline_markdown(p, text, base_pt=font_pt, base_color=WHITE_RGB, force_bold=True)

    # Body rows
    for r_idx, row_vals in enumerate(body_rows, start=1):
        bg = ALT_ROW_HEX if r_idx % 2 == 0 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx, c_idx)
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=55, bottom=55, left=pad_lr, right=pad_lr)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            _append_inline_markdown(p, val, base_pt=font_pt, base_color=TEXT_RGB)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def build_report_docx(
    md_path: Path = DOCS_DIR / "teknik_rapor.md",
    out_path: Path = DOCS_DIR / "teknik_rapor.docx",
) -> Path:
    """Convert docs/teknik_rapor.md to a polished Word (.docx) document."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()

    # A4 page geometry & clean margins
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.different_first_page_header_footer = True

    # Running header & footer (pages 2+)
    hdr_p = section.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hdr_r = hdr_p.add_run("Derin Öğrenme Dönem Projesi — Haber Başlıklarında İroni / Kinaye (Sarcasm) Tespiti")
    hdr_r.font.name = FONT_MAIN
    hdr_r.font.size = Pt(8.5)
    hdr_r.font.color.rgb = MUTED_RGB

    ftr_p = section.footer.paragraphs[0]
    ftr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_page_number_field(ftr_p)

    # Default Normal style
    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT_MAIN
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = TEXT_RGB

    fig_counter = 0
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        stripped = raw.strip()

        # Skip blank lines or markdown horizontal rules
        if not stripped or stripped == "---":
            i += 1
            continue

        # Markdown pipe table block
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            _add_styled_table(doc, tbl_lines)
            continue

        # Display math block $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            expr = _latex_to_unicode(stripped[2:-2])
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(8)
            _set_paragraph_shading(p, FORMULA_BG_HEX)
            r = p.add_run(expr)
            r.font.name = "Cambria Math"
            r.font.size = Pt(11.0)
            r.font.italic = True
            r.font.color.rgb = NAVY_RGB
            i += 1
            continue

        # Image embed ![caption](path)
        img_match = _IMAGE_RE.match(stripped)
        if img_match:
            caption = img_match.group(1).strip()
            rel_img = img_match.group(2).strip()
            img_path = (md_path.parent / rel_img).resolve()
            if img_path.exists():
                fig_counter += 1
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.paragraph_format.keep_with_next = True
                run_img = p_img.add_run()
                width_cm = 16.5
                run_img.add_picture(str(img_path), width=Cm(width_cm))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_before = Pt(0)
                p_cap.paragraph_format.space_after = Pt(8)
                rc = p_cap.add_run(f"Şekil {fig_counter}: {caption}")
                rc.italic = True
                rc.font.name = FONT_MAIN
                rc.font.size = Pt(9.2)
                rc.font.color.rgb = MUTED_RGB
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(8)
            _set_paragraph_bottom_border(p, color_hex=NAVY_HEX, sz="14")
            r = p.add_run(stripped[2:].strip())
            r.bold = True
            r.font.name = FONT_MAIN
            r.font.size = Pt(17.5)
            r.font.color.rgb = NAVY_RGB
            i += 1
            continue

        if stripped.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            _set_paragraph_bottom_border(p, color_hex=BLUE_HEX, sz="6")
            r = p.add_run(stripped[3:].strip())
            r.bold = True
            r.font.name = FONT_MAIN
            r.font.size = Pt(13.5)
            r.font.color.rgb = BLUE_RGB
            i += 1
            continue

        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(stripped[4:].strip())
            r.bold = True
            r.font.name = FONT_MAIN
            r.font.size = Pt(11.5)
            r.font.color.rgb = NAVY_RGB
            i += 1
            continue

        # Indented sub-bullet ("  - ..." or "  1. ...")
        if raw.startswith("  ") and (stripped.startswith("- ") or re.match(r"^\d+\.\s+", stripped)):
            content = stripped[2:].strip() if stripped.startswith("- ") else re.sub(r"^\d+\.\s+", "", stripped)
            prefix = "◦ " if stripped.startswith("- ") else stripped.split(" ", 1)[0] + " "
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(1.25)
            p.paragraph_format.first_line_indent = Cm(-0.40)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(2.5)
            r_pre = p.add_run(prefix)
            r_pre.font.name = FONT_MAIN
            r_pre.font.size = Pt(10.0)
            r_pre.font.color.rgb = BLUE_RGB
            _append_inline_markdown(p, content, base_pt=10.0)
            i += 1
            continue

        # Top-level bullet "- ..."
        if stripped.startswith("- "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.65)
            p.paragraph_format.first_line_indent = Cm(-0.35)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(3)
            r_bul = p.add_run("• ")
            r_bul.bold = True
            r_bul.font.name = FONT_MAIN
            r_bul.font.size = Pt(10.5)
            r_bul.font.color.rgb = TEAL_RGB
            _append_inline_markdown(p, stripped[2:].strip(), base_pt=10.2)
            i += 1
            continue

        # Top-level numbered item "1. ..."
        num_match = re.match(r"^(\d+\.)\s+(.*)$", stripped)
        if num_match:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.65)
            p.paragraph_format.first_line_indent = Cm(-0.45)
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(3.5)
            r_num = p.add_run(num_match.group(1) + " ")
            r_num.bold = True
            r_num.font.name = FONT_MAIN
            r_num.font.size = Pt(10.2)
            r_num.font.color.rgb = BLUE_RGB
            _append_inline_markdown(p, num_match.group(2).strip(), base_pt=10.2)
            i += 1
            continue

        # Blockquote "> ..."
        if stripped.startswith(">"):
            content = stripped[1:].strip()
            if content:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.75)
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.line_spacing = 1.15
                _set_paragraph_shading(p, FORMULA_BG_HEX)
                _append_inline_markdown(p, content, base_pt=10.2)
            i += 1
            continue

        # Code block ```...```
        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            if code_lines:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.60)
                p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.space_after = Pt(5)
                _set_paragraph_shading(p, ALT_ROW_HEX)
                r = p.add_run("\n".join(code_lines))
                r.font.name = FONT_MONO
                r.font.size = Pt(9.2)
                r.font.color.rgb = NAVY_RGB
            continue

        # Regular paragraph (merge consecutive plain lines ending with two spaces as soft breaks)
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.15
        _append_inline_markdown(p, stripped, base_pt=10.3)
        i += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


if __name__ == "__main__":
    saved = build_report_docx()
    print(f"Word report saved successfully to: {saved}")
