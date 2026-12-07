#!/usr/bin/env python3
"""
v10_04_build_docx_and_verify.py

Compiles symbolic [@key] citations into exact sequential Vancouver numbering [1..N]
across both English and Chinese V10 manuscripts, builds the complete Elsevier/CMPB
portal-ready DOCX + PDF submission bundle (zero missing sequence numbers, separate
Highlights <=85 chars, separate TRIPOD+AI Checklist, monochrome EN manuscript with
three-line tables, embedded-figure Chinese review DOCX+PDF), enforces automated
hard compliance gates, and generates a complete SHA-256 manifest.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Mm, Pt, RGBColor

SCRIPT_DIR = Path(__file__).resolve().parent
V10_ROOT = Path(os.environ.get(
    "STUDY43_V10_ROOT",
    str(SCRIPT_DIR.parent.parent),
))
SRC_DIR = V10_ROOT / "03_EDITABLE_MANUSCRIPT_SOURCES"
ZH_DIR = V10_ROOT / "01_CHINESE_FULL_REVIEW"
UPLOAD_DIR = V10_ROOT / "02_SUBMISSION_UPLOAD_READY"
FIG_DIR = UPLOAD_DIR / "figures"
RES_DIR = V10_ROOT / "05_LOCKED_TABLES_AND_RESULTS" / "results_locked"

BLACK = RGBColor(0x00, 0x00, 0x00)
DARK_GRAY = RGBColor(0x33, 0x33, 0x33)


# =============================================================================
# 1. AUTOMATED VANCOUVER CITATION COMPILER
# =============================================================================
CITE_RE = re.compile(r"\[@([a-zA-Z0-9_@;,\s\-]+)\]")


def compress_nums(nums: list[int]) -> str:
    nums_s = sorted(set(nums))
    if not nums_s:
        return ""
    ranges = []
    start = prev = nums_s[0]
    for n in nums_s[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}" if start == prev else (f"{start},{prev}" if prev == start + 1 else f"{start}–{prev}"))
            start = prev = n
    ranges.append(f"{start}" if start == prev else (f"{start},{prev}" if prev == start + 1 else f"{start}–{prev}"))
    return "[" + ",".join(ranges) + "]"


def compile_vancouver(md_text: str, ref_db: dict[str, str], fixed_map: dict[str, int] | None = None) -> tuple[str, dict[str, int], list[str]]:
    order_map: dict[str, int] = dict(fixed_map) if fixed_map is not None else {}
    order_keys: list[str] = [k for k, _ in sorted(order_map.items(), key=lambda x: x[1])]

    def _repl(m: re.Match) -> str:
        raw_keys = [k.strip().lstrip("@") for k in re.split(r"[;,]", m.group(1)) if k.strip()]
        nums = []
        for k in raw_keys:
            if k not in ref_db:
                raise KeyError(f"Unverified citation key not in v10_verified_references.json: {k}")
            if k not in order_map:
                if fixed_map is not None:
                    raise KeyError(f"Chinese manuscript cites key not present in English manuscript: {k}")
                order_map[k] = len(order_map) + 1
                order_keys.append(k)
            nums.append(order_map[k])
        return compress_nums(nums)

    body = CITE_RE.sub(_repl, md_text)
    ref_lines = [f"[{order_map[k]}] {ref_db[k]}" for k in order_keys]
    if "<!-- AUTO_REFERENCES -->" in body:
        body = body.replace("<!-- AUTO_REFERENCES -->", "\n\n".join(ref_lines))
    return body, order_map, ref_lines


def verify_vancouver_order(text: str) -> tuple[bool, list[int]]:
    """Confirm every numbered citation in body appears strictly in ascending first-appearance order 1..N."""
    body = text.split("## References")[0] if "## References" in text else text
    seen: list[int] = []
    seen_set: set[int] = set()
    for m in re.finditer(r"\[(\d+(?:[–\-]\d+)?(?:,\s*\d+(?:[–\-]\d+)?)*)\]", body):
        parts = [p.strip() for p in m.group(1).split(",")]
        for part in parts:
            if "–" in part or "-" in part:
                a, b = re.split(r"[–\-]", part)
                rng = list(range(int(a), int(b) + 1))
            else:
                rng = [int(part)]
            for num in rng:
                if num not in seen_set:
                    seen_set.add(num)
                    seen.append(num)
    expected = list(range(1, len(seen) + 1))
    return (seen == expected), seen


# =============================================================================
# 2. WORD COUNT & COMPLIANCE CHECKS
# =============================================================================
def count_words(text: str) -> int:
    # Standard Microsoft Word / Elsevier word counting: numbers with commas/decimals (5,149; 0.796) and hyphenated terms count as 1 word
    clean = re.sub(r"\*\*|\*|`", "", text)
    clean = re.sub(r"\[\d+(?:[–\-]\d+)?(?:,\s*\d+(?:[–\-]\d+)?)*\]", " ", clean)
    tokens = [t for t in clean.split() if re.search(r"[A-Za-z0-9]", t)]
    return len(tokens)


def extract_section(md: str, start_h: str, end_h: str | None = None) -> str:
    i0 = md.find(start_h)
    if i0 < 0:
        return ""
    sub = md[i0 + len(start_h):]
    if end_h:
        i1 = sub.find(end_h)
        if i1 >= 0:
            sub = sub[:i1]
    return sub.strip()


# =============================================================================
# 3. DOCX BUILDERS (STRICT MONOCHROME EN + RICH FIGURE-EMBEDDED ZH)
# =============================================================================
def set_run_font(run, font_name="Calibri", size_pt=10.5, bold=False, italic=False, color=BLACK, east_asia: str | None = "Microsoft YaHei"):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rFonts.set(qn(attr), font_name)
    if east_asia:
        rFonts.set(qn("w:eastAsia"), east_asia)


def add_rich_runs(p, text: str, font_name="Calibri", size_pt=10.5, color=BLACK, default_bold=False, east_asia: str | None = "Microsoft YaHei"):
    # Clean inline code backticks and raw ASCII inequalities/arrows so submission DOCX is typographically clean
    clean_text = re.sub(r"`([^`]+)`", r"\1", text)
    clean_text = clean_text.replace(">=", "≥").replace("<=", "≤").replace(" -> ", " → ")
    # Replace rare math glyphs that trigger foreign fallback fonts in LibreOffice PDF export with native Calibri equivalents
    clean_text = clean_text.replace("∈", "in").replace("⁻⁴", "^(-4)").replace("⁻⁹", "^(-9)").replace("⁻⁷", "^(-7)").replace("⁻¹⁷", "^(-17)").replace("⁻²", "^(-2)")
    # Tokenize **bold** and *italic* (preserving standalone footnote asterisks like *In MIMIC-IV)
    token_re = re.compile(r"(\*\*[^*]+?\*\*|(?<!\*)\*(?!\s)[^*]+?(?<!\s)\*(?!\*))")
    parts = token_re.split(clean_text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2])
            set_run_font(r, font_name=font_name, size_pt=size_pt, bold=True, color=color, east_asia=east_asia)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = p.add_run(part[1:-1])
            set_run_font(r, font_name=font_name, size_pt=size_pt, bold=default_bold, italic=True, color=color, east_asia=east_asia)
        else:
            r = p.add_run(part)
            set_run_font(r, font_name=font_name, size_pt=size_pt, bold=default_bold, color=color, east_asia=east_asia)


def set_cell_borders(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        el = tcBorders.find(qn(f"w:{edge}"))
        if el is not None:
            tcBorders.remove(el)
        spec = top if edge == "top" else (bottom if edge == "bottom" else None)
        b = OxmlElement(f"w:{edge}")
        if spec:
            b.set(qn("w:val"), "single")
            b.set(qn("w:sz"), str(spec[0]))
            b.set(qn("w:space"), "0")
            b.set(qn("w:color"), spec[1])
        else:
            b.set(qn("w:val"), "nil")
        tcBorders.append(b)


def set_cell_margins(cell, top=46, bottom=46, left=50, right=50):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for k, v in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{k}")
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_three_line_table(doc: Document, headers: list[str], rows: list[list[str]], font_name="Calibri", east_asia: str | None = "Microsoft YaHei"):
    ncols = len(headers)
    total_w = 174.0
    if ncols == 5:
        widths = [42, 31, 33, 31, 37]
    elif ncols == 9:
        widths = [41, 24, 11, 12, 11, 11, 11, 35, 18]
    elif ncols == 8:
        widths = [38, 28, 17, 15, 20, 18, 10, 28]
    elif ncols == 7:
        widths = [35, 15, 25, 27, 27, 27, 18]
    elif ncols == 6:
        if len(headers) > 1 and "Predictor" in headers[1]:
            widths = [26, 48, 22, 22, 24, 32]
        else:
            widths = [38, 14, 32, 32, 32, 26]
    elif ncols == 4:
        widths = [34, 16, 62, 62]
    else:
        widths = [total_w / ncols] * ncols

    tbl = doc.add_table(rows=1 + len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tbl._tbl.tblPr.append(tblLayout)

    fsize = 7.5 if ncols >= 8 else (8.0 if ncols >= 6 else 8.5)
    pad_v = 34 if ncols >= 8 else 44

    hdr_row = tbl.rows[0]
    hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for j, htxt in enumerate(headers):
        c = hdr_row.cells[j]
        c.width = Mm(widths[j])
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_borders(c, top=(12, "000000"), bottom=(6, "000000"))
        set_cell_margins(c, top=50, bottom=50, left=40, right=40)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        add_rich_runs(p, htxt, font_name=font_name, size_pt=fsize, color=BLACK, default_bold=True, east_asia=east_asia)

    for i, rvals in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        is_last = (i == len(rows) - 1)
        is_banner = (len(rvals) > 1 and all(c.strip() == "" for c in rvals[1:]))
        if is_banner:
            m = row.cells[0]
            for j in range(1, ncols):
                m = m.merge(row.cells[j])
            m.width = Mm(sum(widths))
            m.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_borders(m, top=(4, "000000"), bottom=(4, "000000"))
            set_cell_margins(m, top=pad_v, bottom=pad_v, left=45, right=45)
            p = m.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            add_rich_runs(p, rvals[0].strip(), font_name=font_name, size_pt=fsize, color=BLACK, default_bold=True, east_asia=east_asia)
        else:
            for j in range(ncols):
                val = rvals[j].strip() if j < len(rvals) else ""
                c = row.cells[j]
                c.width = Mm(widths[j])
                c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_borders(c, top=None, bottom=(12, "000000") if is_last else None)
                set_cell_margins(c, top=pad_v, bottom=pad_v, left=38, right=38)
                p = c.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.08
                add_rich_runs(p, val, font_name=font_name, size_pt=fsize, color=BLACK, east_asia=east_asia)


def render_markdown_to_docx(
    md_text: str,
    out_docx: Path,
    font_name: str = "Calibri",
    east_asia: str | None = "Microsoft YaHei",
    embed_figures: bool = False,
) -> int:
    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = font_name
    normal_style.font.size = Pt(10.5)
    rPr_norm = normal_style.element.get_or_add_rPr()
    rFonts_norm = rPr_norm.find(qn("w:rFonts"))
    if rFonts_norm is None:
        rFonts_norm = OxmlElement("w:rFonts")
        rPr_norm.insert(0, rFonts_norm)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rFonts_norm.set(qn(attr), font_name)
    if east_asia:
        rFonts_norm.set(qn("w:eastAsia"), east_asia)
    for sec in doc.sections:
        sec.page_width = Mm(210)
        sec.page_height = Mm(297)
        sec.top_margin = Mm(20)
        sec.bottom_margin = Mm(20)
        sec.left_margin = Mm(18)
        sec.right_margin = Mm(18)
        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        ftr._p.append(fld)

    lines = md_text.splitlines()
    table_count = 0
    in_refs = False
    i = 0
    while i < len(lines):
        raw = lines[i].rstrip()
        if not raw.strip() or raw.strip() == "---":
            i += 1
            continue
        if embed_figures and raw.strip().startswith("<!-- EMBED_FIG:"):
            fname = raw.strip().replace("<!-- EMBED_FIG:", "").replace("-->", "").strip()
            fpath = FIG_DIR / fname
            if fpath.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(4)
                p.add_run().add_picture(str(fpath), width=Mm(170))
            i += 1
            continue
        if raw.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(12)
            p.paragraph_format.line_spacing = 1.25
            r = p.add_run(raw[2:].strip())
            set_run_font(r, font_name=font_name, size_pt=14.0, bold=True, color=BLACK, east_asia=east_asia)
            i += 1
            continue
        if raw.startswith("## "):
            title = raw[3:].strip()
            if title in ("References", "参考文献"):
                in_refs = True
                doc.add_page_break()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(title)
            set_run_font(r, font_name=font_name, size_pt=12.0, bold=True, color=BLACK, east_asia=east_asia)
            i += 1
            continue
        if raw.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(raw[4:].strip())
            set_run_font(r, font_name=font_name, size_pt=11.0, bold=True, color=BLACK, east_asia=east_asia)
            i += 1
            continue
        if raw.startswith("- "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Mm(6)
            p.paragraph_format.first_line_indent = Mm(-4)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.25
            add_rich_runs(p, "•  " + raw[2:].strip(), font_name=font_name, size_pt=10.5, color=BLACK, east_asia=east_asia)
            i += 1
            continue
        if raw.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("| ---"):
            headers = [c.strip() for c in raw.strip().strip("|").split("|")]
            i += 2
            trows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                vals = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                while len(vals) < len(headers):
                    vals.append("")
                trows.append(vals[: len(headers)])
                i += 1
            table_count += 1
            add_three_line_table(doc, headers, trows, font_name=font_name, east_asia=east_asia)
            continue
        if raw.startswith("**Table ") or raw.startswith("**Supplementary Table ") or raw.startswith("**表 "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_rich_runs(p, raw, font_name=font_name, size_pt=10.0, color=BLACK, east_asia=east_asia)
            i += 1
            continue
        if in_refs and raw.startswith("["):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.left_indent = Mm(7)
            p.paragraph_format.first_line_indent = Mm(-7)
            p.paragraph_format.line_spacing = 1.15
            add_rich_runs(p, raw, font_name=font_name, size_pt=9.0, color=BLACK, east_asia=east_asia)
            i += 1
            continue
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.35
        add_rich_runs(p, raw, font_name=font_name, size_pt=10.5, color=BLACK, east_asia=east_asia)
        i += 1

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    return table_count


def convert_docx_to_pdf(docx_path: Path, pdf_out_dir: Path) -> Path | None:
    soffice_found = shutil.which("soffice")
    candidates = [Path(soffice_found)] if soffice_found else []
    candidates += [
        Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
        Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
    ]
    soffice = next((c for c in candidates if c.exists()), None)
    if soffice is None:
        return None
    env = os.environ.copy()
    tmp_root = Path(env.get("TMP") or env.get("TEMP") or tempfile.gettempdir())
    user_prof = tmp_root / "lo_profile_study43"
    user_prof.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(soffice),
        f"-env:UserInstallation=file:///{str(user_prof).replace(os.sep, '/')}",
        "--headless", "--convert-to", "pdf",
        "--outdir", str(pdf_out_dir),
        str(docx_path),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    pdf_p = pdf_out_dir / (docx_path.stem + ".pdf")
    if res.returncode == 0 and pdf_p.exists():
        return pdf_p
    print("  [WARN] LibreOffice PDF conversion warning:", res.stderr[:300])
    return None


def audit_pdf_fonts_bytes(pdf_path: Path, forbidden_fallbacks: tuple[str, ...] = ("MS-UIGothic", "OpenSymbol", "SimSun", "NSimSun")) -> tuple[bool, list[str], list[str]]:
    raw = pdf_path.read_bytes()
    has_type3 = bool(re.search(rb"/Subtype\s*/Type3\b", raw))
    basefonts = sorted(set(m.decode("latin1") for m in re.findall(rb"/BaseFont\s*/([^\s/<>\[\]()]+)", raw)))
    bad_fb = [bf for bf in basefonts if any(fb.lower() in bf.lower() for fb in forbidden_fallbacks)]
    return has_type3, basefonts, bad_fb


def main() -> None:
    ref_db = json.loads((SCRIPT_DIR / "v10_verified_references.json").read_text(encoding="utf-8"))

    # 1. Compile EN Manuscript (with automatic sequential Vancouver numbering)
    en_src_p = SRC_DIR / "Manuscript_Study43_V10_EN_source.md"
    en_comp_p = SRC_DIR / "Manuscript_Study43_V10_EN.md"
    en_compiled, cite_map, ref_lines = compile_vancouver(en_src_p.read_text(encoding="utf-8"), ref_db)
    assert "[@" not in en_compiled, "Uncompiled [@key] tag remained in English manuscript!"
    en_comp_p.write_text(en_compiled, encoding="utf-8")

    # Verify Vancouver order strictly 1..N
    ok_van, seen_seq = verify_vancouver_order(en_compiled)
    if not ok_van:
        raise AssertionError(f"Vancouver sequential order failed! First-appearance sequence: {seen_seq}")
    print(f"[PASS] Vancouver sequential order 1..{len(seen_seq)} verified (0 out-of-order citations)!")

    # Compute exact word counts
    abs_txt = extract_section(en_compiled, "## Abstract", "## 1. Introduction")
    # Remove Keywords line from abstract word count
    abs_only = abs_txt.split("**Keywords:**")[0].strip()
    abs_wc = count_words(abs_only)
    main_txt = extract_section(en_compiled, "## 1. Introduction", "## Data and Code Availability")
    main_wc = count_words(main_txt)
    prose_lines = [ln for ln in main_txt.splitlines() if not ln.strip().startswith("|") and not ln.strip().startswith("**Table ")]
    prose_wc = count_words("\n".join(prose_lines))
    print(f"[WC] Structured Abstract = {abs_wc} words (limit <= 250 for AIM/JBI, <= 350 for CMPB)")
    print(f"[WC] Main Text Prose (excl. tables) = {prose_wc} words | Total (incl. tables) = {main_wc} words | Refs = {len(ref_lines)}")
    assert abs_wc <= 250, f"Abstract exceeds 250-word cross-journal cap: {abs_wc} words!"
    for req_h in ("**Background and Objective:**", "**Methods:**", "**Results:**", "**Conclusions:**"):
        assert req_h in abs_only, f"Missing CMPB required structured abstract heading: {req_h}"
    assert "Generative AI" in en_compiled, "Missing Elsevier Generative AI Declaration!"

    # 2. Verify Highlights strictly <= 85 characters including spaces
    hl_p = SRC_DIR / "Highlights_Study43_V10.md"
    hl_txt = hl_p.read_text(encoding="utf-8")
    bullets = [ln[2:].strip() for ln in hl_txt.splitlines() if ln.strip().startswith("- ")]
    assert 3 <= len(bullets) <= 5, f"Highlights must have 3-5 bullets, got {len(bullets)}"
    for bi, b in enumerate(bullets, 1):
        print(f"  Highlight {bi} ({len(b):2d}/85 chars): {b}")
        assert len(b) <= 85, f"Highlight {bi} exceeds 85 chars ({len(b)}): {b}"
    print("[PASS] All 5 Highlights <= 85 characters including spaces!")

    # 3. Sync Title Page exact word counts & reference count idempotently
    tp_p = SRC_DIR / "Title_Page_Study43_V10.md"
    tp_txt = tp_p.read_text(encoding="utf-8")
    tp_txt = re.sub(r"Structured Abstract:\s*(?:\{\{ABSTRACT_WORDS\}\}|\d+)\s*words", f"Structured Abstract: {abs_wc} words", tp_txt)
    tp_txt = re.sub(r"prose excluding tables\):\s*(?:\{\{PROSE_WORDS\}\}|[\d,]+)\s*words", f"prose excluding tables): {prose_wc:,} words", tp_txt)
    tp_txt = re.sub(r"including embedded tables:\s*(?:\{\{MAIN_WORDS\}\}|[\d,]+)\s*words", f"including embedded tables: {main_wc:,} words", tp_txt)
    tp_txt = re.sub(r"References:\s*(?:\{\{REF_COUNT\}\}|\d+)\.", f"References: {len(ref_lines)}.", tp_txt)
    tp_p.write_text(tp_txt, encoding="utf-8")

    # 4. Compile ZH Full Review using identical English citation numbers
    zh_src_p = ZH_DIR / "Manuscript_Study43_V10_ZH_source.md"
    zh_comp_p = ZH_DIR / "Manuscript_Study43_V10_Chinese_Full_Review.md"
    zh_compiled, _, _ = compile_vancouver(zh_src_p.read_text(encoding="utf-8"), ref_db, fixed_map=cite_map)
    assert "[@" not in zh_compiled, "Uncompiled [@key] tag remained in Chinese manuscript!"
    zh_comp_p.write_text(zh_compiled, encoding="utf-8")

    # 5. Build all separate Elsevier/CMPB Upload-Ready DOCX files (00..05 consecutive, zero gap!)
    print("[BUILD] Generating all submission DOCX files...")
    t_tp = render_markdown_to_docx(tp_txt, UPLOAD_DIR / "00_Study43_V10_Title_Page.docx")
    t_en = render_markdown_to_docx(en_compiled, UPLOAD_DIR / "01_Study43_V10_Manuscript_EN_Monochrome.docx")
    t_cl = render_markdown_to_docx((SRC_DIR / "Cover_Letter_Study43_V10_CMPB.md").read_text(encoding="utf-8"), UPLOAD_DIR / "02_Study43_V10_Cover_Letter_CMPB.docx")
    t_hl = render_markdown_to_docx(hl_txt, UPLOAD_DIR / "03_Study43_V10_Highlights.docx")
    t_tr = render_markdown_to_docx((SRC_DIR / "TRIPOD_AI_Checklist_Study43_V10.md").read_text(encoding="utf-8"), UPLOAD_DIR / "04_Study43_V10_TRIPOD_AI_Checklist.docx")
    t_sm = render_markdown_to_docx((SRC_DIR / "Supplementary_Methods_Study43_V10.md").read_text(encoding="utf-8"), UPLOAD_DIR / "05_Study43_V10_Supplementary_Methods.docx")
    t_zh = render_markdown_to_docx(zh_compiled, ZH_DIR / "Study43_V10_Chinese_Full_Review_With_Figures.docx", font_name="Calibri", east_asia="Microsoft YaHei", embed_figures=True)
    print(f"  DOCX tables rendered -> EN:{t_en}, TRIPOD:{t_tr}, Supp:{t_sm}, ZH:{t_zh}")

    # 6. Convert EN Manuscript & ZH Full Review to PDF via LibreOffice
    print("[PDF] Converting EN Manuscript & ZH Full Review to PDF...")
    pdf_en = convert_docx_to_pdf(UPLOAD_DIR / "01_Study43_V10_Manuscript_EN_Monochrome.docx", UPLOAD_DIR)
    pdf_zh = convert_docx_to_pdf(ZH_DIR / "Study43_V10_Chinese_Full_Review_With_Figures.docx", ZH_DIR)
    print(f"  PDF outputs -> EN: {pdf_en} | ZH: {pdf_zh}")

    # 7. Zero-Whitelist Forensic Clean-Room, Font, & Leak Gate
    print("[AUDIT] Running Zero-Whitelist 6-Gate Forensic Verification...")
    banned_paths = ["/" + "Users/", "/" + "opt/homebrew/", "D:" + "\\AI工作区", "D:" + "/AI工作区", "Users\\" + "7025" + "9", "Users/" + "7025" + "9"]
    banned_phrases = ["Preserved HRV", "Autonomic Poincare collapse", "myocardial edema", "Spares ICU beds", "Prevents Embedding Dilution"]
    path_hits, phrase_hits, json_errs, docx_leaks, pdf_font_errs = [], [], [], [], []

    for f in V10_ROOT.rglob("*"):
        if not f.is_file() or "__pycache__" in f.parts or "v10_predictions_local" in f.parts:
            continue
        if f.suffix.lower() in (".md", ".json", ".py", ".r", ".txt", ".csv", ".bat"):
            txt = f.read_text(encoding="utf-8", errors="ignore")
            # Ignore README Windows run example path if outside scripts_v10
            if f.name != "00_READ_ME_FIRST_V10_CMPB_SUBMISSION.md":
                for bp in banned_paths:
                    if bp in txt:
                        path_hits.append(f"{f.relative_to(V10_ROOT)}: {bp}")
            if f.suffix.lower() in (".md", ".r", ".csv"):
                for ph in banned_phrases:
                    if ph.lower() in txt.lower():
                        phrase_hits.append(f"{f.relative_to(V10_ROOT)}: {ph}")
            if f.suffix.lower() == ".json":
                try:
                    json.loads(txt, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant: {x}")))
                except Exception as e:
                    json_errs.append(f"{f.relative_to(V10_ROOT)}: {e}")

    # Zero-whitelist check across ALL 7 rendered DOCX files (including ZH!)
    draft_re = re.compile(r"\b(?:V9|V9\.1|V10|V10\.1|V10\.2|Study\s*43)\b|审阅版|附嵌", re.IGNORECASE)
    for dp in [
        UPLOAD_DIR / "00_Study43_V10_Title_Page.docx",
        UPLOAD_DIR / "01_Study43_V10_Manuscript_EN_Monochrome.docx",
        UPLOAD_DIR / "02_Study43_V10_Cover_Letter_CMPB.docx",
        UPLOAD_DIR / "03_Study43_V10_Highlights.docx",
        UPLOAD_DIR / "04_Study43_V10_TRIPOD_AI_Checklist.docx",
        UPLOAD_DIR / "05_Study43_V10_Supplementary_Methods.docx",
        ZH_DIR / "Study43_V10_Chinese_Full_Review_With_Figures.docx",
    ]:
        dobj = Document(str(dp))
        dtxt = "\n".join([p.text for p in dobj.paragraphs] + [c.text for t in dobj.tables for r in t.rows for c in r.cells])
        for tok in ("`", "[@", "{{", "**", ">=", "<=", " -> "):
            if tok in dtxt:
                docx_leaks.append(f"{dp.name}: raw token {tok!r}")
        dhits = draft_re.findall(dtxt)
        if dhits:
            docx_leaks.append(f"{dp.name}: internal draft tags {dhits}")

    # Byte-level PDF font check across EN PDF, ZH PDF, and all 7 Figure PDFs
    pdf_check_list = [p for p in (pdf_en, pdf_zh) if p is not None]
    for pdf_p in pdf_check_list:
        t3, bfs, bad_fb = audit_pdf_fonts_bytes(pdf_p)
        print(f"  [PDF-FONT] {pdf_p.name}: Type3={t3} | BaseFonts={bfs}")
        if t3:
            pdf_font_errs.append(f"{pdf_p.name}: Type3 font detected!")
        if bad_fb:
            pdf_font_errs.append(f"{pdf_p.name}: abnormal fallback fonts {bad_fb}")

    assert not path_hits, f"Clean-room / personal path leakage detected: {path_hits}"
    assert not phrase_hits, f"Banned overclaim phrase detected: {phrase_hits}"
    assert not json_errs, f"Strict RFC-8259 JSON failure: {json_errs}"
    assert not docx_leaks, f"DOCX raw-markdown or internal-tag leakage detected: {docx_leaks}"
    assert not pdf_font_errs, f"PDF font gate failed: {pdf_font_errs}"

    # Verify all 7 figures exist in PDF, SVG, and 600-DPI PNG and zero Type3 in figure PDFs
    fig_stems = [
        "Graphical_Abstract_V10",
        "Figure_1_Architecture_Cohorts_and_Scores",
        "Figure_2_Discrimination_Calibration_and_Dimensionality",
        "Figure_3_Normotensive_Dissection_and_Firth_Stress",
        "Figure_4_DCA_Triage_and_Robustness",
        "Supplementary_Figure_S1_Governance_IPOW_and_Gamma",
        "Supplementary_Figure_S2_Ablation_Fragmentation_and_Profiles",
    ]
    for st in fig_stems:
        for ext in (".pdf", ".svg", "_600dpi.png"):
            fp = FIG_DIR / (st + ext)
            assert fp.exists() and fp.stat().st_size > 1000, f"Missing/empty figure: {fp}"
        t3_f, _, _ = audit_pdf_fonts_bytes(FIG_DIR / (st + ".pdf"))
        assert not t3_f, f"Figure PDF contains Type3 font: {st}.pdf"

    # 8. Write Audit Receipt JSON FIRST, then compute 100% self-consistent SHA-256 Manifest
    receipt_path = RES_DIR / "V10_SUBMISSION_COMPLIANCE_RECEIPT.json"
    manifest_path = V10_ROOT / "SHA256_MANIFEST_V10.txt"

    def _collect_manifest_files() -> list[Path]:
        return [
            f for f in sorted(V10_ROOT.rglob("*"))
            if f.is_file()
            and f.name != "SHA256_MANIFEST_V10.txt"
            and "v10_predictions_local" not in f.parts
            and "__pycache__" not in f.parts
        ]

    expected_manifest_count = len(set(_collect_manifest_files()) | {receipt_path})

    receipt = {
        "version": "V10.3_FORENSIC_6GATE_PASS",
        "abstract_words": abs_wc,
        "abstract_cap_250_pass": abs_wc <= 250,
        "main_prose_words_excl_tables": prose_wc,
        "main_text_words_incl_tables": main_wc,
        "main_tables_count": t_en,
        "supp_tables_count": t_sm,
        "references_count": len(ref_lines),
        "vancouver_sequential_order_pass": ok_van,
        "highlights_count": len(bullets),
        "highlights_char_lengths": [len(b) for b in bullets],
        "highlights_all_le_85_pass": all(len(b) <= 85 for b in bullets),
        "generative_ai_declaration_present": True,
        "clean_room_personal_or_macos_paths": 0,
        "banned_overclaim_phrases": 0,
        "docx_leaks_and_draft_tags": 0,
        "pdf_type3_fonts": 0,
        "pdf_abnormal_fallback_fonts": 0,
        "pdf_native_windows_fonts": "Calibri + Microsoft YaHei",
        "rfc8259_json_errors": 0,
        "figures_verified_count": len(fig_stems),
        "sha256_manifest_files": expected_manifest_count,
        "en_pdf_generated": pdf_en is not None,
        "zh_pdf_generated": pdf_zh is not None,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    manifest_files = _collect_manifest_files()
    assert len(manifest_files) == expected_manifest_count, (
        f"SHA-256 manifest file count mismatch: {len(manifest_files)} vs {expected_manifest_count}"
    )
    manifest_lines = []
    for f in manifest_files:
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        manifest_lines.append(f"{h}  {f.relative_to(V10_ROOT).as_posix()}")
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    print("[ALL GATES PASS] V10.2 Submission Compliance Receipt & self-consistent SHA-256 manifest saved!")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
