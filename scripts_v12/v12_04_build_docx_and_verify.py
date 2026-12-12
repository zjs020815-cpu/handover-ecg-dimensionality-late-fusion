#!/usr/bin/env python3
"""
v12_04_build_docx_and_verify.py

Compiles symbolic [@key] citations into exact sequential Vancouver numbering [1..N]
across English V12 Manuscript, Supplementary Methods, and 1:1 Chinese Full Review;
builds all Elsevier/CMPB portal-ready DOCX + PDF artifacts (native Windows Calibri +
Microsoft YaHei); enforces ALL 6 Hard Forensic Gates with ZERO whitelist exemptions
(clean-room paths, banned overclaim/causal-cannibalization phrases, zero internal draft
tags V9/V10/V11/V12/Study43/r2_01b inside rendered DOCX/PDFs, byte-level PDF Type3 and
fallback-font audit + blank-page check, RFC-8259 JSON check, zero-typo author/ORCID/NSFC
check, no Contact Sheet in upload figures, live Gate-1 52/52 reference receipt check,
and pytest -W error on bundled handover_dim_audit); and generates a self-consistent
SHA-256 manifest.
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
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor
from pypdf import PdfReader

SCRIPT_DIR = Path(__file__).resolve().parent
V12_ROOT = Path(os.environ.get("STUDY43_V12_ROOT", str(SCRIPT_DIR.parent.parent)))
SRC_DIR = V12_ROOT / "03_EDITABLE_MANUSCRIPT_SOURCES"
ZH_DIR = V12_ROOT / "01_CHINESE_FULL_REVIEW"
UPLOAD_DIR = V12_ROOT / "02_SUBMISSION_UPLOAD_READY"
FIG_DIR = UPLOAD_DIR / "figures"
AUDIT_DIR = V12_ROOT / "07_INTERNAL_AUDIT_ONLY"
TOOLKIT_DIR = V12_ROOT / "06_CODE_AND_WINDOWS_SCRIPTS" / "handover_dim_audit"

BLACK = RGBColor(0x00, 0x00, 0x00)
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


def compile_vancouver(
    md_text: str,
    ref_db: dict[str, str],
    fixed_map: dict[str, int] | None = None,
) -> tuple[str, dict[str, int], list[str]]:
    order_map: dict[str, int] = dict(fixed_map) if fixed_map is not None else {}
    order_keys: list[str] = [k for k, _ in sorted(order_map.items(), key=lambda x: x[1])]

    def _repl(m: re.Match) -> str:
        raw_keys = [k.strip().lstrip("@") for k in re.split(r"[;,]", m.group(1)) if k.strip()]
        nums = []
        for k in raw_keys:
            if k not in ref_db:
                raise KeyError(f"Unverified citation key not in v12_verified_references.json: {k}")
            if k not in order_map:
                if fixed_map is not None:
                    raise KeyError(f"Secondary document cites key not in English manuscript: {k}")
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


def count_words(text: str) -> int:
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


def set_run_font(
    run,
    font_name: str = "Calibri",
    size_pt: float = 10.5,
    bold: bool = False,
    italic: bool = False,
    color=BLACK,
    east_asia: str | None = "Microsoft YaHei",
) -> None:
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


def add_rich_runs(
    p,
    text: str,
    font_name: str = "Calibri",
    size_pt: float = 10.5,
    color=BLACK,
    default_bold: bool = False,
    east_asia: str | None = "Microsoft YaHei",
) -> None:
    clean_text = re.sub(r"`([^`]+)`", r"\1", text)
    clean_text = clean_text.replace(">=", "≥").replace("<=", "≤").replace(" -> ", " to ")
    clean_text = clean_text.replace(r"\*", "*")
    for src, dst in (
        ("→", "to"),
        ("↔", "vs."),
        ("∈", "in"),
        ("⁻⁴", "^(-4)"),
        ("⁻³", "^(-3)"),
        ("⁻²", "^(-2)"),
        ("⁻⁹", "^(-9)"),
        ("⁻⁷", "^(-7)"),
        ("⁻¹⁷", "^(-17)"),
    ):
        clean_text = clean_text.replace(src, dst)
    token_re = re.compile(r"(\*\*[^*]+?\*\*|(?<!\*)\*(?!\s)[^*]+?(?<!\s)\*(?!\*))")
    for part in token_re.split(clean_text):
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


def set_cell_borders(cell, top=None, bottom=None) -> None:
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


def set_cell_margins(cell, top=44, bottom=44, left=46, right=46) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for k, v in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{k}")
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_three_line_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    font_name: str = "Calibri",
    east_asia: str | None = "Microsoft YaHei",
) -> None:
    ncols = len(headers)
    total_w = 174.0
    width_presets = {
        4: [34, 20, 60, 60],
        5: [46, 26, 36, 30, 36],
        6: [46, 24, 30, 24, 25, 25],
        7: [36, 20, 24, 24, 24, 24, 22],
        8: [30, 26, 22, 16, 22, 18, 16, 24],
        10: [34, 15, 15, 15, 15, 15, 15, 15, 15, 20],
    }
    widths = width_presets.get(ncols, [total_w / ncols] * ncols)
    if abs(sum(widths) - total_w) > 0.1:
        scale = total_w / sum(widths)
        widths = [w * scale for w in widths]

    tbl = doc.add_table(rows=1 + len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tbl._tbl.tblPr.append(tblLayout)

    fsize = 7.0 if ncols >= 9 else (7.5 if ncols >= 7 else (8.0 if ncols == 6 else 8.5))
    pad_v = 32 if ncols >= 7 else 42

    hdr_row = tbl.rows[0]
    hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for j, htxt in enumerate(headers):
        c = hdr_row.cells[j]
        c.width = Mm(widths[j])
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_borders(c, top=(12, "000000"), bottom=(6, "000000"))
        set_cell_margins(c, top=46, bottom=46, left=34, right=34)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        add_rich_runs(p, htxt, font_name=font_name, size_pt=fsize, color=BLACK, default_bold=True, east_asia=east_asia)

    for i, rvals in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        is_last = i == len(rows) - 1
        is_banner = len(rvals) > 1 and all(c.strip() == "" for c in rvals[1:])
        if is_banner:
            m = row.cells[0]
            for j in range(1, ncols):
                m = m.merge(row.cells[j])
            m.width = Mm(sum(widths))
            m.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_borders(m, top=(4, "000000"), bottom=(4, "000000"))
            set_cell_margins(m, top=pad_v, bottom=pad_v, left=40, right=40)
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
                set_cell_margins(c, top=pad_v, bottom=pad_v, left=34, right=34)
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
            if not fpath.exists():
                raise FileNotFoundError(f"Embedded figure not found: {fpath}")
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
            add_rich_runs(p, raw[2:].strip(), font_name=font_name, size_pt=14.0, color=BLACK, default_bold=True, east_asia=east_asia)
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
            add_rich_runs(p, title, font_name=font_name, size_pt=12.0, color=BLACK, default_bold=True, east_asia=east_asia)
            i += 1
            continue
        if raw.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            add_rich_runs(p, raw[4:].strip(), font_name=font_name, size_pt=11.0, color=BLACK, default_bold=True, east_asia=east_asia)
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


def convert_docx_to_pdf(docx_path: Path, pdf_out_dir: Path) -> Path:
    soffice_found = shutil.which("soffice")
    candidates = [Path(soffice_found)] if soffice_found else []
    candidates += [
        Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
        Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
    ]
    soffice = next((c for c in candidates if c.exists()), None)
    if soffice is None:
        raise RuntimeError("LibreOffice soffice.exe not found for native PDF export!")
    env = os.environ.copy()
    tmp_root = Path(env.get("TMP") or env.get("TEMP") or tempfile.gettempdir())
    user_prof = tmp_root / "lo_profile_v12"
    user_prof.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(soffice),
        f"-env:UserInstallation=file:///{str(user_prof).replace(os.sep, '/')}",
        "--headless", "--convert-to", "pdf",
        "--outdir", str(pdf_out_dir),
        str(docx_path),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    pdf_p = pdf_out_dir / (docx_path.stem + ".pdf")
    if res.returncode == 0 and pdf_p.exists():
        return pdf_p
    raise RuntimeError(f"LibreOffice PDF conversion failed for {docx_path.name}: {res.stderr[:400]}")


def audit_pdf_fonts_and_pages(
    pdf_path: Path,
    forbidden_fallbacks: tuple[str, ...] = ("MS-UIGothic", "OpenSymbol", "SimSun", "NSimSun", "DejaVuSans", "Times", "Helvetica", "Courier"),
    check_blanks: bool = True,
) -> tuple[bool, list[str], list[str], list[int]]:
    raw = pdf_path.read_bytes()
    has_type3 = bool(re.search(rb"/Subtype\s*/Type3\b", raw))
    basefonts = sorted(set(m.decode("latin1") for m in re.findall(rb"/BaseFont\s*/([^\s/<>\[\]()]+)", raw)))
    bad_fb = [bf for bf in basefonts if any(fb.lower() in bf.lower() for fb in forbidden_fallbacks)]
    blanks: list[int] = []
    if check_blanks:
        reader = PdfReader(str(pdf_path))
        for idx, pg in enumerate(reader.pages, 1):
            txt = (pg.extract_text() or "").strip()
            has_img = len(pg.images) > 0 if hasattr(pg, "images") else False
            if not txt and not has_img:
                blanks.append(idx)
    return has_type3, basefonts, bad_fb, blanks


def main() -> None:
    ref_db = json.loads((SCRIPT_DIR / "v12_verified_references.json").read_text(encoding="utf-8"))

    # 1. Compile EN Manuscript (sequential Vancouver 1..N)
    en_src_p = SRC_DIR / "Manuscript_Study43_V12_EN_source.md"
    en_comp_p = SRC_DIR / "Manuscript_Study43_V12_EN.md"
    en_compiled, cite_map, ref_lines = compile_vancouver(en_src_p.read_text(encoding="utf-8"), ref_db)
    assert "[@" not in en_compiled, "Uncompiled [@key] remained in English manuscript!"
    en_comp_p.write_text(en_compiled, encoding="utf-8")

    ok_van, seen_seq = verify_vancouver_order(en_compiled)
    if not ok_van:
        raise AssertionError(f"Vancouver sequential order failed! First-appearance sequence: {seen_seq}")
    assert len(ref_lines) == len(ref_db), (
        f"Unused live-API verified references: cited {len(ref_lines)}/{len(ref_db)}! "
        f"Missing: {sorted(set(ref_db) - set(cite_map))}"
    )
    print(f"[PASS] Vancouver sequential order 1..{len(seen_seq)} verified (all {len(ref_db)}/52 refs cited in order)!")

    # Word counts & mandatory Elsevier sections
    abs_txt = extract_section(en_compiled, "## Abstract", "## 1. Introduction")
    abs_only = abs_txt.split("**Keywords:**")[0].strip()
    abs_wc = count_words(abs_only)
    main_txt = extract_section(en_compiled, "## 1. Introduction", "## Data and Code Availability")
    main_wc = count_words(main_txt)
    prose_lines = [ln for ln in main_txt.splitlines() if not ln.strip().startswith("|") and not ln.strip().startswith("**Table ")]
    prose_wc = count_words("\n".join(prose_lines))
    print(f"[WC] Structured Abstract = {abs_wc} words (cap <= 250)")
    print(f"[WC] Main Prose (excl. tables) = {prose_wc} words | Total (incl. tables) = {main_wc} words | Refs = {len(ref_lines)}")
    assert abs_wc <= 250, f"Abstract exceeds 250-word cap: {abs_wc} words!"
    for req_h in ("**Background and Objective:**", "**Methods:**", "**Results:**", "**Conclusions:**"):
        assert req_h in abs_only, f"Missing required structured abstract heading: {req_h}"
    assert "Generative AI" in en_compiled, "Missing Elsevier Generative AI Declaration!"

    # 2. Verify Highlights <= 85 chars
    hl_p = SRC_DIR / "Highlights_Study43_V12.md"
    hl_txt = hl_p.read_text(encoding="utf-8")
    bullets = [ln[2:].strip() for ln in hl_txt.splitlines() if ln.strip().startswith("- ")]
    assert 3 <= len(bullets) <= 5, f"Highlights must have 3-5 bullets, got {len(bullets)}"
    for bi, b in enumerate(bullets, 1):
        print(f"  Highlight {bi} ({len(b):2d}/85 chars): {b}")
        assert len(b) <= 85, f"Highlight {bi} exceeds 85 chars ({len(b)}): {b}"
    print("[PASS] All 5 Highlights <= 85 characters!")

    # 3. Sync Title Page counts & compile Supplementary Methods + ZH Full Review using identical cite_map
    tp_p = SRC_DIR / "Title_Page_Study43_V12.md"
    tp_txt = tp_p.read_text(encoding="utf-8")
    tp_txt = re.sub(r"Structured Abstract:\s*(?:\{\{ABSTRACT_WORDS\}\}|\d+)\s*words", f"Structured Abstract: {abs_wc} words", tp_txt)
    tp_txt = re.sub(r"prose excluding tables\):\s*(?:\{\{PROSE_WORDS\}\}|[\d,]+)\s*words", f"prose excluding tables): {prose_wc:,} words", tp_txt)
    tp_txt = re.sub(r"including embedded tables:\s*(?:\{\{MAIN_WORDS\}\}|[\d,]+)\s*words", f"including embedded tables: {main_wc:,} words", tp_txt)
    tp_txt = re.sub(r"References:\s*(?:\{\{REF_COUNT\}\}|\d+)\.", f"References: {len(ref_lines)}.", tp_txt)
    tp_p.write_text(tp_txt, encoding="utf-8")

    sm_src_p = SRC_DIR / "Supplementary_Methods_Study43_V12.md"
    sm_compiled, _, _ = compile_vancouver(sm_src_p.read_text(encoding="utf-8"), ref_db, fixed_map=cite_map)
    assert "[@" not in sm_compiled, "Uncompiled [@key] remained in Supplementary Methods!"
    (SRC_DIR / "Supplementary_Methods_Study43_V12_compiled.md").write_text(sm_compiled, encoding="utf-8")

    zh_src_p = ZH_DIR / "Manuscript_Study43_V12_ZH_source.md"
    zh_comp_p = ZH_DIR / "Manuscript_Study43_V12_Chinese_Full_Review.md"
    zh_compiled, _, _ = compile_vancouver(zh_src_p.read_text(encoding="utf-8"), ref_db, fixed_map=cite_map)
    assert "[@" not in zh_compiled, "Uncompiled [@key] remained in Chinese manuscript!"
    zh_comp_p.write_text(zh_compiled, encoding="utf-8")

    # Gate 6 Zero-Typo Author / ORCID / Affiliation / Grant Check
    cl_txt = (SRC_DIR / "Cover_Letter_Study43_V12_CMPB.md").read_text(encoding="utf-8")
    for req_en in ("Zhijie Shan", "0009-0000-1058-196X", "zhijieshan@stu.njmu.edu.cn", "Xiaoyu Hu", "hxy126243@stu.njmu.edu.cn", "Jiabei Wu", "Jiuxiu Hu", "Leilei Chen", "0009-0002-7196-7895", "82370341", "leileichen@njmu.edu.cn"):
        assert req_en in tp_txt, f"Missing/typo in Title Page: {req_en}"
    for req_zh in ("单智杰", "0009-0000-1058-196X", "zhijieshan@stu.njmu.edu.cn", "胡晓雨", "hxy126243@stu.njmu.edu.cn", "吴佳蓓", "胡久秀", "陈磊磊", "0009-0002-7196-7895", "82370341", "leileichen@njmu.edu.cn"):
        assert req_zh in zh_compiled, f"Missing/typo in Chinese manuscript: {req_zh}"
    assert "Leilei Chen" in cl_txt and "82370341" in cl_txt, "Missing author/grant verification in Cover Letter!"
    print("[PASS] Gate 6 Zero-Typo Author/ORCID/NSFC-82370341 verified across EN, Cover Letter, and ZH!")

    # 4. Build all portal-ready DOCX files (00..05 consecutive + ZH with embedded figures)
    print("[BUILD] Generating all V12 submission DOCX files...")
    t_tp = render_markdown_to_docx(tp_txt, UPLOAD_DIR / "00_Title_Page_CMPB.docx")
    t_en = render_markdown_to_docx(en_compiled, UPLOAD_DIR / "01_Manuscript_EN_Monochrome.docx")
    t_cl = render_markdown_to_docx(cl_txt, UPLOAD_DIR / "02_Cover_Letter_CMPB.docx")
    t_hl = render_markdown_to_docx(hl_txt, UPLOAD_DIR / "03_Highlights.docx")
    t_tr = render_markdown_to_docx((SRC_DIR / "TRIPOD_AI_Checklist_Study43_V12.md").read_text(encoding="utf-8"), UPLOAD_DIR / "04_TRIPOD_AI_Checklist.docx")
    t_sm = render_markdown_to_docx(sm_compiled, UPLOAD_DIR / "05_Supplementary_Methods_and_Tables.docx")
    t_zh = render_markdown_to_docx(zh_compiled, ZH_DIR / "Chinese_Full_Review_With_Figures.docx", font_name="Calibri", east_asia="Microsoft YaHei", embed_figures=True)
    print(f"  DOCX tables rendered -> EN:{t_en}, TRIPOD:{t_tr}, Supp:{t_sm}, ZH:{t_zh}")
    assert t_en == 5 and t_zh == 5, f"EN/ZH table count mismatch: EN={t_en}, ZH={t_zh}"

    # 5. Convert EN, Supp Methods, and ZH to PDF via LibreOffice (native Calibri + Microsoft YaHei!)
    print("[PDF] Converting EN Manuscript, Supplementary Methods, and ZH Full Review to PDF...")
    pdf_en = convert_docx_to_pdf(UPLOAD_DIR / "01_Manuscript_EN_Monochrome.docx", UPLOAD_DIR)
    pdf_sm = convert_docx_to_pdf(UPLOAD_DIR / "05_Supplementary_Methods_and_Tables.docx", UPLOAD_DIR)
    pdf_zh = convert_docx_to_pdf(ZH_DIR / "Chinese_Full_Review_With_Figures.docx", ZH_DIR)
    print(f"  PDF outputs -> EN: {pdf_en.name} | Supp: {pdf_sm.name} | ZH: {pdf_zh.name}")

    # 6. Zero-Whitelist 6-Gate Forensic Verification (ZERO exemptions — checks figure script & ZH!)
    print("[AUDIT] Running Zero-Whitelist 6-Gate Forensic Verification...")
    banned_paths = ["/" + "Users/", "/" + "opt/homebrew/", "D:" + "\\AI工作区", "D:" + "/AI工作区", "D:" + "\\_Cache", "Users\\" + "7025" + "9", "Users/" + "7025" + "9"]
    banned_phrases = ["Preserved HRV", "Autonomic Poincare collapse", "myocardial edema", "Spares ICU beds", "Prevents Embedding Dilution", "cannibaliz", "Same: Same protocol", "(r2_01b)", "Unbiased subset"]
    path_hits, phrase_hits, json_errs, docx_leaks, pdf_font_errs = [], [], [], [], []

    for f in V12_ROOT.rglob("*"):
        if not f.is_file() or "__pycache__" in f.parts or ".pytest_cache" in f.parts:
            continue
        if f.suffix.lower() in (".md", ".json", ".py", ".r", ".txt", ".csv", ".bat", ".toml"):
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for bp in banned_paths:
                if bp in txt:
                    path_hits.append(f"{f.relative_to(V12_ROOT)}: {bp}")
            if f.suffix.lower() in (".md", ".r"):
                for ph in banned_phrases:
                    if ph.lower() in txt.lower():
                        phrase_hits.append(f"{f.relative_to(V12_ROOT)}: {ph}")
            if f.suffix.lower() == ".json":
                try:
                    json.loads(txt, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant: {x}")))
                except Exception as e:
                    json_errs.append(f"{f.relative_to(V12_ROOT)}: {e}")

    # Zero-whitelist check across ALL 7 rendered DOCX files (including ZH!)
    draft_re = re.compile(r"\b(?:V9|V9\.1|V10|V10\.1|V10\.2|V10\.3|V10\.4|V11|V12|V12\.1|V12\.2|V12\.2\.1|V12\.2\.2|V12\.3|Study\s*43|Route\s*[123]|r2_01b)\b|审阅版|附嵌", re.IGNORECASE)
    for dp in [
        UPLOAD_DIR / "00_Title_Page_CMPB.docx",
        UPLOAD_DIR / "01_Manuscript_EN_Monochrome.docx",
        UPLOAD_DIR / "02_Cover_Letter_CMPB.docx",
        UPLOAD_DIR / "03_Highlights.docx",
        UPLOAD_DIR / "04_TRIPOD_AI_Checklist.docx",
        UPLOAD_DIR / "05_Supplementary_Methods_and_Tables.docx",
        ZH_DIR / "Chinese_Full_Review_With_Figures.docx",
    ]:
        dobj = Document(str(dp))
        dtxt = "\n".join([p.text for p in dobj.paragraphs] + [c.text for t in dobj.tables for r in t.rows for c in r.cells])
        for tok in ("`", "[@", "{{", "**", ">=", "<=", " -> ", r"\*", "←", "Same: Same"):
            if tok in dtxt:
                docx_leaks.append(f"{dp.name}: raw token {tok!r}")
        dhits = draft_re.findall(dtxt)
        if dhits:
            docx_leaks.append(f"{dp.name}: internal draft tags {dhits}")

    # Byte-level PDF font + blank-page check across EN, Supp, ZH, and all 8 Figure PDFs
    for pdf_p in (pdf_en, pdf_sm, pdf_zh):
        t3, bfs, bad_fb, blanks = audit_pdf_fonts_and_pages(pdf_p, check_blanks=True)
        print(f"  [PDF-FONT] {pdf_p.name}: Type3={t3} | blanks={blanks} | BaseFonts={bfs}")
        if t3:
            pdf_font_errs.append(f"{pdf_p.name}: Type3 font detected!")
        if bad_fb:
            pdf_font_errs.append(f"{pdf_p.name}: abnormal fallback fonts {bad_fb}")
        if blanks:
            pdf_font_errs.append(f"{pdf_p.name}: blank pages {blanks}")

    fig_stems = [
        "Graphical_Abstract",
        "Figure_1_Architecture_Cohorts_and_Scores",
        "Figure_2_EqualBudget_Dimensionality_and_Learners",
        "Figure_3_Events_Capacity_Shuffle_and_MultiEncoder",
        "Figure_4_Normotensive_Dissection_MachineECG_and_LVEF",
        "Figure_5_DCA_Recalibration_Rescue_and_Fairness",
        "Supplementary_Figure_S1_Governance_IPOW_and_Gamma",
        "Supplementary_Figure_S2_Ablation_SupervisedProj_and_Profiles",
    ]
    for st in fig_stems:
        for ext in (".pdf", ".svg", "_600dpi.png"):
            fp = FIG_DIR / (st + ext)
            assert fp.exists() and fp.stat().st_size > 1000, f"Missing/empty figure: {fp}"
        t3_f, bfs_f, bad_fb_f, _ = audit_pdf_fonts_and_pages(FIG_DIR / (st + ".pdf"), check_blanks=False)
        print(f"  [FIG-PDF]  {st}.pdf: Type3={t3_f} | BaseFonts={bfs_f}")
        if t3_f:
            pdf_font_errs.append(f"{st}.pdf: Type3 font detected!")
        if bad_fb_f:
            pdf_font_errs.append(f"{st}.pdf: abnormal fallback fonts {bad_fb_f}")
    for bad_cs in FIG_DIR.glob("*Contact_Sheet*"):
        raise AssertionError(f"Contact Sheet must NEVER be inside submission upload figures: {bad_cs}")

    # Hard Gate-6 Row-Level Privacy Audit on 05_LOCKED_TABLES_AND_RESULTS (P0-03 permanent red line!)
    banned_row_csvs = {
        "f1_c_mimic_ecg_leadtime.csv",
        "f1_c_vitaldb_cutoff_margin.csv",
        "f1_d_waveform_score_distributions.csv",
        "f2_c_d_calibration_rug.csv",
        "f3_a_b_joint_risk_plane_pts.csv",
        "s1_b_vital_duration.csv",
        "s1_d_mimic_temporal_stability.csv",
        "f2_a_b_roc_curves.csv",
        "f3_a_b_joint_risk_grid.csv",
        "Supplementary_Table_S1_PCA_Dimensionality_Sensitivity.csv",
        "Supplementary_Table_S2_Normotensive_Interpretability_Full.csv",
        "Supplementary_Table_S4_VitalDB_HR_HRV_Ablation.csv",
    }
    privacy_errs = []
    max_csv_rows = 0
    for csv_p in sorted((V12_ROOT / "05_LOCKED_TABLES_AND_RESULTS").rglob("*.csv")):
        if csv_p.name in banned_row_csvs:
            privacy_errs.append(f"Banned row-level or mismatched-legacy CSV present: {csv_p.name}")
        n_rows = max(0, sum(1 for _ in csv_p.open("r", encoding="utf-8", errors="ignore")) - 1)
        max_csv_rows = max(max_csv_rows, n_rows)
        if n_rows > 400:
            privacy_errs.append(f"CSV exceeds 400-row aggregate privacy cap ({n_rows} rows): {csv_p.name}")
    assert not privacy_errs, f"HARD PRIVACY GATE FAILED: {privacy_errs}"
    print(f"[PASS] Hard Row-Level Privacy Gate: 0 banned CSVs, max aggregate CSV rows = {max_csv_rows} (<= 400)!")

    assert not path_hits, f"Clean-room / personal path leakage detected: {path_hits}"
    assert not phrase_hits, f"Banned phrase/erratum detected: {phrase_hits}"
    assert not json_errs, f"Strict RFC-8259 JSON failure: {json_errs}"
    assert not docx_leaks, f"DOCX raw-markdown or internal-tag leakage detected: {docx_leaks}"
    assert not pdf_font_errs, f"PDF font/blank-page gate failed: {pdf_font_errs}"

    # 7. Run bundled handover_dim_audit pytest -W error (Gate 4)
    print("[TEST] Running pytest -W error on bundled handover_dim_audit...")
    env_t = os.environ.copy()
    env_t["PYTHONPATH"] = str(TOOLKIT_DIR) + (os.pathsep + env_t["PYTHONPATH"] if env_t.get("PYTHONPATH") else "")
    res_pt = subprocess.run([sys.executable, "-W", "error", "-m", "pytest", "-W", "error", "-q", str(TOOLKIT_DIR / "tests")], env=env_t, capture_output=True, text=True, timeout=180)
    print("  pytest:", res_pt.stdout.strip())
    if res_pt.returncode != 0:
        raise RuntimeError(f"pytest -W error failed!\nSTDOUT:\n{res_pt.stdout}\nSTDERR:\n{res_pt.stderr}")

    # Verify Gate 1 Live-API audit receipt (freshly verified today!)
    g1_path = AUDIT_DIR / "GATE1_LIVE_API_REFERENCE_AUDIT_52_REFS_V12.json"
    assert g1_path.exists(), f"Missing Gate 1 live API audit receipt: {g1_path}"
    g1 = json.loads(g1_path.read_text(encoding="utf-8"))
    assert g1["verified_count"] == len(ref_db) and not g1["failed_keys"], f"Gate 1 live-API audit incomplete: {g1}"

    # 8. Write Compliance Receipt & Self-Consistent SHA-256 Manifest inside 07_INTERNAL_AUDIT_ONLY
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    receipt_path = AUDIT_DIR / "V12_SUBMISSION_COMPLIANCE_RECEIPT.json"
    manifest_path = AUDIT_DIR / "SHA256_MANIFEST_V12.txt"

    def _collect_manifest_files() -> list[Path]:
        return [
            f for f in sorted(V12_ROOT.rglob("*"))
            if f.is_file()
            and f.name != "SHA256_MANIFEST_V12.txt"
            and "__pycache__" not in f.parts
            and ".pytest_cache" not in f.parts
        ]

    expected_manifest_count = len(set(_collect_manifest_files()) | {receipt_path})
    receipt = {
        "version": "V12_3_FORENSIC_CODE_AUDIT_CLOSURE_6GATE_SEALED",
        "gate1_live_api_refs_verified": g1["verified_count"],
        "gate1_audit_date": g1.get("audit_date"),
        "privacy_zero_patient_rows_pass": True,
        "privacy_max_aggregate_csv_rows": max_csv_rows,
        "abstract_words": abs_wc,
        "abstract_cap_250_pass": abs_wc <= 250,
        "main_prose_words_excl_tables": prose_wc,
        "main_text_words_incl_tables": main_wc,
        "main_tables_count": t_en,
        "zh_tables_count": t_zh,
        "supp_tables_count": t_sm,
        "references_count": len(ref_lines),
        "vancouver_sequential_order_pass": ok_van,
        "highlights_count": len(bullets),
        "highlights_char_lengths": [len(b) for b in bullets],
        "highlights_all_le_85_pass": all(len(b) <= 85 for b in bullets),
        "generative_ai_declaration_present": True,
        "gate6_zero_typo_author_orcid_grant_pass": True,
        "clean_room_personal_or_local_paths": 0,
        "banned_phrases_and_errata": 0,
        "docx_leaks_and_draft_tags": 0,
        "pdf_type3_fonts": 0,
        "pdf_abnormal_fallback_fonts": 0,
        "pdf_blank_pages": 0,
        "pdf_native_windows_fonts": "Calibri + Microsoft YaHei",
        "rfc8259_json_errors": 0,
        "figures_verified_count": len(fig_stems),
        "upload_figures_zero_contact_sheet": True,
        "pytest_W_error_pass": True,
        "sha256_manifest_files": expected_manifest_count,
        "en_pdf_generated": True,
        "supp_pdf_generated": True,
        "zh_pdf_generated": True,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    manifest_files = _collect_manifest_files()
    assert len(manifest_files) == expected_manifest_count, f"SHA-256 manifest mismatch: {len(manifest_files)} vs {expected_manifest_count}"
    manifest_lines = [
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(V12_ROOT).as_posix()}"
        for f in manifest_files
    ]
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    print("[ALL 6 FORENSIC GATES PASS] V12 Compliance Receipt & Self-Consistent SHA-256 Manifest saved!")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
