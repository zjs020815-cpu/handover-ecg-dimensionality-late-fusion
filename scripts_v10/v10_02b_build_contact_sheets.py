#!/usr/bin/env python3
"""Build 7-figure Color and Grayscale Master Contact Sheets for visual QA."""
from __future__ import annotations

import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

V10_ROOT = Path(os.environ.get(
    "STUDY43_V10_ROOT",
    r"D:\AI工作区\02_项目库\study43\Study43_V10_CMPB_Submission_20261206",
))
FIG_DIR = V10_ROOT / "02_SUBMISSION_UPLOAD_READY" / "figures"
OUT_DIR = V10_ROOT / "04_FIGURES_MASTER_EDITABLE"

FIG_SPECS = [
    ("Graphical_Abstract_V10_600dpi.png", "Graphical Abstract (V10)"),
    ("Figure_1_Architecture_Cohorts_and_Scores_600dpi.png", "Figure 1 (Architecture, Flow, Timing & Scores)"),
    ("Figure_2_Discrimination_Calibration_and_Dimensionality_600dpi.png", "Figure 2 (ROC, Calibration, Contrasts & PCA Sweep)"),
    ("Figure_3_Normotensive_Dissection_and_Firth_Stress_600dpi.png", "Figure 3 (Normotensive Dissection & Firth Stress)"),
    ("Figure_4_DCA_Triage_and_Robustness_600dpi.png", "Figure 4 (DCA, Exact Triage & Robustness)"),
    ("Supplementary_Figure_S1_Governance_IPOW_and_Gamma_600dpi.png", "Supp. Fig S1 (Durations, IPOW, Era & Gamma [0,5])"),
    ("Supplementary_Figure_S2_Ablation_Fragmentation_and_Profiles_600dpi.png", "Supp. Fig S2 (Ablation, Fragmentation & Profiles)"),
]


def build_sheet(grayscale: bool, out_path: Path) -> None:
    cols = 2
    rows = 4
    cell_w, cell_h = 1100, 820
    pad = 24
    hdr_h = 44
    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = rows * (cell_h + hdr_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arialbd.ttf", 24)
    except Exception:
        font = ImageFont.load_default()

    for idx, (fname, title) in enumerate(FIG_SPECS):
        p = FIG_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing figure: {p}")
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + hdr_h + pad)
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h + hdr_h], fill=(255, 255, 255), outline=(148, 163, 184), width=2)
        draw.text((x0 + 14, y0 + 10), title, fill=(15, 23, 42), font=font)

        with Image.open(p) as im:
            im_rgb = im.convert("L").convert("RGB") if grayscale else im.convert("RGB")
            im_rgb.thumbnail((cell_w - 20, cell_h - 20), Image.Resampling.LANCZOS)
            px = x0 + (cell_w - im_rgb.width) // 2
            py = y0 + hdr_h + (cell_h - im_rgb.height) // 2
            canvas.paste(im_rgb, (px, py))

    canvas.save(out_path, optimize=True)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_sheet(False, OUT_DIR / "Master_Contact_Sheet_V10_Color.png")
    build_sheet(True, OUT_DIR / "Master_Contact_Sheet_V10_Grayscale.png")
