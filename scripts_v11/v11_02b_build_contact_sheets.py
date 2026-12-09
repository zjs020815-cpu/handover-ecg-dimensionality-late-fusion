#!/usr/bin/env python3
"""Build a visual review contact sheet of all 8 V11 figures strictly inside
04_FIGURES_MASTER_EDITABLE/ (NEVER inside 02_SUBMISSION_UPLOAD_READY/figures/).
Portable relative paths only."""
from __future__ import annotations

import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    root = Path(os.environ.get("STUDY43_V11_ROOT", Path(__file__).resolve().parents[2]))
    fig_dir = root / "04_FIGURES_MASTER_EDITABLE"
    stems = [
        ("Graphical Abstract", "Graphical_Abstract_V11_600dpi.png"),
        ("Figure 1", "Figure_1_Architecture_Cohorts_and_Scores_600dpi.png"),
        ("Figure 2", "Figure_2_EqualBudget_Dimensionality_and_Learners_600dpi.png"),
        ("Figure 3", "Figure_3_Events_Capacity_Shuffle_and_MultiEncoder_600dpi.png"),
        ("Figure 4", "Figure_4_Normotensive_Dissection_MachineECG_and_LVEF_600dpi.png"),
        ("Figure 5", "Figure_5_DCA_Recalibration_Rescue_and_Fairness_600dpi.png"),
        ("Supplementary Figure S1", "Supplementary_Figure_S1_Governance_IPOW_and_Gamma_600dpi.png"),
        ("Supplementary Figure S2", "Supplementary_Figure_S2_Ablation_SupervisedProj_and_Profiles_600dpi.png"),
    ]
    cell_w, cell_h = 1280, 960
    pad = 40
    header_h = 64
    cols, rows = 2, 4
    canvas = Image.new("RGB", (cols * cell_w + (cols + 1) * pad, rows * (cell_h + header_h) + (rows + 1) * pad), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("calibri.ttf", 36)
    except Exception:
        font = ImageFont.load_default()

    for idx, (title, fname) in enumerate(stems):
        fpath = fig_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing figure PNG: {fpath}")
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + header_h + pad)
        draw.text((x0 + 6, y0 + 8), title, fill=(15, 23, 42), font=font)
        with Image.open(fpath) as im:
            im = im.convert("RGB")
            im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
            ox = x0 + (cell_w - im.width) // 2
            oy = y0 + header_h + (cell_h - im.height) // 2
            canvas.paste(im, (ox, oy))
            draw.rectangle([x0, y0 + header_h, x0 + cell_w, y0 + header_h + cell_h], outline=(203, 213, 225), width=2)

    out_path = fig_dir / "Contact_Sheet_V11_Figures.png"
    canvas.save(out_path, format="PNG", optimize=True)
    # Guard: ensure no contact sheet exists in submission upload figures folder
    pub_cs = root / "02_SUBMISSION_UPLOAD_READY" / "figures" / "Contact_Sheet_V11_Figures.png"
    if pub_cs.exists():
        pub_cs.unlink()
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
