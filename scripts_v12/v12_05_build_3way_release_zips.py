#!/usr/bin/env python3
"""
v12_05_build_3way_release_zips.py
Gate 6 Strictly Isolated 3-Way ZIP Packaging & Readback Verification for Study43 V12 (CMPB):
  1. Single-Journal Pure Upload ZIP (ONLY CMPB upload files + HD figures [zero Contact Sheet] + locked aggregate tables + code; ZERO CN manuscript, ZERO internal audit logs)
  2. Mentor / External Expert Clean Review ZIP (EN + 1:1 CN manuscript DOCXs/PDFs + HD figures + locked aggregate tables + code; ZERO cover letter, ZERO internal audit logs)
  3. Author Full Internal Archive ZIP (Complete V12 workspace + internal audit logs + GitHub release staging; NOT for external distribution)
Generates paired .sha256 sidecars and asserts zero cross-leakage on readback.
"""
from __future__ import annotations

import hashlib
import os
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
V12_ROOT = Path(os.environ.get("STUDY43_V12_ROOT", str(SCRIPT_DIR.parent.parent)))
ZIP_DIR = V12_ROOT.parent / "V12_3_FINAL_RELEASE_ZIPS_20261212"
ZIP_DIR.mkdir(parents=True, exist_ok=True)

BANNED_ROW_CSVS = {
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


def verify_zip_zero_patient_rows(zip_path: Path) -> int:
    max_rows = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            bn = Path(info.filename).name
            assert bn not in BANNED_ROW_CSVS, f"PRIVACY VIOLATION: banned CSV {bn} inside {zip_path.name}!"
            if bn.lower().endswith(".csv"):
                n_rows = max(0, len(zf.read(info.filename).decode("utf-8", errors="ignore").splitlines()) - 1)
                max_rows = max(max_rows, n_rows)
                assert n_rows <= 400, f"PRIVACY VIOLATION: CSV {info.filename} has {n_rows} > 400 rows in {zip_path.name}!"
    return max_rows


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_tree(zf: zipfile.ZipFile, src_dir: Path, arc_prefix: str, exclude_names: set[str] | None = None) -> int:
    n = 0
    ex = exclude_names or set()
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part in ("__pycache__", ".pytest_cache") for part in p.parts):
            continue
        if p.name in ex or "Contact_Sheet" in p.name:
            continue
        rel = p.relative_to(src_dir).as_posix()
        zf.write(p, f"{arc_prefix}/{rel}")
        n += 1
    return n


def build_zip_and_sidecar(zip_path: Path, build_fn) -> tuple[list[str], str]:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        build_fn(zf)
    digest = sha256_file(zip_path)
    (zip_path.parent / (zip_path.name + ".sha256")).write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt member {bad} in {zip_path.name}!"
        names = zf.namelist()
    return names, digest


def main() -> None:
    # 1. Single-Journal Pure Upload ZIP (CMPB ONLY)
    z1_path = ZIP_DIR / "01_CMPB_Pure_Submission_Upload_V12_3_20261212.zip"

    def _b1(zf: zipfile.ZipFile) -> None:
        add_tree(zf, V12_ROOT / "02_SUBMISSION_UPLOAD_READY", "CMPB_Upload_Ready")
        add_tree(zf, V12_ROOT / "05_LOCKED_TABLES_AND_RESULTS", "Source_Data_Locked_Aggregates", exclude_names=BANNED_ROW_CSVS)
        add_tree(zf, V12_ROOT / "06_CODE_AND_WINDOWS_SCRIPTS" / "handover_dim_audit", "Software_Toolkit_handover_dim_audit")
        add_tree(zf, V12_ROOT / "06_CODE_AND_WINDOWS_SCRIPTS" / "scripts_v12", "Reproducibility_Scripts")

    n1, h1 = build_zip_and_sidecar(z1_path, _b1)
    assert not any("Chinese" in x or "01_CHINESE" in x or "INTERNAL_AUDIT" in x or "Contact_Sheet" in x for x in n1), "Leakage in ZIP 1!"
    m1 = verify_zip_zero_patient_rows(z1_path)
    print(f"[ZIP 1 PASS] {z1_path.name}: {len(n1)} files | max_csv_rows={m1} | {z1_path.stat().st_size/1e6:.2f} MB | SHA256={h1[:16]}...")

    # 2. Mentor / External Expert Clean Review ZIP (EN + 1:1 CN + Figures + Data + Code; ZERO Cover Letter, ZERO Internal Logs)
    z2_path = ZIP_DIR / "02_Mentor_External_Clean_Review_V12_3_20261212.zip"

    def _b2(zf: zipfile.ZipFile) -> None:
        add_tree(
            zf,
            V12_ROOT / "02_SUBMISSION_UPLOAD_READY",
            "01_English_Manuscript_and_Figures",
            exclude_names={"02_Cover_Letter_CMPB.docx"},
        )
        add_tree(zf, V12_ROOT / "01_CHINESE_FULL_REVIEW", "02_Chinese_1to1_Full_Review")
        add_tree(zf, V12_ROOT / "05_LOCKED_TABLES_AND_RESULTS", "03_Locked_Aggregate_Tables", exclude_names=BANNED_ROW_CSVS)
        add_tree(zf, V12_ROOT / "06_CODE_AND_WINDOWS_SCRIPTS", "04_Code_and_handover_dim_audit")

    n2, h2 = build_zip_and_sidecar(z2_path, _b2)
    assert not any("Cover_Letter" in x or "INTERNAL_AUDIT" in x or "Contact_Sheet" in x for x in n2), "Leakage in ZIP 2!"
    assert any("Chinese_Full_Review_With_Figures.pdf" in x for x in n2), "Missing CN PDF in ZIP 2!"
    assert any("01_Manuscript_EN_Monochrome.pdf" in x for x in n2), "Missing EN PDF in ZIP 2!"
    m2 = verify_zip_zero_patient_rows(z2_path)
    print(f"[ZIP 2 PASS] {z2_path.name}: {len(n2)} files | max_csv_rows={m2} | {z2_path.stat().st_size/1e6:.2f} MB | SHA256={h2[:16]}...")

    # 3. Author Full Internal Archive ZIP (Everything including audit logs, editable sources, SVG masters)
    z3_path = ZIP_DIR / "03_Author_Full_Internal_Archive_V12_3_20261212.zip"

    def _b3(zf: zipfile.ZipFile) -> None:
        add_tree(zf, V12_ROOT, "Study43_V12_3_CMPB_Submission_20261212")

    n3, h3 = build_zip_and_sidecar(z3_path, _b3)
    assert any("V12_SUBMISSION_COMPLIANCE_RECEIPT.json" in x for x in n3), "Missing receipt in ZIP 3!"
    assert any("SHA256_MANIFEST_V12.txt" in x for x in n3), "Missing manifest in ZIP 3!"
    m3 = verify_zip_zero_patient_rows(z3_path)
    print(f"[ZIP 3 PASS] {z3_path.name}: {len(n3)} files | max_csv_rows={m3} | {z3_path.stat().st_size/1e6:.2f} MB | SHA256={h3[:16]}...")
    print("[ALL 3 ISOLATED V12.3 ZIPS VERIFIED, PRIVACY-AUDITED & SEALED!]")


if __name__ == "__main__":
    main()
