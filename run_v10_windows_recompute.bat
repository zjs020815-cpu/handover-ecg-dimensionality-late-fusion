@echo off
setlocal
REM Study 43 V10 Windows Portable Recompute & Submission Verification Script
REM Zero hardcoded macOS paths; enforces single-threaded 16 GB RAM guardrails.
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
if not defined TMP set TMP=D:\_Cache\tmp
if not defined TEMP set TEMP=D:\_Cache\tmp
set STUDY43_V10_ROOT=%~dp0..
if not defined STUDY43_PYTHON set STUDY43_PYTHON=D:\_Cache\venvs\study43_p1\Scripts\python.exe
if not defined STUDY43_RSCRIPT set STUDY43_RSCRIPT=C:\Program Files\R\R-4.5.1\bin\x64\Rscript.exe

echo [1/5] Running V10 Pure-8PC SSOT Recompute...
"%STUDY43_PYTHON%" -u "%~dp0scripts_v10\v10_01_recompute_pure8pc_ssot.py" || exit /b 1

echo [2/5] Running R sandwich::vcovHC True HC3 Cross-Verification...
"%STUDY43_RSCRIPT%" "%~dp0scripts_v10\v10_01b_verify_hc3_in_R.R" || exit /b 1

echo [3/5] Generating All 7 V10 Publication Figures (PDF + SVG + 600-DPI PNG)...
"%STUDY43_RSCRIPT%" "%~dp0scripts_v10\v10_02_build_all_7_figures_v10.R" || exit /b 1

echo [4/5] Building Color & Grayscale 7-Figure Contact Sheets...
"%STUDY43_PYTHON%" "%~dp0scripts_v10\v10_02b_build_contact_sheets.py" || exit /b 1

echo [5/5] Compiling Vancouver Citations, DOCX/PDF Bundle & Compliance Gates...
"%STUDY43_PYTHON%" "%~dp0scripts_v10\v10_04_build_docx_and_verify.py" || exit /b 1

echo ALL STUDY 43 V10 PIPELINE & COMPLIANCE GATES PASSED!
endlocal
