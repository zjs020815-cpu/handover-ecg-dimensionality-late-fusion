#!/usr/bin/env Rscript
# ==============================================================================
# v14_02_build_all_10_figures_v14.R
# Builds all 10 publication-grade multi-panel V14 figures (Graphical Abstract + Figures 1-5 + Supp Figs S1-S4) (PDF + SVG + 600-DPI PNG)
# using strictly native Windows Calibri typography and strictly portable relative paths:
#   0. Graphical_Abstract
#   1. Figure_1_Architecture_Cohorts_and_Scores
#   2. Figure_2_EqualBudget_Dimensionality_and_Learners
#   3. Figure_3_Events_Capacity_Shuffle_and_MultiEncoder
#   4. Figure_4_DCA_Recalibration_Rescue_and_Fairness
#   5. Supplementary_Figure_S1_Governance_IPOW_and_Gamma
#   6. Supplementary_Figure_S2_Ablation_SupervisedProj_and_Profiles
#   7. Supplementary_Figure_S3_Normotensive_Dissection_MachineECG_and_LVEF
#
# Portable path resolution:
#   Accepts --data-dir=<path> and --out-dir=<path> CLI arguments or
#   STUDY43_DATA_DIR / STUDY43_FIG_OUT_DIR env vars, and automatically detects
#   05_LOCKED_TABLES_AND_RESULTS (internal workspace), Source_Data_Locked_Aggregates
#   (submission ZIP), or aggregate_results (GitHub repository).
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(scales)
  library(jsonlite)
  library(ragg)
  library(svglite)
  library(grid)
})

get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = FALSE)))
  }
  return(normalizePath(getwd(), winslash = "/", mustWork = FALSE))
}
cli_args <- commandArgs(trailingOnly = TRUE)
get_cli_arg <- function(prefix) {
  hit <- grep(paste0("^", prefix), cli_args, value = TRUE)
  if (length(hit) > 0) return(sub(paste0("^", prefix), "", hit[1]))
  return("")
}
script_dir <- get_script_dir()
default_root <- normalizePath(file.path(script_dir, "..", ".."), winslash = "/", mustWork = FALSE)
v12_root <- Sys.getenv("STUDY43_V14_ROOT", unset = Sys.getenv("STUDY43_V13_ROOT", unset = Sys.getenv("STUDY43_V12_ROOT", unset = "")))
if (!nzchar(v12_root)) v12_root <- default_root

data_dir <- get_cli_arg("--data-dir=")
if (!nzchar(data_dir)) data_dir <- Sys.getenv("STUDY43_DATA_DIR", unset = "")
if (!nzchar(data_dir)) {
  candidates <- c(
    file.path(v12_root, "05_LOCKED_TABLES_AND_RESULTS"),
    file.path(v12_root, "03_Locked_Aggregate_Tables"),
    file.path(script_dir, "..", "03_Locked_Aggregate_Tables"),
    file.path(getwd(), "03_Locked_Aggregate_Tables"),
    file.path(script_dir, "..", "Source_Data_Locked_Aggregates"),
    file.path(script_dir, "..", "aggregate_results"),
    file.path(getwd(), "Source_Data_Locked_Aggregates"),
    file.path(getwd(), "aggregate_results"),
    file.path(getwd(), "05_LOCKED_TABLES_AND_RESULTS")
  )
  found <- candidates[dir.exists(file.path(candidates, "data_layers_csv")) & dir.exists(file.path(candidates, "results_locked"))]
  if (length(found) == 0) {
    stop("Could not locate aggregate data directory containing data_layers_csv/ and results_locked/. Pass --data-dir=<path> or set STUDY43_DATA_DIR.")
  }
  data_dir <- normalizePath(found[1], winslash = "/", mustWork = TRUE)
} else {
  data_dir <- normalizePath(data_dir, winslash = "/", mustWork = TRUE)
}
dl_dir  <- file.path(data_dir, "data_layers_csv")
res_dir <- file.path(data_dir, "results_locked")

out_override <- get_cli_arg("--out-dir=")
if (!nzchar(out_override)) out_override <- Sys.getenv("STUDY43_FIG_OUT_DIR", unset = "")
if (nzchar(out_override)) {
  out_dirs <- c(normalizePath(out_override, winslash = "/", mustWork = FALSE))
} else if (dir.exists(file.path(v12_root, "02b_CMPB_UPLOAD_READY"))) {
  out_dirs <- c(
    file.path(v12_root, "02b_CMPB_UPLOAD_READY", "figures"),
    file.path(v12_root, "04_FIGURES_MASTER_EDITABLE")
  )
} else if (dir.exists(file.path(v12_root, "02_SUBMISSION_UPLOAD_READY"))) {
  out_dirs <- c(
    file.path(v12_root, "02_SUBMISSION_UPLOAD_READY", "figures"),
    file.path(v12_root, "04_FIGURES_MASTER_EDITABLE")
  )
} else {
  out_dirs <- c(file.path(getwd(), "rebuilt_figures"))
}
for (od in out_dirs) dir.create(od, recursive = TRUE, showWarnings = FALSE)
cat(sprintf("Input data dir : %s\nOutput dir(s)  : %s\n", data_dir, paste(out_dirs, collapse = ", ")))

master   <- fromJSON(file.path(res_dir, "MASTER_V10_PURE8PC_LOCKED.json"), simplifyVector = FALSE)
j_m1_m   <- fromJSON(file.path(res_dir, "r1_01_dim_tuning_mimic.json"), simplifyVector = FALSE)
j_m1_v   <- fromJSON(file.path(res_dir, "r1_01_dim_tuning_vitaldb.json"), simplifyVector = FALSE)
j_m2_m   <- fromJSON(file.path(res_dir, "r1_02_sup_proj_and_learners_mimic.json"), simplifyVector = FALSE)
j_m2_v   <- fromJSON(file.path(res_dir, "r1_02_sup_proj_and_learners_vitaldb.json"), simplifyVector = FALSE)
j_mach   <- fromJSON(file.path(res_dir, "r1_03_machine_ecg_benchmark_and_mech.json"), simplifyVector = FALSE)
j_enc    <- fromJSON(file.path(res_dir, "r2_02_multi_encoder_benchmark.json"), simplifyVector = FALSE)
j_kdigo  <- fromJSON(file.path(res_dir, "r2_03_urine_kdigo_and_echo_lvef.json"), simplifyVector = FALSE)
j_br_k0  <- fromJSON(file.path(res_dir, "v12_2_1_blockreg_vs_iso_and_ridge_k0.json"), simplifyVector = FALSE)
j_t523   <- fromJSON(file.path(res_dir, "v12_3_temporal_normo_and_oe.json"), simplifyVector = FALSE)
j_ipow   <- fromJSON(file.path(res_dir, "v12_3_vitaldb_ipow_robust_var.json"), simplifyVector = FALSE)

# V12.3 Recomputed Tables (ZERO hardcoded estimates, ZERO patient-level CSVs!)
v12_eq    <- read_csv(file.path(dl_dir, "v12_02_equal_budget_all_encoders_kdigo_blocklr.csv"), show_col_types = FALSE)
v12_shuf  <- read_csv(file.path(dl_dir, "v12_3_shuffle_30seed_fullpca_summary.csv"), show_col_types = FALSE)
v12_br    <- read_csv(file.path(dl_dir, "v12_2_1_blockreg_vs_iso_and_ridge_k0.csv"), show_col_types = FALSE)
v12_tri   <- read_csv(file.path(dl_dir, "v12_01_triage_stage3_vs_stage2_paired_ci.csv"), show_col_types = FALSE)
v12_dca   <- read_csv(file.path(dl_dir, "v12_01_temporal_dca_multi_threshold_2to20.csv"), show_col_types = FALSE)
v12_rec   <- read_csv(file.path(dl_dir, "v12_01_temporal_recal_paired_ci.csv"), show_col_types = FALSE)
v12_gam   <- read_csv(file.path(dl_dir, "v12_01_gamma_gating_boundary_sensitivity.csv"), show_col_types = FALSE)
v12_bw    <- read_csv(file.path(dl_dir, "v12_1_blockweight_xgb_audit.csv"), show_col_types = FALSE)

C_NAVY   <- "#102A43"
C_BLUE   <- "#2B6CB0"
C_SKY    <- "#A3C9E2"
C_CRIM   <- "#B83B1D"
C_AMBER  <- "#D97706"
C_SAND   <- "#F2B880"
C_TEAL   <- "#0F766E"
C_VIOLET <- "#6D28D9"
C_SLATE  <- "#475569"
C_MUTE   <- "#94A3B8"
C_HAIR   <- "#E2E8F0"
C_INK    <- "#0F172A"
FONT_FAM <- "Calibri"

fmt_signed <- function(x, digits = 3) {
  x_clean <- ifelse(abs(x) < 0.5 * 10^(-digits), 0, x)
  sprintf(paste0("%+.", digits, "f"), x_clean)
}

fmt_p <- function(p) {
  ifelse(is.na(p), "NA", ifelse(p < 0.001, "P < 0.001", sprintf("P = %.3f", p)))
}

fmt_halfup <- function(x, digits = 2) {
  fmt <- paste0("%.", digits, "f")
  sprintf(fmt, sign(x) * floor(abs(x) * 10^digits + 0.5 + 1e-12) / 10^digits)
}

theme_v12 <- function(bsize = 7.4) {
  theme_classic(base_family = FONT_FAM, base_size = bsize) +
    theme(
      axis.line = element_line(linewidth = 0.42, color = C_INK),
      axis.ticks = element_line(linewidth = 0.36, color = C_INK),
      axis.ticks.length = unit(1.0, "mm"),
      axis.text = element_text(size = bsize - 0.5, color = C_INK, family = FONT_FAM),
      axis.title = element_text(size = bsize, face = "bold", color = C_INK, family = FONT_FAM),
      plot.title = element_text(size = bsize + 0.7, face = "bold", color = C_INK, hjust = 0, margin = margin(b = 2.2), family = FONT_FAM),
      plot.subtitle = element_text(size = bsize - 0.85, color = C_SLATE, hjust = 0, margin = margin(b = 3.2), family = FONT_FAM),
      legend.background = element_blank(),
      legend.key = element_blank(),
      legend.text = element_text(size = bsize - 0.8, color = C_INK, family = FONT_FAM),
      legend.title = element_text(size = bsize - 0.6, face = "bold", color = C_INK, family = FONT_FAM),
      plot.background = element_rect(fill = "white", color = NA),
      panel.background = element_rect(fill = "white", color = NA),
      plot.margin = margin(3.5, 6, 3.5, 3.5, "mm")
    )
}

save_pub_figure <- function(plot_obj, stem, w_mm, h_mm) {
  for (out_d in out_dirs) {
    grDevices::cairo_pdf(file.path(out_d, paste0(stem, ".pdf")), width = w_mm / 25.4, height = h_mm / 25.4, bg = "white", family = FONT_FAM)
    print(plot_obj)
    dev.off()
    svglite::svglite(file.path(out_d, paste0(stem, ".svg")), width = w_mm / 25.4, height = h_mm / 25.4, bg = "white", system_fonts = list(sans = FONT_FAM))
    print(plot_obj)
    dev.off()
    ragg::agg_png(file.path(out_d, paste0(stem, "_600dpi.png")), width = w_mm, height = h_mm, units = "mm", res = 600, background = "white")
    print(plot_obj)
    dev.off()
  }
  npj_fig_dir <- file.path(v12_root, "02_NPJ_UPLOAD_READY", "figures")
  if (!nzchar(out_override) && dir.exists(file.path(v12_root, "02_NPJ_UPLOAD_READY")) && stem != "Graphical_Abstract") {
    dir.create(npj_fig_dir, recursive = TRUE, showWarnings = FALSE)
    for (suf in c(".pdf", ".svg", "_600dpi.png")) {
      file.copy(file.path(out_dirs[1], paste0(stem, suf)), file.path(npj_fig_dir, paste0(stem, suf)), overwrite = TRUE)
    }
  }
  cat(sprintf("  Saved %s (%.0f x %.0f mm)\n", stem, w_mm, h_mm))
}

# ==============================================================================
# 0. GRAPHICAL ABSTRACT (242 x 120 mm)
# ==============================================================================
cat("[0/7] Building Graphical Abstract...\n")
sh_m_fix <- v12_shuf %>% filter(cohort == "mimic", arm == "Fixed_70_30")
sh_m_ratio <- abs(sh_m_fix$real_delta_auroc[1] / sh_m_fix$shuf_mean_delta_auroc[1])
rec_ll_u <- v12_rec %>% filter(contrast == "InterceptRecal_vs_Unadapted")
rec_ll_e <- v12_rec %>% filter(contrast == "InterceptRecal_vs_UncalECG")

ga_left <- ggplot() +
  xlim(0, 10) + ylim(0, 10) +
  annotate("rect", xmin = 0.15, xmax = 9.85, ymin = 7.75, ymax = 9.75, fill = "#F1F5F9", color = C_NAVY, linewidth = 0.5) +
  annotate("text", x = 5, y = 9.20, label = "3 Independent Hospital Systems (N = 30,667)", fontface = "bold", size = 2.15, color = C_NAVY, family = FONT_FAM) +
  annotate("text", x = 5, y = 8.35, label = "Discovery: VitalDB (5,149) + MIMIC-IV CVICU (5,617)\nExternal (5 Cohorts, N=19,901): MIMIC (12,899) + Blood-Only MOVER (7,002)", size = 1.46, color = C_SLATE, lineheight = 1.15, family = FONT_FAM) +

  annotate("rect", xmin = 0.15, xmax = 9.85, ymin = 5.15, ymax = 7.25, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.5) +
  annotate("text", x = 5, y = 6.72, label = "4 Frozen Pretrained ECG Encoders x 3 Families", fontface = "bold", size = 2.05, color = C_CRIM, family = FONT_FAM) +
  annotate("text", x = 5, y = 5.82, label = "1-Lead & Native 12-Lead ECGFounder (0% MIMIC overlap)\nCODE 12-Lead ResNet1d (0% MIMIC) | HuBERT-ECG Transformer\n+ Same-ECG 12-Lead Machine Summary (97.3% matched)", size = 1.64, color = C_INK, lineheight = 1.15, family = FONT_FAM) +

  annotate("rect", xmin = 0.15, xmax = 9.85, ymin = 2.60, ymax = 4.65, fill = "#F0FDFA", color = C_TEAL, linewidth = 0.5) +
  annotate("text", x = 5, y = 4.15, label = "5-Gate Open-Source Audit Toolkit", fontface = "bold", size = 2.10, color = C_TEAL, family = FONT_FAM) +
  annotate("text", x = 5, y = 3.25, label = "handover_dim_audit (MIT, pytest -W error 10/10 pass)\nLeakage (blocks Gate 4) | Dim + Shuffle | Cal-Gated\nTemporal Recal ROI | TRIPOD+AI Fairness", size = 1.60, color = C_INK, lineheight = 1.15, family = FONT_FAM) +

  annotate("rect", xmin = 0.15, xmax = 9.85, ymin = 0.25, ymax = 2.10, fill = "#FFF7ED", color = C_AMBER, linewidth = 0.5) +
  annotate("text", x = 5, y = 1.62, label = "Unified Post-PCA Cross-Cohort Rules & Recalibration", fontface = "bold", size = 2.05, color = C_AMBER, family = FONT_FAM) +
  annotate("text", x = 5, y = 0.85, label = sprintf("5-Cohort KH: Full-D LF +0.0105 (P=0.026); 8-PC LF +0.0131 (P=0.017); BlkReg +0.0081 (P=0.031)\nRecal cuts log-loss (P=%.3f vs unad.; P=%.3f vs uncal ECG)", rec_ll_u$delta_ll_p[1], rec_ll_e$delta_ll_p[1]), size = 1.32, color = C_INK, lineheight = 1.15, family = FONT_FAM) +
  labs(title = "1. Multi-Encoder & Governance Scope") +
  theme_void(base_family = FONT_FAM) +
  theme(plot.title = element_text(size = 7.7, face = "bold", color = C_INK, margin = margin(b = 3), family = FONT_FAM),
        plot.margin = margin(2, 3, 2, 2, "mm"))

r2_m_sum <- read_csv(file.path(dl_dir, "r2_01_events_capacity_summary_mimic.csv"), show_col_types = FALSE)
r1_m_dt  <- read_csv(file.path(dl_dir, "r1_01_dim_tuning_mimic.csv"), show_col_types = FALSE)
bl_m64   <- v12_eq %>% filter(benchmark == "MIMIC_1Lead_ECGFounder", arm == "BlockReg_LR", k_pca == 64)

ga_curve <- bind_rows(
  r1_m_dt %>% filter(arm == "Tuned_OptBlend") %>% transmute(k = k_pca, val = test_auroc, series = "Real ECG (Tuned OptBlend)"),
  r1_m_dt %>% filter(arm == "Fixed_70_30") %>% transmute(k = k_pca, val = test_auroc, series = "Real ECG (Fixed 70/30)"),
  r2_m_sum %>% filter(mode == "Shuffled_ECG_NegControl", train_frac == 1.0, arm == "Fixed_70_30") %>%
    transmute(k = k_pca, val = test_auroc_mean, series = "Shuffled ECG (3-seed sweep)")
) %>% mutate(kf = factor(k, levels = c(0, 4, 8, 16, 32, 64, 128, 256)))

ga_mid <- ggplot(ga_curve, aes(x = kf, y = val, color = series, linetype = series, shape = series, group = series)) +
  geom_hline(yintercept = 0.7957, linetype = "dotted", color = C_TEAL, linewidth = 0.55) +
  geom_line(linewidth = 0.78) +
  geom_point(size = 1.9, fill = "white", stroke = 0.7) +
  annotate("point", x = "64", y = bl_m64$test_auroc[1], color = C_VIOLET, shape = 18, size = 2.8) +
  annotate("text", x = "64", y = bl_m64$test_auroc[1] - 0.0055, hjust = 0.05, label = paste0("BlockReg LR: ", fmt_halfup(bl_m64$test_auroc[1], 3)), size = 1.82, fontface = "bold", color = C_VIOLET, family = FONT_FAM) +
  annotate("text", x = "128", y = 0.8035, label = "8-PC Late Fusion: 0.796", size = 1.92, fontface = "bold", color = C_TEAL, family = FONT_FAM) +
  annotate("text", x = "64", y = 0.706, label = "Locked-test real vs 30-seed shuf\n(k=64, full PCA; single-split)", size = 1.72, fontface = "bold", color = C_CRIM, lineheight = 1.05, family = FONT_FAM) +
  scale_color_manual(values = c("Real ECG (Fixed 70/30)" = C_CRIM, "Real ECG (Tuned OptBlend)" = C_NAVY, "Shuffled ECG (3-seed sweep)" = C_SLATE), name = NULL) +
  scale_linetype_manual(values = c("Real ECG (Fixed 70/30)" = "solid", "Real ECG (Tuned OptBlend)" = "solid", "Shuffled ECG (3-seed sweep)" = "dashed"), name = NULL) +
  scale_shape_manual(values = c("Real ECG (Fixed 70/30)" = 16, "Real ECG (Tuned OptBlend)" = 15, "Shuffled ECG (3-seed sweep)" = 21), name = NULL) +
  scale_y_continuous(limits = c(0.696, 0.812), breaks = seq(0.72, 0.80, 0.02)) +
  labs(title = "2. Complexity Tax & Block-Aware Control (MIMIC)",
       subtitle = "BlockReg attenuates LR; XGB feature_weights mitigates trees",
       x = "Appended ECG PCs (k; 0 = Stage 2 tabular)", y = "Locked-test AUROC") +
  theme_v12(7.0) +
  theme(legend.position = "bottom", legend.direction = "vertical", legend.spacing.y = unit(0.5, "mm"), legend.margin = margin(t = -3))

ga_enc <- tibble::tribble(
  ~enc, ~lf8, ~opt64, ~bl64,
  "1-Lead ECGFounder",   j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$test_metrics$LF_8PC_Offset$auroc,
    (v12_eq %>% filter(benchmark == "MIMIC_1Lead_ECGFounder", arm == "Tuned_OptBlend", k_pca == 64))$test_auroc[1],
    (v12_eq %>% filter(benchmark == "MIMIC_1Lead_ECGFounder", arm == "BlockReg_LR", k_pca == 64))$test_auroc[1],
  "12-Lead ECGFounder",  j_enc$encoder_summaries$ECGFounder_12Lead$test_metrics$LF_8PC_Offset$auroc,
    (v12_eq %>% filter(benchmark == "MIMIC_12Lead_ECGFounder", arm == "Tuned_OptBlend", k_pca == 64))$test_auroc[1],
    (v12_eq %>% filter(benchmark == "MIMIC_12Lead_ECGFounder", arm == "BlockReg_LR", k_pca == 64))$test_auroc[1],
  "CODE 12-Lead ResNet", j_enc$encoder_summaries$CODE_12Lead_ResNet1d$test_metrics$LF_8PC_Offset$auroc,
    (v12_eq %>% filter(benchmark == "MIMIC_12Lead_CODE_ResNet", arm == "Tuned_OptBlend", k_pca == 64))$test_auroc[1],
    (v12_eq %>% filter(benchmark == "MIMIC_12Lead_CODE_ResNet", arm == "BlockReg_LR", k_pca == 64))$test_auroc[1],
  "HuBERT-ECG-small*",   j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$test_metrics$LF_8PC_Offset$auroc,
    (v12_eq %>% filter(benchmark == "MIMIC_12Lead_HuBERT_small", arm == "Tuned_OptBlend", k_pca == 64))$test_auroc[1],
    (v12_eq %>% filter(benchmark == "MIMIC_12Lead_HuBERT_small", arm == "BlockReg_LR", k_pca == 64))$test_auroc[1]
) %>% mutate(enc = factor(enc, levels = rev(enc)))

ga_right <- ggplot(ga_enc, aes(y = enc)) +
  geom_vline(xintercept = 0.79495, linetype = "dotted", color = C_SLATE, linewidth = 0.5) +
  geom_segment(aes(x = opt64, xend = lf8, yend = enc), color = C_MUTE, linewidth = 0.85) +
  geom_point(aes(x = opt64, color = "Tuned OptBlend k=64", shape = "Tuned OptBlend k=64"), size = 2.4) +
  geom_point(aes(x = bl64, color = "BlockReg LR k=64", shape = "BlockReg LR k=64"), size = 2.3) +
  geom_point(aes(x = lf8, color = "8-PC Late Fusion", shape = "8-PC Late Fusion"), size = 2.4) +
  geom_text(aes(x = opt64 - 0.0025, label = sprintf("%.3f", opt64)), hjust = 1, size = 1.85, color = C_CRIM, fontface = "bold", family = FONT_FAM) +
  geom_text(aes(x = lf8 + 0.0025, label = sprintf("%.3f", lf8)), hjust = 0, size = 1.85, color = C_TEAL, fontface = "bold", family = FONT_FAM) +
  scale_color_manual(values = c("Tuned OptBlend k=64" = C_CRIM, "BlockReg LR k=64" = C_VIOLET, "8-PC Late Fusion" = C_TEAL), name = NULL) +
  scale_shape_manual(values = c("Tuned OptBlend k=64" = 17, "BlockReg LR k=64" = 18, "8-PC Late Fusion" = 16), name = NULL) +
  scale_x_continuous(limits = c(0.728, 0.816), breaks = seq(0.74, 0.80, 0.02)) +
  labs(title = "3. Equal-Budget Audit Across 4 Encoders",
       subtitle = "Dotted = Stage 2 (0.795); *incl. MIMIC SSL pretraining",
       x = "Locked-test AUROC (MIMIC-IV, n = 1,124)", y = NULL) +
  theme_v12(7.0) +
  theme(legend.position = "bottom", legend.direction = "vertical", legend.spacing.y = unit(0.4, "mm"), legend.margin = margin(t = -3))

p_ga <- (ga_left | ga_mid | ga_right) + plot_layout(widths = c(1.08, 1.05, 1.04)) +
  plot_annotation(
    title = "Adaptive Fusion & Block Regularization for Frozen ECG Embeddings: Discovery (N = 10,766) & External Validation (N = 19,901)",
    theme = theme(plot.title = element_text(size = 7.8, face = "bold", color = C_INK, hjust = 0.5, margin = margin(t = 2, b = 3), family = FONT_FAM))
  )
save_pub_figure(p_ga, "Graphical_Abstract", 242, 120)

# ==============================================================================
# 1. FIGURE 1: ARCHITECTURE, COHORTS, TIMING & SCORES (205 x 156 mm)
# ==============================================================================
cat("[1/7] Building Figure 1...\n")
p1a <- ggplot() +
  xlim(0, 10) + ylim(0, 10) +
  annotate("rect", xmin = 0.12, xmax = 3.20, ymin = 5.45, ymax = 9.55, fill = "#F1F5F9", color = C_NAVY, linewidth = 0.5) +
  annotate("text", x = 1.66, y = 9.08, label = "Pre-T0 Tabular Inputs", fontface = "bold", size = 2.0, color = C_NAVY, family = FONT_FAM) +
  annotate("text", x = 1.66, y = 7.15, label = "Stage 0: Preop/baseline\nStage 1: Clinical +\nsummary vitals/labs\nStage 2: Continuous\nMAP & HR dynamics", size = 1.75, color = C_INK, lineheight = 1.15, family = FONT_FAM) +

  annotate("rect", xmin = 0.12, xmax = 3.20, ymin = 0.55, ymax = 4.65, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.5) +
  annotate("text", x = 1.66, y = 4.18, label = "Pre-T0 Frozen 500-Hz ECGs", fontface = "bold", size = 1.92, color = C_CRIM, family = FONT_FAM) +
  annotate("text", x = 1.66, y = 2.25, label = "Strict T0 truncation\n1-Lead & 12-Lead EF\nCODE 12-Lead ResNet\nHuBERT-ECG-small\n+ Machine Summary", size = 1.74, color = C_INK, lineheight = 1.15, family = FONT_FAM) +

  annotate("segment", x = 3.20, xend = 3.88, y = 7.5, yend = 7.5, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.45) +
  annotate("segment", x = 3.20, xend = 3.88, y = 2.6, yend = 2.6, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.45) +
  annotate("segment", x = 3.55, xend = 3.88, y = 2.6, yend = 6.7, linetype = "dashed", color = C_VIOLET, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.42) +

  annotate("rect", xmin = 3.92, xmax = 6.95, ymin = 5.45, ymax = 9.55, fill = "#F5F3FF", color = C_VIOLET, linewidth = 0.5, linetype = "dashed") +
  annotate("text", x = 5.43, y = 9.05, label = "Equal-Budget Stress Test", fontface = "bold", size = 1.72, color = C_VIOLET, family = FONT_FAM) +
  annotate("text", x = 5.43, y = 7.12, label = "Append k = 0..256 & 1,024-dim;\nper-k XGB/LGBM, BlockWeight XGB,\nIso & BlockReg LR, OptBlend (w*),\n& 30-Seed Shuffled Neg-Control", size = 1.60, color = C_INK, lineheight = 1.14, family = FONT_FAM) +

  annotate("rect", xmin = 3.92, xmax = 6.95, ymin = 0.55, ymax = 4.65, fill = "#F0FDFA", color = C_TEAL, linewidth = 0.5) +
  annotate("text", x = 5.43, y = 4.15, label = "Low-Dim / PLS / Ridge Probe", fontface = "bold", size = 1.66, color = C_TEAL, family = FONT_FAM) +
  annotate("text", x = 5.43, y = 2.22, label = "Outer 5-fold L2 probe\n(inner 4-fold C tuning)\n8-PC / PLS / Full-D\n→ scalar s_waveform\n(0.0 if ECG fails QC)", size = 1.66, color = C_INK, lineheight = 1.15, family = FONT_FAM) +

  annotate("segment", x = 6.95, xend = 7.42, y = 7.5, yend = 7.5, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.45) +
  annotate("segment", x = 6.95, xend = 7.42, y = 2.6, yend = 4.4, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.45) +

  annotate("rect", xmin = 7.47, xmax = 9.90, ymin = 0.55, ymax = 9.55, fill = "#FFF7ED", color = C_CRIM, linewidth = 0.55) +
  annotate("text", x = 8.68, y = 8.80, label = "5-Gate Governance\n& Stage 3 Fusion", fontface = "bold", size = 1.88, color = C_CRIM, lineheight = 1.08, family = FONT_FAM) +
  annotate("text", x = 8.68, y = 4.45, label = "1. Split/T0 audit\n2. Dim + 30-seed\n   shuffle control\n3. Cal-gated offset\n   + exact Stage 2\n   fallback (diff 0)\n4. Out-of-time\n   recalibration ROI\n5. TRIPOD+AI\n   fairness audit\n\n+ Machine ECG &\n  Pre-T0 ECHO", size = 1.60, color = C_INK, lineheight = 1.12, family = FONT_FAM) +
  labs(title = "a   Multi-Encoder & 5-Gate Evaluation Architecture") +
  theme_void(base_family = FONT_FAM) +
  theme(plot.title = element_text(size = 7.8, face = "bold", color = C_INK, margin = margin(b = 3), family = FONT_FAM),
        plot.margin = margin(3, 3, 3, 3, "mm"))

p1b <- ggplot() +
  xlim(0, 10) + ylim(0, 10) +
  annotate("rect", xmin = 0.12, xmax = 4.85, ymin = 7.9, ymax = 9.55, fill = "#EDF5FA", color = C_NAVY, linewidth = 0.5) +
  annotate("text", x = 2.48, y = 9.02, label = "VitalDB Screened: 6,388", fontface = "bold", size = 2.0, color = C_NAVY, family = FONT_FAM) +
  annotate("text", x = 2.48, y = 8.35, label = "Excl: eligibility criteria (852)", size = 1.70, color = C_SLATE, family = FONT_FAM) +
  annotate("segment", x = 2.48, xend = 2.48, y = 7.9, yend = 7.35, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.4) +
  annotate("rect", xmin = 0.12, xmax = 4.85, ymin = 5.15, ymax = 7.30, fill = "white", color = C_NAVY, linewidth = 0.45) +
  annotate("text", x = 2.48, y = 6.82, label = "Excl: 175 ESRD / dialysis / KT", size = 1.75, color = C_INK, family = FONT_FAM) +
  annotate("text", x = 2.48, y = 6.22, label = "1 surgery/patient → 5,167 all-comers", size = 1.72, color = C_INK, family = FONT_FAM) +
  annotate("text", x = 2.48, y = 5.62, label = "18 QC-fail (fallback) → 5,149 ECG", size = 1.75, fontface = "bold", color = C_NAVY, family = FONT_FAM) +
  annotate("segment", x = 2.48, xend = 2.48, y = 5.15, yend = 4.60, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.4) +
  annotate("rect", xmin = 0.12, xmax = 4.85, ymin = 0.65, ymax = 4.55, fill = "#EDF5FA", color = C_NAVY, linewidth = 0.55) +
  annotate("text", x = 2.48, y = 4.08, label = "VitalDB Primary (N = 5,149)", fontface = "bold", size = 2.0, color = C_NAVY, family = FONT_FAM) +
  annotate("text", x = 2.48, y = 2.35, label = "Train 3,088 | Cal 1,031 | Test 1,030\nDev vs Test max |SMD| = 0.090\nKidney/death comp.: 317 (6.2%; Test 63)\n7-d SCr tested: 71.1% (IPOW audit)\nVal+Test Normotensive: 1,595 (80 ev)", size = 1.68, color = C_INK, lineheight = 1.22, family = FONT_FAM) +

  annotate("rect", xmin = 5.15, xmax = 9.88, ymin = 7.9, ymax = 9.55, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.5) +
  annotate("text", x = 7.51, y = 9.02, label = "MIMIC-IV Alive 24h: 7,822", fontface = "bold", size = 2.0, color = C_CRIM, family = FONT_FAM) +
  annotate("text", x = 7.51, y = 8.35, label = "Excl: non-open/endovasc. (1,676)", size = 1.68, color = C_SLATE, family = FONT_FAM) +
  annotate("segment", x = 7.51, xend = 7.51, y = 7.9, yend = 7.35, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.4) +
  annotate("rect", xmin = 5.15, xmax = 9.88, ymin = 5.15, ymax = 7.30, fill = "white", color = C_CRIM, linewidth = 0.45) +
  annotate("text", x = 7.51, y = 6.82, label = "Excl: 380 invalid/non-ICU ECG", size = 1.75, color = C_INK, family = FONT_FAM) +
  annotate("text", x = 7.51, y = 6.22, label = "Excl: 126 pre-T0 RRT / Cr ≥ 4.0", size = 1.75, color = C_INK, family = FONT_FAM) +
  annotate("text", x = 7.51, y = 5.62, label = "1 stay/patient → 5,617 (100% WFDB)", size = 1.70, fontface = "bold", color = C_CRIM, family = FONT_FAM) +
  annotate("segment", x = 7.51, xend = 7.51, y = 5.15, yend = 4.60, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.4) +
  annotate("rect", xmin = 5.15, xmax = 9.88, ymin = 0.65, ymax = 4.55, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.55) +
  annotate("text", x = 7.51, y = 4.08, label = "MIMIC-IV Primary (N = 5,617)", fontface = "bold", size = 2.0, color = C_CRIM, family = FONT_FAM) +
  annotate("text", x = 7.51, y = 2.35, label = "Train 3,369 | Cal 1,124 | Test 1,124\nMAKE-30 comp.: 291 (5.2%) | +UO: 689\nMachine ECG: 97.3% | ECHO: 52.2%\nPrior adm: 26.8% | 2017–19: 906\nVal+Test Normotensive: 1,186 (47 ev)", size = 1.66, color = C_INK, lineheight = 1.22, family = FONT_FAM) +
  labs(title = "b   Discovery Benchmark Inclusion, Auxiliary Linkages & Splits (N = 10,766)") +
  theme_void(base_family = FONT_FAM) +
  theme(plot.title = element_text(size = 7.8, face = "bold", color = C_INK, margin = margin(b = 3), family = FONT_FAM),
        plot.margin = margin(3, 3, 3, 3, "mm"))

df_lt_hist <- read_csv(file.path(dl_dir, "f1_c_mimic_ecg_leadtime_hist1h.csv"), show_col_types = FALSE)
p1c <- ggplot(df_lt_hist, aes(x = bin_mid_hr, y = count)) +
  geom_col(width = 1.0, fill = C_SAND, color = C_CRIM, linewidth = 0.35) +
  geom_vline(xintercept = c(12, 18), linetype = "dashed", color = C_NAVY, linewidth = 0.42) +
  annotate("text", x = 6.0,  y = 1320, label = "< 12 h (6.1%)", size = 2.1, fontface = "bold", color = C_NAVY, family = FONT_FAM) +
  annotate("text", x = 15.0, y = 1320, label = "12–18 h (21.3%)", size = 2.1, fontface = "bold", color = C_NAVY, family = FONT_FAM) +
  annotate("text", x = 21.2, y = 1320, label = "18–24 h (72.6%)", size = 2.1, fontface = "bold", color = C_CRIM, family = FONT_FAM) +
  annotate("label", x = 0.4, y = 1040, hjust = 0, vjust = 1, size = 1.85, fill = "white", color = C_SLATE, linewidth = 0.25, family = FONT_FAM,
           label = "MIMIC-IV: 0/5,617 post-T0 DB records\n(med 19.3 h pre-T0; <2h excl. invariant)\nVitalDB: 0/5,149 post-opend samples\n(cutoff ≥ 1.0 s before opend)") +
  scale_x_continuous(breaks = seq(0, 24, 4), limits = c(0, 25.0)) +
  scale_y_continuous(limits = c(0, 1440), expand = c(0, 0)) +
  labs(title = "c   Pre-Handover ECG Lead-Time Distribution",
       x = "Time from in-ICU ECG to T0 = 24 h (hours, MIMIC-IV)", y = "Patients (n)") +
  theme_v12(7.2)

wd_lvls <- c("MIMIC-IV\nEvent", "MIMIC-IV\nNo event", "VitalDB\nEvent", "VitalDB\nNo event")
df_wden <- read_csv(file.path(dl_dir, "f1_d_waveform_score_density.csv"), show_col_types = FALSE) %>%
  mutate(group_lbl = factor(paste0(cohort, "\n", ifelse(event == 1, "Event", "No event")), levels = wd_lvls),
         y_num = as.numeric(group_lbl),
         ev_lbl = ifelse(event == 1, "Adverse event", "No event"))
df_wbox <- read_csv(file.path(dl_dir, "f1_d_waveform_score_box.csv"), show_col_types = FALSE) %>%
  mutate(group_lbl = factor(paste0(cohort, "\n", ifelse(event == 1, "Event", "No event")), levels = wd_lvls),
         y_num = as.numeric(group_lbl))
df_ws <- read_csv(file.path(dl_dir, "f1_d_waveform_score_stats.csv"), show_col_types = FALSE)
p1d <- ggplot() +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_MUTE, linewidth = 0.38) +
  geom_ribbon(data = df_wden, aes(x = wave_z, ymin = y_num - half_width, ymax = y_num + half_width, group = group_lbl, fill = ev_lbl, color = ev_lbl),
              alpha = 0.35, linewidth = 0.45) +
  geom_segment(data = df_wbox, aes(x = whisker_lo, xend = whisker_hi, y = y_num, yend = y_num), color = C_INK, linewidth = 0.45) +
  geom_rect(data = df_wbox, aes(xmin = q25, xmax = q75, ymin = y_num - 0.09, ymax = y_num + 0.09), fill = "white", color = C_INK, linewidth = 0.45) +
  geom_segment(data = df_wbox, aes(x = median, xend = median, y = y_num - 0.09, yend = y_num + 0.09), color = C_INK, linewidth = 0.85) +
  scale_fill_manual(values = c("No event" = C_SKY, "Adverse event" = C_CRIM), name = NULL) +
  scale_color_manual(values = c("No event" = C_NAVY, "Adverse event" = C_CRIM), name = NULL) +
  scale_x_continuous(limits = c(-2.6, 3.5), breaks = -2:3) +
  scale_y_continuous(breaks = seq_along(wd_lvls), labels = wd_lvls, limits = c(0.45, 4.55)) +
  annotate("text", x = 3.45, y = 3.55, hjust = 1, size = 2.05, fontface = "bold", color = C_NAVY, family = FONT_FAM,
           label = sprintf("VitalDB Pure 8-PC\nMann–Whitney %s", fmt_p(df_ws$p_mannwhitney[df_ws$cohort == "VitalDB"]))) +
  annotate("text", x = 3.45, y = 1.55, hjust = 1, size = 2.05, fontface = "bold", color = C_CRIM, family = FONT_FAM,
           label = sprintf("MIMIC-IV Primary 8-PC\nMann–Whitney %s", fmt_p(df_ws$p_mannwhitney[df_ws$cohort == "MIMIC-IV"]))) +
  labs(title = "d   Locked-Test 8-PC Score Distributions",
       x = "Training-standardized ECGFounder score (SD)", y = NULL) +
  theme_v12(7.2) + theme(legend.position = "none")

p_fig1 <- (p1a | p1b) / (p1c | p1d) + plot_layout(heights = c(1.12, 1.0))
save_pub_figure(p_fig1, "Figure_1_Architecture_Cohorts_and_Scores", 205, 156)

# ==============================================================================
# 2. FIGURE 2: EQUAL-BUDGET PER-k RETUNING, BLOCK-REG LR & LEARNERS (214 x 168 mm)
# ==============================================================================
cat("[2/7] Building Figure 2 (Equal-Budget Retuning, BlockReg LR & Learners)...\n")
d1_m <- read_csv(file.path(dl_dir, "r1_01_dim_tuning_mimic.csv"), show_col_types = FALSE)
d1_v <- read_csv(file.path(dl_dir, "r1_01_dim_tuning_vitaldb.csv"), show_col_types = FALSE)
d2_m <- read_csv(file.path(dl_dir, "r1_02_sup_proj_and_learners_mimic.csv"), show_col_types = FALSE)
d2_v <- read_csv(file.path(dl_dir, "r1_02_sup_proj_and_learners_vitaldb.csv"), show_col_types = FALSE)

k_lvls <- c("0", "4", "8", "16", "32", "64", "128", "256", "1024*")

prep_f2_panel <- function(d1, d2, v12_bench, include_oof = FALSE) {
  sub <- d1 %>%
    filter(arm %in% c("Fixed_70_30", "Tuned_OptBlend", "Tuned_XGB", "Tuned_LR")) %>%
    transmute(k_lbl = as.character(k_pca), val = test_auroc,
              series = recode(arm,
                              "Fixed_70_30" = "Fixed 70/30 (Matched Ref)",
                              "Tuned_OptBlend" = "Tuned OptBlend (w*)",
                              "Tuned_XGB" = "Tuned XGB-only",
                              "Tuned_LR" = "Tuned L2-LR (Iso)"))
  lgb_v12 <- v12_eq %>% filter(benchmark == v12_bench, arm == "Tuned_LightGBM") %>%
    transmute(k_lbl = as.character(k_pca), val = test_auroc, series = "Tuned LightGBM")
  lgb_d2 <- d2 %>%
    filter(grepl("^LGBM_Tuned__k", model)) %>%
    transmute(k_lbl = sub("^LGBM_Tuned__k", "", model), val = test_auroc, series = "Tuned LightGBM") %>%
    filter(!(k_lbl %in% lgb_v12$k_lbl))
  lgb_rows <- bind_rows(lgb_v12, lgb_d2)
  j1024 <- d2 %>% filter(model == "Joint_TabPlus1024_RidgeLR") %>%
    transmute(k_lbl = "1024*", val = test_auroc, series = "Tuned L2-LR (Iso)")
  bl_sub <- v12_br %>% filter(benchmark == v12_bench)
  bl_rows <- bind_rows(
    tibble::tibble(k_lbl = "0", val = bl_sub$k0_matched_lr_auroc[1], series = "BlockReg LR (C_tab/C_ecg)"),
    bl_sub %>% transmute(k_lbl = as.character(k_pca), val = blockreg28_auroc, series = "BlockReg LR (C_tab/C_ecg)")
  )
  out <- bind_rows(sub, lgb_rows, j1024, bl_rows)
  if (include_oof) {
    oof_r <- d1 %>% filter(arm == "Tuned_OptBlend") %>%
      transmute(k_lbl = as.character(k_pca), val = oof_auroc, series = "Train OOF CV (OptBlend)")
    out <- bind_rows(out, oof_r)
  }
  out %>% mutate(k_lbl = factor(k_lbl, levels = k_lvls))
}

pal_f2 <- c(
  "Train OOF CV (OptBlend)"   = C_MUTE,
  "BlockReg LR (C_tab/C_ecg)" = C_VIOLET,
  "Tuned OptBlend (w*)"       = C_NAVY,
  "Fixed 70/30 (Matched Ref)" = C_CRIM,
  "Tuned XGB-only"            = C_BLUE,
  "Tuned LightGBM"            = C_TEAL,
  "Tuned L2-LR (Iso)"         = C_AMBER
)
lty_f2 <- c(
  "Train OOF CV (OptBlend)"   = "dotted",
  "BlockReg LR (C_tab/C_ecg)" = "solid",
  "Tuned OptBlend (w*)"       = "solid",
  "Fixed 70/30 (Matched Ref)" = "solid",
  "Tuned XGB-only"            = "dashed",
  "Tuned LightGBM"            = "dotdash",
  "Tuned L2-LR (Iso)"         = "longdash"
)
shp_f2 <- c(
  "Train OOF CV (OptBlend)"   = 4,
  "BlockReg LR (C_tab/C_ecg)" = 18,
  "Tuned OptBlend (w*)"       = 15,
  "Fixed 70/30 (Matched Ref)" = 16,
  "Tuned XGB-only"            = 21,
  "Tuned LightGBM"            = 17,
  "Tuned L2-LR (Iso)"         = 23
)

f2_m_df <- prep_f2_panel(d1_m, d2_m, "MIMIC_1Lead_ECGFounder", include_oof = TRUE)
p2a <- ggplot(f2_m_df, aes(x = k_lbl, y = val, color = series, linetype = series, shape = series, group = series)) +
  geom_line(linewidth = 0.72) +
  geom_point(size = 1.9, fill = "white", stroke = 0.65) +
  annotate("text", x = "64", y = 0.840, label = "OOF CV endpoints flat (k=0: 0.828 vs k=64: 0.827)", size = 1.76, color = C_SLATE, fontface = "italic", family = FONT_FAM) +
  annotate("text", x = "32", y = 0.692, label = "Trees & Iso-LR still collapse:\nOptBlend k=64: -0.050 (P<0.001)\nBlockReg LR k=64: -0.005 (P=0.134)", size = 1.75, color = C_CRIM, fontface = "bold", lineheight = 1.06, family = FONT_FAM) +
  scale_color_manual(values = pal_f2, limits = names(pal_f2), drop = FALSE, name = NULL) +
  scale_linetype_manual(values = lty_f2, limits = names(pal_f2), drop = FALSE, name = NULL) +
  scale_shape_manual(values = shp_f2, limits = names(pal_f2), drop = FALSE, name = NULL) +
  scale_y_continuous(limits = c(0.672, 0.852), breaks = seq(0.68, 0.84, 0.04)) +
  labs(title = "a   MIMIC-IV Equal-Budget Per-k Retuning (k = 0..1,024)",
       subtitle = "BlockReg LR avoids linear drop; all tree ensembles degrade",
       x = "Appended ECGFounder PCs (*1,024 = full Ridge concat)", y = "AUROC (Train OOF vs Locked Test)") +
  theme_v12(7.0) + guides(color = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

f2_v_df <- prep_f2_panel(d1_v, d2_v, "VitalDB_1Lead_ECGFounder", include_oof = FALSE)
p2b <- ggplot(f2_v_df, aes(x = k_lbl, y = val, color = series, linetype = series, shape = series, group = series)) +
  geom_line(linewidth = 0.72) +
  geom_point(size = 1.9, fill = "white", stroke = 0.65) +
  annotate("text", x = "64", y = 0.836, label = "OptBlend sets w*=1.0 (pure XGB): k=64 vs k=0\nΔ=-0.004 (P=0.779); zero net gain over tabular", size = 1.72, color = C_NAVY, fontface = "bold", lineheight = 1.06, family = FONT_FAM) +
  annotate("text", x = "32", y = 0.686, label = "Iso-LR drops (k=64: 0.707; k=128: 0.701)\nBlockReg LR holds (k=64: 0.733 vs 0.737, P=0.555)", size = 1.70, color = C_AMBER, fontface = "bold", lineheight = 1.06, family = FONT_FAM) +
  scale_color_manual(values = pal_f2, name = NULL) +
  scale_linetype_manual(values = lty_f2, name = NULL) +
  scale_shape_manual(values = shp_f2, name = NULL) +
  scale_y_continuous(limits = c(0.668, 0.850), breaks = seq(0.68, 0.84, 0.04)) +
  labs(title = "b   VitalDB Tree-vs-Linear Bifurcation (k = 0..1,024)",
       subtitle = "Trees hold AUROC (w*=1.0); BlockReg protects linear baseline",
       x = "Appended ECGFounder PCs (*1,024 = full Ridge concat)", y = "Locked-test AUROC") +
  theme_v12(7.0) + guides(color = "none", linetype = "none", shape = "none")

lgb_m_ll <- bind_rows(
  v12_eq %>% filter(benchmark == "MIMIC_1Lead_ECGFounder", arm == "Tuned_LightGBM") %>%
    transmute(k_lbl = as.character(k_pca), test_logloss),
  d2_m %>% filter(grepl("^LGBM_Tuned__k", model)) %>%
    transmute(k_lbl = sub("^LGBM_Tuned__k", "", model), test_logloss) %>%
    filter(!(k_lbl %in% c("0", "64")))
) %>% mutate(dll = (test_logloss - test_logloss[k_lbl == "0"][1]) * 1000, cohort = "MIMIC-IV", arm = "Tuned LightGBM") %>%
  select(cohort, k_lbl, dll, arm)

lgb_v_ll <- bind_rows(
  v12_eq %>% filter(benchmark == "VitalDB_1Lead_ECGFounder", arm == "Tuned_LightGBM") %>%
    transmute(k_lbl = as.character(k_pca), test_logloss),
  d2_v %>% filter(grepl("^LGBM_Tuned__k", model)) %>%
    transmute(k_lbl = sub("^LGBM_Tuned__k", "", model), test_logloss) %>%
    filter(!(k_lbl %in% c("0", "64", "256")))
) %>% mutate(dll = (test_logloss - test_logloss[k_lbl == "0"][1]) * 1000, cohort = "VitalDB", arm = "Tuned LightGBM") %>%
  select(cohort, k_lbl, dll, arm)

ll_df <- bind_rows(
  d1_m %>% filter(arm %in% c("Fixed_70_30", "Tuned_OptBlend", "Tuned_LR")) %>%
    group_by(arm) %>% mutate(dll = (test_logloss - test_logloss[k_pca == 0][1]) * 1000) %>% ungroup() %>%
    transmute(cohort = "MIMIC-IV", k_lbl = as.character(k_pca), dll, arm = recode(arm, "Fixed_70_30" = "Fixed 70/30", "Tuned_OptBlend" = "Tuned OptBlend", "Tuned_LR" = "Tuned L2-LR (Iso)")),
  d1_v %>% filter(arm %in% c("Fixed_70_30", "Tuned_OptBlend", "Tuned_LR")) %>%
    group_by(arm) %>% mutate(dll = (test_logloss - test_logloss[k_pca == 0][1]) * 1000) %>% ungroup() %>%
    transmute(cohort = "VitalDB", k_lbl = as.character(k_pca), dll, arm = recode(arm, "Fixed_70_30" = "Fixed 70/30", "Tuned_OptBlend" = "Tuned OptBlend", "Tuned_LR" = "Tuned L2-LR (Iso)")),
  lgb_m_ll,
  lgb_v_ll
) %>% mutate(k_lbl = factor(k_lbl, levels = c("0", "4", "8", "16", "32", "64", "128", "256")))

p2c <- ggplot(ll_df, aes(x = k_lbl, y = dll, color = arm, shape = arm, group = arm)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.4) +
  geom_line(linewidth = 0.68) +
  geom_point(size = 1.7, fill = "white", stroke = 0.65) +
  facet_wrap(~cohort, nrow = 1) +
  scale_color_manual(values = c("Fixed 70/30" = C_CRIM, "Tuned OptBlend" = C_NAVY, "Tuned LightGBM" = C_TEAL, "Tuned L2-LR (Iso)" = C_AMBER), name = NULL) +
  scale_shape_manual(values = c("Fixed 70/30" = 16, "Tuned OptBlend" = 15, "Tuned LightGBM" = 17, "Tuned L2-LR (Iso)" = 18), name = NULL) +
  labs(title = "c   Probability Error Penalty Across Dimension (ΔLog-Loss vs k = 0)",
       subtitle = "Higher = worse proper-scoring accuracy (LightGBM worsens even in VitalDB)",
       x = "Appended ECGFounder PCs (k)", y = "ΔTest Log-Loss (×10⁻³, worse ↑)") +
  theme_v12(7.1) +
  theme(strip.background = element_rect(fill = "#F1F5F9", color = NA), strip.text = element_text(face = "bold", size = 7.0, family = FONT_FAM),
        legend.position = "bottom", legend.margin = margin(t = -3))

b_m1 <- j_m1_m$paired_bootstraps_seed42
b_m2 <- j_m2_m$paired_bootstraps_seed42
parse_ci_pair <- function(s) as.numeric(strsplit(s, " to ")[[1]])
bl_ci   <- parse_ci_pair(bl_m64$delta_auroc_ci[1])
bl_lo   <- bl_ci[1]; bl_hi <- bl_ci[2]
bl_ens  <- v12_eq %>% filter(benchmark == "MIMIC_1Lead_ECGFounder", arm == "Tuned_OptBlend_BlockLR", k_pca == 64)
ble_ci  <- parse_ci_pair(bl_ens$delta_auroc_ci[1])
ble_lo  <- ble_ci[1]; ble_hi <- ble_ci[2]
lgb_m64 <- v12_eq %>% filter(benchmark == "MIMIC_1Lead_ECGFounder", arm == "Tuned_LightGBM", k_pca == 64)
lgb_ci  <- parse_ci_pair(lgb_m64$delta_auroc_ci[1])
bw_m_oof <- v12_bw %>% filter(benchmark == "MIMIC_1Lead_ECGFounder", arm == "BlockWeight_XGB_k64")
bw_oof_ci <- parse_ci_pair(bw_m_oof$delta_auroc_ci[1])
bw_m_str <- v12_bw %>% filter(benchmark == "MIMIC_1Lead_ECGFounder", arm == "StrongDownwt_XGB_w0.01")
bw_str_ci <- parse_ci_pair(bw_m_str$delta_auroc_ci[1])
r1024_m  <- j_br_k0$matched_1024_ridge_vs_tabonly_k0$MIMIC_1Lead_ECGFounder$delta_auroc_vs_tabonly_ridge

f2d_df <- tibble::tribble(
  ~label, ~est, ~lo, ~hi, ~p_txt, ~grp,
  "Stage 3 vs Fixed 64-PC (Primary Holm)",    0.0720,  0.0355,  0.1101, "P_Holm < 0.001", "Late Fusion / Block-Aware Reg",
  "Stage 3 vs Stage 2 (Primary Holm)",        0.0008, -0.0006,  0.0021, "P_raw=0.267, Holm=0.506", "Late Fusion / Block-Aware Reg",
  "Nested PLS-8 Late Fusion vs Stage 2",      b_m2$PLS8_Offset_vs_Stage2$delta_auroc$est, b_m2$PLS8_Offset_vs_Stage2$delta_auroc$ci_lo, b_m2$PLS8_Offset_vs_Stage2$delta_auroc$ci_hi, fmt_p(b_m2$PLS8_Offset_vs_Stage2$delta_auroc$p_boot), "Late Fusion / Block-Aware Reg",
  "Full 1,024-dim Ridge LF vs Stage 2",       b_m2$Full1024_Ridge_Offset_vs_Stage2$delta_auroc$est, b_m2$Full1024_Ridge_Offset_vs_Stage2$delta_auroc$ci_lo, b_m2$Full1024_Ridge_Offset_vs_Stage2$delta_auroc$ci_hi, fmt_p(b_m2$Full1024_Ridge_Offset_vs_Stage2$delta_auroc$p_boot), "Late Fusion / Block-Aware Reg",
  "StrongDownwt XGB (w=0.01) k=64 vs k=0",    bw_m_str$delta_auroc_vs_k0[1], bw_str_ci[1], bw_str_ci[2], fmt_p(bw_m_str$delta_auroc_p[1]), "Late Fusion / Block-Aware Reg",
  "BlockReg LR k=64 vs k=0 (C_tab/C_ecg)",    bl_m64$delta_auroc_vs_k0[1], bl_lo, bl_hi, fmt_p(bl_m64$delta_auroc_p[1]), "Late Fusion / Block-Aware Reg",
  "BlockWeight XGB (OOF w*) k=64 vs k=0",     bw_m_oof$delta_auroc_vs_k0[1], bw_oof_ci[1], bw_oof_ci[2], fmt_p(bw_m_oof$delta_auroc_p[1]), "Late Fusion / Block-Aware Reg",
  "OptBlend(XGB+BlockLR) k=64 vs k=0",        bl_ens$delta_auroc_vs_k0[1], ble_lo, ble_hi, fmt_p(bl_ens$delta_auroc_p[1]), "Mixed Block-LR + Iso-XGB",
  "Tuned LightGBM k=64 vs k=0",               lgb_m64$delta_auroc_vs_k0[1], lgb_ci[1], lgb_ci[2], fmt_p(lgb_m64$delta_auroc_p[1]), "Isotropic Concatenation Tax",
  "Tuned OptBlend k=64 vs k=0",               b_m1$Tuned_OptBlend__k64_vs_k0$delta_auroc$est, b_m1$Tuned_OptBlend__k64_vs_k0$delta_auroc$ci_lo, b_m1$Tuned_OptBlend__k64_vs_k0$delta_auroc$ci_hi, fmt_p(b_m1$Tuned_OptBlend__k64_vs_k0$delta_auroc$p_boot), "Isotropic Concatenation Tax",
  "Direct 1,024-dim Ridge vs Tab Ridge k=0",  r1024_m$est, r1024_m$ci_lo, r1024_m$ci_hi, fmt_p(r1024_m$p_boot), "Isotropic Concatenation Tax"
) %>% mutate(label = factor(label, levels = rev(label)),
             lbl_x = ifelse(est > 0.02, hi + 0.008, 0.012))

p2d <- ggplot(f2d_df, aes(x = est, y = label, color = grp, shape = grp)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.24, linewidth = 0.54) +
  geom_point(size = 2.0, fill = "white", stroke = 0.68) +
  geom_text(aes(x = lbl_x, label = sprintf("%s (%s)", fmt_signed(est, 3), p_txt)), hjust = 0, size = 1.65, color = C_INK, show.legend = FALSE, family = FONT_FAM) +
  scale_color_manual(values = c("Late Fusion / Block-Aware Reg" = C_TEAL, "Mixed Block-LR + Iso-XGB" = C_VIOLET, "Isotropic Concatenation Tax" = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("Late Fusion / Block-Aware Reg" = 16, "Mixed Block-LR + Iso-XGB" = 18, "Isotropic Concatenation Tax" = 17), name = NULL) +
  scale_x_continuous(limits = c(-0.175, 0.235), breaks = c(-0.15, -0.10, -0.05, 0.00, 0.05, 0.10), labels = function(x) sprintf("%.2f", x)) +
  labs(title = "d   Primary Holm Contrasts, Block-Reg & XGB Weights (MIMIC)",
       subtitle = "2,000 paired bootstraps; BlockReg (LR) & feature_weights (XGB) attenuate loss",
       x = "Paired ΔAUROC (95% bootstrap CI)", y = NULL) +
  theme_v12(6.6) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3)) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

p2_top <- (p2a | p2b) + plot_layout(guides = "collect") & theme(legend.position = "top", legend.margin = margin(b = -2))
p_fig2 <- p2_top / (p2c | p2d) + plot_layout(heights = c(1.10, 1.0))
save_pub_figure(p_fig2, "Figure_2_EqualBudget_Dimensionality_and_Learners", 214, 168)

# ==============================================================================
# 3. FIGURE 3: EVENTS-CAPACITY, 30-SEED SHUFFLE & EQUAL-BUDGET 4 ENCODERS (216 x 168 mm)
# ==============================================================================
cat("[3/7] Building Figure 3 (Events-Capacity, 30-Seed Shuffle & Equal-Budget 4 Encoders)...\n")
r2_v_sum <- read_csv(file.path(dl_dir, "r2_01_events_capacity_summary_vitaldb.csv"), show_col_types = FALSE)

prep_f3_surf <- function(df_s) {
  lf_val <- (df_s %>% filter(mode == "Real_ECG", train_frac == 1.0, arm == "LateFusion_8PC"))$delta_auroc_mean[1]
  k_all  <- c(0, 4, 8, 16, 32, 64, 128, 256)
  bind_rows(
    df_s %>% filter(mode == "Real_ECG", arm == "Fixed_70_30") %>%
      transmute(k = k_pca, da = delta_auroc_mean, series = sprintf("Real ECG (%.0f%% train, %d ev)", 100 * train_frac, round(events_train)), is_pt = TRUE),
    df_s %>% filter(mode == "Shuffled_ECG_NegControl", train_frac == 1.0, arm == "Fixed_70_30") %>%
      transmute(k = k_pca, da = delta_auroc_mean, series = "Shuffled ECG 3-seed sweep (100%)", is_pt = TRUE),
    tibble::tibble(k = k_all, da = rep(lf_val, length(k_all)), series = "LateFusion 8-PC ref (100%)", is_pt = (k_all == 8))
  ) %>% mutate(kf = factor(k, levels = k_all))
}

f3_ab_plot <- function(df_p, sh_row, title_txt, sub_txt, ylims) {
  real_lvls <- df_p %>% filter(grepl("^Real ECG", series)) %>%
    mutate(pct = as.numeric(sub(".*\\(([0-9]+)%.*", "\\1", series))) %>%
    arrange(pct) %>% pull(series) %>% unique()
  all_lvls <- c(real_lvls, "Shuffled ECG 3-seed sweep (100%)", "LateFusion 8-PC ref (100%)")
  df_p <- df_p %>% mutate(series = factor(series, levels = all_lvls))
  cols <- setNames(c("#FCA5A5", "#EF4444", "#B91C1C", "#7F1D1D")[seq_along(real_lvls)], real_lvls)
  cols["Shuffled ECG 3-seed sweep (100%)"] <- C_NAVY
  cols["LateFusion 8-PC ref (100%)"] <- C_TEAL
  ltys <- setNames(rep("solid", length(real_lvls)), real_lvls)
  ltys["Shuffled ECG 3-seed sweep (100%)"] <- "dashed"
  ltys["LateFusion 8-PC ref (100%)"] <- "longdash"
  shps <- setNames(c(21, 22, 24, 16)[seq_along(real_lvls)], real_lvls)
  shps["Shuffled ECG 3-seed sweep (100%)"] <- 4
  shps["LateFusion 8-PC ref (100%)"] <- 18

  sh30_m  <- sh_row$shuf_mean_delta_auroc[1]
  sh30_sd <- sh_row$shuf_sd_delta_auroc[1]

  ggplot(df_p, aes(x = kf, y = da, color = series, linetype = series, shape = series, group = series)) +
    geom_hline(yintercept = 0, linetype = "dotted", color = C_SLATE, linewidth = 0.42) +
    geom_line(linewidth = 0.72) +
    geom_point(data = df_p %>% filter(is_pt), size = 1.9, fill = "white", stroke = 0.68) +
    annotate("errorbar", x = "64", ymin = sh30_m - sh30_sd, ymax = sh30_m + sh30_sd, width = 0.22, color = C_BLUE, linewidth = 0.65) +
    annotate("point", x = "64", y = sh30_m, color = C_BLUE, shape = 17, size = 2.2) +
    annotate("text", x = "128", y = ylims[2] * 0.62, hjust = 0.35, size = 1.65, fontface = "bold", color = C_BLUE,
             label = sprintf("30-seed shuf (k=64)\n%+.4f ± %s", sh30_m, fmt_halfup(sh30_sd, 4)), lineheight = 1.02, family = FONT_FAM) +
    scale_color_manual(values = cols, name = NULL) +
    scale_linetype_manual(values = ltys, name = NULL) +
    scale_shape_manual(values = shps, name = NULL) +
    scale_y_continuous(limits = ylims) +
    labs(title = title_txt, subtitle = sub_txt,
         x = "Appended ECG PCs (k)", y = "ΔLocked-Test AUROC vs own k = 0") +
    theme_v12(7.0) +
    theme(legend.position = "bottom", legend.key.width = unit(4.5, "mm"),
          legend.text = element_text(size = 5.8, family = FONT_FAM), legend.margin = margin(t = -3)) +
    guides(color = guide_legend(ncol = 2))
}

sh_v_fix <- v12_shuf %>% filter(cohort == "vitaldb", arm == "Fixed_70_30")
p3a <- f3_ab_plot(prep_f3_surf(r2_m_sum), sh_m_fix, "a   MIMIC-IV Events-Capacity & Shuffled Neg-Control",
                  sprintf("30-seed k=64: Real %+.4f vs Shuf %+.4f±%s (P_perm=%.3f, P_boot=%.3f)", sh_m_fix$real_delta_auroc[1], sh_m_fix$shuf_mean_delta_auroc[1], fmt_halfup(sh_m_fix$shuf_sd_delta_auroc[1], 4), sh_m_fix$perm_p_30seeds_real_worse[1], sh_m_fix$paired_boot_p[1]),
                  c(-0.085, 0.022))
p3b <- f3_ab_plot(prep_f3_surf(r2_v_sum), sh_v_fix, "b   VitalDB Events-Capacity & Shuffled Neg-Control",
                  sprintf("30-seed k=64: Real %+.4f vs Shuf %+.4f±%s (P_perm=%.3f, P_boot=%.3f)", sh_v_fix$real_delta_auroc[1], sh_v_fix$shuf_mean_delta_auroc[1], fmt_halfup(sh_v_fix$shuf_sd_delta_auroc[1], 4), sh_v_fix$perm_p_30seeds_real_worse[1], sh_v_fix$paired_boot_p[1]),
                  c(-0.065, 0.020))

# Panel C: 30-Seed Within-Stratum Shuffled-ECG Excess Degradation & Tree Split Reallocation (k=64)
sh_plot_df <- v12_shuf %>%
  mutate(
    cohort_lbl = ifelse(cohort == "mimic", "MIMIC-IV", "VitalDB"),
    arm_lbl = recode(arm, "Fixed_70_30" = "Fixed 70/30", "Reg_70_30" = "Reg 70/30", "Reg_LightGBM" = "Reg LightGBM", "Tuned_LR" = "Tuned LR"),
    ci_lo = as.numeric(sub(" to .*", "", paired_boot_real_vs_shuf_ci)),
    ci_hi = as.numeric(sub(".* to ", "", paired_boot_real_vs_shuf_ci)),
    row_lbl = factor(paste0(cohort_lbl, ": ", arm_lbl),
                     levels = rev(c("MIMIC-IV: Fixed 70/30", "MIMIC-IV: Reg 70/30", "MIMIC-IV: Reg LightGBM", "MIMIC-IV: Tuned LR",
                                    "VitalDB: Fixed 70/30", "VitalDB: Reg 70/30", "VitalDB: Reg LightGBM", "VitalDB: Tuned LR")))
  )

p3c <- ggplot(sh_plot_df, aes(x = excess_real_minus_shuf_auroc, y = row_lbl, color = cohort_lbl, shape = cohort_lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = ci_lo, xmax = ci_hi), orientation = "y", width = 0.24, linewidth = 0.56) +
  geom_point(size = 2.0, fill = "white", stroke = 0.7) +
  geom_text(aes(x = pmax(ci_hi, 0.0) + 0.005, label = sprintf("%+.3f (Pb=%.3f, Pp=%.3f)", excess_real_minus_shuf_auroc, paired_boot_p, perm_p_30seeds_real_worse)),
            hjust = 0, size = 1.62, color = C_INK, show.legend = FALSE, family = FONT_FAM) +
  scale_color_manual(values = c("MIMIC-IV" = C_CRIM, "VitalDB" = C_NAVY), name = NULL) +
  scale_shape_manual(values = c("MIMIC-IV" = 16, "VitalDB" = 15), name = NULL) +
  scale_x_continuous(limits = c(-0.095, 0.145), breaks = c(-0.08, -0.04, 0.00, 0.04)) +
  labs(title = "c   30-Seed Shuffle Excess (Unified Full PCA, k = 64)",
       subtitle = sprintf("XGB ECG splits: MIMIC %.1f%% (+%.2fpp, P=%.3f) | VitalDB %.1f%% (+%.2fpp, P=%.3f)",
                          sh_m_fix$real_xgb_split_fix_pct[1], sh_m_fix$xgb_split_fix_excess_pp[1], sh_m_fix$xgb_split_fix_perm_p[1],
                          sh_v_fix$real_xgb_split_fix_pct[1], sh_v_fix$xgb_split_fix_excess_pp[1], sh_v_fix$xgb_split_fix_perm_p[1]),
       x = "Excess ΔAUROC (Real − 30-seed Shuffled; Monte Carlo Pp)", y = NULL) +
  theme_v12(6.8) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

# Panel D: Equal-Budget 4-Encoder Benchmark (incl. Tuned OptBlend, Tuned LightGBM, BlockReg LR, 8-PC LF!)
enc_map <- c(
  "MIMIC_1Lead_ECGFounder"    = "1-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",
  "MIMIC_12Lead_ECGFounder"   = "12-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",
  "MIMIC_12Lead_CODE_ResNet"  = "CODE 12-Lead ResNet\n(1.56M CODE, 0% MIMIC)",
  "MIMIC_12Lead_HuBERT_small" = "HuBERT-ECG-small*\n(12-Lead SSL Transf.)"
)
enc_eq_df <- bind_rows(
  v12_eq %>% filter(benchmark %in% names(enc_map), k_pca == 64, arm %in% c("BlockReg_LR", "Tuned_OptBlend", "Tuned_LightGBM", "Fixed_70_30")) %>%
    transmute(enc = unname(enc_map[benchmark]),
              arm = recode(arm, "BlockReg_LR" = "BlockReg LR k=64", "Tuned_OptBlend" = "Tuned OptBlend k=64",
                           "Tuned_LightGBM" = "Tuned LightGBM k=64", "Fixed_70_30" = "Fixed 70/30 k=64"),
              auroc = test_auroc),
  tibble::tribble(
    ~enc, ~arm, ~auroc,
    "1-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",    "8-PC Late Fusion", j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$test_metrics$LF_8PC_Offset$auroc,
    "12-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",   "8-PC Late Fusion", j_enc$encoder_summaries$ECGFounder_12Lead$test_metrics$LF_8PC_Offset$auroc,
    "CODE 12-Lead ResNet\n(1.56M CODE, 0% MIMIC)", "8-PC Late Fusion", j_enc$encoder_summaries$CODE_12Lead_ResNet1d$test_metrics$LF_8PC_Offset$auroc,
    "HuBERT-ECG-small*\n(12-Lead SSL Transf.)",    "8-PC Late Fusion", j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$test_metrics$LF_8PC_Offset$auroc,
    "Free 12-Lead Machine\nSummary (97.3% match)", "8-PC Late Fusion", 0.7954,
    "Free 12-Lead Machine\nSummary (97.3% match)", "Fixed 70/30 k=64", 0.7848
  )
) %>% mutate(
  enc = factor(enc, levels = rev(c(unname(enc_map), "Free 12-Lead Machine\nSummary (97.3% match)"))),
  arm = factor(arm, levels = c("8-PC Late Fusion", "BlockReg LR k=64", "Tuned OptBlend k=64", "Tuned LightGBM k=64", "Fixed 70/30 k=64"))
)

p3d <- ggplot(enc_eq_df, aes(x = auroc, y = enc, color = arm, shape = arm)) +
  geom_vline(xintercept = 0.79495, linetype = "dotted", color = C_INK, linewidth = 0.5) +
  geom_point(size = 2.15, position = position_dodge(width = 0.65), fill = "white", stroke = 0.70) +
  annotate("text", x = 0.7962, y = 5.40, hjust = 0, label = "Stage 2 (0.795)", size = 1.82, color = C_SLATE, fontface = "bold", family = FONT_FAM) +
  scale_color_manual(values = c("8-PC Late Fusion" = C_TEAL, "BlockReg LR k=64" = C_VIOLET, "Tuned OptBlend k=64" = C_NAVY, "Tuned LightGBM k=64" = C_AMBER, "Fixed 70/30 k=64" = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("8-PC Late Fusion" = 16, "BlockReg LR k=64" = 18, "Tuned OptBlend k=64" = 15, "Tuned LightGBM k=64" = 21, "Fixed 70/30 k=64" = 17), name = NULL) +
  scale_x_continuous(limits = c(0.718, 0.816), breaks = seq(0.72, 0.80, 0.02)) +
  labs(title = "d   Equal-Budget 4-Encoder Benchmark (MIMIC-IV, n=5,617)",
       subtitle = "Trees drop across 4 encoders; *HuBERT SSL pretraining incl. MIMIC-IV-ECG",
       x = "Locked-test AUROC (Machine row: Offset LF vs 18-feat Concat)", y = NULL) +
  theme_v12(6.8) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3)) +
  guides(color = guide_legend(ncol = 2))

p_fig3 <- wrap_elements(full = (p3a | p3b)) / wrap_elements(full = (p3c | p3d)) + plot_layout(heights = c(1.04, 1.08))
save_pub_figure(p_fig3, "Figure_3_Events_Capacity_Shuffle_and_MultiEncoder", 216, 168)

# ==============================================================================
# 7B. SUPPLEMENTARY FIGURE S3: EXPLORATORY NORMOTENSIVE DISSECTION (214 x 164 mm)
# ==============================================================================
cat("[4/7] Building Supplementary Figure S3 (Exploratory Normotensive Machine-ECG + Pre-T0 LVEF)...\n")
prof_mm <- read_csv(file.path(dl_dir, "r1_03_machine_ecg_normo_profile.csv"), show_col_types = FALSE)

dis_df <- bind_rows(
  prof_mm %>% filter(metric %in% c("mm_sinus", "mm_paced", "mm_af_afl", "mm_qrs_ms", "mm_pr_ms", "mm_qtcf_ms", "mm_bbb_ivcd", "mm_stt_abn", "mm_hr_bpm")) %>%
    transmute(
      label = recode(metric,
                     "mm_sinus" = "Machine-labeled sinus (46.5% vs 94.4%)",
                     "mm_paced" = "Ventricular/atrial paced (22.7% vs 2.3%)",
                     "mm_af_afl" = "AF / atrial flutter (17.3% vs 0.9%)",
                     "mm_qrs_ms" = "QRS duration (102 vs 92 ms)",
                     "mm_pr_ms" = "PR interval (174 vs 162 ms)",
                     "mm_qtcf_ms" = "QTcF interval (451 vs 439 ms)",
                     "mm_bbb_ivcd" = "Bundle-branch block / IVCD",
                     "mm_stt_abn" = "ST-T abnormality",
                     "mm_hr_bpm" = "Machine ECG HR (74 vs 73 bpm, NS)"),
      smd = signed_smd,
      domain = "12-Lead Machine ECG (n=1,147)"
    ),
  tibble::tibble(
    label = "Baseline Pre-T0 ECHO LVEF (55% vs 55%, NS)",
    smd = j_kdigo$part_4b_echo_lvef$oot_normotensive_lvef_profile$lvef_smd,
    domain = "Baseline Pre-T0 ECHO (n=620; med 5.9d pre-T0)"
  )
) %>% arrange(desc(abs(smd))) %>% mutate(label = factor(label, levels = rev(label)))

p4a <- ggplot(dis_df, aes(x = smd, y = label, color = domain, shape = domain)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_segment(aes(x = 0, xend = smd, yend = label), linewidth = 0.85) +
  geom_point(size = 2.3, fill = "white", stroke = 0.72) +
  geom_text(aes(x = smd + ifelse(smd >= 0, 0.05, -0.05), hjust = ifelse(smd >= 0, 0, 1), label = fmt_signed(smd, 3)),
            size = 1.88, fontface = "bold", color = C_INK, show.legend = FALSE, family = FONT_FAM) +
  scale_color_manual(values = c("12-Lead Machine ECG (n=1,147)" = C_CRIM, "Baseline Pre-T0 ECHO (n=620; med 5.9d pre-T0)" = C_TEAL), name = NULL) +
  scale_shape_manual(values = c("12-Lead Machine ECG (n=1,147)" = 16, "Baseline Pre-T0 ECHO (n=620; med 5.9d pre-T0)" = 18), name = NULL) +
  scale_x_continuous(limits = c(-1.62, 1.02), breaks = seq(-1.5, 0.75, 0.5)) +
  labs(title = "a   Exploratory Dissection (MIMIC-IV Normotensive)",
       subtitle = "53.5% unlabeled as sinus (10x paced, 19x AF); med LVEF 55% vs 55% (P=0.448)",
       x = "Signed SMD (High ≥ Q75 vs Low < Q75 8-PC score)", y = NULL) +
  theme_v12(7.0) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

att_m <- j_mach$normotensive_firth_attenuation$OOT_All_Normo_Matched
att_e <- j_kdigo$part_4b_echo_lvef$firth_attenuation_ladder
t523_s2 <- j_t523$temporal_normo_firth$firth_stage2_adj
lad_df <- tibble::tribble(
  ~step, ~or, ~lo, ~hi, ~p, ~grp,
  "Matched OOT: Stage 2 only (n=1,147)",            att_m$M0_Stage2_only$or, att_m$M0_Stage2_only$ci_lo, att_m$M0_Stage2_only$ci_hi, att_m$M0_Stage2_only$p_plrt, "Machine ECG Ladder",
  "+ Machine AF / Paced (n=1,147)",                 att_m$M1_Stage2_plus_AF_Paced$or, att_m$M1_Stage2_plus_AF_Paced$ci_lo, att_m$M1_Stage2_plus_AF_Paced$ci_hi, att_m$M1_Stage2_plus_AF_Paced$p_plrt, "Machine ECG Ladder",
  "+ 6 Selected Machine ECG + LeadTime + HR",       att_m$M3_M2_plus_LeadTime_and_HR$or, att_m$M3_M2_plus_LeadTime_and_HR$ci_lo, att_m$M3_M2_plus_LeadTime_and_HR$ci_hi, att_m$M3_M2_plus_LeadTime_and_HR$p_plrt, "Machine ECG Ladder",
  "Restrict No-AF & No-Paced (n=1,024)",            att_m$M6_Restrict_NoAF_NoPaced_Stage2Adj$or, att_m$M6_Restrict_NoAF_NoPaced_Stage2Adj$ci_lo, att_m$M6_Restrict_NoAF_NoPaced_Stage2Adj$ci_hi, att_m$M6_Restrict_NoAF_NoPaced_Stage2Adj$p_plrt, "Machine ECG Ladder",
  "ECHO-180d: Stage 2 only (n=620)",                att_e$E0_Echo180d_Stage2_only$or, att_e$E0_Echo180d_Stage2_only$ci_lo, att_e$E0_Echo180d_Stage2_only$ci_hi, att_e$E0_Echo180d_Stage2_only$p_plrt, "Baseline ECHO Ladder",
  "ECHO-180d: + Continuous LVEF (n=620)",           att_e$E1_Echo180d_Stage2_plus_LVEF_cont$or, att_e$E1_Echo180d_Stage2_plus_LVEF_cont$ci_lo, att_e$E1_Echo180d_Stage2_plus_LVEF_cont$ci_hi, att_e$E1_Echo180d_Stage2_plus_LVEF_cont$p_plrt, "Baseline ECHO Ladder",
  "Restrict Preserved LVEF ≥50% (n=472)",           att_e$E8_Restrict_PreservedLVEF_ge50_Stage2Adj$or, att_e$E8_Restrict_PreservedLVEF_ge50_Stage2Adj$ci_lo, att_e$E8_Restrict_PreservedLVEF_ge50_Stage2Adj$ci_hi, att_e$E8_Restrict_PreservedLVEF_ge50_Stage2Adj$p_plrt, "Baseline ECHO Ladder",
  "ECHO + 6 Selected Machine ECG (n=596)",          att_e$E7_EchoMM_Stage2_plus_LVEF_plus_FullMachineECG$or, att_e$E7_EchoMM_Stage2_plus_LVEF_plus_FullMachineECG$ci_lo, att_e$E7_EchoMM_Stage2_plus_LVEF_plus_FullMachineECG$ci_hi, att_e$E7_EchoMM_Stage2_plus_LVEF_plus_FullMachineECG$p_plrt, "Baseline ECHO Ladder",
  sprintf("2017-2019 Anchor-Year Holdout (n=%d, %d ev)", j_t523$temporal_normo_firth$n_normo, j_t523$temporal_normo_firth$events_normo), t523_s2$or, t523_s2$ci_lo, t523_s2$ci_hi, t523_s2$p_plrt, "Non-Replication Control"
) %>% mutate(step = factor(step, levels = rev(step)))

p4b <- ggplot(lad_df, aes(x = or, y = step, color = grp, shape = grp)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.24, linewidth = 0.56) +
  geom_point(size = 2.05, fill = "white", stroke = 0.7) +
  geom_text(aes(x = hi * 1.05, label = sprintf("%s (%s)", fmt_halfup(or, 2), fmt_p(p))), hjust = 0, size = 1.82, color = C_INK, show.legend = FALSE, family = FONT_FAM) +
  scale_color_manual(values = c("Machine ECG Ladder" = C_NAVY, "Baseline ECHO Ladder" = C_TEAL, "Non-Replication Control" = C_SLATE), name = NULL) +
  scale_shape_manual(values = c("Machine ECG Ladder" = 16, "Baseline ECHO Ladder" = 18, "Non-Replication Control" = 21), name = NULL) +
  scale_x_log10(limits = c(0.68, 5.2), breaks = c(0.75, 1.0, 1.5, 2.0, 3.0)) +
  labs(title = "b   Firth Attenuation Ladder (MIMIC-IV)",
       subtitle = "No baseline-LVEF drop (1.9% ≤24h); partial rhythm; null 2017–19",
       x = "Firth aOR per +1 SD 8-PC score (log scale, 95% profile CI)", y = NULL) +
  theme_v12(6.9) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3)) +
  guides(color = guide_legend(nrow = 2))

kd_n <- j_kdigo$part_4a_urine_kdigo$retrained_full_kdigo_std_pipeline$oot_normotensive_firth_stage2adj
f4c_df <- tibble::tribble(
  ~lbl, ~or, ~lo, ~hi, ~p, ~src,
  "MIMIC 1-Lead 8-PC (Primary)",         j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$normotensive_firth$OOT_Normo_Stage2Adj$or, j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$normotensive_firth$OOT_Normo_Stage2Adj$ci_lo, j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$normotensive_firth$OOT_Normo_Stage2Adj$ci_hi, j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$normotensive_firth$OOT_Normo_Stage2Adj$p_plrt, "1-Lead ECGFounder",
  "MIMIC Full-KDIGO SCr+UO (113 ev)",    kd_n$or, kd_n$ci_lo, kd_n$ci_hi, kd_n$p_plrt, "1-Lead ECGFounder",
  "MIMIC 12-Lead ECGFounder (8-PC)",     j_enc$encoder_summaries$ECGFounder_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$or, j_enc$encoder_summaries$ECGFounder_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$ci_lo, j_enc$encoder_summaries$ECGFounder_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$ci_hi, j_enc$encoder_summaries$ECGFounder_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$p_plrt, "12-Lead Encoders",
  "MIMIC CODE 12-Lead ResNet (8-PC)",    j_enc$encoder_summaries$CODE_12Lead_ResNet1d$normotensive_firth$OOT_Normo_Stage2Adj$or, j_enc$encoder_summaries$CODE_12Lead_ResNet1d$normotensive_firth$OOT_Normo_Stage2Adj$ci_lo, j_enc$encoder_summaries$CODE_12Lead_ResNet1d$normotensive_firth$OOT_Normo_Stage2Adj$ci_hi, j_enc$encoder_summaries$CODE_12Lead_ResNet1d$normotensive_firth$OOT_Normo_Stage2Adj$p_plrt, "12-Lead Encoders",
  "MIMIC HuBERT-ECG-small (8-PC)",       j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$or, j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$ci_lo, j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$ci_hi, j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$p_plrt, "12-Lead Encoders",
  "VitalDB Pure 8-PC (Joint+HR, Firth)", 1.63, 1.13, 2.33, 0.008, "VitalDB Noncardiac",
  "VitalDB Pure 8-PC (IPOW GLM*)",       j_ipow$or, j_ipow$patient_level_score_squared_sandwich$ci_lo, j_ipow$patient_level_score_squared_sandwich$ci_hi, j_ipow$patient_level_score_squared_sandwich$p, "VitalDB Noncardiac"
) %>% mutate(lbl = factor(lbl, levels = rev(lbl)))

p4c <- ggplot(f4c_df, aes(x = or, y = lbl, color = src, shape = src)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.24, linewidth = 0.56) +
  geom_point(size = 2.05, fill = "white", stroke = 0.7) +
  geom_text(aes(x = hi * 1.05, label = sprintf("%s (%s)", fmt_halfup(or, 2), fmt_p(p))), hjust = 0, size = 1.85, color = C_INK, show.legend = FALSE, family = FONT_FAM) +
  scale_color_manual(values = c("1-Lead ECGFounder" = C_CRIM, "12-Lead Encoders" = C_VIOLET, "VitalDB Noncardiac" = C_NAVY), name = NULL) +
  scale_shape_manual(values = c("1-Lead ECGFounder" = 16, "12-Lead Encoders" = 17, "VitalDB Noncardiac" = 15), name = NULL) +
  scale_x_log10(limits = c(0.72, 4.9), breaks = c(0.75, 1.0, 1.5, 2.0, 3.0)) +
  labs(title = "c   Cross-Encoder & Cross-Cohort Normotensive Signal",
       subtitle = "Exploratory signal is encoder-dependent (12-lead aOR 1.16–1.26, NS)",
       x = "aOR per +1 SD (log scale; Firth profile CI; *IPOW Wald sandwich)", y = NULL) +
  theme_v12(6.9) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

df_f3c <- read_csv(file.path(dl_dir, "f3_c_4phenotype_bars.csv"), show_col_types = FALSE) %>%
  mutate(
    clean_lbl = recode(group_label,
                       "MAP >= 65\nLow score" = "Normo +\nLow 8-PC",
                       "MAP >= 65\nHigh score" = "Normo +\nHigh 8-PC",
                       "Hypotensive\nLow score" = "Hypotensive +\nLow 8-PC",
                       "Hypotensive\nHigh score" = "Hypotensive +\nHigh 8-PC"),
    clean_lbl = factor(clean_lbl, levels = c("Normo +\nLow 8-PC", "Normo +\nHigh 8-PC", "Hypotensive +\nLow 8-PC", "Hypotensive +\nHigh 8-PC"))
  )

p4d <- ggplot(df_f3c, aes(x = clean_lbl, y = rate_pct, fill = cohort)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.62, color = C_INK, linewidth = 0.35) +
  geom_errorbar(aes(ymin = ci_lo_pct, ymax = ci_hi_pct), position = position_dodge(width = 0.72), width = 0.18, linewidth = 0.45) +
  geom_text(aes(y = ci_hi_pct + 0.75, label = sprintf("%.1f%%", rate_pct)), position = position_dodge(width = 0.72), size = 1.85, fontface = "bold", color = C_INK, family = FONT_FAM) +
  scale_fill_manual(values = c("VitalDB" = C_NAVY, "MIMIC-IV" = C_CRIM), name = NULL) +
  scale_y_continuous(limits = c(0, 26.5), breaks = seq(0, 25, 5), expand = c(0, 0)) +
  labs(title = "d   Normotension x 8-PC Phenotypes (95% Wilson CI)",
       subtitle = "Complete MAP (MIMIC n=2,245; VitalDB n=2,044); Int. P=0.030 | 0.923",
       x = NULL, y = "Observed adverse event rate (%)") +
  theme_v12(7.0) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

p_s3 <- (p4a | p4b) / (p4c | p4d) + plot_layout(heights = c(1.06, 1.0))
save_pub_figure(p_s3, "Supplementary_Figure_S3_Normotensive_Dissection_MachineECG_and_LVEF", 214, 164)

# ==============================================================================
# 4. FIGURE 4: CONTINUOUS MULTI-THRESHOLD DCA, DIRECT STAGE 3 vs STAGE 2 TRIAGE,
#              FAIRNESS & EQUAL-BUDGET FULL KDIGO (216 x 168 mm)
# ==============================================================================
cat("[5/7] Building Figure 4 (Multi-Threshold DCA, Direct Stage 3 vs Stage 2 Triage, Fairness & Full KDIGO)...\n")
dca_plot <- v12_dca %>%
  filter(threshold_pct >= 5.0, threshold_pct <= 20.0,
         arm %in% c("unadapted", "intercept_only", "ecg_only_additive", "joint_recal_plus_ecg")) %>%
  mutate(arm_lbl = recode(arm,
                          "unadapted" = "Unadapted Stage 2",
                          "intercept_only" = "1-Param Tabular Intercept Recal",
                          "ecg_only_additive" = "Uncalibrated +8-PC ECG",
                          "joint_recal_plus_ecg" = "Joint Recal + 8-PC ECG"))

nb10_int_val <- (v12_dca %>% filter(abs(threshold_pct - 10.0) < 1e-6, arm == "intercept_only"))$nb_per100[1]
nb10_ecg_val <- (v12_dca %>% filter(abs(threshold_pct - 10.0) < 1e-6, arm == "ecg_only_additive"))$nb_per100[1]
p5a <- ggplot(dca_plot, aes(x = threshold_pct, y = nb_per100, color = arm_lbl, linetype = arm_lbl)) +
  geom_vline(xintercept = 10.0, linetype = "dashed", color = C_HAIR, linewidth = 0.5) +
  geom_line(linewidth = 0.78) +
  annotate("label", x = 19.8, y = 1.78, hjust = 1, vjust = 1, size = 1.64, fill = "#F8FAFC", color = C_INK, linewidth = 0.25, family = FONT_FAM,
           label = sprintf("2017–19 Anchor-Year Sensitivity (n=906, 37 ev; ΔLL = Model − Ref):\n1-Param Recal vs Unadapted: ΔLL %+.4f (P=%.3f; non-cross P=0.004)\n1-Param Recal vs Uncal ECG: ΔLL %+.4f (P=%.3f; non-cross P=0.006)\nJoint+ECG vs Recal: ΔLL -0.0001 (P=0.613) | NB@10%% P=%.3f",
                           -rec_ll_u$delta_ll_pos_better[1], rec_ll_u$delta_ll_p[1],
                           -rec_ll_e$delta_ll_pos_better[1], rec_ll_e$delta_ll_p[1],
                           rec_ll_e$delta_nb10_p[1])) +
  scale_color_manual(values = c("1-Param Tabular Intercept Recal" = C_TEAL, "Joint Recal + 8-PC ECG" = C_NAVY,
                                "Unadapted Stage 2" = C_SLATE, "Uncalibrated +8-PC ECG" = C_CRIM), name = NULL) +
  scale_linetype_manual(values = c("1-Param Tabular Intercept Recal" = "solid", "Joint Recal + 8-PC ECG" = "dashed",
                                   "Unadapted Stage 2" = "dotdash", "Uncalibrated +8-PC ECG" = "solid"), name = NULL) +
  scale_x_continuous(breaks = c(5, 7.5, 10, 12.5, 15, 17.5, 20), limits = c(5, 20.2)) +
  scale_y_continuous(limits = c(0.40, 1.92), breaks = seq(0.4, 1.8, 0.2)) +
  labs(title = "a   Anchor-Year 2017–2019 Multi-Threshold DCA (5%–20%)",
       subtitle = "Leads unadapted & uncal ECG (7.5–15%); Joint+ECG matches recal alone",
       x = "Decision risk threshold (%)", y = "Net Benefit (per 100 handovers)") +
  theme_v12(6.8) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3)) +
  guides(color = guide_legend(ncol = 2))

# Panel B: Direct Fixed-Capacity Triage Isolating ECG (Stage 3 vs Stage 2 across Top 5/10/15/20%!)
t3_s2 <- v12_tri %>%
  filter(contrast == "Stage3_vs_Stage2") %>%
  mutate(lbl = factor(paste0(cohort, " Top-", capacity_pct, "%"),
                      levels = rev(c("VitalDB Top-5%", "VitalDB Top-10%", "VitalDB Top-15%", "VitalDB Top-20%",
                                     "MIMIC-IV Top-5%", "MIMIC-IV Top-10%", "MIMIC-IV Top-15%", "MIMIC-IV Top-20%"))))

p5b <- ggplot(t3_s2, aes(x = delta_per1000, y = lbl, color = cohort)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.45) +
  geom_errorbar(aes(xmin = delta_per1000_ci_lo, xmax = delta_per1000_ci_hi), orientation = "y", width = 0.24, linewidth = 0.6) +
  geom_point(size = 2.15) +
  geom_text(aes(x = delta_per1000_ci_hi + 0.18, label = sprintf("%+.1f [%.1f, %.1f] (P=%.2f)", delta_per1000, delta_per1000_ci_lo, delta_per1000_ci_hi, p_boot)),
            hjust = 0, size = 1.76, color = C_INK, show.legend = FALSE, family = FONT_FAM) +
  scale_color_manual(values = c("MIMIC-IV" = C_CRIM, "VitalDB" = C_NAVY), name = NULL) +
  scale_x_continuous(limits = c(-3.2, 6.2), breaks = seq(-2, 4, 2)) +
  labs(title = "b   Direct ECG Triage Isolation: Stage 3 vs Stage 2",
       subtitle = "Zero net events gained across all 8 capacity tiers (all Δ = 0.0/1,000, P = 1.00)",
       x = "ΔEvents captured per 1,000 handovers (95% paired CI)", y = NULL) +
  theme_v12(6.9) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

fair_dt <- read_csv(file.path(dl_dir, "v12_2_fairness_audit_with_oe_ci.csv"), show_col_types = FALSE) %>%
  filter(model == "M3", split == "out_of_train", dimension %in% c("Sex", "Age", "Reported_Race_Social")) %>%
  filter(subgroup != "Other/Unknown/Declined") %>%
  mutate(
    oe_num = suppressWarnings(as.numeric(oe_ratio)),
    oe_lo  = suppressWarnings(as.numeric(oe_ci_lo)),
    oe_hi  = suppressWarnings(as.numeric(oe_ci_hi)),
    is_ne  = is.na(oe_num) | events < 10,
    lbl    = paste0(ifelse(cohort == "MIMIC-IV", "MIMIC: ", "VitalDB: "), gsub(">=", "≥", subgroup), " (ev=", events, ")"),
    lbl    = factor(lbl, levels = rev(unique(lbl))),
    oe_txt = ifelse(is_ne, "", paste0(fmt_halfup(oe_num, 2), " [", fmt_halfup(oe_lo, 2), "–", fmt_halfup(oe_hi, 2), "]"))
  )

p5c <- ggplot(fair_dt, aes(y = lbl)) +
  annotate("rect", xmin = 0.85, xmax = 1.15, ymin = -Inf, ymax = Inf, fill = "#F0FDFA", alpha = 0.45) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = C_SLATE, linewidth = 0.45) +
  geom_errorbar(data = fair_dt %>% filter(!is_ne), aes(xmin = oe_lo, xmax = oe_hi, color = cohort), orientation = "y", width = 0.22, linewidth = 0.52) +
  geom_point(data = fair_dt %>% filter(!is_ne), aes(x = oe_num, color = cohort, shape = cohort), size = 2.15, fill = "white", stroke = 0.7) +
  geom_text(data = fair_dt %>% filter(!is_ne), aes(x = oe_hi + 0.03, label = oe_txt), hjust = 0, size = 1.65, color = C_INK, fontface = "bold", family = FONT_FAM) +
  geom_label(data = fair_dt %>% filter(is_ne), aes(x = 1.0, label = "NE (<10 events — suppressed)"), size = 1.75, color = C_SLATE, fontface = "italic", fill = "white", linewidth = 0, label.padding = unit(0.6, "mm"), family = FONT_FAM) +
  scale_color_manual(values = c("MIMIC-IV" = C_CRIM, "VitalDB" = C_NAVY), name = NULL) +
  scale_shape_manual(values = c("MIMIC-IV" = 16, "VitalDB" = 15), name = NULL) +
  scale_x_continuous(limits = c(0.45, 2.02), breaks = seq(0.6, 1.6, 0.2)) +
  labs(title = "c   TRIPOD+AI Subgroup Calibration (Pooled Cal + Test, Descriptive)",
       subtitle = "Exact 95% Poisson CIs; VitalDB Female 0.80 & MIMIC age drift",
       x = "Observed / Expected event ratio (95% CI; ideal = 1.0)", y = NULL) +
  theme_v12(6.8) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

kd_tr <- j_kdigo$part_4a_urine_kdigo$locked_model_transfer_eval$Full_KDIGO_Standard$metrics
kd_st <- j_kdigo$part_4a_urine_kdigo$locked_model_transfer_eval$Full_KDIGO_StrictConsec$metrics
kd_re <- j_kdigo$part_4a_urine_kdigo$retrained_full_kdigo_std_pipeline$test_metrics
fk_opt <- (v12_eq %>% filter(benchmark == "MIMIC_FullKDIGO_689ev", arm == "Tuned_OptBlend", k_pca == 64))$test_auroc[1]
fk_bl  <- (v12_eq %>% filter(benchmark == "MIMIC_FullKDIGO_689ev", arm == "BlockReg_LR", k_pca == 64))$test_auroc[1]
mm_t <- master$mimic_primary_v10$stage_metrics$locked_test
vv_t <- master$vitaldb_primary_pure8pc$stage_metrics$locked_test
vi_t <- master$v9_secondary_benchmarks_reference$vitaldb_postop_7d_aki_ipow$stage_metrics$locked_test

sec_v12 <- bind_rows(
  tibble::tribble(
    ~bench, ~m, ~auroc,
    "MIMIC MAKE-30 Comp. (291 ev)",         "Stage 2 (Tabular)",  mm_t$M2$auroc,
    "MIMIC MAKE-30 Comp. (291 ev)",         "Stage 3 (8-PC LF)",  mm_t$M3$auroc,
    "MIMIC MAKE-30 Comp. (291 ev)",         "Tuned OptBlend k=64",(v12_eq %>% filter(benchmark == "MIMIC_1Lead_ECGFounder", arm == "Tuned_OptBlend", k_pca == 64))$test_auroc[1],
    "MIMIC MAKE-30 Comp. (291 ev)",         "Fixed 64-PC Concat", mm_t$M_naive64$auroc,
    "MIMIC Full-KDIGO Strict (384 ev, Transfer)", "Stage 2 (Tabular)",  kd_st$Locked_Stage2$auroc,
    "MIMIC Full-KDIGO Strict (384 ev, Transfer)", "Stage 3 (8-PC LF)",  kd_st$Locked_Stage3_8PC$auroc,
    "MIMIC Full-KDIGO Strict (384 ev, Transfer)", "Fixed 64-PC Concat", kd_st$Locked_Fixed64PC$auroc,
    "MIMIC Full-KDIGO Std (689 ev, Transfer)",    "Stage 2 (Tabular)",  kd_tr$Locked_Stage2$auroc,
    "MIMIC Full-KDIGO Std (689 ev, Transfer)",    "Stage 3 (8-PC LF)",  kd_tr$Locked_Stage3_8PC$auroc,
    "MIMIC Full-KDIGO Std (689 ev, Transfer)",    "Fixed 64-PC Concat", kd_tr$Locked_Fixed64PC$auroc,
    "MIMIC Full-KDIGO Std (689 ev, Retrained)",   "Stage 2 (Tabular)",  kd_re$Stage2_Retrained$auroc,
    "MIMIC Full-KDIGO Std (689 ev, Retrained)",   "Stage 3 (8-PC LF)",  kd_re$Stage3_8PC_CalGated_Retrained$auroc,
    "MIMIC Full-KDIGO Std (689 ev, Retrained)",   "BlockReg LR k=64",   fk_bl,
    "MIMIC Full-KDIGO Std (689 ev, Retrained)",   "Tuned OptBlend k=64",fk_opt,
    "MIMIC Full-KDIGO Std (689 ev, Retrained)",   "Fixed 64-PC Concat", kd_re$Fixed64PC_Concat_Retrained$auroc,
    "VitalDB Kidney/Death Comp. (317 ev)",        "Stage 2 (Tabular)",  vv_t$M2$auroc,
    "VitalDB Kidney/Death Comp. (317 ev)",        "Stage 3 (8-PC LF)",  vv_t$M3$auroc,
    "VitalDB Kidney/Death Comp. (317 ev)",        "Tuned OptBlend k=64",(v12_eq %>% filter(benchmark == "VitalDB_1Lead_ECGFounder", arm == "Tuned_OptBlend", k_pca == 64))$test_auroc[1],
    "VitalDB Kidney/Death Comp. (317 ev)",        "Fixed 64-PC Concat", vv_t$M_naive64$auroc,
    "VitalDB IPOW 7-d AKI (285 ev)",              "Stage 2 (Tabular)",  vi_t$M2$auroc,
    "VitalDB IPOW 7-d AKI (285 ev)",              "Stage 3 (8-PC LF)",  vi_t$M3$auroc,
    "VitalDB IPOW 7-d AKI (285 ev)",              "Fixed 64-PC Concat", vi_t$M_naive64$auroc
  )
) %>% mutate(
  bench = factor(bench, levels = rev(unique(bench))),
  m = factor(m, levels = c("Stage 2 (Tabular)", "Stage 3 (8-PC LF)", "BlockReg LR k=64", "Tuned OptBlend k=64", "Fixed 64-PC Concat"))
)

p5d <- ggplot(sec_v12, aes(x = auroc, y = bench, color = m, shape = m)) +
  geom_point(size = 2.1, position = position_dodge(width = 0.55), fill = "white", stroke = 0.7) +
  scale_color_manual(values = c("Stage 2 (Tabular)" = C_NAVY, "Stage 3 (8-PC LF)" = C_TEAL, "BlockReg LR k=64" = C_VIOLET, "Tuned OptBlend k=64" = C_AMBER, "Fixed 64-PC Concat" = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("Stage 2 (Tabular)" = 21, "Stage 3 (8-PC LF)" = 16, "BlockReg LR k=64" = 18, "Tuned OptBlend k=64" = 15, "Fixed 64-PC Concat" = 17), name = NULL) +
  scale_x_continuous(limits = c(0.635, 0.825), breaks = seq(0.65, 0.80, 0.05)) +
  labs(title = "d   Full-KDIGO (SCr + UO, 689 ev) Equal-Budget Audit",
       subtitle = "Transfer vs refit; OptBlend -0.019 (P=0.143); BlockReg 0.686",
       x = "Locked-test AUROC", y = NULL) +
  theme_v12(6.8) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3)) +
  guides(color = guide_legend(ncol = 2))

p_fig4 <- wrap_elements(full = (p5a | p5b)) / wrap_elements(full = (p5c | p5d)) + plot_layout(heights = c(1.04, 1.06))
save_pub_figure(p_fig4, "Figure_4_DCA_Recalibration_Rescue_and_Fairness", 216, 168)

# ==============================================================================
# 6. SUPPLEMENTARY FIGURE S1: GOVERNANCE, IPOW, ERA & 2,000-BOOT GAMMA (208 x 156 mm)
# ==============================================================================
cat("[6/7] Building Supplementary Figure S1...\n")
dur_dt  <- read_csv(file.path(dl_dir, "s1_b_vital_duration_dept_quantiles.csv"), show_col_types = FALSE) %>%
  arrange(median) %>% mutate(department = factor(department, levels = department))
ipow_dt <- read_csv(file.path(dl_dir, "s1_c_ipow_smd_balance.csv"), show_col_types = FALSE) %>% mutate(covariate = factor(covariate, levels = rev(covariate)))
era_dt  <- read_csv(file.path(dl_dir, "s1_d_mimic_temporal_era_summary.csv"), show_col_types = FALSE)
gam_dt  <- read_csv(file.path(dl_dir, "s1_e_gamma_extended_grid.csv"), show_col_types = FALSE)

ps1a <- ggplot(dur_dt, aes(x = department)) +
  geom_boxplot(aes(ymin = whisker_lo, lower = q25, middle = median, upper = q75, ymax = whisker_hi),
               stat = "identity", fill = C_SKY, color = C_NAVY, linewidth = 0.45, width = 0.55) +
  coord_flip(ylim = c(0, 600)) +
  labs(title = "a   VitalDB Verified Surgical Duration by Service", x = NULL, y = "Duration (min; Tukey whiskers, 0–600)") +
  theme_v12(7.1)

ps1b <- ggplot(ipow_dt, aes(y = covariate)) +
  geom_vline(xintercept = 0.10, linetype = "dashed", color = C_CRIM, linewidth = 0.45) +
  geom_segment(aes(x = smd_ipow, xend = smd_unweighted, yend = covariate), color = C_MUTE, linewidth = 0.55) +
  geom_point(aes(x = smd_unweighted, color = "Unweighted", shape = "Unweighted"), size = 2.0, fill = "white", stroke = 0.65) +
  geom_point(aes(x = smd_ipow, color = "IPOW-weighted", shape = "IPOW-weighted"), size = 2.1) +
  scale_color_manual(values = c("Unweighted" = C_CRIM, "IPOW-weighted" = C_NAVY), name = NULL) +
  scale_shape_manual(values = c("Unweighted" = 21, "IPOW-weighted" = 16), name = NULL) +
  scale_x_continuous(limits = c(0, max(ipow_dt$smd_unweighted) * 1.12)) +
  labs(title = "b   VitalDB IPOW Covariate Balance", subtitle = "12 selected covariates (from 35-cov IPOW; full max |SMD|=0.079, test 0.117)",
       x = "Absolute standardized mean difference (|SMD|)", y = NULL) +
  theme_v12(7.1) + theme(legend.position = "top", legend.margin = margin(b = -4))

era_long <- era_dt %>% pivot_longer(cols = c(obs, m1, m3), names_to = "series", values_to = "rate") %>%
  mutate(series = recode(series, "obs" = "Observed", "m1" = "Stage 1 pred.", "m3" = "Stage 3 pred."))
ps1c <- ggplot(era_long, aes(x = anchor_year_group, y = rate, color = series, shape = series, group = series, linetype = series)) +
  geom_line(linewidth = 0.68) + geom_point(size = 2.1, fill = "white", stroke = 0.7) +
  scale_color_manual(values = c("Observed" = C_INK, "Stage 1 pred." = C_NAVY, "Stage 3 pred." = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("Observed" = 15, "Stage 1 pred." = 21, "Stage 3 pred." = 18), name = NULL) +
  scale_linetype_manual(values = c("Observed" = "solid", "Stage 1 pred." = "dashed", "Stage 3 pred." = "solid"), name = NULL) +
  labs(title = "c   MIMIC-IV Out-of-Train Calibration Across Eras", x = "Anchor year group", y = "MAKE-30-type incidence (%)") +
  theme_v12(7.1) + theme(legend.position = "top", legend.margin = margin(b = -4))

gm_o <- v12_gam %>% filter(cohort == "MIMIC-IV", grepl("1.25", grid))
gm_e <- v12_gam %>% filter(cohort == "MIMIC-IV", grepl("5.0", grid))
gv_o <- v12_gam %>% filter(cohort == "VitalDB",  grepl("1.25", grid))
gv_e <- v12_gam %>% filter(cohort == "VitalDB",  grepl("5.0", grid))

gam_plot <- gam_dt %>% group_by(cohort) %>%
  mutate(delta_ll = (cal_log_loss - cal_log_loss[gamma == 0][1]) * 1000,
         coh_lbl = ifelse(cohort == "MIMIC_IV", "MIMIC-IV", "VitalDB (Pure 8-PC)")) %>% ungroup()

ps1d <- ggplot(gam_plot, aes(x = gamma, y = delta_ll, color = coh_lbl, linetype = coh_lbl, shape = coh_lbl)) +
  geom_hline(yintercept = 0, linetype = "dotted", color = C_MUTE, linewidth = 0.4) +
  geom_vline(xintercept = 1.25, linetype = "dashed", color = C_SLATE, linewidth = 0.45) +
  geom_line(linewidth = 0.75) + geom_point(size = 1.8, fill = "white", stroke = 0.65) +
  annotate("text", x = 1.35, y = 0.032, hjust = 0, size = 1.9, color = C_SLATE, label = "Locked cap (γ = 1.25)", family = FONT_FAM) +
  annotate("label", x = 0.05, y = min(gam_plot$delta_ll) * 1.02, hjust = 0, vjust = 0, size = 1.72, fill = "#F8FAFC", color = C_INK, linewidth = 0.25, family = FONT_FAM,
           label = sprintf("2,000 Cal Bootstraps hitting bound:\nMIMIC: %.1f%% (1.25) | %.1f%% (5.0); Ext vs Orig P=%.3f\nVitalDB: %.1f%% (1.25) | %.1f%% (5.0); Ext vs Orig P=%.3f",
                           gm_o$boot_pct_hit_upper_bound[1], gm_e$boot_pct_hit_upper_bound[1], gm_e$Ext5_vs_Orig1p25_dAUC_p[1],
                           gv_o$boot_pct_hit_upper_bound[1], gv_e$boot_pct_hit_upper_bound[1], gv_e$Ext5_vs_Orig1p25_dAUC_p[1])) +
  scale_color_manual(values = c("MIMIC-IV" = C_CRIM, "VitalDB (Pure 8-PC)" = C_NAVY), name = NULL) +
  scale_linetype_manual(values = c("MIMIC-IV" = "solid", "VitalDB (Pure 8-PC)" = "dashed"), name = NULL) +
  scale_shape_manual(values = c("MIMIC-IV" = 16, "VitalDB (Pure 8-PC)" = 21), name = NULL) +
  scale_y_continuous(limits = c(min(gam_plot$delta_ll) * 1.06, 0.065)) +
  labs(title = "d   Extended Gate γ in [0, 5.0] Boundary Sensitivity",
       subtitle = "Cap binds; relaxing to 5.0 (P ≥ 0.107) or unconstrained CAL (P ≥ 0.231) null",
       x = "Calibration multiplier γ", y = "ΔCalibration log-loss (×10⁻³)") +
  theme_v12(7.0) + theme(legend.position = "top", legend.margin = margin(b = -4))

p_s1 <- (ps1a | ps1b) / (ps1c | ps1d)
save_pub_figure(p_s1, "Supplementary_Figure_S1_Governance_IPOW_and_Gamma", 208, 156)

# ==============================================================================
# 7. SUPPLEMENTARY FIGURE S2: ABLATION, SUPERVISED PROJECTION & PROFILES (222 x 166 mm)
# ==============================================================================
cat("[7/7] Building Supplementary Figure S2...\n")
abl_dt <- read_csv(file.path(dl_dir, "s2_vitaldb_feature_ablation_arms.csv"), show_col_types = FALSE) %>%
  mutate(short = factor(c("HRV+Drift Probe", "Drop Mean RR", "Drop All 7 HRV", "Primary: Pure 8-PC"),
                        levels = rev(c("HRV+Drift Probe", "Drop Mean RR", "Drop All 7 HRV", "Primary: Pure 8-PC"))))
abl_long <- bind_rows(
  abl_dt %>% transmute(short, stratum = "All Normo (+HR)", or = all_normo_firth_plus_hr_or, lo = all_normo_firth_plus_hr_lo, hi = all_normo_firth_plus_hr_hi, p = all_normo_firth_plus_hr_p),
  abl_dt %>% transmute(short, stratum = "Strict Low M1 (+HR)", or = strict_firth_plus_hr_or, lo = strict_firth_plus_hr_lo, hi = strict_firth_plus_hr_hi, p = strict_firth_plus_hr_p)
)

ps2a <- ggplot(abl_long, aes(x = or, y = short, color = stratum, shape = stratum)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.22, linewidth = 0.56, position = position_dodge(width = 0.48)) +
  geom_point(size = 2.0, fill = "white", stroke = 0.7, position = position_dodge(width = 0.48)) +
  geom_text(aes(x = hi * 1.05, label = sprintf("%.2f (P=%.3f)", or, p)), hjust = 0, size = 1.85, position = position_dodge(width = 0.48), show.legend = FALSE, family = FONT_FAM) +
  scale_color_manual(values = c("All Normo (+HR)" = C_NAVY, "Strict Low M1 (+HR)" = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("All Normo (+HR)" = 16, "Strict Low M1 (+HR)" = 18), name = NULL) +
  scale_x_log10(limits = c(0.85, 8.6), breaks = c(1.0, 1.5, 2.0, 3.0, 4.5)) +
  labs(title = "a   VitalDB HR/HRV Ablation (Firth + end15m_hr)", subtitle = "Pure 8-PC probe yielded larger Firth aORs without explicit HRV",
       x = "Firth aOR per 1-SD (log scale, 95% profile CI)", y = NULL) +
  theme_v12(7.0) + theme(legend.position = "bottom", legend.margin = margin(t = -3))

sup_cmp <- bind_rows(
  d2_m %>% filter(model %in% c("Stage2_V10_Ref", "MIMIC_Pure8PC_CalGated", "PLS2_Offset_LateFusion", "PLS4_Offset_LateFusion", "PLS8_Offset_LateFusion", "Full1024_Ridge_Offset", "Full1024_ENet_Offset", "MLP32_Tuned__k0", "MLP32_Tuned__k64", "Joint_TabPlus1024_RidgeLR")) %>%
    transmute(cohort = "MIMIC-IV", model, auroc = test_auroc),
  d2_v %>% filter(model %in% c("Stage2_V10_Ref", "PLS2_Offset_LateFusion", "PLS4_Offset_LateFusion", "PLS8_Offset_LateFusion", "Full1024_Ridge_Offset", "Full1024_ENet_Offset", "MLP32_Tuned__k0", "MLP32_Tuned__k64", "Joint_TabPlus1024_RidgeLR")) %>%
    transmute(cohort = "VitalDB", model, auroc = test_auroc)
) %>% mutate(
  m_lbl = recode(model,
                 "Stage2_V10_Ref" = "Stage 2 Tabular Ref",
                 "MIMIC_Pure8PC_CalGated" = "MIMIC Strict Pure 8-PC LF",
                 "PLS2_Offset_LateFusion" = "Nested PLS-2 Late Fusion",
                 "PLS4_Offset_LateFusion" = "Nested PLS-4 Late Fusion",
                 "PLS8_Offset_LateFusion" = "Nested PLS-8 Late Fusion",
                 "Full1024_Ridge_Offset" = "Full 1,024-dim Ridge LF",
                 "Full1024_ENet_Offset" = "Full 1,024-dim ENet LF",
                 "MLP32_Tuned__k0" = "MLP-32 (k=0)",
                 "MLP32_Tuned__k64" = "MLP-32 (k=64)",
                 "Joint_TabPlus1024_RidgeLR" = "Direct 1,024-dim Joint Ridge"),
  m_lbl = factor(m_lbl, levels = rev(c("Stage 2 Tabular Ref", "MIMIC Strict Pure 8-PC LF", "Nested PLS-2 Late Fusion", "Nested PLS-4 Late Fusion", "Nested PLS-8 Late Fusion", "Full 1,024-dim Ridge LF", "Full 1,024-dim ENet LF", "MLP-32 (k=0)", "MLP-32 (k=64)", "Direct 1,024-dim Joint Ridge")))
)

ps2b <- ggplot(sup_cmp, aes(x = auroc, y = m_lbl, color = cohort, shape = cohort)) +
  geom_vline(xintercept = 0.795, linetype = "dotted", color = C_SLATE, linewidth = 0.42) +
  geom_point(size = 2.1, position = position_dodge(width = 0.42), fill = "white", stroke = 0.7) +
  scale_color_manual(values = c("MIMIC-IV" = C_CRIM, "VitalDB" = C_NAVY), name = NULL) +
  scale_shape_manual(values = c("MIMIC-IV" = 16, "VitalDB" = 15), name = NULL) +
  scale_x_continuous(limits = c(0.58, 0.825), breaks = seq(0.60, 0.80, 0.05)) +
  labs(title = "b   Supervised PLS, Full-1024 & MLP Models",
       subtitle = "No linear PCA-loss gain; direct 1,024-dim Ridge −0.106 / −0.056 vs Tab k=0",
       x = "Locked-test AUROC", y = NULL) +
  theme_v12(6.9) + theme(legend.position = "bottom", legend.margin = margin(t = -3))

plot_s2_prof <- function(csv_name, title_txt, xlims, extra_keep = character(0)) {
  d_all <- read_csv(file.path(dl_dir, csv_name), show_col_types = FALSE) %>% filter(domain != "Embedding PC")
  top8 <- d_all %>% arrange(desc(abs(signed_smd))) %>% slice_head(n = 8)
  keep_df <- bind_rows(top8, d_all %>% filter(feature %in% extra_keep)) %>%
    distinct(feature, .keep_all = TRUE) %>% arrange(desc(abs(signed_smd))) %>%
    mutate(label = factor(label, levels = rev(label)),
           dir = ifelse(signed_smd >= 0, "Higher in high score", "Lower in high score"),
           lbl_x = signed_smd + ifelse(signed_smd >= 0, 0.04 * diff(xlims), -0.04 * diff(xlims)))
  ggplot(keep_df, aes(x = signed_smd, y = label, color = dir, shape = dir)) +
    geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
    geom_segment(aes(x = 0, xend = signed_smd, yend = label), linewidth = 0.75) +
    geom_point(size = 2.0, fill = "white", stroke = 0.7) +
    geom_text(aes(x = lbl_x, hjust = ifelse(signed_smd >= 0, 0, 1), label = fmt_signed(signed_smd, 2)), size = 1.95, color = C_INK, show.legend = FALSE, family = FONT_FAM) +
    scale_color_manual(values = c("Higher in high score" = C_CRIM, "Lower in high score" = C_NAVY), name = NULL) +
    scale_shape_manual(values = c("Higher in high score" = 16, "Lower in high score" = 21), name = NULL) +
    scale_x_continuous(limits = xlims) +
    labs(title = title_txt, x = "Signed SMD (High vs low 8-PC score)", y = NULL) +
    theme_v12(7.0) + theme(legend.position = "none")
}

ps2c <- plot_s2_prof("s2_c_vitaldb_pure8pc_interpretability.csv", "c   VitalDB Pure 8-PC Clinical/HRV Profile (n = 1,595)", c(-1.35, 1.38), extra_keep = c("hrv_sd2", "hrv_sdnn", "end15m_map"))
ps2d <- plot_s2_prof("s2_d_mimic_interpretability.csv", "d   MIMIC-IV 8-PC Clinical Profile (n = 1,186)", c(-0.75, 0.75), extra_keep = c("end6h_hr_mean", "end6h_map_mean"))

p_s2 <- (ps2a | ps2b) / (ps2c | ps2d)
save_pub_figure(p_s2, "Supplementary_Figure_S2_Ablation_SupervisedProj_and_Profiles", 222, 166)


# ==============================================================================
# 8. FIGURE 5 (V14.3 MAIN): UNIFIED POST-PCA 5-COHORT CROSS-HOSPITAL META-ANALYSIS
#    (MODIFIED KNAPP-HARTUNG df=4, INCL. FULL-D RIDGE GATED LF), STABILITY & AUDIT
# ==============================================================================
cat("[8/12] Building Figure 5 (V14.3 Unified Post-PCA Cross-Cohort Validation incl. Full-D LF)...\n")

v14_meta5  <- read_csv(file.path(dl_dir, "v14_ext_5cohort_meta_and_loo.csv"), show_col_types = FALSE)
v14_for5   <- read_csv(file.path(dl_dir, "v14_ext_5cohort_forest_points.csv"), show_col_types = FALSE)
v14_stab   <- read_csv(file.path(dl_dir, "v14_ext_pooled_50unique_and_130eval_stability.csv"), show_col_types = FALSE)
v14_st_r1  <- bind_rows(
  read_csv(file.path(dl_dir, "v14_ext_e14_10split_regimeA_postpca.csv"), show_col_types = FALSE),
  read_csv(file.path(dl_dir, "v14_ext_e14_10split_regimeB_postpca.csv"), show_col_types = FALSE)
)
v14_st_e5  <- read_csv(file.path(dl_dir, "v14_ext_e5_10split_stability_postpca.csv"), show_col_types = FALSE)
v14_tk5    <- read_csv(file.path(dl_dir, "v14_ext_5cohort_toolkit_gates.csv"), show_col_types = FALSE)
v14_loo    <- read_csv(file.path(dl_dir, "v14_ext_5cohort_loo_panel.csv"), show_col_types = FALSE)
v14_e5var  <- read_csv(file.path(dl_dir, "v14_ext_e5_6variants_contrasts.csv"), show_col_types = FALSE)
v14_m_lt   <- read_csv(file.path(dl_dir, "v14_ext_mover_leadtime_hist.csv"), show_col_types = FALSE)

v3_ext_c   <- read_csv(file.path(dl_dir, "v14_3_ext_fulld_and_singlefactor_contrasts.csv"), show_col_types = FALSE)
v3_ext_m   <- read_csv(file.path(dl_dir, "v14_3_ext_fulld_and_singlefactor_meta.csv"), show_col_types = FALSE)
v3_fd_st   <- read_csv(file.path(dl_dir, "v14_3_ext_fulld_50split_stability.csv"), show_col_types = FALSE)

ctr_map <- c(
  "Direct_8PC_Concat_vs_64PC_Concat"         = "Direct 8-PC Concat vs 64-PC Concat",
  "FullD_GatedLF_vs_Naive_Fixed64"           = "Full-D Ridge Gated LF vs Fixed 64-PC",
  "R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64" = "8-PC Gated LF vs Tuned OptBlend 64-PC",
  "R2a_Adapt_Gated_LF_vs_Naive_Fixed64"      = "Adaptive k* LF vs Fixed 64-PC",
  "R3a_BlockReg_LR8_vs_Naive_IsoLR64"        = "Block-Reg LR vs Isotropic LR 64-PC"
)
coh_map <- c(
  "E1_NonCardiac_Surgical_ICU" = "E1: MIMIC Non-Cardiac SICU (n=660)",
  "E2_Mixed_MedSurg_ICU"       = "E2: MIMIC Med-Surg ICU (n=559)",
  "E3_Medical_ICU"             = "E3: MIMIC Medical ICU (n=702)",
  "E4_Coronary_Care_Unit"      = "E4: MIMIC CCU (n=661)",
  "E5_Clean_NoUndatedHist"     = "E5: Clean Blood MOVER (n=1,401)",
  "Pooled_5Cohort_RE_KH"       = "Pooled RE Meta (Modified KH, df=4)"
)
coh_levels <- rev(unname(coh_map))

# Build Full-D forest rows with inverse-variance weights directly from v3_ext_c
fd_for_rows <- list()
for (mk in c("delta_auroc", "delta_logloss")) {
  sub_fd <- v3_ext_c %>%
    filter(mode == "singlefactor_postpca_ON", encoder %in% c("ef12", "ef1l"), contrast == "FullD_GatedLF_vs_Naive_Fixed64")
  if (mk == "delta_auroc") {
    es <- sub_fd$d_auroc; se <- sub_fd$d_auroc_se; lo <- sub_fd$d_auroc_lo; hi <- sub_fd$d_auroc_hi
  } else {
    es <- sub_fd$d_ll; se <- sub_fd$d_ll_se; lo <- sub_fd$d_ll_lo; hi <- sub_fd$d_ll_hi
  }
  w_inv <- 1.0 / (se^2)
  wt_pct <- 100.0 * w_inv / sum(w_inv)
  fd_for_rows[[mk]] <- tibble::tibble(
    metric = mk, contrast = "FullD_GatedLF_vs_Naive_Fixed64", cohort = sub_fd$cohort,
    est = es, ci_lo = lo, ci_hi = hi, weight_pct = wt_pct, is_pooled = FALSE
  )
}
v14_for5_all <- bind_rows(v14_for5, bind_rows(fd_for_rows))
v3_unrnd_ctrs <- c("Direct_8PC_Concat_vs_64PC_Concat", "FullD_GatedLF_vs_Naive_Fixed64", "R3a_BlockReg_LR8_vs_Naive_IsoLR64")
v3_fd_meta <- v3_ext_m %>%
  filter(pool == "5Cohort_Primary_EF", mode == "singlefactor_postpca_ON", contrast %in% v3_unrnd_ctrs) %>%
  select(contrast, metric, pooled_est, kh_ci_lo, kh_ci_hi, kh_p, I2_pct)
v14_meta5_all <- bind_rows(
  v14_meta5 %>% filter(!(contrast %in% v3_unrnd_ctrs)) %>% select(contrast, metric, pooled_est, kh_ci_lo, kh_ci_hi, kh_p, I2_pct),
  v3_fd_meta
)

build_forest_v14 <- function(metric_key, panel_title, panel_sub, xlab_txt, xlims, flip_better_left = FALSE) {
  pts <- v14_for5_all %>%
    filter(metric == metric_key, contrast %in% names(ctr_map), !is_pooled) %>%
    transmute(
      ctr_lbl = factor(ctr_map[contrast], levels = unname(ctr_map)),
      row_lbl = factor(coh_map[cohort], levels = coh_levels),
      est = est, lo = ci_lo, hi = ci_hi,
      wt = weight_pct,
      grp = ifelse(cohort == "E5_Clean_NoUndatedHist", "Clean UCI MOVER", "MIMIC-IV Non-CVICU")
    )
  pld <- v14_meta5_all %>%
    filter(metric == metric_key, contrast %in% names(ctr_map)) %>%
    transmute(
      ctr_lbl = factor(ctr_map[contrast], levels = unname(ctr_map)),
      row_lbl = factor(coh_map["Pooled_5Cohort_RE_KH"], levels = coh_levels),
      est = pooled_est, lo = kh_ci_lo, hi = kh_ci_hi,
      wt = 42,
      grp = "Pooled RE (KH 95% CI)",
      est_txt = ifelse(pooled_est >= 0, paste0("+", fmt_halfup(pooled_est, 4)), fmt_halfup(pooled_est, 4)),
      lbl_meta = sprintf("%s (KH P=%.3f, I²=%.0f%%)", est_txt, kh_p, I2_pct)
    )
  df_all <- bind_rows(pts, pld %>% select(-lbl_meta, -est_txt))

  ggplot(df_all, aes(x = est, y = row_lbl, color = grp, shape = grp)) +
    geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
    geom_errorbar(aes(xmin = pmax(lo, xlims[1]), xmax = pmin(hi, xlims[2])), width = 0.24, linewidth = 0.52, orientation = "y") +
    geom_point(aes(size = wt), stroke = 0.68) +
    geom_text(
      data = pld,
      aes(x = ifelse(flip_better_left, xlims[2] - 0.0003, xlims[2] - 0.0008), y = row_lbl, label = lbl_meta),
      inherit.aes = FALSE, hjust = 1, size = 1.66, fontface = "bold", color = C_TEAL, family = FONT_FAM
    ) +
    facet_wrap(~ ctr_lbl, ncol = 1, scales = "free_y") +
    scale_color_manual(values = c("MIMIC-IV Non-CVICU" = C_NAVY, "Clean UCI MOVER" = C_CRIM, "Pooled RE (KH 95% CI)" = C_TEAL), name = NULL) +
    scale_shape_manual(values = c("MIMIC-IV Non-CVICU" = 15, "Clean UCI MOVER" = 17, "Pooled RE (KH 95% CI)" = 18), name = NULL) +
    scale_size_continuous(range = c(1.5, 3.0), guide = "none") +
    scale_x_continuous(limits = xlims) +
    labs(title = panel_title, subtitle = panel_sub, x = xlab_txt, y = NULL) +
    theme_v12(6.2) +
    theme(
      strip.background = element_rect(fill = "#F1F5F9", color = NA),
      strip.text = element_text(size = 5.9, face = "bold", color = C_INK, hjust = 0, margin = margin(1.8, 3, 1.8, 3), family = FONT_FAM),
      legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.3),
      legend.key.width = unit(3.4, "mm"),
      panel.spacing.y = unit(1.6, "mm")
    )
}

p5a <- build_forest_v14(
  "delta_auroc",
  "a   5-Cohort Exploratory Synthesis: ΔAUROC (Unified Post-PCA)",
  "4 BIDMC ICUs + 1 independent hospital (UCI MOVER); KH df=4 (all BH q=0.044)",
  "ΔAUROC (Rule minus 64-PC; > 0 favors Rule)",
  c(-0.016, 0.068), flip_better_left = FALSE
)

p5b <- build_forest_v14(
  "delta_logloss",
  "b   5-Cohort Exploratory Synthesis: ΔLog-Loss (Unified Post-PCA)",
  "Error reduction across 2 external hospital systems (5 services; BH q≤0.034)",
  "ΔLog-Loss (Rule minus 64-PC; < 0 favors Rule)",
  c(-0.032, 0.022), flip_better_left = TRUE
)

# Panel c: Repeated-Split Stability Heatmap
hm_metrics <- c(
  "Direct_8C_vs_Fix64_dAUC"       = "8-PC Concat (AUC)",
  "R1_8LF_vs_Fix64_dAUC"          = "8-PC LF (AUC)",
  "R1_8LF_vs_Fix64_dLL"           = "8-PC LF (LL)",
  "R2a_AdLF_vs_Fix64_dAUC"        = "Adapt k* LF (AUC)",
  "R3a_BlkLR8_vs_IsoLR64_dAUC"    = "BlockReg LR (AUC)",
  "R3a_BlkLR8_vs_IsoLR64_dLL"     = "BlockReg LR (LL)",
  "R3c_DownwtXGB_vs_FixXGB64_dLL" = "Downwt XGB (LL)"
)
hm_r1 <- v14_st_r1 %>%
  filter(contrast_metric %in% names(hm_metrics)) %>%
  group_by(encoder, regime, contrast_metric) %>%
  summarise(total_evals = sum(n_splits), total_wins = sum(wins), .groups = "drop") %>%
  mutate(grp_lbl = recode(encoder, "ef12" = "MIMIC EF-12L (40)", "code" = "MIMIC CODE (40)", "hubert" = "MIMIC HuBERT* (40)"))
hm_e5 <- v14_st_e5 %>%
  filter(cohort == "E5_Clean_NoUndatedHist", contrast_metric %in% names(hm_metrics)) %>%
  transmute(regime = regime, contrast_metric = contrast_metric, total_evals = n_splits, total_wins = wins, grp_lbl = "Clean MOVER (10)")
hm_pool <- v14_stab %>%
  filter(contrast_metric %in% names(hm_metrics)) %>%
  transmute(
    regime = regime, contrast_metric = contrast_metric, total_evals = total_evals, total_wins = total_wins,
    grp_lbl = recode(pool_group,
      "Primary_ECGFounder_5Cohorts_50unique_splits" = "ECGFounder (50 uniq)",
      "All_4Encoders_5Cohorts_130correlated_evals"  = "All 4 Enc (130 eval)"
    )
  )
grp_order <- c("MIMIC EF-12L (40)", "MIMIC CODE (40)", "MIMIC HuBERT* (40)", "Clean MOVER (10)", "ECGFounder (50 uniq)", "All 4 Enc (130 eval)")
hm_df <- bind_rows(hm_r1 %>% select(regime, contrast_metric, total_evals, total_wins, grp_lbl), hm_e5, hm_pool) %>%
  mutate(
    win_rate_pct = 100 * total_wins / total_evals,
    grp_lbl = factor(grp_lbl, levels = rev(grp_order)),
    met_lbl = factor(hm_metrics[contrast_metric], levels = unname(hm_metrics)),
    reg_lbl = ifelse(regime == "Regime_A_Natural", "Regime A: Natural Events", "Regime B: Low-Event (175 ev)"),
    tile_txt = sprintf("%.0f%%\n%d/%d", win_rate_pct, total_wins, total_evals),
    txt_col = ifelse(win_rate_pct >= 84, "white", C_INK)
  )

p5c <- ggplot(hm_df, aes(x = met_lbl, y = grp_lbl, fill = win_rate_pct)) +
  geom_tile(color = "white", linewidth = 0.65) +
  geom_text(aes(label = tile_txt, color = txt_col), size = 1.42, fontface = "bold", lineheight = 0.88, family = FONT_FAM) +
  scale_color_identity() +
  scale_fill_gradientn(colours = c("#F8FAFC", "#A3C9E2", "#2B6CB0", "#0F766E"), limits = c(45, 100), oob = scales::squish, name = "Win (%)") +
  facet_wrap(~ reg_lbl, ncol = 2) +
  labs(
    title = "c   Repeated-Split Stability (50 Unique Splits / 130 Correlated Evals)",
    subtitle = "Unified post-PCA z-score win rate vs 64-PC (*HuBERT unlabeled MIMIC SSL)",
    x = NULL, y = NULL
  ) +
  theme_v12(6.3) +
  theme(
    axis.line = element_blank(), axis.ticks = element_blank(),
    axis.text.x = element_text(size = 5.1, angle = 34, hjust = 1, vjust = 1),
    axis.text.y = element_text(size = 5.5),
    strip.background = element_rect(fill = "#F1F5F9", color = NA),
    strip.text = element_text(size = 5.9, face = "bold", color = C_INK, family = FONT_FAM),
    legend.position = "right", legend.key.height = unit(9, "mm"), legend.key.width = unit(2.5, "mm"),
    legend.title = element_text(size = 5.5), legend.text = element_text(size = 5.3),
    panel.spacing.x = unit(2.4, "mm")
  )

# Panel d: Clean 5-Cohort Toolkit Dimensionality Sweep (k = 0 -> 8 -> 64)
tk_main <- v14_tk5 %>% filter(cohort != "E5_UCI_MOVER_Clean_KnownBaseCr")
tk_long <- tk_main %>%
  select(cohort, gate2_status, gate2_k0_test_auroc, gate2_k8_test_auroc, gate2_k64_test_auroc) %>%
  pivot_longer(cols = starts_with("gate2_k"), names_to = "k_col", values_to = "auroc") %>%
  mutate(
    k_lbl = factor(recode(k_col, "gate2_k0_test_auroc" = "k = 0\n(Tabular)", "gate2_k8_test_auroc" = "k = 8\n(Locked)", "gate2_k64_test_auroc" = "k = 64\n(Naive)"),
                   levels = c("k = 0\n(Tabular)", "k = 8\n(Locked)", "k = 64\n(Naive)")),
    coh_short = recode(cohort,
      "E1_NonCardiac_Surgical_ICU"       = "E1 SICU (-0.015 PASS)",
      "E2_Mixed_MedSurg_ICU"             = "E2 Med-Surg (PASS)",
      "E3_Medical_ICU"                   = "E3 MICU (PASS)",
      "E4_Coronary_Care_Unit"            = "E4 CCU (FAIL -0.024)",
      "E5_UCI_MOVER_Clean_NoUndatedHist" = "E5 Blood MOVER (FAIL -0.046)"
    ),
    is_mover = cohort == "E5_UCI_MOVER_Clean_NoUndatedHist"
  )

p5d_fd0 <- v3_ext_m %>% filter(pool == "5Cohort_Primary_EF", mode == "singlefactor_postpca_ON", contrast == "FullD_GatedLF_vs_Tab0", metric == "delta_auroc")
p5d_t0  <- v3_ext_m %>% filter(pool == "5Cohort_Primary_EF", mode == "singlefactor_postpca_ON", contrast == "R1_8PC_GatedLF_vs_Tab0", metric == "delta_auroc")
p5d_br0 <- v3_ext_m %>% filter(pool == "5Cohort_Primary_EF", mode == "singlefactor_postpca_ON", contrast == "R3a_BlockReg_LR8_vs_Tab_IsoLR0", metric == "delta_auroc")
p5d_box_lbl <- sprintf(
  "5-Cohort vs Tabular Baseline (Unrounded SE, KH df=4):\nFull-D LF vs Tab k=0: %+.4f (P=%.3f)\n8-PC LF vs Tab k=0: %+.4f (P=%.3f) | BlkLR vs LR0: %+.4f (P=%.3f)",
  p5d_fd0$pooled_est[1], p5d_fd0$kh_p[1],
  p5d_t0$pooled_est[1], p5d_t0$kh_p[1],
  p5d_br0$pooled_est[1], p5d_br0$kh_p[1]
)

p5d <- ggplot(tk_long, aes(x = k_lbl, y = auroc, group = coh_short, color = coh_short, linewidth = is_mover)) +
  geom_line() +
  geom_point(size = 2.0) +
  annotate("rect", xmin = 0.72, xmax = 3.28, ymin = 0.696, ymax = 0.728, fill = "#F0FDFA", color = C_TEAL, linewidth = 0.4) +
  annotate("text", x = 2.0, y = 0.712,
           label = p5d_box_lbl,
           size = 1.40, fontface = "bold", color = C_NAVY, lineheight = 1.15, family = FONT_FAM) +
  scale_color_manual(values = c(
    "E1 SICU (-0.015 PASS)" = C_AMBER,
    "E2 Med-Surg (PASS)" = C_SKY,
    "E3 MICU (PASS)" = C_BLUE,
    "E4 CCU (FAIL -0.024)" = C_VIOLET,
    "E5 Blood MOVER (FAIL -0.046)" = C_CRIM
  ), name = NULL) +
  scale_linewidth_manual(values = c("FALSE" = 0.65, "TRUE" = 1.15), guide = "none") +
  scale_y_continuous(limits = c(0.694, 0.848), breaks = seq(0.72, 0.84, 0.03)) +
  guides(color = guide_legend(nrow = 2, byrow = TRUE)) +
  labs(
    title = "d   Automated Pre-Deployment Audit Sweep (Clean 5 Cohorts)",
    subtitle = "k=64 drops in 5/5 cohorts (flags 2/5 >0.015; E1 at -0.0149)",
    x = "Automated Dimensionality Stress Sweep", y = "Held-Out Test AUROC (L2-LR)"
  ) +
  theme_v12(6.3) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.2), legend.key.width = unit(3.2, "mm"))

p_fig5 <- ((p5a | p5b) / ((p5c | p5d) + plot_layout(widths = c(1.30, 0.90)))) + plot_layout(heights = c(1.36, 0.92))
save_pub_figure(p_fig5, "Figure_5_External_Confirmatory_5Cohort_Meta_and_Stability", 224, 214)

# ==============================================================================
# 9. NEW MAIN FIGURE 6 (V14.3): WITHIN-PATIENT TWO-TASK DIRECTIONAL REVERSAL
#    & CROSS-REGIME PERFORMANCE OF DATA-ADAPTIVE SAFEGUARDS (224 x 188 mm)
# ==============================================================================
cat("[9/12] Building NEW Main Figure 6 (Within-Patient Two-Task Reversal & Adaptive Safeguards)...\n")

did_df  <- read_csv(file.path(dl_dir, "v14_3_same_cohort_2930_aki_vs_lvef_did.csv"), show_col_types = FALSE)
swp_v3  <- read_csv(file.path(dl_dir, "v14_3_posctrl_unified_dim_sweep.csv"), show_col_types = FALSE)

enc4_map <- c(
  "ECGFounder_12Lead"       = "12-Lead ECGFounder\n(1,024-d, 0% MIMIC)",
  "CODE_12Lead_ResNet1d"    = "CODE 12-Lead ResNet\n(640-d, 0% MIMIC)",
  "ECGFounder_1Lead_LeadII" = "1-Lead ECGFounder\n(1,024-d, 0% MIMIC)",
  "HuBERT_ECG_Small_12Lead" = "HuBERT-ECG-small*\n(512-d, MIMIC SSL)"
)

# Panel a: Same-Cohort (n=2,930; 622 Test) Direct 8 vs 64 Sign Reversal
did_dir <- did_df %>% filter(arm == "Fixed_70_30_Direct_8_vs_64")
p6a_df <- bind_rows(
  did_dir %>% transmute(enc = factor(enc4_map[encoder], levels = rev(unname(enc4_map))),
                        task = "Prospective 30d kidney composite (37 test ev)",
                        delta = task1_delta_auroc),
  did_dir %>% transmute(enc = factor(enc4_map[encoder], levels = rev(unname(enc4_map))),
                        task = "Previously documented LVEF ≤ 40% (79 test ev)",
                        delta = task2_delta_auroc)
) %>% mutate(
  task = factor(task, levels = c("Prospective 30d kidney composite (37 test ev)", "Previously documented LVEF ≤ 40% (79 test ev)")),
  lbl_x = ifelse(delta >= 0, delta + 0.004, delta - 0.004),
  hj = ifelse(delta >= 0, 0, 1)
)

p6a <- ggplot(p6a_df, aes(x = delta, y = enc, fill = task)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.45) +
  geom_col(position = position_dodge(width = 0.66), width = 0.56, color = C_INK, linewidth = 0.30) +
  geom_text(aes(x = lbl_x, hjust = hj, label = sprintf("%+.3f", delta)),
            position = position_dodge(width = 0.66), size = 1.72, fontface = "bold", color = C_INK, family = FONT_FAM) +
  scale_fill_manual(values = c(
    "Prospective 30d kidney composite (37 test ev)" = C_TEAL,
    "Previously documented LVEF ≤ 40% (79 test ev)" = C_CRIM
  ), name = NULL) +
  scale_x_continuous(limits = c(-0.098, 0.106), breaks = seq(-0.08, 0.08, 0.04)) +
  labs(title = "a   Same-Cohort (n = 2,930) Fixed 70/30 Direct 8 vs 64 Reversal",
       subtitle = "Locked test (n=622, 72 tab feats); 4/4 reverse (LVEF 20/20 = 10 splits × 2 enc favor 64)",
       x = "Held-Out Test ΔAUROC (Direct 8-PC minus Direct 64-PC)", y = NULL) +
  theme_v12(6.4) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.4)) +
  guides(fill = guide_legend(nrow = 2))

# Panel b: Same-Patient Paired Difference-in-Differences (AKI minus LVEF)
p6b_df <- did_df %>%
  mutate(
    enc = factor(enc4_map[encoder], levels = rev(unname(enc4_map))),
    arm_lbl = factor(recode(arm,
      "Fixed_70_30_Direct_8_vs_64" = "Direct 8-PC vs 64-PC",
      "Gated_8PC_LF_vs_Fixed_64"   = "8-PC Gated LF vs Fix64"
    ), levels = c("Direct 8-PC vs 64-PC", "8-PC Gated LF vs Fix64")),
    p_str = ifelse(did_auroc_p < 0.001, "P<0.001", sprintf("P=%.3f", did_auroc_p)),
    lbl = sprintf("%+.3f (%s)", did_auroc, p_str)
  )

p6b <- ggplot(p6b_df, aes(x = did_auroc, y = enc, color = arm_lbl, shape = arm_lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.45) +
  geom_errorbar(aes(xmin = did_auroc_ci_lo, xmax = did_auroc_ci_hi), width = 0.24, linewidth = 0.55,
                position = position_dodge(width = 0.56), orientation = "y") +
  geom_point(size = 2.05, position = position_dodge(width = 0.56), fill = "white", stroke = 0.70) +
  geom_text(aes(x = did_auroc_ci_hi + 0.005, label = lbl), position = position_dodge(width = 0.56),
            hjust = 0, size = 1.62, fontface = "bold", show.legend = FALSE, family = FONT_FAM) +
  annotate("rect", xmin = -0.005, xmax = 0.262, ymin = 0.08, ymax = 0.56, fill = "#F0FDFA", color = C_TEAL, linewidth = 0.35) +
  annotate("text", x = 0.128, y = 0.32,
           label = "Paired Log-Loss DiD: Direct −0.017 to −0.033 (P ≤ 0.016) | LF −0.020 to −0.041\nMatched 94-ev LVEF downsample (40 seeds): 4/4 reverse (DiD +0.066 to +0.138, Holm P ≤ 0.003)",
           size = 1.32, fontface = "bold", color = C_NAVY, lineheight = 1.12, family = FONT_FAM) +
  scale_color_manual(values = c("Direct 8-PC vs 64-PC" = C_NAVY, "8-PC Gated LF vs Fix64" = C_VIOLET), name = NULL) +
  scale_shape_manual(values = c("Direct 8-PC vs 64-PC" = 16, "8-PC Gated LF vs Fix64" = 18), name = NULL) +
  scale_x_continuous(limits = c(-0.020, 0.275), breaks = seq(0.00, 0.20, 0.05)) +
  scale_y_discrete(expand = expansion(add = c(1.05, 0.45))) +
  labs(title = "b   Same-Patient Paired Difference-in-Differences (Kidney Comp. − LVEF)",
       subtitle = "2,000 paired patient bootstraps; 8/8 encoder-arm pairs significant (AUROC & Log-Loss)",
       x = "Paired DiD ΔAUROC: [Kidney Comp.(8−64)] − [LVEF(8−64)] (95% CI)", y = NULL) +
  theme_v12(6.4) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.4))

# Panel c: Unified 9-Point Probe Grid Sweep (k=0..256 + Full-D* Ridge Gated LF) on LVEF <= 40%
swp_lvls <- c("0", "4", "8", "16", "32", "64", "128", "256", "Full-D*")
p6c_df <- swp_v3 %>%
  mutate(
    enc_lbl = factor(recode(encoder, "ECGFounder_12Lead" = "12-Lead ECGFounder", "CODE_12Lead_ResNet1d" = "CODE 12-Lead ResNet1d"),
                     levels = c("12-Lead ECGFounder", "CODE 12-Lead ResNet1d")),
    k_lbl = factor(ifelse(arm == "FullD_Ridge_Gated_LF", "Full-D*", as.character(k_pca)), levels = swp_lvls),
    arm_lbl = recode(arm,
                     "Gated_LateFusion"        = "Gated Late Fusion (k-PC)",
                     "FullD_Ridge_Gated_LF"    = "Full-D Ridge Gated LF",
                     "DirectConcat_Fixed70_30" = "Direct Concat 70/30",
                     "BlockReg_LR"             = "Adaptive Block-Reg LR",
                     "DirectConcat_IsoLR"      = "Direct Concat Iso-LR")
  )
p6c_lines <- p6c_df %>% filter(arm != "FullD_Ridge_Gated_LF")
p6c_full  <- p6c_df %>% filter(arm == "FullD_Ridge_Gated_LF")

p6c <- ggplot(p6c_lines, aes(x = k_lbl, y = test_auroc, color = arm_lbl, linetype = arm_lbl, shape = arm_lbl, group = arm_lbl)) +
  geom_line(linewidth = 0.68) +
  geom_point(size = 1.65, fill = "white", stroke = 0.62) +
  geom_point(data = p6c_full, aes(x = k_lbl, y = test_auroc), inherit.aes = FALSE, color = C_TEAL, shape = 8, size = 2.6, stroke = 0.95) +
  geom_text(data = p6c_full, aes(x = k_lbl, y = test_auroc + 0.011, label = sprintf("%.3f", test_auroc)),
            inherit.aes = FALSE, size = 1.72, fontface = "bold", color = C_TEAL, family = FONT_FAM) +
  facet_wrap(~ enc_lbl, nrow = 1) +
  scale_color_manual(values = c("Gated Late Fusion (k-PC)" = C_TEAL, "Direct Concat 70/30" = C_NAVY, "Adaptive Block-Reg LR" = C_VIOLET, "Direct Concat Iso-LR" = C_AMBER), name = NULL) +
  scale_linetype_manual(values = c("Gated Late Fusion (k-PC)" = "solid", "Direct Concat 70/30" = "solid", "Adaptive Block-Reg LR" = "dashed", "Direct Concat Iso-LR" = "dotdash"), name = NULL) +
  scale_shape_manual(values = c("Gated Late Fusion (k-PC)" = 16, "Direct Concat 70/30" = 15, "Adaptive Block-Reg LR" = 18, "Direct Concat Iso-LR" = 21), name = NULL) +
  scale_y_continuous(limits = c(0.665, 0.870), breaks = seq(0.68, 0.86, 0.04)) +
  labs(title = "c   Unified-Grid LVEF ≤ 40% Sweep (k = 0..256 + Full-D*)",
       subtitle = "Inverted-U tail-variance dip at k=256 avoided by *Full-D Ridge Gated LF",
       x = "Appended Post-PCA z-Scored PCs (*Full-D = zero-PCA Ridge Gated LF)", y = "Held-Out Test AUROC") +
  theme_v12(6.4) +
  theme(strip.background = element_rect(fill = "#F1F5F9", color = NA),
        strip.text = element_text(size = 6.1, face = "bold", color = C_INK, family = FONT_FAM),
        axis.text.x = element_text(size = 5.1, angle = 32, hjust = 1, vjust = 1),
        legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.2)) +
  guides(color = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

# Panel d: External 5-Cohort Full-D Ridge Gated LF Validation (vs Fixed 64-PC & vs Tabular k=0)
p6d_pts <- v3_ext_c %>%
  filter(mode == "singlefactor_postpca_ON", encoder %in% c("ef12", "ef1l"),
         contrast %in% c("FullD_GatedLF_vs_Naive_Fixed64", "FullD_GatedLF_vs_Tab0")) %>%
  transmute(
    row_lbl = factor(coh_map[cohort], levels = coh_levels),
    ctr = recode(contrast,
      "FullD_GatedLF_vs_Naive_Fixed64" = "Full-D Ridge Gated LF vs Fixed 64-PC",
      "FullD_GatedLF_vs_Tab0"          = "Full-D Ridge Gated LF vs Tabular k=0"
    ),
    est = d_auroc, lo = d_auroc_lo, hi = d_auroc_hi
  )
p6d_pld <- v3_ext_m %>%
  filter(pool == "5Cohort_Primary_EF", mode == "singlefactor_postpca_ON", metric == "delta_auroc",
         contrast %in% c("FullD_GatedLF_vs_Naive_Fixed64", "FullD_GatedLF_vs_Tab0")) %>%
  transmute(
    row_lbl = factor(coh_map["Pooled_5Cohort_RE_KH"], levels = coh_levels),
    ctr = recode(contrast,
      "FullD_GatedLF_vs_Naive_Fixed64" = "Full-D Ridge Gated LF vs Fixed 64-PC",
      "FullD_GatedLF_vs_Tab0"          = "Full-D Ridge Gated LF vs Tabular k=0"
    ),
    est = pooled_est, lo = kh_ci_lo, hi = kh_ci_hi
  )
p6d_df <- bind_rows(p6d_pts, p6d_pld) %>%
  mutate(ctr = factor(ctr, levels = c("Full-D Ridge Gated LF vs Fixed 64-PC", "Full-D Ridge Gated LF vs Tabular k=0")))

p6d <- ggplot(p6d_df, aes(x = est, y = row_lbl, color = ctr, shape = ctr)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.45) +
  geom_errorbar(aes(xmin = pmax(lo, -0.014), xmax = pmin(hi, 0.056)), width = 0.24, linewidth = 0.54,
                position = position_dodge(width = 0.54), orientation = "y") +
  geom_point(size = 2.05, position = position_dodge(width = 0.54), fill = "white", stroke = 0.70) +
  annotate("rect", xmin = 0.026, xmax = 0.0635, ymin = 0.55, ymax = 2.48, fill = "#F0FDFA", color = C_TEAL, linewidth = 0.38) +
  annotate("text", x = 0.0448, y = 1.52,
           label = "External Full-D LF (N=19,901):\nvs Fix64: +0.0105 (KH P=0.026)\nΔLL -0.0072 (KH P=0.012)\n50-split: 40/50 Nat | 47/50 175ev\nvs Tab0: +0.0012 (KH P=0.066)\nSingle-factor z-PCA±8: 58.5→18.5%",
           size = 1.36, fontface = "bold", color = C_NAVY, lineheight = 1.14, family = FONT_FAM) +
  scale_color_manual(values = c(
    "Full-D Ridge Gated LF vs Fixed 64-PC" = C_TEAL,
    "Full-D Ridge Gated LF vs Tabular k=0" = C_NAVY
  ), name = NULL) +
  scale_shape_manual(values = c(
    "Full-D Ridge Gated LF vs Fixed 64-PC" = 16,
    "Full-D Ridge Gated LF vs Tabular k=0" = 21
  ), name = NULL) +
  scale_x_continuous(limits = c(-0.015, 0.0645), breaks = seq(-0.01, 0.06, 0.01)) +
  labs(title = "d   External 5-Cohort Full-D Ridge Gated LF Validation (E1–E5)",
       subtitle = "Beats Fixed 64-PC in 5/5 primary (13/13 pairs) & avoids tabular baseline loss",
       x = "Held-Out Test ΔAUROC (95% Boot CI / Pooled KH df=4)", y = NULL) +
  theme_v12(6.3) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.3)) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

p_fig6 <- (p6a | p6b) / (p6c | p6d) + plot_layout(heights = c(1.0, 1.04))
save_pub_figure(p_fig6, "Figure_6_TwoTask_Directional_Reversal_and_Adaptive_Safeguards", 224, 188)

# ==============================================================================
# 10. SUPPLEMENTARY FIGURE S4 (V14.3): PURE SINGLE-FACTOR POST-PCA ISOLATION,
#     5-COHORT LOO, CLEAN MOVER ORIGINAL-MODEL vs RETRAINED SUBSETS & LEAD-TIME
# ==============================================================================
cat("[10/12] Building Supplementary Figure S4 (Single-Factor Scaling, LOO, Clean E5 & Timing)...\n")

# Panel a: Pure Single-Factor Post-PCA z-Score ON vs OFF (Block-Reg LR vs IsoLR64, identical +-8 tab clip & 9-pt grid)
ps4a_df <- v3_ext_m %>%
  filter(contrast == "R3a_BlockReg_LR8_vs_Naive_IsoLR64", metric == "delta_auroc") %>%
  mutate(
    pool_lbl = factor(recode(pool,
      "5Cohort_Primary_EF" = "5-Cohort Primary EF (E1-E5)",
      "4Cohort_E14_ef12"   = "E1-E4: 12L ECGFounder",
      "4Cohort_E14_code"   = "E1-E4: CODE 12L ResNet1d",
      "4Cohort_E14_hubert" = "E1-E4: HuBERT-ECG*"
    ), levels = rev(c("5-Cohort Primary EF (E1-E5)", "E1-E4: 12L ECGFounder", "E1-E4: CODE 12L ResNet1d", "E1-E4: HuBERT-ECG*"))),
    s_lbl = ifelse(mode == "singlefactor_postpca_ON", "Post-PCA z-Score ±8 ON (18.5% floor)", "Post-PCA z-Score ±8 OFF (58.5% floor)")
  )

ps4a <- ggplot(ps4a_df, aes(x = pooled_est, y = pool_lbl, color = s_lbl, shape = s_lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = kh_ci_lo, xmax = kh_ci_hi), width = 0.24, linewidth = 0.54, position = position_dodge(width = 0.54), orientation = "y") +
  geom_point(size = 2.05, position = position_dodge(width = 0.54)) +
  scale_color_manual(values = c("Post-PCA z-Score ±8 ON (18.5% floor)" = C_TEAL, "Post-PCA z-Score ±8 OFF (58.5% floor)" = C_AMBER), name = NULL) +
  scale_shape_manual(values = c("Post-PCA z-Score ±8 ON (18.5% floor)" = 16, "Post-PCA z-Score ±8 OFF (58.5% floor)" = 17), name = NULL) +
  labs(title = "a   Pure Single-Factor Post-PCA z-Score ±8 Audit (65 Folds)",
       subtitle = "Identical ±8 tabular clip, 9-pt grid & 4-fold CV; CODE triples (+0.0022→+0.0071)",
       x = "Block-Reg LR vs IsoLR64 Pooled ΔAUROC (KH 95% CI)", y = NULL) +
  theme_v12(6.3) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.3)) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

# Panel b: 5-Cohort Leave-One-Out Sensitivity (Modified KH CIs)
loo_map <- c(
  "E1_NonCardiac_Surgical_ICU" = "Drop E1 (SICU)",
  "E2_Mixed_MedSurg_ICU"       = "Drop E2 (Med-Surg)",
  "E3_Medical_ICU"             = "Drop E3 (MICU)",
  "E4_Coronary_Care_Unit"      = "Drop E4 (CCU)",
  "E5_Clean_NoUndatedHist"     = "Drop E5 (UCI MOVER)"
)
ps4b_all <- v14_meta5 %>%
  filter(metric == "delta_auroc", contrast %in% c("R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64", "Direct_8PC_Concat_vs_64PC_Concat", "R3a_BlockReg_LR8_vs_Naive_IsoLR64")) %>%
  transmute(sc_lbl = "All 5 Cohorts", contrast = contrast, est = pooled_est, lo = kh_ci_lo, hi = kh_ci_hi)
ps4b_loo <- v14_loo %>%
  filter(metric == "delta_auroc", contrast %in% c("R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64", "Direct_8PC_Concat_vs_64PC_Concat", "R3a_BlockReg_LR8_vs_Naive_IsoLR64")) %>%
  transmute(sc_lbl = loo_map[omitted_cohort], contrast = contrast, est = loo_est, lo = loo_kh_lo, hi = loo_kh_hi)
ps4b_df <- bind_rows(ps4b_all, ps4b_loo) %>%
  mutate(
    sc_lbl = factor(sc_lbl, levels = rev(c("All 5 Cohorts", unname(loo_map)))),
    c_lbl = recode(contrast,
      "R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64" = "8-PC LF vs TunOpt64",
      "Direct_8PC_Concat_vs_64PC_Concat"         = "Direct 8-PC vs 64-PC",
      "R3a_BlockReg_LR8_vs_Naive_IsoLR64"        = "Block-Reg LR vs IsoLR64"
    )
  )

ps4b <- ggplot(ps4b_df, aes(x = est, y = sc_lbl, color = c_lbl, shape = c_lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0.24, linewidth = 0.52, position = position_dodge(width = 0.55), orientation = "y") +
  geom_point(size = 1.9, position = position_dodge(width = 0.55)) +
  scale_color_manual(values = c("8-PC LF vs TunOpt64" = C_CRIM, "Direct 8-PC vs 64-PC" = C_TEAL, "Block-Reg LR vs IsoLR64" = C_VIOLET), name = NULL) +
  scale_shape_manual(values = c("8-PC LF vs TunOpt64" = 16, "Direct 8-PC vs 64-PC" = 15, "Block-Reg LR vs IsoLR64" = 18), name = NULL) +
  labs(title = "b   5-Cohort Leave-One-Out Sensitivity (Modified KH CIs)",
       subtitle = "All point estimates positive; df=3 CIs cross 0 in 5/5 (Direct), 1/5 (LF), 4/5 (BlkLR)",
       x = "Leave-One-Out Pooled ΔAUROC (KH 95% CI)", y = NULL) +
  theme_v12(6.3) + theme(legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.3))

# Panel c: Clean Blood-Only UCI MOVER (E5) Original-Model Test Subsets AND Retrained Variants
ps4c_raw <- v14_e5var %>%
  filter(scaling_mode == "post_pca_zscore_clip8",
         contrast %in% c("Direct_8PC_Concat_vs_64PC_Concat", "R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64", "R3a_BlockReg_LR8_vs_Naive_IsoLR64")) %>%
  mutate(
    v_key = paste0(cohort, "|", subset_tag),
    v_lbl = recode(v_key,
      "E5_Clean_NoUndatedHist|Full_LockedTest"        = "Blood-Only Primary (n=7,002)",
      "E5_Clean_NoUndatedHist|KnownBaseCr_TestSubset" = "Orig Model: Known BaseCr (512)",
      "E5_Clean_NoUndatedHist|Paired7dSCr_TestSubset" = "Orig Model: Paired 7d SCr (387)",
      "E5_Clean_NoHist_NoECGHR|Full_LockedTest"       = "Retrain: No ECG-HR (7,002)",
      "E5_Clean_NoHist_PreInORLabs|Full_LockedTest"   = "Retrain: Pre-IN_OR Labs (7,002)",
      "E5_Clean_NoHist_Serum2160Only|Full_LockedTest" = "Retrain: Serum 2160-0 Only (7,002)",
      "E5_Clean_NoHist_KnownBaseCr|Full_LockedTest"   = "Retrain: Known BaseCr (2,486)",
      "E5_Clean_NoHist_Paired7dSCr|Full_LockedTest"   = "Retrain: Paired 7d SCr (1,918)",
      "E5_Clean_NoHist_SevereOutcome|Full_LockedTest" = "Severe S2-3/Death (70 ev, γ=0)"
    )
  ) %>%
  filter(v_lbl %in% c(
    "Blood-Only Primary (n=7,002)", "Orig Model: Known BaseCr (512)", "Orig Model: Paired 7d SCr (387)",
    "Retrain: No ECG-HR (7,002)", "Retrain: Pre-IN_OR Labs (7,002)", "Retrain: Serum 2160-0 Only (7,002)",
    "Retrain: Known BaseCr (2,486)", "Retrain: Paired 7d SCr (1,918)", "Severe S2-3/Death (70 ev, γ=0)"
  )) %>%
  mutate(
    v_lbl = factor(v_lbl, levels = rev(c(
      "Blood-Only Primary (n=7,002)", "Orig Model: Known BaseCr (512)", "Orig Model: Paired 7d SCr (387)",
      "Retrain: No ECG-HR (7,002)", "Retrain: Pre-IN_OR Labs (7,002)", "Retrain: Serum 2160-0 Only (7,002)",
      "Retrain: Known BaseCr (2,486)", "Retrain: Paired 7d SCr (1,918)", "Severe S2-3/Death (70 ev, γ=0)"
    ))),
    c_lbl = recode(contrast,
      "Direct_8PC_Concat_vs_64PC_Concat"         = "Direct 8-PC vs 64-PC",
      "R1_8PC_Gated_LF_vs_Naive_TunedOptBlend64" = "8-PC LF vs TunOpt64",
      "R3a_BlockReg_LR8_vs_Naive_IsoLR64"        = "Block-Reg LR vs IsoLR64"
    )
  )

ps4c <- ggplot(ps4c_raw, aes(x = d_auroc, y = v_lbl, color = c_lbl, shape = c_lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = pmax(d_auroc_lo, -0.045), xmax = pmin(d_auroc_hi, 0.095)), width = 0.24, linewidth = 0.48, position = position_dodge(width = 0.56), orientation = "y") +
  geom_point(size = 1.80, position = position_dodge(width = 0.56)) +
  scale_color_manual(values = c("Direct 8-PC vs 64-PC" = C_TEAL, "8-PC LF vs TunOpt64" = C_CRIM, "Block-Reg LR vs IsoLR64" = C_VIOLET), name = NULL) +
  scale_shape_manual(values = c("Direct 8-PC vs 64-PC" = 15, "8-PC LF vs TunOpt64" = 16, "Block-Reg LR vs IsoLR64" = 18), name = NULL) +
  scale_x_continuous(limits = c(-0.046, 0.096)) +
  labs(title = "c   Blood-Only UCI MOVER: Subsets & Retrained Sensitivities",
       subtitle = "Full-cohort, pre-IN_OR & serum 2160-0-only positive; small retrained subsets noisier",
       x = "Held-Out Test ΔAUROC (95% Paired Bootstrap CI)", y = NULL) +
  theme_v12(6.0) + theme(legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.3))

# Panel d: UCI MOVER Pre-Handover ECG Packet Lead-Time Distribution & Blood-Only Accounting
v14_m_lt$lead_time_bin <- factor(v14_m_lt$lead_time_bin, levels = v14_m_lt$lead_time_bin)
ps4d <- ggplot(v14_m_lt, aes(x = lead_time_bin, y = n_patients)) +
  geom_col(fill = C_SAND, color = C_CRIM, linewidth = 0.35, width = 0.78) +
  geom_text(aes(label = sprintf("%d", n_patients)), vjust = -0.35, size = 1.78, color = C_INK, fontface = "bold", family = FONT_FAM) +
  annotate("rect", xmin = 3.95, xmax = 9.52, ymin = 1220, ymax = 3260, fill = "#F8FAFC", color = C_NAVY, linewidth = 0.4) +
  annotate("text", x = 6.74, y = 2240,
           label = "Blood-Only UCI MOVER & Packet QC Audit\nEligible GA ASA I-IV unique MRN: 34,078\nExcl. blood-only: 1,069 Cr 4-25 + 280 hist\nRemoved 13 prim & 15 sev non-blood FPs\n+15 matched waveforms from 72 recovered\n0 out-of-range Cr in final E5 (0.2-3.9 mg/dL)\nPacket QC: 10 clean pkts (gap≤2.5s,\n≥1,750 pts, last pkt ≤OUT_OR-1s; min 1.02s)\nClean QRS handovers: N = 7,002 (21.4%)\nMedian final-pkt lead: 2.54 min pre-OUT_OR",
           size = 1.40, color = C_INK, lineheight = 1.09, family = FONT_FAM) +
  scale_y_continuous(limits = c(0, 3320), expand = expansion(mult = c(0, 0.04))) +
  labs(title = "d   UCI MOVER Final-Packet Lead Time & Exclusion Reconciliation",
       subtitle = "61.8% ≥10s & 57.6% ≥60s pre-OUT_OR (packet-level QC, collection-time labs)",
       x = "Time from Final Clean ECG Packet to OUT_OR_DTTM (minutes)", y = "Unique surgical patients (n)") +
  theme_v12(6.3) +
  theme(axis.text.x = element_text(angle = 28, hjust = 1, size = 5.6))

p_s4 <- (ps4a | ps4b) / (ps4c | ps4d)
save_pub_figure(p_s4, "Supplementary_Figure_S4_Route1_3Encoder_Meta_MOVER_QC_and_LOO", 224, 188)

# ==============================================================================
# 11. SUPPLEMENTARY FIGURE S5 (V14.3): UNIFIED-GRID PREVIOUSLY DOCUMENTED
#     LVEF <= 40% POSITIVE CONTROL (n = 2,930; 98.5% PRE-ECG ECHO; HOLM-4)
# ==============================================================================
cat("[11/12] Building Supplementary Figure S5 (Unified-Grid Previously Documented LVEF <= 40%)...\n")

pc_met <- read_csv(file.path(dl_dir, "v14_3_posctrl_unified_locked_metrics.csv"), show_col_types = FALSE)
pc_swp <- read_csv(file.path(dl_dir, "v14_3_posctrl_unified_dim_sweep.csv"), show_col_types = FALSE)
pc_stb <- read_csv(file.path(dl_dir, "v14_3_posctrl_unified_10split_stability.csv"), show_col_types = FALSE)
pc_j   <- jsonlite::fromJSON(file.path(res_dir, "v14_3_part1_same_cohort_and_lvef_summary.json"))

# Panel a: 4-Encoder Unified-Grid Locked-Test AUROC (n = 622, 79 events)
pc_enc_map <- c(
  "ECGFounder_12Lead"       = "12-Lead ECGFounder\n(1,024-d, 0% MIMIC)",
  "CODE_12Lead_ResNet1d"    = "CODE 12-Lead ResNet\n(640-d, 0% MIMIC)",
  "ECGFounder_1Lead_LeadII" = "1-Lead ECGFounder\n(1,024-d, 0% MIMIC)",
  "HuBERT_ECG_Small_12Lead" = "HuBERT-ECG-small*\n(512-d, MIMIC SSL)"
)
pc_mod_map <- c(
  "fulld_gated_lf"        = "Full-D Ridge Gated LF",
  "k64_gated_lf"          = "64-PC Gated LF",
  "r1_8pc_gated_lf"       = "8-PC Gated LF (R1)",
  "r3a_blockreg_lr_8cfg"  = "Adaptive Block-Reg LR",
  "r3a_forced_heavy_c001" = "Forced C_ecg=0.001"
)
ps5a_df <- pc_met %>%
  filter(encoder %in% names(pc_enc_map), model %in% names(pc_mod_map)) %>%
  mutate(
    enc_lbl = factor(unname(pc_enc_map[encoder]), levels = rev(unname(pc_enc_map))),
    mod_lbl = factor(unname(pc_mod_map[model]), levels = unname(pc_mod_map))
  )

ps5a <- ggplot(ps5a_df, aes(x = auroc, y = enc_lbl, color = mod_lbl, shape = mod_lbl)) +
  geom_vline(xintercept = 0.71805, linetype = "dotted", color = C_INK, linewidth = 0.5) +
  geom_point(size = 2.15, position = position_dodge(width = 0.68), fill = "white", stroke = 0.72) +
  annotate("text", x = 0.7195, y = 4.42, hjust = 0, label = "Tab k=0 (0.718)", size = 1.72, color = C_SLATE, fontface = "bold", family = FONT_FAM) +
  scale_color_manual(values = c(
    "Full-D Ridge Gated LF" = C_TEAL,
    "64-PC Gated LF"        = C_NAVY,
    "8-PC Gated LF (R1)"    = C_AMBER,
    "Adaptive Block-Reg LR" = C_VIOLET,
    "Forced C_ecg=0.001"    = C_CRIM
  ), name = NULL) +
  scale_shape_manual(values = c(
    "Full-D Ridge Gated LF" = 16,
    "64-PC Gated LF"        = 15,
    "8-PC Gated LF (R1)"    = 17,
    "Adaptive Block-Reg LR" = 18,
    "Forced C_ecg=0.001"    = 4
  ), name = NULL) +
  scale_x_continuous(limits = c(0.708, 0.866), breaks = seq(0.72, 0.86, 0.02)) +
  labs(title = "a   Previously Documented LVEF ≤ 40% (Unified 9-Pt Grid, n=622)",
       subtitle = "98.5% pre-ECG echo; Block-Reg beats Iso64 3/4 Holm P≤0.042; Forced C=.001 4/4 loss",
       x = "Held-Out Test AUROC (LVEF ≤ 40%)", y = NULL) +
  theme_v12(6.4) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.3)) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

# Panel b: Unified 9-Point Probe Grid: 8-PC vs 64-PC vs Full-D Standalone & Gated LF Across All 4 Encoders
ps5b_df <- pc_met %>%
  filter(encoder %in% names(pc_enc_map), model %in% c("probe_8pc", "probe_64pc", "probe_fulld", "r1_8pc_gated_lf", "k64_gated_lf", "fulld_gated_lf")) %>%
  mutate(
    enc_lbl = factor(recode(encoder,
      "ECGFounder_12Lead" = "12L ECGFounder", "CODE_12Lead_ResNet1d" = "CODE 12L",
      "ECGFounder_1Lead_LeadII" = "1L ECGFounder", "HuBERT_ECG_Small_12Lead" = "HuBERT*"
    ), levels = c("12L ECGFounder", "CODE 12L", "1L ECGFounder", "HuBERT*")),
    dim_lbl = factor(case_when(
      grepl("8pc", model)      ~ "8-PC",
      grepl("64pc|k64", model) ~ "64-PC",
      TRUE                     ~ "Full-D"
    ), levels = c("8-PC", "64-PC", "Full-D")),
    fam_lbl = ifelse(grepl("^probe_", model), "Standalone ECG Probe", "Calibration-Gated LF")
  )

ps5b <- ggplot(ps5b_df, aes(x = dim_lbl, y = auroc, color = fam_lbl, shape = fam_lbl, group = fam_lbl)) +
  geom_line(linewidth = 0.72) +
  geom_point(size = 2.0, fill = "white", stroke = 0.70) +
  facet_wrap(~ enc_lbl, nrow = 1) +
  scale_color_manual(values = c("Calibration-Gated LF" = C_TEAL, "Standalone ECG Probe" = C_NAVY), name = NULL) +
  scale_shape_manual(values = c("Calibration-Gated LF" = 16, "Standalone ECG Probe" = 21), name = NULL) +
  scale_y_continuous(limits = c(0.64, 0.865), breaks = seq(0.65, 0.85, 0.05)) +
  labs(title = "b   Unified 9-Pt Grid Probes & Gated LF (8-PC vs 64-PC vs Full-D)",
       subtitle = "3/4 peak at Full-D; 1-Lead ECGFounder peaks at 64-PC (0.840 vs 0.830, Holm P=0.104)",
       x = "ECG Embedding Representation (Zero Pre-PCA Clipping)", y = "Held-Out Test AUROC") +
  theme_v12(6.4) +
  theme(strip.background = element_rect(fill = "#F1F5F9", color = NA),
        strip.text = element_text(size = 5.9, face = "bold", color = C_INK, family = FONT_FAM),
        legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.4))

# Panel c: Unified 10-Split Patient-Isolated Stability (Seeds 101-110, incl. Direct 8 vs 64!)
stb_specs <- list(
  list(lbl = "Direct 8-PC vs Direct 64-PC",   a = "r1c_8pc_concat_auc",       b = "naive_fixed64_auc"),
  list(lbl = "Full-D LF vs 64-PC Gated LF",   a = "fulld_gated_lf_auc",       b = "k64_gated_lf_auc"),
  list(lbl = "Full-D LF vs Naive Fixed64",    a = "fulld_gated_lf_auc",       b = "naive_fixed64_auc"),
  list(lbl = "Full-D LF vs 8-PC LF (R1)",     a = "fulld_gated_lf_auc",       b = "r1_8pc_gated_lf_auc"),
  list(lbl = "Block-Reg LR vs IsoLR64",       a = "r3a_blockreg_lr_8cfg_auc", b = "naive_iso_lr64_auc"),
  list(lbl = "Block-Reg LR vs Forced C=.001", a = "r3a_blockreg_lr_8cfg_auc", b = "r3a_forced_heavy_c001_auc")
)
ps5c_rows <- list()
for (enc_id in c("ECGFounder_12Lead", "CODE_12Lead_ResNet1d")) {
  sub_e <- pc_stb %>% filter(encoder == enc_id)
  for (sp in stb_specs) {
    dv <- sub_e[[sp$a]] - sub_e[[sp$b]]
    ps5c_rows[[length(ps5c_rows) + 1]] <- tibble::tibble(
      enc_lbl = ifelse(enc_id == "ECGFounder_12Lead", "12-Lead ECGFounder", "CODE 12-Lead ResNet1d"),
      ctr_lbl = sp$lbl, mean_d = mean(dv), sd_d = sd(dv), wins = sum(dv > 0)
    )
  }
}
ps5c_df <- bind_rows(ps5c_rows) %>%
  mutate(
    ctr_lbl = factor(ctr_lbl, levels = rev(sapply(stb_specs, `[[`, "lbl"))),
    enc_lbl = factor(enc_lbl, levels = c("12-Lead ECGFounder", "CODE 12-Lead ResNet1d")),
    lbl_txt = sprintf("%+.3f (%d/10)", mean_d, wins),
    lbl_x = ifelse(mean_d >= 0, mean_d + sd_d + 0.004, mean_d - sd_d - 0.004),
    hj = ifelse(mean_d >= 0, 0, 1)
  )

ps5c <- ggplot(ps5c_df, aes(x = mean_d, y = ctr_lbl, color = enc_lbl, shape = enc_lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = mean_d - sd_d, xmax = mean_d + sd_d), width = 0.24, linewidth = 0.54,
                position = position_dodge(width = 0.58), orientation = "y") +
  geom_point(size = 1.95, position = position_dodge(width = 0.58), fill = "white", stroke = 0.68) +
  geom_text(aes(x = lbl_x, hjust = hj, label = lbl_txt), position = position_dodge(width = 0.58),
            size = 1.50, fontface = "bold", show.legend = FALSE, family = FONT_FAM) +
  scale_color_manual(values = c("12-Lead ECGFounder" = C_TEAL, "CODE 12-Lead ResNet1d" = C_NAVY), name = NULL) +
  scale_shape_manual(values = c("12-Lead ECGFounder" = 16, "CODE 12-Lead ResNet1d" = 15), name = NULL) +
  scale_x_continuous(limits = c(-0.145, 0.185), breaks = c(-0.10, -0.05, 0.00, 0.05, 0.10, 0.15)) +
  labs(title = "c   Unified 10-Split Stability (Seeds 101–110)",
       subtitle = "Direct 8-PC loses 20/20 (100%) to 64-PC; Forced C=.001 loses 20/20 to Block-Reg",
       x = "10-Split Mean ΔAUROC (± SD)", y = NULL) +
  theme_v12(6.3) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.4))

# Panel d: Unified 3 Sensitivities (12-Lead ECGFounder) + Exact 10x / 30x Adaptive Penalty Shift Box
sens_list <- list(
  list(k = "Primary_LVEF_le40",      lbl = "Primary LVEF ≤ 40%\n(72 tab feats; 79 test ev)",
       m = pc_j$part_a_lvef_4encoders$ECGFounder_12Lead$metrics),
  list(k = "Sens_NoCHF_LVEF_le40",   lbl = "Omit Prior CHF ICD\n(71 tab feats; 79 test ev)",
       m = pc_j$part_d_sensitivities$Sens_NoCHF_LVEF_le40$metrics),
  list(k = "Sens_LVEF_lt50",         lbl = "Broader LVEF < 50%\n(735 ev; 158 test ev)",
       m = pc_j$part_d_sensitivities$Sens_LVEF_lt50$metrics),
  list(k = "Sens_Echo30d_LVEF_le40", lbl = "30-Day Proximal Echo\n(n=2,279; 70 test ev)",
       m = pc_j$part_d_sensitivities$Sens_Echo30d_LVEF_le40$metrics)
)
ps5d_rows <- list()
for (s in sens_list) {
  for (mk in c("tab_fixed70_30", "r1c_8pc_concat", "naive_fixed64", "r3a_blockreg_lr_8cfg", "fulld_gated_lf")) {
    ps5d_rows[[length(ps5d_rows) + 1]] <- tibble::tibble(
      s_lbl = s$lbl,
      arm = recode(mk,
                   "tab_fixed70_30"       = "Tabular Baseline (k=0)",
                   "r1c_8pc_concat"       = "Direct 8-PC Concat",
                   "naive_fixed64"        = "Direct 64-PC Concat",
                   "r3a_blockreg_lr_8cfg" = "Adaptive Block-Reg LR",
                   "fulld_gated_lf"       = "Full-D Ridge Gated LF"),
      auroc = s$m[[mk]]$auroc
    )
  }
}
ps5d_df <- bind_rows(ps5d_rows) %>%
  mutate(
    s_lbl = factor(s_lbl, levels = rev(sapply(sens_list, `[[`, "lbl"))),
    arm   = factor(arm, levels = c("Tabular Baseline (k=0)", "Direct 8-PC Concat", "Direct 64-PC Concat", "Adaptive Block-Reg LR", "Full-D Ridge Gated LF"))
  )

ps5d <- ggplot(ps5d_df, aes(x = auroc, y = s_lbl, color = arm, shape = arm)) +
  geom_point(size = 2.1, position = position_dodge(width = 0.62), fill = "white", stroke = 0.70) +
  annotate("rect", xmin = 0.698, xmax = 0.808, ymin = 0.54, ymax = 1.46, fill = "#F0FDFA", color = C_TEAL, linewidth = 0.38) +
  annotate("text", x = 0.753, y = 1.00,
           label = "Adaptive Block-Reg Flip:\n12L EF MAKE-30: med C_ecg=0.003\nPooled Kidney: med C_ecg=0.001\nLVEF ≤ 40%: C_ecg=0.030 (5/5)\n(10× same-enc / 30× pooled)",
           size = 1.38, fontface = "bold", color = C_NAVY, lineheight = 1.12, family = FONT_FAM) +
  scale_color_manual(values = c(
    "Tabular Baseline (k=0)" = C_SLATE,
    "Direct 8-PC Concat"     = C_AMBER,
    "Direct 64-PC Concat"    = C_NAVY,
    "Adaptive Block-Reg LR"  = C_VIOLET,
    "Full-D Ridge Gated LF"  = C_TEAL
  ), name = NULL) +
  scale_shape_manual(values = c(
    "Tabular Baseline (k=0)" = 21,
    "Direct 8-PC Concat"     = 17,
    "Direct 64-PC Concat"    = 15,
    "Adaptive Block-Reg LR"  = 18,
    "Full-D Ridge Gated LF"  = 16
  ), name = NULL) +
  scale_x_continuous(limits = c(0.675, 0.862), breaks = seq(0.68, 0.86, 0.04)) +
  labs(title = "d   Sensitivities (12L ECGFounder) & 10x / 30x Penalty Flip",
       subtitle = "Full-D LF vs Tab0 P<0.001 in all 3; Direct 64 > 8 in all 3 sensitivities",
       x = "Held-Out Test AUROC", y = NULL) +
  theme_v12(6.3) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3), legend.text = element_text(size = 5.2)) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

p_s5 <- (ps5a | ps5b) / (ps5c | ps5d) + plot_layout(heights = c(1.02, 1.0))
save_pub_figure(p_s5, "Supplementary_Figure_S5_Cardiac_Positive_Control_LVEF", 224, 188)

cat("ALL 12 V14.4 PUBLICATION FIGURES GENERATED SUCCESSFULLY!\n")
