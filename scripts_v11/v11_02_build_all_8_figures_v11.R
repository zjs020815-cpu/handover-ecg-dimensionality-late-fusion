#!/usr/bin/env Rscript
# ==============================================================================
# v11_02_build_all_8_figures_v11.R
# Builds all 8 publication-grade multi-panel V11 figures (PDF + SVG + 600-DPI PNG):
#   0. Graphical_Abstract_V11
#   1. Figure_1_Architecture_Cohorts_and_Scores
#   2. Figure_2_EqualBudget_Dimensionality_and_Learners
#   3. Figure_3_Events_Capacity_Shuffle_and_MultiEncoder
#   4. Figure_4_Normotensive_Dissection_MachineECG_and_LVEF
#   5. Figure_5_DCA_Recalibration_Rescue_and_Fairness
#   6. Supplementary_Figure_S1_Governance_IPOW_and_Gamma
#   7. Supplementary_Figure_S2_Ablation_SupervisedProj_and_Profiles
# Strictly portable relative paths (zero hardcoded personal directories).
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
default_root <- normalizePath(file.path(get_script_dir(), "..", ".."), winslash = "/", mustWork = FALSE)
v11_root <- Sys.getenv("STUDY43_V11_ROOT", unset = "")
if (!nzchar(v11_root)) v11_root <- default_root

dl_dir   <- file.path(v11_root, "05_LOCKED_TABLES_AND_RESULTS", "data_layers_csv")
res_dir  <- file.path(v11_root, "05_LOCKED_TABLES_AND_RESULTS", "results_locked")
fig_pub  <- file.path(v11_root, "02_SUBMISSION_UPLOAD_READY", "figures")
fig_edit <- file.path(v11_root, "04_FIGURES_MASTER_EDITABLE")
dir.create(fig_pub, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_edit, recursive = TRUE, showWarnings = FALSE)

master   <- fromJSON(file.path(res_dir, "MASTER_V10_PURE8PC_LOCKED.json"), simplifyVector = FALSE)
j_m1_m   <- fromJSON(file.path(res_dir, "r1_01_dim_tuning_mimic.json"), simplifyVector = FALSE)
j_m1_v   <- fromJSON(file.path(res_dir, "r1_01_dim_tuning_vitaldb.json"), simplifyVector = FALSE)
j_m2_m   <- fromJSON(file.path(res_dir, "r1_02_sup_proj_and_learners_mimic.json"), simplifyVector = FALSE)
j_m2_v   <- fromJSON(file.path(res_dir, "r1_02_sup_proj_and_learners_vitaldb.json"), simplifyVector = FALSE)
j_mach   <- fromJSON(file.path(res_dir, "r1_03_machine_ecg_benchmark_and_mech.json"), simplifyVector = FALSE)
j_sub    <- fromJSON(file.path(res_dir, "r2_01b_feature_substitution_proof.json"), simplifyVector = FALSE)
j_enc    <- fromJSON(file.path(res_dir, "r2_02_multi_encoder_benchmark.json"), simplifyVector = FALSE)
j_kdigo  <- fromJSON(file.path(res_dir, "r2_03_urine_kdigo_and_echo_lvef.json"), simplifyVector = FALSE)

# High-contrast colorblind & grayscale-safe Okabe-Ito / Nature-inspired palette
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
FONT_FAM <- "sans"

fmt_signed <- function(x, digits = 3) {
  x_clean <- ifelse(abs(x) < 0.5 * 10^(-digits), 0, x)
  sprintf(paste0("%+.", digits, "f"), x_clean)
}

fmt_p <- function(p) {
  ifelse(is.na(p), "NA", ifelse(p < 0.001, "P < 0.001", sprintf("P = %.3f", p)))
}

theme_v11 <- function(bsize = 7.3) {
  theme_classic(base_family = FONT_FAM, base_size = bsize) +
    theme(
      axis.line = element_line(linewidth = 0.42, color = C_INK),
      axis.ticks = element_line(linewidth = 0.36, color = C_INK),
      axis.ticks.length = unit(1.0, "mm"),
      axis.text = element_text(size = bsize - 0.5, color = C_INK),
      axis.title = element_text(size = bsize, face = "bold", color = C_INK),
      plot.title = element_text(size = bsize + 0.7, face = "bold", color = C_INK, hjust = 0, margin = margin(b = 2.2)),
      plot.subtitle = element_text(size = bsize - 0.85, color = C_SLATE, hjust = 0, margin = margin(b = 3.2)),
      legend.background = element_blank(),
      legend.key = element_blank(),
      legend.text = element_text(size = bsize - 0.8, color = C_INK),
      legend.title = element_text(size = bsize - 0.6, face = "bold", color = C_INK),
      plot.background = element_rect(fill = "white", color = NA),
      panel.background = element_rect(fill = "white", color = NA),
      plot.margin = margin(3.5, 6, 3.5, 3.5, "mm")
    )
}

save_pub_figure <- function(plot_obj, stem, w_mm, h_mm) {
  for (out_d in c(fig_pub, fig_edit)) {
    grDevices::cairo_pdf(file.path(out_d, paste0(stem, ".pdf")), width = w_mm / 25.4, height = h_mm / 25.4, bg = "white")
    print(plot_obj)
    dev.off()
    svglite::svglite(file.path(out_d, paste0(stem, ".svg")), width = w_mm / 25.4, height = h_mm / 25.4, bg = "white")
    print(plot_obj)
    dev.off()
    ragg::agg_png(file.path(out_d, paste0(stem, "_600dpi.png")), width = w_mm, height = h_mm, units = "mm", res = 600, background = "white")
    print(plot_obj)
    dev.off()
  }
  cat(sprintf("  Saved %s (%.0f x %.0f mm)\n", stem, w_mm, h_mm))
}

# ==============================================================================
# 0. GRAPHICAL ABSTRACT V11 (240 x 118 mm)
# ==============================================================================
cat("[0/7] Building Graphical Abstract V11...\n")

ga_left <- ggplot() +
  xlim(0, 10) + ylim(0, 10) +
  annotate("rect", xmin = 0.15, xmax = 9.85, ymin = 7.75, ymax = 9.75, fill = "#F1F5F9", color = C_NAVY, linewidth = 0.5) +
  annotate("text", x = 5, y = 9.20, label = "Dual Acute-Care Handover Cohorts (N = 10,766)", fontface = "bold", size = 2.15, color = C_NAVY) +
  annotate("text", x = 5, y = 8.35, label = "VitalDB Noncardiac (5,149) | MIMIC-IV Cardiac ICU (5,617)\n1 handover/patient | Strict pre-T0 cutoff | Full KDIGO & ECHO", size = 1.68, color = C_SLATE, lineheight = 1.15) +

  annotate("rect", xmin = 0.15, xmax = 9.85, ymin = 5.15, ymax = 7.25, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.5) +
  annotate("text", x = 5, y = 6.72, label = "4 Frozen ECG Encoders x 3 Architectures", fontface = "bold", size = 2.10, color = C_CRIM) +
  annotate("text", x = 5, y = 5.82, label = "1-Lead & Native 12-Lead ECGFounder (0% MIMIC overlap)\nCODE 12-Lead ResNet1d (0% MIMIC) | HuBERT-ECG Transformer\n+ Same-ECG 12-Lead Machine Summary (97.3% matched)", size = 1.65, color = C_INK, lineheight = 1.15) +

  annotate("rect", xmin = 0.15, xmax = 9.85, ymin = 2.60, ymax = 4.65, fill = "#F0FDFA", color = C_TEAL, linewidth = 0.5) +
  annotate("text", x = 5, y = 4.15, label = "5-Gate Open-Source Audit Toolkit", fontface = "bold", size = 2.10, color = C_TEAL) +
  annotate("text", x = 5, y = 3.25, label = "handover_dim_audit (MIT, pytest -W error 6/6 pass)\nLeakage | Dim + Shuffle Neg-Control | Cal-Gated Offset\nProspective Recalibration ROI | TRIPOD+AI Fairness", size = 1.65, color = C_INK, lineheight = 1.15) +

  annotate("rect", xmin = 0.15, xmax = 9.85, ymin = 0.25, ymax = 2.10, fill = "#FFF7ED", color = C_AMBER, linewidth = 0.5) +
  annotate("text", x = 5, y = 1.62, label = "Core Governance Finding", fontface = "bold", size = 2.05, color = C_AMBER) +
  annotate("text", x = 5, y = 0.85, label = "1-param tabular recalibration (|CITL| halved, NB@10% 0.858)\noutperforms uncalibrated 1,024-dim ECG fusion (NB 0.601)", size = 1.68, color = C_INK, lineheight = 1.15) +
  labs(title = "1. Multi-Encoder & Governance Scope") +
  theme_void(base_family = FONT_FAM) +
  theme(plot.title = element_text(size = 7.7, face = "bold", color = C_INK, margin = margin(b = 3)),
        plot.margin = margin(2, 3, 2, 2, "mm"))

r2_m_sum <- read_csv(file.path(dl_dir, "r2_01_events_capacity_summary_mimic.csv"), show_col_types = FALSE)
r1_m_dt  <- read_csv(file.path(dl_dir, "r1_01_dim_tuning_mimic.csv"), show_col_types = FALSE)

ga_curve <- bind_rows(
  r1_m_dt %>% filter(arm == "Tuned_OptBlend") %>% transmute(k = k_pca, val = test_auroc, series = "Real ECG (Tuned OptBlend)"),
  r1_m_dt %>% filter(arm == "Fixed_70_30") %>% transmute(k = k_pca, val = test_auroc, series = "Real ECG (Fixed 70/30)"),
  r2_m_sum %>% filter(mode == "Shuffled_ECG_NegControl", train_frac == 1.0, arm == "Fixed_70_30") %>%
    transmute(k = k_pca, val = test_auroc_mean, series = "Shuffled ECG Neg-Control")
) %>% mutate(kf = factor(k, levels = c(0, 4, 8, 16, 32, 64, 128, 256)))

ga_mid <- ggplot(ga_curve, aes(x = kf, y = val, color = series, linetype = series, shape = series, group = series)) +
  geom_hline(yintercept = 0.7957, linetype = "dotted", color = C_TEAL, linewidth = 0.55) +
  geom_line(linewidth = 0.78) +
  geom_point(size = 1.9, fill = "white", stroke = 0.7) +
  annotate("text", x = "128", y = 0.803, label = "8-PC Late Fusion: 0.796", size = 1.95, fontface = "bold", color = C_TEAL) +
  annotate("text", x = "64", y = 0.706, label = "Real ECG degrades 2.6x more\nthan shuffled noise at k=64", size = 1.82, fontface = "bold", color = C_CRIM, lineheight = 1.05) +
  scale_color_manual(values = c("Real ECG (Fixed 70/30)" = C_CRIM, "Real ECG (Tuned OptBlend)" = C_NAVY, "Shuffled ECG Neg-Control" = C_SLATE), name = NULL) +
  scale_linetype_manual(values = c("Real ECG (Fixed 70/30)" = "solid", "Real ECG (Tuned OptBlend)" = "solid", "Shuffled ECG Neg-Control" = "dashed"), name = NULL) +
  scale_shape_manual(values = c("Real ECG (Fixed 70/30)" = 16, "Real ECG (Tuned OptBlend)" = 15, "Shuffled ECG Neg-Control" = 21), name = NULL) +
  scale_y_continuous(limits = c(0.698, 0.812), breaks = seq(0.72, 0.80, 0.02)) +
  labs(title = "2. Two-Mechanism Complexity Tax (MIMIC-IV)",
       subtitle = "Retuning recovers ~1/3; Real ECG steals 55% of tree splits",
       x = "Appended ECG PCs (k; 0 = Stage 2 tabular)", y = "Locked-test AUROC") +
  theme_v11(7.0) +
  theme(legend.position = "bottom", legend.direction = "vertical", legend.spacing.y = unit(0.5, "mm"), legend.margin = margin(t = -3))

ga_enc <- tibble::tribble(
  ~enc, ~lf8, ~fix64,
  "1-Lead ECGFounder",   j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$test_metrics$LF_8PC_Offset$auroc, j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$test_metrics$Concat_Fixed70_30_k64$auroc,
  "12-Lead ECGFounder",  j_enc$encoder_summaries$ECGFounder_12Lead$test_metrics$LF_8PC_Offset$auroc,       j_enc$encoder_summaries$ECGFounder_12Lead$test_metrics$Concat_Fixed70_30_k64$auroc,
  "CODE 12-Lead ResNet", j_enc$encoder_summaries$CODE_12Lead_ResNet1d$test_metrics$LF_8PC_Offset$auroc,    j_enc$encoder_summaries$CODE_12Lead_ResNet1d$test_metrics$Concat_Fixed70_30_k64$auroc,
  "HuBERT-ECG-small*",   j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$test_metrics$LF_8PC_Offset$auroc, j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$test_metrics$Concat_Fixed70_30_k64$auroc
) %>% mutate(enc = factor(enc, levels = rev(enc)))

ga_right <- ggplot(ga_enc, aes(y = enc)) +
  geom_vline(xintercept = 0.79495, linetype = "dotted", color = C_SLATE, linewidth = 0.5) +
  geom_segment(aes(x = fix64, xend = lf8, yend = enc), color = C_MUTE, linewidth = 0.9) +
  geom_point(aes(x = fix64, color = "64-PC Concat", shape = "64-PC Concat"), size = 2.4) +
  geom_point(aes(x = lf8, color = "8-PC Late Fusion", shape = "8-PC Late Fusion"), size = 2.4) +
  geom_text(aes(x = fix64 - 0.003, label = sprintf("%.3f", fix64)), hjust = 1, size = 1.9, color = C_CRIM, fontface = "bold") +
  geom_text(aes(x = lf8 + 0.003, label = sprintf("%.3f", lf8)), hjust = 0, size = 1.9, color = C_TEAL, fontface = "bold") +
  scale_color_manual(values = c("64-PC Concat" = C_CRIM, "8-PC Late Fusion" = C_TEAL), name = NULL) +
  scale_shape_manual(values = c("64-PC Concat" = 17, "8-PC Late Fusion" = 16), name = NULL) +
  scale_x_continuous(limits = c(0.708, 0.818), breaks = seq(0.72, 0.80, 0.02)) +
  labs(title = "3. Universal Across 4 Encoders (1- vs 12-Lead)",
       subtitle = "Dotted = Stage 2 (0.795); *incl. MIMIC SSL pretraining",
       x = "Locked-test AUROC (MIMIC-IV, n = 1,124)", y = NULL) +
  theme_v11(7.0) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

p_ga <- (ga_left | ga_mid | ga_right) + plot_layout(widths = c(1.08, 1.05, 1.02)) +
  plot_annotation(
    title = "Why High-Dimensional ECG Embeddings Degrade Clinical Handover Models: Multi-Encoder Evidence and 5-Gate Governance",
    theme = theme(plot.title = element_text(size = 8.1, face = "bold", color = C_INK, hjust = 0.5, margin = margin(t = 2, b = 3)))
  )
save_pub_figure(p_ga, "Graphical_Abstract_V11", 240, 118)

# ==============================================================================
# 1. FIGURE 1: ARCHITECTURE, COHORTS, TIMING & SCORES (205 x 155 mm)
# ==============================================================================
cat("[1/7] Building Figure 1...\n")
p1a <- ggplot() +
  xlim(0, 10) + ylim(0, 10) +
  annotate("rect", xmin = 0.12, xmax = 3.20, ymin = 5.45, ymax = 9.55, fill = "#F1F5F9", color = C_NAVY, linewidth = 0.5) +
  annotate("text", x = 1.66, y = 9.08, label = "Pre-T0 Tabular Inputs", fontface = "bold", size = 2.0, color = C_NAVY) +
  annotate("text", x = 1.66, y = 7.15, label = "Stage 0: Preop/baseline\nStage 1: Clinical +\nsummary vitals/labs\nStage 2: Continuous\nMAP & HR dynamics", size = 1.75, color = C_INK, lineheight = 1.15) +

  annotate("rect", xmin = 0.12, xmax = 3.20, ymin = 0.55, ymax = 4.65, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.5) +
  annotate("text", x = 1.66, y = 4.18, label = "Pre-T0 500-Hz ECGs", fontface = "bold", size = 2.0, color = C_CRIM) +
  annotate("text", x = 1.66, y = 2.25, label = "Strict T0 truncation\n1-Lead & 12-Lead EF\nCODE 12-Lead ResNet\nHuBERT-ECG-small\n+ Machine Summary", size = 1.74, color = C_INK, lineheight = 1.15) +

  annotate("segment", x = 3.20, xend = 3.88, y = 7.5, yend = 7.5, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.45) +
  annotate("segment", x = 3.20, xend = 3.88, y = 2.6, yend = 2.6, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.45) +
  annotate("segment", x = 3.55, xend = 3.88, y = 2.6, yend = 6.7, linetype = "dashed", color = C_VIOLET, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.42) +

  annotate("rect", xmin = 3.92, xmax = 6.95, ymin = 5.45, ymax = 9.55, fill = "#F5F3FF", color = C_VIOLET, linewidth = 0.5, linetype = "dashed") +
  annotate("text", x = 5.43, y = 9.05, label = "Equal-Budget Stress Test", fontface = "bold", size = 1.72, color = C_VIOLET) +
  annotate("text", x = 5.43, y = 7.12, label = "Append k = 0..256 PCs &\nfull 1,024-dim Ridge;\nper-k retuned XGB, LGBM,\nL2-LR, OptBlend (w*),\n& Shuffled Neg-Control", size = 1.66, color = C_INK, lineheight = 1.15) +

  annotate("rect", xmin = 3.92, xmax = 6.95, ymin = 0.55, ymax = 4.65, fill = "#F0FDFA", color = C_TEAL, linewidth = 0.5) +
  annotate("text", x = 5.43, y = 4.15, label = "Low-Dim / PLS / Ridge Probe", fontface = "bold", size = 1.66, color = C_TEAL) +
  annotate("text", x = 5.43, y = 2.22, label = "Outer 5-fold L2 probe\n(inner 4-fold C tuning)\n8-PC / PLS / Full-D\n-> scalar s_waveform\n(0.0 if ECG fails QC)", size = 1.66, color = C_INK, lineheight = 1.15) +

  annotate("segment", x = 6.95, xend = 7.42, y = 7.5, yend = 7.5, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.45) +
  annotate("segment", x = 6.95, xend = 7.42, y = 2.6, yend = 4.4, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.45) +

  annotate("rect", xmin = 7.47, xmax = 9.90, ymin = 0.55, ymax = 9.55, fill = "#FFF7ED", color = C_CRIM, linewidth = 0.55) +
  annotate("text", x = 8.68, y = 8.80, label = "5-Gate Governance\n& Stage 3 Fusion", fontface = "bold", size = 1.88, color = C_CRIM, lineheight = 1.08) +
  annotate("text", x = 8.68, y = 4.45, label = "1. Split/T0 audit\n2. Dim + Shuffle\n3. Cal-gated offset\n   + exact Stage 2\n   fallback (diff 0)\n4. Prospective\n   recalibration ROI\n5. TRIPOD+AI\n   fairness audit\n\n+ Machine ECG &\n  ECHO LVEF mech.", size = 1.62, color = C_INK, lineheight = 1.14) +
  labs(title = "a   Multi-Encoder & 5-Gate Evaluation Architecture") +
  theme_void(base_family = FONT_FAM) +
  theme(plot.title = element_text(size = 7.8, face = "bold", color = C_INK, margin = margin(b = 3)),
        plot.margin = margin(3, 3, 3, 3, "mm"))

p1b <- ggplot() +
  xlim(0, 10) + ylim(0, 10) +
  annotate("rect", xmin = 0.12, xmax = 4.85, ymin = 7.9, ymax = 9.55, fill = "#EDF5FA", color = C_NAVY, linewidth = 0.5) +
  annotate("text", x = 2.48, y = 9.02, label = "VitalDB Screened: 6,388", fontface = "bold", size = 2.0, color = C_NAVY) +
  annotate("text", x = 2.48, y = 8.35, label = "Excl: eligibility criteria (852)", size = 1.70, color = C_SLATE) +
  annotate("segment", x = 2.48, xend = 2.48, y = 7.9, yend = 7.35, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.4) +
  annotate("rect", xmin = 0.12, xmax = 4.85, ymin = 5.15, ymax = 7.30, fill = "white", color = C_NAVY, linewidth = 0.45) +
  annotate("text", x = 2.48, y = 6.82, label = "Excl: 175 ESRD / dialysis / KT", size = 1.75, color = C_INK) +
  annotate("text", x = 2.48, y = 6.22, label = "1 surgery/patient -> 5,167 all-comers", size = 1.72, color = C_INK) +
  annotate("text", x = 2.48, y = 5.62, label = "18 QC-fail (fallback) -> 5,149 ECG", size = 1.75, fontface = "bold", color = C_NAVY) +
  annotate("segment", x = 2.48, xend = 2.48, y = 5.15, yend = 4.60, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.4) +
  annotate("rect", xmin = 0.12, xmax = 4.85, ymin = 0.65, ymax = 4.55, fill = "#EDF5FA", color = C_NAVY, linewidth = 0.55) +
  annotate("text", x = 2.48, y = 4.08, label = "VitalDB Primary (N = 5,149)", fontface = "bold", size = 2.0, color = C_NAVY) +
  annotate("text", x = 2.48, y = 2.35, label = "Train 3,088 | Cal 1,031 | Test 1,030\nDev vs Test max |SMD| = 0.090\nEvents: 317 (6.2%; Test 63)\n7-d SCr tested: 71.1% (IPOW audit)\nOOT Normotensive: 1,595 (80 ev)", size = 1.74, color = C_INK, lineheight = 1.22) +

  annotate("rect", xmin = 5.15, xmax = 9.88, ymin = 7.9, ymax = 9.55, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.5) +
  annotate("text", x = 7.51, y = 9.02, label = "MIMIC-IV Alive 24h: 7,822", fontface = "bold", size = 2.0, color = C_CRIM) +
  annotate("text", x = 7.51, y = 8.35, label = "Excl: non-open/endovasc. (1,676)", size = 1.68, color = C_SLATE) +
  annotate("segment", x = 7.51, xend = 7.51, y = 7.9, yend = 7.35, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.4) +
  annotate("rect", xmin = 5.15, xmax = 9.88, ymin = 5.15, ymax = 7.30, fill = "white", color = C_CRIM, linewidth = 0.45) +
  annotate("text", x = 7.51, y = 6.82, label = "Excl: 380 invalid/non-ICU ECG", size = 1.75, color = C_INK) +
  annotate("text", x = 7.51, y = 6.22, label = "Excl: 126 pre-T0 RRT / Cr ≥ 4.0", size = 1.75, color = C_INK) +
  annotate("text", x = 7.51, y = 5.62, label = "1 stay/patient -> 5,617 (100% WFDB)", size = 1.70, fontface = "bold", color = C_CRIM) +
  annotate("segment", x = 7.51, xend = 7.51, y = 5.15, yend = 4.60, arrow = arrow(length = unit(1.3, "mm"), type = "closed"), linewidth = 0.4) +
  annotate("rect", xmin = 5.15, xmax = 9.88, ymin = 0.65, ymax = 4.55, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.55) +
  annotate("text", x = 7.51, y = 4.08, label = "MIMIC-IV Primary (N = 5,617)", fontface = "bold", size = 2.0, color = C_CRIM) +
  annotate("text", x = 7.51, y = 2.35, label = "Train 3,369 | Cal 1,124 | Test 1,124\nPrimary SCr: 291 (5.2%) | +UO: 689\nMachine ECG: 97.3% | ECHO: 52.2%\nPrior adm: 26.8% | 2017-19: 906\nOOT Normotensive: 1,186 (47 ev)", size = 1.72, color = C_INK, lineheight = 1.22) +
  labs(title = "b   Dual-Cohort Inclusion, Auxiliary Linkages & Splits") +
  theme_void(base_family = FONT_FAM) +
  theme(plot.title = element_text(size = 7.8, face = "bold", color = C_INK, margin = margin(b = 3)),
        plot.margin = margin(3, 3, 3, 3, "mm"))

df_lt <- read_csv(file.path(dl_dir, "f1_c_mimic_ecg_leadtime.csv"), show_col_types = FALSE)
p1c <- ggplot(df_lt, aes(x = margin_hr)) +
  geom_histogram(binwidth = 1.0, boundary = 0, fill = C_SAND, color = C_CRIM, linewidth = 0.35) +
  geom_vline(xintercept = c(12, 18), linetype = "dashed", color = C_NAVY, linewidth = 0.42) +
  annotate("text", x = 6.0,  y = 1320, label = "< 12 h (6.1%)", size = 2.1, fontface = "bold", color = C_NAVY) +
  annotate("text", x = 15.0, y = 1320, label = "12–18 h (21.3%)", size = 2.1, fontface = "bold", color = C_NAVY) +
  annotate("text", x = 21.2, y = 1320, label = "18–24 h (72.6%)", size = 2.1, fontface = "bold", color = C_CRIM) +
  annotate("label", x = 0.4, y = 1040, hjust = 0, vjust = 1, size = 1.9, fill = "white", color = C_SLATE, linewidth = 0.25,
           label = "MIMIC-IV: 0/5,617 post-T0 leaks\n(median 19.3 h before T0)\nVitalDB: 0/5,149 post-opend samples\n(cutoff ≥ 1.0 s before opend)") +
  scale_x_continuous(breaks = seq(0, 24, 4), limits = c(0, 24.6)) +
  scale_y_continuous(limits = c(0, 1440), expand = c(0, 0)) +
  labs(title = "c   Pre-Handover ECG Lead-Time Distribution",
       x = "Time from in-ICU ECG to T0 = 24 h (hours, MIMIC-IV)", y = "Patients (n)") +
  theme_v11(7.2)

df_wd <- read_csv(file.path(dl_dir, "f1_d_waveform_score_distributions.csv"), show_col_types = FALSE)
df_ws <- read_csv(file.path(dl_dir, "f1_d_waveform_score_stats.csv"), show_col_types = FALSE)
df_wd <- df_wd %>%
  mutate(group_lbl = factor(paste0(cohort, "\n", ifelse(event == 1, "Event", "No event")),
                            levels = c("MIMIC-IV\nEvent", "MIMIC-IV\nNo event", "VitalDB\nEvent", "VitalDB\nNo event")),
         ev_lbl = ifelse(event == 1, "Adverse event", "No event"))
p1d <- ggplot(df_wd, aes(x = wave_z, y = group_lbl, fill = ev_lbl, color = ev_lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_MUTE, linewidth = 0.38) +
  geom_violin(alpha = 0.35, width = 0.72, linewidth = 0.45, trim = TRUE) +
  geom_boxplot(width = 0.18, outlier.shape = NA, fill = "white", color = C_INK, linewidth = 0.45) +
  scale_fill_manual(values = c("No event" = C_SKY, "Adverse event" = C_CRIM), name = NULL) +
  scale_color_manual(values = c("No event" = C_NAVY, "Adverse event" = C_CRIM), name = NULL) +
  scale_x_continuous(limits = c(-2.6, 3.5), breaks = -2:3) +
  annotate("text", x = 3.45, y = 3.55, hjust = 1, size = 2.05, fontface = "bold", color = C_NAVY,
           label = sprintf("VitalDB Pure 8-PC\nMann–Whitney %s", fmt_p(df_ws$p_mannwhitney[df_ws$cohort == "VitalDB"]))) +
  annotate("text", x = 3.45, y = 1.55, hjust = 1, size = 2.05, fontface = "bold", color = C_CRIM,
           label = sprintf("MIMIC-IV 8-PC\nMann–Whitney %s", fmt_p(df_ws$p_mannwhitney[df_ws$cohort == "MIMIC-IV"]))) +
  labs(title = "d   Locked-Test 8-PC Score Distributions",
       x = "Training-standardized ECGFounder score (SD)", y = NULL) +
  theme_v11(7.2) + theme(legend.position = "none")

p_fig1 <- (p1a | p1b) / (p1c | p1d) + plot_layout(heights = c(1.12, 1.0))
save_pub_figure(p_fig1, "Figure_1_Architecture_Cohorts_and_Scores", 205, 156)

# ==============================================================================
# 2. FIGURE 2: EQUAL-BUDGET PER-k RETUNING, SILENT OOF & LEARNERS (204 x 156 mm)
# ==============================================================================
cat("[2/7] Building Figure 2 (Equal-Budget Retuning & Learners)...\n")
d1_m <- read_csv(file.path(dl_dir, "r1_01_dim_tuning_mimic.csv"), show_col_types = FALSE)
d1_v <- read_csv(file.path(dl_dir, "r1_01_dim_tuning_vitaldb.csv"), show_col_types = FALSE)
d2_m <- read_csv(file.path(dl_dir, "r1_02_sup_proj_and_learners_mimic.csv"), show_col_types = FALSE)
d2_v <- read_csv(file.path(dl_dir, "r1_02_sup_proj_and_learners_vitaldb.csv"), show_col_types = FALSE)

k_lvls <- c("0", "4", "8", "16", "32", "64", "128", "256", "1024*")

prep_f2_panel <- function(d1, d2, include_oof = FALSE) {
  sub <- d1 %>%
    filter(arm %in% c("Fixed_70_30", "Tuned_OptBlend", "Tuned_XGB", "Tuned_LR")) %>%
    transmute(k_lbl = as.character(k_pca), val = test_auroc,
              series = recode(arm,
                              "Fixed_70_30" = "Fixed 70/30 (Matched Ref)",
                              "Tuned_OptBlend" = "Tuned OptBlend (w*)",
                              "Tuned_XGB" = "Tuned XGB-only",
                              "Tuned_LR" = "Tuned L2-LR"))
  # Add LightGBM Tuned at k=0,8,64,256
  lgb_rows <- d2 %>%
    filter(grepl("^LGBM_Tuned__k", model)) %>%
    transmute(k_lbl = sub("^LGBM_Tuned__k", "", model), val = test_auroc, series = "Tuned LightGBM")
  # Add Full-1024 Joint Ridge LR
  j1024 <- d2 %>% filter(model == "Joint_TabPlus1024_RidgeLR") %>%
    transmute(k_lbl = "1024*", val = test_auroc, series = "Tuned L2-LR")
  out <- bind_rows(sub, lgb_rows, j1024)
  if (include_oof) {
    oof_r <- d1 %>% filter(arm == "Tuned_OptBlend") %>%
      transmute(k_lbl = as.character(k_pca), val = oof_auroc, series = "Train OOF CV (OptBlend)")
    out <- bind_rows(out, oof_r)
  }
  out %>% mutate(k_lbl = factor(k_lbl, levels = k_lvls))
}

pal_f2 <- c(
  "Train OOF CV (OptBlend)"   = C_MUTE,
  "Tuned OptBlend (w*)"       = C_NAVY,
  "Fixed 70/30 (Matched Ref)" = C_CRIM,
  "Tuned XGB-only"            = C_BLUE,
  "Tuned LightGBM"            = C_TEAL,
  "Tuned L2-LR"               = C_AMBER
)
lty_f2 <- c(
  "Train OOF CV (OptBlend)"   = "dotted",
  "Tuned OptBlend (w*)"       = "solid",
  "Fixed 70/30 (Matched Ref)" = "solid",
  "Tuned XGB-only"            = "dashed",
  "Tuned LightGBM"            = "dotdash",
  "Tuned L2-LR"               = "longdash"
)
shp_f2 <- c(
  "Train OOF CV (OptBlend)"   = 4,
  "Tuned OptBlend (w*)"       = 15,
  "Fixed 70/30 (Matched Ref)" = 16,
  "Tuned XGB-only"            = 21,
  "Tuned LightGBM"            = 17,
  "Tuned L2-LR"               = 18
)

f2_m_df <- prep_f2_panel(d1_m, d2_m, include_oof = TRUE)
p2a <- ggplot(f2_m_df, aes(x = k_lbl, y = val, color = series, linetype = series, shape = series, group = series)) +
  geom_line(linewidth = 0.72) +
  geom_point(size = 1.85, fill = "white", stroke = 0.65) +
  annotate("text", x = "64", y = 0.840, label = "Silent OOF optimism (0.826 -> 0.827)", size = 1.82, color = C_SLATE, fontface = "italic") +
  annotate("text", x = "32", y = 0.694, label = "Irreducible loss after retuning:\nOptBlend k=64: -0.050 (P<0.001)\n1,024-dim Ridge: 0.690 (-0.105)", size = 1.78, color = C_CRIM, fontface = "bold", lineheight = 1.08) +
  scale_color_manual(values = pal_f2, limits = names(pal_f2), drop = FALSE, name = NULL) +
  scale_linetype_manual(values = lty_f2, limits = names(pal_f2), drop = FALSE, name = NULL) +
  scale_shape_manual(values = shp_f2, limits = names(pal_f2), drop = FALSE, name = NULL) +
  scale_y_continuous(limits = c(0.672, 0.852), breaks = seq(0.68, 0.84, 0.04)) +
  labs(title = "a   MIMIC-IV Equal-Budget Per-k Retuning (k = 0..1,024)",
       subtitle = "Retuning recovers ~1/3; all tree & linear learners still degrade",
       x = "Appended ECGFounder PCs (*1,024 = full Ridge concat)", y = "AUROC (Train OOF vs Locked Test)") +
  theme_v11(7.0) + guides(color = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

f2_v_df <- prep_f2_panel(d1_v, d2_v, include_oof = FALSE)
p2b <- ggplot(f2_v_df, aes(x = k_lbl, y = val, color = series, linetype = series, shape = series, group = series)) +
  geom_line(linewidth = 0.72) +
  geom_point(size = 1.85, fill = "white", stroke = 0.65) +
  annotate("text", x = "64", y = 0.836, label = "OptBlend sets w*=1.0 (pure XGB): rescues Fixed +0.022\n(P=0.001), yet zero net gain vs k=0 (P=0.858)", size = 1.74, color = C_NAVY, fontface = "bold", lineheight = 1.06) +
  annotate("text", x = "16", y = 0.688, label = "Linear collapses:\nTuned LR 0.701\n1,024 Ridge 0.680", size = 1.78, color = C_AMBER, fontface = "bold", lineheight = 1.08) +
  scale_color_manual(values = pal_f2, name = NULL) +
  scale_linetype_manual(values = lty_f2, name = NULL) +
  scale_shape_manual(values = shp_f2, name = NULL) +
  scale_y_continuous(limits = c(0.668, 0.850), breaks = seq(0.68, 0.84, 0.04)) +
  labs(title = "b   VitalDB Tree-vs-Linear Bifurcation (k = 0..1,024)",
       subtitle = "Trees hold AUROC (w*=1.0) while linear & fixed blends drop",
       x = "Appended ECGFounder PCs (*1,024 = full Ridge concat)", y = "Locked-test AUROC") +
  theme_v11(7.0) + guides(color = "none", linetype = "none", shape = "none")

# Panel C: Log-loss penalty vs k=0 across MIMIC & VitalDB (OptBlend, LightGBM, Tuned LR)
ll_df <- bind_rows(
  d1_m %>% filter(arm %in% c("Fixed_70_30", "Tuned_OptBlend", "Tuned_LR")) %>%
    group_by(arm) %>% mutate(dll = (test_logloss - test_logloss[k_pca == 0][1]) * 1000) %>% ungroup() %>%
    transmute(cohort = "MIMIC-IV", k_lbl = as.character(k_pca), dll, arm = recode(arm, "Fixed_70_30" = "Fixed 70/30", "Tuned_OptBlend" = "Tuned OptBlend", "Tuned_LR" = "Tuned L2-LR")),
  d1_v %>% filter(arm %in% c("Fixed_70_30", "Tuned_OptBlend", "Tuned_LR")) %>%
    group_by(arm) %>% mutate(dll = (test_logloss - test_logloss[k_pca == 0][1]) * 1000) %>% ungroup() %>%
    transmute(cohort = "VitalDB", k_lbl = as.character(k_pca), dll, arm = recode(arm, "Fixed_70_30" = "Fixed 70/30", "Tuned_OptBlend" = "Tuned OptBlend", "Tuned_LR" = "Tuned L2-LR")),
  d2_m %>% filter(grepl("^LGBM_Tuned__k", model)) %>%
    mutate(dll = (test_logloss - test_logloss[model == "LGBM_Tuned__k0"][1]) * 1000) %>%
    transmute(cohort = "MIMIC-IV", k_lbl = sub("^LGBM_Tuned__k", "", model), dll, arm = "Tuned LightGBM"),
  d2_v %>% filter(grepl("^LGBM_Tuned__k", model)) %>%
    mutate(dll = (test_logloss - test_logloss[model == "LGBM_Tuned__k0"][1]) * 1000) %>%
    transmute(cohort = "VitalDB", k_lbl = sub("^LGBM_Tuned__k", "", model), dll, arm = "Tuned LightGBM")
) %>% mutate(k_lbl = factor(k_lbl, levels = c("0", "4", "8", "16", "32", "64", "128", "256")))

p2c <- ggplot(ll_df, aes(x = k_lbl, y = dll, color = arm, shape = arm, group = arm)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.4) +
  geom_line(linewidth = 0.68) +
  geom_point(size = 1.7, fill = "white", stroke = 0.65) +
  facet_wrap(~cohort, nrow = 1) +
  scale_color_manual(values = c("Fixed 70/30" = C_CRIM, "Tuned OptBlend" = C_NAVY, "Tuned LightGBM" = C_TEAL, "Tuned L2-LR" = C_AMBER), name = NULL) +
  scale_shape_manual(values = c("Fixed 70/30" = 16, "Tuned OptBlend" = 15, "Tuned LightGBM" = 17, "Tuned L2-LR" = 18), name = NULL) +
  labs(title = "c   Probability Error Penalty Across Dimension (ΔLog-Loss vs k = 0)",
       subtitle = "Higher = worse calibration/proper scoring (LightGBM worsens even in VitalDB)",
       x = "Appended ECGFounder PCs (k)", y = "ΔTest Log-Loss (×10⁻³, worse ↑)") +
  theme_v11(7.1) +
  theme(strip.background = element_rect(fill = "#F1F5F9", color = NA), strip.text = element_text(face = "bold", size = 7.0),
        legend.position = "bottom", legend.margin = margin(t = -3))

# Panel D: Paired Bootstrap Forest of Late Fusion (8-PC, PLS-8, Full-1024 Ridge) vs Concat Collapses (MIMIC-IV)
b_m1 <- j_m1_m$paired_bootstraps_seed42
b_m2 <- j_m2_m$paired_bootstraps_seed42
f2d_df <- tibble::tribble(
  ~label, ~est, ~lo, ~hi, ~p, ~grp,
  "8-PC Late Fusion vs Stage 2 (Locked)",    0.0008, -0.0006,  0.0021, 0.267, "Late Fusion (Zero Collapse)",
  "Strict Pure 8-PC LF vs Stage 2 (r=0.999)", b_m2$MIMIC_Pure8PC_CalGated_vs_Stage2$delta_auroc$est, b_m2$MIMIC_Pure8PC_CalGated_vs_Stage2$delta_auroc$ci_lo, b_m2$MIMIC_Pure8PC_CalGated_vs_Stage2$delta_auroc$ci_hi, b_m2$MIMIC_Pure8PC_CalGated_vs_Stage2$delta_auroc$p_boot, "Late Fusion (Zero Collapse)",
  "Nested PLS-8 Late Fusion vs Stage 2",     b_m2$PLS8_Offset_vs_Stage2$delta_auroc$est, b_m2$PLS8_Offset_vs_Stage2$delta_auroc$ci_lo, b_m2$PLS8_Offset_vs_Stage2$delta_auroc$ci_hi, b_m2$PLS8_Offset_vs_Stage2$delta_auroc$p_boot, "Late Fusion (Zero Collapse)",
  "Full 1,024-dim Ridge LF vs Stage 2",      b_m2$Full1024_Ridge_Offset_vs_Stage2$delta_auroc$est, b_m2$Full1024_Ridge_Offset_vs_Stage2$delta_auroc$ci_lo, b_m2$Full1024_Ridge_Offset_vs_Stage2$delta_auroc$ci_hi, b_m2$Full1024_Ridge_Offset_vs_Stage2$delta_auroc$p_boot, "Late Fusion (Zero Collapse)",
  "Tuned LightGBM k=64 vs k=0",              b_m2$LGBM_Tuned_k64_vs_k0$delta_auroc$est, b_m2$LGBM_Tuned_k64_vs_k0$delta_auroc$ci_lo, b_m2$LGBM_Tuned_k64_vs_k0$delta_auroc$ci_hi, b_m2$LGBM_Tuned_k64_vs_k0$delta_auroc$p_boot, "Direct Concatenation Tax",
  "Tuned OptBlend k=64 vs k=0",              b_m1$Tuned_OptBlend__k64_vs_k0$delta_auroc$est, b_m1$Tuned_OptBlend__k64_vs_k0$delta_auroc$ci_lo, b_m1$Tuned_OptBlend__k64_vs_k0$delta_auroc$ci_hi, b_m1$Tuned_OptBlend__k64_vs_k0$delta_auroc$p_boot, "Direct Concatenation Tax",
  "Fixed 70/30 k=64 vs k=0",                 b_m1$Fixed_70_30__k64_vs_k0$delta_auroc$est, b_m1$Fixed_70_30__k64_vs_k0$delta_auroc$ci_lo, b_m1$Fixed_70_30__k64_vs_k0$delta_auroc$ci_hi, b_m1$Fixed_70_30__k64_vs_k0$delta_auroc$p_boot, "Direct Concatenation Tax",
  "Direct 1,024-dim Joint Ridge vs Stage 2", b_m2$Joint_TabPlus1024_RidgeLR_vs_Stage2$delta_auroc$est, b_m2$Joint_TabPlus1024_RidgeLR_vs_Stage2$delta_auroc$ci_lo, b_m2$Joint_TabPlus1024_RidgeLR_vs_Stage2$delta_auroc$ci_hi, b_m2$Joint_TabPlus1024_RidgeLR_vs_Stage2$delta_auroc$p_boot, "Direct Concatenation Tax"
) %>% mutate(label = factor(label, levels = rev(label)))

p2d <- ggplot(f2d_df, aes(x = est, y = label, color = grp, shape = grp)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.24, linewidth = 0.58) +
  geom_point(size = 2.1, fill = "white", stroke = 0.7) +
  geom_text(aes(x = 0.012, label = sprintf("%s (%s)", fmt_signed(est, 3), fmt_p(p))), hjust = 0, size = 1.85, color = C_INK, show.legend = FALSE) +
  scale_color_manual(values = c("Late Fusion (Zero Collapse)" = C_TEAL, "Direct Concatenation Tax" = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("Late Fusion (Zero Collapse)" = 16, "Direct Concatenation Tax" = 17), name = NULL) +
  scale_x_continuous(limits = c(-0.175, 0.145), breaks = c(-0.15, -0.10, -0.05, 0.00, 0.05), labels = function(x) sprintf("%.2f", x)) +
  labs(title = "d   Supervised Projection & Architecture (MIMIC-IV)",
       subtitle = "2,000 paired bootstraps (seed=42); PLS & 1,024-dim LF add <= 0.0005",
       x = "Paired ΔAUROC (95% bootstrap CI)", y = NULL) +
  theme_v11(6.9) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

p2_top <- (p2a | p2b) + plot_layout(guides = "collect") & theme(legend.position = "top", legend.margin = margin(b = -2))
p_fig2 <- p2_top / (p2c | p2d) + plot_layout(heights = c(1.10, 1.0))
save_pub_figure(p_fig2, "Figure_2_EqualBudget_Dimensionality_and_Learners", 214, 166)

# ==============================================================================
# 3. FIGURE 3: EVENTS-CAPACITY, SHUFFLE NEG-CONTROL, SUBSTITUTION PROOF & 4 ENCODERS (212 x 164 mm)
# ==============================================================================
cat("[3/7] Building Figure 3 (Events-Capacity, Shuffle Proof & 4-Encoder Benchmark)...\n")
r2_v_sum <- read_csv(file.path(dl_dir, "r2_01_events_capacity_summary_vitaldb.csv"), show_col_types = FALSE)

prep_f3_surf <- function(df_s) {
  bind_rows(
    df_s %>% filter(mode == "Real_ECG", arm == "Fixed_70_30") %>%
      transmute(k = k_pca, da = delta_auroc_mean, series = sprintf("Real ECG (%.0f%% train, %d ev)", 100 * train_frac, round(events_train))),
    df_s %>% filter(mode == "Shuffled_ECG_NegControl", train_frac == 1.0, arm == "Fixed_70_30") %>%
      transmute(k = k_pca, da = delta_auroc_mean, series = "Shuffled ECG Neg-Control (100%)"),
    df_s %>% filter(mode == "Real_ECG", train_frac == 1.0, arm == "LateFusion_8PC") %>%
      transmute(k = 8, da = delta_auroc_mean, series = "LateFusion 8-PC (all fracs)")
  ) %>% mutate(kf = factor(k, levels = c(0, 4, 8, 16, 32, 64, 128, 256)))
}

s_m_df <- prep_f3_surf(r2_m_sum)
s_v_df <- prep_f3_surf(r2_v_sum)

# Consistent color mapping by order
f3_ab_plot <- function(df_p, title_txt, sub_txt, ylims) {
  real_lvls <- df_p %>% filter(grepl("^Real ECG", series)) %>%
    mutate(pct = as.numeric(sub(".*\\(([0-9]+)%.*", "\\1", series))) %>%
    arrange(pct) %>% pull(series) %>% unique()
  all_lvls <- c(real_lvls, "Shuffled ECG Neg-Control (100%)", "LateFusion 8-PC (all fracs)")
  df_p <- df_p %>% mutate(series = factor(series, levels = all_lvls))
  cols <- setNames(c("#FCA5A5", "#EF4444", "#B91C1C", "#7F1D1D")[seq_along(real_lvls)], real_lvls)
  cols["Shuffled ECG Neg-Control (100%)"] <- C_NAVY
  cols["LateFusion 8-PC (all fracs)"] <- C_TEAL
  ltys <- setNames(rep("solid", length(real_lvls)), real_lvls)
  ltys["Shuffled ECG Neg-Control (100%)"] <- "dashed"
  ltys["LateFusion 8-PC (all fracs)"] <- "solid"
  shps <- setNames(c(21, 22, 24, 16)[seq_along(real_lvls)], real_lvls)
  shps["Shuffled ECG Neg-Control (100%)"] <- 4
  shps["LateFusion 8-PC (all fracs)"] <- 18

  ggplot(df_p, aes(x = kf, y = da, color = series, linetype = series, shape = series, group = series)) +
    geom_hline(yintercept = 0, linetype = "dotted", color = C_SLATE, linewidth = 0.42) +
    geom_line(linewidth = 0.72) +
    geom_point(size = 1.9, fill = "white", stroke = 0.68) +
    scale_color_manual(values = cols, name = NULL) +
    scale_linetype_manual(values = ltys, name = NULL) +
    scale_shape_manual(values = shps, name = NULL) +
    scale_y_continuous(limits = ylims) +
    labs(title = title_txt, subtitle = sub_txt,
         x = "Appended ECG PCs (k)", y = "ΔLocked-Test AUROC vs own k = 0") +
    theme_v11(7.0) +
    theme(legend.position = "bottom", legend.key.width = unit(4.5, "mm"),
          legend.text = element_text(size = 5.9), legend.margin = margin(t = -3)) +
    guides(color = guide_legend(ncol = 2))
}

p3a <- f3_ab_plot(s_m_df, "a   MIMIC-IV Events-Capacity & Shuffled Neg-Control",
                  "Real k=64 drops -0.069 vs Shuffled -0.026 (2.6x worse)", c(-0.085, 0.018))
p3b <- f3_ab_plot(s_v_df, "b   VitalDB Events-Capacity & Shuffled Neg-Control",
                  "Tax deepens -0.019 -> -0.047 (190 -> 48 ev); Real 3.0x Shuffled", c(-0.065, 0.015))

# Panel C: Feature-Substitution Proof (r2_01b)
sub_bar <- tibble::tribble(
  ~cohort, ~metric, ~mode, ~val,
  "MIMIC-IV", "XGB ECG Split Share (%)", "Real ECG", j_sub$mimic$real_ecg$xgb_ecg_split_count_share_pct,
  "MIMIC-IV", "XGB ECG Split Share (%)", "Shuffled", j_sub$mimic$shuffled_ecg_3seed_mean$xgb_ecg_split_count_share_pct,
  "VitalDB",  "XGB ECG Split Share (%)", "Real ECG", j_sub$vitaldb$real_ecg$xgb_ecg_split_count_share_pct,
  "VitalDB",  "XGB ECG Split Share (%)", "Shuffled", j_sub$vitaldb$shuffled_ecg_3seed_mean$xgb_ecg_split_count_share_pct,
  "MIMIC-IV", "XGB OOF-Test Gap (x100)", "Real ECG", j_sub$mimic$real_ecg$xgb_oof_minus_test_gap * 100,
  "MIMIC-IV", "XGB OOF-Test Gap (x100)", "Shuffled", j_sub$mimic$shuffled_ecg_3seed_mean$xgb_oof_minus_test_gap * 100,
  "VitalDB",  "XGB OOF-Test Gap (x100)", "Real ECG", j_sub$vitaldb$real_ecg$xgb_oof_minus_test_gap * 100,
  "VitalDB",  "XGB OOF-Test Gap (x100)", "Shuffled", j_sub$vitaldb$shuffled_ecg_3seed_mean$xgb_oof_minus_test_gap * 100
) %>% mutate(grp_x = paste0(cohort, "\n", ifelse(grepl("Split", metric), "Split %", "Gap x100")),
             metric = factor(metric, levels = c("XGB ECG Split Share (%)", "XGB OOF-Test Gap (x100)")))

p3c <- ggplot(sub_bar, aes(x = cohort, y = val, fill = mode)) +
  geom_col(position = position_dodge(width = 0.70), width = 0.60, color = C_INK, linewidth = 0.32) +
  geom_text(aes(label = sprintf("%.1f", val)), position = position_dodge(width = 0.70), vjust = -0.35, size = 1.95, fontface = "bold", color = C_INK) +
  facet_wrap(~metric, scales = "free_y") +
  scale_fill_manual(values = c("Real ECG" = C_CRIM, "Shuffled" = C_SKY), name = NULL) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.22))) +
  labs(title = "c   Mechanism Proof: Split Cannibalization (k = 64)",
       subtitle = "Real ECG steals more splits & widens OOF-Test gap in both cohorts",
       x = NULL, y = "Metric value") +
  theme_v11(7.0) +
  theme(strip.background = element_rect(fill = "#F1F5F9", color = NA), strip.text = element_text(face = "bold", size = 6.7),
        legend.position = "bottom", legend.margin = margin(t = -3))

# Panel D: 4-Encoder x 3-Architecture x 1-Lead vs Native 12-Lead Head-to-Head (MIMIC-IV, n=5,617)
enc_df <- tibble::tribble(
  ~enc, ~arm, ~auroc,
  "1-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",      "8-PC Late Fusion",  j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$test_metrics$LF_8PC_Offset$auroc,
  "1-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",      "Full-D Ridge LF",   j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$test_metrics$LF_FullD_Offset$auroc,
  "1-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",      "Tuned LR k=64",     j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$test_metrics$Concat_TunedLR_k64$auroc,
  "1-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",      "Fixed 70/30 k=64",  j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$test_metrics$Concat_Fixed70_30_k64$auroc,
  "12-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",     "8-PC Late Fusion",  j_enc$encoder_summaries$ECGFounder_12Lead$test_metrics$LF_8PC_Offset$auroc,
  "12-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",     "Full-D Ridge LF",   j_enc$encoder_summaries$ECGFounder_12Lead$test_metrics$LF_FullD_Offset$auroc,
  "12-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",     "Tuned LR k=64",     j_enc$encoder_summaries$ECGFounder_12Lead$test_metrics$Concat_TunedLR_k64$auroc,
  "12-Lead ECGFounder\n(1D-RegNet, 0% MIMIC)",     "Fixed 70/30 k=64",  j_enc$encoder_summaries$ECGFounder_12Lead$test_metrics$Concat_Fixed70_30_k64$auroc,
  "CODE 12-Lead ResNet\n(1.56M CODE, 0% MIMIC)",   "8-PC Late Fusion",  j_enc$encoder_summaries$CODE_12Lead_ResNet1d$test_metrics$LF_8PC_Offset$auroc,
  "CODE 12-Lead ResNet\n(1.56M CODE, 0% MIMIC)",   "Full-D Ridge LF",   j_enc$encoder_summaries$CODE_12Lead_ResNet1d$test_metrics$LF_FullD_Offset$auroc,
  "CODE 12-Lead ResNet\n(1.56M CODE, 0% MIMIC)",   "Tuned LR k=64",     j_enc$encoder_summaries$CODE_12Lead_ResNet1d$test_metrics$Concat_TunedLR_k64$auroc,
  "CODE 12-Lead ResNet\n(1.56M CODE, 0% MIMIC)",   "Fixed 70/30 k=64",  j_enc$encoder_summaries$CODE_12Lead_ResNet1d$test_metrics$Concat_Fixed70_30_k64$auroc,
  "HuBERT-ECG-small*\n(12-Lead SSL Transf.)",      "8-PC Late Fusion",  j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$test_metrics$LF_8PC_Offset$auroc,
  "HuBERT-ECG-small*\n(12-Lead SSL Transf.)",      "Full-D Ridge LF",   j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$test_metrics$LF_FullD_Offset$auroc,
  "HuBERT-ECG-small*\n(12-Lead SSL Transf.)",      "Tuned LR k=64",     j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$test_metrics$Concat_TunedLR_k64$auroc,
  "HuBERT-ECG-small*\n(12-Lead SSL Transf.)",      "Fixed 70/30 k=64",  j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$test_metrics$Concat_Fixed70_30_k64$auroc,
  "Free 12-Lead Machine\nSummary (97.3% match)",   "8-PC Late Fusion",  0.7954,
  "Free 12-Lead Machine\nSummary (97.3% match)",   "Fixed 70/30 k=64",  0.7848
) %>% mutate(
  enc = factor(enc, levels = rev(unique(enc))),
  arm = factor(arm, levels = c("8-PC Late Fusion", "Full-D Ridge LF", "Tuned LR k=64", "Fixed 70/30 k=64"))
)

p3d <- ggplot(enc_df, aes(x = auroc, y = enc, color = arm, shape = arm)) +
  geom_vline(xintercept = 0.79495, linetype = "dotted", color = C_INK, linewidth = 0.5) +
  geom_point(size = 2.25, position = position_dodge(width = 0.58), fill = "white", stroke = 0.72) +
  annotate("text", x = 0.7965, y = 5.38, hjust = 0, label = "Stage 2 (0.795)", size = 1.85, color = C_SLATE, fontface = "bold") +
  scale_color_manual(values = c("8-PC Late Fusion" = C_TEAL, "Full-D Ridge LF" = C_NAVY, "Tuned LR k=64" = C_AMBER, "Fixed 70/30 k=64" = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("8-PC Late Fusion" = 16, "Full-D Ridge LF" = 21, "Tuned LR k=64" = 18, "Fixed 70/30 k=64" = 17), name = NULL) +
  scale_x_continuous(limits = c(0.718, 0.815), breaks = seq(0.72, 0.80, 0.02)) +
  labs(title = "d   4-Encoder x 3-Architecture Benchmark (MIMIC-IV, n=5,617)",
       subtitle = "Native 12-lead & SSL Transformer (*incl. MIMIC SSL) hit identical 0.795 ceiling",
       x = "Locked-test AUROC (Machine row: Offset LF vs 18-feat Concat)", y = NULL) +
  theme_v11(6.9) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3)) +
  guides(color = guide_legend(ncol = 2))

p_fig3 <- (p3a | p3b) / (p3c | p3d) + plot_layout(heights = c(1.05, 1.02))
save_pub_figure(p_fig3, "Figure_3_Events_Capacity_Shuffle_and_MultiEncoder", 214, 166)

# ==============================================================================
# 4. FIGURE 4: NORMOTENSIVE BLACK-BOX DISSECTION (MACHINE ECG + LVEF + FIRTH) (212 x 162 mm)
# ==============================================================================
cat("[4/7] Building Figure 4 (Normotensive Machine-ECG + LVEF Dissection)...\n")
prof_mm <- read_csv(file.path(dl_dir, "r1_03_machine_ecg_normo_profile.csv"), show_col_types = FALSE)

dis_df <- bind_rows(
  prof_mm %>% filter(metric %in% c("mm_sinus", "mm_paced", "mm_af_afl", "mm_qrs_ms", "mm_pr_ms", "mm_qtcf_ms", "mm_bbb_ivcd", "mm_stt_abn", "mm_hr_bpm")) %>%
    transmute(
      label = recode(metric,
                     "mm_sinus" = "Sinus rhythm (46.5% vs 94.4%)",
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
    label = "Pre-T0 ECHO LVEF (55% vs 55%, NS)",
    smd = j_kdigo$part_4b_echo_lvef$oot_normotensive_lvef_profile$lvef_smd,
    domain = "Pre-T0 ECHO LVEF (n=620)"
  )
) %>% arrange(desc(abs(smd))) %>% mutate(label = factor(label, levels = rev(label)))

p4a <- ggplot(dis_df, aes(x = smd, y = label, color = domain, shape = domain)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_segment(aes(x = 0, xend = smd, yend = label), linewidth = 0.85) +
  geom_point(size = 2.3, fill = "white", stroke = 0.72) +
  geom_text(aes(x = smd + ifelse(smd >= 0, 0.05, -0.05), hjust = ifelse(smd >= 0, 0, 1), label = fmt_signed(smd, 2)),
            size = 1.95, fontface = "bold", color = C_INK, show.legend = FALSE) +
  scale_color_manual(values = c("12-Lead Machine ECG (n=1,147)" = C_CRIM, "Pre-T0 ECHO LVEF (n=620)" = C_TEAL), name = NULL) +
  scale_shape_manual(values = c("12-Lead Machine ECG (n=1,147)" = 16, "Pre-T0 ECHO LVEF (n=620)" = 18), name = NULL) +
  scale_x_continuous(limits = c(-1.55, 0.95), breaks = seq(-1.5, 0.75, 0.5)) +
  labs(title = "a   Black-Box Dissection (MIMIC-IV Normotensive)",
       subtitle = "53.5% non-sinus (10x paced, 19x AF) — NOT reduced LVEF (P=0.448)",
       x = "Signed SMD (High >= Q75 vs Low < Q75 8-PC score)", y = NULL) +
  theme_v11(7.0) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

# Panel B: Progressive Firth Attenuation Ladder (Machine ECG + ECHO LVEF + Temporal Non-Replication)
att_m <- j_mach$normotensive_firth_attenuation$OOT_All_Normo_Matched
att_e <- j_kdigo$part_4b_echo_lvef$firth_attenuation_ladder
lad_df <- tibble::tribble(
  ~step, ~or, ~lo, ~hi, ~p, ~grp,
  "Matched OOT: Stage 2 only (n=1,147)",            att_m$M0_Stage2_only$or, att_m$M0_Stage2_only$ci_lo, att_m$M0_Stage2_only$ci_hi, att_m$M0_Stage2_only$p_plrt, "Machine ECG Ladder",
  "+ Machine AF / Paced (n=1,147)",                 att_m$M1_Stage2_plus_AF_Paced$or, att_m$M1_Stage2_plus_AF_Paced$ci_lo, att_m$M1_Stage2_plus_AF_Paced$ci_hi, att_m$M1_Stage2_plus_AF_Paced$p_plrt, "Machine ECG Ladder",
  "+ Full Machine ECG + LeadTime + HR",             att_m$M3_M2_plus_LeadTime_and_HR$or, att_m$M3_M2_plus_LeadTime_and_HR$ci_lo, att_m$M3_M2_plus_LeadTime_and_HR$ci_hi, att_m$M3_M2_plus_LeadTime_and_HR$p_plrt, "Machine ECG Ladder",
  "Restrict No-AF & No-Paced (n=1,024)",            att_m$M6_Restrict_NoAF_NoPaced_Stage2Adj$or, att_m$M6_Restrict_NoAF_NoPaced_Stage2Adj$ci_lo, att_m$M6_Restrict_NoAF_NoPaced_Stage2Adj$ci_hi, att_m$M6_Restrict_NoAF_NoPaced_Stage2Adj$p_plrt, "Machine ECG Ladder",
  "ECHO-180d: Stage 2 only (n=620)",                att_e$E0_Echo180d_Stage2_only$or, att_e$E0_Echo180d_Stage2_only$ci_lo, att_e$E0_Echo180d_Stage2_only$ci_hi, att_e$E0_Echo180d_Stage2_only$p_plrt, "ECHO LVEF Ladder",
  "ECHO-180d: + Continuous LVEF (n=620)",           att_e$E1_Echo180d_Stage2_plus_LVEF_cont$or, att_e$E1_Echo180d_Stage2_plus_LVEF_cont$ci_lo, att_e$E1_Echo180d_Stage2_plus_LVEF_cont$ci_hi, att_e$E1_Echo180d_Stage2_plus_LVEF_cont$p_plrt, "ECHO LVEF Ladder",
  "Restrict Preserved LVEF >=50% (n=472)",          att_e$E8_Restrict_PreservedLVEF_ge50_Stage2Adj$or, att_e$E8_Restrict_PreservedLVEF_ge50_Stage2Adj$ci_lo, att_e$E8_Restrict_PreservedLVEF_ge50_Stage2Adj$ci_hi, att_e$E8_Restrict_PreservedLVEF_ge50_Stage2Adj$p_plrt, "ECHO LVEF Ladder",
  "ECHO + Full Machine ECG (n=596)",                att_e$E7_EchoMM_Stage2_plus_LVEF_plus_FullMachineECG$or, att_e$E7_EchoMM_Stage2_plus_LVEF_plus_FullMachineECG$ci_lo, att_e$E7_EchoMM_Stage2_plus_LVEF_plus_FullMachineECG$ci_hi, att_e$E7_EchoMM_Stage2_plus_LVEF_plus_FullMachineECG$p_plrt, "ECHO LVEF Ladder",
  "2017-2019 Temporal Holdout (n=436, 17 ev)",      1.13, 0.74, 1.72, 0.562, "Non-Replication Control"
) %>% mutate(step = factor(step, levels = rev(step)))

p4b <- ggplot(lad_df, aes(x = or, y = step, color = grp, shape = grp)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.24, linewidth = 0.56) +
  geom_point(size = 2.05, fill = "white", stroke = 0.7) +
  geom_text(aes(x = hi * 1.05, label = sprintf("%.2f (%s)", or, fmt_p(p))), hjust = 0, size = 1.82, color = C_INK, show.legend = FALSE) +
  scale_color_manual(values = c("Machine ECG Ladder" = C_NAVY, "ECHO LVEF Ladder" = C_TEAL, "Non-Replication Control" = C_SLATE), name = NULL) +
  scale_shape_manual(values = c("Machine ECG Ladder" = 16, "ECHO LVEF Ladder" = 18, "Non-Replication Control" = 21), name = NULL) +
  scale_x_log10(limits = c(0.68, 5.2), breaks = c(0.75, 1.0, 1.5, 2.0, 3.0)) +
  labs(title = "b   Firth Attenuation Ladder (MIMIC-IV)",
       subtitle = "Zero LVEF attenuation; partial by rhythm; null in 2017–19",
       x = "Firth aOR per +1 SD 8-PC score (log scale, 95% profile CI)", y = NULL) +
  theme_v11(6.9) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3)) +
  guides(color = guide_legend(nrow = 2))

# Panel C: Cross-Cohort & Multi-Encoder Normotensive Firth Comparison
kd_n <- j_kdigo$part_4a_urine_kdigo$retrained_full_kdigo_std_pipeline$oot_normotensive_firth_stage2adj
f4c_df <- tibble::tribble(
  ~lbl, ~or, ~lo, ~hi, ~p, ~src,
  "MIMIC 1-Lead Pure 8-PC (Primary)",    j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$normotensive_firth$OOT_Normo_Stage2Adj$or, j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$normotensive_firth$OOT_Normo_Stage2Adj$ci_lo, j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$normotensive_firth$OOT_Normo_Stage2Adj$ci_hi, j_enc$encoder_summaries$ECGFounder_1Lead_LeadII$normotensive_firth$OOT_Normo_Stage2Adj$p_plrt, "1-Lead ECGFounder",
  "MIMIC Full-KDIGO SCr+UO (113 ev)",    kd_n$or, kd_n$ci_lo, kd_n$ci_hi, kd_n$p_plrt, "1-Lead ECGFounder",
  "MIMIC 12-Lead ECGFounder (8-PC)",     j_enc$encoder_summaries$ECGFounder_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$or, j_enc$encoder_summaries$ECGFounder_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$ci_lo, j_enc$encoder_summaries$ECGFounder_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$ci_hi, j_enc$encoder_summaries$ECGFounder_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$p_plrt, "12-Lead Encoders",
  "MIMIC CODE 12-Lead ResNet (8-PC)",    j_enc$encoder_summaries$CODE_12Lead_ResNet1d$normotensive_firth$OOT_Normo_Stage2Adj$or, j_enc$encoder_summaries$CODE_12Lead_ResNet1d$normotensive_firth$OOT_Normo_Stage2Adj$ci_lo, j_enc$encoder_summaries$CODE_12Lead_ResNet1d$normotensive_firth$OOT_Normo_Stage2Adj$ci_hi, j_enc$encoder_summaries$CODE_12Lead_ResNet1d$normotensive_firth$OOT_Normo_Stage2Adj$p_plrt, "12-Lead Encoders",
  "MIMIC HuBERT-ECG-small (8-PC)",       j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$or, j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$ci_lo, j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$ci_hi, j_enc$encoder_summaries$HuBERT_ECG_Small_12Lead$normotensive_firth$OOT_Normo_Stage2Adj$p_plrt, "12-Lead Encoders",
  "VitalDB Pure 8-PC (Joint+HR)",        1.63, 1.13, 2.33, 0.008, "VitalDB Noncardiac",
  "VitalDB Pure 8-PC (IPOW-Weighted)",   1.80, 1.15, 2.80, 0.010, "VitalDB Noncardiac"
) %>% mutate(lbl = factor(lbl, levels = rev(lbl)))

p4c <- ggplot(f4c_df, aes(x = or, y = lbl, color = src, shape = src)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.24, linewidth = 0.56) +
  geom_point(size = 2.05, fill = "white", stroke = 0.7) +
  geom_text(aes(x = hi * 1.05, label = sprintf("%.2f (%s)", or, fmt_p(p))), hjust = 0, size = 1.85, color = C_INK, show.legend = FALSE) +
  scale_color_manual(values = c("1-Lead ECGFounder" = C_CRIM, "12-Lead Encoders" = C_VIOLET, "VitalDB Noncardiac" = C_NAVY), name = NULL) +
  scale_shape_manual(values = c("1-Lead ECGFounder" = 16, "12-Lead Encoders" = 17, "VitalDB Noncardiac" = 15), name = NULL) +
  scale_x_log10(limits = c(0.72, 4.9), breaks = c(0.75, 1.0, 1.5, 2.0, 3.0)) +
  labs(title = "c   Cross-Encoder & Cross-Cohort Normotensive Signal",
       subtitle = "Exploratory signal is encoder-dependent (stronger in 1-lead 8-PC)",
       x = "Firth aOR per +1 SD (log scale, 95% CI)", y = NULL) +
  theme_v11(6.9) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

# Panel D: 4-Phenotype Event Rates (Normotension x Score)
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
  geom_text(aes(y = ci_hi_pct + 0.75, label = sprintf("%.1f%%", rate_pct)), position = position_dodge(width = 0.72), size = 1.85, fontface = "bold", color = C_INK) +
  scale_fill_manual(values = c("VitalDB" = C_NAVY, "MIMIC-IV" = C_CRIM), name = NULL) +
  scale_y_continuous(limits = c(0, 26.5), breaks = seq(0, 25, 5), expand = c(0, 0)) +
  labs(title = "d   Normotension x 8-PC Phenotypes (95% Wilson CI)",
       subtitle = "Interaction Adj. Stage 2: MIMIC P=0.030 | VitalDB P=0.923 (exploratory)",
       x = NULL, y = "Observed adverse event rate (%)") +
  theme_v11(7.0) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

p_fig4 <- (p4a | p4b) / (p4c | p4d) + plot_layout(heights = c(1.06, 1.0))
save_pub_figure(p_fig4, "Figure_4_Normotensive_Dissection_MachineECG_and_LVEF", 214, 164)

# ==============================================================================
# 5. FIGURE 5: PROSPECTIVE RECALIBRATION RESCUE, TRIAGE CIs, FAIRNESS & FULL KDIGO (214 x 164 mm)
# ==============================================================================
cat("[5/7] Building Figure 5 (Prospective Recalibration, Triage CIs, Fairness & Full KDIGO)...\n")
rec_dt <- read_csv(file.path(dl_dir, "r1_04b_temporal_recalibration_rescue.csv"), show_col_types = FALSE) %>%
  filter(design == "A_Prospective_2008_13_Adapt_2014_16_Eval_2017_19") %>%
  mutate(short = factor(c("Uncalibrated\nStage 2", "1-Param Tabular\nIntercept Recal", "2-Param Tabular\nLogistic Recal",
                          "Uncalibrated\n+8-PC ECG", "1-Param Recal\n+8-PC ECG"),
                        levels = rev(c("Uncalibrated\nStage 2", "1-Param Tabular\nIntercept Recal", "2-Param Tabular\nLogistic Recal",
                                       "Uncalibrated\n+8-PC ECG", "1-Param Recal\n+8-PC ECG"))),
         hi_grp = ifelse(grepl("1-Param Tabular", short), "Best (Zero ECG)", ifelse(grepl("Uncalibrated\n\\+8-PC", short), "Uncalibrated ECG", "Comparator")))

p5a <- ggplot(rec_dt, aes(x = nb_10pct_per100, y = short, fill = hi_grp)) +
  geom_col(width = 0.62, color = C_INK, linewidth = 0.35) +
  geom_text(aes(x = nb_10pct_per100 + 0.02, label = sprintf("NB=%.3f | CITL=%+.2f | LL=%.4f", nb_10pct_per100, citl, log_loss)),
            hjust = 0, size = 1.82, fontface = "bold", color = C_INK) +
  scale_fill_manual(values = c("Best (Zero ECG)" = C_TEAL, "Uncalibrated ECG" = C_CRIM, "Comparator" = C_SKY), name = NULL) +
  scale_x_continuous(limits = c(0, 1.88), breaks = seq(0, 1.6, 0.4), expand = c(0, 0)) +
  labs(title = "a   Prospective 2017–2019 Recalibration Rescue (n=906, 37 ev)",
       subtitle = "2008–13 train -> 2014–16 adapt -> 2017–19 blind eval; 1-param beats ECG",
       x = "Net Benefit at 10% risk threshold (per 100 handovers)", y = NULL) +
  theme_v11(6.9) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

# Panel B: Fixed-Budget Triage Paired CIs (Table 3: Stage 3 vs Stage 1, all crossing 0!)
t3_ci <- read_csv(file.path(dl_dir, "r1_04a_table3_triage_paired_ci.csv"), show_col_types = FALSE) %>%
  filter(contrast == "Stage3_vs_Stage1") %>%
  mutate(lbl = paste0(cohort, " Top-", capacity_pct, "%"),
         lbl = factor(lbl, levels = rev(c("VitalDB Top-10%", "VitalDB Top-15%", "VitalDB Top-20%", "MIMIC-IV Top-10%", "MIMIC-IV Top-15%", "MIMIC-IV Top-20%"))))

p5b <- ggplot(t3_ci, aes(x = delta_per1000, y = lbl, color = cohort)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.45) +
  geom_errorbar(aes(xmin = delta_per1000_ci_lo, xmax = delta_per1000_ci_hi), orientation = "y", width = 0.24, linewidth = 0.6) +
  geom_point(size = 2.2) +
  geom_text(aes(x = delta_per1000_ci_hi + 0.35, label = sprintf("%+.1f (%s)", delta_per1000, fmt_p(p_boot))), hjust = 0, size = 1.88, color = C_INK, show.legend = FALSE) +
  scale_color_manual(values = c("MIMIC-IV" = C_CRIM, "VitalDB" = C_NAVY), name = NULL) +
  scale_x_continuous(limits = c(-12.5, 13.5), breaks = seq(-10, 10, 5)) +
  labs(title = "b   Fixed-Budget Event Capture: Stage 3 vs Stage 1",
       subtitle = "All 6 paired bootstrap CIs cross zero (P = 0.233 to 1.000)",
       x = "ΔEvents captured per 1,000 handovers (95% paired CI)", y = NULL) +
  theme_v11(7.0) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

# Panel C: TRIPOD+AI 2024 Subgroup Calibration Fairness (MIMIC-IV + VitalDB OOT Stage 3)
fair_dt <- read_csv(file.path(dl_dir, "r1_04a_fairness_audit_full.csv"), show_col_types = FALSE) %>%
  filter(model == "M3", split == "out_of_train", dimension %in% c("Sex", "Age", "Reported_Race_Social")) %>%
  filter(subgroup != "Other/Unknown/Declined") %>%
  mutate(
    oe_num = suppressWarnings(as.numeric(oe_ratio)),
    is_ne = is.na(oe_num) | events < 10,
    lbl = paste0(ifelse(cohort == "MIMIC-IV", "MIMIC: ", "VitalDB: "), subgroup, " (ev=", events, ")"),
    lbl = factor(lbl, levels = rev(unique(lbl)))
  )

p5c <- ggplot(fair_dt, aes(y = lbl)) +
  annotate("rect", xmin = 0.85, xmax = 1.15, ymin = -Inf, ymax = Inf, fill = "#F0FDFA", alpha = 0.45) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = C_SLATE, linewidth = 0.45) +
  geom_segment(data = fair_dt %>% filter(!is_ne), aes(x = 1.0, xend = oe_num, yend = lbl, color = cohort), linewidth = 0.8) +
  geom_point(data = fair_dt %>% filter(!is_ne), aes(x = oe_num, color = cohort, shape = cohort), size = 2.2) +
  geom_text(data = fair_dt %>% filter(!is_ne), aes(x = oe_num + ifelse(oe_num >= 1.0, 0.04, -0.04), hjust = ifelse(oe_num >= 1.0, 0, 1), label = sprintf("O/E=%.2f", oe_num)), size = 1.82, color = C_INK, fontface = "bold") +
  geom_text(data = fair_dt %>% filter(is_ne), aes(x = 1.0, label = "NE (<10 events — suppressed)"), size = 1.85, color = C_SLATE, fontface = "italic") +
  scale_color_manual(values = c("MIMIC-IV" = C_CRIM, "VitalDB" = C_NAVY), name = NULL) +
  scale_shape_manual(values = c("MIMIC-IV" = 16, "VitalDB" = 15), name = NULL) +
  scale_x_continuous(limits = c(0.55, 1.55), breaks = seq(0.6, 1.4, 0.2)) +
  labs(title = "c   TRIPOD+AI 2024 Subgroup Calibration Audit (OOT Stage 3)",
       subtitle = "Sex well-calibrated (0.99-1.02); MIMIC age drift (<65 vs >=75); NE flagged",
       x = "Observed / Expected event ratio (ideal = 1.0; shaded ±15%)", y = NULL) +
  theme_v11(6.8) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

# Panel D: Full-KDIGO (SCr+UO, 689 ev) & Secondary Outcome Benchmarks
kd_tr <- j_kdigo$part_4a_urine_kdigo$locked_model_transfer_eval$Full_KDIGO_Standard$metrics
kd_st <- j_kdigo$part_4a_urine_kdigo$locked_model_transfer_eval$Full_KDIGO_StrictConsec$metrics
kd_re <- j_kdigo$part_4a_urine_kdigo$retrained_full_kdigo_std_pipeline$test_metrics

mm_t <- master$mimic_primary_v10$stage_metrics$locked_test
vv_t <- master$vitaldb_primary_pure8pc$stage_metrics$locked_test
vi_t <- master$v9_secondary_benchmarks_reference$vitaldb_postop_7d_aki_ipow$stage_metrics$locked_test

sec_v11 <- tibble::tribble(
  ~bench, ~s2, ~s3, ~c64,
  "MIMIC Primary SCr (291 ev)",         mm_t$M2$auroc, mm_t$M3$auroc, mm_t$M_naive64$auroc,
  "MIMIC Full-KDIGO Strict (Transfer)", kd_st$Locked_Stage2$auroc, kd_st$Locked_Stage3_8PC$auroc, kd_st$Locked_Fixed64PC$auroc,
  "MIMIC Full-KDIGO Std (Transfer)",    kd_tr$Locked_Stage2$auroc, kd_tr$Locked_Stage3_8PC$auroc, kd_tr$Locked_Fixed64PC$auroc,
  "MIMIC Full-KDIGO Std (Retrained)",   kd_re$Stage2_Retrained$auroc, kd_re$Stage3_8PC_CalGated_Retrained$auroc, kd_re$Fixed64PC_Concat_Retrained$auroc,
  "VitalDB Primary SCr (317 ev)",       vv_t$M2$auroc, vv_t$M3$auroc, vv_t$M_naive64$auroc,
  "VitalDB IPOW 7-d AKI (57 ev)",       vi_t$M2$auroc, vi_t$M3$auroc, vi_t$M_naive64$auroc
) %>% mutate(bench = factor(bench, levels = rev(bench))) %>%
  pivot_longer(cols = c(s2, s3, c64), names_to = "m", values_to = "auroc") %>%
  mutate(m = recode(m, "s2" = "Stage 2 (Tabular)", "s3" = "Stage 3 (8-PC LF)", "c64" = "Fixed 64-PC Concat"))

p5d <- ggplot(sec_v11, aes(x = auroc, y = bench, color = m, shape = m)) +
  geom_point(size = 2.2, position = position_dodge(width = 0.45), fill = "white", stroke = 0.7) +
  scale_color_manual(values = c("Stage 2 (Tabular)" = C_NAVY, "Stage 3 (8-PC LF)" = C_TEAL, "Fixed 64-PC Concat" = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("Stage 2 (Tabular)" = 21, "Stage 3 (8-PC LF)" = 16, "Fixed 64-PC Concat" = 17), name = NULL) +
  scale_x_continuous(limits = c(0.635, 0.825), breaks = seq(0.65, 0.80, 0.05)) +
  labs(title = "d   Full-KDIGO (SCr + UO, 689 ev) Sensitivity",
       subtitle = "Stage 3 >= Stage 2 >> 64-PC persists after doubling events",
       x = "Locked-test AUROC", y = NULL) +
  theme_v11(6.9) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3)) +
  guides(color = guide_legend(nrow = 2))

p_fig5 <- (p5a | p5b) / (p5c | p5d) + plot_layout(heights = c(1.0, 1.06))
save_pub_figure(p_fig5, "Figure_5_DCA_Recalibration_Rescue_and_Fairness", 214, 166)

# ==============================================================================
# 6. SUPPLEMENTARY FIGURE S1: GOVERNANCE, IPOW, ERA CALIBRATION & GAMMA (205 x 154 mm)
# ==============================================================================
cat("[6/7] Building Supplementary Figure S1...\n")
dur_dt  <- read_csv(file.path(dl_dir, "s1_b_vital_duration.csv"), show_col_types = FALSE) %>% filter(!is.na(department))
ipow_dt <- read_csv(file.path(dl_dir, "s1_c_ipow_smd_balance.csv"), show_col_types = FALSE) %>% mutate(covariate = factor(covariate, levels = rev(covariate)))
era_dt  <- read_csv(file.path(dl_dir, "s1_d_mimic_temporal_stability.csv"), show_col_types = FALSE) %>%
  group_by(anchor_year_group) %>% summarise(obs = 100 * mean(post_t0_major_adverse_30d), m1 = 100 * mean(p_M1), m3 = 100 * mean(p_M3), .groups = "drop")
gam_dt  <- read_csv(file.path(dl_dir, "s1_e_gamma_extended_grid.csv"), show_col_types = FALSE)

ps1a <- ggplot(dur_dt, aes(x = reorder(department, operation_duration_min, FUN = median), y = operation_duration_min)) +
  geom_boxplot(fill = C_SKY, color = C_NAVY, outlier.size = 0.5, outlier.alpha = 0.25, linewidth = 0.45) +
  coord_flip(ylim = c(0, 600)) +
  labs(title = "a   VitalDB Verified Surgical Duration by Service", x = NULL, y = "Duration (min; window 0–600)") +
  theme_v11(7.1)

ps1b <- ggplot(ipow_dt, aes(y = covariate)) +
  geom_vline(xintercept = 0.10, linetype = "dashed", color = C_CRIM, linewidth = 0.45) +
  geom_segment(aes(x = smd_ipow, xend = smd_unweighted, yend = covariate), color = C_MUTE, linewidth = 0.55) +
  geom_point(aes(x = smd_unweighted, color = "Unweighted", shape = "Unweighted"), size = 2.0, fill = "white", stroke = 0.65) +
  geom_point(aes(x = smd_ipow, color = "IPOW-weighted", shape = "IPOW-weighted"), size = 2.1) +
  scale_color_manual(values = c("Unweighted" = C_CRIM, "IPOW-weighted" = C_NAVY), name = NULL) +
  scale_shape_manual(values = c("Unweighted" = 21, "IPOW-weighted" = 16), name = NULL) +
  scale_x_continuous(limits = c(0, max(ipow_dt$smd_unweighted) * 1.12)) +
  labs(title = "b   VitalDB IPOW Covariate Balance", subtitle = "Train-fitted weights; full max |SMD| = 0.079 (test 0.117)",
       x = "Absolute standardized mean difference (|SMD|)", y = NULL) +
  theme_v11(7.1) + theme(legend.position = "top", legend.margin = margin(b = -4))

era_long <- era_dt %>% pivot_longer(cols = c(obs, m1, m3), names_to = "series", values_to = "rate") %>%
  mutate(series = recode(series, "obs" = "Observed", "m1" = "Stage 1 pred.", "m3" = "Stage 3 pred."))
ps1c <- ggplot(era_long, aes(x = anchor_year_group, y = rate, color = series, shape = series, group = series, linetype = series)) +
  geom_line(linewidth = 0.68) + geom_point(size = 2.1, fill = "white", stroke = 0.7) +
  scale_color_manual(values = c("Observed" = C_INK, "Stage 1 pred." = C_NAVY, "Stage 3 pred." = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("Observed" = 15, "Stage 1 pred." = 21, "Stage 3 pred." = 18), name = NULL) +
  scale_linetype_manual(values = c("Observed" = "solid", "Stage 1 pred." = "dashed", "Stage 3 pred." = "solid"), name = NULL) +
  labs(title = "c   MIMIC-IV Out-of-Train Calibration Across Eras", x = "Anchor year group", y = "MAKE-30-type incidence (%)") +
  theme_v11(7.1) + theme(legend.position = "top", legend.margin = margin(b = -4))

m_hit125 <- master$gamma_extended_grid_0_to_5$MIMIC_IV$pct_hit_upper_125
m_hit500 <- master$gamma_extended_grid_0_to_5$MIMIC_IV$pct_hit_upper_500
v_hit125 <- master$gamma_extended_grid_0_to_5$VitalDB_Pure8PC$pct_hit_upper_125
v_hit500 <- master$gamma_extended_grid_0_to_5$VitalDB_Pure8PC$pct_hit_upper_500
gam_plot <- gam_dt %>% group_by(cohort) %>%
  mutate(delta_ll = (cal_log_loss - cal_log_loss[gamma == 0][1]) * 1000,
         coh_lbl = ifelse(cohort == "MIMIC_IV", "MIMIC-IV", "VitalDB (Pure 8-PC)")) %>% ungroup()

ps1d <- ggplot(gam_plot, aes(x = gamma, y = delta_ll, color = coh_lbl, linetype = coh_lbl, shape = coh_lbl)) +
  geom_hline(yintercept = 0, linetype = "dotted", color = C_MUTE, linewidth = 0.4) +
  geom_vline(xintercept = 1.25, linetype = "dashed", color = C_SLATE, linewidth = 0.45) +
  geom_line(linewidth = 0.75) + geom_point(size = 1.8, fill = "white", stroke = 0.65) +
  annotate("text", x = 1.35, y = 0.032, hjust = 0, size = 1.9, color = C_SLATE, label = "Locked upper bound (1.25)") +
  annotate("label", x = 4.95, y = min(gam_plot$delta_ll) * 0.96, hjust = 1, vjust = 0, size = 1.9, fill = "#F8FAFC", color = C_INK, linewidth = 0.25,
           label = sprintf("200 Cal Bootstraps hitting bound:\nMIMIC: %.1f%% at 1.25 | %.1f%% at 5.0\nVitalDB: %.1f%% at 1.25 | %.1f%% at 5.0", m_hit125, m_hit500, v_hit125, v_hit500)) +
  scale_color_manual(values = c("MIMIC-IV" = C_CRIM, "VitalDB (Pure 8-PC)" = C_NAVY), name = NULL) +
  scale_linetype_manual(values = c("MIMIC-IV" = "solid", "VitalDB (Pure 8-PC)" = "dashed"), name = NULL) +
  scale_shape_manual(values = c("MIMIC-IV" = 16, "VitalDB (Pure 8-PC)" = 21), name = NULL) +
  scale_y_continuous(limits = c(min(gam_plot$delta_ll) * 1.06, 0.065)) +
  labs(title = "d   Extended Gate γ ∈ [0, 5.0] Boundary Audit", subtitle = "Upper-bound selection dominated; deterministic fallback when β≈0",
       x = "Calibration multiplier γ", y = "ΔCalibration log-loss (×10⁻³)") +
  theme_v11(7.1) + theme(legend.position = "top", legend.margin = margin(b = -4))

p_s1 <- (ps1a | ps1b) / (ps1c | ps1d)
save_pub_figure(p_s1, "Supplementary_Figure_S1_Governance_IPOW_and_Gamma", 205, 154)

# ==============================================================================
# 7. SUPPLEMENTARY FIGURE S2: ABLATION, SUPERVISED PROJECTION & PROFILES (220 x 165 mm)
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
  geom_text(aes(x = hi * 1.05, label = sprintf("%.2f (P=%.3f)", or, p)), hjust = 0, size = 1.85, position = position_dodge(width = 0.48), show.legend = FALSE) +
  scale_color_manual(values = c("All Normo (+HR)" = C_NAVY, "Strict Low M1 (+HR)" = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("All Normo (+HR)" = 16, "Strict Low M1 (+HR)" = 18), name = NULL) +
  scale_x_log10(limits = c(0.85, 8.6), breaks = c(1.0, 1.5, 2.0, 3.0, 4.5)) +
  labs(title = "a   VitalDB HR/HRV Ablation (Firth + end15m_hr)", subtitle = "Pure 8-PC probe yielded larger Firth aORs without explicit HRV",
       x = "Firth aOR per 1-SD (log scale, 95% profile CI)", y = NULL) +
  theme_v11(7.0) + theme(legend.position = "bottom", legend.margin = margin(t = -3))

# Panel B: Supervised Projection (PLS-2/4/8, Full-1024 Ridge/ENet) + MLP-32 vs Stage 2 across BOTH cohorts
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
       subtitle = "Rules out PCA loss; direct 1,024-dim concat drops >0.105",
       x = "Locked-test AUROC", y = NULL) +
  theme_v11(6.9) + theme(legend.position = "bottom", legend.margin = margin(t = -3))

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
    geom_text(aes(x = lbl_x, hjust = ifelse(signed_smd >= 0, 0, 1), label = fmt_signed(signed_smd, 2)), size = 1.95, color = C_INK, show.legend = FALSE) +
    scale_color_manual(values = c("Higher in high score" = C_CRIM, "Lower in high score" = C_NAVY), name = NULL) +
    scale_shape_manual(values = c("Higher in high score" = 16, "Lower in high score" = 21), name = NULL) +
    scale_x_continuous(limits = xlims) +
    labs(title = title_txt, x = "Signed SMD (High vs low 8-PC score)", y = NULL) +
    theme_v11(7.0) + theme(legend.position = "none")
}

ps2c <- plot_s2_prof("s2_c_vitaldb_pure8pc_interpretability.csv", "c   VitalDB Pure 8-PC Clinical/HRV Profile (n = 1,595)", c(-1.35, 1.38), extra_keep = c("hrv_sd2", "hrv_sdnn", "end15m_map"))
ps2d <- plot_s2_prof("s2_d_mimic_interpretability.csv", "d   MIMIC-IV 8-PC Clinical Profile (n = 1,186)", c(-0.75, 0.75), extra_keep = c("end6h_hr_mean", "end6h_map_mean"))

p_s2 <- (ps2a | ps2b) / (ps2c | ps2d)
save_pub_figure(p_s2, "Supplementary_Figure_S2_Ablation_SupervisedProj_and_Profiles", 222, 166)

cat("ALL 8 V11 PUBLICATION FIGURES GENERATED SUCCESSFULLY!\n")
