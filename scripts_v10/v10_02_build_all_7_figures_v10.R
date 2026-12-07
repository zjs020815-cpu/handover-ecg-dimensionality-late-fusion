#!/usr/bin/env Rscript
# ==============================================================================
# v10_02_build_all_7_figures_v10.R
# Builds all 7 multi-panel publication figures (PDF + SVG + 600-DPI PNG):
#   - Graphical_Abstract_V10.{pdf,svg,_600dpi.png}
#   - Figure_1_Architecture_Cohorts_and_Scores.{pdf,svg,_600dpi.png}
#   - Figure_2_Discrimination_Calibration_and_Dimensionality.{pdf,svg,_600dpi.png}
#   - Figure_3_Normotensive_Dissection_and_Firth_Stress.{pdf,svg,_600dpi.png}
#   - Figure_4_DCA_Triage_and_Robustness.{pdf,svg,_600dpi.png}
#   - Supplementary_Figure_S1_Governance_IPOW_and_Gamma.{pdf,svg,_600dpi.png}
#   - Supplementary_Figure_S2_Ablation_Fragmentation_and_Profiles.{pdf,svg,_600dpi.png}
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
v10_root <- Sys.getenv("STUDY43_V10_ROOT", unset = "")
if (!nzchar(v10_root)) v10_root <- default_root
dl_dir   <- file.path(v10_root, "05_LOCKED_TABLES_AND_RESULTS", "data_layers_csv")
res_dir  <- file.path(v10_root, "05_LOCKED_TABLES_AND_RESULTS", "results_locked")
fig_pub  <- file.path(v10_root, "02_SUBMISSION_UPLOAD_READY", "figures")
fig_edit <- file.path(v10_root, "04_FIGURES_MASTER_EDITABLE")
dir.create(fig_pub, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_edit, recursive = TRUE, showWarnings = FALSE)

master <- fromJSON(file.path(res_dir, "MASTER_V10_PURE8PC_LOCKED.json"), simplifyVector = FALSE)

# Grayscale-verified high-contrast scientific palette (distinct luminance + hue)
C_NAVY   <- "#102A43"
C_BLUE   <- "#2B6CB0"
C_SKY    <- "#A3C9E2"
C_CRIM   <- "#B83B1D"
C_AMBER  <- "#F2B880"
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
  if (is.na(p)) return("NA")
  if (p < 0.001) return("P < 0.001")
  sprintf("P = %.3f", p)
}

theme_v10 <- function(bsize = 7.4) {
  theme_classic(base_family = FONT_FAM, base_size = bsize) +
    theme(
      axis.line = element_line(linewidth = 0.42, color = C_INK),
      axis.ticks = element_line(linewidth = 0.36, color = C_INK),
      axis.ticks.length = unit(1.0, "mm"),
      axis.text = element_text(size = bsize - 0.5, color = C_INK),
      axis.title = element_text(size = bsize, face = "bold", color = C_INK),
      plot.title = element_text(size = bsize + 0.7, face = "bold", color = C_INK, hjust = 0, margin = margin(b = 2.5)),
      plot.subtitle = element_text(size = bsize - 0.8, color = C_SLATE, hjust = 0, margin = margin(b = 3.5)),
      legend.background = element_blank(),
      legend.key = element_blank(),
      legend.text = element_text(size = bsize - 0.8, color = C_INK),
      legend.title = element_text(size = bsize - 0.6, face = "bold", color = C_INK),
      plot.background = element_rect(fill = "white", color = NA),
      panel.background = element_rect(fill = "white", color = NA),
      plot.margin = margin(4, 7, 4, 4, "mm")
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
# GRAPHICAL ABSTRACT V10 (235 x 114 mm — Zero Overflow, Zero Label Collisions)
# ==============================================================================
cat("[0/6] Building Graphical Abstract V10...\n")
df_sw <- read_csv(file.path(dl_dir, "f2_pca_dimensionality_sweep.csv"), show_col_types = FALSE)
df_f3e <- read_csv(file.path(dl_dir, "f3_e_firth_and_hc3_stress.csv"), show_col_types = FALSE)
m_int_p <- master$normotension_x_waveform_interactions$MIMIC_OOT_interaction$adj_m2$interaction_firth$p_plrt
v_int_p <- master$normotension_x_waveform_interactions$VitalDB_Pure8PC_OOT_interaction$adj_m2$interaction_firth$p_plrt

ga_left <- ggplot() +
  xlim(0, 10) + ylim(0, 10) +
  annotate("rect", xmin = 0.15, xmax = 9.85, ymin = 8.05, ymax = 9.75, fill = "#F1F5F9", color = C_NAVY, linewidth = 0.5) +
  annotate("text", x = 5, y = 9.20, label = "Dual Non-Overlapping Handover Cohorts", fontface = "bold", size = 2.25, color = C_NAVY) +
  annotate("text", x = 5, y = 8.48, label = "10,766 unique patients | 1 handover/patient | Strict T0 cutoff", size = 1.80, color = C_SLATE) +

  annotate("rect", xmin = 0.15, xmax = 4.85, ymin = 5.25, ymax = 7.65, fill = "#EDF5FA", color = C_NAVY, linewidth = 0.45) +
  annotate("text", x = 2.50, y = 7.22, label = "VitalDB Noncardiac", fontface = "bold", size = 2.10, color = C_NAVY) +
  annotate("text", x = 2.50, y = 6.38, label = "N = 5,149 (T0 = opend)\nDeath / 7d AKI (6.2%)", size = 1.85, color = C_INK, lineheight = 1.15) +
  annotate("text", x = 2.50, y = 5.58, label = "500-Hz Lead-II ECG", fontface = "italic", size = 1.75, color = C_SLATE) +

  annotate("rect", xmin = 5.15, xmax = 9.85, ymin = 5.25, ymax = 7.65, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.45) +
  annotate("text", x = 7.50, y = 7.22, label = "MIMIC-IV Cardiac ICU", fontface = "bold", size = 2.10, color = C_CRIM) +
  annotate("text", x = 7.50, y = 6.38, label = "N = 5,617 (T0 = 24h ICU)\nMAKE-30-type (5.2%)", size = 1.85, color = C_INK, lineheight = 1.15) +
  annotate("text", x = 7.50, y = 5.58, label = "In-ICU 10-s Lead-II ECG", fontface = "italic", size = 1.75, color = C_SLATE) +

  annotate("segment", x = 2.50, xend = 2.50, y = 5.25, yend = 4.60, arrow = arrow(length = unit(1.6, "mm"), type = "closed"), color = C_INK, linewidth = 0.45) +
  annotate("segment", x = 7.50, xend = 7.50, y = 5.25, yend = 4.60, arrow = arrow(length = unit(1.6, "mm"), type = "closed"), color = C_INK, linewidth = 0.45) +

  annotate("rect", xmin = 0.15, xmax = 9.85, ymin = 2.50, ymax = 4.55, fill = "#F0FDFA", color = C_TEAL, linewidth = 0.5) +
  annotate("text", x = 5, y = 4.05, label = "Unified ECGFounder Morphology Probe", fontface = "bold", size = 2.20, color = C_TEAL) +
  annotate("text", x = 5, y = 3.18, label = "Frozen 1,024-dim -> 8-PC L2 probe (zero explicit HRV)\nHarmonized morphology substrate across cohorts", size = 1.80, color = C_INK, lineheight = 1.18) +

  annotate("segment", x = 5.0, xend = 5.0, y = 2.50, yend = 1.85, arrow = arrow(length = unit(1.6, "mm"), type = "closed"), color = C_INK, linewidth = 0.45) +

  annotate("rect", xmin = 0.15, xmax = 9.85, ymin = 0.15, ymax = 1.80, fill = "#FFFBEB", color = "#B45309", linewidth = 0.45) +
  annotate("text", x = 5, y = 1.32, label = "Matched Integration Modes", fontface = "bold", size = 2.15, color = "#92400E") +
  annotate("text", x = 5, y = 0.65, label = "Direct 4–64 PC concat vs Late scalar stacking\n(with deterministic Stage 2 fallback)", size = 1.78, color = C_INK, lineheight = 1.12) +
  labs(title = "1. Harmonized Landmark-Truncated Design") +
  theme_void(base_family = FONT_FAM) +
  theme(plot.title = element_text(size = 8.0, face = "bold", color = C_INK, margin = margin(b = 4)),
        plot.margin = margin(3, 4, 3, 3, "mm"))

df_sw_ga <- df_sw %>% mutate(k_fac = factor(k_pca, levels = c(4, 8, 16, 32, 64)))
ga_mid <- ggplot(df_sw_ga, aes(x = k_fac, y = auroc, group = cohort, color = cohort, linetype = cohort, shape = cohort)) +
  geom_hline(yintercept = master$mimic_primary_v10$stage_metrics$locked_test$M2$auroc, linetype = "dotted", color = C_CRIM, linewidth = 0.45, alpha = 0.7) +
  geom_hline(yintercept = master$vitaldb_primary_pure8pc$stage_metrics$locked_test$M2$auroc, linetype = "dotted", color = C_NAVY, linewidth = 0.45, alpha = 0.7) +
  geom_line(linewidth = 0.85) +
  geom_point(size = 2.2, fill = "white", stroke = 0.8) +
  geom_text(data = df_sw_ga %>% filter(k_pca %in% c(4, 64)),
            aes(label = sprintf("%.3f", auroc), vjust = ifelse(cohort == "VitalDB", -1.1, 1.8)),
            size = 2.2, fontface = "bold", show.legend = FALSE) +
  scale_color_manual(values = c("MIMIC-IV" = C_CRIM, "VitalDB" = C_NAVY), name = NULL) +
  scale_linetype_manual(values = c("MIMIC-IV" = "solid", "VitalDB" = "dashed"), name = NULL) +
  scale_shape_manual(values = c("MIMIC-IV" = 16, "VitalDB" = 21), name = NULL) +
  scale_y_continuous(limits = c(0.685, 0.835), breaks = seq(0.70, 0.82, 0.04)) +
  annotate("label", x = 0.68, y = 0.692, hjust = 0, vjust = 0, size = 1.90, fill = "#FFF5F5", color = C_CRIM, linewidth = 0.25, fontface = "bold", lineheight = 1.15,
           label = "MIMIC 64-PC vs Late fusion:\n−0.072 AUROC (P_Holm < 0.001)\nStage 3 vs Stage 2: CI ≤ +0.0021") +
  labs(title = "2. High-Dim Concatenation Degrades Models",
       subtitle = "Dotted lines: Stage 2 hemodynamic reference (no ECG)",
       x = "Appended ECGFounder PCs (k)", y = "Locked-test AUROC") +
  theme_v10(7.1) +
  theme(legend.position = "top", legend.key.width = unit(7, "mm"), legend.margin = margin(b = -4))

ga_firth <- df_f3e %>%
  filter(model == "Joint 26/27-Cov+HR (Firth)") %>%
  mutate(short_lbl = c("MIMIC\nAll Normo", "MIMIC\nStrict Low M1", "VitalDB\nAll Normo", "VitalDB\nStrict Low M1"),
         short_lbl = factor(short_lbl, levels = rev(short_lbl)))

ga_right <- ggplot(ga_firth, aes(x = or, y = short_lbl, color = cohort, shape = cohort)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = C_SLATE, linewidth = 0.45) +
  geom_errorbar(aes(xmin = ci_lo, xmax = ci_hi), orientation = "y", width = 0.22, linewidth = 0.65) +
  geom_point(size = 2.4, fill = "white", stroke = 0.85) +
  geom_text(aes(x = ci_hi * 1.06, label = sprintf("%.2f (%s)", or, ifelse(p_val < 0.001, "<.001", sprintf("%.3f", p_val)))),
            hjust = 0, size = 2.05, fontface = "bold", show.legend = FALSE) +
  scale_color_manual(values = c("MIMIC-IV" = C_CRIM, "VitalDB" = C_NAVY), guide = "none") +
  scale_shape_manual(values = c("MIMIC-IV" = 16, "VitalDB" = 18), guide = "none") +
  scale_x_log10(limits = c(0.80, 7.6), breaks = c(1.0, 1.5, 2.0, 3.0)) +
  scale_y_discrete(expand = expansion(add = c(1.25, 0.50))) +
  annotate("label", x = 0.83, y = 0.05, hjust = 0, vjust = 0, size = 1.90, fill = "#F8FAFC", color = C_INK, linewidth = 0.25, lineheight = 1.15,
           label = sprintf("Normotension × Score Interaction (Adj. M2):\nMIMIC-IV %s | VitalDB %s\nPure 8-PC (zero HRV); hypothesis-generating", fmt_p(m_int_p), fmt_p(v_int_p))) +
  labs(title = "3. Exploratory Normotensive Morphology Signal",
       subtitle = "Out-of-train Firth aOR (retained joint covs + HR)",
       x = "Firth aOR per 1-SD score (log scale, 95% profile CI)", y = NULL) +
  theme_v10(7.1)

p_ga <- (ga_left | ga_mid | ga_right) + plot_layout(widths = c(1.06, 1.0, 1.12)) +
  plot_annotation(
    title = "ECG Embedding Dimensionality and Late Fusion in Surgical Handover Risk Prediction: A Dual-Cohort Benchmark",
    theme = theme(plot.title = element_text(size = 8.4, face = "bold", color = C_INK, hjust = 0.5, margin = margin(t = 2, b = 4)))
  )
save_pub_figure(p_ga, "Graphical_Abstract_V10", 235, 114)

# ==============================================================================
# FIGURE 1 (205 x 155 mm — Crisp Non-Overlapping Boxes & Clean Histogram)
# ==============================================================================
cat("[1/6] Building Figure 1...\n")
p1a <- ggplot() +
  xlim(0, 10) + ylim(0, 10) +
  annotate("rect", xmin = 0.15, xmax = 3.25, ymin = 5.5, ymax = 9.5, fill = "#F1F5F9", color = C_NAVY, linewidth = 0.5) +
  annotate("text", x = 1.70, y = 9.05, label = "Pre-T0 Tabular Inputs", fontface = "bold", size = 2.05, color = C_NAVY) +
  annotate("text", x = 1.70, y = 7.15, label = "Stage 0: Preop/baseline\nStage 1: Clinical +\nsummary vitals/labs\nStage 2: Continuous\nMAP & HR dynamics", size = 1.80, color = C_INK, lineheight = 1.16) +

  annotate("rect", xmin = 0.15, xmax = 3.25, ymin = 0.6, ymax = 4.6, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.5) +
  annotate("text", x = 1.70, y = 4.15, label = "Pre-T0 500-Hz ECG", fontface = "bold", size = 2.05, color = C_CRIM) +
  annotate("text", x = 1.70, y = 2.25, label = "Strict T0 truncation\nVitalDB: opend − 1 s\nMIMIC: in-ICU [0–24 h]\nFrozen ECGFounder\n(1,024-dim Lead-II)", size = 1.78, color = C_INK, lineheight = 1.16) +

  annotate("segment", x = 3.25, xend = 3.95, y = 7.5, yend = 7.5, arrow = arrow(length = unit(1.4, "mm"), type = "closed"), linewidth = 0.45) +
  annotate("segment", x = 3.25, xend = 3.95, y = 2.6, yend = 2.6, arrow = arrow(length = unit(1.4, "mm"), type = "closed"), linewidth = 0.45) +
  annotate("segment", x = 3.60, xend = 3.95, y = 2.6, yend = 6.7, linetype = "dashed", color = C_VIOLET, arrow = arrow(length = unit(1.4, "mm"), type = "closed"), linewidth = 0.42) +

  annotate("rect", xmin = 4.00, xmax = 7.00, ymin = 5.5, ymax = 9.5, fill = "#F5F3FF", color = C_VIOLET, linewidth = 0.5, linetype = "dashed") +
  annotate("text", x = 5.50, y = 9.05, label = "Matched Concatenation", fontface = "bold", size = 2.00, color = C_VIOLET) +
  annotate("text", x = 5.50, y = 7.15, label = "Append k = 4, 8, 16,\n32, or 64 ECG PCs into\nidentical Stage 2 pipe\n(5-fold XGB + L2 LR,\nPlatt calibration)", size = 1.78, color = C_INK, lineheight = 1.16) +

  annotate("rect", xmin = 4.00, xmax = 7.00, ymin = 0.6, ymax = 4.6, fill = "#F0FDFA", color = C_TEAL, linewidth = 0.5) +
  annotate("text", x = 5.50, y = 4.15, label = "8-PC ECGFounder Probe", fontface = "bold", size = 2.00, color = C_TEAL) +
  annotate("text", x = 5.50, y = 2.25, label = "Outer 5-fold L2 probe\n(inner 4-fold C tuning)\n-> scalar s_waveform\n(zero explicit HRV;\n0.0 if ECG fails QC)", size = 1.75, color = C_INK, lineheight = 1.15) +

  annotate("segment", x = 7.00, xend = 7.50, y = 7.5, yend = 7.5, arrow = arrow(length = unit(1.4, "mm"), type = "closed"), linewidth = 0.45) +
  annotate("segment", x = 7.00, xend = 7.50, y = 2.6, yend = 4.4, arrow = arrow(length = unit(1.4, "mm"), type = "closed"), linewidth = 0.45) +

  annotate("rect", xmin = 7.55, xmax = 9.88, ymin = 0.6, ymax = 9.5, fill = "#FFF7ED", color = C_CRIM, linewidth = 0.55) +
  annotate("text", x = 8.71, y = 8.75, label = "Stage 3 Late\nScalar Fusion", fontface = "bold", size = 2.05, color = C_CRIM, lineheight = 1.08) +
  annotate("text", x = 8.71, y = 4.55, label = "Non-negative\nmeta-stacking\n(γ ∈ [0, 1.25])\n\nDeterministic\nfallback to\nStage 2 when\nβ_wave ≈ 0,\nγ = 0, or ECG\nfails QC\n\nExploratory\nnormotensive\nFirth & HC3", size = 1.72, color = C_INK, lineheight = 1.14) +
  labs(title = "a   Landmark-Truncated Dual-Path Evaluation Architecture") +
  theme_void(base_family = FONT_FAM) +
  theme(plot.title = element_text(size = 8.0, face = "bold", color = C_INK, margin = margin(b = 3)),
        plot.margin = margin(3, 3, 3, 3, "mm"))

p1b <- ggplot() +
  xlim(0, 10) + ylim(0, 10) +
  annotate("rect", xmin = 0.12, xmax = 4.85, ymin = 7.9, ymax = 9.55, fill = "#EDF5FA", color = C_NAVY, linewidth = 0.5) +
  annotate("text", x = 2.48, y = 9.02, label = "VitalDB Screened: 6,388", fontface = "bold", size = 2.05, color = C_NAVY) +
  annotate("text", x = 2.48, y = 8.35, label = "Excl: initial eligibility criteria (852)", size = 1.72, color = C_SLATE) +
  annotate("segment", x = 2.48, xend = 2.48, y = 7.9, yend = 7.35, arrow = arrow(length = unit(1.4, "mm"), type = "closed"), linewidth = 0.4) +

  annotate("rect", xmin = 0.12, xmax = 4.85, ymin = 5.15, ymax = 7.30, fill = "white", color = C_NAVY, linewidth = 0.45) +
  annotate("text", x = 2.48, y = 6.82, label = "Excl: 175 ESRD / dialysis / KT", size = 1.78, color = C_INK) +
  annotate("text", x = 2.48, y = 6.22, label = "1 surgery/patient -> 5,167 all-comers", size = 1.75, color = C_INK) +
  annotate("text", x = 2.48, y = 5.62, label = "18 QC-fail (fallback) -> 5,149 ECG", size = 1.78, fontface = "bold", color = C_NAVY) +
  annotate("segment", x = 2.48, xend = 2.48, y = 5.15, yend = 4.60, arrow = arrow(length = unit(1.4, "mm"), type = "closed"), linewidth = 0.4) +

  annotate("rect", xmin = 0.12, xmax = 4.85, ymin = 0.65, ymax = 4.55, fill = "#EDF5FA", color = C_NAVY, linewidth = 0.55) +
  annotate("text", x = 2.48, y = 4.08, label = "VitalDB Primary (N = 5,149)", fontface = "bold", size = 2.05, color = C_NAVY) +
  annotate("text", x = 2.48, y = 2.35, label = "Train 3,088 | Cal 1,031 | Test 1,030\nDev vs Test max |SMD| = 0.090\nEvents: 317 (6.2%; Test 63)\n7-d SCr tested: 71.1%\nOOT Normotensive: 1,595 (80 ev)", size = 1.78, color = C_INK, lineheight = 1.22) +

  annotate("rect", xmin = 5.15, xmax = 9.88, ymin = 7.9, ymax = 9.55, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.5) +
  annotate("text", x = 7.51, y = 9.02, label = "MIMIC-IV Alive 24h: 7,822", fontface = "bold", size = 2.05, color = C_CRIM) +
  annotate("text", x = 7.51, y = 8.35, label = "Excl: non-open/endovasc./ambig. (1,676)", size = 1.68, color = C_SLATE) +
  annotate("segment", x = 7.51, xend = 7.51, y = 7.9, yend = 7.35, arrow = arrow(length = unit(1.4, "mm"), type = "closed"), linewidth = 0.4) +

  annotate("rect", xmin = 5.15, xmax = 9.88, ymin = 5.15, ymax = 7.30, fill = "white", color = C_CRIM, linewidth = 0.45) +
  annotate("text", x = 7.51, y = 6.82, label = "Excl: 380 non-in-ICU / invalid ECG", size = 1.75, color = C_INK) +
  annotate("text", x = 7.51, y = 6.22, label = "Excl: 126 pre-T0 RRT / Cr >= 4.0", size = 1.75, color = C_INK) +
  annotate("text", x = 7.51, y = 5.62, label = "1 stay/patient -> 5,617 (99.4% CVICU)", size = 1.72, fontface = "bold", color = C_CRIM) +
  annotate("segment", x = 7.51, xend = 7.51, y = 5.15, yend = 4.60, arrow = arrow(length = unit(1.4, "mm"), type = "closed"), linewidth = 0.4) +

  annotate("rect", xmin = 5.15, xmax = 9.88, ymin = 0.65, ymax = 4.55, fill = "#FDF2EE", color = C_CRIM, linewidth = 0.55) +
  annotate("text", x = 7.51, y = 4.08, label = "MIMIC-IV Primary (N = 5,617)", fontface = "bold", size = 2.05, color = C_CRIM) +
  annotate("text", x = 7.51, y = 2.35, label = "Train 3,369 | Cal 1,124 | Test 1,124\nDev vs Test max |SMD| = 0.083\nEvents: 291 (5.2%; Test 58)\n7-d SCr 99.95% | Prior adm 26.8%\nOOT Normotensive: 1,186 (47 ev)", size = 1.78, color = C_INK, lineheight = 1.22) +
  labs(title = "b   Dual-Cohort Inclusion, Zero-Overlap Splits & Balance") +
  theme_void(base_family = FONT_FAM) +
  theme(plot.title = element_text(size = 8.0, face = "bold", color = C_INK, margin = margin(b = 3)),
        plot.margin = margin(3, 3, 3, 3, "mm"))

df_lt <- read_csv(file.path(dl_dir, "f1_c_mimic_ecg_leadtime.csv"), show_col_types = FALSE)
p1c <- ggplot(df_lt, aes(x = margin_hr)) +
  geom_histogram(binwidth = 1.0, boundary = 0, fill = C_AMBER, color = C_CRIM, linewidth = 0.35) +
  geom_vline(xintercept = c(12, 18), linetype = "dashed", color = C_NAVY, linewidth = 0.42) +
  annotate("text", x = 6.0,  y = 1320, label = "< 12 h (6.1%)", size = 2.15, fontface = "bold", color = C_NAVY) +
  annotate("text", x = 15.0, y = 1320, label = "12–18 h (21.3%)", size = 2.15, fontface = "bold", color = C_NAVY) +
  annotate("text", x = 21.2, y = 1320, label = "18–24 h (72.6%)", size = 2.15, fontface = "bold", color = C_CRIM) +
  annotate("label", x = 0.4, y = 1040, hjust = 0, vjust = 1, size = 1.95, fill = "white", color = C_SLATE, linewidth = 0.25,
           label = "MIMIC-IV: 0/5,617 post-T0 leaks\n(median 19.3 h before T0)\nVitalDB: 0/5,149 post-opend samples\n(cutoff >= 1.0 s before opend)") +
  scale_x_continuous(breaks = seq(0, 24, 4), limits = c(0, 24.6)) +
  scale_y_continuous(limits = c(0, 1440), expand = c(0, 0)) +
  labs(title = "c   Pre-Handover ECG Lead-Time Distribution",
       x = "Time from in-ICU ECG to T0 = 24 h (hours, MIMIC-IV)", y = "Patients (n)") +
  theme_v10(7.3)

df_wd <- read_csv(file.path(dl_dir, "f1_d_waveform_score_distributions.csv"), show_col_types = FALSE)
df_ws <- read_csv(file.path(dl_dir, "f1_d_waveform_score_stats.csv"), show_col_types = FALSE)
df_wd <- df_wd %>%
  mutate(group_lbl = factor(paste0(cohort, "\n", ifelse(event == 1, "Event", "No event")),
                            levels = c("MIMIC-IV\nEvent", "MIMIC-IV\nNo event", "VitalDB\nEvent", "VitalDB\nNo event")),
         ev_lbl = ifelse(event == 1, "Adverse event", "No event"))

p_mw_v <- df_ws$p_mannwhitney[df_ws$cohort == "VitalDB"]
p_mw_m <- df_ws$p_mannwhitney[df_ws$cohort == "MIMIC-IV"]

p1d <- ggplot(df_wd, aes(x = wave_z, y = group_lbl, fill = ev_lbl, color = ev_lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_MUTE, linewidth = 0.38) +
  geom_violin(alpha = 0.35, width = 0.72, linewidth = 0.45, trim = TRUE) +
  geom_boxplot(width = 0.18, outlier.shape = NA, fill = "white", color = C_INK, linewidth = 0.45) +
  scale_fill_manual(values = c("No event" = C_SKY, "Adverse event" = C_CRIM), name = NULL) +
  scale_color_manual(values = c("No event" = C_NAVY, "Adverse event" = C_CRIM), name = NULL) +
  scale_x_continuous(limits = c(-2.6, 3.5), breaks = -2:3) +
  annotate("text", x = 3.45, y = 3.55, hjust = 1, size = 2.1, fontface = "bold", color = C_NAVY,
           label = sprintf("VitalDB Pure 8-PC\nMann–Whitney %s", fmt_p(p_mw_v))) +
  annotate("text", x = 3.45, y = 1.55, hjust = 1, size = 2.1, fontface = "bold", color = C_CRIM,
           label = sprintf("MIMIC-IV Pure 8-PC\nMann–Whitney %s", fmt_p(p_mw_m))) +
  labs(title = "d   Locked-Test Pure 8-PC Score Distributions",
       x = "Training-standardized ECGFounder score (SD)", y = NULL) +
  theme_v10(7.3) +
  theme(legend.position = "top", legend.margin = margin(b = -4))

p_fig1 <- (p1a | p1b) / (p1c | p1d) + plot_layout(heights = c(1.06, 1.0))
save_pub_figure(p_fig1, "Figure_1_Architecture_Cohorts_and_Scores", 205, 155)

# ==============================================================================
# FIGURE 2 (205 x 215 mm — Clean 3x2 Layout, Zero Squished Panels!)
# ==============================================================================
cat("[2/6] Building Figure 2 (Clean 3x2 Layout)...\n")
roc_dt <- read_csv(file.path(dl_dir, "f2_a_b_roc_curves.csv"), show_col_types = FALSE)
cal_dt <- read_csv(file.path(dl_dir, "f2_c_d_calibration_deciles.csv"), show_col_types = FALSE)
cnt_dt <- read_csv(file.path(dl_dir, "f2_e_paired_contrasts.csv"), show_col_types = FALSE)

mod_cols <- c("M0" = C_SLATE, "M1" = C_NAVY, "M2" = C_TEAL, "M3" = C_CRIM, "M_naive64" = C_VIOLET)
mod_ltys <- c("M0" = "dashed", "M1" = "solid", "M2" = "twodash", "M3" = "solid", "M_naive64" = "dotted")
mod_lbls <- c("M0" = "Stage 0 (Base)", "M1" = "Stage 1 (Clin)", "M2" = "Stage 2 (+Hemo)", "M3" = "Stage 3 (Fusion)", "M_naive64" = "64-PC concat")

build_roc <- function(coh_k, panel_title, st_obj, show_leg = TRUE) {
  sub <- roc_dt %>% filter(cohort == coh_k, model %in% names(mod_cols)) %>%
    mutate(model = factor(model, levels = c("M0", "M1", "M2", "M3", "M_naive64")))
  ann <- sprintf("Stage 1: %.3f\nStage 2: %.3f\nStage 3: %.3f\n64-PC:   %.3f",
                 st_obj$M1$auroc, st_obj$M2$auroc, st_obj$M3$auroc, st_obj$M_naive64$auroc)
  ggplot(sub, aes(x = fpr, y = tpr, color = model, linetype = model, linewidth = model)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dotted", color = C_MUTE, linewidth = 0.36) +
    geom_line() +
    scale_color_manual(values = mod_cols, labels = mod_lbls, name = NULL) +
    scale_linetype_manual(values = mod_ltys, labels = mod_lbls, name = NULL) +
    scale_linewidth_manual(values = c("M0" = 0.45, "M1" = 0.62, "M2" = 0.60, "M3" = 0.82, "M_naive64" = 0.58), labels = mod_lbls, name = NULL) +
    annotate("label", x = 0.97, y = 0.04, hjust = 1, vjust = 0, size = 2.1, family = "mono", fill = "white", color = C_INK, linewidth = 0.25, label = ann) +
    coord_fixed(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
    scale_x_continuous(breaks = c(0, 0.25, 0.5, 0.75, 1.0)) +
    scale_y_continuous(breaks = c(0, 0.25, 0.5, 0.75, 1.0)) +
    labs(title = panel_title, x = "1 - Specificity", y = "Sensitivity") +
    theme_v10(7.3) +
    theme(legend.position = if (show_leg) "top" else "none",
          legend.key.width = unit(5.5, "mm"),
          legend.margin = margin(b = -4)) +
    guides(color = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2), linewidth = guide_legend(nrow = 2))
}

build_cal <- function(coh_k, panel_title, st_obj) {
  sub <- cal_dt %>% filter(cohort == coh_k, model %in% c("M1", "M3", "M_naive64")) %>%
    mutate(model = factor(model, levels = c("M1", "M3", "M_naive64")))
  mx <- min(0.55, ceiling(max(c(sub$pred_mean, sub$obs_hi), na.rm = TRUE) * 10) / 10 + 0.02)
  ann <- sprintf("Slope / Log-Loss\nS1: %.2f / %.3f\nS3: %.2f / %.3f\n64: %.2f / %.3f",
                 st_obj$M1$cal_slope, st_obj$M1$log_loss,
                 st_obj$M3$cal_slope, st_obj$M3$log_loss,
                 st_obj$M_naive64$cal_slope, st_obj$M_naive64$log_loss)
  ggplot(sub, aes(x = pred_mean, y = obs_rate, color = model, shape = model, linetype = model)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dotted", color = C_MUTE, linewidth = 0.38) +
    geom_errorbar(data = sub %>% filter(model == "M3"), aes(ymin = pmin(obs_lo, mx - 0.005), ymax = pmin(obs_hi, mx - 0.005)),
                  width = 0.015 * mx, linewidth = 0.38, alpha = 0.70, show.legend = FALSE) +
    geom_line(linewidth = 0.62) +
    geom_point(size = 1.85, fill = "white", stroke = 0.65) +
    scale_color_manual(values = c("M1" = C_NAVY, "M3" = C_CRIM, "M_naive64" = C_VIOLET),
                       labels = c("M1" = "Stage 1", "M3" = "Stage 3", "M_naive64" = "64-PC concat"), name = NULL) +
    scale_shape_manual(values = c("M1" = 21, "M3" = 16, "M_naive64" = 4),
                       labels = c("M1" = "Stage 1", "M3" = "Stage 3", "M_naive64" = "64-PC concat"), name = NULL) +
    scale_linetype_manual(values = c("M1" = "dashed", "M3" = "solid", "M_naive64" = "dotted"),
                          labels = c("M1" = "Stage 1", "M3" = "Stage 3", "M_naive64" = "64-PC concat"), name = NULL) +
    annotate("label", x = mx * 0.97, y = mx * 0.03, hjust = 1, vjust = 0, size = 2.05, family = "mono", fill = "white", color = C_INK, linewidth = 0.25, label = ann) +
    coord_fixed(xlim = c(0, mx), ylim = c(0, mx), expand = FALSE) +
    labs(title = panel_title, x = "Predicted risk", y = "Observed proportion") +
    theme_v10(7.3) +
    theme(legend.position = c(0.26, 0.82), legend.key.width = unit(6, "mm"))
}

p2a <- build_roc("VitalDB",  "a   VitalDB Locked-Test ROC (n = 1,030)", master$vitaldb_primary_pure8pc$stage_metrics$locked_test, TRUE)
p2b <- build_cal("VitalDB",  "b   VitalDB Decile Calibration", master$vitaldb_primary_pure8pc$stage_metrics$locked_test)
p2c <- build_roc("MIMIC-IV", "c   MIMIC-IV Locked-Test ROC (n = 1,124)", master$mimic_primary_v10$stage_metrics$locked_test, FALSE)
p2d <- build_cal("MIMIC-IV", "d   MIMIC-IV Decile Calibration", master$mimic_primary_v10$stage_metrics$locked_test)

cnt_plot <- cnt_dt %>%
  mutate(
    row_lbl = paste0(ifelse(cohort == "VitalDB", "VitalDB: ", "MIMIC: "), contrast_label),
    row_lbl = factor(row_lbl, levels = rev(row_lbl)),
    sig_flag = ifelse(!is.na(p_holm), p_holm < 0.05, p_auroc < 0.05),
    d_txt = ifelse(abs(d_auroc) < 0.001, fmt_signed(d_auroc, 4), fmt_signed(d_auroc, 3)),
    p_txt = ifelse(!is.na(p_holm),
                   sprintf("%s (P_Holm%s)", d_txt, ifelse(p_holm < 0.001, "<.001", sprintf("=%.3f", p_holm))),
                   sprintf("%s (P=%.3f)", d_txt, p_auroc))
  )

p2e <- ggplot(cnt_plot, aes(x = d_auroc, y = row_lbl, color = cohort, shape = sig_flag)) +
  geom_hline(yintercept = 4.5, color = C_HAIR, linewidth = 0.45) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = d_auroc_lo, xmax = d_auroc_hi), orientation = "y", width = 0.24, linewidth = 0.58) +
  geom_point(size = 2.1, fill = "white", stroke = 0.7) +
  geom_text(aes(x = 0.115, label = p_txt), hjust = 0, size = 2.05, color = C_INK, show.legend = FALSE) +
  scale_color_manual(values = c("VitalDB" = C_NAVY, "MIMIC-IV" = C_CRIM), guide = "none") +
  scale_shape_manual(values = c("FALSE" = 21, "TRUE" = 18), guide = "none") +
  scale_x_continuous(limits = c(-0.038, 0.225), breaks = c(-0.02, 0.00, 0.04, 0.08),
                     labels = c("−0.02", "0", "+0.04", "+0.08")) +
  labs(title = "e   Paired 2,000-Bootstrap ΔAUROC Contrasts",
       subtitle = "*4-contrast Holm–Bonferroni family; others nominal P",
       x = "Paired ΔAUROC (95% CI)", y = NULL) +
  theme_v10(7.2)

p2f <- ggplot(df_sw_ga, aes(x = k_fac, y = auroc, group = cohort, color = cohort, linetype = cohort, shape = cohort)) +
  geom_errorbar(aes(ymin = auroc_ci_lo, ymax = auroc_ci_hi), width = 0.16, linewidth = 0.48, alpha = 0.65, position = position_dodge(width = 0.26)) +
  geom_line(linewidth = 0.80, position = position_dodge(width = 0.26)) +
  geom_point(size = 2.2, fill = "white", stroke = 0.78, position = position_dodge(width = 0.26)) +
  geom_text(aes(y = ifelse(cohort == "VitalDB", auroc_ci_hi + 0.011, auroc_ci_lo - 0.013),
                label = sprintf("%.3f", auroc)),
            size = 2.10, fontface = "bold", position = position_dodge(width = 0.26), show.legend = FALSE) +
  scale_color_manual(values = c("VitalDB" = C_NAVY, "MIMIC-IV" = C_CRIM), name = NULL) +
  scale_linetype_manual(values = c("VitalDB" = "dashed", "MIMIC-IV" = "solid"), name = NULL) +
  scale_shape_manual(values = c("VitalDB" = 21, "MIMIC-IV" = 16), name = NULL) +
  scale_y_continuous(limits = c(0.625, 0.890), breaks = seq(0.65, 0.85, 0.05)) +
  labs(title = "f   PCA Dimensionality Sweep (k = 4 to 64)",
       subtitle = "Matched Stage 2 hyperparameters (k=8,64: seed-42 CIs)",
       x = "Appended ECGFounder PCA components (k)", y = "Locked-test AUROC (95% CI)") +
  theme_v10(7.2) +
  theme(legend.position = c(0.22, 0.16), legend.key.width = unit(7, "mm"))

p_fig2 <- (p2a | p2b) / (p2c | p2d) / (p2e | p2f) + plot_layout(heights = c(1.0, 1.0, 1.08))
save_pub_figure(p_fig2, "Figure_2_Discrimination_Calibration_and_Dimensionality", 200, 212)

# ==============================================================================
# FIGURE 3 (232 x 168 mm — Zero Clipped Title, Zero Forest Overlap!)
# ==============================================================================
cat("[3/6] Building Figure 3...\n")
pts2d  <- read_csv(file.path(dl_dir, "f3_a_b_joint_risk_plane_pts.csv"), show_col_types = FALSE)
grid2d <- read_csv(file.path(dl_dir, "f3_a_b_joint_risk_grid.csv"), show_col_types = FALSE)
cuts2d <- read_csv(file.path(dl_dir, "f3_a_b_locked_cutoffs.csv"), show_col_types = FALSE)
ph4    <- read_csv(file.path(dl_dir, "f3_c_4phenotype_bars.csv"), show_col_types = FALSE)
dr_dt  <- read_csv(file.path(dl_dir, "f3_d_continuous_dose_response.csv"), show_col_types = FALSE)
sub_dt <- read_csv(file.path(dl_dir, "f3_f_whole_oot_subgroup_forest.csv"), show_col_types = FALSE)

build_plane <- function(coh_k, panel_title) {
  sp <- pts2d %>% filter(cohort == coh_k)
  sg <- grid2d %>% filter(cohort == coh_k)
  xc <- cuts2d$x_cut_z[cuts2d$cohort == coh_k][1]
  yc <- cuts2d$y_cut_z[cuts2d$cohort == coh_k][1]
  ggplot() +
    annotate("rect", xmin = -2.6, xmax = xc, ymin = yc, ymax = 3.2, fill = "#FEF3C7", alpha = 0.72) +
    geom_contour(data = sg, aes(x = gx, y = gy, z = risk_pct), breaks = c(5, 10, 20, 35), color = C_MUTE, linewidth = 0.34, linetype = "dotted") +
    geom_point(data = sp %>% filter(event == 0), aes(x = clin_z, y = wave_z), color = C_BLUE, size = 0.55, alpha = 0.22, shape = 16) +
    geom_point(data = sp %>% filter(event == 1), aes(x = clin_z, y = wave_z), color = C_CRIM, size = 1.15, alpha = 0.85, shape = 17) +
    geom_vline(xintercept = xc, linetype = "dashed", color = C_NAVY, linewidth = 0.42) +
    geom_hline(yintercept = yc, linetype = "dashed", color = C_CRIM, linewidth = 0.42) +
    annotate("text", x = -2.45, y = 3.05, hjust = 0, vjust = 1, size = 1.95, fontface = "bold", color = "#92400E",
             label = "Shaded: Normo +\nLow/Int M1 + High score") +
    scale_x_continuous(limits = c(-2.6, 3.2), breaks = -2:3, expand = c(0, 0)) +
    scale_y_continuous(limits = c(-2.6, 3.2), breaks = -2:3, expand = c(0, 0)) +
    labs(title = panel_title, x = "Stage 1 clinical risk (SD)", y = "Pure 8-PC ECG score (SD)") +
    theme_v10(7.1)
}

p3a <- build_plane("VitalDB",  "a   VitalDB Normotensive (n = 1,595)")
p3b <- build_plane("MIMIC-IV", "b   MIMIC-IV Normotensive (n = 1,186)")

ph4_plot <- ph4 %>%
  mutate(
    clean_lbl = gsub("MAP >= 65", "Normo.", gsub("Hypotensive", "Non-normo.", group_label, fixed = TRUE), fixed = TRUE),
    x_lbl = factor(clean_lbl, levels = unique(clean_lbl))
  )
p3c <- ggplot(ph4_plot, aes(x = x_lbl, y = rate_pct, fill = cohort, color = cohort)) +
  geom_col(position = position_dodge(width = 0.74), width = 0.64, linewidth = 0.48) +
  geom_errorbar(aes(ymin = ci_lo_pct, ymax = ci_hi_pct), position = position_dodge(width = 0.74), width = 0.22, linewidth = 0.42, color = C_INK) +
  geom_text(aes(y = ci_hi_pct + 0.8, label = sprintf("%.1f%%", rate_pct)),
            position = position_dodge(width = 0.74), size = 1.95, fontface = "bold", color = C_INK) +
  scale_fill_manual(values = c("VitalDB" = C_NAVY, "MIMIC-IV" = C_AMBER), name = NULL) +
  scale_color_manual(values = c("VitalDB" = C_NAVY, "MIMIC-IV" = C_CRIM), name = NULL) +
  scale_y_continuous(limits = c(0, max(ph4_plot$ci_hi_pct) * 1.24), expand = c(0, 0)) +
  labs(title = "c   Four-Phenotype Out-of-Train Rates",
       subtitle = "Observed MAP (VitalDB n=2,044*; MIMIC n=2,245)",
       x = NULL, y = "Organ-injury rate (%, 95% Wilson CI)") +
  theme_v10(7.1) +
  theme(legend.position = c(0.24, 0.86), axis.text.x = element_text(size = 6.2))

p3d <- ggplot(dr_dt, aes(x = wave_z, y = risk_pct, color = tier_label, fill = tier_label, linetype = cohort)) +
  geom_ribbon(aes(ymin = ci_lo_pct, ymax = ci_hi_pct), alpha = 0.14, color = NA) +
  geom_line(linewidth = 0.72) +
  scale_color_manual(values = c("Normotensive" = C_NAVY, "Non-normotensive" = C_CRIM), name = NULL) +
  scale_fill_manual(values = c("Normotensive" = C_BLUE, "Non-normotensive" = C_CRIM), guide = "none") +
  scale_linetype_manual(values = c("VitalDB" = "solid", "MIMIC-IV" = "dashed"), name = NULL) +
  annotate("label", x = -1.92, y = max(dr_dt$ci_hi_pct) * 0.96, hjust = 0, vjust = 1, size = 1.90, fill = "white", color = C_INK, linewidth = 0.25,
           label = sprintf("Unadjusted stratified GLM\nAdj. M2 Interaction:\nMIMIC-IV: %s\nVitalDB:  %s", fmt_p(m_int_p), fmt_p(v_int_p))) +
  scale_x_continuous(breaks = -2:2, limits = c(-2.0, 2.5)) +
  scale_y_continuous(limits = c(0, max(dr_dt$ci_hi_pct) * 1.06), expand = c(0, 0)) +
  labs(title = "d   Continuous Dose-Response & Interaction",
       x = "Pure 8-PC ECG score (SD)", y = "Predicted event risk (%)") +
  theme_v10(7.1) +
  theme(legend.position = "bottom", legend.box = "vertical", legend.key.width = unit(6, "mm"),
        legend.margin = margin(t = -3), legend.spacing.y = unit(1, "mm"))

f3e_plot <- df_f3e %>%
  mutate(
    stratum = factor(stratum, levels = rev(unique(stratum))),
    model = recode(model,
                   "Joint 26/27-Cov+HR (Firth)" = "Retained Joint+HR (Firth)",
                   "Joint 26-Cov (True HC3)" = "Retained Joint (MLE HC3)"),
    model = factor(model, levels = c("Adj. Stage 2 (Firth)", "8-Cov DAG+HR (Firth)", "Retained Joint+HR (Firth)", "Retained Joint (MLE HC3)"))
  )

p3e <- ggplot(f3e_plot, aes(x = or, y = stratum, color = model, shape = model)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = ci_lo, xmax = ci_hi), orientation = "y", width = 0.16, linewidth = 0.52, position = position_dodge(width = 0.62)) +
  geom_point(size = 1.85, fill = "white", stroke = 0.65, position = position_dodge(width = 0.62)) +
  scale_color_manual(values = c(
    "Adj. Stage 2 (Firth)" = C_TEAL,
    "8-Cov DAG+HR (Firth)" = C_BLUE,
    "Retained Joint+HR (Firth)" = C_CRIM,
    "Retained Joint (MLE HC3)" = C_NAVY
  ), name = NULL) +
  scale_shape_manual(values = c(
    "Adj. Stage 2 (Firth)" = 16,
    "8-Cov DAG+HR (Firth)" = 17,
    "Retained Joint+HR (Firth)" = 18,
    "Retained Joint (MLE HC3)" = 21
  ), name = NULL) +
  scale_x_log10(limits = c(0.75, 5.2), breaks = c(0.8, 1.0, 1.5, 2.0, 3.0, 4.5)) +
  labs(title = "e   Normotensive Firth & MLE HC3 Stress Tests",
       subtitle = "Profile 95% CIs (Firth) & R-verified OOT HC3",
       x = "Adjusted OR per 1-SD score (log scale)", y = NULL) +
  theme_v10(7.1) +
  theme(legend.position = "bottom", legend.key.width = unit(4, "mm"), legend.margin = margin(t = -3)) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

sub_plot <- sub_dt %>%
  mutate(
    lbl = paste0(ifelse(cohort == "VitalDB", "V: ", "M: "), subgroup),
    lbl = factor(lbl, levels = rev(lbl)),
    est_txt = sprintf("%.2f (%.2f–%.2f)", aor_per_sd, ci_lo, ci_hi)
  )

p3f <- ggplot(sub_plot, aes(x = aor_per_sd, y = lbl, color = cohort, shape = cohort)) +
  geom_hline(yintercept = 4.5, color = C_HAIR, linewidth = 0.45) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = ci_lo, xmax = ci_hi), orientation = "y", width = 0.24, linewidth = 0.52) +
  geom_point(size = 1.9, fill = "white", stroke = 0.65) +
  geom_text(aes(x = 3.85, label = est_txt), hjust = 0, size = 1.92, color = C_INK, show.legend = FALSE) +
  scale_color_manual(values = c("VitalDB" = C_NAVY, "MIMIC-IV" = C_CRIM), guide = "none") +
  scale_shape_manual(values = c("VitalDB" = 21, "MIMIC-IV" = 16), guide = "none") +
  scale_x_log10(limits = c(0.48, 12.2), breaks = c(0.6, 1.0, 1.5, 2.5)) +
  labs(title = "f   Whole-OOT Subgroups (All MAP)",
       subtitle = "Firth Stage-1 adj. (VitalDB 2,061; MIMIC 2,248)",
       x = "Firth aOR per 1-SD (unadj. multiplicity)", y = NULL) +
  theme_v10(7.1)

p_fig3 <- (p3a | p3b | p3c) / (p3d | p3e | p3f) + plot_layout(heights = c(1.0, 1.18))
save_pub_figure(p_fig3, "Figure_3_Normotensive_Dissection_and_Firth_Stress", 232, 168)

# ==============================================================================
# FIGURE 4 (200 x 195 mm — Clean LODO Divider & Legend Polish)
# ==============================================================================
cat("[4/6] Building Figure 4...\n")
dca_v <- read_csv(file.path(dl_dir, "f4_a_vitaldb_dca_locked_test.csv"), show_col_types = FALSE)
dca_m <- read_csv(file.path(dl_dir, "f4_b_mimic_dca_locked_test.csv"), show_col_types = FALSE)
cap_dt <- read_csv(file.path(dl_dir, "f4_c_d_capacity_triage_sweep.csv"), show_col_types = FALSE)
lodo_dt <- read_csv(file.path(dl_dir, "f4_e_leave_one_group_out.csv"), show_col_types = FALSE)

build_dca <- function(dt_in, panel_title) {
  d <- dt_in %>% filter(threshold >= 0.03, threshold <= 0.30) %>%
    pivot_longer(cols = c(nb_M0, nb_M1, nb_M2, nb_M3, nb_M_naive64), names_to = "model", values_to = "nb") %>%
    mutate(model = sub("^nb_", "", model),
           model = factor(model, levels = c("M0", "M1", "M2", "M3", "M_naive64")),
           nb100 = pmax(-0.7, nb * 100))
  ta <- dt_in %>% filter(threshold >= 0.03, threshold <= 0.30, nb_treat_all * 100 >= -0.7)
  ymx <- max(d$nb100, na.rm = TRUE) * 1.14
  ggplot() +
    geom_hline(yintercept = 0, linetype = "dotted", color = C_MUTE, linewidth = 0.38) +
    geom_line(data = ta, aes(x = threshold * 100, y = nb_treat_all * 100), color = C_MUTE, linetype = "dashed", linewidth = 0.45) +
    geom_line(data = d, aes(x = threshold * 100, y = nb100, color = model, linetype = model, linewidth = model)) +
    scale_color_manual(values = mod_cols, labels = mod_lbls, name = NULL) +
    scale_linetype_manual(values = mod_ltys, labels = mod_lbls, name = NULL) +
    scale_linewidth_manual(values = c("M0" = 0.44, "M1" = 0.60, "M2" = 0.58, "M3" = 0.78, "M_naive64" = 0.55), labels = mod_lbls, name = NULL) +
    scale_x_continuous(breaks = seq(5, 30, 5), limits = c(3, 30)) +
    scale_y_continuous(limits = c(-0.72, ymx)) +
    labs(title = panel_title, x = "Threshold probability (%)", y = "Net benefit (/100 handovers)") +
    theme_v10(7.2)
}

p4a <- build_dca(dca_v, "a   VitalDB Decision Curve (n = 1,030)")
p4b <- build_dca(dca_m, "b   MIMIC-IV Decision Curve (n = 1,124)")

cap_sw <- cap_dt %>% filter(model %in% c("M1", "M3", "M_naive64")) %>%
  mutate(model_lbl = recode(model, "M1" = "Stage 1", "M3" = "Stage 3", "M_naive64" = "64-PC concat"))
p4c <- ggplot(cap_sw, aes(x = capacity_pct, y = sensitivity_pct, color = model_lbl, linetype = cohort)) +
  geom_vline(xintercept = 15, linetype = "dotted", color = C_SLATE, linewidth = 0.4) +
  geom_line(linewidth = 0.68) +
  scale_color_manual(values = c("Stage 1" = C_NAVY, "Stage 3" = C_CRIM, "64-PC concat" = C_VIOLET), name = "Model") +
  scale_linetype_manual(values = c("VitalDB" = "solid", "MIMIC-IV" = "dashed"), name = "Cohort") +
  scale_x_continuous(breaks = seq(5, 35, 5), limits = c(5, 35)) +
  labs(title = "c   Fixed-Budget Event Capture Sweep",
       subtitle = "Locked-test capture across review capacities",
       x = "Review capacity budget (%)", y = "Events captured / sensitivity (%)") +
  theme_v10(7.2) +
  theme(legend.position = "bottom", legend.box = "vertical", legend.key.width = unit(5.5, "mm"),
        legend.margin = margin(t = -3), legend.spacing.y = unit(0.8, "mm"))

cap_b <- cap_dt %>% filter(capacity_pct %in% c(10, 15, 20), model %in% c("M1", "M3")) %>%
  mutate(cap_lbl = factor(paste0("Top ", capacity_pct, "%"), levels = c("Top 10%", "Top 15%", "Top 20%")),
         grp = factor(paste0(cohort, " ", ifelse(model == "M1", "Stage 1", "Stage 3")),
                      levels = c("VitalDB Stage 1", "VitalDB Stage 3", "MIMIC-IV Stage 1", "MIMIC-IV Stage 3")))

p4d <- ggplot(cap_b, aes(x = cap_lbl, y = captured_per_1000, fill = grp, color = grp)) +
  geom_col(position = position_dodge(width = 0.80), width = 0.72, linewidth = 0.45) +
  geom_text(aes(label = sprintf("%.1f", captured_per_1000)), position = position_dodge(width = 0.80),
            vjust = -0.45, size = 1.85, fontface = "bold", color = C_INK) +
  scale_fill_manual(values = c("VitalDB Stage 1" = C_NAVY, "VitalDB Stage 3" = C_SKY,
                               "MIMIC-IV Stage 1" = C_CRIM, "MIMIC-IV Stage 3" = C_AMBER), name = NULL) +
  scale_color_manual(values = c("VitalDB Stage 1" = C_NAVY, "VitalDB Stage 3" = C_NAVY,
                                "MIMIC-IV Stage 1" = C_CRIM, "MIMIC-IV Stage 3" = C_CRIM), name = NULL) +
  scale_y_continuous(limits = c(0, max(cap_b$captured_per_1000) * 1.18), expand = c(0, 0)) +
  labs(title = "d   Events Captured per 1,000 Handovers",
       subtitle = "Exact integer budgets (VitalDB 103/154/206; MIMIC 112/169/225)",
       x = "Fixed review budget", y = "Events captured (/1,000)") +
  theme_v10(7.2) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3)) +
  guides(fill = guide_legend(nrow = 2), color = guide_legend(nrow = 2))

lodo_p <- lodo_dt %>%
  mutate(lbl = paste0(ifelse(cohort == "VitalDB", "V: Excl. ", "M: Excl. "), left_out),
         lbl = factor(lbl, levels = rev(lbl)))
p4e <- ggplot(lodo_p, aes(y = lbl)) +
  geom_hline(yintercept = 5.5, color = C_HAIR, linewidth = 0.45) +
  geom_segment(aes(x = auroc_M1, xend = auroc_M3, yend = lbl), color = C_SLATE, linewidth = 0.6) +
  geom_point(aes(x = auroc_M1, color = "Stage 1", shape = "Stage 1"), size = 2.1, fill = "white", stroke = 0.7) +
  geom_point(aes(x = auroc_M3, color = "Stage 3", shape = "Stage 3"), size = 2.3) +
  scale_color_manual(values = c("Stage 1" = C_NAVY, "Stage 3" = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("Stage 1" = 21, "Stage 3" = 18), name = NULL) +
  scale_x_continuous(limits = c(0.73, 0.85), breaks = seq(0.74, 0.84, 0.02)) +
  labs(title = "e   Locked-Test Group-Deletion Stability", x = "Locked-test AUROC (no retraining)", y = NULL) +
  theme_v10(7.2) +
  theme(legend.position = c(0.84, 0.16))

sec_df <- tibble::tribble(
  ~label, ~m1, ~m3,
  "VitalDB Clean Primary",  master$vitaldb_primary_pure8pc$stage_metrics$locked_test$M1$auroc, master$vitaldb_primary_pure8pc$stage_metrics$locked_test$M3$auroc,
  "VitalDB All-Comers",     master$vitaldb_allcomers_fallback_pure8pc$stage_metrics$locked_test$M1$auroc, master$vitaldb_allcomers_fallback_pure8pc$stage_metrics$locked_test$M3$auroc,
  "VitalDB Severe Injury",  master$vitaldb_coprimary_severe_pure8pc$stage_metrics$locked_test$M1$auroc, master$vitaldb_coprimary_severe_pure8pc$stage_metrics$locked_test$M3$auroc,
  "VitalDB IPOW 7-d AKI",   master$v9_secondary_benchmarks_reference$vitaldb_postop_7d_aki_ipow$stage_metrics$locked_test$M1$auroc, master$v9_secondary_benchmarks_reference$vitaldb_postop_7d_aki_ipow$stage_metrics$locked_test$M3$auroc,
  "MIMIC Clean Primary",    master$mimic_primary_v10$stage_metrics$locked_test$M1$auroc, master$mimic_primary_v10$stage_metrics$locked_test$M3$auroc,
  "MIMIC 2017–2019 Era",    master$v9_secondary_benchmarks_reference$mimic_era_2017_2019_sensitivity$stage_metrics$locked_test$M1$auroc, master$v9_secondary_benchmarks_reference$mimic_era_2017_2019_sensitivity$stage_metrics$locked_test$M3$auroc,
  "MIMIC Incident AKI",     master$v9_secondary_benchmarks_reference$mimic_post_t0_incident_aki$stage_metrics$locked_test$M1$auroc, master$v9_secondary_benchmarks_reference$mimic_post_t0_incident_aki$stage_metrics$locked_test$M3$auroc,
  "MIMIC 30-d Mortality",   master$mimic_coprimary_mortality30d_v10$stage_metrics$locked_test$M1$auroc, master$mimic_coprimary_mortality30d_v10$stage_metrics$locked_test$M3$auroc
) %>% mutate(label = factor(label, levels = rev(label)), delta = m3 - m1)

p4f <- ggplot(sec_df, aes(y = label)) +
  geom_hline(yintercept = 4.5, color = C_HAIR, linewidth = 0.45) +
  geom_segment(aes(x = m1, xend = m3, yend = label), color = C_SLATE, linewidth = 0.6) +
  geom_point(aes(x = m1, color = "Stage 1", shape = "Stage 1"), size = 2.0, fill = "white", stroke = 0.7) +
  geom_point(aes(x = m3, color = "Stage 3", shape = "Stage 3"), size = 2.2) +
  geom_text(aes(x = pmax(m1, m3) + 0.008, label = fmt_signed(delta, 3)), hjust = 0, size = 2.05, color = C_INK) +
  scale_color_manual(values = c("Stage 1" = C_NAVY, "Stage 3" = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("Stage 1" = 21, "Stage 3" = 18), name = NULL) +
  scale_x_continuous(limits = c(0.68, 0.875), breaks = seq(0.70, 0.85, 0.05)) +
  labs(title = "f   Secondary & Era Sensitivity Benchmarks", x = "Locked-test AUROC (Stage 1 to Stage 3)", y = NULL) +
  theme_v10(7.2) +
  theme(legend.position = "none")

p4_top <- (p4a | p4b) + plot_layout(guides = "collect") & theme(legend.position = "top", legend.margin = margin(b = -2))
p_fig4 <- p4_top / (p4c | p4d) / (p4e | p4f) + plot_layout(heights = c(1.0, 1.08, 1.0))
save_pub_figure(p_fig4, "Figure_4_DCA_Triage_and_Robustness", 200, 198)

# ==============================================================================
# SUPPLEMENTARY FIGURE S1 (205 x 154 mm — Clean Top Legends, Zero Point Overlap)
# ==============================================================================
cat("[5/6] Building Supplementary Figure S1...\n")
dur_dt <- read_csv(file.path(dl_dir, "s1_b_vital_duration.csv"), show_col_types = FALSE) %>%
  filter(!is.na(department))
ipow_dt <- read_csv(file.path(dl_dir, "s1_c_ipow_smd_balance.csv"), show_col_types = FALSE) %>%
  mutate(covariate = factor(covariate, levels = rev(covariate)))
era_dt <- read_csv(file.path(dl_dir, "s1_d_mimic_temporal_stability.csv"), show_col_types = FALSE) %>%
  group_by(anchor_year_group) %>%
  summarise(obs = 100 * mean(post_t0_major_adverse_30d), m1 = 100 * mean(p_M1), m3 = 100 * mean(p_M3), n = n(), .groups = "drop")
gam_dt <- read_csv(file.path(dl_dir, "s1_e_gamma_extended_grid.csv"), show_col_types = FALSE)

ps1a <- ggplot(dur_dt, aes(x = reorder(department, operation_duration_min, FUN = median), y = operation_duration_min)) +
  geom_boxplot(fill = C_SKY, color = C_NAVY, outlier.size = 0.5, outlier.alpha = 0.25, linewidth = 0.45) +
  coord_flip(ylim = c(0, 600)) +
  labs(title = "a   VitalDB Verified Surgical Duration by Service", x = NULL, y = "Duration (min; axis window 0–600)") +
  theme_v10(7.2)

ps1b <- ggplot(ipow_dt, aes(y = covariate)) +
  geom_vline(xintercept = 0.10, linetype = "dashed", color = C_CRIM, linewidth = 0.45) +
  geom_segment(aes(x = smd_ipow, xend = smd_unweighted, yend = covariate), color = C_MUTE, linewidth = 0.55) +
  geom_point(aes(x = smd_unweighted, color = "Unweighted", shape = "Unweighted"), size = 2.0, fill = "white", stroke = 0.65) +
  geom_point(aes(x = smd_ipow, color = "IPOW-weighted", shape = "IPOW-weighted"), size = 2.1) +
  scale_color_manual(values = c("Unweighted" = C_CRIM, "IPOW-weighted" = C_NAVY), name = NULL) +
  scale_shape_manual(values = c("Unweighted" = 21, "IPOW-weighted" = 16), name = NULL) +
  scale_x_continuous(limits = c(0, max(ipow_dt$smd_unweighted) * 1.12)) +
  labs(title = "b   VitalDB IPOW Covariate Balance",
       subtitle = "Train-fitted weights; full max |SMD| = 0.079 (test 0.117)",
       x = "Absolute standardized mean difference (|SMD|)", y = NULL) +
  theme_v10(7.2) +
  theme(legend.position = "top", legend.margin = margin(b = -4))

era_long <- era_dt %>% pivot_longer(cols = c(obs, m1, m3), names_to = "series", values_to = "rate") %>%
  mutate(series = recode(series, "obs" = "Observed", "m1" = "Stage 1 pred.", "m3" = "Stage 3 pred."))
ps1c <- ggplot(era_long, aes(x = anchor_year_group, y = rate, color = series, shape = series, group = series, linetype = series)) +
  geom_line(linewidth = 0.68) +
  geom_point(size = 2.2, fill = "white", stroke = 0.7) +
  scale_color_manual(values = c("Observed" = C_INK, "Stage 1 pred." = C_NAVY, "Stage 3 pred." = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("Observed" = 15, "Stage 1 pred." = 21, "Stage 3 pred." = 18), name = NULL) +
  scale_linetype_manual(values = c("Observed" = "solid", "Stage 1 pred." = "dashed", "Stage 3 pred." = "solid"), name = NULL) +
  labs(title = "c   MIMIC-IV Out-of-Train Calibration Across Eras", x = "Anchor year group", y = "MAKE-30-type incidence (%)") +
  theme_v10(7.2) +
  theme(legend.position = "top", legend.margin = margin(b = -4))

m_hit125 <- master$gamma_extended_grid_0_to_5$MIMIC_IV$pct_hit_upper_125
m_hit500 <- master$gamma_extended_grid_0_to_5$MIMIC_IV$pct_hit_upper_500
v_hit125 <- master$gamma_extended_grid_0_to_5$VitalDB_Pure8PC$pct_hit_upper_125
v_hit500 <- master$gamma_extended_grid_0_to_5$VitalDB_Pure8PC$pct_hit_upper_500

gam_plot <- gam_dt %>%
  group_by(cohort) %>%
  mutate(delta_ll = (cal_log_loss - cal_log_loss[gamma == 0][1]) * 1000,
         coh_lbl = ifelse(cohort == "MIMIC_IV", "MIMIC-IV", "VitalDB (Pure 8-PC)")) %>%
  ungroup()

ps1d <- ggplot(gam_plot, aes(x = gamma, y = delta_ll, color = coh_lbl, linetype = coh_lbl, shape = coh_lbl)) +
  geom_hline(yintercept = 0, linetype = "dotted", color = C_MUTE, linewidth = 0.4) +
  geom_vline(xintercept = 1.25, linetype = "dashed", color = C_SLATE, linewidth = 0.45) +
  geom_line(linewidth = 0.78) +
  geom_point(size = 1.8, fill = "white", stroke = 0.65) +
  annotate("text", x = 1.35, y = 0.032, hjust = 0, vjust = 0.5, size = 1.95, color = C_SLATE,
           label = "Locked upper bound (1.25)") +
  annotate("label", x = 4.95, y = min(gam_plot$delta_ll) * 0.96, hjust = 1, vjust = 0, size = 1.95, fill = "#F8FAFC", color = C_INK, linewidth = 0.25,
           label = sprintf("200 Cal Bootstraps hitting bound:\nMIMIC: %.1f%% at 1.25 | %.1f%% at 5.0\nVitalDB: %.1f%% at 1.25 | %.1f%% at 5.0",
                           m_hit125, m_hit500, v_hit125, v_hit500)) +
  scale_color_manual(values = c("MIMIC-IV" = C_CRIM, "VitalDB (Pure 8-PC)" = C_NAVY), name = NULL) +
  scale_linetype_manual(values = c("MIMIC-IV" = "solid", "VitalDB (Pure 8-PC)" = "dashed"), name = NULL) +
  scale_shape_manual(values = c("MIMIC-IV" = 16, "VitalDB (Pure 8-PC)" = 21), name = NULL) +
  scale_y_continuous(limits = c(min(gam_plot$delta_ll) * 1.06, 0.065)) +
  labs(title = "d   Extended Gate γ ∈ [0, 5.0] Boundary Audit",
       subtitle = "Upper-bound selection dominated (rare interior hits)",
       x = "Calibration multiplier γ", y = "ΔCalibration log-loss (×10⁻³)") +
  theme_v10(7.2) +
  theme(legend.position = "top", legend.margin = margin(b = -4))

p_s1 <- (ps1a | ps1b) / (ps1c | ps1d)
save_pub_figure(p_s1, "Supplementary_Figure_S1_Governance_IPOW_and_Gamma", 205, 154)

# ==============================================================================
# SUPPLEMENTARY FIGURE S2 (222 x 165 mm — Zero Right-Edge Title Clipping!)
# ==============================================================================
cat("[6/6] Building Supplementary Figure S2...\n")
abl_dt <- read_csv(file.path(dl_dir, "s2_vitaldb_feature_ablation_arms.csv"), show_col_types = FALSE) %>%
  mutate(short = factor(c("HRV+Drift Probe\n(8-PC+3 Drift+7 HRV)", "Drop Mean RR\n(8-PC+3 Drift+6 HRV)", "Drop All 7 HRV\n(8-PC+3 Drift)", "Primary Probe:\nPure 8-PC Only"),
                        levels = rev(c("HRV+Drift Probe\n(8-PC+3 Drift+7 HRV)", "Drop Mean RR\n(8-PC+3 Drift+6 HRV)", "Drop All 7 HRV\n(8-PC+3 Drift)", "Primary Probe:\nPure 8-PC Only"))))

abl_long <- bind_rows(
  abl_dt %>% transmute(short, stratum = "All Normo (+end15m_hr)", or = all_normo_firth_plus_hr_or, lo = all_normo_firth_plus_hr_lo, hi = all_normo_firth_plus_hr_hi, p = all_normo_firth_plus_hr_p),
  abl_dt %>% transmute(short, stratum = "Strict Low M1 (+end15m_hr)", or = strict_firth_plus_hr_or, lo = strict_firth_plus_hr_lo, hi = strict_firth_plus_hr_hi, p = strict_firth_plus_hr_p)
)

ps2a <- ggplot(abl_long, aes(x = or, y = short, color = stratum, shape = stratum)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.22, linewidth = 0.58, position = position_dodge(width = 0.48)) +
  geom_point(size = 2.1, fill = "white", stroke = 0.72, position = position_dodge(width = 0.48)) +
  geom_text(aes(x = hi * 1.05, label = sprintf("%.2f (P=%.3f)", or, round(p + 1e-9, 3))), hjust = 0, size = 1.95,
            position = position_dodge(width = 0.48), show.legend = FALSE) +
  scale_color_manual(values = c("All Normo (+end15m_hr)" = C_NAVY, "Strict Low M1 (+end15m_hr)" = C_CRIM), name = NULL) +
  scale_shape_manual(values = c("All Normo (+end15m_hr)" = 16, "Strict Low M1 (+end15m_hr)" = 18), name = NULL) +
  scale_x_log10(limits = c(0.85, 8.6), breaks = c(1.0, 1.5, 2.0, 3.0, 4.5)) +
  labs(title = "a   VitalDB HR/HRV Ablation (Firth + end15m_hr)",
       subtitle = "Excluding all 7 HRV features yielded larger Firth aORs",
       x = "Firth aOR per 1-SD score (log scale, 95% profile CI)", y = NULL) +
  theme_v10(7.1) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

frag_rows <- list()
for (mode_k in c("under_v9_hrv_included_score", "under_v10_pure8pc_score")) {
  fblk <- master$vitaldb_hrv_fragmentation[[mode_k]]
  for (mk in c("end15m_hr", "crmssd", "sd1_sd2_ratio", "hrv_rmssd", "hrv_sd1", "hrv_sd2")) {
    it <- fblk[[mk]]
    frag_rows[[length(frag_rows) + 1]] <- tibble::tibble(
      mode = ifelse(mode_k == "under_v9_hrv_included_score", "HRV-Included Probe", "Primary Pure 8-PC Probe"),
      metric = it$label,
      smd = it$signed_smd
    )
  }
}
frag_df <- bind_rows(frag_rows) %>%
  mutate(metric = factor(metric, levels = rev(c("Terminal 15-min HR (bpm)", "HR-corrected cRMSSD (ms/s^2)", "SD1/SD2 ratio", "RMSSD (ms)", "SD1 (ms)", "SD2 (ms)"))))

ps2b <- ggplot(frag_df, aes(x = smd, y = metric, fill = mode, color = mode)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
  geom_col(position = position_dodge(width = 0.72), width = 0.62, linewidth = 0.42) +
  geom_text(aes(x = smd + ifelse(smd >= 0, 0.04, -0.04), hjust = ifelse(smd >= 0, 0, 1), label = fmt_signed(smd, 2)),
            position = position_dodge(width = 0.72), size = 1.95, fontface = "bold", color = C_INK) +
  scale_fill_manual(values = c("HRV-Included Probe" = C_AMBER, "Primary Pure 8-PC Probe" = C_NAVY), name = NULL) +
  scale_color_manual(values = c("HRV-Included Probe" = C_CRIM, "Primary Pure 8-PC Probe" = C_NAVY), name = NULL) +
  scale_x_continuous(limits = c(-0.20, 1.45)) +
  labs(title = "b   External HRV Descriptors (VitalDB)",
       subtitle = "Higher cRMSSD & SD1/SD2: compatible with beat irregularity",
       x = "Signed SMD (High vs low score, VitalDB normotensive)", y = NULL) +
  theme_v10(7.1) +
  theme(legend.position = "bottom", legend.margin = margin(t = -3))

plot_s2_prof <- function(csv_name, title_txt, xlims, extra_keep = character(0)) {
  d_all <- read_csv(file.path(dl_dir, csv_name), show_col_types = FALSE) %>%
    filter(domain != "Embedding PC")
  top8 <- d_all %>% arrange(desc(abs(signed_smd))) %>% slice_head(n = 8)
  keep_df <- bind_rows(top8, d_all %>% filter(feature %in% extra_keep)) %>%
    distinct(feature, .keep_all = TRUE) %>%
    arrange(desc(abs(signed_smd))) %>%
    mutate(label = factor(label, levels = rev(label)),
           dir = ifelse(signed_smd >= 0, "Higher in high score", "Lower in high score"),
           lbl_x = signed_smd + ifelse(signed_smd >= 0, 0.04 * diff(xlims), -0.04 * diff(xlims)))
  ggplot(keep_df, aes(x = signed_smd, y = label, color = dir, shape = dir)) +
    geom_vline(xintercept = 0, linetype = "dashed", color = C_SLATE, linewidth = 0.42) +
    geom_segment(aes(x = 0, xend = signed_smd, yend = label), linewidth = 0.78) +
    geom_point(size = 2.1, fill = "white", stroke = 0.7) +
    geom_text(aes(x = lbl_x, hjust = ifelse(signed_smd >= 0, 0, 1), label = fmt_signed(signed_smd, 2)),
              size = 2.0, color = C_INK, show.legend = FALSE) +
    scale_color_manual(values = c("Higher in high score" = C_CRIM, "Lower in high score" = C_NAVY), name = NULL) +
    scale_shape_manual(values = c("Higher in high score" = 16, "Lower in high score" = 21), name = NULL) +
    scale_x_continuous(limits = xlims) +
    labs(title = title_txt, x = "Signed SMD (High vs low Pure 8-PC score)", y = NULL) +
    theme_v10(7.1) +
    theme(legend.position = "none")
}

ps2c <- plot_s2_prof("s2_c_vitaldb_pure8pc_interpretability.csv", "c   VitalDB Pure 8-PC Profile (n = 1,595)", c(-1.35, 1.38), extra_keep = c("hrv_sd2", "hrv_sdnn", "end15m_map"))
ps2d <- plot_s2_prof("s2_d_mimic_interpretability.csv", "d   MIMIC-IV Pure 8-PC Profile (n = 1,186)", c(-0.75, 0.75), extra_keep = c("end6h_hr_mean", "end6h_map_mean"))

p_s2 <- (ps2a | ps2b) / (ps2c | ps2d)
save_pub_figure(p_s2, "Supplementary_Figure_S2_Ablation_Fragmentation_and_Profiles", 222, 165)

cat("ALL 7 V10 POLISHED FIGURES GENERATED SUCCESSFULLY!\n")
