#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(readr)
})

root <- Sys.getenv("STUDY_WORKDIR", ".")
dl <- file.path(root, "data_layers")
out_dir <- file.path(root, "r_layers")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

MM_TO_IN <- 1 / 25.4
COL_VITAL <- "#1F4E79"
COL_MIMIC <- "#C84B31"
COL_TEAL  <- "#0E7C7B"
COL_SLATE <- "#475569"

theme_pub <- function() {
  theme_classic(base_size = 6.6, base_family = "Helvetica") +
    theme(
      plot.margin = margin(2, 4, 2, 2, "mm"),
      axis.line = element_line(linewidth = 0.4, color = "#1E293B"),
      axis.ticks = element_line(linewidth = 0.35, color = "#1E293B"),
      axis.ticks.length = unit(0.9, "mm"),
      axis.text = element_text(size = 6.2, color = "#1E293B"),
      axis.text.x = element_text(margin = margin(t = 2.5)),
      axis.text.y = element_text(margin = margin(r = 2.5)),
      axis.title = element_text(size = 6.6, face = "bold", color = "#0F172A"),
      panel.grid = element_blank(),
      legend.position = "none",
      plot.background = element_rect(fill = "white", color = NA),
      panel.background = element_rect(fill = "white", color = NA)
    )
}

# --- Panel a & b: PCA Dimensionality Sensitivity Sweep (k = 4, 8, 16, 32, 64) ---
df_sw <- read_csv(file.path(dl, "figs2a_b_pca_dimensionality_sweep.csv"), show_col_types = FALSE)

plot_sweep <- function(cohort_name, col_main, out_file, ylims) {
  d <- df_sw %>% filter(cohort == cohort_name) %>%
    mutate(x_idx = factor(k_pca, levels = c(4, 8, 16, 32, 64)),
           ll_lbl = sprintf("LL %.3f", log_loss))
  ref_m3 <- unique(d$m3_ref_auroc)[1]

  p <- ggplot(d, aes(x = x_idx, y = auroc, group = 1)) +
    geom_hline(yintercept = ref_m3, linetype = "dashed", linewidth = 0.45, color = COL_TEAL) +
    geom_errorbar(aes(ymin = auroc_ci_lo, ymax = auroc_ci_hi), width = 0.14, linewidth = 0.45, color = col_main, alpha = 0.7) +
    geom_line(linewidth = 0.85, color = col_main) +
    geom_point(size = 2.0, color = col_main, fill = "white", shape = 21, stroke = 0.9) +
    geom_text(aes(y = pmax(auroc_ci_hi + 0.012, ifelse(cohort == "MIMIC-IV" & k_pca == 64, ref_m3 + 0.016, auroc_ci_hi + 0.012)),
                  label = sprintf("%.3f", auroc)),
              vjust = 0, size = 2.25, fontface = "bold", color = "#0F172A", family = "Helvetica") +
    geom_text(aes(y = auroc_ci_lo - 0.014, label = ll_lbl),
              vjust = 1, size = 2.2, color = COL_SLATE, family = "Helvetica") +
    annotate("text", x = 5.1, y = ylims[2] - 0.005, label = sprintf("Dashed: M3 gated %.3f", ref_m3),
             size = 2.25, fontface = "bold", color = COL_TEAL, hjust = 1, vjust = 1, family = "Helvetica") +
    scale_y_continuous(limits = ylims, breaks = seq(0.65, 0.90, by = 0.05)) +
    labs(x = "Appended ECGFounder PCA components (k)", y = "Locked-test AUROC (95% CI)") +
    theme_pub()

  grDevices::pdf(file.path(out_dir, out_file), width = 82 * MM_TO_IN, height = 50.5 * MM_TO_IN, family = "Helvetica", useDingbats = FALSE)
  print(p)
  dev.off()
}

plot_sweep("MIMIC-IV", COL_MIMIC, "figs2a_mimic_pca_sweep.pdf", c(0.62, 0.895))
plot_sweep("VitalDB",  COL_VITAL, "figs2b_vitaldb_pca_sweep.pdf", c(0.67, 0.905))

# --- Panel c & d: Normotensive High vs Low Waveform Strain Signed SMD Profiles ---
plot_profile <- function(csv_file, out_file, col_pos, col_neg, xlims) {
  d <- read_csv(file.path(dl, csv_file), show_col_types = FALSE) %>%
    filter(domain != "Embedding PC") %>%
    arrange(desc(abs(signed_smd))) %>%
    slice_head(n = 10) %>%
    mutate(
      dir = ifelse(signed_smd >= 0, "Higher in strain", "Lower in strain"),
      label = factor(label, levels = rev(label)),
      lbl_txt = sprintf("%+.2f", signed_smd),
      lbl_x = ifelse(signed_smd >= 0, signed_smd + 0.055 * diff(xlims), signed_smd - 0.055 * diff(xlims))
    )

  p <- ggplot(d, aes(x = signed_smd, y = label)) +
    geom_vline(xintercept = 0, linewidth = 0.4, color = "#64748B", linetype = "dashed") +
    geom_segment(aes(x = 0, xend = signed_smd, y = label, yend = label, color = dir), linewidth = 0.9) +
    geom_point(aes(color = dir), size = 2.0) +
    geom_text(
      aes(x = lbl_x, label = lbl_txt, hjust = ifelse(signed_smd >= 0, 0, 1)),
      size = 2.2, color = "#0F172A", family = "Helvetica"
    ) +
    scale_color_manual(values = c("Higher in strain" = col_pos, "Lower in strain" = col_neg)) +
    scale_x_continuous(limits = xlims) +
    labs(x = "Signed SMD (High vs low waveform strain)", y = NULL) +
    theme_pub() +
    theme(
      axis.text.y = element_text(size = 6.2, color = "#0F172A")
    )

  grDevices::pdf(file.path(out_dir, out_file), width = 82 * MM_TO_IN, height = 55.5 * MM_TO_IN, family = "Helvetica", useDingbats = FALSE)
  print(p)
  dev.off()
}

plot_profile("figs2c_vitaldb_strain_profile.csv", "figs2c_vitaldb_interpretability.pdf", COL_MIMIC, COL_VITAL, c(-1.55, 1.62))
plot_profile("figs2d_mimic_strain_profile.csv",   "figs2d_mimic_interpretability.pdf",   COL_MIMIC, COL_VITAL, c(-0.78, 0.78))

cat("Built 4 decoupled R vector layers for Supplementary Figure S2.\n")
