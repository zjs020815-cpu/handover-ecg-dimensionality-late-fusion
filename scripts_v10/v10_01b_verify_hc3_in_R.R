#!/usr/bin/env Rscript
# v10_01b_verify_hc3_in_R.R
# Independent cross-language verification of true leverage-inflated HC3 standard
# errors using R sandwich::vcovHC(..., type = "HC3") across all V10 primary strata.

suppressPackageStartupMessages({
  library(sandwich)
  library(lmtest)
  library(jsonlite)
})

v10_root <- Sys.getenv("STUDY43_V10_ROOT", "D:/AI工作区/02_项目库/study43/Study43_V10_CMPB_Submission_20261206")
in_dir   <- file.path(v10_root, "05_LOCKED_TABLES_AND_RESULTS", "r_hc3_verify_v10")
out_json <- file.path(v10_root, "05_LOCKED_TABLES_AND_RESULTS", "results_locked", "V10_R_SANDWICH_HC3_CROSSCHECK.json")

files <- sort(list.files(in_dir, pattern = "\\.csv$", full.names = TRUE))
res <- list()
for (f in files) {
  tag <- sub("\\.csv$", "", basename(f))
  df <- read.csv(f, check.names = FALSE)
  covs <- setdiff(names(df), c("y", "const"))
  fml <- as.formula(paste("y ~", paste(paste0("`", covs, "`"), collapse = " + ")))
  fit <- suppressWarnings(glm(fml, data = df, family = binomial()))
  v0 <- vcovHC(fit, type = "HC0")
  v3 <- vcovHC(fit, type = "HC3")
  b  <- unname(coef(fit)["wave_z"])
  se0 <- sqrt(v0["wave_z", "wave_z"])
  se3 <- sqrt(v3["wave_z", "wave_z"])
  z0 <- b / se0
  z3 <- b / se3
  res[[tag]] <- list(
    n = nrow(df),
    events = sum(df$y),
    converged = isTRUE(fit$converged),
    or = exp(b),
    hc0 = list(se = se0, ci_lo = exp(b - 1.959964 * se0), ci_hi = exp(b + 1.959964 * se0), p = 2 * pnorm(-abs(z0))),
    hc3 = list(se = se3, ci_lo = exp(b - 1.959964 * se3), ci_hi = exp(b + 1.959964 * se3), p = 2 * pnorm(-abs(z3)))
  )
}
write_json(res, out_json, auto_unbox = TRUE, pretty = TRUE, digits = 8)
cat("R sandwich HC3 verification complete:", out_json, "\n")
