#!/usr/bin/env Rscript
# Publication figures (4 crisp vector SVGs + PDFs) and Typst tables (6 tables: Tab 1-4, Tab 5a, Tab 5b)
# for Paper 13: Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(scales)
  library(gridExtra)
  library(grid)
  library(jsonlite)
})

# Resolve paths whether invoked from paper root or code/R/
if (file.exists("results/exp1_calibration.csv")) {
  paper_root <- "."
  shared_r <- "../shared/R"
} else if (file.exists("../../results/exp1_calibration.csv")) {
  paper_root <- "../.."
  shared_r <- "../../../shared/R"
} else {
  stop("Cannot locate results/exp1_calibration.csv. Run run_bench.py first.")
}

source(file.path(shared_r, "theme_numenomics.R"))
source(file.path(shared_r, "typst_tables.R"))

fig_dir <- file.path(paper_root, "results/figures")
tab_dir <- file.path(paper_root, "results/tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)

save_fig_safe <- function(plot, path_no_ext, width = 6.6, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

write_typst_table_compact <- function(df, out_path, ..., inset_x = "4.0pt", inset_y = "3.0pt") {
  write_typst_table(df, out_path = out_path, ...)
  txt <- readLines(out_path, warn = FALSE)
  txt <- sub("inset: \\(x: 6pt, y: 4.5pt\\)", sprintf("inset: (x: %s, y: %s)", inset_x, inset_y), txt)
  writeLines(txt, out_path)
  invisible(out_path)
}

fmt_pm_u <- function(m, s, digits = 3) {
  sprintf(paste0("%.", digits, "f \u00b1 %.", digits, "f"), m, s)
}

# Exact binomial Wilson 95% confidence interval (nonzero width at 0/n and n/n)
wilson_lo <- function(x, n, z = 1.959963984540054) {
  p <- x / n
  denom <- 1 + z^2 / n
  center <- (p + z^2 / (2 * n)) / denom
  half <- (z / denom) * sqrt((p * (1 - p) / n) + (z^2 / (4 * n^2)))
  pmax(0, center - half)
}

wilson_hi <- function(x, n, z = 1.959963984540054) {
  p <- x / n
  denom <- 1 + z^2 / n
  center <- (p + z^2 / (2 * n)) / denom
  half <- (z / denom) * sqrt((p * (1 - p) / n) + (z^2 / (4 * n^2)))
  pmin(1, center + half)
}

safe_mean <- function(x) {
  xf <- x[is.finite(x)]
  if (length(xf) == 0) NA_real_ else mean(xf)
}

safe_max <- function(x) {
  xf <- x[is.finite(x)]
  if (length(xf) == 0) NA_real_ else max(xf)
}

# Load all benchmark CSVs
exp1_df    <- read_csv(file.path(paper_root, "results/exp1_calibration.csv"), show_col_types = FALSE)
prof_df    <- read_csv(file.path(paper_root, "results/exp1_path_profiles.csv"), show_col_types = FALSE)
loo_aud_df <- read_csv(file.path(paper_root, "results/exp1_loo_audit.csv"), show_col_types = FALSE)
rf1_aud_df <- read_csv(file.path(paper_root, "results/exp1_direct_refit_audit.csv"), show_col_types = FALSE)
exp2_df    <- read_csv(file.path(paper_root, "results/exp2_highdim.csv"), show_col_types = FALSE)
rf2_aud_df <- read_csv(file.path(paper_root, "results/exp2_direct_refit_audit.csv"), show_col_types = FALSE)
exp3_sp    <- read_csv(file.path(paper_root, "results/exp3_real_splits.csv"), show_col_types = FALSE)
exp3_ep    <- read_csv(file.path(paper_root, "results/exp3_epil_full.csv"), show_col_types = FALSE)
exp4_conf  <- read_csv(file.path(paper_root, "results/exp4_confounder_bias.csv"), show_col_types = FALSE)
exp4_ani   <- read_csv(file.path(paper_root, "results/exp4_anisotropic.csv"), show_col_types = FALSE)

regime_labels <- c(
  "R0_wellspec"          = "R0: Well-Spec.",
  "R1_heavy_tail"        = "R1: Heavy-Tail",
  "R2_heteroscedastic"   = "R2: Heterosked.",
  "R3_correlated_ar1"    = "R3: AR(1) Corr.",
  "R4_nonlinear_omitted" = "R4: Nonlinear"
)

method_labels <- c(
  "MBAR_PathSandwich"    = "MBAR Path-Sandwich (Ours)",
  "ExactPath_Conjugate"  = "Exact Path (Gauss.)",
  "SameMeat_Exact"       = "Same-Meat Exact (Gauss.)",
  "SameMeat_PlugIn_NUTS" = "Same-Meat Plug-In (NUTS)",
  "SyringMartin_GPC"     = "Syring-Martin GPC",
  "Lyddon_PlugIn"        = "Lyddon Plug-In (2019)",
  "TraceRatio_PlugIn"    = "Sqrt-Trace Plug-In",
  "BruteForce_5Fold_CV"  = "5-Fold Nested CV",
  "SingleAnchor_IS"      = "Single-Anchor IS",
  "StandardBayes"        = "Standard Bayes"
)

method_colors <- c(
  "MBAR Path-Sandwich (Ours)" = unname(numenomics_palette["primary"]),
  "Exact Path (Gauss.)"       = "#008080",
  "Same-Meat Exact (Gauss.)"  = "#2ca02c",
  "Same-Meat Plug-In (NUTS)"  = "#17becf",
  "Syring-Martin GPC"         = unname(numenomics_palette["teal"]),
  "Lyddon Plug-In (2019)"     = unname(numenomics_palette["purple"]),
  "Sqrt-Trace Plug-In"        = unname(numenomics_palette["gold"]),
  "5-Fold Nested CV"          = unname(numenomics_palette["magenta"]),
  "Single-Anchor IS"          = unname(numenomics_palette["accent"]),
  "Standard Bayes"            = unname(numenomics_palette["slate"])
)

# ==============================================================================
# FIGURE 1: Single-Pass Interior Path Calibration & PSIS k-hat Stability
# ==============================================================================
prof_plot_df <- prof_df %>%
  mutate(regime_lbl = factor(regime_labels[regime], levels = unname(regime_labels)))

regime_cols <- c(
  "R0: Well-Spec."  = unname(numenomics_palette["slate"]),
  "R1: Heavy-Tail"  = unname(numenomics_palette["accent"]),
  "R2: Heterosked." = unname(numenomics_palette["primary"]),
  "R3: AR(1) Corr." = unname(numenomics_palette["teal"]),
  "R4: Nonlinear"   = unname(numenomics_palette["purple"])
)

anchors_exp1 <- c(0.04, sqrt(0.04 * 1.25), 1.25)

p1a <- ggplot(prof_plot_df, aes(x = eta, y = ratio_psand, color = regime_lbl)) +
  geom_hline(yintercept = 1.0, linetype = "dashed", color = "#333333", linewidth = 0.5) +
  geom_vline(xintercept = anchors_exp1, linetype = "dotted", color = "#888888", linewidth = 0.4) +
  geom_line(linewidth = 0.9) +
  scale_x_log10(breaks = c(0.04, 0.1, 0.22, 0.5, 1.0, 1.25)) +
  scale_y_log10(breaks = c(0.1, 0.3, 1.0, 3.0, 10.0, 30.0)) +
  scale_color_manual(values = regime_cols, name = NULL) +
  labs(
    title = "(A) Continuous Path-Sandwich Ratio R(eta)",
    subtitle = "Dotted verticals: 3 geometric anchors (0.04, 0.224, 1.25)",
    x = expression(paste("Learning rate ", eta, " (log scale)")),
    y = expression(paste("Mahalanobis ratio ", R(eta)))
  ) +
  theme_numenomics(base_size = 8.8) +
  theme(legend.position = "bottom", legend.key.width = unit(0.9, "lines")) +
  guides(color = guide_legend(nrow = 2))

k_long <- prof_plot_df %>%
  select(regime_lbl, eta, k_hat_mbar, k_hat_naive) %>%
  pivot_longer(cols = c(k_hat_mbar, k_hat_naive), names_to = "bridge_type", values_to = "k_hat") %>%
  mutate(
    k_hat_plot = ifelse(is.finite(k_hat), pmin(k_hat, 2.5), 2.5),
    bridge_lbl = ifelse(bridge_type == "k_hat_mbar", "3-Point MBAR Bridge", "Single-Anchor IS (eta=1)")
  ) %>%
  group_by(bridge_lbl, eta) %>%
  summarise(k_med = median(k_hat_plot), k_lo = min(k_hat_plot), k_hi = max(k_hat_plot), .groups = "drop")

p1b <- ggplot(k_long, aes(x = eta, y = k_med, color = bridge_lbl, fill = bridge_lbl)) +
  annotate("rect", xmin = 0.04, xmax = 1.25, ymin = -Inf, ymax = 0.7, alpha = 0.07, fill = "#1b9e77") +
  geom_hline(yintercept = 0.7, linetype = "dashed", color = "#b2182b", linewidth = 0.55) +
  geom_hline(yintercept = 0.0, linetype = "dotted", color = "#666666", linewidth = 0.4) +
  geom_ribbon(aes(ymin = k_lo, ymax = k_hi), alpha = 0.20, color = NA) +
  geom_line(linewidth = 0.95) +
  scale_x_log10(breaks = c(0.04, 0.1, 0.22, 0.5, 1.0, 1.25)) +
  scale_color_manual(values = c("3-Point MBAR Bridge" = "#1f3a5f", "Single-Anchor IS (eta=1)" = "#d95f02"), name = NULL) +
  scale_fill_manual(values = c("3-Point MBAR Bridge" = "#1f3a5f", "Single-Anchor IS (eta=1)" = "#d95f02"), name = NULL) +
  annotate("text", x = 0.10, y = 0.85, label = "PSIS failure (k >= 0.7)", color = "#b2182b", size = 2.6, fontface = "bold") +
  labs(
    title = "(B) Pareto k-hat Stability on Interior [0.04, 1.25]",
    subtitle = "Median & min-max band across all 5 regimes (d = 8)",
    x = expression(paste("Learning rate ", eta, " (log scale)")),
    y = expression(paste("Pareto tail index ", hat(k)(eta)))
  ) +
  theme_numenomics(base_size = 8.8) +
  theme(legend.position = "bottom")

fig1 <- arrangeGrob(p1a, p1b, ncol = 2, widths = c(1.02, 0.98))
save_fig_safe(fig1, file.path(fig_dir, "fig1_path_diagnostics"), width = 7.4, height = 3.45)

# ==============================================================================
# FIGURE 2: Experiment 1 Calibration & Runtime Pareto Frontier (300 Datasets)
# ==============================================================================
exp1_main <- exp1_df %>%
  filter(method %in% names(method_labels)) %>%
  mutate(
    regime_lbl = factor(regime_labels[regime], levels = unname(regime_labels)),
    method_lbl = factor(method_labels[method], levels = names(method_colors))
  )

exp1_sum <- exp1_main %>%
  group_by(regime, regime_lbl, method, method_lbl) %>%
  summarise(
    n = n(),
    n_valid = sum(joint_valid == 1),
    n_pass = sum(pass_flag == 1),
    n_interior = sum(calib_status == "calibrated_interior"),
    n_bound_lo = sum(calib_status == "boundary_low"),
    n_bound_hi = sum(calib_status == "boundary_high"),
    marg_m = mean(cov95_marg),
    marg_se = sd(cov95_marg) / sqrt(n()),
    joint_m = mean(cov95_joint),
    joint_n = sum(cov95_joint),
    joint_lo = wilson_lo(sum(cov95_joint), n()),
    joint_hi = wilson_hi(sum(cov95_joint), n()),
    width_m = mean(width95),
    rmse_m = mean(rmse),
    lpd_m = mean(pred_lpd),
    eta_m = mean(eta_hat),
    eta_sd = sd(eta_hat),
    root_res_int_max = safe_max(root_eq_residual[calib_status == "calibrated_interior"]),
    k_m = safe_mean(k_hat),
    max_k_m = safe_mean(max_k_path),
    sel_fail_pct = 100 * mean(psis_passed == 0),
    path_fail_pct = 100 * mean(path_passed == 0),
    ess_m = safe_mean(ess),
    min_ess_path_m = safe_mean(min_ess_path),
    mbar_res_max = safe_max(mbar_residual),
    mbar_gap_mean = safe_mean(mbar_spectral_gap),
    mbar_gap_min = ifelse(any(is.finite(mbar_spectral_gap)), min(mbar_spectral_gap[is.finite(mbar_spectral_gap)]), NA_real_),
    rhat_max = safe_max(rhat_max),
    n_div_tot = sum(n_divergences, na.rm = TRUE),
    wall_m = mean(wall_ms),
    mcmc_m = mean(mcmc_ms),
    calib_m = mean(calib_ms),
    .groups = "drop"
  )

p2a <- ggplot(exp1_sum, aes(x = method_lbl, y = marg_m, color = method_lbl)) +
  geom_hline(yintercept = 0.95, linetype = "dashed", color = "#333333", linewidth = 0.45) +
  geom_point(size = 1.9) +
  geom_errorbar(aes(ymin = pmax(0, marg_m - 1.96 * marg_se), ymax = pmin(1, marg_m + 1.96 * marg_se)), width = 0.25, linewidth = 0.45) +
  facet_wrap(~ regime_lbl, nrow = 1) +
  scale_y_continuous(limits = c(0.25, 1.03), labels = percent_format(accuracy = 1)) +
  scale_color_manual(values = method_colors, name = NULL) +
  labs(
    title = "(A) Marginal 95% Credible Interval Coverage Across Five Regimes (60 Datasets Each, d = 8)",
    x = NULL,
    y = "Marginal 95% Coverage"
  ) +
  theme_numenomics(base_size = 8.2) +
  theme(
    axis.text.x = element_blank(),
    axis.ticks.x = element_blank(),
    legend.position = "bottom",
    strip.text = element_text(size = 7.4, face = "bold")
  ) +
  guides(color = guide_legend(nrow = 3))

exp1_pareto <- exp1_main %>%
  filter(regime != "R0_wellspec", !(method %in% c("SameMeat_Exact", "ExactPath_Conjugate"))) %>%
  group_by(method_lbl) %>%
  summarise(
    marg_m = mean(cov95_marg),
    joint_m = mean(cov95_joint),
    wall_m = mean(wall_ms),
    .groups = "drop"
  )

p2b <- ggplot(exp1_pareto, aes(x = wall_m, y = joint_m, color = method_lbl)) +
  geom_hline(yintercept = 0.95, linetype = "dashed", color = "#333333", linewidth = 0.45) +
  geom_point(size = 3.0) +
  geom_text(
    aes(label = method_lbl),
    vjust = -0.9, hjust = 0.5, size = 2.4, fontface = "bold", show.legend = FALSE, check_overlap = TRUE
  ) +
  scale_x_log10(breaks = c(60, 100, 200, 400, 800), limits = c(50, 1200)) +
  scale_y_continuous(limits = c(-0.04, 1.12), labels = percent_format(accuracy = 1)) +
  scale_color_manual(values = method_colors, guide = "none") +
  labs(
    title = "(B) Joint 95% Ellipsoid Coverage vs. MCMC Wall-Clock Time (Mean Across R1-R4; Closed-Form Exact ~ 1 ms)",
    x = "Mean Wall-Clock Time per Dataset (ms, log scale)",
    y = "Joint 95% Ellipsoid Coverage"
  ) +
  theme_numenomics(base_size = 8.2)

fig2 <- arrangeGrob(p2a, p2b, nrow = 2, heights = c(1.18, 0.96))
save_fig_safe(fig2, file.path(fig_dir, "fig2_exp1_calibration"), width = 7.4, height = 5.4)

# ==============================================================================
# FIGURE 3: Experiment 2 High-Dimensional GLM Scaling & Empirical Overlap
# ==============================================================================
exp2_sum <- exp2_df %>%
  group_by(family, dim, method) %>%
  summarise(
    n = n(),
    n_valid = sum(joint_valid == 1),
    n_pass = sum(pass_flag == 1),
    n_psis_pass = sum(psis_passed == 1),
    marg_m = mean(cov95_marg),
    joint_m = mean(cov95_joint),
    joint_n = sum(cov95_joint),
    joint_valid_m = ifelse(sum(joint_valid == 1) > 0, mean(cov95_joint[joint_valid == 1]), NA_real_),
    joint_lo = wilson_lo(sum(cov95_joint), n()),
    joint_hi = wilson_hi(sum(cov95_joint), n()),
    cond_marg_m = ifelse(any(pass_flag == 1), mean(cov95_marg[pass_flag == 1]), NA_real_),
    cond_joint_m = ifelse(any(pass_flag == 1), mean(cov95_joint[pass_flag == 1]), NA_real_),
    eta_m = mean(eta_hat),
    root_res_int_max = safe_max(root_eq_residual[calib_status == "calibrated_interior"]),
    k_m = safe_mean(k_hat),
    max_k_m = safe_mean(max_k_path),
    sel_fail_pct = 100 * mean(psis_passed == 0),
    path_fail_pct = 100 * mean(path_passed == 0),
    ess_m = safe_mean(ess),
    min_ess_path_m = safe_mean(min_ess_path),
    mbar_res_max = safe_max(mbar_residual),
    mbar_gap_mean = safe_mean(mbar_spectral_gap),
    mbar_gap_min = ifelse(any(is.finite(mbar_spectral_gap)), min(mbar_spectral_gap[is.finite(mbar_spectral_gap)]), NA_real_),
    rhat_max = safe_max(rhat_max),
    n_div_tot = sum(n_divergences, na.rm = TRUE),
    wall_m = mean(wall_ms),
    mcmc_m = mean(mcmc_ms),
    calib_m = mean(calib_ms),
    .groups = "drop"
  )

# Exact paired McNemar test comparing MBAR_M5 and MBAR_M6 vs SameMeat_PlugIn (Major 5!)
sm_e2 <- exp2_df %>%
  filter(method == "SameMeat_PlugIn") %>%
  select(family, dim, dataset_idx, sm_joint = cov95_joint, sm_marg = cov95_marg)

exp2_mcnemar <- exp2_df %>%
  filter(method %in% c("MBAR_M5", "MBAR_M6")) %>%
  inner_join(sm_e2, by = c("family", "dim", "dataset_idx")) %>%
  group_by(family, dim, method) %>%
  summarise(
    n = n(),
    mbar_joint_n = sum(cov95_joint == 1),
    sm_joint_n = sum(sm_joint == 1),
    n_10 = sum(cov95_joint == 1 & sm_joint == 0),
    n_01 = sum(cov95_joint == 0 & sm_joint == 1),
    mcnemar_p = ifelse(
      sum(cov95_joint != sm_joint) > 0,
      binom.test(sum(cov95_joint == 1 & sm_joint == 0), sum(cov95_joint != sm_joint), p = 0.5)$p.value,
      1.0
    ),
    marg_diff_mean = mean(cov95_marg - sm_marg),
    marg_diff_se = sd(cov95_marg - sm_marg) / sqrt(n()),
    .groups = "drop"
  )

# Paired dataset-by-dataset speedup vs BruteForce_5Fold_CV strictly over matched dataset_idx!
cv_rows_e2 <- exp2_df %>%
  filter(method == "BruteForce_5Fold_CV") %>%
  select(family, dim, dataset_idx, cv_wall_ms = wall_ms)

exp2_paired <- exp2_df %>%
  inner_join(cv_rows_e2, by = c("family", "dim", "dataset_idx")) %>%
  group_by(family, dim, method) %>%
  summarise(
    n_paired = n(),
    paired_speedup_mean = mean(cv_wall_ms / wall_ms),
    paired_speedup_se = sd(cv_wall_ms / wall_ms) / sqrt(n()),
    paired_ratio_means = mean(cv_wall_ms) / mean(wall_ms),
    .groups = "drop"
  )

exp2_sum <- exp2_sum %>%
  left_join(exp2_paired, by = c("family", "dim", "method"))

exp2_pois <- exp2_sum %>% filter(family == "poisson")

p3_k_df <- exp2_pois %>%
  filter(method %in% c("SingleAnchor_M1", "MBAR_M3", "MBAR_M5", "MBAR_M6")) %>%
  mutate(
    max_k_plot = pmin(max_k_m, 3.0),
    m_lbl = recode(method,
      "SingleAnchor_M1" = "M = 1 (Single-Anchor)",
      "MBAR_M3"         = "M = 3 MBAR Bridge",
      "MBAR_M5"         = "M = 5 MBAR Bridge",
      "MBAR_M6"         = "M = 6 (Thm. 2 at d=50)"
    )
  )

p3a <- ggplot(p3_k_df, aes(x = dim, y = max_k_plot, color = m_lbl, shape = m_lbl)) +
  geom_hline(yintercept = 0.7, linetype = "dashed", color = "#b2182b", linewidth = 0.5) +
  geom_hline(yintercept = 0.0, linetype = "dotted", color = "#666666", linewidth = 0.4) +
  geom_line(data = filter(p3_k_df, method != "MBAR_M6"), linewidth = 0.9) +
  geom_point(size = 2.7) +
  scale_x_continuous(breaks = c(5, 15, 30, 50)) +
  scale_color_manual(
    values = c(
      "M = 1 (Single-Anchor)"  = "#d95f02",
      "M = 3 MBAR Bridge"      = "#1b9e77",
      "M = 5 MBAR Bridge"      = "#1f3a5f",
      "M = 6 (Thm. 2 at d=50)" = "#7570b3"
    ),
    name = NULL
  ) +
  scale_shape_manual(
    values = c(
      "M = 1 (Single-Anchor)"  = 17,
      "M = 3 MBAR Bridge"      = 15,
      "M = 5 MBAR Bridge"      = 16,
      "M = 6 (Thm. 2 at d=50)" = 18
    ),
    name = NULL
  ) +
  annotate("text", x = 36, y = 0.95, label = "Unreliable (k >= 0.7)", color = "#b2182b", size = 2.5, fontface = "bold") +
  labs(
    title = "(A) Common-Grid Path Max Pareto k-hat vs. Dimension d",
    subtitle = "Overdispersed Poisson GLM on [0.04, 1.25] (capped at 3.0)",
    x = "Parameter dimension d",
    y = expression(paste("Mean max ", hat(k), " over interior path"))
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

p3_t_df <- exp2_pois %>%
  filter(method %in% c("SameMeat_PlugIn", "MBAR_M3", "MBAR_M5", "MBAR_M6", "BruteForce_5Fold_CV")) %>%
  mutate(
    m_lbl = recode(method,
      "SameMeat_PlugIn"     = "Same-Meat Plug-In (1 refit)",
      "MBAR_M3"             = "MBAR M = 3 (Ours)",
      "MBAR_M5"             = "MBAR M = 5 (Ours)",
      "MBAR_M6"             = "MBAR M = 6 (d=50)",
      "BruteForce_5Fold_CV" = "5-Fold Nested CV"
    )
  )

p3b <- ggplot(p3_t_df, aes(x = dim, y = wall_m / 1000, color = m_lbl, shape = m_lbl)) +
  geom_line(data = filter(p3_t_df, method != "MBAR_M6"), linewidth = 0.9) +
  geom_point(size = 2.6) +
  scale_x_continuous(breaks = c(5, 15, 30, 50)) +
  scale_y_log10(labels = label_number(accuracy = 0.1)) +
  scale_color_manual(
    values = c(
      "Same-Meat Plug-In (1 refit)" = "#17becf",
      "MBAR M = 3 (Ours)"           = "#1b9e77",
      "MBAR M = 5 (Ours)"           = "#1f3a5f",
      "MBAR M = 6 (d=50)"           = "#7570b3",
      "5-Fold Nested CV"            = "#e7298a"
    ),
    name = NULL
  ) +
  scale_shape_manual(
    values = c(
      "Same-Meat Plug-In (1 refit)" = 1,
      "MBAR M = 3 (Ours)"           = 15,
      "MBAR M = 5 (Ours)"           = 16,
      "MBAR M = 6 (d=50)"           = 18,
      "5-Fold Nested CV"            = 17
    ),
    name = NULL
  ) +
  labs(
    title = "(B) Synchronized Warm Wall-Clock Time (d = 5 to 50)",
    subtitle = "Single-pass MBAR bridges vs. plug-in & 5-fold CV",
    x = "Parameter dimension d",
    y = "Mean Wall-Clock Time (seconds, log scale)"
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

fig3 <- arrangeGrob(p3a, p3b, ncol = 2)
save_fig_safe(fig3, file.path(fig_dir, "fig3_highdim_scaling"), width = 7.4, height = 3.6)

# ==============================================================================
# FIGURE 4: Real-World Epilepsy CIs (+ CR1 Wald) & Confounder Boundary (Wilson)
# ==============================================================================
ep_plot_df <- exp3_ep %>%
  filter(param != "Intercept", method %in% c("StandardBayes", "Cluster_CR1_Wald", "MBAR_HC2", "MBAR_Cluster", "BruteForce_5Fold_CV")) %>%
  mutate(
    m_lbl = factor(recode(method,
      "StandardBayes"       = "Standard Bayes",
      "Cluster_CR1_Wald"    = "Cluster CR1 Wald",
      "MBAR_HC2"            = "MBAR HC2 (i.i.d.)",
      "MBAR_Cluster"        = "MBAR Cluster (Ours)",
      "BruteForce_5Fold_CV" = "5-Fold CV"
    ), levels = c("Standard Bayes", "Cluster CR1 Wald", "MBAR HC2 (i.i.d.)", "MBAR Cluster (Ours)", "5-Fold CV")),
    param_f = factor(param, levels = rev(c("Trt(progabide)", "log(base/4)", "log(age)", "Trt*log(base)", "V4")))
  )

p4a <- ggplot(ep_plot_df, aes(x = mean, y = param_f, color = m_lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#555555", linewidth = 0.45) +
  geom_point(position = position_dodge(width = 0.62), size = 1.7) +
  geom_errorbar(aes(xmin = ci_lo, xmax = ci_hi), orientation = "y", position = position_dodge(width = 0.62), width = 0.22, linewidth = 0.60) +
  scale_color_manual(
    values = c(
      "Standard Bayes"      = "#666666",
      "Cluster CR1 Wald"    = "#d95f02",
      "MBAR HC2 (i.i.d.)"   = "#7570b3",
      "MBAR Cluster (Ours)" = "#1f3a5f",
      "5-Fold CV"           = "#e7298a"
    ),
    name = NULL
  ) +
  labs(
    title = "(A) Epilepsy Poisson GLM 95% Intervals",
    subtitle = "Cluster-robust MBAR vs. direct CR1 Wald & CV",
    x = "Estimate & 95% interval",
    y = NULL
  ) +
  theme_numenomics(base_size = 8.2) +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 2))

conf_plot_df <- exp4_conf %>%
  filter(method == "MBAR_PathSandwich") %>%
  group_by(rho_conf) %>%
  summarise(
    n = n(),
    kl_m = mean(cov95_coord1_kl),
    kl_lo = wilson_lo(sum(cov95_coord1_kl), n()),
    kl_hi = wilson_hi(sum(cov95_coord1_kl), n()),
    tr_m = mean(cov95_coord1_true),
    tr_lo = wilson_lo(sum(cov95_coord1_true), n()),
    tr_hi = wilson_hi(sum(cov95_coord1_true), n()),
    .groups = "drop"
  ) %>%
  pivot_longer(cols = c(kl_m, tr_m), names_to = "target", values_to = "cov") %>%
  mutate(
    ci_lo = ifelse(target == "kl_m", kl_lo, tr_lo),
    ci_hi = ifelse(target == "kl_m", kl_hi, tr_hi),
    target_lbl = ifelse(target == "kl_m", "KL Projection (theta*_KL)", "Causal Parameter (theta_true)")
  )

p4b <- ggplot(conf_plot_df, aes(x = rho_conf, y = cov, color = target_lbl, shape = target_lbl)) +
  geom_hline(yintercept = 0.95, linetype = "dashed", color = "#333333", linewidth = 0.45) +
  geom_line(linewidth = 0.95) +
  geom_point(size = 2.6) +
  geom_errorbar(aes(ymin = ci_lo, ymax = ci_hi), width = 0.03, linewidth = 0.5) +
  scale_y_continuous(limits = c(0, 1.05), labels = percent_format(accuracy = 1)) +
  scale_x_continuous(breaks = c(0.0, 0.25, 0.50, 0.75, 0.90)) +
  scale_color_manual(
    values = c("KL Projection (theta*_KL)" = "#1f3a5f", "Causal Parameter (theta_true)" = "#d95f02"),
    name = NULL
  ) +
  scale_shape_manual(
    values = c("KL Projection (theta*_KL)" = 16, "Causal Parameter (theta_true)" = 17),
    name = NULL
  ) +
  labs(
    title = "(B) Confounder Bias Boundary (95% Wilson Score CIs)",
    subtitle = "Scalar eta covers theta*_KL, not biased theta_true",
    x = expression(paste("Omitted-confounder correlation ", rho[conf])),
    y = "Coord. 1 95% Coverage"
  ) +
  theme_numenomics(base_size = 8.2) +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

fig4 <- arrangeGrob(p4a, p4b, ncol = 2, widths = c(1.06, 0.94))
save_fig_safe(fig4, file.path(fig_dir, "fig4_real_and_failure"), width = 7.4, height = 3.6)

# ==============================================================================
# TABLES (6 Auto-Generated Typst Tables: Tab 1-4 + Tab 5a + Tab 5b)
# ==============================================================================

# Table 1: Experiment 1 Calibration Summary (300 datasets)
tab1_df <- exp1_sum %>%
  arrange(regime_lbl, method_lbl) %>%
  mutate(
    Regime = as.character(regime_lbl),
    Method = recode(method,
      "MBAR_PathSandwich"    = "MBAR Path-Sand. (Ours)",
      "ExactPath_Conjugate"  = "Exact Path (Gauss.)",
      "SameMeat_Exact"       = "Same-Meat Exact (Gauss.)",
      "SameMeat_PlugIn_NUTS" = "Same-Meat Plug-In (NUTS)",
      "SyringMartin_GPC"     = "Syring-Martin GPC\u2020",
      "Lyddon_PlugIn"        = "Lyddon Plug-In",
      "TraceRatio_PlugIn"    = "Sqrt-Trace Plug-In",
      "BruteForce_5Fold_CV"  = "5-Fold Nested CV\u2020",
      "SingleAnchor_IS"      = "Single-Anchor IS",
      "StandardBayes"        = "Standard Bayes"
    ),
    `Marg. 95%` = sprintf("%.1f%%", 100 * marg_m),
    `Joint 95%` = sprintf("%.1f%%", 100 * joint_m),
    `CI Width` = sprintf("%.3f", width_m),
    `Selected eta` = ifelse(method == "StandardBayes", "1.000", fmt_pm_u(eta_m, eta_sd, 3)),
    `Sel. k (Fail%)` = ifelse(
      method %in% c("MBAR_PathSandwich", "SingleAnchor_IS"),
      sprintf("%.2f (%.0f%%)", k_m, sel_fail_pct),
      "--"
    ),
    `Path Max k` = ifelse(
      method %in% c("MBAR_PathSandwich", "SingleAnchor_IS"),
      sprintf("%.2f (%.0f%%)", max_k_m, path_fail_pct),
      "--"
    ),
    `Time (ms)` = ifelse(wall_m < 5, sprintf("%.1f", wall_m), sprintf("%.0f", wall_m))
  ) %>%
  select(Regime, Method, `Marg. 95%`, `Joint 95%`, `CI Width`, `Selected eta`, `Sel. k (Fail%)`, `Path Max k`, `Time (ms)`)

tab1_df$Regime[duplicated(tab1_df$Regime)] <- ""
write_typst_table_compact(
  tab1_df,
  file.path(tab_dir, "tab1_exp1_calibration.typ"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.6pt", inset_y = "1.7pt"
)

# Table 2: Experiment 2 High-Dimensional GLM Scaling Summary
tab2_df <- exp2_sum %>%
  mutate(
    Task = ifelse(family == "poisson", sprintf("Poisson d=%d", dim), sprintf("Binomial d=%d", dim)),
    Method = recode(method,
      "StandardBayes"       = "Standard Bayes",
      "SingleAnchor_M1"     = "Single-Anchor (M=1)",
      "SameMeat_PlugIn"     = "Same-Meat Plug-In",
      "Lyddon_PlugIn"       = "Lyddon Plug-In",
      "BruteForce_5Fold_CV" = "5-Fold Nested CV",
      "MBAR_M3"             = "MBAR Bridge (M=3)",
      "MBAR_M5"             = "MBAR Bridge (M=5)",
      "MBAR_M6"             = "MBAR Bridge (M=6)"
    ),
    method_ord = match(method, c("StandardBayes", "SingleAnchor_M1", "SameMeat_PlugIn", "Lyddon_PlugIn", "BruteForce_5Fold_CV", "MBAR_M3", "MBAR_M5", "MBAR_M6")),
    fam_ord = ifelse(family == "poisson", 1, 2)
  ) %>%
  arrange(fam_ord, dim, method_ord) %>%
  mutate(
    `Marg. 95%` = sprintf("%.1f%%", 100 * marg_m),
    `Joint 95%` = sprintf("%.1f%%", 100 * joint_m),
    `Val/Pass/N` = sprintf("%d/%d/%d", n_valid, n_pass, n),
    `Sel. k (Fail%)` = ifelse(
      method %in% c("SingleAnchor_M1", "MBAR_M3", "MBAR_M5", "MBAR_M6"),
      ifelse(is.finite(k_m), sprintf("%.2f (%.0f%%)", k_m, sel_fail_pct), sprintf("inf (%.0f%%)", sel_fail_pct)),
      "--"
    ),
    `Path Max k` = ifelse(
      method %in% c("SingleAnchor_M1", "MBAR_M3", "MBAR_M5", "MBAR_M6"),
      ifelse(is.finite(max_k_m), sprintf("%.2f (%.0f%%)", max_k_m, path_fail_pct), sprintf("inf (%.0f%%)", path_fail_pct)),
      "--"
    ),
    `ESS` = sprintf("%.0f", ess_m),
    `Time (ms)` = sprintf("%.0f", wall_m),
    `Paired vs. CV` = sprintf("%.2fx", paired_speedup_mean)
  ) %>%
  select(Task, Method, `Marg. 95%`, `Joint 95%`, `Val/Pass/N`, `Sel. k (Fail%)`, `Path Max k`, ESS, `Time (ms)`, `Paired vs. CV`)

tab2_df$Task[duplicated(tab2_df$Task)] <- ""
write_typst_table_compact(
  tab2_df,
  file.path(tab_dir, "tab2_exp2_highdim.typ"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.2pt", inset_y = "1.8pt"
)

# Table 3: Experiment 3 Real-World 50/50 Split-Half Parameter Agreement
exp3_sum <- exp3_sp %>%
  group_by(dataset, method) %>%
  summarise(
    n = n(),
    n_valid = sum(joint_valid == 1),
    n_pass = sum(pass_flag == 1),
    marg_m = mean(agree95_marg),
    marg_se = sd(agree95_marg) / sqrt(n()),
    joint_m = mean(agree95_joint),
    joint_se = sd(agree95_joint) / sqrt(n()),
    width_m = mean(width95),
    lpd_m = mean(pred_lpd),
    eta_m = mean(eta_hat),
    eta_sd = sd(eta_hat),
    root_res_int_max = safe_max(root_eq_residual[calib_status == "calibrated_interior"]),
    k_m = safe_mean(k_hat),
    max_k_m = safe_mean(max_k_path),
    sel_fail_pct = 100 * mean(psis_passed == 0),
    ess_m = safe_mean(ess),
    mbar_res_max = safe_max(mbar_residual),
    mbar_gap_min = ifelse(any(is.finite(mbar_spectral_gap)), min(mbar_spectral_gap[is.finite(mbar_spectral_gap)]), NA_real_),
    rhat_max = safe_max(rhat_max),
    n_div_tot = sum(n_divergences, na.rm = TRUE),
    wall_m = mean(wall_ms),
    .groups = "drop"
  )

tab3_df <- exp3_sum %>%
  mutate(
    Dataset = recode(dataset, "Epilepsy_Poisson" = "Epilepsy (d=6)", "Boston_Housing" = "Boston (d=14)"),
    Method = recode(method,
      "StandardBayes"           = "Standard Bayes",
      "SingleAnchor_IS"         = "Single-Anchor IS",
      "SameMeat_Exact"          = "Same-Meat Exact (Gauss.)",
      "SameMeat_PlugIn_NUTS"    = "Same-Meat Plug-In (NUTS)",
      "SameMeat_Cluster_PlugIn" = "Same-Meat Cluster (NUTS)",
      "TraceRatio_PlugIn"       = "Sqrt-Trace Plug-In",
      "Lyddon_PlugIn"           = "Lyddon Plug-In",
      "MBAR_HC2"                = "MBAR HC2 (i.i.d.)",
      "MBAR_Cluster"            = "MBAR Cluster (Ours)",
      "MBAR_PathSandwich"       = "MBAR Path-Sand. (Ours)",
      "BruteForce_5Fold_CV"     = "5-Fold Nested CV"
    ),
    m_ord = match(method, c(
      "StandardBayes", "SingleAnchor_IS", "SameMeat_Exact", "SameMeat_PlugIn_NUTS",
      "SameMeat_Cluster_PlugIn", "TraceRatio_PlugIn", "Lyddon_PlugIn", "BruteForce_5Fold_CV",
      "MBAR_HC2", "MBAR_Cluster", "MBAR_PathSandwich"
    ))
  ) %>%
  arrange(Dataset, m_ord) %>%
  mutate(
    `Marg. Agree` = sprintf("%.1f%%", 100 * marg_m),
    `Joint Agree` = sprintf("%.1f%%", 100 * joint_m),
    `CI Width` = sprintf("%.3f", width_m),
    `Test LPD` = sprintf("%.3f", lpd_m),
    `Selected eta` = ifelse(method == "StandardBayes", "1.000", fmt_pm_u(eta_m, eta_sd, 3)),
    `Sel. k (Fail%)` = ifelse(
      method %in% c("SingleAnchor_IS", "MBAR_HC2", "MBAR_Cluster", "MBAR_PathSandwich"),
      sprintf("%.2f (%.0f%%)", k_m, sel_fail_pct),
      "--"
    ),
    `Time (ms)` = ifelse(wall_m < 5, sprintf("%.1f", wall_m), sprintf("%.0f", wall_m))
  ) %>%
  select(Dataset, Method, `Marg. Agree`, `Joint Agree`, `CI Width`, `Test LPD`, `Selected eta`, `Sel. k (Fail%)`, `Time (ms)`)

tab3_df$Dataset[duplicated(tab3_df$Dataset)] <- ""
write_typst_table_compact(
  tab3_df,
  file.path(tab_dir, "tab3_exp3_real.typ"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.6pt", inset_y = "2.0pt"
)

# Table 4: Full-Data Epilepsy Parameter Estimates & 95% Intervals (including Direct CR1 Wald!)
tab4_df <- exp3_ep %>%
  filter(method %in% c("StandardBayes", "Cluster_CR1_Wald", "SameMeat_Cluster_PlugIn", "MBAR_HC2", "MBAR_Cluster", "BruteForce_5Fold_CV")) %>%
  mutate(
    ci_str = sprintf("%.3f [%.3f, %.3f]", mean, ci_lo, ci_hi),
    m_col = recode(method,
      "StandardBayes"           = "Standard Bayes",
      "Cluster_CR1_Wald"        = "Cluster CR1 Wald",
      "SameMeat_Cluster_PlugIn" = "Same-Meat Cluster",
      "MBAR_HC2"                = "MBAR HC2",
      "MBAR_Cluster"            = "MBAR Cluster (Ours)",
      "BruteForce_5Fold_CV"     = "5-Fold CV"
    )
  ) %>%
  select(Parameter = param, m_col, ci_str) %>%
  pivot_wider(names_from = m_col, values_from = ci_str) %>%
  select(Parameter, `Standard Bayes`, `Cluster CR1 Wald`, `Same-Meat Cluster`, `MBAR HC2`, `MBAR Cluster (Ours)`, `5-Fold CV`)

write_typst_table_compact(
  tab4_df,
  file.path(tab_dir, "tab4_exp3_epil_params.typ"),
  align = c("left", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.2pt", inset_y = "2.2pt"
)

# Table 5a & 5b: Experiment 4 Split into TWO Clean Panels with Separate Headers (m1!)
t5a_df <- exp4_conf %>%
  filter(method == "MBAR_PathSandwich") %>%
  group_by(rho_conf) %>%
  summarise(
    Setting = sprintf("rho_conf = %.2f", first(rho_conf)),
    `Coord. 1 KL` = sprintf("%.1f%%", 100 * mean(cov95_coord1_kl)),
    `Coord. 1 True` = sprintf("%.1f%%", 100 * mean(cov95_coord1_true)),
    `Joint KL` = sprintf("%.1f%%", 100 * mean(cov95_kl_joint)),
    `|Err| / SD` = sprintf("%.2f", mean(coord1_abs_err / coord1_sd)),
    `Selected eta` = sprintf("%.3f", mean(eta_hat)),
    `Sel. k` = sprintf("%.2f", mean(k_hat)),
    .groups = "drop"
  ) %>%
  select(-rho_conf)

write_typst_table_compact(
  t5a_df,
  file.path(tab_dir, "tab5a_exp4_confounder.typ"),
  align = c("left", "right", "right", "right", "right", "right", "right"),
  inset_x = "3.8pt", inset_y = "2.5pt"
)

t5b_df <- exp4_ani %>%
  group_by(aniso_ratio) %>%
  summarise(
    Setting = sprintf("r = %.0f:1", first(aniso_ratio)),
    `Clean Coords` = sprintf("%.1f%%", 100 * mean(cov95_clean_coords)),
    `Noisy Coord.` = sprintf("%.1f%%", 100 * mean(cov95_noisy_coord)),
    `Joint 95%` = sprintf("%.1f%%", 100 * mean(cov95_joint)),
    `Clean/Noisy Width` = sprintf("%.2fx", mean(width_clean / width_noisy)),
    `Selected eta` = sprintf("%.3f", mean(eta_hat)),
    `Sel. k` = sprintf("%.2f", mean(k_hat)),
    .groups = "drop"
  ) %>%
  select(-aniso_ratio)

write_typst_table_compact(
  t5b_df,
  file.path(tab_dir, "tab5b_exp4_anisotropic.typ"),
  align = c("left", "right", "right", "right", "right", "right", "right"),
  inset_x = "3.8pt", inset_y = "2.5pt"
)

# Emit comprehensive JSON summary for 100% machine-verified prose numbers
exp1_loo_sum <- exp1_df %>%
  filter(method == "MBAR_PSIS_LOO") %>%
  group_by(regime) %>%
  summarise(
    n = n(),
    marg = mean(cov95_marg),
    joint = mean(cov95_joint),
    width = mean(width95),
    eta = mean(eta_hat),
    lpd = mean(pred_lpd),
    k_full = safe_mean(k_hat),
    loo_max_k = safe_mean(loo_max_k),
    loo_fail_pct = 100 * mean(psis_passed == 0),
    wall_ms = mean(wall_ms),
    .groups = "drop"
  )

exp1_exact_fast <- exp1_df %>%
  filter(method %in% c("Exact_Gaussian_GPC", "Exact_Gaussian_5FoldCV")) %>%
  group_by(regime, method) %>%
  summarise(eta = mean(eta_hat), wall_ms = mean(wall_ms), .groups = "drop")

loo_audit_sum <- loo_aud_df %>%
  group_by(regime) %>%
  summarise(
    n = n(),
    agree_pct = 100 * mean(eta_agree),
    agree_n = sum(eta_agree),
    eta_psis_m = mean(eta_loo_psis),
    eta_exact_m = mean(eta_loo_exact),
    sel_elpd_abs_med = median(sel_elpd_abs_diff),
    sel_elpd_abs_max = max(sel_elpd_abs_diff),
    worst_idx = dataset_idx[which.max(sel_elpd_abs_diff)],
    worst_signed_diff = sel_elpd_signed_diff[which.max(sel_elpd_abs_diff)],
    worst_k = loo_max_k_per_obs[which.max(sel_elpd_abs_diff)],
    max_elpd_diff_med = median(max_elpd_abs_diff),
    max_elpd_diff_max = max(max_elpd_abs_diff),
    loo_max_k_m = safe_mean(loo_max_k_per_obs),
    loo_max_k_fail_pct = 100 * mean(!is.finite(loo_max_k_per_obs) | loo_max_k_per_obs >= 0.7),
    grid_max_k_med = median(grid_max_loo_k),
    grid_max_k_max = max(grid_max_loo_k),
    frac_all_cand_reliable = mean(all_candidates_reliable),
    n_all_cand_reliable = sum(all_candidates_reliable),
    .groups = "drop"
  )

exp1_exact_path_diff <- exp1_main %>%
  filter(method == "MBAR_PathSandwich") %>%
  select(regime, dataset_idx, eta_mbar = eta_hat) %>%
  inner_join(
    exp1_main %>% filter(method == "ExactPath_Conjugate") %>%
      select(regime, dataset_idx, eta_exact = eta_hat),
    by = c("regime", "dataset_idx")
  ) %>%
  group_by(regime) %>%
  summarise(
    n = n(),
    eta_abs_diff_mean = mean(abs(eta_mbar - eta_exact)),
    eta_abs_diff_max = max(abs(eta_mbar - eta_exact)),
    .groups = "drop"
  )

exp1_paired_speedups <- exp1_main %>%
  filter(method == "MBAR_PathSandwich") %>%
  select(regime, dataset_idx, mbar_ms = wall_ms) %>%
  inner_join(
    exp1_main %>% filter(method %in% c("SyringMartin_GPC", "BruteForce_5Fold_CV", "SameMeat_PlugIn_NUTS")) %>%
      select(regime, dataset_idx, comp = method, comp_ms = wall_ms),
    by = c("regime", "dataset_idx")
  ) %>%
  group_by(regime, comp) %>%
  summarise(
    paired_speedup_mean = mean(comp_ms / mbar_ms),
    paired_speedup_se = sd(comp_ms / mbar_ms) / sqrt(n()),
    ratio_of_means = mean(comp_ms) / mean(mbar_ms),
    .groups = "drop"
  )

stats_out <- list(
  exp1 = exp1_sum,
  exp1_exact_path_diff = exp1_exact_path_diff,
  exp1_paired_speedups = exp1_paired_speedups,
  exp1_loo = exp1_loo_sum,
  exp1_loo_audit = loo_audit_sum,
  exp1_exact_fast = exp1_exact_fast,
  exp1_refit_audit = rf1_aud_df %>% group_by(regime) %>%
    summarise(
      mean_l2 = mean(mean_l2_vs_direct),
      mean_l2_w = mean(mean_l2_weighted_vs_direct),
      mean_mcse_l2 = mean(direct_mean_mcse_l2),
      mean_max_z_mcse = mean(mean_max_z_mcse),
      width_rel_err_avg = mean(width_rel_err_vs_direct),
      width_rel_err_avg_max = max(width_rel_err_vs_direct),
      width_rel_err_coord_mean = mean(width_rel_err_coord_mean),
      width_rel_err_coord_max = max(width_rel_err_coord_max),
      direct_width_rel_mcse = mean(direct_width_rel_mcse_mean),
      rs_vs_w_err = mean(width_rel_err_resampled_vs_weighted),
      rs_vs_w_coord_err = mean(width_rel_err_resampled_vs_weighted_coord_mean),
      n_div_tot = sum(n_divergences, na.rm = TRUE),
      rhat_max = safe_max(rhat_max),
      .groups = "drop"
    ),
  exp2 = exp2_sum,
  exp2_mcnemar = exp2_mcnemar,
  exp2_refit_audit = rf2_aud_df %>% group_by(family, dim, method) %>%
    summarise(
      mean_l2 = mean(mean_l2_vs_direct),
      mean_mcse_l2 = mean(direct_mean_mcse_l2),
      mean_max_z_mcse = mean(mean_max_z_mcse),
      width_rel_err_avg = mean(width_rel_err_vs_direct),
      width_rel_err_avg_max = max(width_rel_err_vs_direct),
      width_rel_err_coord_mean = mean(width_rel_err_coord_mean),
      width_rel_err_coord_max = max(width_rel_err_coord_max),
      direct_width_rel_mcse = mean(direct_width_rel_mcse_mean),
      n_div_tot = sum(n_divergences, na.rm = TRUE),
      rhat_max = safe_max(rhat_max),
      .groups = "drop"
    ),
  exp3_splits = exp3_sum,
  exp3_epil_full = exp3_ep %>% group_by(method) %>%
    summarise(
      eta = first(eta_hat), root_res = first(root_eq_residual), status = first(calib_status),
      k = first(k_hat), ess = first(ess),
      mbar_res = first(mbar_residual), mbar_gap = first(mbar_spectral_gap),
      rhat = first(rhat_max), n_div = first(n_divergences), ms = first(wall_ms),
      .groups = "drop"
    ),
  exp3_epil_trt_v4 = exp3_ep %>% filter(param %in% c("Trt(progabide)", "V4")),
  exp4_conf = exp4_conf %>% group_by(rho_conf, method) %>%
    summarise(
      kl1 = mean(cov95_coord1_kl),
      kl1_lo = wilson_lo(sum(cov95_coord1_kl), n()),
      kl1_hi = wilson_hi(sum(cov95_coord1_kl), n()),
      tr1 = mean(cov95_coord1_true),
      tr1_lo = wilson_lo(sum(cov95_coord1_true), n()),
      tr1_hi = wilson_hi(sum(cov95_coord1_true), n()),
      kl_j = mean(cov95_kl_joint),
      err_sd = mean(coord1_abs_err / coord1_sd),
      eta = mean(eta_hat),
      root_res_int_max = safe_max(root_eq_residual[calib_status == "calibrated_interior"]),
      k = safe_mean(k_hat),
      mbar_res_max = safe_max(mbar_residual),
      mbar_gap_min = ifelse(any(is.finite(mbar_spectral_gap)), min(mbar_spectral_gap[is.finite(mbar_spectral_gap)]), NA_real_),
      rhat_max = safe_max(rhat_max),
      n_div_tot = sum(n_divergences, na.rm = TRUE),
      .groups = "drop"
    ),
  exp4_aniso = exp4_ani %>% group_by(aniso_ratio) %>%
    summarise(
      noisy = mean(cov95_noisy_coord),
      clean = mean(cov95_clean_coords),
      overall = mean(cov95_overall_marg),
      joint = mean(cov95_joint),
      width_ratio = mean(width_clean / width_noisy),
      eta = mean(eta_hat),
      root_res_int_max = safe_max(root_eq_residual[calib_status == "calibrated_interior"]),
      k = safe_mean(k_hat),
      mbar_res_max = safe_max(mbar_residual),
      mbar_gap_min = ifelse(any(is.finite(mbar_spectral_gap)), min(mbar_spectral_gap[is.finite(mbar_spectral_gap)]), NA_real_),
      rhat_max = safe_max(rhat_max),
      n_div_tot = sum(n_divergences, na.rm = TRUE),
      .groups = "drop"
    ),
  fig1_profile_stats = prof_df %>% group_by(regime) %>%
    summarise(
      eta_psand = first(eta_psand),
      max_k_mbar = max(k_hat_mbar),
      max_eta_naive_fail = ifelse(any(k_hat_naive >= 0.7), max(eta[k_hat_naive >= 0.7]), NA_real_),
      .groups = "drop"
    )
)
write_json(stats_out, file.path(paper_root, "results/analysis_summary.json"), auto_unbox = TRUE, pretty = TRUE, digits = 8)

cat("Generated 4 vector figures (SVG+PDF) and 6 Typst tables successfully!\n")
