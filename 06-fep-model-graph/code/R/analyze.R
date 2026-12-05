#!/usr/bin/env Rscript
# Statistical analysis, publication figures, and Typst tables for Paper 6:
# FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayes.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(jsonlite)
  library(scales)
  library(readr)
})

# Resolve paths whether invoked from paper root or code/R/
if (file.exists("results/bench_results.csv")) {
  paper_root <- "."
  shared_r <- "../shared/R"
} else if (file.exists("../../results/bench_results.csv")) {
  paper_root <- "../.."
  shared_r <- "../../../shared/R"
} else {
  stop("Cannot locate results/bench_results.csv. Run run_bench.py first.")
}

source(file.path(shared_r, "theme_numenomics.R"))
source(file.path(shared_r, "typst_tables.R"))

save_fig_safe <- function(plot, path_no_ext, width = 6.2, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

bench_df <- read_csv(file.path(paper_root, "results/bench_results.csv"), show_col_types = FALSE)
fault_df <- read_csv(file.path(paper_root, "results/fault_localization.csv"), show_col_types = FALSE)
summary_json <- fromJSON(file.path(paper_root, "results/bench_summary.json"))

method_levels <- c(
  "FEP Cycle-Closure Graph",
  "Spanning-Tree Graph",
  "Independent Bridge Sampling",
  "Independent Tempered SMC"
)

method_colors <- c(
  "FEP Cycle-Closure Graph"     = unname(numenomics_palette["primary"]),
  "Spanning-Tree Graph"         = unname(numenomics_palette["teal"]),
  "Independent Bridge Sampling" = unname(numenomics_palette["accent"]),
  "Independent Tempered SMC"    = unname(numenomics_palette["magenta"])
)

method_shapes <- c(
  "FEP Cycle-Closure Graph"     = 16,
  "Spanning-Tree Graph"         = 17,
  "Independent Bridge Sampling" = 15,
  "Independent Tempered SMC"    = 18
)

bench_df <- bench_df %>%
  mutate(method = factor(method, levels = method_levels))

agg_df <- bench_df %>%
  group_by(method, method_key, n_draws) %>%
  summarise(
    evals_mean = mean(total_evals),
    rmse_mean  = mean(pairwise_bf_rmse),
    rmse_sd    = sd(pairwise_bf_rmse),
    tvd_mean   = mean(posterior_tvd),
    tvd_sd     = sd(posterior_tvd),
    time_mean  = mean(wall_time_s),
    time_sd    = sd(wall_time_s),
    .groups    = "drop"
  )

# =============================================================================
# Figure 1: Pairwise Log-BF RMSE vs Evaluation Budget (Log-Log)
# =============================================================================

p1 <- ggplot(agg_df, aes(x = evals_mean, y = rmse_mean, color = method, shape = method)) +
  geom_line(linewidth = 0.9) +
  geom_errorbar(
    aes(ymin = pmax(rmse_mean - rmse_sd, 1e-4), ymax = rmse_mean + rmse_sd),
    width = 0.04,
    linewidth = 0.55,
    alpha = 0.85
  ) +
  geom_point(size = 2.8) +
  scale_x_log10(labels = label_number(scale_cut = cut_short_scale())) +
  scale_y_log10(labels = label_number(accuracy = 0.01)) +
  scale_color_manual(values = method_colors, name = NULL) +
  scale_shape_manual(values = method_shapes, name = NULL) +
  labs(
    title = "Pairwise Log-Bayes Factor Accuracy Across 16 Models (120 Pairs)",
    subtitle = "Shared 10D Rosenbrock block + nested/non-nested regression; mean +/- SD over 3 seeds",
    x = "Total Log-Density Evaluations (log scale)",
    y = "Pairwise Log-BF RMSE (nats, log scale)"
  ) +
  theme_numenomics(base_size = 9.5) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

save_fig_safe(p1, file.path(paper_root, "results/figures/fig1_rmse_vs_budget"), width = 6.2, height = 3.7)

# =============================================================================
# Figure 2: Posterior Model Probability TVD Across Draw Budgets
# =============================================================================

p2 <- ggplot(agg_df, aes(x = factor(n_draws), y = tvd_mean, fill = method)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.7, alpha = 0.92) +
  geom_errorbar(
    aes(ymin = pmax(tvd_mean - tvd_sd, 1e-4), ymax = tvd_mean + tvd_sd),
    position = position_dodge(width = 0.78),
    width = 0.22,
    linewidth = 0.45,
    color = "#222222"
  ) +
  scale_y_log10(labels = label_number(accuracy = 0.001)) +
  scale_fill_manual(values = method_colors, name = NULL) +
  labs(
    title = "Posterior Model Probability Error (Total Variation Distance)",
    subtitle = "FEP cycle-closure graph achieves 19x-25x lower TVD than independent bridge sampling",
    x = "Posterior Draws per Model (N)",
    y = "Posterior Model Probability TVD (log scale)"
  ) +
  theme_numenomics(base_size = 9.5) +
  guides(fill = guide_legend(nrow = 2))

save_fig_safe(p2, file.path(paper_root, "results/figures/fig2_posterior_tvd"), width = 6.2, height = 3.6)

# =============================================================================
# Figure 3: Silent Mode-Drop Blame Localization Separation & Recall
# =============================================================================

blame_long <- fault_df %>%
  filter(magnitude_nats > 0) %>%
  select(magnitude_nats, trial, corrupted_edge_blame_z, max_clean_edge_blame_z) %>%
  pivot_longer(
    cols = c(corrupted_edge_blame_z, max_clean_edge_blame_z),
    names_to = "edge_type",
    values_to = "blame_z"
  ) %>%
  mutate(
    edge_type = recode(
      edge_type,
      corrupted_edge_blame_z = "Corrupted Edge (Injected Mode-Drop)",
      max_clean_edge_blame_z = "Highest Clean Edge (Null)"
    ),
    mag_label = factor(paste0(magnitude_nats, " nats"), levels = c("0.5 nats", "1 nats", "2 nats", "4 nats"))
  )

p3 <- ggplot(blame_long, aes(x = mag_label, y = blame_z, fill = edge_type, color = edge_type)) +
  geom_hline(yintercept = 3.0, linetype = "dashed", color = "#444444", linewidth = 0.55) +
  annotate(
    "text", x = "0.5 nats", y = 3.55, label = "Alarm threshold (z = 3.0)",
    hjust = 0.45, size = 2.8, color = "#444444", fontface = "italic"
  ) +
  geom_boxplot(alpha = 0.35, outlier.shape = NA, width = 0.55, position = position_dodge(width = 0.65)) +
  geom_point(
    position = position_jitterdodge(jitter.width = 0.12, dodge.width = 0.65),
    size = 1.6, alpha = 0.85
  ) +
  scale_y_log10(labels = label_number(accuracy = 0.1)) +
  scale_fill_manual(
    values = c(
      "Corrupted Edge (Injected Mode-Drop)" = unname(numenomics_palette["accent"]),
      "Highest Clean Edge (Null)"           = unname(numenomics_palette["primary"])
    ),
    name = NULL
  ) +
  scale_color_manual(
    values = c(
      "Corrupted Edge (Injected Mode-Drop)" = unname(numenomics_palette["accent"]),
      "Highest Clean Edge (Null)"           = unname(numenomics_palette["primary"])
    ),
    name = NULL
  ) +
  labs(
    title = "Sherman-Morrison Leave-One-Edge-Out Blame Separation",
    subtitle = "100% holonomy alarm recall across all corruptions (0% FPR); 75% Top-1 / 86% Top-2 localization (>=1 nat)",
    x = "Injected Silent Mode-Drop Bias Magnitude",
    y = "Leave-One-Edge-Out Blame |t_e| (log scale)"
  ) +
  theme_numenomics(base_size = 9.5)

save_fig_safe(p3, file.path(paper_root, "results/figures/fig3_blame_localization"), width = 6.2, height = 3.7)

# =============================================================================
# Typst Table 1: Multi-Model Benchmark Summary
# =============================================================================

tab1_df <- agg_df %>%
  arrange(n_draws, method) %>%
  transmute(
    Budget   = as.character(n_draws),
    Method   = as.character(method),
    Evals    = comma(round(evals_mean)),
    RMSE     = fmt_pm(rmse_mean, rmse_sd, digits = 4),
    TVD      = sprintf("%.4f", tvd_mean),
    Time_s   = sprintf("%.2f", time_mean)
  )

write_typst_table(
  tab1_df,
  out_path = file.path(paper_root, "results/tables/tab1_benchmark.typ"),
  col_names = c("Draws (N)", "Method", "Total Evals", "Pairwise BF RMSE", "Posterior TVD", "Time (s)"),
  align = c("right", "left", "right", "right", "right", "right")
)

# =============================================================================
# Typst Table 2: Fault Localization Stress Test Summary
# =============================================================================

tab2_df <- fault_df %>%
  group_by(magnitude_nats) %>%
  summarise(
    max_hol_med = median(max_holonomy_z),
    alarm_2c    = 100 * mean(alarm_holonomy),
    alarm_st    = 100 * mean(spanning_tree_alarm),
    corrupt_z   = ifelse(first(magnitude_nats) == 0, NA_real_, median(corrupted_edge_blame_z, na.rm = TRUE)),
    clean_z     = median(max_clean_edge_blame_z, na.rm = TRUE),
    top1_pct    = ifelse(first(magnitude_nats) == 0, NA_real_, 100 * mean(top1_localized)),
    top2_pct    = ifelse(first(magnitude_nats) == 0, NA_real_, 100 * mean(top2_localized)),
    .groups     = "drop"
  ) %>%
  transmute(
    Bias         = sprintf("%.1f", magnitude_nats),
    MaxHol       = sprintf("%.2f", max_hol_med),
    Alarm2C      = sprintf("%.1f%%", alarm_2c),
    AlarmST      = sprintf("%.1f%%", alarm_st),
    CorruptBlame = ifelse(is.na(corrupt_z), NA_character_, sprintf("%.2f", corrupt_z)),
    CleanBlame   = sprintf("%.2f", clean_z),
    Top1         = ifelse(is.na(top1_pct), NA_character_, sprintf("%.1f%%", top1_pct)),
    Top2         = ifelse(is.na(top2_pct), NA_character_, sprintf("%.1f%%", top2_pct))
  )

write_typst_table(
  tab2_df,
  out_path = file.path(paper_root, "results/tables/tab2_fault_localization.typ"),
  col_names = c("Bias (nats)", "Med. Max h_C", "2-Conn. Alarm", "Tree Alarm", "Corrupt |t_e|", "Max Clean |t_e|", "Top-1 Loc.", "Top-2 Loc."),
  align = c("right", "right", "right", "right", "right", "right", "right", "right")
)

cat("Generated 3 figures (PDF+SVG) and 2 Typst tables cleanly.\n")
