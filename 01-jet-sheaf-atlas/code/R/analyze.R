#!/usr/bin/env Rscript
# Statistical analysis, vector figures, and Typst tables for Paper 1: Jet-Sheaf Atlas.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(scales)
  library(jsonlite)
})

# Resolve paths whether invoked from paper root (make analyze) or code/R/
if (file.exists("results/bench_results.csv")) {
  paper_dir <- "."
  shared_r_dir <- "../shared/R"
} else if (file.exists("../../results/bench_results.csv")) {
  paper_dir <- "../.."
  shared_r_dir <- "../../../shared/R"
} else {
  stop("Cannot locate results/bench_results.csv from working directory: ", getwd())
}

source(file.path(shared_r_dir, "theme_numenomics.R"))
source(file.path(shared_r_dir, "typst_tables.R"))

save_fig <- function(plot, path_no_ext, width = 6.5, height = 3.5) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

df <- read_csv(
  file.path(paper_dir, "results", "bench_results.csv"),
  show_col_types = FALSE
)

# Clean display labels and factor ordering
target_levels <- c(
  "student_t_10d",
  "gmm_4mode_10d",
  "gmm_8mode_20d",
  "ill_cond_gaussian_100d",
  "rosenbrock_10d",
  "neals_funnel_10d"
)
target_labels <- c(
  "Student-t (10D)",
  "GMM 4-Mode (10D)",
  "GMM 8-Mode (20D)",
  "Ill-Cond Gauss (100D)",
  "Rosenbrock (10D)",
  "Neal's Funnel (10D)"
)

method_levels <- c(
  "jet_sheaf_pou",
  "jet_sheaf_mis",
  "flat_multipath_laplace",
  "single_origin_jet"
)
method_labels <- c(
  "Jet-Sheaf (PoU)",
  "Jet-Sheaf (MIS)",
  "Flat Multi-Path Laplace",
  "Single-Origin Jet (#77)"
)

method_colors <- c(
  "Jet-Sheaf (PoU)"         = unname(numenomics_palette["primary"]),
  "Jet-Sheaf (MIS)"         = unname(numenomics_palette["teal"]),
  "Flat Multi-Path Laplace" = unname(numenomics_palette["accent"]),
  "Single-Origin Jet (#77)" = unname(numenomics_palette["purple"])
)

df <- df %>%
  mutate(
    target_f = factor(target, levels = target_levels, labels = target_labels),
    method_f = factor(method, levels = method_levels, labels = method_labels),
    ess_pct  = 100 * ess_ratio
  )

# Summary statistics per (target, method)
agg <- df %>%
  group_by(target, target_f, dim, method, method_f) %>%
  summarise(
    n_seeds     = n(),
    m_mean      = mean(n_charts, na.rm = TRUE),
    edges_mean  = mean(n_nerve_edges, na.rm = TRUE),
    tri_mean    = mean(n_nerve_triangles, na.rm = TRUE),
    ess_mean    = mean(ess_pct, na.rm = TRUE),
    ess_sd      = sd(ess_pct, na.rm = TRUE),
    logz_mean   = mean(log_z_abs_err, na.rm = TRUE),
    logz_sd     = sd(log_z_abs_err, na.rm = TRUE),
    swd_mean    = mean(swd, na.rm = TRUE),
    swd_sd      = sd(swd, na.rm = TRUE),
    tvd_mean    = ifelse(all(is.na(mode_tvd)), NA_real_, mean(mode_tvd, na.rm = TRUE)),
    tvd_sd      = ifelse(all(is.na(mode_tvd)), NA_real_, sd(mode_tvd, na.rm = TRUE)),
    khat_mean   = mean(pareto_khat, na.rm = TRUE),
    khat_sd     = sd(pareto_khat, na.rm = TRUE),
    hol_mean    = ifelse(all(is.na(nerve_holonomy)), NA_real_, mean(nerve_holonomy, na.rm = TRUE)),
    hol_sd      = ifelse(all(is.na(nerve_holonomy)), NA_real_, sd(nerve_holonomy, na.rm = TRUE)),
    wall_mean   = mean(wall_time_sec, na.rm = TRUE),
    wall_sd     = sd(wall_time_sec, na.rm = TRUE),
    exec_mean   = mean(exec_time_sec, na.rm = TRUE),
    exec_sd     = sd(exec_time_sec, na.rm = TRUE),
    .groups = "drop"
  )

# =============================================================================
# Figure 1: ESS Ratio (%) and |log Z_hat - log Z| Error Across All 6 Targets
# =============================================================================

p1_df <- agg %>%
  select(target_f, method_f, ess_mean, ess_sd, logz_mean, logz_sd) %>%
  pivot_longer(
    cols = c(ess_mean, logz_mean),
    names_to = "metric",
    values_to = "val"
  ) %>%
  mutate(
    sd = ifelse(metric == "ess_mean", ess_sd, logz_sd),
    metric_f = factor(
      metric,
      levels = c("ess_mean", "logz_mean"),
      labels = c("ESS Ratio (%)", "Absolute log Z Error (|log Z_hat|)")
    )
  )

fig1_ess <- ggplot(agg, aes(x = target_f, y = ess_mean, fill = method_f)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.72, alpha = 0.92) +
  geom_errorbar(
    aes(ymin = pmax(0, ess_mean - ess_sd), ymax = pmin(100, ess_mean + ess_sd)),
    position = position_dodge(width = 0.78),
    width = 0.22,
    linewidth = 0.35,
    color = "#222222"
  ) +
  scale_fill_manual(values = method_colors, name = "Method") +
  scale_y_continuous(limits = c(0, 105), breaks = seq(0, 100, 25)) +
  labs(
    title = "Importance Sampling Efficiency Across Benchmark Geometries",
    subtitle = "Mean ESS ratio (%) +/- 1 SD across 5 seeds (N = 1,024 frozen Phase 2 draws)",
    x = NULL,
    y = "ESS Ratio (%)"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(axis.text.x = element_text(angle = 18, hjust = 1))

save_fig(fig1_ess, file.path(paper_dir, "results", "figures", "fig1_ess_comparison"), width = 6.5, height = 3.5)

# =============================================================================
# Figure 2: Evidence Accuracy (|log Z_hat|) on Log Scale
# =============================================================================

fig2_logz <- ggplot(agg, aes(x = target_f, y = pmax(logz_mean, 1e-4), color = method_f, shape = method_f)) +
  geom_point(position = position_dodge(width = 0.6), size = 2.6) +
  geom_errorbar(
    aes(
      ymin = pmax(1e-4, logz_mean - logz_sd),
      ymax = pmax(1e-4, logz_mean + logz_sd)
    ),
    position = position_dodge(width = 0.6),
    width = 0.25,
    linewidth = 0.45
  ) +
  geom_hline(yintercept = 0.05, linetype = "dashed", color = "#666666", linewidth = 0.4) +
  scale_color_manual(values = method_colors, name = "Method") +
  scale_shape_manual(values = c(16, 17, 15, 18), name = "Method") +
  scale_y_log10(
    breaks = c(1e-3, 1e-2, 1e-1, 1, 10),
    labels = c("0.001", "0.01", "0.1", "1.0", "10")
  ) +
  labs(
    title = "Normalizing Constant Accuracy Across Targets (Exact log Z = 0)",
    subtitle = "Mean |log Z_hat| +/- 1 SD (log scale; dashed line = 0.05 accuracy reference)",
    x = NULL,
    y = "|log Z_hat - log Z|"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(axis.text.x = element_text(angle = 18, hjust = 1))

save_fig(fig2_logz, file.path(paper_dir, "results", "figures", "fig2_logz_error"), width = 6.5, height = 3.5)

# =============================================================================
# Figure 3: Diagnostic Reliability (Pareto k-hat & Cech-Nerve Holonomy)
# =============================================================================

diag_df <- df %>%
  filter(method == "jet_sheaf_pou", n_nerve_triangles > 0)

fig3_khat <- ggplot(
  df %>% mutate(khat_plot = pmin(pareto_khat, 2.5)),
  aes(x = target_f, y = khat_plot, color = method_f, shape = method_f)
) +
  geom_hline(yintercept = 0.5, linetype = "dotted", color = "#1b9e77", linewidth = 0.5) +
  geom_hline(yintercept = 0.7, linetype = "dashed", color = "#d95f02", linewidth = 0.5) +
  geom_jitter(
    position = position_jitterdodge(jitter.width = 0.08, dodge.width = 0.65),
    size = 1.9,
    alpha = 0.85
  ) +
  annotate("text", x = 0.55, y = 0.54, label = "k = 0.5", size = 2.6, color = "#1b9e77", hjust = 0) +
  annotate("text", x = 0.55, y = 0.76, label = "k = 0.7", size = 2.6, color = "#d95f02", hjust = 0) +
  scale_color_manual(values = method_colors, name = "Method") +
  scale_shape_manual(values = c(16, 17, 15, 18), name = "Method") +
  labs(
    title = "PSIS Pareto k-hat Diagnostic Across All Seeds (Capped at 2.5)",
    subtitle = "Values <= 0.5 indicate finite IS variance; > 0.7 flags unreliable curved-ridge proposals",
    x = NULL,
    y = "Pareto k-hat"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(axis.text.x = element_text(angle = 18, hjust = 1))

save_fig(fig3_khat, file.path(paper_dir, "results", "figures", "fig3_pareto_khat"), width = 6.5, height = 3.5)

# =============================================================================
# Typst Tables
# =============================================================================

tab1 <- agg %>%
  arrange(target_f, method_f) %>%
  transmute(
    Target = as.character(target_f),
    Method = as.character(method_f),
    `ESS (%)` = fmt_pm(ess_mean, ess_sd, 1),
    `|log Z err|` = fmt_pm(logz_mean, logz_sd, 3),
    SWD = fmt_pm(swd_mean, swd_sd, 2),
    `Pareto k` = fmt_pm(khat_mean, khat_sd, 2),
    `Exec (s)` = fmt_pm(exec_mean, exec_sd, 2)
  )

write_typst_table(
  tab1,
  file.path(paper_dir, "results", "tables", "tab1_main_benchmark.typ"),
  align = c("left", "left", "right", "right", "right", "right", "right")
)

# Table 2: Multimodal Mode-Weight TVD & Cech-Nerve Holonomy Summary
tab2_mm <- agg %>%
  filter(target %in% c("gmm_4mode_10d", "gmm_8mode_20d")) %>%
  arrange(target_f, method_f) %>%
  transmute(
    Target = as.character(target_f),
    Method = as.character(method_f),
    Charts = sprintf("%.1f", m_mean),
    `Mode TVD` = fmt_pm(tvd_mean, tvd_sd, 3),
    `|log Z err|` = fmt_pm(logz_mean, logz_sd, 3),
    `ESS (%)` = fmt_pm(ess_mean, ess_sd, 1)
  )

write_typst_table(
  tab2_mm,
  file.path(paper_dir, "results", "tables", "tab2_multimodal.typ"),
  align = c("left", "left", "right", "right", "right", "right")
)

tab3_nerve <- agg %>%
  filter(method == "jet_sheaf_pou") %>%
  arrange(target_f) %>%
  transmute(
    Target = as.character(target_f),
    `Dim` = as.character(dim),
    `Charts (M)` = sprintf("%.1f", m_mean),
    `Nerve Edges` = sprintf("%.1f", edges_mean),
    `Triangles` = sprintf("%.1f", tri_mean),
    `Holonomy` = ifelse(is.na(hol_mean), "--", fmt_pm(hol_mean, hol_sd, 2)),
    `Pareto k` = fmt_pm(khat_mean, khat_sd, 2),
    `|log Z err|` = fmt_pm(logz_mean, logz_sd, 3)
  )

write_typst_table(
  tab3_nerve,
  file.path(paper_dir, "results", "tables", "tab3_cech_nerve.typ"),
  align = c("left", "right", "right", "right", "right", "right", "right", "right")
)

cat("Generated 3 figures and 3 Typst tables cleanly.\n")
