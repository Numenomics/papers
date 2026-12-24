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
  "jet_sheaf_iso_pou",
  "flat_multipath_laplace",
  "gaussian_balance_mis",
  "student_t_balance_mis",
  "single_origin_jet"
)
method_labels <- c(
  "Jet-Sheaf (PoU)",
  "Jet-Sheaf (MIS)",
  "Jet-Sheaf (Iso PoU)",
  "Flat Multi-Path Laplace",
  "Gaussian Balance (MIS)",
  "Student-t (df=5) Balance",
  "Single-Origin Jet (M=1)"
)

method_colors <- c(
  "Jet-Sheaf (PoU)"          = unname(numenomics_palette["primary"]),
  "Jet-Sheaf (MIS)"          = unname(numenomics_palette["teal"]),
  "Jet-Sheaf (Iso PoU)"      = unname(numenomics_palette["gold"]),
  "Flat Multi-Path Laplace"  = unname(numenomics_palette["accent"]),
  "Gaussian Balance (MIS)"   = unname(numenomics_palette["magenta"]),
  "Student-t (df=5) Balance" = unname(numenomics_palette["slate"]),
  "Single-Origin Jet (M=1)"  = unname(numenomics_palette["purple"])
)
method_shapes <- c(16, 17, 1, 15, 3, 4, 18)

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
    spawns_mean = mean(n_ridge_spawns, na.rm = TRUE),
    splits_mean = mean(n_holonomy_splits, na.rm = TRUE),
    acg_mean    = if ("n_acg_tilted" %in% names(df)) mean(n_acg_tilted, na.rm = TRUE) else NA_real_,
    curved_mean = if ("n_curved_charts" %in% names(df)) mean(n_curved_charts, na.rm = TRUE) else NA_real_,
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
    khat_mean   = ifelse(all(is.na(pareto_khat)), NA_real_, mean(pareto_khat, na.rm = TRUE)),
    khat_sd     = ifelse(sum(!is.na(pareto_khat)) <= 1, NA_real_, sd(pareto_khat, na.rm = TRUE)),
    hol_n       = sum(n_nerve_triangles > 0 & !is.na(nerve_holonomy)),
    hol_mean    = ifelse(
      sum(n_nerve_triangles > 0 & !is.na(nerve_holonomy)) == 0,
      NA_real_,
      mean(nerve_holonomy[n_nerve_triangles > 0], na.rm = TRUE)
    ),
    hol_sd      = ifelse(
      sum(n_nerve_triangles > 0 & !is.na(nerve_holonomy)) <= 1,
      NA_real_,
      sd(nerve_holonomy[n_nerve_triangles > 0], na.rm = TRUE)
    ),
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
  scale_fill_manual(values = method_colors, name = NULL) +
  guides(fill = guide_legend(nrow = 3, byrow = TRUE)) +
  scale_y_continuous(limits = c(0, 105), breaks = seq(0, 100, 25)) +
  labs(
    title = "Importance Sampling Efficiency Across Benchmark Geometries",
    subtitle = "Mean ESS ratio (%) \u00B1 1 SD across 5 seeds (N = 1,024 frozen Phase 2 draws)",
    x = NULL,
    y = "ESS Ratio (%)"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(
    axis.text.x = element_text(angle = 18, hjust = 1),
    legend.position = "bottom",
    legend.text = element_text(size = 8.5)
  )

save_fig(fig1_ess, file.path(paper_dir, "results", "figures", "fig1_ess_comparison"), width = 6.5, height = 3.8)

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
  scale_color_manual(values = method_colors, name = NULL) +
  scale_shape_manual(values = method_shapes, name = NULL) +
  guides(
    color = guide_legend(nrow = 3, byrow = TRUE),
    shape = guide_legend(nrow = 3, byrow = TRUE)
  ) +
  scale_y_log10(
    breaks = c(1e-4, 1e-3, 1e-2, 1e-1, 1, 10),
    labels = c("1e-4", "0.001", "0.01", "0.1", "1.0", "10")
  ) +
  labs(
    title = "Normalizing Constant Accuracy Across Targets (Exact log Z = 0)",
    subtitle = "Mean |log Z_hat| \u00B1 1 SD (log scale; values floored at 1e-4; dashed line = 0.05)",
    x = NULL,
    y = "|log Z_hat - log Z|"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(
    axis.text.x = element_text(angle = 18, hjust = 1),
    legend.position = "bottom",
    legend.text = element_text(size = 8.5)
  )

save_fig(fig2_logz, file.path(paper_dir, "results", "figures", "fig2_logz_error"), width = 6.5, height = 3.8)

# =============================================================================
# Figure 3: Diagnostic Reliability (Pareto k-hat & Cech-Nerve Holonomy)
# =============================================================================

diag_df <- df %>%
  filter(method == "jet_sheaf_pou", n_nerve_triangles > 0)

fig3_khat <- ggplot(
  df %>% filter(!is.na(pareto_khat)) %>% mutate(khat_plot = pmin(pareto_khat, 2.5)),
  aes(x = target_f, y = khat_plot, color = method_f, shape = method_f)
) +
  geom_hline(yintercept = 0.5, linetype = "dotted", color = "#1b9e77", linewidth = 0.5) +
  geom_hline(yintercept = 0.7, linetype = "dashed", color = "#d95f02", linewidth = 0.5) +
  geom_jitter(
    position = position_jitterdodge(jitter.width = 0.08, dodge.width = 0.65),
    size = 1.9,
    alpha = 0.85
  ) +
  annotate("text", x = 0.52, y = 0.36, label = "k = 0.5", size = 2.6, color = "#1b9e77", hjust = 0) +
  annotate("text", x = 0.52, y = 0.86, label = "k = 0.7", size = 2.6, color = "#d95f02", hjust = 0) +
  scale_color_manual(values = method_colors, name = NULL) +
  scale_shape_manual(values = method_shapes, name = NULL) +
  guides(
    color = guide_legend(nrow = 3, byrow = TRUE),
    shape = guide_legend(nrow = 3, byrow = TRUE)
  ) +
  labs(
    title = "Zhang-Stephens Pareto k-hat Diagnostic Across All Seeds (Capped at 2.5)",
    subtitle = "Diagnostic guide: <= 0.5 good; > 0.7 flags unreliable importance weights",
    x = NULL,
    y = "Pareto k-hat"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(
    axis.text.x = element_text(angle = 18, hjust = 1),
    legend.position = "bottom",
    legend.text = element_text(size = 8.5)
  )

save_fig(fig3_khat, file.path(paper_dir, "results", "figures", "fig3_pareto_khat"), width = 6.5, height = 3.8)

# =============================================================================
# Typst Tables (compact Unicode +/- and clean column spacing)
# =============================================================================

fmt_pm_u <- function(mean_val, sd_val, digits = 2) {
  sprintf(paste0("%.", digits, "f\u00A0\u00B1\u00A0%.", digits, "f"), mean_val, sd_val)
}

write_compact_typst_table <- function(df, out_path, align, inset_x = "4pt", inset_y = "3pt") {
  dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
  ncols <- ncol(df)
  align_str <- paste0("(", paste(align, collapse = ", "), ")")
  header_cells <- paste0("[*", escape_typst(names(df)), "*]", collapse = ", ")
  row_lines <- vapply(seq_len(nrow(df)), function(i) {
    vals <- vapply(seq_len(ncols), function(j) {
      val <- df[[j]][i]
      if (is.na(val)) return("[--]")
      paste0("[", escape_typst(val), "]")
    }, character(1))
    paste0("  ", paste(vals, collapse = ", "), ",")
  }, character(1))
  lines <- c(
    "// Auto-generated by R; do not edit manually.",
    "#table(",
    paste0("  columns: ", ncols, ","),
    paste0("  align: ", align_str, ","),
    "  stroke: none,",
    paste0("  inset: (x: ", inset_x, ", y: ", inset_y, "),"),
    "  table.hline(stroke: 1.0pt),",
    paste0("  table.header(", header_cells, "),"),
    "  table.hline(stroke: 0.6pt),",
    row_lines,
    "  table.hline(stroke: 1.0pt),",
    ")"
  )
  writeLines(lines, out_path)
  invisible(out_path)
}

tab1 <- agg %>%
  arrange(target_f, method_f) %>%
  transmute(
    Target = as.character(target_f),
    Method = as.character(method_f),
    `ESS (%)` = fmt_pm_u(ess_mean, ess_sd, 1),
    `|log Z err|` = fmt_pm_u(logz_mean, logz_sd, 3),
    SWD = fmt_pm_u(swd_mean, swd_sd, 2),
    `Pareto k` = fmt_pm_u(khat_mean, khat_sd, 2),
    `Exec (s)` = fmt_pm_u(exec_mean, exec_sd, 2),
    `Wall (s)` = fmt_pm_u(wall_mean, wall_sd, 2)
  )

write_compact_typst_table(
  tab1,
  file.path(paper_dir, "results", "tables", "tab1_main_benchmark.typ"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.2pt",
  inset_y = "2.1pt"
)

# Table 2: Multimodal Mode-Weight TVD & Cech-Nerve Holonomy Summary
tab2_mm <- agg %>%
  filter(target %in% c("gmm_4mode_10d", "gmm_8mode_20d")) %>%
  arrange(target_f, method_f) %>%
  transmute(
    Target = as.character(target_f),
    Method = as.character(method_f),
    Charts = sprintf("%.1f", m_mean),
    `Mode TVD` = fmt_pm_u(tvd_mean, tvd_sd, 3),
    `|log Z err|` = fmt_pm_u(logz_mean, logz_sd, 3),
    `ESS (%)` = fmt_pm_u(ess_mean, ess_sd, 1)
  )

write_compact_typst_table(
  tab2_mm,
  file.path(paper_dir, "results", "tables", "tab2_multimodal.typ"),
  align = c("left", "left", "right", "right", "right", "right"),
  inset_x = "5pt",
  inset_y = "3.5pt"
)

tab3_nerve <- agg %>%
  filter(method == "jet_sheaf_pou") %>%
  arrange(target_f) %>%
  transmute(
    Target = as.character(target_f),
    `Dim` = as.character(dim),
    `M` = sprintf("%.1f", m_mean),
    `Curved` = ifelse(is.na(curved_mean), "--", sprintf("%.1f", curved_mean)),
    `Spawns` = sprintf("%.1f", spawns_mean),
    `Splits` = sprintf("%.1f", splits_mean),
    `ACG` = ifelse(is.na(acg_mean), "--", sprintf("%.1f", acg_mean)),
    `Edges` = sprintf("%.1f", edges_mean),
    `Tri.` = sprintf("%.1f", tri_mean),
    `Holonomy` = ifelse(
      hol_n == 0 | is.na(hol_mean),
      "--",
      ifelse(
        hol_n < n_seeds,
        paste0(fmt_pm_u(hol_mean, hol_sd, 2), " (", hol_n, "/", n_seeds, ")"),
        fmt_pm_u(hol_mean, hol_sd, 2)
      )
    ),
    `Pareto k` = fmt_pm_u(khat_mean, khat_sd, 2),
    `|log Z err|` = fmt_pm_u(logz_mean, logz_sd, 3)
  )

write_compact_typst_table(
  tab3_nerve,
  file.path(paper_dir, "results", "tables", "tab3_cech_nerve.typ"),
  align = c("left", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.4pt",
  inset_y = "3.2pt"
)

cat("Generated 3 figures and 3 main Typst tables cleanly.\n")

# =============================================================================
# Table 4: SOTA Reference Points (BlackJAX NUTS & Multi-Path PF) + posteriordb
# =============================================================================

sota_csv <- file.path(paper_dir, "results", "sota_posteriordb.csv")
if (file.exists(sota_csv)) {
  sota_df <- read_csv(sota_csv, show_col_types = FALSE)

  sota_target_levels <- c(
    "student_t_10d",
    "gmm_4mode_10d",
    "neals_funnel_10d",
    "blr",
    "low_dim_gauss_mix",
    "eight_schools_noncentered",
    "eight_schools_centered"
  )
  sota_target_labels <- c(
    "Student-t (10D)",
    "GMM 4-Mode (10D)",
    "Neal's Funnel (10D)",
    "BLR (6D, pdb)",
    "Gauss Mix (5D, pdb)",
    "8-Schools NC (10D, pdb)",
    "8-Schools C (10D, pdb)"
  )
  sota_method_levels <- c(
    "jet_sheaf_pou",
    "jet_sheaf_mis",
    "blackjax_multipathfinder",
    "blackjax_nuts"
  )
  sota_method_labels <- c(
    "Jet-Sheaf (PoU)",
    "Jet-Sheaf (MIS)",
    "BlackJAX PF",
    "BlackJAX NUTS"
  )

  sota_agg <- sota_df %>%
    mutate(
      target_f = factor(target, levels = sota_target_levels, labels = sota_target_labels),
      method_f = factor(method, levels = sota_method_levels, labels = sota_method_labels),
      ess_pct  = 100 * ess_ratio
    ) %>%
    group_by(suite, target, target_f, method, method_f) %>%
    summarise(
      ess_mean  = mean(ess_pct, na.rm = TRUE),
      ess_sd    = sd(ess_pct, na.rm = TRUE),
      swd_mean  = ifelse(all(is.na(swd)), NA_real_, mean(swd, na.rm = TRUE)),
      swd_sd    = ifelse(all(is.na(swd)), NA_real_, sd(swd, na.rm = TRUE)),
      rmsz_mean = ifelse(all(is.na(rms_mean_z)), NA_real_, mean(rms_mean_z, na.rm = TRUE)),
      rmsz_sd   = ifelse(all(is.na(rms_mean_z)), NA_real_, sd(rms_mean_z, na.rm = TRUE)),
      logz_mean = ifelse(all(is.na(log_z_abs_err)), NA_real_, mean(log_z_abs_err, na.rm = TRUE)),
      logz_sd   = ifelse(all(is.na(log_z_abs_err)), NA_real_, sd(log_z_abs_err, na.rm = TRUE)),
      sder_mean = ifelse(all(is.na(rms_sd_rel_err)), NA_real_, mean(rms_sd_rel_err, na.rm = TRUE)),
      sder_sd   = ifelse(all(is.na(rms_sd_rel_err)), NA_real_, sd(rms_sd_rel_err, na.rm = TRUE)),
      khat_mean = ifelse(all(is.na(pareto_khat)), NA_real_, mean(pareto_khat, na.rm = TRUE)),
      khat_sd   = ifelse(all(is.na(pareto_khat)), NA_real_, sd(pareto_khat, na.rm = TRUE)),
      rhat_mean = ifelse(all(is.na(max_rhat)), NA_real_, mean(max_rhat, na.rm = TRUE)),
      rhat_sd   = ifelse(all(is.na(max_rhat)), NA_real_, sd(max_rhat, na.rm = TRUE)),
      .groups   = "drop"
    ) %>%
    arrange(target_f, method_f)

  # Split Table 4 into two panels so every column has strictly one metric
  tab4a_analytical <- sota_agg %>%
    filter(suite == "analytical") %>%
    transmute(
      Target = as.character(target_f),
      Method = as.character(method_f),
      `ESS (%)` = fmt_pm_u(ess_mean, ess_sd, 1),
      `SWD` = fmt_pm_u(swd_mean, swd_sd, 2),
      `|log Z err|` = ifelse(is.na(logz_mean), "--", fmt_pm_u(logz_mean, logz_sd, 3)),
      `Pareto k` = ifelse(is.na(khat_mean), "--", fmt_pm_u(khat_mean, khat_sd, 2)),
      `Max R-hat` = ifelse(is.na(rhat_mean), "--", fmt_pm_u(rhat_mean, rhat_sd, 2))
    )

  write_compact_typst_table(
    tab4a_analytical,
    file.path(paper_dir, "results", "tables", "tab4a_sota_analytical.typ"),
    align = c("left", "left", "right", "right", "right", "right", "right"),
    inset_x = "4pt",
    inset_y = "2.5pt"
  )

  tab4b_posteriordb <- sota_agg %>%
    filter(suite == "posteriordb") %>%
    transmute(
      Model = as.character(target_f),
      Method = as.character(method_f),
      `ESS (%)` = fmt_pm_u(ess_mean, ess_sd, 1),
      `RMS z` = fmt_pm_u(rmsz_mean, rmsz_sd, 3),
      `SD err` = fmt_pm_u(sder_mean, sder_sd, 3),
      `Pareto k` = ifelse(is.na(khat_mean), "--", fmt_pm_u(khat_mean, khat_sd, 2)),
      `Max R-hat` = ifelse(is.na(rhat_mean), "--", fmt_pm_u(rhat_mean, rhat_sd, 2))
    )

  write_compact_typst_table(
    tab4b_posteriordb,
    file.path(paper_dir, "results", "tables", "tab4b_sota_posteriordb.typ"),
    align = c("left", "left", "right", "right", "right", "right", "right"),
    inset_x = "4pt",
    inset_y = "2.5pt"
  )
  cat("Generated tab4a_sota_analytical.typ and tab4b_sota_posteriordb.typ cleanly.\n")
}


# =============================================================================
# Table 5: High-Dimensional Matrix-Free DPLR Scale-Up (d = 100, 250, 500)
# =============================================================================

highd_csv <- file.path(paper_dir, "results", "highd_dplr_bench.csv")
if (file.exists(highd_csv)) {
  hd_df <- read_csv(highd_csv, show_col_types = FALSE)

  hd_target_levels <- c(
    "spiked_gaussian",
    "spiked_student_t_nu3",
    "spiked_t_mix_4mode",
    "dense_ill_cond_gauss"
  )
  hd_target_labels <- c(
    "Spiked Gauss (M=1)",
    "Spiked t (nu=3, M=1)",
    "Spiked t-Mix (nu=4, M=4)",
    "Dense Cont. Gauss (Adv.)"
  )
  hd_method_levels <- c(
    "dplr_jet_sheaf_pou",
    "dense_jet_sheaf_pou",
    "dplr_gaussian_balance_mis",
    "dplr_student_t_balance_mis"
  )
  hd_method_labels <- c(
    "DPLR Jet-Atlas (PoU)",
    "Dense Jet-Atlas (PoU)",
    "DPLR Gauss Balance",
    "DPLR t_5 Balance"
  )

  hd_agg <- hd_df %>%
    filter(
      method %in% hd_method_levels,
      !(target == "dense_ill_cond_gauss" & !(method %in% c("dplr_jet_sheaf_pou", "dense_jet_sheaf_pou")))
    ) %>%
    mutate(
      target_f = factor(target, levels = hd_target_levels, labels = hd_target_labels),
      method_f = factor(method, levels = hd_method_levels, labels = hd_method_labels),
      ess_pct  = 100 * ess_ratio
    ) %>%
    group_by(target, target_f, dim, method, method_f) %>%
    summarise(
      ess_mean   = mean(ess_pct, na.rm = TRUE),
      ess_sd     = sd(ess_pct, na.rm = TRUE),
      logz_mean  = mean(log_z_abs_err, na.rm = TRUE),
      khat_mean  = mean(pareto_khat, na.rm = TRUE),
      sprd_mean  = ifelse(all(is.na(max_bulk_spread)), NA_real_, mean(max_bulk_spread, na.rm = TRUE)),
      plan_mean  = mean(total_plan_sec, na.rm = TRUE),
      exec_mean  = mean(exec_time_sec, na.rm = TRUE),
      .groups    = "drop"
    ) %>%
    arrange(target_f, dim, method_f)

  tab5_highd <- hd_agg %>%
    transmute(
      Target = as.character(target_f),
      `d` = as.character(dim),
      Method = as.character(method_f),
      `ESS (%)` = fmt_pm_u(ess_mean, ess_sd, 1),
      `|log Z err|` = ifelse(logz_mean >= 10, sprintf("%.1f", logz_mean), sprintf("%.3f", logz_mean)),
      `Pareto k` = sprintf("%.2f", khat_mean),
      `Spread` = ifelse(is.na(sprd_mean), "--", sprintf("%.2f", sprd_mean)),
      `Plan (s)` = sprintf("%.3f", plan_mean),
      `Exec (s)` = sprintf("%.3f", exec_mean)
    )

  write_compact_typst_table(
    tab5_highd,
    file.path(paper_dir, "results", "tables", "tab5_highd_dplr.typ"),
    align = c("left", "right", "left", "right", "right", "right", "right", "right", "right"),
    inset_x = "2.6pt",
    inset_y = "2.2pt"
  )
  cat("Generated tab5_highd_dplr.typ cleanly.\n")
}
