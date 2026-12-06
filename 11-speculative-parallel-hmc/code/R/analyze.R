#!/usr/bin/env Rscript
# Statistical analysis, publication vector figures (SVG + PDF), and Typst tables
# for Paper 11: Speculative Parallel-in-Time Exact Hamiltonian Monte Carlo.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(jsonlite)
  library(scales)
  library(readr)
})

if (file.exists("results/gpu_bench_results.json")) {
  paper_root <- "."
  shared_r <- "../shared/R"
} else if (file.exists("../../results/gpu_bench_results.json")) {
  paper_root <- "../.."
  shared_r <- "../../../shared/R"
} else {
  stop("Cannot locate results/gpu_bench_results.json. Run GPU benchmark and extract_results.py first.")
}

source(file.path(shared_r, "theme_numenomics.R"))
source(file.path(shared_r, "typst_tables.R"))

save_fig_safe <- function(plot, path_no_ext, width = 6.3, height = 3.7) {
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

res_json   <- fromJSON(file.path(paper_root, "results/gpu_bench_results.json"))
main_df    <- read_csv(file.path(paper_root, "results/main_benchmarks.csv"), show_col_types = FALSE)
roof_df    <- read_csv(file.path(paper_root, "results/roofline.csv"), show_col_types = FALSE)
scale_df   <- read_csv(file.path(paper_root, "results/scaling.csv"), show_col_types = FALSE)
stress_df  <- read_csv(file.path(paper_root, "results/surrogate_stress.csv"), show_col_types = FALSE)

fig_dir <- file.path(paper_root, "results/figures")
tab_dir <- file.path(paper_root, "results/tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)

D_main <- res_json$environment$D_main
K_main <- res_json$environment$K_main
tree_key <- sprintf("spec_tree_D%d", D_main)
lin_key  <- sprintf("spec_linear_K%d", K_main)
tree_lbl <- sprintf("Binary-Tree Spec. HMC (D=%d)", D_main)
lin_lbl  <- sprintf("Linear-Lookahead Spec. HMC (K=%d)", K_main)

method_map <- setNames(
  c(tree_lbl, lin_lbl, "Serial Surrogate HMC", "Delayed-Acceptance HMC", "BlackJAX Tuned HMC", "BlackJAX NUTS"),
  c(tree_key, lin_key, "serial_surr_hmc", "delayed_acc_hmc", "blackjax_hmc", "blackjax_nuts")
)
method_levels <- unname(method_map)

method_colors <- setNames(
  c(
    unname(numenomics_palette["primary"]),
    unname(numenomics_palette["teal"]),
    unname(numenomics_palette["purple"]),
    unname(numenomics_palette["gold"]),
    unname(numenomics_palette["accent"]),
    unname(numenomics_palette["slate"])
  ),
  method_levels
)

target_order <- c(
  "logreg_100k_d128",
  "covtype_200k",
  "curved_student_t_100k_d32",
  "poisson_glmm_100k_d64",
  "nonlinear_mlp_50k_d52",
  "eight_schools_ncp"
)

cov_dim <- res_json$targets$covtype_200k$dim
target_short <- c(
  logreg_100k_d128          = "LogReg\n(100k, d=128)",
  covtype_200k              = sprintf("UCI Covertype\n(200k, d=%d)", cov_dim),
  curved_student_t_100k_d32 = "Curved Student-t\n(100k, d=32)",
  poisson_glmm_100k_d64     = "Poisson GLMM\n(100k, d=64)",
  nonlinear_mlp_50k_d52     = "Nonlinear MLP\n(50k, d=52)*",
  eight_schools_ncp         = "8-Schools NCP\n(N=8, d=10)*"
)

main_df <- main_df %>%
  mutate(
    method_label = factor(method_map[method], levels = method_levels),
    target_f     = factor(target_short[target], levels = unname(target_short[target_order]))
  )

# =============================================================================
# Figure 1: GPU Speedup & Effective Sampling Throughput Across 6 Benchmarks
# =============================================================================

fig1_df <- main_df %>%
  filter(method %in% names(method_map)) %>%
  select(target_f, target, method_label, converged, wall_time_s_mean, bulk_ess_min_per_s) %>%
  pivot_longer(
    cols = c(wall_time_s_mean, bulk_ess_min_per_s),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    # Strictly omit unresolved rows from the Bulk-ESS/s panel (no faded bars!)
    plot_val = ifelse(metric == "bulk_ess_min_per_s" & !converged, NA_real_, pmax(value, 0.05)),
    metric = factor(
      metric,
      levels = c("wall_time_s_mean", "bulk_ess_min_per_s"),
      labels = c(
        "Single-Chain Wall Time (s, lower is better)",
        "Multi-Chain Min Bulk-ESS / Second (higher is better; resolved rows only)"
      )
    )
  )

# Annotate targets where zero samplers meet the study convergence criterion
unres_targets <- main_df %>%
  group_by(target_f) %>%
  summarise(n_conv = sum(converged, na.rm = TRUE), .groups = "drop") %>%
  filter(n_conv == 0) %>%
  mutate(
    metric = factor(
      "Multi-Chain Min Bulk-ESS / Second (higher is better; resolved rows only)",
      levels = levels(fig1_df$metric)
    ),
    label_txt = "unres.",
    y_pos = 180.0
  )

p1 <- ggplot(fig1_df, aes(x = target_f, y = plot_val, fill = method_label)) +
  geom_col(position = position_dodge(width = 0.80), width = 0.74, color = "white", linewidth = 0.2, na.rm = TRUE) +
  geom_text(
    data = unres_targets,
    aes(x = target_f, y = y_pos, label = label_txt),
    inherit.aes = FALSE,
    size = 2.9,
    color = "#666666",
    fontface = "italic"
  ) +
  facet_wrap(~ metric, scales = "free_y", ncol = 1) +
  scale_y_log10(labels = label_number(accuracy = 0.1, big.mark = ",")) +
  scale_fill_manual(values = method_colors) +
  labs(
    title = "NVIDIA T4 GPU Single-Chain Wall Time and Multi-Chain Bulk-ESS Rate",
    subtitle = sprintf(
      "4 dispersed chains (%d warmup + %d draws, in-kernel PRNG); unresolved rows omitted from ESS/s (* controls)",
      res_json$environment$n_warmup, res_json$environment$n_samples
    ),
    x = NULL,
    y = "Value (log10 scale)",
    fill = "Sampler"
  ) +
  theme_numenomics(base_size = 9.0) +
  theme(
    legend.position = "bottom",
    legend.title = element_text(size = 8.0),
    legend.text = element_text(size = 7.6),
    plot.subtitle = element_text(size = 7.8),
    axis.text.x = element_text(size = 7.9),
    strip.text = element_text(size = 8.7)
  ) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE))

save_fig_safe(p1, file.path(fig_dir, "fig1_gpu_speedup"), width = 6.4, height = 5.0)

# =============================================================================
# Figure 2: Binary-Tree Depth D vs Linear-Lookahead K Scaling (Batch Size vs Throughput)
# =============================================================================

scale_plot_df <- scale_df %>%
  mutate(
    target_name = ifelse(
      grepl("^logreg", target),
      "Logistic Regression (100k, d=128)",
      "Curved Student-t (100k, d=32)"
    ),
    label_txt = ifelse(family == "Binary-Tree", paste0("D=", param), paste0("K=", param))
  )

lr_tree_peak <- scale_plot_df %>% filter(grepl("^logreg", target), family == "Binary-Tree") %>% slice_max(speedup_vs_serial_surr, n = 1, with_ties = FALSE)
ct_tree_peak <- scale_plot_df %>% filter(!grepl("^logreg", target), family == "Binary-Tree") %>% slice_max(speedup_vs_serial_surr, n = 1, with_ties = FALSE)

p2 <- ggplot(scale_plot_df, aes(x = batch_size, y = speedup_vs_serial_surr, color = family, shape = family)) +
  geom_hline(yintercept = 1.0, linetype = "dashed", color = "#888888", linewidth = 0.45) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.6) +
  geom_text(aes(label = label_txt), vjust = -0.85, size = 2.75, show.legend = FALSE) +
  facet_wrap(~ target_name, ncol = 2) +
  scale_x_continuous(trans = "log2", breaks = c(3, 4, 7, 8, 15, 16, 31, 32, 63, 127)) +
  scale_color_manual(values = c(
    "Binary-Tree"      = unname(numenomics_palette["primary"]),
    "Linear-Lookahead" = unname(numenomics_palette["accent"])
  )) +
  scale_shape_manual(values = c("Binary-Tree" = 16, "Linear-Lookahead" = 17)) +
  expand_limits(y = max(scale_plot_df$speedup_vs_serial_surr) * 1.16) +
  labs(
    title = "Pure Parallel-in-Time Speedup vs. Speculative GPU Batch Width",
    subtitle = sprintf(
      "Speedup vs. Serial Surrogate HMC; Binary-Tree peaks at D=%d (%.2fx) on LogReg and D=%d (%.2fx) on Curved Student-t",
      lr_tree_peak$param, lr_tree_peak$speedup_vs_serial_surr,
      ct_tree_peak$param, ct_tree_peak$speedup_vs_serial_surr
    ),
    x = "Speculative Exact Evaluations per GPU Batch (B, log2 scale)",
    y = "Wall-Clock Speedup vs. Serial Surrogate HMC",
    color = "Speculative Topology",
    shape = "Speculative Topology"
  ) +
  theme_numenomics(base_size = 9.0) +
  theme(
    plot.subtitle = element_text(size = 7.8),
    axis.text.x = element_text(angle = 35, hjust = 1, size = 7.8)
  )

save_fig_safe(p2, file.path(fig_dir, "fig2_tree_vs_linear_depth"), width = 6.5, height = 3.7)

# =============================================================================
# Figure 3: Surrogate-Quality Stress Test, Matched Prefix Survival & Cost Model
# =============================================================================

stress_speed_df <- stress_df %>%
  select(
    q_match_full_window,
    serial_steps_per_s,
    da_steps_per_s,
    linear_K16_steps_per_s,
    pred_linear_K16_sps_from_eta0,
    tree_D5_steps_per_s,
    tree_D6_steps_per_s
  ) %>%
  pivot_longer(cols = -q_match_full_window, names_to = "series", values_to = "y_val") %>%
  mutate(
    y_lo = NA_real_,
    y_hi = NA_real_,
    panel = "A. Throughput & Cost Transfer (Steps/s)",
    series_label = factor(
      series,
      levels = c(
        "tree_D5_steps_per_s",
        "tree_D6_steps_per_s",
        "linear_K16_steps_per_s",
        "pred_linear_K16_sps_from_eta0",
        "serial_steps_per_s",
        "da_steps_per_s"
      ),
      labels = c(
        "Binary-Tree (D=5)",
        "Binary-Tree (D=6)",
        "Linear-Lookahead (K=16)",
        "Thm. 2 Transfer (eta=0)",
        "Serial Surrogate HMC",
        "Delayed-Acceptance HMC"
      )
    )
  )

stress_steps_df <- bind_rows(
  stress_df %>% transmute(
    q_match_full_window,
    y_val = linear_steps_per_batch_post,
    y_lo  = linear_steps_per_batch_post - linear_steps_per_batch_post_sd,
    y_hi  = linear_steps_per_batch_post + linear_steps_per_batch_post_sd,
    series_label = "Linear-Lookahead (K=16)"
  ),
  stress_df %>% transmute(
    q_match_full_window,
    y_val = geom_pred_steps_per_batch,
    y_lo  = NA_real_,
    y_hi  = NA_real_,
    series_label = "Thm. 2 Geom.: (1-q^K)/(1-q)"
  ),
  stress_df %>% transmute(q_match_full_window, y_val = 5.0, y_lo = NA_real_, y_hi = NA_real_, series_label = "Binary-Tree (D=5)"),
  stress_df %>% transmute(q_match_full_window, y_val = 6.0, y_lo = NA_real_, y_hi = NA_real_, series_label = "Binary-Tree (D=6)")
) %>%
  mutate(
    panel = "B. Pooled Steps/Batch (Full Post-Warmup Window)",
    series_label = factor(
      series_label,
      levels = c(
        "Binary-Tree (D=5)",
        "Binary-Tree (D=6)",
        "Linear-Lookahead (K=16)",
        "Thm. 2 Transfer (eta=0)",
        "Thm. 2 Geom.: (1-q^K)/(1-q)",
        "Serial Surrogate HMC",
        "Delayed-Acceptance HMC"
      )
    )
  )

p3_comb <- bind_rows(
  stress_speed_df %>% select(q_match_full_window, y_val, y_lo, y_hi, panel, series_label),
  stress_steps_df %>% select(q_match_full_window, y_val, y_lo, y_hi, panel, series_label)
)

stress_colors <- c(
  "Binary-Tree (D=5)"           = unname(numenomics_palette["primary"]),
  "Binary-Tree (D=6)"           = unname(numenomics_palette["light"]),
  "Linear-Lookahead (K=16)"     = unname(numenomics_palette["teal"]),
  "Thm. 2 Transfer (eta=0)"     = unname(numenomics_palette["accent"]),
  "Thm. 2 Geom.: (1-q^K)/(1-q)" = unname(numenomics_palette["accent"]),
  "Serial Surrogate HMC"        = unname(numenomics_palette["purple"]),
  "Delayed-Acceptance HMC"      = unname(numenomics_palette["gold"])
)

stress_ltypes <- c(
  "Binary-Tree (D=5)"           = "solid",
  "Binary-Tree (D=6)"           = "solid",
  "Linear-Lookahead (K=16)"     = "solid",
  "Thm. 2 Transfer (eta=0)"     = "dashed",
  "Thm. 2 Geom.: (1-q^K)/(1-q)" = "dashed",
  "Serial Surrogate HMC"        = "dotted",
  "Delayed-Acceptance HMC"      = "dotdash"
)

p3 <- ggplot(p3_comb, aes(x = q_match_full_window, y = y_val, color = series_label, linetype = series_label)) +
  geom_line(linewidth = 0.85) +
  geom_errorbar(
    data = filter(p3_comb, !is.na(y_lo)),
    aes(ymin = y_lo, ymax = y_hi),
    width = 0.015,
    linewidth = 0.45,
    show.legend = FALSE
  ) +
  geom_point(
    data = filter(p3_comb, !grepl("^Thm\\. 2", series_label)),
    size = 1.9
  ) +
  facet_wrap(~ panel, scales = "free_y", ncol = 2) +
  scale_x_reverse(labels = percent_format(accuracy = 1)) +
  scale_color_manual(values = stress_colors) +
  scale_linetype_manual(values = stress_ltypes) +
  labs(
    title = "Surrogate Degradation Stress Test: Binary-Tree Resilience vs. Linear Collapse",
    subtitle = sprintf(
      "LogReg (100k, d=128); eta=0 batch-cost transfer conditional on held-out q: %.1f%% med. rel. err. (bars: +/-1 chain SD)",
      res_json$cost_model_validation$heldout_linear_sps_median_rel_err_pct
    ),
    x = "Full-Window Post-Warmup Draft-Exact Match Rate q_full (degrading left to right)",
    y = NULL,
    color = NULL,
    linetype = NULL
  ) +
  theme_numenomics(base_size = 8.8) +
  theme(
    legend.position = "bottom",
    legend.text = element_text(size = 7.4),
    plot.subtitle = element_text(size = 7.8),
    strip.text = element_text(size = 8.4)
  ) +
  guides(color = guide_legend(nrow = 2, byrow = TRUE), linetype = guide_legend(nrow = 2, byrow = TRUE))

save_fig_safe(p3, file.path(fig_dir, "fig3_surrogate_stress_crossover"), width = 6.6, height = 3.8)

# =============================================================================
# Figure 4: Non-Gaussian Recovery on Curved Student-t Target
# =============================================================================

tr <- res_json$trace_export
sel_c <- tr$selected_coord
t_lbl_fig4 <- tr$tree_method_label

dens_df <- bind_rows(
  tibble(method = t_lbl_fig4,                       val = as.numeric(tr$tree_w_sample)),
  tibble(method = "Independent NUTS Reference",     val = as.numeric(tr$nuts_w_sample)),
  tibble(method = "Frozen Laplace Surrogate (Biased)", val = as.numeric(tr$laplace_w_sample))
) %>%
  mutate(
    method = factor(
      method,
      levels = c(t_lbl_fig4, "Independent NUTS Reference", "Frozen Laplace Surrogate (Biased)")
    )
  )

vlines_df <- tibble(
  method = factor(
    c(t_lbl_fig4, "Independent NUTS Reference", "Frozen Laplace Surrogate (Biased)"),
    levels = c(t_lbl_fig4, "Independent NUTS Reference", "Frozen Laplace Surrogate (Biased)")
  ),
  mval = c(tr$selected_tree_mean, tr$selected_nuts_mean, tr$selected_laplace_mean)
)

means_df <- bind_rows(
  tibble(
    method = t_lbl_fig4,
    nuts_mean = as.numeric(tr$nuts_per_dim_means),
    est_mean  = as.numeric(tr$tree_per_dim_means),
    mcse      = as.numeric(tr$tree_per_dim_mcse)
  ),
  tibble(
    method = "Frozen Laplace Surrogate (Biased)",
    nuts_mean = as.numeric(tr$nuts_per_dim_means),
    est_mean  = as.numeric(tr$laplace_per_dim_means),
    mcse      = 0.0
  )
)

fig4_colors <- setNames(
  c(
    unname(numenomics_palette["primary"]),
    unname(numenomics_palette["teal"]),
    unname(numenomics_palette["accent"])
  ),
  c(t_lbl_fig4, "Independent NUTS Reference", "Frozen Laplace Surrogate (Biased)")
)

p4a <- ggplot(dens_df, aes(x = val, color = method, fill = method, linetype = method)) +
  geom_density(alpha = 0.16, linewidth = 0.85) +
  geom_vline(data = vlines_df, aes(xintercept = mval, color = method, linetype = method), linewidth = 0.65, show.legend = FALSE) +
  scale_color_manual(values = fig4_colors) +
  scale_fill_manual(values = fig4_colors) +
  scale_linetype_manual(values = setNames(c("solid", "dashed", "dotted"), names(fig4_colors))) +
  labs(
    title = sprintf("A. Curved Coordinate w[%d] Marginal", sel_c),
    subtitle = sprintf(
      "Means: Lap %.3f, Tree %.3f +/- %.3f, NUTS %.3f +/- %.3f",
      tr$selected_laplace_mean, tr$selected_tree_mean, tr$selected_tree_mcse,
      tr$selected_nuts_mean, tr$selected_nuts_mcse
    ),
    x = sprintf("Posterior Value w[%d]", sel_c),
    y = "Density",
    color = NULL, fill = NULL, linetype = NULL
  ) +
  theme_numenomics(base_size = 8.6) +
  theme(legend.position = "bottom", plot.subtitle = element_text(size = 7.4)) +
  guides(color = guide_legend(nrow = 2), fill = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2))

p4b <- ggplot(means_df, aes(x = nuts_mean, y = est_mean, color = method, shape = method)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "#555555", linewidth = 0.5) +
  geom_point(size = 2.0, alpha = 0.88) +
  scale_color_manual(values = fig4_colors[c(t_lbl_fig4, "Frozen Laplace Surrogate (Biased)")]) +
  scale_shape_manual(values = setNames(c(16, 4), c(t_lbl_fig4, "Frozen Laplace Surrogate (Biased)"))) +
  labs(
    title = "B. All 32 Posterior Means vs. NUTS",
    subtitle = "Full 4-chain means (Tree matches NUTS; Laplace biased on w[1])",
    x = "Independent BlackJAX NUTS Mean",
    y = "Estimated Mean",
    color = NULL, shape = NULL
  ) +
  theme_numenomics(base_size = 8.6) +
  theme(legend.position = "bottom", plot.subtitle = element_text(size = 7.4)) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

render_p4 <- function(device_fn, out_path, width, height) {
  device_fn(out_path, width = width, height = height)
  grid::grid.newpage()
  grid::pushViewport(grid::viewport(layout = grid::grid.layout(1, 2)))
  print(p4a, vp = grid::viewport(layout.pos.row = 1, layout.pos.col = 1))
  print(p4b, vp = grid::viewport(layout.pos.row = 1, layout.pos.col = 2))
  grDevices::dev.off()
}

render_p4(grDevices::cairo_pdf, file.path(fig_dir, "fig4_exactness_trace_ess.pdf"), 6.6, 3.6)
render_p4(grDevices::svg,       file.path(fig_dir, "fig4_exactness_trace_ess.svg"), 6.6, 3.6)

# =============================================================================
# Typst Tables (5 Publication Tables)
# =============================================================================

# Table 1: GPU Batch-Parallelism Roofline across Benchmarks
t1_df <- roof_df %>%
  filter(B %in% c(1, 16, 31, 63, 127)) %>%
  mutate(
    target_order_idx = match(target, target_order),
    lp_str = sprintf("%.3f (%.1fx)", lp_ms, lp_efficiency),
    vg_str = sprintf("%.3f (%.1fx)", vg_ms, vg_efficiency)
  ) %>%
  arrange(target_order_idx, B) %>%
  select(target_label, B, lp_str, vg_str) %>%
  pivot_wider(names_from = B, values_from = c(lp_str, vg_str)) %>%
  transmute(
    Benchmark = target_label,
    `B=1 lp (ms)` = lp_str_1,
    `B=16 lp (eff.)` = lp_str_16,
    `B=31 lp (eff.)` = lp_str_31,
    `B=63 lp (eff.)` = lp_str_63,
    `B=1 vg (ms)` = vg_str_1
  )

write_typst_table_compact(
  t1_df,
  file.path(tab_dir, "table1_roofline.typ"),
  align = c("left", "right", "right", "right", "right", "right")
)

# Table 2: Main Multi-Chain GPU Benchmarks (Explicit Two-Factor Decomposition + Study Convergence Gate)
t2_df <- main_df %>%
  mutate(
    t_idx = match(target, target_order),
    m_idx = match(method, names(method_map))
  ) %>%
  arrange(t_idx, m_idx) %>%
  transmute(
    Benchmark = target_label,
    Method = as.character(method_label),
    `1-Ch (s)` = sprintf("%.3f +/- %.3f", wall_time_s_mean, wall_time_s_sd),
    `4-Ch Warm (s)` = sprintf("%.2f", total_4chain_warm_s),
    `vs. Surr` = sprintf("%.2fx", wall_speedup_vs_surr),
    `vs. HMC` = sprintf("%.2fx", wall_speedup_vs_hmc),
    `vs. NUTS` = sprintf("%.2fx", wall_speedup_vs_nuts),
    `Bulk-ESS/s` = ifelse(converged, sprintf("%.1f", bulk_ess_min_per_s), "unres."),
    `Max R-hat` = ifelse(rhat_max >= 999, "inf", sprintf("%.3f", rhat_max))
  )

write_typst_table_compact(
  t2_df,
  file.path(tab_dir, "table2_main_benchmarks.typ"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.7pt",
  inset_y = "2.5pt"
)

# Table 3: Depth D & Linear K Scaling Study (Same Study Convergence Gate Applied!)
t3_df <- scale_df %>%
  mutate(
    Target = ifelse(grepl("^logreg", target), "LogReg (100k, d=128)", "Curved Student-t (100k, d=32)"),
    Config = ifelse(family == "Binary-Tree", sprintf("Binary-Tree (D=%d)", param), sprintf("Linear (K=%d)", param))
  ) %>%
  transmute(
    Target = Target,
    Configuration = Config,
    `B` = as.character(batch_size),
    `Batch (ms)` = sprintf("%.3f", batch_ms_e2e),
    `Time (s)` = sprintf("%.3f", wall_time_s),
    `Steps/B` = sprintf("%.2f", steps_per_batch),
    `vs. Serial` = sprintf("%.2fx", speedup_vs_serial_surr),
    `Bulk-ESS/s` = ifelse(converged, sprintf("%.1f", bulk_ess_min_per_s), "unres."),
    `Max R-hat` = ifelse(rhat_max >= 999, "inf", sprintf("%.3f", rhat_max))
  )

write_typst_table_compact(
  t3_df,
  file.path(tab_dir, "table3_depth_scaling.typ"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.9pt",
  inset_y = "2.5pt"
)

# Table 4: Surrogate-Quality Stress Test (Batch-Weighted Pooled Survival + Conditional Cost Transfer)
t4_df <- stress_df %>%
  transmute(
    `eta` = sprintf("%.3f", eta),
    `q_full` = sprintf("%.3f", q_match_full_window),
    `DA Acc.` = sprintf("%.3f", da_accept_rate),
    `Pool tau (Ch SD)` = sprintf("%.3f (%.3f)", linear_steps_per_batch_post, linear_steps_per_batch_post_sd),
    `Geom (Err%)` = sprintf("%.3f (%.1f%%)", geom_pred_steps_per_batch, geom_rel_err_pct),
    `Lin K16 (Pred)` = sprintf("%.0f (%.0f)", linear_K16_steps_per_s, pred_linear_K16_sps_from_eta0),
    `Tree D5 (st/s)` = sprintf("%.0f", tree_D5_steps_per_s),
    `Serial (st/s)` = sprintf("%.0f", serial_steps_per_s)
  )

write_typst_table_compact(
  t4_df,
  file.path(tab_dir, "table4_surrogate_stress.typ"),
  align = c("right", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "3.0pt",
  inset_y = "2.7pt"
)

# Table 5: All-Chain Exactness & Float32 Precision Audit (with 1st Diff / 1st Flip and MLP Ref Suppression)
tot_all_steps <- res_json$environment$n_chains * (res_json$environment$n_warmup + res_json$environment$n_samples)
flips_col <- sprintf("Diff Flags / %d", tot_all_steps)
exact_rows <- main_df %>%
  filter(method %in% c(tree_key, lin_key)) %>%
  mutate(
    t_idx = match(target, target_order),
    short_method = ifelse(method == tree_key, sprintf("Tree (D=%d)", D_main), sprintf("Linear (K=%d)", K_main)),
    first_df_str = paste0(
      ifelse(gpu_first_diff_step_min >= 0, as.character(gpu_first_diff_step_min), "none"),
      " / ",
      ifelse(gpu_first_flip_step_min >= 0, as.character(gpu_first_flip_step_min), "none")
    )
  ) %>%
  arrange(t_idx, method) %>%
  transmute(
    Benchmark = target_label,
    Method = short_method,
    FlipsCol = ifelse(gpu_flag_flips_total >= 0, as.character(gpu_flag_flips_total), "n/a"),
    `1st Diff/Flip` = first_df_str,
    `Max |Diff|` = sprintf("%.2e", pmax(gpu_max_diff_vs_serial, 0)),
    `Max R-hat` = ifelse(rhat_max >= 999, "inf", sprintf("%.4f", rhat_max)),
    `Tail-ESS` = sprintf("%.0f", tail_ess_min),
    `Max |z|` = ifelse(is.na(ztest_max_abs_z), "n/a", sprintf("%.2f", ztest_max_abs_z)),
    `Med. SD Err` = ifelse(is.na(median_rel_std_err), "n/a", sprintf("%.3f", median_rel_std_err))
  )
names(exact_rows)[names(exact_rows) == "FlipsCol"] <- flips_col

write_typst_table_compact(
  exact_rows,
  file.path(tab_dir, "table5_exactness_diagnostics.typ"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.5pt",
  inset_y = "2.6pt"
)

cat("Generated 4 figures (SVG+PDF) and 5 Typst tables successfully.\n")
