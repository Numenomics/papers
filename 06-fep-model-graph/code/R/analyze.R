#!/usr/bin/env Rscript
# Statistical analysis, publication figures, and Typst tables for Paper 6:
# FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference.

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

fmt_pm_u <- function(mean_val, sd_val, digits = 4) {
  sprintf(paste0("%.", digits, "f \u00b1 %.", digits, "f"), mean_val, sd_val)
}

write_typst_table_compact <- function(df, out_path, ..., inset_x = "4.5pt", inset_y = "3.2pt") {
  write_typst_table(df, out_path = out_path, ...)
  txt <- readLines(out_path, warn = FALSE)
  txt <- sub("inset: \\(x: 6pt, y: 4.5pt\\)", sprintf("inset: (x: %s, y: %s)", inset_x, inset_y), txt)
  writeLines(txt, out_path)
  invisible(out_path)
}

bench_df  <- read_csv(file.path(paper_root, "results/bench_results.csv"), show_col_types = FALSE)
tierc_df  <- read_csv(file.path(paper_root, "results/tier_c_bidirectional.csv"), show_col_types = FALSE)
fault_df  <- read_csv(file.path(paper_root, "results/fault_localization.csv"), show_col_types = FALSE)
bimod_df  <- read_csv(file.path(paper_root, "results/bimodal_ablation.csv"), show_col_types = FALSE)
inc_df    <- read_csv(file.path(paper_root, "results/incremental_attachment.csv"), show_col_types = FALSE)
summary_json <- fromJSON(file.path(paper_root, "results/bench_summary.json"))

method_levels <- c(
  "FEP Graph (Gen. GLS)",
  "FEP Graph (Diag. GLS)",
  "Spanning-Tree Graph",
  "Independent Bridge Sampling",
  "Independent Tempered SMC"
)

method_colors <- c(
  "FEP Graph (Gen. GLS)"        = unname(numenomics_palette["primary"]),
  "FEP Graph (Diag. GLS)"       = "#4E79A7",
  "Spanning-Tree Graph"         = unname(numenomics_palette["teal"]),
  "Independent Bridge Sampling" = unname(numenomics_palette["accent"]),
  "Independent Tempered SMC"    = unname(numenomics_palette["magenta"])
)

method_shapes <- c(
  "FEP Graph (Gen. GLS)"        = 16,
  "FEP Graph (Diag. GLS)"       = 1,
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
    chi2_df    = mean(chi2_per_df, na.rm = TRUE),
    time_mean  = mean(wall_time_s),
    time_sd    = sd(wall_time_s),
    .groups    = "drop"
  )

# =============================================================================
# Figure 1: Pairwise Log-BF RMSE vs Evaluation Budget (Log-Log)
# =============================================================================

p1 <- ggplot(agg_df, aes(x = evals_mean, y = rmse_mean, color = method, shape = method, linetype = method)) +
  geom_line(linewidth = 0.85) +
  geom_errorbar(
    aes(ymin = pmax(rmse_mean - rmse_sd, 1e-4), ymax = rmse_mean + rmse_sd),
    width = 0.035,
    linewidth = 0.5,
    alpha = 0.8
  ) +
  geom_point(size = 2.7) +
  scale_x_log10(labels = label_number(scale_cut = cut_short_scale())) +
  scale_y_log10(labels = label_number(accuracy = 0.01)) +
  scale_color_manual(values = method_colors, name = NULL) +
  scale_shape_manual(values = method_shapes, name = NULL) +
  scale_linetype_manual(
    values = c(
      "FEP Graph (Gen. GLS)"        = "solid",
      "FEP Graph (Diag. GLS)"       = "dashed",
      "Spanning-Tree Graph"         = "dotdash",
      "Independent Bridge Sampling" = "solid",
      "Independent Tempered SMC"    = "dotted"
    ),
    name = NULL
  ) +
  labs(
    title = "Pairwise Log-Bayes Factor Accuracy Across 16 Models (120 Pairs)",
    subtitle = "Shared 10D Rosenbrock block + nested/non-nested regression; mean \u00b1 SD over 3 seeds",
    x = "Total Log-Density Evaluations (log scale)",
    y = "Pairwise Log-BF RMSE (nats, log scale)"
  ) +
  theme_numenomics(base_size = 9.5) +
  guides(
    color = guide_legend(nrow = 2),
    shape = guide_legend(nrow = 2),
    linetype = guide_legend(nrow = 2)
  )

save_fig_safe(p1, file.path(paper_root, "results/figures/fig1_rmse_vs_budget"), width = 6.3, height = 3.8)

# =============================================================================
# Figure 2: Posterior Model Probability TVD Across Draw Budgets
# =============================================================================

p2 <- ggplot(agg_df, aes(x = factor(n_draws), y = tvd_mean, color = method, shape = method)) +
  geom_errorbar(
    aes(ymin = pmax(tvd_mean - tvd_sd, 3e-4), ymax = pmin(tvd_mean + tvd_sd, 1.0)),
    position = position_dodge(width = 0.65),
    width = 0.18,
    linewidth = 0.55,
    alpha = 0.85
  ) +
  geom_point(position = position_dodge(width = 0.65), size = 2.9) +
  scale_y_log10(
    breaks = c(1e-3, 1e-2, 1e-1, 1),
    labels = c("0.001", "0.01", "0.1", "1.0")
  ) +
  scale_color_manual(values = method_colors, name = NULL) +
  scale_shape_manual(values = method_shapes, name = NULL) +
  labs(
    title = "Posterior Model Probability Error (Total Variation Distance)",
    subtitle = "Generalized GLS FEP graph achieves 11x-58x lower TVD than independent bridge sampling",
    x = "Posterior Draws per Model (N)",
    y = "Posterior Model Probability TVD (log scale)"
  ) +
  theme_numenomics(base_size = 9.5) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

save_fig_safe(p2, file.path(paper_root, "results/figures/fig2_posterior_tvd"), width = 6.3, height = 3.7)

# =============================================================================
# Figure 3: Head-to-Head Fault Localization Accuracy Across 3 Methods
# =============================================================================

loc_df <- fault_df %>%
  filter(magnitude_nats > 0) %>%
  group_by(magnitude_nats) %>%
  summarise(
    `Diagonal-GLS LOEO`            = 100 * mean(diag_top1_localized),
    `Generalized GLS LOEO`         = 100 * mean(gen_top1_localized),
    `Gen. GLS + Bidirectional z_bi` = 100 * mean(bi_top1_localized),
    .groups = "drop"
  ) %>%
  pivot_longer(
    cols = -magnitude_nats,
    names_to = "localizer",
    values_to = "top1_pct"
  ) %>%
  mutate(
    localizer = factor(
      localizer,
      levels = c("Diagonal-GLS LOEO", "Generalized GLS LOEO", "Gen. GLS + Bidirectional z_bi")
    ),
    mag_label = factor(paste0(magnitude_nats, " nats"), levels = c("0.5 nats", "1 nats", "2 nats", "4 nats"))
  )

p3 <- ggplot(loc_df, aes(x = mag_label, y = top1_pct, fill = localizer)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.70, alpha = 0.92) +
  geom_text(
    aes(label = sprintf("%.0f%%", top1_pct)),
    position = position_dodge(width = 0.78),
    vjust = -0.45,
    size = 2.75,
    fontface = "bold"
  ) +
  scale_y_continuous(limits = c(0, 112), breaks = c(0, 25, 50, 75, 100), labels = function(x) paste0(x, "%")) +
  scale_fill_manual(
    values = c(
      "Diagonal-GLS LOEO"             = "#76B7B2",
      "Generalized GLS LOEO"          = "#4E79A7",
      "Gen. GLS + Bidirectional z_bi" = unname(numenomics_palette["primary"])
    ),
    name = NULL
  ) +
  labs(
    title = "Top-1 Injected-Bias Fault Localization on 29-Edge Graph",
    subtitle = "Controlled single-edge bias injection: 100% recall (0% FPR); Gen.+Bi reaches 100% (>=1 nat)",
    x = "Injected Single-Edge Bias Magnitude",
    y = "Top-1 Exact Edge Localization Accuracy"
  ) +
  theme_numenomics(base_size = 9.5) +
  guides(fill = guide_legend(nrow = 1))

save_fig_safe(p3, file.path(paper_root, "results/figures/fig3_blame_localization"), width = 6.3, height = 3.7)

# =============================================================================
# Figure 4: Bidirectional vs. Unidirectional Tier C SMC (Matched Compute)
# =============================================================================

tc_hard <- tierc_df %>%
  filter(regime == "hard_shifted") %>%
  select(seed, uni_abs_err, bi_abs_err) %>%
  pivot_longer(
    cols = c(uni_abs_err, bi_abs_err),
    names_to = "bridge_type",
    values_to = "abs_err"
  ) %>%
  mutate(
    bridge_type = recode(
      bridge_type,
      uni_abs_err = "Unidirectional Tier C SMC (100% fwd)",
      bi_abs_err  = "Bidirectional Tier C SMC (50/50 split)"
    )
  )

p4 <- ggplot(tc_hard, aes(x = bridge_type, y = abs_err, fill = bridge_type, color = bridge_type)) +
  geom_boxplot(alpha = 0.35, outlier.shape = NA, width = 0.45) +
  geom_jitter(width = 0.08, size = 2.4, alpha = 0.9) +
  scale_fill_manual(
    values = c(
      "Unidirectional Tier C SMC (100% fwd)" = unname(numenomics_palette["accent"]),
      "Bidirectional Tier C SMC (50/50 split)" = unname(numenomics_palette["primary"])
    ),
    guide = "none"
  ) +
  scale_color_manual(
    values = c(
      "Unidirectional Tier C SMC (100% fwd)" = unname(numenomics_palette["accent"]),
      "Bidirectional Tier C SMC (50/50 split)" = unname(numenomics_palette["primary"])
    ),
    guide = "none"
  ) +
  labs(
    title = "Matched-Budget Tier C SMC Error on Hard Edge (M15 -> M16)",
    subtitle = "50,176 evals each (6 seeds): 50/50 split cuts RMSE 45% (6.37 -> 3.51) & flags z_bi = 8.5",
    x = NULL,
    y = "Absolute Log-BF Error (nats)"
  ) +
  theme_numenomics(base_size = 9.5)

save_fig_safe(p4, file.path(paper_root, "results/figures/fig4_bidirectional_tier_c"), width = 6.2, height = 3.5)

# =============================================================================
# Typst Table 1: Multi-Model Benchmark Summary (5 Methods Head-to-Head)
# =============================================================================

tab1_df <- agg_df %>%
  arrange(n_draws, method) %>%
  transmute(
    Budget   = as.character(n_draws),
    Method   = as.character(method),
    Evals    = comma(round(evals_mean)),
    RMSE     = fmt_pm_u(rmse_mean, rmse_sd, digits = 4),
    TVD      = sprintf("%.4f", tvd_mean),
    Chi2DF   = ifelse(is.nan(chi2_df), "--", sprintf("%.2f", chi2_df)),
    Time_s   = sprintf("%.2f", time_mean)
  )

write_typst_table_compact(
  tab1_df,
  out_path = file.path(paper_root, "results/tables/tab1_benchmark.typ"),
  col_names = c("Draws (N)", "Method", "Total Evals", "Pairwise BF RMSE", "Posterior TVD", "\u03c7\u00b2/df", "Time (s)"),
  align = c("right", "left", "right", "right", "right", "right", "right")
)

# =============================================================================
# Typst Table 2: Fault Localization Stress Test (3 Localizers Head-to-Head)
# =============================================================================

tab2_df <- fault_df %>%
  group_by(magnitude_nats) %>%
  summarise(
    max_hol_med = median(max_holonomy_z),
    alarm_2c    = 100 * mean(alarm_holonomy),
    alarm_st    = 100 * mean(spanning_tree_alarm),
    diag_t1     = ifelse(first(magnitude_nats) == 0, NA_real_, 100 * mean(diag_top1_localized)),
    gen_t1      = ifelse(first(magnitude_nats) == 0, NA_real_, 100 * mean(gen_top1_localized)),
    bi_t1       = ifelse(first(magnitude_nats) == 0, NA_real_, 100 * mean(bi_top1_localized)),
    bi_t2       = ifelse(first(magnitude_nats) == 0, NA_real_, 100 * mean(bi_top2_localized)),
    .groups     = "drop"
  ) %>%
  transmute(
    Bias    = sprintf("%.1f", magnitude_nats),
    MaxHol  = sprintf("%.2f", max_hol_med),
    Alarm2C = sprintf("%.1f%%", alarm_2c),
    AlarmST = sprintf("%.1f%%", alarm_st),
    DiagT1  = ifelse(is.na(diag_t1), "--", sprintf("%.1f%%", diag_t1)),
    GenT1   = ifelse(is.na(gen_t1), "--", sprintf("%.1f%%", gen_t1)),
    BiT1    = ifelse(is.na(bi_t1), "--", sprintf("%.1f%%", bi_t1)),
    BiT2    = ifelse(is.na(bi_t2), "--", sprintf("%.1f%%", bi_t2))
  )

write_typst_table_compact(
  tab2_df,
  out_path = file.path(paper_root, "results/tables/tab2_fault_localization.typ"),
  col_names = c("Bias (nats)", "Med. Max Hol.", "2-Conn. Alarm", "Tree Alarm", "Diag. Top-1", "Gen. GLS Top-1", "Gen.+Bi Top-1", "Gen.+Bi Top-2"),
  align = c("right", "right", "right", "right", "right", "right", "right", "right")
)

# =============================================================================
# Typst Table 3: Bidirectional vs. Unidirectional Tier C SMC (Matched Compute)
# =============================================================================

tab3_df <- tierc_df %>%
  group_by(regime, edge) %>%
  summarise(
    evals      = first(bi_evals),
    uni_rmse   = sqrt(mean(uni_abs_err^2)),
    bi_rmse    = sqrt(mean(bi_abs_err^2)),
    bi_z_med   = median(bi_discrepancy_z),
    alarm_rate = 100 * mean(bi_discrepancy_z > 3.0),
    .groups    = "drop"
  ) %>%
  transmute(
    Regime    = recode(regime, hard_shifted = "Hard Prior Shift", clean_overlap = "Clean Overlap (Null)"),
    Edge      = gsub("->", "\u2192", edge, fixed = TRUE),
    Evals     = comma(evals),
    UniRMSE   = sprintf("%.4f", uni_rmse),
    BiRMSE    = sprintf("%.4f", bi_rmse),
    MedZbi    = sprintf("%.2f", bi_z_med),
    AlarmRate = sprintf("%.1f%%", alarm_rate)
  )

write_typst_table_compact(
  tab3_df,
  out_path = file.path(paper_root, "results/tables/tab3_tier_c_bidirectional.typ"),
  col_names = c("Regime", "Edge", "Matched Evals", "Uni. SMC RMSE", "Bi. SMC RMSE", "Med. Bi-z", "Alarm (>3)"),
  align = c("left", "left", "right", "right", "right", "right", "right")
)

# =============================================================================
# Figure 5: Bimodal Private-Parameter Edge Ablation (Overlap & RMSE)
# =============================================================================

bimod_agg <- bimod_df %>%
  group_by(separation, mode_distance_sigma) %>%
  summarise(
    uni_rmse = sqrt(mean(unimodal_abs_err^2)),
    mix_rmse = sqrt(mean(mixture_abs_err^2)),
    uni_ov   = mean(unimodal_overlap),
    mix_ov   = mean(mixture_overlap),
    .groups  = "drop"
  ) %>%
  mutate(sep_label = factor(
    sprintf("%.1f (%.0f\u03c3)", separation, mode_distance_sigma),
    levels = sprintf("%.1f (%.0f\u03c3)", sort(unique(separation)), sort(unique(mode_distance_sigma)))
  ))

bimod_plot_df <- bind_rows(
  bimod_agg %>%
    transmute(sep_label, metric = "BAR Overlap I_ij (higher is better)",
              `Unimodal Student-t` = uni_ov, `ConditionalMixStudentT (C=2)` = mix_ov),
  bimod_agg %>%
    transmute(sep_label, metric = "Log-BF RMSE in nats (lower is better)",
              `Unimodal Student-t` = uni_rmse, `ConditionalMixStudentT (C=2)` = mix_rmse)
) %>%
  pivot_longer(
    cols = c(`Unimodal Student-t`, `ConditionalMixStudentT (C=2)`),
    names_to = "pseudo_prior",
    values_to = "value"
  ) %>%
  mutate(
    pseudo_prior = factor(pseudo_prior, levels = c("Unimodal Student-t", "ConditionalMixStudentT (C=2)")),
    metric = factor(metric, levels = c("BAR Overlap I_ij (higher is better)", "Log-BF RMSE in nats (lower is better)"))
  )

p5 <- ggplot(bimod_plot_df, aes(x = sep_label, y = value, fill = pseudo_prior)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.62, alpha = 0.92) +
  geom_text(
    aes(label = sprintf("%.3f", value)),
    position = position_dodge(width = 0.72),
    vjust = -0.4,
    size = 2.6,
    fontface = "bold"
  ) +
  facet_wrap(~metric, scales = "free_y", ncol = 2) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.16))) +
  scale_fill_manual(
    values = c(
      "Unimodal Student-t"           = unname(numenomics_palette["accent"]),
      "ConditionalMixStudentT (C=2)" = unname(numenomics_palette["primary"])
    ),
    name = NULL
  ) +
  labs(
    title = "Bimodal Private-Parameter Edge Ablation (8 Seeds per Regime, N = 512)",
    subtitle = "C=2 conditional Student-t mixture boosts BAR overlap up to 3.66x and cuts RMSE 3.3x-4.5x",
    x = "Mode Half-Separation s (Euclidean Distance)",
    y = NULL
  ) +
  theme_numenomics(base_size = 9.2) +
  guides(fill = guide_legend(nrow = 1))

save_fig_safe(p5, file.path(paper_root, "results/figures/fig5_bimodal_ablation"), width = 6.5, height = 3.5)

# =============================================================================
# Typst Table 4: Bimodal Private-Parameter Edge Ablation
# =============================================================================

tab4_df <- bimod_agg %>%
  transmute(
    Sep      = sprintf("s = %.1f (%.1f\u03c3)", separation, mode_distance_sigma),
    UniOv    = sprintf("%.3f", uni_ov),
    MixOv    = sprintf("%.3f", mix_ov),
    OvGain   = sprintf("%.2fx", mix_ov / pmax(uni_ov, 1e-12)),
    UniRMSE  = sprintf("%.4f", uni_rmse),
    MixRMSE  = sprintf("%.4f", mix_rmse),
    RmseGain = sprintf("%.2fx", uni_rmse / pmax(mix_rmse, 1e-12))
  )

write_typst_table_compact(
  tab4_df,
  out_path = file.path(paper_root, "results/tables/tab4_bimodal_ablation.typ"),
  col_names = c("Mode Separation", "Uni. Overlap", "Mix. Overlap", "Overlap Gain", "Uni. RMSE", "Mix. RMSE", "RMSE Reduction"),
  align = c("left", "right", "right", "right", "right", "right", "right")
)

# =============================================================================
# Figure 6: Incremental Online Model Attachment (M = 12 -> 16 Hot-Reload)
# =============================================================================

inc_levels <- c("Incremental Hot-Reload", "Full Graph Rebuild", "Independent Bridge Sampling")
inc_colors <- c(
  "Incremental Hot-Reload"      = unname(numenomics_palette["primary"]),
  "Full Graph Rebuild"          = unname(numenomics_palette["teal"]),
  "Independent Bridge Sampling" = unname(numenomics_palette["accent"])
)

inc_agg <- inc_df %>%
  mutate(method = factor(method, levels = inc_levels)) %>%
  group_by(m_models, method, method_key) %>%
  summarise(
    step_evals = mean(step_evals),
    cum_evals  = mean(cum_evals),
    rmse_mean  = mean(pairwise_bf_rmse),
    rmse_sd    = sd(pairwise_bf_rmse),
    tvd_mean   = mean(posterior_tvd),
    time_mean  = mean(step_wall_time_s),
    .groups    = "drop"
  )

inc_plot_df <- bind_rows(
  inc_agg %>%
    filter(method_key != "indep_bridge_inc") %>%
    transmute(m_models, method, panel = "Cumulative Log-Density Evals (k)", value = cum_evals / 1000.0),
  inc_agg %>%
    transmute(m_models, method, panel = "Pairwise Log-BF RMSE (nats)", value = rmse_mean)
) %>%
  mutate(
    panel = factor(panel, levels = c("Cumulative Log-Density Evals (k)", "Pairwise Log-BF RMSE (nats)"))
  )

p6 <- ggplot(inc_plot_df, aes(x = m_models, y = value, color = method, shape = method)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.7) +
  facet_wrap(~panel, scales = "free_y", ncol = 2) +
  scale_x_continuous(breaks = 13:16) +
  scale_color_manual(values = inc_colors, name = NULL) +
  scale_shape_manual(values = c(16, 17, 15), name = NULL) +
  labs(
    title = "Incremental Online Model Attachment (M = 12 -> 16 Hot-Reload, N = 512)",
    subtitle = "Attaching k = 3 neighbors cuts cumulative evals 8.9x vs. full rebuild (31 vs. 25 final edges)",
    x = "Total Models in Graph (M)",
    y = NULL
  ) +
  theme_numenomics(base_size = 9.2) +
  guides(color = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

save_fig_safe(p6, file.path(paper_root, "results/figures/fig6_incremental_attachment"), width = 6.5, height = 3.5)

# =============================================================================
# Typst Table 5: Incremental Online Model Attachment (M = 12 -> 16)
# =============================================================================

tab5_df <- inc_agg %>%
  arrange(m_models, method) %>%
  transmute(
    Step      = paste0("M = ", m_models),
    Method    = as.character(method),
    StepEvals = comma(round(step_evals)),
    CumEvals  = comma(round(cum_evals)),
    RMSE      = fmt_pm_u(rmse_mean, rmse_sd, digits = 4),
    TVD       = sprintf("%.4f", tvd_mean),
    Time_s    = sprintf("%.2f", time_mean)
  )

write_typst_table_compact(
  tab5_df,
  out_path = file.path(paper_root, "results/tables/tab5_incremental_attachment.typ"),
  col_names = c("Graph Size", "Method", "Step Evals", "Cum. Evals", "Pairwise BF RMSE", "Posterior TVD", "Step Time (s)"),
  align = c("right", "left", "right", "right", "right", "right", "right")
)

# =============================================================================
# Typst Table 6: SOTA Reference-Point (BlackJAX Adaptive SMC) + posteriordb
# =============================================================================

sota_json_path <- file.path(paper_root, "results/sota_posteriordb.json")
if (file.exists(sota_json_path)) {
  sota_json <- fromJSON(sota_json_path)
  sota_df <- as_tibble(sota_json$summaries)

  tab6_df <- sota_df %>%
    transmute(
      Method   = as.character(method),
      Evals    = comma(round(total_evals_mean)),
      RepSD    = sprintf("%.4f", rms_rep_sd),
      VsSMC    = ifelse(method_key == "blackjax_adaptive_smc", "ref.", sprintf("%.4f", rmse_vs_smc_mean)),
      Chi2DF   = ifelse(is.na(chi2_per_df_mean), "--", sprintf("%.2f", chi2_per_df_mean)),
      MaxHol   = ifelse(is.na(max_holonomy_mean), "--", sprintf("%.2f", max_holonomy_mean)),
      Time_s   = sprintf("%.2f", total_wall_s_mean)
    )

  write_typst_table_compact(
    tab6_df,
    out_path = file.path(paper_root, "results/tables/tab6_sota_posteriordb.typ"),
    col_names = c("Method", "Total Evals", "Rep. SD (nats)", "vs. SMC (nats)", "\u03c7\u00b2/df", "Max Hol.", "Time (s)"),
    align = c("left", "right", "right", "right", "right", "right", "right")
  )
  cat("Generated 6 figures (PDF+SVG) and 6 Typst tables cleanly.\n")
} else {
  cat("Generated 6 figures (PDF+SVG) and 5 Typst tables cleanly.\n")
}
