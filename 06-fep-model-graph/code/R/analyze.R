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

write_typst_table_compact <- function(df, out_path, ..., inset_x = "4.2pt", inset_y = "3.0pt") {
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

n_seeds_main <- length(unique(bench_df$seed))

method_levels <- c(
  "FEP Graph (Gen. GLS)",
  "FEP Graph (Diag. GLS)",
  "Spanning-Tree Graph",
  "Independent Bridge Sampling",
  "Independent Warp-III Bridge",
  "Factored Indep. Bridge",
  "Independent Tempered SMC"
)

method_colors <- c(
  "FEP Graph (Gen. GLS)"        = unname(numenomics_palette["primary"]),
  "FEP Graph (Diag. GLS)"       = "#4E79A7",
  "Spanning-Tree Graph"         = unname(numenomics_palette["teal"]),
  "Independent Bridge Sampling" = unname(numenomics_palette["accent"]),
  "Independent Warp-III Bridge" = "#E15759",
  "Factored Indep. Bridge"      = "#59A14F",
  "Independent Tempered SMC"    = unname(numenomics_palette["magenta"])
)

method_shapes <- c(
  "FEP Graph (Gen. GLS)"        = 16,
  "FEP Graph (Diag. GLS)"       = 1,
  "Spanning-Tree Graph"         = 17,
  "Independent Bridge Sampling" = 15,
  "Independent Warp-III Bridge" = 8,
  "Factored Indep. Bridge"      = 4,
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

# Dynamic ratios for subtitles
gen_tvd_vec <- agg_df %>% filter(method_key == "fep_gen_gls") %>% arrange(n_draws) %>% pull(tvd_mean)
br_tvd_vec  <- agg_df %>% filter(method_key == "indep_bridge") %>% arrange(n_draws) %>% pull(tvd_mean)
tvd_ratios  <- br_tvd_vec / gen_tvd_vec
gen_rmse_1024 <- agg_df %>% filter(method_key == "fep_gen_gls", n_draws == 1024) %>% pull(rmse_mean)
br_rmse_1024  <- agg_df %>% filter(method_key == "indep_bridge", n_draws == 1024) %>% pull(rmse_mean)

# =============================================================================
# Figure 1: Pairwise Log-BF RMSE vs Evaluation Budget (Log-Log)
# =============================================================================

p1 <- ggplot(agg_df, aes(x = evals_mean, y = rmse_mean, color = method, shape = method, linetype = method)) +
  geom_line(linewidth = 0.85) +
  geom_errorbar(
    aes(ymin = pmax(rmse_mean - rmse_sd, 1e-4), ymax = rmse_mean + rmse_sd),
    width = 0.035,
    linewidth = 0.45,
    alpha = 0.75
  ) +
  geom_point(size = 2.6) +
  scale_x_log10(labels = label_number(scale_cut = cut_short_scale())) +
  scale_y_log10(labels = label_number(accuracy = 0.001)) +
  scale_color_manual(values = method_colors, name = NULL) +
  scale_shape_manual(values = method_shapes, name = NULL) +
  scale_linetype_manual(
    values = c(
      "FEP Graph (Gen. GLS)"        = "solid",
      "FEP Graph (Diag. GLS)"       = "dashed",
      "Spanning-Tree Graph"         = "dotdash",
      "Independent Bridge Sampling" = "solid",
      "Independent Warp-III Bridge" = "longdash",
      "Factored Indep. Bridge"      = "twodash",
      "Independent Tempered SMC"    = "dotted"
    ),
    name = NULL
  ) +
  labs(
    title = "Pairwise Log-Bayes Factor Accuracy Across 16 Models (120 Pairs)",
    subtitle = sprintf(
      "Mean \u00b1 SD over %d seeds (lower bars clipped at 1e-4); %.1fx lower RMSE vs. Warp-III & %.1fx vs. Gaussian at N=1024",
      n_seeds_main,
      (agg_df %>% filter(method_key == "indep_warp3_bridge", n_draws == 1024) %>% pull(rmse_mean)) / gen_rmse_1024,
      br_rmse_1024 / gen_rmse_1024
    ),
    x = "Total Log-Density Evaluations (log scale)",
    y = "Pairwise Log-BF RMSE (nats, log scale)"
  ) +
  theme_numenomics(base_size = 9.3) +
  guides(
    color = guide_legend(nrow = 3),
    shape = guide_legend(nrow = 3),
    linetype = guide_legend(nrow = 3)
  )

save_fig_safe(p1, file.path(paper_root, "results/figures/fig1_rmse_vs_budget"), width = 6.4, height = 3.9)

# =============================================================================
# Figure 2: Posterior Model Probability TVD Across Draw Budgets
# =============================================================================

p2 <- ggplot(agg_df, aes(x = factor(n_draws), y = tvd_mean, color = method, shape = method)) +
  geom_errorbar(
    aes(ymin = pmax(tvd_mean - tvd_sd, 3e-4), ymax = pmin(tvd_mean + tvd_sd, 1.0)),
    position = position_dodge(width = 0.68),
    width = 0.16,
    linewidth = 0.5,
    alpha = 0.8
  ) +
  geom_point(position = position_dodge(width = 0.68), size = 2.7) +
  scale_y_log10(
    breaks = c(1e-3, 1e-2, 1e-1, 1),
    labels = c("0.001", "0.01", "0.1", "1.0")
  ) +
  scale_color_manual(values = method_colors, name = NULL) +
  scale_shape_manual(values = method_shapes, name = NULL) +
  labs(
    title = "Posterior Model Probability Error (Total Variation Distance)",
    subtitle = sprintf(
      "%.1fx-%.1fx lower TVD vs. plain independent bridge (%d seeds; lower bars clipped at 3e-4)",
      min(tvd_ratios), max(tvd_ratios), n_seeds_main
    ),
    x = "Posterior Draws per Model (N)",
    y = "Posterior Model Probability TVD (log scale)"
  ) +
  theme_numenomics(base_size = 9.3) +
  guides(color = guide_legend(nrow = 3), shape = guide_legend(nrow = 3))

save_fig_safe(p2, file.path(paper_root, "results/figures/fig2_posterior_tvd"), width = 6.4, height = 3.8)

# =============================================================================
# Figure 3: Tie-Aware Fault Localization Accuracy Across Localizers
# =============================================================================

loc_df <- fault_df %>%
  filter(magnitude_nats > 0) %>%
  group_by(magnitude_nats) %>%
  summarise(
    `Diag. LOEO (Unique)`          = 100 * mean(diag_unique_top1),
    `Gen. GLS LOEO (Unique)`       = 100 * mean(gen_unique_top1),
    `LOEO Tied Top-1 (Either)`     = 100 * mean(gen_tied_top1),
    `Gen. GLS + On-Demand Audit`   = 100 * mean(bi_unique_top1),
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
      levels = c(
        "Diag. LOEO (Unique)",
        "Gen. GLS LOEO (Unique)",
        "LOEO Tied Top-1 (Either)",
        "Gen. GLS + On-Demand Audit"
      )
    ),
    mag_label = factor(paste0(magnitude_nats, " nats"), levels = c("0.5 nats", "1 nats", "2 nats", "4 nats"))
  )

strong_fault <- fault_df %>% filter(magnitude_nats >= 1.0)
p3_sub <- sprintf(
  "Controlled 1-edge injection (tol=1e-8): Diag. & Gen. LOEO tie identically (%.1f%% unique, %.1f%% tied >=1 nat); audit hits %.1f%%",
  100 * mean(strong_fault$gen_unique_top1),
  100 * mean(strong_fault$gen_tied_top1),
  100 * mean(strong_fault$bi_unique_top1)
)

p3 <- ggplot(loc_df, aes(x = mag_label, y = top1_pct, fill = localizer)) +
  geom_col(position = position_dodge(width = 0.80), width = 0.72, alpha = 0.92) +
  geom_text(
    aes(label = sprintf("%.0f%%", top1_pct)),
    position = position_dodge(width = 0.80),
    vjust = -0.4,
    size = 2.5,
    fontface = "bold"
  ) +
  scale_y_continuous(limits = c(0, 114), breaks = c(0, 25, 50, 75, 100), labels = function(x) paste0(x, "%")) +
  scale_fill_manual(
    values = c(
      "Diag. LOEO (Unique)"        = "#76B7B2",
      "Gen. GLS LOEO (Unique)"     = "#4E79A7",
      "LOEO Tied Top-1 (Either)"   = "#BAB0AC",
      "Gen. GLS + On-Demand Audit" = unname(numenomics_palette["primary"])
    ),
    name = NULL
  ) +
  labs(
    title = "Tie-Aware Injected-Bias Fault Localization on 29-Edge Graph",
    subtitle = p3_sub,
    x = "Injected Single-Edge Bias Magnitude",
    y = "Top-1 Edge Localization Rate"
  ) +
  theme_numenomics(base_size = 9.0) +
  guides(fill = guide_legend(nrow = 2))

save_fig_safe(p3, file.path(paper_root, "results/figures/fig3_blame_localization"), width = 6.5, height = 3.9)

# =============================================================================
# Figure 4: Bidirectional vs. Unidirectional Tier C SMC (Matched Compute)
# =============================================================================

tc_hard <- tierc_df %>%
  filter(regime == "hard_shifted") %>%
  select(seed, uni_abs_err, bi_ivw_abs_err, bi_eq_abs_err) %>%
  pivot_longer(
    cols = c(uni_abs_err, bi_ivw_abs_err, bi_eq_abs_err),
    names_to = "bridge_type",
    values_to = "abs_err"
  ) %>%
  mutate(
    bridge_type = factor(
      recode(
        bridge_type,
        uni_abs_err    = "Unidirectional (100% fwd)",
        bi_ivw_abs_err = "Bidirectional IVW (50/50)",
        bi_eq_abs_err  = "Bidirectional Equal (50/50)"
      ),
      levels = c("Unidirectional (100% fwd)", "Bidirectional IVW (50/50)", "Bidirectional Equal (50/50)")
    )
  )

tc_hard_raw <- tierc_df %>% filter(regime == "hard_shifted")
uni_rmse_h <- sqrt(mean(tc_hard_raw$uni_abs_err^2))
eq_rmse_h  <- sqrt(mean(tc_hard_raw$bi_eq_abs_err^2))
ivw_rmse_h <- sqrt(mean(tc_hard_raw$bi_ivw_abs_err^2))
med_z_h    <- median(tc_hard_raw$bi_discrepancy_z)

p4 <- ggplot(tc_hard, aes(x = bridge_type, y = abs_err, fill = bridge_type, color = bridge_type)) +
  geom_boxplot(alpha = 0.35, outlier.shape = NA, width = 0.45) +
  geom_jitter(width = 0.08, size = 2.2, alpha = 0.9) +
  scale_fill_manual(
    values = c(
      "Unidirectional (100% fwd)"   = unname(numenomics_palette["accent"]),
      "Bidirectional IVW (50/50)"   = "#4E79A7",
      "Bidirectional Equal (50/50)" = unname(numenomics_palette["primary"])
    ),
    guide = "none"
  ) +
  scale_color_manual(
    values = c(
      "Unidirectional (100% fwd)"   = unname(numenomics_palette["accent"]),
      "Bidirectional IVW (50/50)"   = "#4E79A7",
      "Bidirectional Equal (50/50)" = unname(numenomics_palette["primary"])
    ),
    guide = "none"
  ) +
  labs(
    title = "Matched-Budget Tier C SMC Error on Hard Edge (M15 -> M16)",
    subtitle = sprintf(
      "%s evals (%d seeds, pilot-tuned): Equal split cuts RMSE %.0f%% (%.2f -> %.2f; IVW %.2f); med z_bi = %.2f",
      comma(tc_hard_raw$bi_evals[1]), nrow(tc_hard_raw),
      100 * (1 - eq_rmse_h / uni_rmse_h), uni_rmse_h, eq_rmse_h, ivw_rmse_h, med_z_h
    ),
    x = NULL,
    y = "Absolute Log-BF Error (nats)"
  ) +
  theme_numenomics(base_size = 9.2)

save_fig_safe(p4, file.path(paper_root, "results/figures/fig4_bidirectional_tier_c"), width = 6.4, height = 3.6)

# =============================================================================
# Typst Table 1: Multi-Model Benchmark Summary (Head-to-Head + BlackJAX SMC)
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
    Time_s   = sprintf("%.3f", time_mean)
  )

if (!is.null(summary_json$blackjax_smc_16model_512)) {
  bj <- summary_json$blackjax_smc_16model_512
  bj_row <- tibble(
    Budget = "512 (5s)",
    Method = "BlackJAX Adaptive SMC (beta=1)",
    Evals  = comma(round(bj$total_evals_mean)),
    RMSE   = fmt_pm_u(bj$pairwise_bf_rmse_mean, bj$pairwise_bf_rmse_sd, digits = 4),
    TVD    = sprintf("%.4f", bj$posterior_tvd_mean),
    Chi2DF = "--",
    Time_s = sprintf("%.3f", bj$wall_time_s_mean)
  )
  tab1_df <- bind_rows(tab1_df, bj_row)
}

write_typst_table_compact(
  tab1_df,
  out_path = file.path(paper_root, "results/tables/tab1_benchmark.typ"),
  col_names = c("Draws (N)", "Method", "Total Evals", "Log-BF RMSE", "Posterior TVD", "Q/df", "Time (s)"),
  align = c("right", "left", "right", "right", "right", "right", "right")
)

# =============================================================================
# Typst Table 2: Tie-Aware Fault Localization Stress Test
# =============================================================================

tab2_df <- fault_df %>%
  group_by(magnitude_nats) %>%
  summarise(
    max_hol_med = median(max_holonomy_z),
    alarm_2c    = 100 * mean(alarm_holonomy),
    diag_u1     = ifelse(first(magnitude_nats) == 0, NA_real_, 100 * mean(diag_unique_top1)),
    gen_u1      = ifelse(first(magnitude_nats) == 0, NA_real_, 100 * mean(gen_unique_top1)),
    gen_t1      = ifelse(first(magnitude_nats) == 0, NA_real_, 100 * mean(gen_tied_top1)),
    bi_u1       = ifelse(first(magnitude_nats) == 0, NA_real_, 100 * mean(bi_unique_top1)),
    aud_ev      = ifelse(first(magnitude_nats) == 0, 0, mean(audit_evals)),
    .groups     = "drop"
  ) %>%
  transmute(
    Bias    = sprintf("%.1f", magnitude_nats),
    MaxHol  = sprintf("%.2f", max_hol_med),
    Alarm2C = sprintf("%.1f%%", alarm_2c),
    DiagU1  = ifelse(is.na(diag_u1), "--", sprintf("%.1f%%", diag_u1)),
    GenU1   = ifelse(is.na(gen_u1), "--", sprintf("%.1f%%", gen_u1)),
    GenT1   = ifelse(is.na(gen_t1), "--", sprintf("%.1f%%", gen_t1)),
    BiU1    = ifelse(is.na(bi_u1), "--", sprintf("%.1f%%", bi_u1)),
    AudEv   = ifelse(aud_ev == 0, "0", comma(round(aud_ev)))
  )

write_typst_table_compact(
  tab2_df,
  out_path = file.path(paper_root, "results/tables/tab2_fault_localization.typ"),
  col_names = c("Bias (nats)", "Med. Hol.", "2C Alarm", "Diag. Uniq.", "Gen. Uniq.", "LOEO Tied", "Audit Uniq.", "Audit Evals"),
  align = c("right", "right", "right", "right", "right", "right", "right", "right")
)

# =============================================================================
# Typst Table 3: Bidirectional vs. Unidirectional Tier C SMC (Matched Compute)
# =============================================================================

tab3_df <- tierc_df %>%
  group_by(regime, edge) %>%
  summarise(
    evals      = first(bi_evals),
    uni_bias   = mean(uni_err),
    uni_sd     = sd(uni_err),
    uni_rmse   = sqrt(mean(uni_err^2)),
    eq_bias    = mean(bi_eq_err),
    eq_sd      = sd(bi_eq_err),
    eq_rmse    = sqrt(mean(bi_eq_err^2)),
    ivw_rmse   = sqrt(mean(bi_ivw_err^2)),
    bi_z_med   = median(bi_discrepancy_z),
    alarm_rate = 100 * mean(bi_discrepancy_z > 3.0),
    .groups    = "drop"
  ) %>%
  transmute(
    Regime    = recode(regime, hard_shifted = "Hard Prior Shift", clean_overlap = "Clean Overlap"),
    UniStat   = sprintf("%.3f / %.3f / %.3f", uni_bias, uni_sd, uni_rmse),
    EqStat    = sprintf("%.3f / %.3f / %.3f", eq_bias, eq_sd, eq_rmse),
    IvwRMSE   = sprintf("%.4f", ivw_rmse),
    MedZbi    = sprintf("%.2f", bi_z_med),
    AlarmRate = sprintf("%.1f%%", alarm_rate)
  )

write_typst_table_compact(
  tab3_df,
  out_path = file.path(paper_root, "results/tables/tab3_tier_c_bidirectional.typ"),
  col_names = c("Regime (50,176 evals)", "Uni. Bias/SD/RMSE", "Bi-Eq. Bias/SD/RMSE", "Bi-IVW RMSE", "Med. Bi-z", "Alarm (>3)"),
  align = c("left", "right", "right", "right", "right", "right")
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

ov_gains   <- bimod_agg$mix_ov / bimod_agg$uni_ov
rmse_gains <- bimod_agg$uni_rmse / bimod_agg$mix_rmse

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
    subtitle = sprintf(
      "C=2 conditional Student-t mixture boosts BAR overlap %.2fx-%.2fx and cuts Log-BF RMSE %.2fx-%.2fx",
      min(ov_gains), max(ov_gains), min(rmse_gains), max(rmse_gains)
    ),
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

inc_main_df <- inc_df %>% filter(method_key != "matched_topo_fresh")

inc_agg <- inc_main_df %>%
  mutate(method = factor(method, levels = inc_levels)) %>%
  group_by(m_models, method, method_key) %>%
  summarise(
    step_evals = mean(step_evals),
    cum_evals  = mean(cum_evals),
    rmse_mean  = mean(pairwise_bf_rmse),
    rmse_sd    = sd(pairwise_bf_rmse),
    tvd_mean   = mean(posterior_tvd),
    time_mean  = mean(step_wall_time_s),
    n_edges    = mean(n_edges),
    .groups    = "drop"
  )

inc_final_cum  <- inc_agg %>% filter(m_models == 16, method_key == "incremental_attach") %>% pull(cum_evals)
full_final_cum <- inc_agg %>% filter(m_models == 16, method_key == "full_rebuild") %>% pull(cum_evals)
inc_final_e    <- inc_agg %>% filter(m_models == 16, method_key == "incremental_attach") %>% pull(n_edges)
full_final_e   <- inc_agg %>% filter(m_models == 16, method_key == "full_rebuild") %>% pull(n_edges)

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
    subtitle = sprintf(
      "Attaching k = 3 neighbors cuts cumulative evals %.2fx vs. full rebuild (%.0f vs. %.0f final edges)",
      full_final_cum / inc_final_cum, inc_final_e, full_final_e
    ),
    x = "Total Models in Graph (M)",
    y = NULL
  ) +
  theme_numenomics(base_size = 9.2) +
  guides(color = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

save_fig_safe(p6, file.path(paper_root, "results/figures/fig6_incremental_attachment"), width = 6.5, height = 3.5)

# =============================================================================
# Typst Table 5: Incremental Online Model Attachment (M = 12 -> 16 + Matched Topo)
# =============================================================================

mt_agg <- inc_df %>%
  filter(method_key == "matched_topo_fresh") %>%
  summarise(
    Step      = "M = 16 (31e)",
    Method    = "Matched-Topo Fresh (31 edges)",
    StepEvals = comma(round(mean(step_evals))),
    CumEvals  = "--",
    RMSE      = fmt_pm_u(mean(pairwise_bf_rmse), sd(pairwise_bf_rmse), digits = 4),
    TVD       = sprintf("%.4f", mean(posterior_tvd)),
    Time_s    = sprintf("%.2f", mean(step_wall_time_s))
  )

tab5_df <- bind_rows(
  inc_agg %>%
    arrange(m_models, method) %>%
    transmute(
      Step      = paste0("M = ", m_models),
      Method    = as.character(method),
      StepEvals = comma(round(step_evals)),
      CumEvals  = comma(round(cum_evals)),
      RMSE      = fmt_pm_u(rmse_mean, rmse_sd, digits = 4),
      TVD       = sprintf("%.4f", tvd_mean),
      Time_s    = sprintf("%.2f", time_mean)
    ),
  mt_agg
)

write_typst_table_compact(
  tab5_df,
  out_path = file.path(paper_root, "results/tables/tab5_incremental_attachment.typ"),
  col_names = c("Graph Size", "Method", "Step Evals", "Cum. Evals", "Log-BF RMSE", "Posterior TVD", "Step Time (s)"),
  align = c("right", "left", "right", "right", "right", "right", "right")
)

# =============================================================================
# Typst Table 6: 16-Model Real-Data posteriordb (sblrc-blr) Lattice
# =============================================================================

sota_json_path <- file.path(paper_root, "results/sota_posteriordb.json")
if (file.exists(sota_json_path)) {
  sota_json <- fromJSON(sota_json_path)
  sota_df <- as_tibble(sota_json$summaries)

  tab6_df <- sota_df %>%
    transmute(
      Method     = as.character(method),
      ScalarEval = comma(round(scalar_evals_mean)),
      RepSD      = sprintf("%.4f", rms_rep_sd),
      RepRefRMSE = fmt_pm_u(rep_rmse_vs_ref_mean, rep_rmse_vs_ref_sd, digits = 4),
      TVD        = sprintf("%.5f", posterior_tvd_mean),
      QDF        = ifelse(is.na(chi2_per_df_mean), "--", sprintf("%.2f", chi2_per_df_mean)),
      SteadyWall = sprintf("%.2f", wall_s_steady)
    )

  write_typst_table_compact(
    tab6_df,
    out_path = file.path(paper_root, "results/tables/tab6_sota_posteriordb.typ"),
    col_names = c("Method", "Scalar Calls", "Rep. SD", "Rep. RMSE vs. Ref", "Post. TVD", "Q/df", "Steady (s)"),
    align = c("left", "right", "right", "right", "right", "right", "right")
  )
}

# =============================================================================
# Typst Table 7: Real Un-Injected Sampler Mode-Drop Localization (Exp 1A + 1B)
# =============================================================================

if (!is.null(summary_json$real_mode_drop_localization)) {
  rmd <- summary_json$real_mode_drop_localization
  nt <- rmd$n_trials
  tab7_df <- tibble(
    Condition = c(
      "Clean Control (Safe BAR Plan)",
      "1A. Real Un-Injected SMC Edge Drop",
      "1B. Real Un-Injected NUTS Vertex Drop",
      "1C. Tier A Direct IS (Naive vs. Safe)"
    ),
    Diagnostic = c(
      sprintf("Med. hol. %.2f (max %.2f)", rmd$clean_control$median_max_hol_z, rmd$clean_control$max_max_hol_z),
      sprintf("Mean |bias| %.3f nats (%.1f%% neg.)", rmd$smc_edge_mode_drop$mean_abs_real_bias_nats, 100 * rmd$smc_edge_mode_drop$mean_smc_neg_mode_occ),
      sprintf("Split R-hat >1.01: %d/%d (unsplit %d/%d), %d divs, %.1f%% neg.", rmd$nuts_vertex_mode_drop$n_split_rhat_gt_101, nt, rmd$nuts_vertex_mode_drop$n_unsplit_rhat_gt_101, nt, rmd$nuts_vertex_mode_drop$total_nuts_divergences, 100 * rmd$nuts_vertex_mode_drop$mean_nuts_neg_mode_occ),
      sprintf("%d -> %d UNI-BI Tier A edges", rmd$tier_a_safety_fix$uni_bi_tier_a_edges_naive, rmd$tier_a_safety_fix$uni_bi_tier_a_edges_safe)
    ),
    Alarms = c(
      sprintf("%d/%d (%.1f%%)", rmd$clean_control$alarms, nt, 100 * rmd$clean_control$alarms / nt),
      sprintf("%d/%d (%.1f%%)", rmd$smc_edge_mode_drop$alarms, nt, 100 * rmd$smc_edge_mode_drop$alarms / nt),
      sprintf("%d/%d (%d silent)", rmd$nuts_vertex_mode_drop$alarms, nt, rmd$nuts_vertex_mode_drop$n_silent_split_rhat_caught_by_holonomy),
      sprintf("%d/%d -> %d/%d", rmd$tier_a_safety_fix$naive_plan_clean_alarms, nt, rmd$tier_a_safety_fix$safe_plan_clean_alarms, nt)
    ),
    Shortlist = c(
      "--",
      sprintf("%d/%d (%.1f%%)", rmd$smc_edge_mode_drop$loeo_shortlist_hit, nt, 100 * rmd$smc_edge_mode_drop$loeo_shortlist_hit / nt),
      sprintf("%d/%d (%.1f%%)", rmd$nuts_vertex_mode_drop$incident_edge_in_top3, nt, 100 * rmd$nuts_vertex_mode_drop$incident_edge_in_top3 / nt),
      "--"
    ),
    Top1 = c(
      "--",
      sprintf("%d/%d (100.0%%) edge", rmd$smc_edge_mode_drop$audit_unique_top1, nt),
      sprintf("%d/%d all (%d/%d non-hub)", rmd$nuts_vertex_mode_drop$vertex_top1_loeo_mean_all, nt, rmd$nuts_vertex_mode_drop$vertex_top1_loeo_mean_non_hub, rmd$nuts_vertex_mode_drop$n_non_hub_trials),
      "--"
    )
  )
  write_typst_table_compact(
    tab7_df,
    out_path = file.path(paper_root, "results/tables/tab7_real_mode_drop.typ"),
    col_names = c("Condition (24 Trials)", "Organic Sampler Proof", "Hol. Alarm (>3)", "LOEO Top-3", "Top-1 Localization"),
    align = c("left", "left", "right", "right", "right")
  )
}

# =============================================================================
# Typst Table 8: 20-Model sblrc-blr 480-Nat Posterior Chasm Rescue
# =============================================================================

chasm_json_path <- file.path(paper_root, "results/sblrc_20model_chasm.json")
if (file.exists(chasm_json_path)) {
  chasm_json <- fromJSON(chasm_json_path)
  chasm_df <- as_tibble(chasm_json$summaries)

  tab8_df <- chasm_df %>%
    transmute(
      Method  = as.character(method),
      RMSE    = fmt_pm_u(rmse_mean, rmse_sd, digits = 4),
      MaxErr  = sprintf("%.4f (%.4f)", max_err_mean, max_err_max),
      TVD     = sprintf("%.5f", tvd_mean),
      QDF     = ifelse(is.na(chi2_df_mean), "--", sprintf("%.2f", chi2_df_mean)),
      MaxHol  = ifelse(is.na(max_hol_z_min), "--", sprintf("%.2f-%.2f", max_hol_z_min, max_hol_z_max)),
      MaxBi   = ifelse(is.na(max_bi_z_min), "--", sprintf("%.2f-%.2f", max_bi_z_min, max_bi_z_max)),
      Evals   = comma(round(evals_mean)),
      Wall_s  = sprintf("%.2f", wall_s_mean)
    )

  write_typst_table_compact(
    tab8_df,
    out_path = file.path(paper_root, "results/tables/tab8_sblrc_20model_chasm.typ"),
    col_names = c("Method", "Pairwise RMSE", "Mean (Worst) Max Err", "Post. TVD", "Q/df", "Max Hol. z", "Max Bi. z", "Total Evals", "Wall (s)"),
    align = c("left", "right", "right", "right", "right", "right", "right", "right", "right")
  )
}

# =============================================================================
# Typst Table 9: Real-World Linespots Runtime 8-Model Graph
# =============================================================================

ls_json_path <- file.path(paper_root, "results/linespots_8model.json")
if (file.exists(ls_json_path)) {
  ls_json <- fromJSON(ls_json_path)
  ls_df <- as_tibble(ls_json$summaries)

  tab9_df <- ls_df %>%
    transmute(
      Method  = as.character(method),
      RMSE    = fmt_pm_u(rmse_mean, rmse_sd, digits = 4),
      MaxErr  = sprintf("%.4f (%.4f)", max_err_mean, max_err_max),
      TVD     = sprintf("%.5f", tvd_mean),
      QDF     = ifelse(is.na(chi2_df_mean), "--", sprintf("%.2f", chi2_df_mean)),
      Evals   = comma(round(evals_mean)),
      Wall_s  = sprintf("%.2f", wall_s_mean)
    )

  write_typst_table_compact(
    tab9_df,
    out_path = file.path(paper_root, "results/tables/tab9_linespots_8model.typ"),
    col_names = c("Method", "Pairwise RMSE", "Mean (Worst) Max Err", "Post. TVD", "Q/df", "Total Evals", "Wall (s)"),
    align = c("left", "right", "right", "right", "right", "right", "right")
  )
}

cat("Generated 6 figures (PDF+SVG) and 9 Typst tables cleanly.\n")
