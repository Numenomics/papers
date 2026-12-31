#!/usr/bin/env Rscript
# Publication-grade vector figures for Cascade v0.9.0 methods manuscript
# Styled via ../../../shared/R/scholz_theme.R.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(scales)
  library(grid)
})

source("../../../shared/R/scholz_theme.R")

res_dir <- "../../results"

summary_df <- read_csv(file.path(res_dir, "bakeoff_summary.csv"), show_col_types = FALSE)
seeds_df   <- read_csv(file.path(res_dir, "bakeoff_seeds.csv"),   show_col_types = FALSE)
cp_df      <- read_csv(file.path(res_dir, "cross_ppl_summary.csv"), show_col_types = FALSE)
schur_df   <- read_csv(file.path(res_dir, "schur_ablation.csv"),  show_col_types = FALSE)

# Clean method display names and colorblind-safe palette (10 active Stan/BNN engines)
method_levels <- c(
  "cascade_whitebox",
  "cascade_blackbox",
  "blackjax_nuts",
  "numpyro",
  "nutpie",
  "cmdstan_dense_e",
  "cmdstan_diag_e",
  "nutpie_low_rank",
  "walnutpie",
  "blackjax_smc"
)

method_labels <- c(
  cascade_whitebox = "Cascade (white-box)",
  cascade_blackbox = "Cascade (black-box)",
  cmdstan_diag_e   = "CmdStan (diagonal)",
  cmdstan_dense_e  = "CmdStan (dense)",
  nutpie           = "nutpie",
  nutpie_low_rank  = "nutpie (low-rank)",
  blackjax_nuts    = "BlackJAX NUTS",
  blackjax_smc     = "BlackJAX SMC",
  numpyro          = "NumPyro",
  walnutpie        = "walnutpie"
)

method_colors <- c(
  "Cascade (white-box)" = "#0E3254",
  "Cascade (black-box)" = "#3B7EA1",
  "CmdStan (diagonal)"  = "#1B7837",
  "CmdStan (dense)"     = "#4DAF9B",
  "nutpie"              = "#D59A3B",
  "nutpie (low-rank)"   = "#A6761D",
  "BlackJAX NUTS"       = "#D55E00",
  "BlackJAX SMC"        = "#8856A7",
  "NumPyro"             = "#7A3E65",
  "walnutpie"           = "#6E7B85"
)

# ==============================================================================
# Figure 1: Two-Layer Architecture Diagram
# ==============================================================================
if (file.exists("fig_architecture.R")) {
  source("fig_architecture.R")
}

# ==============================================================================
# Figure 2: Compute-Bound Textbook Suite (7 applied_v06 models x 9 HMC/NUTS engines)
# ==============================================================================
case_labels_textbook <- c(
  friends_horseshoe_sparse     = "Sparse Horseshoe (D=244)",
  friends_pk_ode_hier          = "Hierarchical PK ODE (D=49)",
  friends_hmm_regime           = "Three-Regime HMM (D=42)",
  friends_mrp_crossed_logistic = "Crossed MRP (D=95)",
  friends_meas_error_missing   = "Measurement Error (D=199)",
  friends_dyadic_network       = "Dyadic Network (D=188)",
  friends_weibull_survival     = "Weibull Survival (D=57)"
)

textbook_methods <- c(
  "cascade_whitebox", "cascade_blackbox",
  "cmdstan_diag_e", "cmdstan_dense_e",
  "nutpie", "nutpie_low_rank",
  "blackjax_nuts", "numpyro", "walnutpie"
)

df_tb <- summary_df %>%
  filter(split == "applied_v06", method %in% textbook_methods) %>%
  mutate(
    method_f  = factor(method_labels[method], levels = rev(method_labels[textbook_methods])),
    case_f    = factor(case_labels_textbook[case_id], levels = rev(case_labels_textbook)),
    all_clean = ifelse(n_diag_clean == n_seeds, "All seeds clean (4/4)", "Diagnostic issues (<4/4)")
  )

seed_ranges <- seeds_df %>%
  filter(split == "applied_v06", method %in% textbook_methods, !is.na(seed_bias_ess), seed_bias_ess > 0) %>%
  group_by(case_id, method) %>%
  summarise(
    bess_min = min(seed_bias_ess, na.rm = TRUE),
    bess_max = max(seed_bias_ess, na.rm = TRUE),
    .groups = "drop"
  )

df_tb_long <- df_tb %>%
  left_join(seed_ranges, by = c("case_id", "method")) %>%
  mutate(
    bess_val   = ifelse(!is.na(bias_ess) & bias_ess > 0, bias_ess, NA_real_),
    bess_s_val = ifelse(!is.na(bias_ess_per_s) & bias_ess_per_s > 0, bias_ess_per_s, NA_real_),
    ess_s_val  = ifelse(!is.na(min_ess_bulk_per_s) & min_ess_bulk_per_s > 0, min_ess_bulk_per_s, NA_real_)
  )

df_tb_panels <- bind_rows(
  df_tb_long %>% filter(!is.na(bess_val)) %>%
    transmute(case_f, method_f, all_clean,
              metric = "Bias-ESS (seed range + agg.)",
              val = bess_val, lo = bess_min, hi = bess_max),
  df_tb_long %>% filter(!is.na(bess_s_val)) %>%
    transmute(case_f, method_f, all_clean,
              metric = "Aggregate Bias-ESS / s",
              val = bess_s_val, lo = NA_real_, hi = NA_real_),
  df_tb_long %>% filter(!is.na(ess_s_val)) %>%
    transmute(case_f, method_f, all_clean,
              metric = "Warm min ESS_bulk / s",
              val = ess_s_val, lo = NA_real_, hi = NA_real_)
) %>%
  mutate(metric = factor(metric, levels = c(
    "Bias-ESS (seed range + agg.)",
    "Aggregate Bias-ESS / s",
    "Warm min ESS_bulk / s"
  )))

p_tb <- ggplot(df_tb_panels, aes(x = val, y = case_f, colour = method_f, shape = all_clean)) +
  geom_linerange(
    data = filter(df_tb_panels, !is.na(lo)),
    aes(xmin = lo, xmax = hi),
    position = position_dodge(width = 0.76),
    linewidth = 0.50, alpha = 0.85
  ) +
  geom_point(position = position_dodge(width = 0.76), size = 1.75, stroke = 0.65) +
  facet_wrap(~ metric, scales = "free_x", nrow = 1) +
  scale_x_log10(
    breaks = trans_breaks("log10", function(x) 10^x, n = 4),
    labels = trans_format("log10", math_format(10^.x))
  ) +
  scale_colour_manual(values = method_colors, breaks = unname(method_labels[textbook_methods]), name = "Engine") +
  scale_shape_manual(values = c("All seeds clean (4/4)" = 16, "Diagnostic issues (<4/4)" = 1), name = "Diagnostics") +
  labs(x = NULL, y = NULL) +
  theme_scholz(base_size = 9.0, legend_position = "bottom") +
  theme(
    legend.box = "vertical",
    legend.spacing.y = unit(0.12, "lines"),
    legend.key.width = unit(0.85, "lines"),
    legend.text = element_text(size = 7.2),
    axis.text.y = element_text(size = 8.2)
  ) +
  guides(
    colour = guide_legend(nrow = 3, byrow = TRUE, override.aes = list(size = 2.0, shape = 16)),
    shape  = guide_legend(nrow = 1, override.aes = list(size = 2.0, colour = "#2B2B2B"))
  )

save_scholz_pdf(p_tb, file.path(res_dir, "fig_textbook_pointrange.pdf"), width = 7.2, height = 5.3)

# ==============================================================================
# Figure 3: 32-Model Stan/BNN Suite (cpu-4)
# Paired Speedup Ratios (Cascade white-box / peer) on Bias-ESS/s & min_ess_bulk/s
# ==============================================================================
wb_ref <- summary_df %>%
  filter(method == "cascade_whitebox") %>%
  select(case_id, wb_bess_s = bias_ess_per_s, wb_ess_s = min_ess_bulk_per_s)

peer_order <- c(
  "cascade_blackbox", "blackjax_nuts", "numpyro",
  "nutpie", "nutpie_low_rank",
  "cmdstan_diag_e", "cmdstan_dense_e",
  "walnutpie", "blackjax_smc"
)

paired_df <- summary_df %>%
  inner_join(wb_ref, by = "case_id") %>%
  filter(method %in% peer_order) %>%
  mutate(
    ratio_bess_s = ifelse(!is.na(wb_bess_s) & !is.na(bias_ess_per_s) & wb_bess_s > 0 & bias_ess_per_s > 0,
                          wb_bess_s / bias_ess_per_s, NA_real_),
    ratio_ess_s  = ifelse(!is.na(wb_ess_s) & !is.na(min_ess_bulk_per_s) & wb_ess_s > 0 & min_ess_bulk_per_s > 0,
                          wb_ess_s / min_ess_bulk_per_s, NA_real_),
    method_f = factor(method_labels[method], levels = rev(method_labels[peer_order]))
  )

paired_summary <- paired_df %>%
  pivot_longer(cols = c(ratio_bess_s, ratio_ess_s), names_to = "metric", values_to = "ratio") %>%
  filter(!is.na(ratio), ratio > 0) %>%
  group_by(method_f, metric) %>%
  summarise(
    med = median(ratio),
    gm  = exp(mean(log(ratio))),
    q25 = quantile(ratio, 0.25),
    q75 = quantile(ratio, 0.75),
    wins = sum(ratio >= 1.0),
    n_cases = n(),
    .groups = "drop"
  ) %>%
  mutate(
    metric_f = factor(
      metric,
      levels = c("ratio_bess_s", "ratio_ess_s"),
      labels = c("Paired Bias-ESS/s speedup (WB / peer)", "Paired warm min ESS_bulk/s speedup (WB / peer)")
    ),
    lbl = sprintf("%.1fx (%d/%d)", gm, wins, n_cases)
  )

p_paired <- ggplot(paired_summary, aes(y = method_f, colour = method_f)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", colour = "#0E3254", linewidth = 0.55) +
  geom_linerange(aes(xmin = q25, xmax = q75), linewidth = 0.85, alpha = 0.85) +
  geom_point(aes(x = med, shape = "Median (with IQR)"), size = 2.3) +
  geom_point(aes(x = gm, shape = "Geometric mean"), size = 2.5, fill = "white", stroke = 0.9) +
  geom_text(
    aes(x = pmax(q75, gm, med) * 1.28, label = lbl),
    hjust = 0, size = 2.65, family = "Liberation Sans", colour = "#222222", show.legend = FALSE
  ) +
  facet_wrap(~ metric_f, nrow = 1) +
  scale_x_log10(
    limits = c(0.45, 55000),
    breaks = c(1, 10, 100, 1000),
    labels = c("1x", "10x", "100x", "1,000x")
  ) +
  scale_colour_manual(values = method_colors, guide = "none") +
  scale_shape_manual(
    values = c("Median (with IQR)" = 16, "Geometric mean" = 23),
    name = "Summary across shared models"
  ) +
  labs(
    x = "Speedup of Cascade (white-box) over peer (log scale; > 1x favors Cascade; label = GM and win rate)",
    y = NULL
  ) +
  theme_scholz(base_size = 9.0, legend_position = "bottom") +
  theme(axis.text.y = element_text(size = 8.4))

save_scholz_pdf(p_paired, file.path(res_dir, "fig_suite_paired_ratios.pdf"), width = 7.2, height = 3.85)

# ==============================================================================
# Figure 4: 32-Model Diagnostic Clean Rate vs Median Bias-ESS/s Pareto (cpu-4)
# ==============================================================================
pareto_df <- summary_df %>%
  group_by(method) %>%
  summarise(
    n_cases   = n(),
    n_ok_runs = sum(n_ok),
    n_tot_runs = sum(n_seeds),
    clean_pct = 100 * sum(n_diag_clean) / sum(n_seeds),
    med_bess_s = median(bias_ess_per_s, na.rm = TRUE),
    med_ess_s  = median(min_ess_bulk_per_s, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(
    method_f = factor(method_labels[method], levels = method_labels[method_levels]),
    completion = ifelse(n_ok_runs == n_tot_runs, "All runs completed (128/128)", "Timeouts or errors (<128/128)"),
    short_lbl = case_when(
      method == "cascade_whitebox" ~ "Cascade (white-box)",
      method == "cascade_blackbox" ~ "Cascade (black-box)",
      method == "cmdstan_diag_e"   ~ "CmdStan (diag)",
      method == "cmdstan_dense_e"  ~ "CmdStan (dense)",
      method == "nutpie"           ~ "nutpie",
      method == "nutpie_low_rank"  ~ "nutpie (low-rank)",
      method == "blackjax_nuts"    ~ "BlackJAX NUTS",
      method == "blackjax_smc"     ~ "BlackJAX SMC",
      method == "numpyro"          ~ "NumPyro",
      method == "walnutpie"        ~ "walnutpie"
    ),
    vjust_lbl = case_when(
      method == "cascade_whitebox" ~ 0.4,
      method == "cascade_blackbox" ~ 0.4,
      method == "blackjax_nuts"    ~ 0.4,
      method == "numpyro"          ~ -0.85,
      method == "nutpie"           ~ 0.4,
      method == "cmdstan_diag_e"   ~ -0.85,
      method == "cmdstan_dense_e"  ~ 1.65,
      method == "nutpie_low_rank"  ~ 0.4,
      method == "blackjax_smc"     ~ 0.4,
      method == "walnutpie"        ~ 0.4,
      TRUE ~ -0.8
    ),
    hjust_lbl = case_when(
      method == "cascade_whitebox" ~ 1.12,
      method == "cascade_blackbox" ~ 1.12,
      method == "blackjax_nuts"    ~ -0.12,
      method == "numpyro"          ~ 0.5,
      method == "nutpie"           ~ -0.24,
      method == "cmdstan_diag_e"   ~ 0.85,
      method == "cmdstan_dense_e"  ~ 0.5,
      method == "nutpie_low_rank"  ~ 1.10,
      method == "blackjax_smc"     ~ -0.12,
      method == "walnutpie"        ~ -0.14,
      TRUE ~ 0.5
    )
  )

p_pareto <- ggplot(pareto_df, aes(x = med_bess_s, y = clean_pct, colour = method_f, shape = completion)) +
  geom_point(size = 3.0, stroke = 0.85) +
  geom_text(
    aes(label = short_lbl, vjust = vjust_lbl, hjust = hjust_lbl),
    size = 2.9, family = "Liberation Sans", show.legend = FALSE
  ) +
  scale_x_log10(
    limits = c(2.2, 1100),
    breaks = c(3, 10, 30, 100, 300, 1000),
    labels = c("3", "10", "30", "100", "300", "1,000")
  ) +
  scale_y_continuous(limits = c(-5, 106), breaks = seq(0, 100, 20)) +
  scale_colour_manual(values = method_colors, guide = "none") +
  scale_shape_manual(
    values = c("All runs completed (128/128)" = 16, "Timeouts or errors (<128/128)" = 17),
    name = "Completion"
  ) +
  labs(
    x = "Median split-reference Bias-ESS / s across 32 models (cpu-4, log scale)",
    y = "Diagnostic clean rate (% of 128 runs)"
  ) +
  theme_scholz(base_size = 9.2, legend_position = "bottom")

save_scholz_pdf(p_pareto, file.path(res_dir, "fig_suite_pareto.pdf"), width = 6.6, height = 3.7)

# ==============================================================================
# Figure 5: 13-Model Cross-PPL Community Split (v09_pymc_jax)
# Native .num Cascade vs PyMC/NumPyro/BlackJAX: Warm vs Cold min_ess_bulk/s ratio
# ==============================================================================
cp_case_labels <- c(
  v09_births_hsgp                  = "Births HSGP (D=70)",
  v09_brownian_motion_missing      = "Brownian Motion Missing (D=32)",
  v09_coal_mining_disasters        = "Coal Mining Disasters (D=2)",
  v09_efron_morris_baseball        = "Efron-Morris Baseball (D=20)",
  v09_german_credit_probit         = "German Credit Probit (D=25)",
  v09_german_credit_sparse_logistic = "German Credit Sparse Logit (D=51)",
  v09_lorenz_bridge                = "Lorenz Bridge SDE (D=92)",
  v09_pymc_mmm                     = "Marketing Mix Model (D=15)",
  v09_semi_supervised_hmm          = "Semi-Supervised HMM (D=33)",
  v09_six_nations_rugby            = "Six Nations Rugby (D=16)",
  v09_synthetic_irt                = "Synthetic 2PL IRT (D=501)",
  v09_synthetic_lgcp               = "Synthetic Spatial LGCP (D=102)",
  v09_ucb_admit_glmm               = "UCB Admissions GLMM (D=17)"
)

cp_peers <- c("pymc_nutpie", "pymc_nutpie_low_rank", "numpyro", "blackjax_nuts")
cp_peer_names <- c(
  pymc_nutpie          = "vs PyMC + nutpie",
  pymc_nutpie_low_rank = "vs PyMC + nutpie (LR)",
  numpyro              = "vs NumPyro",
  blackjax_nuts        = "vs BlackJAX NUTS"
)

cp_num <- cp_df %>%
  filter(method == "numenomics") %>%
  select(case_id, num_warm = min_ess_bulk_per_s, num_cold = cold_ess_bulk_per_s)

cp_paired <- cp_df %>%
  filter(method %in% cp_peers) %>%
  inner_join(cp_num, by = "case_id") %>%
  mutate(
    warm_ratio = ifelse(!is.na(num_warm) & !is.na(min_ess_bulk_per_s) & min_ess_bulk_per_s > 0,
                        num_warm / min_ess_bulk_per_s, NA_real_),
    cold_ratio = ifelse(!is.na(num_cold) & !is.na(cold_ess_bulk_per_s) & cold_ess_bulk_per_s > 0,
                        num_cold / cold_ess_bulk_per_s, NA_real_)
  )

# Compute facet strip labels with exact GM warm -> cold
cp_strip <- cp_paired %>%
  group_by(method) %>%
  summarise(
    gm_w = exp(mean(log(warm_ratio), na.rm = TRUE)),
    gm_c = exp(mean(log(cold_ratio), na.rm = TRUE)),
    w_wins = sum(warm_ratio >= 1.0, na.rm = TRUE),
    c_wins = sum(cold_ratio >= 1.0, na.rm = TRUE),
    n_c    = sum(!is.na(cold_ratio)),
    .groups = "drop"
  ) %>%
  mutate(
    peer_strip = sprintf(
      "%s\nGM %.1fx -> %.1fx\nCold: %d/%d wins",
      cp_peer_names[method], gm_w, gm_c, c_wins, n_c
    )
  )

strip_levels <- cp_strip %>%
  mutate(ord = match(method, cp_peers)) %>%
  arrange(ord) %>%
  pull(peer_strip)

# Order models by geometric mean warm speedup across the 4 HMC peers
model_order <- cp_paired %>%
  group_by(case_id) %>%
  summarise(avg_w = exp(mean(log(warm_ratio), na.rm = TRUE)), .groups = "drop") %>%
  arrange(avg_w) %>%
  pull(case_id)

cp_plot_df <- cp_paired %>%
  left_join(cp_strip %>% select(method, peer_strip), by = "method") %>%
  mutate(
    peer_f = factor(peer_strip, levels = strip_levels),
    case_f = factor(cp_case_labels[case_id], levels = cp_case_labels[model_order])
  )

cp_long <- cp_plot_df %>%
  pivot_longer(cols = c(warm_ratio, cold_ratio), names_to = "regime", values_to = "ratio") %>%
  filter(!is.na(ratio), ratio > 0) %>%
  mutate(
    regime_f = factor(
      regime,
      levels = c("warm_ratio", "cold_ratio"),
      labels = c("Warm sampling (min ESS_bulk / wall_s)", "Cold end-to-end (min ESS_bulk / total_s)")
    )
  )

p_cp <- ggplot() +
  geom_vline(xintercept = 1.0, linetype = "dashed", colour = "#666666", linewidth = 0.50) +
  geom_segment(
    data = cp_plot_df %>% filter(!is.na(warm_ratio) & !is.na(cold_ratio)),
    aes(x = warm_ratio, xend = cold_ratio, y = case_f, yend = case_f),
    colour = "#8FAAC2", linewidth = 0.75, alpha = 0.9
  ) +
  geom_point(
    data = cp_long,
    aes(x = ratio, y = case_f, colour = regime_f, shape = regime_f),
    size = 2.15, stroke = 0.7
  ) +
  facet_wrap(~ peer_f, nrow = 1) +
  scale_x_log10(
    breaks = c(0.1, 1, 10, 100, 1000),
    labels = c("0.1x", "1x", "10x", "100x", "1,000x")
  ) +
  scale_colour_manual(
    values = c(
      "Warm sampling (min ESS_bulk / wall_s)"     = "#3B7EA1",
      "Cold end-to-end (min ESS_bulk / total_s)"  = "#0E3254"
    ),
    name = "Throughput metric"
  ) +
  scale_shape_manual(
    values = c(
      "Warm sampling (min ESS_bulk / wall_s)"     = 16,
      "Cold end-to-end (min ESS_bulk / total_s)"  = 18
    ),
    name = "Throughput metric"
  ) +
  labs(
    x = "Native .num Cascade / peer min ESS_bulk/s ratio (log scale; > 1x favors Cascade)",
    y = NULL
  ) +
  theme_scholz(base_size = 8.8, legend_position = "bottom") +
  theme(
    axis.text.y = element_text(size = 7.8),
    axis.text.x = element_text(size = 7.2),
    strip.text = element_text(size = 7.3, lineheight = 1.05),
    panel.spacing = unit(0.55, "lines")
  )

save_scholz_pdf(p_cp, file.path(res_dir, "fig_cross_ppl_paired.pdf"), width = 7.4, height = 4.35)

# ==============================================================================
# Figure 6: Mechanistic Ablation of First-Order Schur Evaluation
# ==============================================================================
schur_plot_df <- schur_df %>%
  mutate(
    target_f = ifelse(target == "friends_meas_error_missing",
                      "Measurement Error (D=199, 180 elim.)",
                      "Centered Eight Schools (D=10, 8 elim.)"),
    mode_clean = case_when(
      mode == "SCHUR=0 (funnel only)"         ~ "Non-centering only",
      mode == "SCHUR=1 (FD-HVP)"              ~ "Schur (FD-HVP)",
      mode == "SCHUR=1 (ExactSecant+SymDiag)" ~ "Schur (secant + symbolic)",
      TRUE ~ mode
    ),
    mode_f = factor(mode_clean, levels = c(
      "Non-centering only",
      "Schur (FD-HVP)",
      "Schur (secant + symbolic)"
    ))
  ) %>%
  group_by(target_f) %>%
  mutate(
    base_s  = bias_ess_per_s[mode_clean == "Non-centering only"],
    base_1k = bias_ess_per_1k[mode_clean == "Non-centering only"],
    rel_s   = bias_ess_per_s / base_s,
    rel_1k  = bias_ess_per_1k / base_1k
  ) %>%
  ungroup() %>%
  pivot_longer(cols = c(rel_s, rel_1k), names_to = "metric", values_to = "rel_gain") %>%
  mutate(
    metric_f = factor(metric, levels = c("rel_s", "rel_1k"),
                      labels = c("Bias-ESS / s\n(vs non-centering)", "Bias-ESS / 1k\n(vs non-centering)"))
  )

p_schur <- ggplot(schur_plot_df, aes(x = mode_f, y = rel_gain, fill = mode_f)) +
  geom_hline(yintercept = 1.0, linetype = "dashed", colour = "#555555", linewidth = 0.45) +
  geom_col(width = 0.62, colour = "#2B2B2B", linewidth = 0.35) +
  geom_text(aes(label = sprintf("%.2fx", rel_gain)), vjust = -0.35, size = 2.7, family = "Liberation Sans") +
  facet_grid(metric_f ~ target_f) +
  scale_y_continuous(limits = c(0, 2.75), breaks = c(0, 0.5, 1.0, 1.5, 2.0, 2.5)) +
  scale_fill_manual(
    values = c(
      "Non-centering only"        = "#8FAAC2",
      "Schur (FD-HVP)"            = "#D59A3B",
      "Schur (secant + symbolic)" = "#0E3254"
    ),
    name = "Evaluation mode"
  ) +
  labs(x = NULL, y = "Relative efficiency gain") +
  theme_scholz(base_size = 8.8, legend_position = "bottom") +
  theme(axis.text.x = element_blank(), axis.ticks.x = element_blank())

save_scholz_pdf(p_schur, file.path(res_dir, "fig_schur_ablation.pdf"), width = 6.6, height = 3.9)

cat("Generated all 6 publication-grade vector PDFs in", res_dir, "\n")
