#!/usr/bin/env Rscript
# Publication-grade vector figures for Cascade methods manuscript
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
schur_df   <- read_csv(file.path(res_dir, "schur_ablation.csv"),  show_col_types = FALSE)

# Clean method display names and colorblind-safe palette
method_levels <- c(
  "cascade_whitebox",
  "cascade_blackbox",
  "cmdstan_diag_e",
  "cmdstan_dense_e",
  "nutpie",
  "blackjax_nuts",
  "blackjax_smc",
  "numpyro",
  "walnutpie",
  "pathfinder"
)

method_labels <- c(
  cascade_whitebox = "Cascade (white-box)",
  cascade_blackbox = "Cascade (black-box)",
  cmdstan_diag_e   = "CmdStan (diagonal)",
  cmdstan_dense_e  = "CmdStan (dense)",
  nutpie           = "nutpie",
  blackjax_nuts    = "BlackJAX NUTS",
  blackjax_smc     = "BlackJAX SMC",
  numpyro          = "NumPyro",
  walnutpie        = "walnutpie",
  pathfinder       = "Pathfinder"
)

method_colors <- c(
  "Cascade (white-box)" = "#0E3254",
  "Cascade (black-box)" = "#3B7EA1",
  "CmdStan (diagonal)"  = "#1B7837",
  "CmdStan (dense)"     = "#4DAF9B",
  "nutpie"              = "#D59A3B",
  "BlackJAX NUTS"       = "#D55E00",
  "BlackJAX SMC"        = "#8856A7",
  "NumPyro"             = "#7A3E65",
  "walnutpie"           = "#6E7B85",
  "Pathfinder"          = "#A8B2BA"
)

# ==============================================================================
# Figure 1: Two-Layer Architecture Diagram
# ==============================================================================
if (file.exists("fig_architecture.R")) {
  source("fig_architecture.R")
}

# ==============================================================================
# Figure 2: Compute-Bound Textbook Suite (7 models x 8 methods, 4 seeds)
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
  "cmdstan_diag_e", "cmdstan_dense_e", "nutpie",
  "blackjax_nuts", "numpyro", "walnutpie"
)

df_tb <- summary_df %>%
  filter(split == "textbook", method %in% textbook_methods) %>%
  mutate(
    method_f  = factor(method_labels[method], levels = rev(method_labels[textbook_methods])),
    case_f    = factor(case_labels_textbook[case_id], levels = rev(case_labels_textbook)),
    all_clean = ifelse(n_diag_clean == n_seeds, "All seeds clean (4/4)", "Diagnostic issues (<4/4)")
  )

seed_ranges <- seeds_df %>%
  filter(split == "textbook", method %in% textbook_methods, !is.na(seed_bias_ess), seed_bias_ess > 0) %>%
  group_by(case_id, method) %>%
  summarise(
    bess_min = min(seed_bias_ess, na.rm = TRUE),
    bess_max = max(seed_bias_ess, na.rm = TRUE),
    .groups = "drop"
  )

bs_metered <- c("cascade_whitebox", "cascade_blackbox", "nutpie", "walnutpie")

df_tb_long <- df_tb %>%
  left_join(seed_ranges, by = c("case_id", "method")) %>%
  mutate(
    bess_val    = ifelse(bias_ess > 0, bias_ess, NA_real_),
    bess_s_val  = ifelse(bias_ess_per_s > 0, bias_ess_per_s, NA_real_),
    bess_1k_val = ifelse(method %in% bs_metered & bias_ess_per_1k > 0, bias_ess_per_1k, NA_real_)
  )

df_tb_panels <- bind_rows(
  df_tb_long %>% filter(!is.na(bess_val)) %>%
                 transmute(case_f, method_f, all_clean,
                           metric = "Bias-ESS (seed range + agg.)",
                           val = bess_val, lo = bess_min, hi = bess_max),
  df_tb_long %>% filter(!is.na(bess_s_val)) %>%
                 transmute(case_f, method_f, all_clean,
                           metric = "Aggregate Bias-ESS / med. s",
                           val = bess_s_val, lo = NA_real_, hi = NA_real_),
  df_tb_long %>% filter(!is.na(bess_1k_val)) %>%
                 transmute(case_f, method_f, all_clean,
                           metric = "Bias-ESS / 1k (BridgeStan)",
                           val = bess_1k_val, lo = NA_real_, hi = NA_real_)
) %>%
  mutate(metric = factor(metric, levels = c(
    "Bias-ESS (seed range + agg.)",
    "Aggregate Bias-ESS / med. s",
    "Bias-ESS / 1k (BridgeStan)"
  )))

p_tb <- ggplot(df_tb_panels, aes(x = val, y = case_f, colour = method_f, shape = all_clean)) +
  geom_linerange(data = filter(df_tb_panels, !is.na(lo)),
                 aes(xmin = lo, xmax = hi),
                 position = position_dodge(width = 0.72),
                 linewidth = 0.55, alpha = 0.85) +
  geom_point(position = position_dodge(width = 0.72), size = 1.9, stroke = 0.7) +
  facet_wrap(~ metric, scales = "free_x", nrow = 1) +
  scale_x_log10(
    breaks = trans_breaks("log10", function(x) 10^x, n = 4),
    labels = trans_format("log10", math_format(10^.x))
  ) +
  scale_colour_manual(values = method_colors, breaks = unname(method_labels[textbook_methods]), name = "Method") +
  scale_shape_manual(values = c("All seeds clean (4/4)" = 16, "Diagnostic issues (<4/4)" = 1), name = "Diagnostics") +
  labs(x = NULL, y = NULL) +
  theme_scholz(base_size = 9.2, legend_position = "bottom") +
  theme(
    legend.box = "vertical",
    legend.spacing.y = unit(0.12, "lines"),
    legend.key.width = unit(0.9, "lines"),
    legend.text = element_text(size = 7.4),
    axis.text.y = element_text(size = 8.4)
  ) +
  guides(
    colour = guide_legend(nrow = 2, byrow = TRUE, override.aes = list(size = 2.2, shape = 16)),
    shape  = guide_legend(nrow = 1, override.aes = list(size = 2.2, colour = "#2B2B2B"))
  )

save_scholz_pdf(p_tb, file.path(res_dir, "fig_textbook_pointrange.pdf"), width = 7.2, height = 5.1)

# ==============================================================================
# Figure 3: 20-Case Multi-Split Suite (cpu-1 and cpu-4)
# Paired Performance Ratios vs Cascade (white-box)
# ==============================================================================
suite_splits <- c("dev", "val", "holdout", "posteriordb", "posteriordb_holdout")
suite_df <- summary_df %>%
  filter(split %in% suite_splits, hw %in% c("cpu-1", "cpu-4"), !is.na(bias_ess))

wb_ref <- suite_df %>%
  filter(method == "cascade_whitebox") %>%
  select(hw, case_id, wb_bess = bias_ess, wb_s = bias_ess_per_s, wb_1k = bias_ess_per_1k)

paired_df <- suite_df %>%
  inner_join(wb_ref, by = c("hw", "case_id")) %>%
  filter(method != "cascade_whitebox", method != "pathfinder") %>%
  mutate(
    ratio_bess = bias_ess / wb_bess,
    ratio_s    = bias_ess_per_s / wb_s,
    ratio_1k   = ifelse(method %in% bs_metered, bias_ess_per_1k / wb_1k, NA_real_),
    method_f   = factor(method_labels[method], levels = rev(method_labels[setdiff(method_levels, c("cascade_whitebox", "pathfinder"))])),
    hw_f       = factor(ifelse(hw == "cpu-1", "Single-threaded", "Four-threaded"),
                        levels = c("Single-threaded", "Four-threaded"))
  )

paired_summary <- paired_df %>%
  pivot_longer(cols = c(ratio_bess, ratio_s, ratio_1k), names_to = "metric", values_to = "ratio") %>%
  filter(!is.na(ratio), ratio > 0) %>%
  group_by(hw_f, method_f, metric) %>%
  summarise(
    med = median(ratio),
    q25 = quantile(ratio, 0.25),
    q75 = quantile(ratio, 0.75),
    n_cases = n(),
    .groups = "drop"
  ) %>%
  mutate(
    metric_f = factor(metric,
      levels = c("ratio_bess", "ratio_s", "ratio_1k"),
      labels = c("Paired Bias-ESS ratio", "Paired Bias-ESS/s ratio", "Paired /1k ratio (BridgeStan)")
    )
  )

p_paired <- ggplot(paired_summary, aes(x = med, y = method_f, colour = method_f)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", colour = "#0E3254", linewidth = 0.55) +
  geom_linerange(aes(xmin = q25, xmax = q75), linewidth = 0.75, alpha = 0.85) +
  geom_point(size = 2.2) +
  facet_grid(hw_f ~ metric_f) +
  scale_x_log10(
    breaks = c(0.001, 0.01, 0.1, 1.0),
    labels = c("0.001x", "0.01x", "0.1x", "1x")
  ) +
  scale_colour_manual(values = method_colors, guide = "none") +
  labs(
    x = "Ratio relative to Cascade (white-box) (median and IQR across shared cases; dashed line = parity)",
    y = NULL
  ) +
  theme_scholz(base_size = 9.0, legend_position = "none") +
  theme(axis.text.y = element_text(size = 8.4))

save_scholz_pdf(p_paired, file.path(res_dir, "fig_suite_paired_ratios.pdf"), width = 7.2, height = 4.2)

# ==============================================================================
# Figure 4: Diagnostic Clean Rate vs Median Bias-ESS/s Pareto
# ==============================================================================
pareto_df <- suite_df %>%
  filter(method != "pathfinder") %>%
  group_by(hw, method) %>%
  summarise(
    n_cases = n(),
    clean_pct = 100 * sum(n_diag_clean) / sum(n_seeds),
    med_bess_s = median(bias_ess_per_s, na.rm = TRUE),
    med_bess   = median(bias_ess, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(
    method_f = factor(method_labels[method], levels = method_labels[method_levels]),
    hw_f     = factor(ifelse(hw == "cpu-1", "Single-threaded", "Four-threaded"),
                      levels = c("Single-threaded", "Four-threaded")),
    subset_note = ifelse(n_cases < 20, "12-case subset (JAX)", "All 20 cases"),
    short_lbl = case_when(
      method == "cascade_whitebox" ~ "Cascade WB",
      method == "cascade_blackbox" ~ "Cascade BB",
      method == "cmdstan_diag_e"   ~ "CmdStan diag",
      method == "cmdstan_dense_e"  ~ "CmdStan dense",
      method == "nutpie"           ~ "nutpie",
      method == "blackjax_nuts"    ~ "BJX NUTS*",
      method == "blackjax_smc"     ~ "BJX SMC*",
      method == "numpyro"          ~ "NumPyro*",
      method == "walnutpie"        ~ "walnutpie"
    ),
    vjust_lbl = case_when(
      method == "cascade_whitebox" ~ -0.75,
      method == "cascade_blackbox" ~ 1.70,
      method == "cmdstan_diag_e"   ~ -0.85,
      method == "cmdstan_dense_e"  ~ ifelse(hw == "cpu-1", 0.35, 2.05),
      method == "nutpie"           ~ 1.75,
      method == "blackjax_smc"     ~ 1.65,
      method == "blackjax_nuts"    ~ -0.85,
      method == "numpyro"          ~ 1.70,
      method == "walnutpie"        ~ 1.65,
      TRUE ~ -0.85
    ),
    hjust_lbl = case_when(
      method == "cascade_whitebox" ~ 0.92,
      method == "cascade_blackbox" ~ 0.92,
      method == "cmdstan_dense_e"  ~ ifelse(hw == "cpu-1", -0.10, 0.55),
      method == "nutpie"           ~ 0.15,
      method == "blackjax_smc"     ~ 0.05,
      method == "numpyro"          ~ 0.05,
      method == "blackjax_nuts"    ~ ifelse(hw == "cpu-1", 0.05, 0.45),
      TRUE ~ 0.5
    )
  )

p_pareto <- ggplot(pareto_df, aes(x = med_bess_s, y = clean_pct, colour = method_f, shape = subset_note)) +
  geom_point(size = 2.8, stroke = 0.85) +
  geom_text(aes(label = short_lbl, vjust = vjust_lbl, hjust = hjust_lbl),
            size = 2.95, family = "Liberation Sans", show.legend = FALSE) +
  facet_wrap(~ hw_f, nrow = 1) +
  scale_x_log10(
    limits = c(6, 22000),
    breaks = c(10, 100, 1000, 10000),
    labels = c("10", "100", "1,000", "10,000")
  ) +
  scale_y_continuous(limits = c(20, 108), breaks = seq(20, 100, 20)) +
  scale_colour_manual(values = method_colors, guide = "none") +
  scale_shape_manual(values = c("All 20 cases" = 16, "12-case subset (JAX)" = 17), name = "Coverage") +
  labs(
    x = "Median Bias-ESS / s across evaluated cases (log scale)",
    y = "Diagnostic clean rate (% of runs)"
  ) +
  theme_scholz(base_size = 9.3, legend_position = "bottom")

save_scholz_pdf(p_pareto, file.path(res_dir, "fig_suite_pareto.pdf"), width = 7.0, height = 3.5)

# ==============================================================================
# Figure 5: Mechanistic Ablation of First-Order Schur Evaluation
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

cat("Generated all 5 publication-grade vector PDFs in", res_dir, "\n")
