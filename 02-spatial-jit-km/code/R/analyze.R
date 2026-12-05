#!/usr/bin/env Rscript
# Statistical analysis, vector figures, and Typst tables for Paper 2:
# Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(jsonlite)
  library(scales)
})

source("../shared/R/theme_numenomics.R")
source("../shared/R/typst_tables.R")

# Use base grDevices::svg when svglite is unavailable so both .pdf and .svg render cleanly.
save_fig <- function(plot, path_no_ext, width = 6.2, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

bench_df  <- read_csv("results/bench_results.csv", show_col_types = FALSE)
stress_df <- read_csv("results/stress_test.csv", show_col_types = FALSE)
sens_df   <- read_csv("results/sensitivity.csv", show_col_types = FALSE)

# Clean display labels
target_labels <- c(
  "neals_funnel_10d"         = "Neal's Funnel (10D)",
  "stiff_quartic_funnel_12d" = "Stiff Quartic Funnel (12D)",
  "rosenbrock_10d"           = "Rosenbrock (10D)",
  "eight_schools"            = "Eight Schools (10D)",
  "ill_cond_gaussian_100d"   = "Ill-Cond. Gaussian (100D)"
)

method_labels <- c(
  "spatial_jit_km_mp" = "Spatial-JIT KM-MP (Ours)",
  "standard_fp64_hmc" = "Standard fp64 HMC",
  "dr_adaptive_hmc"   = "DR / Adaptive Leapfrog",
  "pure_bf16_hmc"     = "Pure bf16-Force (#20)"
)

method_colors <- c(
  "Spatial-JIT KM-MP (Ours)" = unname(numenomics_palette["primary"]),
  "Standard fp64 HMC"        = unname(numenomics_palette["slate"]),
  "DR / Adaptive Leapfrog"   = unname(numenomics_palette["accent"]),
  "Pure bf16-Force (#20)"    = unname(numenomics_palette["teal"])
)

bench_clean <- bench_df %>%
  mutate(
    target_label = factor(target_labels[target], levels = unname(target_labels)),
    method_label = factor(method_labels[method], levels = unname(method_labels))
  )

# =============================================================================
# Table 1: Main Benchmark Summary (Mean +/- SD across seeds)
# =============================================================================

summary_df <- bench_clean %>%
  group_by(target_label, method_label) %>%
  summarise(
    acc_m   = mean(accept_rate),
    acc_s   = sd(accept_rate),
    fast_m  = mean(fast_path_frac) * 100,
    bnc_m   = mean(boundary_bounce_rate) * 100,
    swd_m   = mean(swd),
    swd_s   = sd(swd),
    ess_m   = mean(min_ess),
    ess_g_m = mean(ess_per_1k_equiv_grad),
    ess_g_s = sd(ess_per_1k_equiv_grad),
    wall_ms = mean(wall_sec[seed > 0]) * 1000,
    .groups = "drop"
  )

table1_df <- summary_df %>%
  transmute(
    Target     = as.character(target_label),
    Sampler    = as.character(method_label),
    `Acc.`     = sprintf("%.2f", acc_m),
    `Fast %`   = sprintf("%.0f%%", fast_m),
    `Bounce %` = sprintf("%.1f%%", bnc_m),
    SWD        = fmt_pm(swd_m, swd_s, 3),
    `Min-ESS`  = sprintf("%.1f", ess_m),
    `ESS/1kG`  = fmt_pm(ess_g_m, ess_g_s, 2),
    `Wall (ms)`= sprintf("%.1f", wall_ms)
  )

write_typst_table(
  table1_df,
  "results/tables/table1_main_bench.typ",
  align = c("left", "left", "right", "right", "right", "right", "right", "right", "right")
)

# =============================================================================
# Table 2: Exact-Start Invariance Boundary Stress Test (Median tau_stiff)
# =============================================================================

variant_labels <- c(
  "exact_reversible_guard" = "Exact Reversible Guard",
  "broken_no_rev_check"    = "Broken Guard (No Rev. Check)"
)

table2_df <- stress_df %>%
  mutate(
    target_label  = target_labels[target],
    variant_label = variant_labels[variant]
  ) %>%
  transmute(
    Target       = as.character(target_label),
    Variant      = as.character(variant_label),
    `tau_stiff`  = sprintf("%.2f", tau_stiff),
    `Fast %`     = sprintf("%.1f%%", fast_path_frac * 100),
    `Bounce %`   = sprintf("%.1f%%", boundary_bounce_rate * 100),
    SWD          = sprintf("%.3f", swd),
    `Energy Dist`= sprintf("%.4f", energy_dist),
    `Perm. p`    = sprintf("%.3f", ed_pvalue),
    `T2 Gate`    = ifelse(gate_pass & ed_pvalue >= 0.05, "PASS", "FAIL")
  )

write_typst_table(
  table2_df,
  "results/tables/table2_stress_test.typ",
  align = c("left", "left", "right", "right", "right", "right", "right", "right", "center")
)

# =============================================================================
# Figure 1: Efficiency (ESS / 1k fp64-equiv grads) & Accuracy (SWD)
# =============================================================================

fig1_data <- summary_df %>%
  select(target_label, method_label, ess_g_m, ess_g_s, swd_m, swd_s) %>%
  pivot_longer(
    cols = c(ess_g_m, swd_m),
    names_to = "metric",
    values_to = "val"
  ) %>%
  mutate(
    se = ifelse(metric == "ess_g_m", ess_g_s / sqrt(3), swd_s / sqrt(3)),
    metric_label = ifelse(
      metric == "ess_g_m",
      "ESS per 1k fp64-Equiv. Grads (higher is better)",
      "Sliced Wasserstein Distance (lower is better)"
    )
  )

p1 <- ggplot(
  summary_df,
  aes(x = target_label, y = ess_g_m, fill = method_label)
) +
  geom_col(position = position_dodge(width = 0.78), width = 0.72, alpha = 0.92) +
  geom_errorbar(
    aes(ymin = pmax(ess_g_m - ess_g_s / sqrt(3), 0.01), ymax = ess_g_m + ess_g_s / sqrt(3)),
    position = position_dodge(width = 0.78),
    width = 0.22,
    linewidth = 0.35,
    color = "#222222"
  ) +
  scale_y_log10(labels = label_number(accuracy = 0.1)) +
  scale_fill_manual(values = method_colors, name = "Sampler") +
  labs(
    title = "Sampling Efficiency Across Multiscale and Stiff Targets",
    subtitle = "Min-ESS per 1,000 fp64-equivalent gradient evaluations (mean +/- SE, 3 seeds; log scale)",
    x = NULL,
    y = "Min-ESS / 1k fp64-Equiv. Grads"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(axis.text.x = element_text(angle = 18, hjust = 1))

save_fig(p1, "results/figures/fig1_efficiency", width = 6.3, height = 3.5)

# =============================================================================
# Figure 2: Boundary Stress Test (Exact Reversible Guard vs Broken Guard)
# =============================================================================

stress_plot_df <- stress_df %>%
  mutate(
    target_label  = factor(target_labels[target], levels = unname(target_labels)),
    variant_label = factor(variant_labels[variant], levels = unname(variant_labels))
  ) %>%
  pivot_longer(
    cols = c(energy_dist, ed_pvalue),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = factor(
      ifelse(metric == "energy_dist", "Energy Distance (lower = closer to exact)", "Permutation Test p-value (alpha = 0.05)"),
      levels = c("Energy Distance (lower = closer to exact)", "Permutation Test p-value (alpha = 0.05)")
    )
  )

p2 <- ggplot(
  stress_plot_df,
  aes(x = target_label, y = value, fill = variant_label)
) +
  geom_col(position = position_dodge(width = 0.72), width = 0.65, alpha = 0.92) +
  geom_hline(
    data = data.frame(
      metric_label = factor("Permutation Test p-value (alpha = 0.05)",
                            levels = levels(stress_plot_df$metric_label)),
      yint = 0.05
    ),
    aes(yintercept = yint),
    linetype = "dashed",
    color = "#b2182b",
    linewidth = 0.55
  ) +
  facet_wrap(~metric_label, scales = "free_y", ncol = 2) +
  scale_fill_manual(
    values = c(
      "Exact Reversible Guard"       = unname(numenomics_palette["primary"]),
      "Broken Guard (No Rev. Check)" = unname(numenomics_palette["accent"])
    ),
    name = "Boundary Guard"
  ) +
  labs(
    title = "Exact-Start Invariance Stress Test at Median Stiffness Threshold",
    subtitle = "128 exact-start chains x 40 steps forcing ~35-50% fast/stiff boundary crossings",
    x = NULL,
    y = NULL
  ) +
  theme_numenomics(base_size = 9.2) +
  theme(axis.text.x = element_text(angle = 18, hjust = 1))

save_fig(p2, "results/figures/fig2_boundary_stress", width = 6.3, height = 3.3)

# =============================================================================
# Figure 3: Hyperparameter Sensitivity Plateau (tau_stiff & anchor_sigma)
# =============================================================================

sens_plot_df <- sens_df %>%
  mutate(
    tau_label = factor(paste0("p", tau_quantile), levels = c("p20", "p50", "p80", "p95")),
    sigma_label = factor(paste0(anchor_sigma_mult, "x"), levels = c("0.5x", "1x", "2x"))
  )

p3 <- ggplot(
  sens_plot_df,
  aes(x = tau_label, y = ess_per_1k_equiv_grad, color = sigma_label, group = sigma_label)
) +
  geom_line(linewidth = 0.85) +
  geom_point(aes(size = fast_path_frac * 100), alpha = 0.9) +
  scale_color_manual(
    values = c(
      "0.5x" = unname(numenomics_palette["teal"]),
      "1x"   = unname(numenomics_palette["primary"]),
      "2x"   = unname(numenomics_palette["accent"])
    ),
    name = "Anchor Width"
  ) +
  scale_size_continuous(range = c(2.0, 5.0), name = "Fast Path (%)") +
  labs(
    title = "Hyperparameter Sensitivity Plateau on Neal's Funnel (10D)",
    subtitle = "Efficiency rises smoothly with stiffness quantile while exact MH invariance preserves posterior accuracy",
    x = "Pilot Stiffness Quantile (tau_stiff)",
    y = "Min-ESS / 1k fp64-Equiv. Grads"
  ) +
  theme_numenomics(base_size = 9.5)

save_fig(p3, "results/figures/fig3_sensitivity_plateau", width = 6.0, height = 3.3)

cat("Generated figures and Typst tables successfully.\n")
