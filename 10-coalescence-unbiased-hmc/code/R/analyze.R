# R analysis script for Paper 10: Coalescence Engineering for Unbiased Parallel HMC.
# Reads CSV outputs from results/ and generates vector figures (SVG + PDF) and Typst tables.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(scales)
})

source("../shared/R/theme_numenomics.R")
source("../shared/R/typst_tables.R")

# Use base grDevices::svg so SVG export works without requiring svglite
save_paper_fig <- function(plot, path_no_ext, width = 6.2, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

res_dir <- "results"
fig_dir <- file.path(res_dir, "figures")
tab_dir <- file.path(res_dir, "tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)

summary_df <- read_csv(file.path(res_dir, "benchmark_summary.csv"), show_col_types = FALSE)
tau_df     <- read_csv(file.path(res_dir, "meeting_times.csv"), show_col_types = FALSE)
scaling_df <- read_csv(file.path(res_dir, "rmse_scaling.csv"), show_col_types = FALSE)
multi_df   <- read_csv(file.path(res_dir, "multimodal_failure.csv"), show_col_types = FALSE)
qtm_df     <- read_csv(file.path(res_dir, "qtm_curved_valleys.csv"), show_col_types = FALSE)

method_levels <- c(
  "CE-HMC (L=1)",
  "CE-HMC (L-lag)",
  "QTM-CE-HMC (L=1)",
  "QTM-CE-HMC (L-lag)",
  "Iso-CHMC",
  "HJ19 (HMC+RWMH)"
)
method_colors <- c(
  "CE-HMC (L=1)"       = unname(numenomics_palette["primary"]),
  "CE-HMC (L-lag)"     = unname(numenomics_palette["teal"]),
  "QTM-CE-HMC (L=1)"   = unname(numenomics_palette["purple"]),
  "QTM-CE-HMC (L-lag)" = unname(numenomics_palette["magenta"]),
  "Iso-CHMC"           = unname(numenomics_palette["gold"]),
  "HJ19 (HMC+RWMH)"    = unname(numenomics_palette["accent"])
)

# ------------------------------------------------------------------------------
# Figure 1: Meeting-Time ECDFs across 6 key targets
# ------------------------------------------------------------------------------
ecdf_targets <- c(
  "gauss_20d", "gauss_50d", "rosenbrock_10d",
  "bodyfat_15d", "linespots_ncp_47d", "linespots_cp_47d"
)

tau_sub <- tau_df %>%
  filter(target %in% ecdf_targets, method %in% method_levels) %>%
  mutate(
    method = factor(method, levels = method_levels),
    target_label = factor(
      target_label,
      levels = unique(summary_df$target_label[match(ecdf_targets, summary_df$target)])
    )
  )

# Compute right-censored ECDF manually so uncapped pairs plateau at met_rate
ecdf_pts <- tau_sub %>%
  group_by(target_label, method) %>%
  arrange(tau, .by_group = TRUE) %>%
  mutate(
    n_tot = n(),
    cum_met = cumsum(met) / n_tot
  ) %>%
  ungroup()

p_ecdf <- ggplot(ecdf_pts, aes(x = tau, y = cum_met, color = method)) +
  geom_step(linewidth = 0.85, alpha = 0.92) +
  facet_wrap(~ target_label, ncol = 3, scales = "free_x") +
  scale_x_log10(labels = label_number(accuracy = 1)) +
  scale_y_continuous(limits = c(0, 1.02), labels = percent_format(accuracy = 1)) +
  scale_color_manual(values = method_colors) +
  labs(
    title = "Meeting-Time Empirical CDFs Across Synthetic and Real-World Targets",
    subtitle = "Right-censored at safety cap; higher curves indicate faster exact coalescence",
    x = "Meeting time (steps, log scale)",
    y = "Fraction coalesced",
    color = "Kernel"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 2))

save_paper_fig(p_ecdf, file.path(fig_dir, "fig_meeting_ecdf"), width = 6.9, height = 4.4)

# ------------------------------------------------------------------------------
# Figure 2: Iconic O(1/sqrt(R)) Unbiased Scaling vs Biased Parallel Plateau
# ------------------------------------------------------------------------------
scale_levels <- c(
  "CE-HMC (L=1)", "CE-HMC (L-lag)",
  "Biased Short-Chain HMC", "Biased Short-Chain NUTS"
)
scale_colors <- c(
  "CE-HMC (L=1)"            = unname(numenomics_palette["primary"]),
  "CE-HMC (L-lag)"          = unname(numenomics_palette["teal"]),
  "Biased Short-Chain HMC"  = unname(numenomics_palette["accent"]),
  "Biased Short-Chain NUTS" = unname(numenomics_palette["purple"])
)
scale_linetypes <- c(
  "CE-HMC (L=1)"            = "solid",
  "CE-HMC (L-lag)"          = "solid",
  "Biased Short-Chain HMC"  = "dashed",
  "Biased Short-Chain NUTS" = "dotdash"
)

scaling_plot_df <- scaling_df %>%
  mutate(
    method = factor(method, levels = scale_levels),
    lo = pmax(rmse_mean - rmse_sd, 1e-4),
    hi = rmse_mean + rmse_sd
  )

# Reference O(1/sqrt(R)) line anchored at CE-HMC (L=1) at R = 4 for each target
ref_lines <- scaling_plot_df %>%
  filter(method == "CE-HMC (L=1)", R == min(R)) %>%
  select(target_label, R0 = R, rmse0 = rmse_mean) %>%
  tidyr::crossing(R = sort(unique(scaling_plot_df$R))) %>%
  mutate(ref_rmse = rmse0 * sqrt(R0 / R))

p_scaling <- ggplot(scaling_plot_df, aes(x = R, y = rmse_mean, color = method, fill = method)) +
  geom_line(
    data = ref_lines,
    aes(x = R, y = ref_rmse),
    inherit.aes = FALSE,
    color = "#666666",
    linetype = "dotted",
    linewidth = 0.7
  ) +
  geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.14, color = NA) +
  geom_line(aes(linetype = method), linewidth = 0.9) +
  geom_point(size = 1.8) +
  facet_wrap(~ target_label, ncol = 2, scales = "free_y") +
  scale_x_log10(breaks = c(4, 16, 64, 256, 512)) +
  scale_y_log10(labels = label_number()) +
  scale_color_manual(values = scale_colors) +
  scale_fill_manual(values = scale_colors) +
  scale_linetype_manual(values = scale_linetypes) +
  labs(
    title = "Error by replicate count under shifted initialization",
    subtitle = "Dotted line: 1/sqrt(R). Ribbons: +/- 1 SD across 40 bootstrap resamples.",
    x = "Parallel replicates R (log scale)",
    y = "Mean standardized RMSE (log scale)",
    color = "Sampler",
    fill = "Sampler",
    linetype = "Sampler"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 2), fill = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2))

save_paper_fig(p_scaling, file.path(fig_dir, "fig_rmse_scaling"), width = 6.6, height = 3.8)

# ------------------------------------------------------------------------------
# Figure 3: Median & 90th-Percentile Meeting Time Comparison Across All 9 Targets
# ------------------------------------------------------------------------------
sum_plot <- summary_df %>%
  filter(method %in% method_levels) %>%
  mutate(
    method = factor(method, levels = method_levels),
    target_label = factor(target_label, levels = rev(unique(summary_df$target_label)))
  )

p_tau_bar <- ggplot(sum_plot, aes(x = target_label, y = tau_50, color = method)) +
  geom_pointrange(
    aes(ymin = tau_50, ymax = tau_90),
    position = position_dodge(width = 0.72),
    linewidth = 0.7,
    size = 0.50
  ) +
  coord_flip() +
  scale_y_log10(labels = label_number(accuracy = 1)) +
  scale_color_manual(values = method_colors) +
  labs(
    title = "Meeting times on nine targets",
    subtitle = "Points show median meeting time; upper whiskers show 90th percentile (log scale)",
    x = NULL,
    y = "Meeting time tau (steps, log scale)",
    color = "Kernel"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 2))

save_paper_fig(p_tau_bar, file.path(fig_dir, "fig_meeting_summary"), width = 6.6, height = 4.6)

# ------------------------------------------------------------------------------
# Figure 4: Honest Failure Mode - Multimodal Separation Sweep
# ------------------------------------------------------------------------------
multi_long <- multi_df %>%
  pivot_longer(cols = c(tau_50, tau_90), names_to = "quantile", values_to = "tau") %>%
  mutate(
    quantile = recode(quantile, tau_50 = "Median (tau_50)", tau_90 = "90th pct (tau_90)")
  )

p_multi <- ggplot(multi_long, aes(x = mode_distance, y = tau, color = quantile)) +
  geom_line(linewidth = 0.95) +
  geom_point(size = 2.2) +
  geom_text(
    data = multi_df,
    aes(x = mode_distance, y = tau_90 * 1.25, label = sprintf("%.0f%% met", met_rate * 100)),
    inherit.aes = FALSE,
    size = 2.8,
    color = "#333333"
  ) +
  scale_y_log10(labels = label_number(accuracy = 1), expand = expansion(mult = c(0.08, 0.22))) +
  scale_color_manual(values = c(
    "Median (tau_50)"   = unname(numenomics_palette["primary"]),
    "90th pct (tau_90)" = unname(numenomics_palette["accent"])
  )) +
  labs(
    title = "Failure Mode: Rapid Coalescence Deterioration Under Multimodal Separation",
    subtitle = "2D symmetric Gaussian mixture; labels show fraction coalesced before cap (2000 steps)",
    x = "Euclidean distance between mode centers",
    y = "Meeting time tau (steps, log scale)",
    color = "Quantile"
  ) +
  theme_numenomics(base_size = 9.5)

save_paper_fig(p_multi, file.path(fig_dir, "fig_multimodal_failure"), width = 6.0, height = 3.4)

# ------------------------------------------------------------------------------
# Typst Tables
# ------------------------------------------------------------------------------
fmt_tau <- function(val, censored, above_cap, cap) {
  ifelse(
    above_cap == 1,
    sprintf(">%d", cap),
    ifelse(censored == 1, sprintf(">=%.1f", val), sprintf("%.1f", val))
  )
}

tab_main <- summary_df %>%
  transmute(
    Target = sub("k=1e4", "κ=10⁴", target_label, fixed = TRUE),
    Method = sub("L-lag", "L=10", method, fixed = TRUE),
    `tau_50` = fmt_tau(tau_50, tau_50_censored, tau_50_above_cap, safety_cap),
    `tau_90` = fmt_tau(tau_90, tau_90_censored, tau_90_above_cap, safety_cap),
    `tau_99` = fmt_tau(tau_99, tau_99_censored, tau_99_above_cap, safety_cap),
    `Met (%)` = sprintf("%.1f%%", met_rate * 100),
    `Grads` = ifelse(met_rate < 1.0, sprintf("%.0f\u2020", mean_grad_evals), sprintf("%.0f", mean_grad_evals)),
    `RMSE` = ifelse(met_rate < 1.0, sprintf("%.4f\u2020", rmse_std), sprintf("%.4f", rmse_std)),
    `Max |z|` = sprintf("%.2f", max_z)
  )

# Fit all 40 rows and their caption on a letter page.
write_main_table <- function(df, out_path, ...) {
  write_typst_table(df, out_path, ...)
  lines <- readLines(out_path)
  lines[startsWith(lines, "  inset:")] <- "  inset: (x: 2pt, y: 1.6pt),"
  writeLines(lines, out_path)
}

write_main_table(
  tab_main,
  file.path(tab_dir, "tab_main_benchmark.typ"),
  col_names = c("Target", "Method", "τ₅₀", "τ₉₀", "τ₉₉", "Met (%)", "Grads", "RMSE", "Max |z|"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right", "right")
)

tab_scale <- scaling_df %>%
  filter(R %in% c(4, 64, 512)) %>%
  select(target_label, method, R, rmse_of_mse, mean_grad_evals_per_rep) %>%
  pivot_wider(
    names_from = R,
    values_from = rmse_of_mse,
    names_prefix = "R"
  ) %>%
  mutate(
    Ratio = R4 / pmax(R512, 1e-9)
  ) %>%
  transmute(
    Target = sub("k=1e4", "κ=10⁴", target_label, fixed = TRUE),
    Sampler = method,
    `Grads` = sprintf("%.0f", mean_grad_evals_per_rep),
    `RMSE (R=4)` = sprintf("%.4f", R4),
    `RMSE (R=64)` = sprintf("%.4f", R64),
    `RMSE (R=512)` = sprintf("%.4f", R512),
    `Gain (4->512)` = sprintf("%.2fx", Ratio)
  )

write_typst_table(
  tab_scale,
  file.path(tab_dir, "tab_scaling_summary.typ"),
  col_names = c("Target", "Sampler", "Grads", "RMSE (R=4)", "RMSE (R=64)", "RMSE (R=512)", "Gain (4->512)"),
  align = c("left", "left", "right", "right", "right", "right", "right")
)

tab_multi <- multi_df %>%
  transmute(
    `delta` = sprintf("%.1f", delta),
    `Mode Dist.` = sprintf("%.2f", mode_distance),
    `tau_50` = fmt_tau(tau_50, tau_50_censored, tau_50_above_cap, safety_cap),
    `tau_90` = fmt_tau(tau_90, tau_90_censored, tau_90_above_cap, safety_cap),
    `Mean min(tau,C)` = sprintf("%.1f", tau_mean_capped),
    `Same Met (med)` = sprintf("%d/%d (%.1f)", n_same_met, n_same_mode, tau_50_same),
    `Opp. Met` = sprintf("%d/%d", n_opp_met, n_opp_mode),
    `Met (%)` = sprintf("%.1f%%", met_rate * 100)
  )

write_typst_table(
  tab_multi,
  file.path(tab_dir, "tab_multimodal_failure.typ"),
  col_names = c("δ", "Mode Dist.", "τ₅₀", "τ₉₀", "Mean min(τ,C)", "Same Met (med)", "Opp. Met", "Met (%)"),
  align = c("right", "right", "right", "right", "right", "right", "right", "right")
)

tab_qtm <- qtm_df %>%
  transmute(
    Suite = suite,
    Method = sub("L-lag", "L=10", method, fixed = TRUE),
    R = sprintf("%d", n_replicates),
    `tau_50` = fmt_tau(tau_50, tau_50_censored, tau_50_above_cap, safety_cap),
    `tau_90` = fmt_tau(tau_90, tau_90_censored, tau_90_above_cap, safety_cap),
    `tau_99` = fmt_tau(tau_99, tau_99_censored, tau_99_above_cap, safety_cap),
    `Met (%)` = sprintf("%.1f%%", met_rate * 100),
    `Grads` = ifelse(met_rate < 1.0, sprintf("%.0f\u2020", mean_grad_evals), sprintf("%.0f", mean_grad_evals)),
    `RMSE` = ifelse(met_rate < 1.0, sprintf("%.4f\u2020", rmse_std), sprintf("%.4f", rmse_std)),
    `Rep. Var` = sprintf("%.3f", rep_var_std),
    `Max |z|` = sprintf("%.2f", max_z)
  )

write_typst_table(
  tab_qtm,
  file.path(tab_dir, "tab_qtm_valleys.typ"),
  col_names = c("Suite", "Method", "R", "τ₅₀", "τ₉₀", "τ₉₉", "Met (%)", "Grads", "RMSE", "Rep. Var", "Max |z|"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right", "right", "right", "right")
)

cat("R analysis complete: generated 4 figures and 4 Typst tables.\n")
