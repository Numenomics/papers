#!/usr/bin/env Rscript
# Statistical analysis, vector figure generation, and Typst table emission
# for Paper 5: CROWN-Accelerated Piecewise-Tilted OS* Exact Sampling.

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

# Escape '*' inside emitted Typst table cells (shared escape_typst leaves '*' unescaped)
write_typst_table_safe <- function(df, out_path, ...) {
  write_typst_table(df, out_path, ...)
  lines <- readLines(out_path)
  lines <- sub("inset: \\(x: 6pt, y: 4.5pt\\)", "inset: (x: 4.5pt, y: 3.0pt)", lines)
  is_body <- grepl("^  \\[", lines)
  lines[is_body] <- gsub("\\*", "\\\\*", lines[is_body])
  writeLines(lines, out_path)
  invisible(out_path)
}

# Use base grDevices::svg so SVG export works without svglite
save_fig_safe <- function(plot, path_no_ext, width = 6.2, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

# Outward rounding helpers for displayed real-arithmetic enclosures in float64
floor_dec <- function(x, digits = 2) {
  s <- 10^digits
  v <- floor(x * s) / s
  ifelse(v == 0, 0, v)
}

ceil_dec <- function(x, digits = 2) {
  s <- 10^digits
  v <- ceiling(x * s) / s
  ifelse(v == 0, 0, v)
}

fmt_interval_out <- function(lo, hi, digits_lo = 2, digits_hi = 2) {
  lo_r <- floor_dec(lo, digits_lo)
  hi_r <- ceil_dec(hi, digits_hi)
  sprintf(paste0("[%.", digits_lo, "f, %.", digits_hi, "f]"), lo_r, hi_r)
}

bench_df <- read_csv("results/bench_results.csv", show_col_types = FALSE)
conv_df  <- read_csv("results/convergence_results.csv", show_col_types = FALSE)

method_colors <- c(
  "alpha-CROWN-OS*"               = unname(numenomics_palette["teal"]),
  "CROWN-OS*"                     = unname(numenomics_palette["primary"]),
  "Unrefined CROWN-OS*"           = unname(numenomics_palette["gold"]),
  "IBP-OS*"                       = unname(numenomics_palette["accent"]),
  "alpha-CROWN-OS* (Rotated Q)"   = unname(numenomics_palette["teal"]),
  "CROWN-OS* (Rotated Q)"         = unname(numenomics_palette["gold"]),
  "CROWN-OS* (Axis-Aligned)"      = unname(numenomics_palette["primary"]),
  "IBP-OS* (Axis-Aligned)"        = unname(numenomics_palette["accent"])
)

# ---------------------------------------------------------------------------
# Figure 1: Dimensional Scaling (2D-16D Bayesian Logistic Regression)
# ---------------------------------------------------------------------------
scaling_summary <- bench_df |>
  filter(experiment == "scaling_logreg") |>
  group_by(dim, max_boxes, method) |>
  summarise(
    acc_mean   = mean(accept_rate),
    acc_sd     = sd(accept_rate),
    width_mean = mean(enclosure_width),
    dps_mean   = mean(draws_per_sec),
    log_u_mean = mean(log_z_upper_certified),
    log_l_mean = mean(log_z_lower_certified),
    viol_sum   = sum(soundness_violations),
    .groups = "drop"
  ) |>
  mutate(
    method = factor(method, levels = c("alpha-CROWN-OS*", "CROWN-OS*", "Unrefined CROWN-OS*", "IBP-OS*"))
  )

scaling_k512_summary <- bench_df |>
  filter(experiment == "scaling_logreg_k512") |>
  group_by(dim, max_boxes, method) |>
  summarise(
    acc_mean   = mean(accept_rate),
    acc_sd     = sd(accept_rate),
    width_mean = mean(enclosure_width),
    dps_mean   = mean(draws_per_sec),
    log_u_mean = mean(log_z_upper_certified),
    log_l_mean = mean(log_z_lower_certified),
    viol_sum   = sum(soundness_violations),
    .groups = "drop"
  ) |>
  mutate(
    method = factor(method, levels = c("alpha-CROWN-OS*", "CROWN-OS*", "Unrefined CROWN-OS*", "IBP-OS*"))
  )

scaling_long <- bind_rows(
  scaling_summary |>
    transmute(
      dim, method,
      panel = "Exact Acceptance Rate (%)",
      value = 100 * acc_mean
    ),
  scaling_summary |>
    transmute(
      dim, method,
      panel = "Float64 Enclosure Width (nats)",
      value = width_mean
    )
) |>
  mutate(
    panel = factor(panel, levels = c("Exact Acceptance Rate (%)", "Float64 Enclosure Width (nats)"))
  )

p1 <- ggplot(scaling_long, aes(x = dim, y = value, color = method, shape = method)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.4) +
  facet_wrap(~ panel, scales = "free_y", ncol = 2) +
  scale_x_continuous(breaks = c(2, 4, 6, 8, 10, 12, 16)) +
  scale_color_manual(values = method_colors, name = "Method") +
  scale_shape_manual(values = c(18, 16, 17, 15), name = "Method") +
  labs(
    title = "Dimensional Scaling on Bayesian Logistic Regression (2D to 16D)",
    subtitle = "\u03b1-CROWN-OS* (affine-fused Q) vs. CROWN-OS* (K = 128), Unrefined (K = 1), and IBP-OS*",
    x = "Posterior Dimension (d)",
    y = NULL
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(legend.position = "bottom")

save_fig_safe(p1, "results/figures/fig1_scaling_logreg", width = 6.5, height = 3.2)

# ---------------------------------------------------------------------------
# Figure 2: Certified Evidence Enclosure Convergence vs Box Count K
# ---------------------------------------------------------------------------
target_labels <- c(
  "logreg_4d"       = "Logistic Regression (4D)",
  "student_t_reg_4d" = "Student-t Regression (4D)",
  "gmm_2mode_4d"    = "2-Mode GMM Likelihood (4D)"
)

conv_plot_df <- conv_df |>
  mutate(
    target_label = factor(target_labels[target], levels = unname(target_labels)),
    method = factor(method, levels = c("alpha-CROWN-OS*", "CROWN-OS*", "IBP-OS*"))
  )

p2 <- ggplot(conv_plot_df, aes(x = max_boxes, y = enclosure_width, color = method, linetype = method)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.2) +
  facet_wrap(~ target_label, scales = "free_y", ncol = 3) +
  scale_x_continuous(
    trans = "log2",
    breaks = c(1, 4, 16, 64, 512),
    labels = c("1", "4", "16", "64", "512")
  ) +
  scale_y_log10(labels = label_number(accuracy = 0.1)) +
  scale_color_manual(values = method_colors, name = "Method") +
  scale_linetype_manual(values = c("solid", "dotdash", "dashed"), name = "Method") +
  labs(
    title = "Evidence Enclosure Convergence Across Partition Refinement (float64)",
    subtitle = "Float64 width estimate (log U_tot - log L_tot, nats) vs. number of interior boxes K",
    x = "Number of Partition Boxes (K, log2 scale)",
    y = "Enclosure Width (nats, log10)"
  ) +
  theme_numenomics(base_size = 9.2)

save_fig_safe(p2, "results/figures/fig2_enclosure_convergence", width = 6.5, height = 3.0)

# ---------------------------------------------------------------------------
# Figure 3: Pre-Whitening Rotation Q Ablation on Correlated Posteriors
# ---------------------------------------------------------------------------
pw_summary <- bench_df |>
  filter(experiment == "prewhitening_ablation") |>
  group_by(dim, method) |>
  summarise(
    acc_mean = 100 * mean(accept_rate),
    acc_sd   = 100 * sd(accept_rate),
    dps_mean = mean(draws_per_sec),
    log_u    = mean(log_z_upper_certified),
    log_l    = mean(log_z_lower_certified),
    width_mean = mean(enclosure_width),
    viol_sum = sum(soundness_violations),
    .groups = "drop"
  ) |>
  mutate(
    dim_label = factor(paste0(dim, "D (rho = 0.85)"), levels = c("4D (rho = 0.85)", "6D (rho = 0.85)", "8D (rho = 0.85)")),
    method = factor(
      method,
      levels = c(
        "alpha-CROWN-OS* (Rotated Q)",
        "CROWN-OS* (Rotated Q)",
        "CROWN-OS* (Axis-Aligned)",
        "IBP-OS* (Axis-Aligned)"
      )
    )
  )

p3 <- ggplot(pw_summary, aes(x = dim_label, y = acc_mean, fill = method)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.70) +
  geom_text(
    aes(label = ifelse(acc_mean >= 0.05, sprintf("%.2f%%", acc_mean), "0.00%")),
    position = position_dodge(width = 0.78),
    vjust = -0.4,
    size = 2.3,
    color = "#222222"
  ) +
  scale_fill_manual(values = method_colors, name = "Method") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.18))) +
  labs(
    title = "Pre-Whitening Q & \u03b1-CROWN Ablation on Correlated Posteriors",
    subtitle = "Correlated Bayesian logistic regression (AR(1) design, \u03c1 = 0.85, K = 128); |det Q| = 1 preserves exactness",
    x = "Target Dimension & Correlation",
    y = "Exact Acceptance Rate (%)"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(legend.position = "bottom") +
  guides(fill = guide_legend(nrow = 2))

save_fig_safe(p3, "results/figures/fig3_prewhitening_ablation", width = 6.5, height = 3.6)

# ---------------------------------------------------------------------------
# Typst Tables
# ---------------------------------------------------------------------------
# Table 1: Dimensional scaling (2D-16D Logistic Regression, K=128 + 16D K=512)
t1 <- bind_rows(
  scaling_summary |> mutate(dim_str = paste0(dim, "D"), k_ord = 128),
  scaling_k512_summary |> mutate(dim_str = paste0(dim, "D (K=512)"), k_ord = 512)
) |>
  arrange(dim, k_ord, method) |>
  transmute(
    Dim = dim_str,
    Method = as.character(method),
    `Accept (%)` = sprintf("%.2f", 100 * acc_mean),
    `[log L, log U]` = fmt_interval_out(log_l_mean, log_u_mean, 2, 2),
    `Width` = sprintf("%.2f", width_mean),
    `Draws/s` = sprintf("%.1f", dps_mean),
    `Viol.` = as.character(viol_sum)
  )

write_typst_table_safe(
  t1,
  "results/tables/table_scaling.typ",
  align = c("left", "left", "right", "right", "right", "right", "right")
)

# Table 2: Non-log-concave & nonlinear benchmarks
bench_target_labels <- c(
  "gmm_2mode_4d"     = "2-Mode GMM (4D)",
  "student_t_reg_4d" = "Student-t Reg. (4D)",
  "bnn_tanh_7d"      = "tanh BNN (7D)",
  "bnn_relu_7d"      = "ReLU BNN (7D)"
)

t2 <- bench_df |>
  filter(experiment == "model_zoo") |>
  group_by(target, dim, method, max_boxes) |>
  summarise(
    acc_mean   = mean(accept_rate),
    width_mean = mean(enclosure_width),
    log_l_mean = mean(log_z_lower_certified),
    log_u_mean = mean(log_z_upper_certified),
    dps_mean   = mean(draws_per_sec),
    viol_sum   = sum(soundness_violations),
    .groups = "drop"
  ) |>
  mutate(
    target_order = match(target, names(bench_target_labels)),
    k_group = ifelse(max_boxes == 1, ifelse(dim == 7, 256, 128), max_boxes),
    method = factor(method, levels = c("alpha-CROWN-OS*", "CROWN-OS*", "Unrefined CROWN-OS*", "IBP-OS*"))
  ) |>
  arrange(target_order, k_group, method) |>
  transmute(
    Target = bench_target_labels[target],
    Method = as.character(method),
    K = as.character(max_boxes),
    `Accept (%)` = sprintf("%.2f", 100 * acc_mean),
    `[log L, log U]` = fmt_interval_out(log_l_mean, log_u_mean, 1, 2),
    `Width` = sprintf("%.1f", width_mean),
    `Viol.` = as.character(viol_sum)
  )

write_typst_table_safe(
  t2,
  "results/tables/table_model_zoo.typ",
  align = c("left", "left", "right", "right", "right", "right", "right")
)

# Table 3: Pre-whitening rotation Q ablation
t3 <- pw_summary |>
  arrange(dim, method) |>
  transmute(
    Dim = paste0(dim, "D"),
    Method = as.character(method),
    `Accept (%)` = sprintf("%.2f", acc_mean),
    `log U_tot` = sprintf("%.2f", ceil_dec(log_u, 2)),
    `Width` = sprintf("%.2f", width_mean),
    `Draws/s` = sprintf("%.1f", dps_mean),
    `Viol.` = as.character(viol_sum)
  )

write_typst_table_safe(
  t3,
  "results/tables/table_prewhitening.typ",
  align = c("left", "left", "right", "right", "right", "right", "right")
)

# Table 4: SOTA reference points (BlackJAX NUTS / SMC) & posteriordb validation
if (file.exists("results/sota_posteriordb.csv")) {
  sota_df <- read_csv("results/sota_posteriordb.csv", show_col_types = FALSE)

  target_order <- c(
    "logreg_4d", "logreg_12d", "gmm_4d_2mode",
    "student_t_4d", "bnn_7d_tanh", "posteriordb_blr"
  )
  method_order <- c(
    "alpha-CROWN-OS*",
    "BlackJAX NUTS",
    "BlackJAX NUTS (QR)",
    "BlackJAX SMC",
    "BlackJAX SMC (QR)"
  )

  t4 <- sota_df |>
    mutate(
      t_ord = match(target, target_order),
      m_ord = match(method, method_order),
      is_nuts = grepl("^BlackJAX NUTS", method),
      is_smc  = grepl("^BlackJAX SMC", method),
      guarantee = case_when(
        method == "alpha-CROWN-OS*" ~ "Exact (fp64)",
        is_nuts                     ~ "Asymp. MCMC",
        TRUE                        ~ "Asymp. SMC"
      ),
      ess_str = case_when(
        is_smc ~ sprintf("%.0f/%.0f", smc_weight_ess, n_draws_or_ess),
        TRUE   ~ sprintf("%.0f", n_draws_or_ess)
      ),
      ev_str = case_when(
        method == "alpha-CROWN-OS*" ~ fmt_interval_out(log_z_lower, log_z_upper, 2, 2),
        is_nuts                     ~ "--",
        TRUE                        ~ sprintf("%.2f (est.)", log_z_hat)
      ),
      viol_int = ifelse(!is.na(soundness_violations), as.integer(soundness_violations), 0L),
      diag_str = case_when(
        target == "posteriordb_blr" & method == "alpha-CROWN-OS*" ~ sprintf("z=%.2f, %d viol.", max_mean_z, viol_int),
        target == "posteriordb_blr" & is_nuts                     ~ sprintf("z=%.2f, Rhat=%.2f", max_mean_z, max_rhat),
        target == "posteriordb_blr" & is_smc                      ~ sprintf("z=%.2f", max_mean_z),
        target == "gmm_4d_2mode" & method == "alpha-CROWN-OS*"    ~ sprintf("m1=%.2f, %d viol.", mode1_frac, viol_int),
        target == "gmm_4d_2mode" & is_nuts                        ~ sprintf("m1=%.2f, Rhat=%.2f", mode1_frac, max_rhat),
        target == "gmm_4d_2mode" & is_smc                         ~ sprintf("m1=%.2f", mode1_frac),
        method == "alpha-CROWN-OS*"                               ~ sprintf("%.1f%%, %d viol.", 100 * accept_rate, viol_int),
        is_nuts                                                   ~ sprintf("Rhat=%.2f", max_rhat),
        TRUE                                                      ~ "stoch. only"
      ),
      time_str = sprintf("%.1f", wall_s)
    ) |>
    arrange(t_ord, m_ord) |>
    transmute(
      Target = target_label,
      Method = method,
      Guarantee = guarantee,
      `ESS / n` = ess_str,
      `log Z / [log L, log U]` = ev_str,
      `Diag. / Err.` = diag_str,
      `Time (s)` = time_str
    )

  write_typst_table_safe(
    t4,
    "results/tables/table_sota_posteriordb.typ",
    align = c("left", "left", "left", "right", "right", "right", "right")
  )
}

cat("R analysis complete: generated 3 figures (.svg/.pdf) and 4 Typst tables.\n")
