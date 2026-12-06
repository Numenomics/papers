# R analysis pipeline for Paper 8:
# Exact-Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization.
# Reads results/bench_runs.csv and results/bench_summary.csv, and emits vector
# figures (SVG + PDF) and Typst table fragments.

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(scales)
  library(tidyr)
  library(readr)
})

source("../shared/R/theme_numenomics.R")
source("../shared/R/typst_tables.R")

save_fig_vec <- function(plot, path_no_ext, width = 6.2, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

runs <- read_csv("results/bench_runs.csv", show_col_types = FALSE)
summ <- read_csv("results/bench_summary.csv", show_col_types = FALSE)

target_order <- c(
  "Linear-Gaussian (d=52)",
  "Poisson GLMM (d=42)",
  "Poisson GLMM (d=202)",
  "Eight Schools (Centered, d=10)",
  "Eight Schools (Non-Centered, d=10)",
  "Bayesian Linear Reg. (d=6)",
  "Linespots Beta GLMM (d=47)"
)

method_order <- c(
  "Polished INLA",
  "Unpolished INLA",
  "BlackJAX NUTS",
  "Pathfinder (8-path)"
)

method_colors <- c(
  "Polished INLA"       = unname(numenomics_palette["primary"]),
  "Unpolished INLA"     = unname(numenomics_palette["teal"]),
  "BlackJAX NUTS"       = unname(numenomics_palette["accent"]),
  "Pathfinder (8-path)" = unname(numenomics_palette["slate"])
)

summ <- summ %>%
  mutate(
    target_label = factor(target_label, levels = rev(target_order)),
    method = factor(method, levels = method_order)
  )

runs <- runs %>%
  mutate(
    target_label = factor(target_label, levels = rev(target_order)),
    method = factor(method, levels = method_order)
  )

# --------------------------------------------------------------------------- #
# Figure 1: Standardized Mean Error & PSIS Pareto k-hat across all 6 targets
# --------------------------------------------------------------------------- #

df_acc <- summ %>%
  mutate(
    err_mean = ifelse(method == "Polished INLA", rms_mean_z_stein_mean, rms_mean_z_mean),
    err_sd   = ifelse(method == "Polished INLA", rms_mean_z_stein_sd, rms_mean_z_sd),
    err_lo   = pmax(err_mean - err_sd, 1e-4),
    err_hi   = err_mean + err_sd
  )

p_acc <- ggplot(df_acc, aes(x = err_mean, y = target_label, color = method, shape = method)) +
  geom_errorbar(
    aes(xmin = err_lo, xmax = err_hi),
    width = 0.22,
    orientation = "y",
    position = position_dodge(width = 0.58),
    linewidth = 0.55
  ) +
  geom_point(size = 2.6, position = position_dodge(width = 0.58)) +
  scale_x_log10(
    breaks = c(0.01, 0.03, 0.1, 0.3, 1.0, 3.0),
    labels = c("0.01", "0.03", "0.10", "0.30", "1.0", "3.0")
  ) +
  scale_color_manual(values = method_colors, name = "Method") +
  scale_shape_manual(values = c(16, 17, 15, 18), name = "Method") +
  labs(
    title = "Posterior Mean Accuracy Across Seven Benchmarks",
    subtitle = "RMS standardized mean error (log scale; mean +/- 1 SD over 3 seeds; Stein CV on unconstrained targets, PSIS on posteriordb)",
    x = "RMS Standardized Mean Error (log scale)",
    y = NULL
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(legend.position = "bottom")

save_fig_vec(p_acc, "results/figures/fig_accuracy_overview", width = 6.4, height = 4.0)

# Figure 1B: PSIS Pareto k-hat diagnostic comparison (Polished INLA vs Pathfinder)
df_k <- summ %>%
  filter(method %in% c("Polished INLA", "Pathfinder (8-path)")) %>%
  mutate(
    k_lo = pareto_k_mean - pareto_k_sd,
    k_hi = pareto_k_mean + pareto_k_sd
  )

p_k <- ggplot(df_k, aes(x = pareto_k_mean, y = target_label, color = method, shape = method)) +
  geom_vline(xintercept = 0.5, linetype = "dotted", color = "#1b9e77", linewidth = 0.6) +
  geom_vline(xintercept = 0.7, linetype = "dashed", color = "#d95f02", linewidth = 0.7) +
  geom_errorbar(
    aes(xmin = k_lo, xmax = k_hi),
    width = 0.22,
    orientation = "y",
    position = position_dodge(width = 0.45),
    linewidth = 0.55
  ) +
  geom_point(size = 2.8, position = position_dodge(width = 0.45)) +
  annotate("text", x = 0.45, y = 0.62, label = "k = 0.5 (finite-var)", color = "#1b9e77", size = 2.6, hjust = 1) +
  annotate("text", x = 0.75, y = 0.62, label = "k = 0.7 (IMH gate)", color = "#d95f02", size = 2.6, hjust = 0) +
  scale_color_manual(values = method_colors[c("Polished INLA", "Pathfinder (8-path)")], name = "Method") +
  scale_shape_manual(values = c(16, 18), name = "Method") +
  labs(
    title = "PSIS Pareto k-hat Diagnostics Across Seven Benchmarks",
    subtitle = "Empirical tail index (mean +/- 1 SD over 3 seeds): k = 0.5 finite-variance threshold vs. k = 0.7 IMH policy gate",
    x = "PSIS Pareto k-hat (lower is better)",
    y = NULL
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(legend.position = "bottom")

save_fig_vec(p_k, "results/figures/fig_pareto_k", width = 6.4, height = 3.8)

# --------------------------------------------------------------------------- #
# Figure 2: Exact Polishing & Stein CV Ablation on Exact-Truth Targets
# --------------------------------------------------------------------------- #

exact_targets <- c("Linear-Gaussian (d=52)", "Poisson GLMM (d=42)", "Poisson GLMM (d=202)")
df_ab_lz <- summ %>%
  filter(as.character(target_label) %in% exact_targets, !is.na(log_z_err_mean)) %>%
  mutate(target_label = factor(as.character(target_label), levels = exact_targets))

pois_unp_lz <- summ %>% filter(target == "poisson_glmm_d202", method == "Unpolished INLA") %>% pull(log_z_err_mean)
pois_pol_lz <- summ %>% filter(target == "poisson_glmm_d202", method == "Polished INLA") %>% pull(log_z_err_mean)
pois_lz_ratio <- pois_unp_lz / pmax(pois_pol_lz, 1e-9)

p_lz <- ggplot(df_ab_lz, aes(x = method, y = log_z_err_mean, fill = method)) +
  geom_col(width = 0.62, alpha = 0.9) +
  geom_errorbar(
    aes(ymin = pmax(log_z_err_mean - log_z_err_sd, 1e-4), ymax = log_z_err_mean + log_z_err_sd),
    width = 0.18,
    linewidth = 0.5
  ) +
  facet_wrap(~target_label, scales = "free_y", nrow = 1) +
  scale_y_log10(labels = label_number(accuracy = 0.001)) +
  scale_fill_manual(values = method_colors, guide = "none") +
  labs(
    title = "Marginal Likelihood Error Against Exact Ground Truth",
    subtitle = sprintf("Full joint polishing cuts Poisson (d=202) |d log Z| by %.1fx (%.3f to %.3f nats)", pois_lz_ratio, pois_unp_lz, pois_pol_lz),
    x = NULL,
    y = "|log Z_hat - log Z*| (log scale)"
  ) +
  theme_numenomics(base_size = 9.0) +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))

save_fig_vec(p_lz, "results/figures/fig_logz_ablation", width = 6.8, height = 3.4)

# Figure 2B: Stein CV variance reduction & polishing ablation on mean error
df_stein <- bind_rows(
  summ %>%
    filter(as.character(target_label) %in% exact_targets, method == "Unpolished INLA") %>%
    transmute(target_label = as.character(target_label), variant = "Unpolished INLA", err = rms_mean_z_mean, sd = rms_mean_z_sd),
  summ %>%
    filter(as.character(target_label) %in% exact_targets, method == "Polished INLA") %>%
    transmute(target_label = as.character(target_label), variant = "Polished INLA (raw)", err = rms_mean_z_mean, sd = rms_mean_z_sd),
  summ %>%
    filter(as.character(target_label) %in% exact_targets, method == "Polished INLA") %>%
    transmute(target_label = as.character(target_label), variant = "Polished INLA (+Stein CV)", err = rms_mean_z_stein_mean, sd = rms_mean_z_stein_sd),
  summ %>%
    filter(as.character(target_label) %in% exact_targets, method == "BlackJAX NUTS") %>%
    transmute(target_label = as.character(target_label), variant = "BlackJAX NUTS", err = rms_mean_z_mean, sd = rms_mean_z_sd)
) %>%
  mutate(
    target_label = factor(target_label, levels = exact_targets),
    variant = factor(variant, levels = c("Unpolished INLA", "Polished INLA (raw)", "Polished INLA (+Stein CV)", "BlackJAX NUTS"))
  )

variant_cols <- c(
  "Unpolished INLA"           = unname(numenomics_palette["teal"]),
  "Polished INLA (raw)"       = unname(numenomics_palette["light"]),
  "Polished INLA (+Stein CV)" = unname(numenomics_palette["primary"]),
  "BlackJAX NUTS"             = unname(numenomics_palette["accent"])
)

lg_raw_m <- summ %>% filter(target == "linear_gaussian_d52", method == "Polished INLA") %>% pull(rms_mean_z_mean)
lg_st_m  <- summ %>% filter(target == "linear_gaussian_d52", method == "Polished INLA") %>% pull(rms_mean_z_stein_mean)
p_unp_m  <- summ %>% filter(target == "poisson_glmm_d42", method == "Unpolished INLA") %>% pull(rms_mean_z_mean)
p_st_m   <- summ %>% filter(target == "poisson_glmm_d42", method == "Polished INLA") %>% pull(rms_mean_z_stein_mean)

p_stein <- ggplot(df_stein, aes(x = variant, y = err, fill = variant)) +
  geom_col(width = 0.62, alpha = 0.92) +
  geom_errorbar(
    aes(ymin = pmax(err - sd, 0), ymax = err + sd),
    width = 0.18,
    linewidth = 0.5
  ) +
  facet_wrap(~target_label, scales = "free_y", nrow = 1) +
  scale_fill_manual(values = variant_cols, guide = "none") +
  labs(
    title = "Joint Polishing and Stein Control Variates on Exact-Truth Targets",
    subtitle = sprintf(
      "Empirical error reduction: Linear-Gaussian %.1fx (%.3f to %.3f); Poisson (d=42) %.1fx (%.3f to %.3f)",
      lg_raw_m / pmax(lg_st_m, 1e-9), lg_raw_m, lg_st_m,
      p_unp_m / pmax(p_st_m, 1e-9), p_unp_m, p_st_m
    ),
    x = NULL,
    y = "RMS Standardized Mean Error"
  ) +
  theme_numenomics(base_size = 8.8) +
  theme(axis.text.x = element_text(angle = 22, hjust = 1))

save_fig_vec(p_stein, "results/figures/fig_stein_ablation", width = 6.8, height = 3.5)

# --------------------------------------------------------------------------- #
# Figure 3: Matched-Observable Accuracy & Synchronized Wall-Clock Time
# --------------------------------------------------------------------------- #

df_eff_long <- summ %>%
  filter(method %in% c("Polished INLA", "BlackJAX NUTS")) %>%
  mutate(
    target_label = factor(as.character(target_label), levels = rev(target_order)),
    mean_err_val = ifelse(method == "Polished INLA", rms_mean_z_stein_mean, rms_mean_z_mean),
    mean_err_sd  = ifelse(method == "Polished INLA", rms_mean_z_stein_sd, rms_mean_z_sd)
  ) %>%
  select(target_label, method, mean_err_val, mean_err_sd, wall_s_mean, wall_s_sd)

df_eff_panel <- bind_rows(
  df_eff_long %>%
    transmute(
      target_label,
      method,
      metric = "Synchronized Wall Time (s, cold start)",
      val = wall_s_mean,
      sd = wall_s_sd
    ),
  df_eff_long %>%
    transmute(
      target_label,
      method,
      metric = "RMS Standardized Mean Error",
      val = mean_err_val,
      sd = mean_err_sd
    )
) %>%
  mutate(
    metric = factor(metric, levels = c("Synchronized Wall Time (s, cold start)", "RMS Standardized Mean Error"))
  )

p_eff <- ggplot(df_eff_panel, aes(x = val, y = target_label, fill = method)) +
  geom_col(position = position_dodge(width = 0.68), width = 0.60, alpha = 0.92) +
  geom_errorbar(
    aes(xmin = pmax(val - sd, 0), xmax = val + sd),
    width = 0.22,
    orientation = "y",
    position = position_dodge(width = 0.68),
    linewidth = 0.45
  ) +
  facet_wrap(~metric, scales = "free_x") +
  scale_fill_manual(values = method_colors[c("Polished INLA", "BlackJAX NUTS")], name = "Method") +
  labs(
    title = "Matched-Observable Accuracy and Synchronized Wall-Clock Time",
    subtitle = "Cold-start end-to-end wall time (including JIT and diagnostics) vs. posterior mean error (mean +/- 1 SD, 3 seeds)",
    x = NULL,
    y = NULL
  ) +
  theme_numenomics(base_size = 9.0) +
  theme(legend.position = "bottom")

save_fig_vec(p_eff, "results/figures/fig_efficiency", width = 6.8, height = 4.0)

# --------------------------------------------------------------------------- #
# Typst Tables
# --------------------------------------------------------------------------- #

# Table 1: Main benchmark summary across all 6 targets x 4 methods
fmt_opt <- function(m, s, digits = 3) {
  ifelse(is.na(m), "--", sprintf(paste0("%.", digits, "f +/- %.", digits, "f"), m, s))
}

tab1 <- summ %>%
  mutate(
    target_ord = match(as.character(target_label), target_order),
    method_ord = match(as.character(method), method_order)
  ) %>%
  arrange(target_ord, method_ord) %>%
  mutate(
    mean_err_val = ifelse(method == "Polished INLA", rms_mean_z_stein_mean, rms_mean_z_mean),
    mean_err_sd  = ifelse(method == "Polished INLA", rms_mean_z_stein_sd, rms_mean_z_sd),
    Target = as.character(target_label),
    Method = case_when(
      method == "Polished INLA" & mean_estimator == "Stein CV" ~ "Polished INLA (Stein)",
      method == "Polished INLA" ~ "Polished INLA (PSIS)",
      TRUE ~ as.character(method)
    ),
    `Mean z-Err` = fmt_opt(mean_err_val, mean_err_sd, 3),
    `SD Rel. Err` = fmt_opt(rms_sd_rel_err_mean, rms_sd_rel_err_sd, 3),
    `|d log Z|` = fmt_opt(log_z_err_mean, log_z_err_sd, 3),
    `Pareto k` = ifelse(is.na(pareto_k_mean), "--", sprintf("%.2f", pareto_k_mean)),
    `Evals (k)` = ifelse(
      is.na(total_evals_mean),
      sprintf("%.1f + fit", logp_evals_mean / 1000.0),
      sprintf("%.1f", total_evals_mean / 1000.0)
    ),
    `Wall (s)` = sprintf("%.1f", wall_s_mean)
  ) %>%
  select(Target, Method, `Mean z-Err`, `SD Rel. Err`, `|d log Z|`, `Pareto k`, `Evals (k)`, `Wall (s)`)

write_typst_table(
  tab1,
  "results/tables/tab_main_benchmark.typ",
  align = c("left", "left", "right", "right", "right", "right", "right", "right")
)

# Table 2: Automatic partition & self-certification diagnostics
nuts_divs <- summ %>%
  filter(method == "BlackJAX NUTS") %>%
  transmute(target, nuts_divs = sprintf("%.1f", divergences_mean), nuts_wall = wall_s_mean)

tab2 <- summ %>%
  filter(method == "Polished INLA") %>%
  left_join(nuts_divs, by = "target") %>%
  mutate(target_ord = match(as.character(target_label), target_order)) %>%
  arrange(target_ord) %>%
  transmute(
    Target = as.character(target_label),
    `d` = as.character(dim),
    `(d_th, d_x)` = sprintf("(%d, %d)", d_theta, d_x),
    `Chi / d_x` = ifelse(used_sparse_hessian == 1, sprintf("%d / %d", chromatic_number, d_x), sprintf("%d (dense)", d_x)),
    `Schur` = ifelse(is_quadratic_x == 1, "Yes", "No"),
    `Pareto k` = sprintf("%.2f +/- %.2f", pareto_k_mean, pareto_k_sd),
    `IMH` = sprintf("%d/3", imh_triggered_count),
    `NUTS Divs` = nuts_divs
  )

write_typst_table(
  tab2,
  "results/tables/tab_partition_diagnostics.typ",
  align = c("left", "right", "center", "center", "center", "right", "center", "right")
)

# Table 3: Separate raw operation counts (logp, grad, HVP) and synchronized wall times
tab3 <- summ %>%
  filter(method %in% c("Polished INLA", "BlackJAX NUTS", "Pathfinder (8-path)")) %>%
  mutate(
    target_ord = match(as.character(target_label), target_order),
    method_ord = match(as.character(method), method_order)
  ) %>%
  arrange(target_ord, method_ord) %>%
  transmute(
    Target = as.character(target_label),
    Method = as.character(method),
    `logp` = sprintf("%.0f", logp_evals_mean),
    `grad` = ifelse(is.na(grad_evals_mean), "uninst.", sprintf("%.0f", grad_evals_mean)),
    `HVP` = sprintf("%.0f", hvp_evals_mean),
    `Total` = ifelse(is.na(total_evals_mean), "1024 + fit", sprintf("%.0f", total_evals_mean)),
    `Wall (s)` = sprintf("%.1f +/- %.1f", wall_s_mean, wall_s_sd)
  )

write_typst_table(
  tab3,
  "results/tables/tab_op_counts.typ",
  align = c("left", "left", "right", "right", "right", "right", "right")
)

# Table 4: Clean uncontended Google Colab SOTA NUTS (nutpie 0.16.11 & CmdStan 2.40.0) vs Polished INLA
colab_csv <- "results/colab_sota_nuts.csv"
if (file.exists(colab_csv)) {
  colab_runs <- read_csv(colab_csv, show_col_types = FALSE)
  colab_target_order <- c(
    "Poisson GLMM (d=42)",
    "Poisson GLMM (d=202)",
    "Eight Schools (Centered, d=10)",
    "Eight Schools (Non-Centered, d=10)",
    "Bayesian Linear Reg. (d=6)",
    "Linespots Beta GLMM (d=47)"
  )
  colab_method_order <- c("Polished INLA", "nutpie 0.16.11", "CmdStan 2.40.0")

  tab4 <- colab_runs %>%
    group_by(target, target_label, method) %>%
    summarise(
      compile_m = if (all(is.na(compile_s))) NA_real_ else mean(compile_s, na.rm = TRUE),
      wall_m    = mean(wall_s, na.rm = TRUE),
      wall_s_sd = sd(wall_s, na.rm = TRUE),
      mz_m      = mean(rms_mean_z, na.rm = TRUE),
      mz_sd     = sd(rms_mean_z, na.rm = TRUE),
      sde_m     = mean(rms_sd_rel_err, na.rm = TRUE),
      sde_sd    = sd(rms_sd_rel_err, na.rm = TRUE),
      div_m     = if (all(is.na(divergences))) NA_real_ else mean(divergences, na.rm = TRUE),
      rhat_m    = if (all(is.na(max_rhat))) NA_real_ else mean(max_rhat, na.rm = TRUE),
      k_m       = if (all(is.na(pareto_k))) NA_real_ else mean(pareto_k, na.rm = TRUE),
      .groups   = "drop"
    ) %>%
    mutate(
      t_ord = match(target_label, colab_target_order),
      m_ord = match(method, colab_method_order)
    ) %>%
    arrange(t_ord, m_ord) %>%
    transmute(
      Target        = target_label,
      Method        = method,
      `Comp. (s)`   = ifelse(is.na(compile_m), "JIT", sprintf("%.1f", compile_m)),
      `Sample (s)`  = sprintf("%.2f", wall_m),
      `Mean z-Err`  = sprintf("%.3f +/- %.3f", mz_m, mz_sd),
      `SD Rel. Err` = sprintf("%.3f +/- %.3f", sde_m, sde_sd),
      `Divs`        = ifelse(is.na(div_m), "--", sprintf("%.1f", div_m)),
      `Max R-hat`   = ifelse(is.na(rhat_m), "--", sprintf("%.3f", rhat_m)),
      `Pareto k`    = ifelse(is.na(k_m), "--", sprintf("%.2f", k_m))
    )

  write_typst_table(
    tab4,
    "results/tables/tab_colab_sota_nuts.typ",
    align = c("left", "left", "right", "right", "right", "right", "right", "right", "right")
  )
  cat("[DONE] Generated results/tables/tab_colab_sota_nuts.typ\n")
}

cat("[DONE] Generated 5 vector figures and Typst tables.\n")
