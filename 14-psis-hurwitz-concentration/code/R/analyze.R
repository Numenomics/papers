#!/usr/bin/env Rscript
# Statistical analysis, vector publication figures, and Typst tables for Paper 14:
# Sharp Finite-Sample Concentration, Hurwitz-Zeta Phase Transitions, and
# Second-Order Debiasing of Pareto-Smoothed Importance Sampling.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(scales)
  library(gridExtra)
  library(grid)
})

if (file.exists("results/exp1_hurwitz_scaling.csv")) {
  paper_root <- "."
  shared_r <- "../shared/R"
} else if (file.exists("../../results/exp1_hurwitz_scaling.csv")) {
  paper_root <- "../.."
  shared_r <- "../../../shared/R"
} else {
  stop("Cannot locate results/exp1_hurwitz_scaling.csv. Run run_experiments.py first.")
}

source(file.path(shared_r, "theme_numenomics.R"))
source(file.path(shared_r, "typst_tables.R"))

save_fig_safe <- function(plot, path_no_ext, width = 6.6, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

write_typst_table_compact <- function(df, out_path, ..., inset_x = "4.5pt", inset_y = "3.2pt") {
  write_typst_table(df, out_path = out_path, ...)
  txt <- readLines(out_path, warn = FALSE)
  txt <- sub("inset: \\(x: 6pt, y: 4.5pt\\)", sprintf("inset: (x: %s, y: %s)", inset_x, inset_y), txt)
  writeLines(txt, out_path)
  invisible(out_path)
}

# Load all experimental datasets
e1_scale <- read_csv(file.path(paper_root, "results/exp1_hurwitz_scaling.csv"), show_col_types = FALSE)
e1_mc    <- read_csv(file.path(paper_root, "results/exp1_m_cancellation.csv"), show_col_types = FALSE)
e2_phase <- read_csv(file.path(paper_root, "results/exp2_phase_boundary.csv"), show_col_types = FALSE)
e2_q     <- read_csv(file.path(paper_root, "results/exp2_tail_quantiles.csv"), show_col_types = FALSE)
e2_curve <- read_csv(file.path(paper_root, "results/exp2_tail_concentration.csv"), show_col_types = FALSE)
e3_bench <- read_csv(file.path(paper_root, "results/exp3_hz_psis_benchmark.csv"), show_col_types = FALSE)
e4_diag  <- read_csv(file.path(paper_root, "results/exp4_second_order_diagnostics.csv"), show_col_types = FALSE)
e4_roc   <- read_csv(file.path(paper_root, "results/exp4_diag_roc.csv"), show_col_types = FALSE)
e4_es    <- read_csv(file.path(paper_root, "results/exp4_eight_schools_loo.csv"), show_col_types = FALSE)
e4_bayes <- read_csv(file.path(paper_root, "results/exp4_real_bayesian.csv"), show_col_types = FALSE)

fig_dir <- file.path(paper_root, "results/figures")
tab_dir <- file.path(paper_root, "results/tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)

pal <- numenomics_palette

# =============================================================================
# Figure 1: Exact M-Cancellation & Uncapped vs. Max-Clipped Bias^2/MSE (M3)
# =============================================================================
mc_plot_df <- e1_mc %>%
  mutate(
    k_lbl = sprintf("k = %.1f", k),
    abs_bias_emp = abs(emp_oracle_bias) / Z_true,
    abs_bias_th  = abs(th_bias_lead) / Z_true,
    sd_emp       = sqrt(emp_oracle_var) / Z_true,
    sd_th        = sqrt(th_oracle_var) / Z_true
  ) %>%
  filter(k %in% c(0.6, 0.7, 0.8, 0.9))

p1a <- ggplot(mc_plot_df, aes(x = M, color = k_lbl, group = k_lbl)) +
  geom_hline(aes(yintercept = abs_bias_th, color = k_lbl), linetype = "dashed", linewidth = 0.6, alpha = 0.8) +
  geom_point(aes(y = abs_bias_emp, shape = "Empirical |Bias|/Z"), size = 2.3) +
  geom_line(aes(y = sd_th), linetype = "solid", linewidth = 0.65, alpha = 0.75) +
  geom_point(aes(y = sd_emp, shape = "Empirical SD/Z"), size = 1.9) +
  scale_x_log10(breaks = c(100, 300, 1000, 2000), labels = c("100", "300", "1k", "2k")) +
  scale_y_log10(labels = label_percent(accuracy = 0.1)) +
  scale_color_manual(values = c(
    "k = 0.6" = unname(pal["teal"]),
    "k = 0.7" = unname(pal["primary"]),
    "k = 0.8" = unname(pal["accent"]),
    "k = 0.9" = unname(pal["magenta"])
  )) +
  scale_shape_manual(values = c("Empirical |Bias|/Z" = 16, "Empirical SD/Z" = 17)) +
  labs(
    title = "(a) M-Cancellation of Bias vs. Exact SD Decay",
    subtitle = "Uncapped oracle (S = 10k); dashed = |Hurwitz|, solid = exact Beta SD",
    x = "Tail length M (log scale)",
    y = "Relative |Bias| or SD",
    color = "Tail index",
    shape = "Component"
  ) +
  theme_numenomics(base_size = 8.8) +
  theme(legend.box = "vertical", legend.margin = margin(0, 0, 0, 0))

dom_df <- e1_scale %>%
  filter(k %in% c(0.7, 0.8, 0.9)) %>%
  mutate(k_lbl = sprintf("k = %.2f", k)) %>%
  select(k_lbl, S, oracle_bias_sq_frac, ora_cap_bias_sq_frac, psis_uncap_bias_sq_frac, psis_bias_sq_frac) %>%
  pivot_longer(
    cols = c(oracle_bias_sq_frac, ora_cap_bias_sq_frac, psis_uncap_bias_sq_frac, psis_bias_sq_frac),
    names_to = "est",
    values_to = "frac"
  ) %>%
  mutate(
    est = factor(
      est,
      levels = c("oracle_bias_sq_frac", "ora_cap_bias_sq_frac", "psis_uncap_bias_sq_frac", "psis_bias_sq_frac"),
      labels = c("Oracle (Uncap)", "Oracle (Cap)", "Fitted (Uncap)", "Fitted (Cap)")
    )
  )

p1b <- ggplot(dom_df, aes(x = S, y = frac, color = k_lbl, linetype = est, shape = est)) +
  geom_line(linewidth = 0.75) +
  geom_point(size = 1.6) +
  geom_hline(yintercept = 0.5, linetype = "dotted", color = "#555555", linewidth = 0.5) +
  scale_x_log10(breaks = c(100, 500, 2000, 10000, 50000, 200000),
                labels = c("100", "500", "2k", "10k", "50k", "200k")) +
  scale_y_continuous(limits = c(0.25, 1.02), labels = label_percent(accuracy = 1)) +
  scale_color_manual(values = c(
    "k = 0.70" = unname(pal["primary"]),
    "k = 0.80" = unname(pal["accent"]),
    "k = 0.90" = unname(pal["magenta"])
  )) +
  scale_linetype_manual(values = c(
    "Oracle (Uncap)" = "solid",
    "Oracle (Cap)"   = "dashed",
    "Fitted (Uncap)" = "dotdash",
    "Fitted (Cap)"   = "dotted"
  )) +
  scale_shape_manual(values = c(16, 1, 17, 2)) +
  labs(
    title = "(b) Squared-Bias Share: Uncapped vs. Max-Clipped",
    subtitle = "Oracle uncapped -> 1; capped retains Frechet O(S^(2k-2)) variance",
    x = "Sample size S (log scale)",
    y = "Bias^2 / MSE",
    color = "Tail index",
    linetype = "Estimator",
    shape = "Estimator"
  ) +
  theme_numenomics(base_size = 8.8) +
  theme(legend.box = "vertical", legend.margin = margin(0, 0, 0, 0))

fig1 <- arrangeGrob(p1a, p1b, ncol = 2)
save_fig_safe(fig1, file.path(fig_dir, "fig1_hurwitz_bias_variance"), width = 7.4, height = 3.9)

# =============================================================================
# Figure 2: Reliability Frontier k*(S; eps) & EXACT Oracle Concentration Event (M6)
# =============================================================================
phase_df <- e2_phase %>%
  mutate(eps_lbl = sprintf("eps = %.0f%%", 100 * eps))

p2a <- ggplot(phase_df, aes(x = S, color = eps_lbl, group = eps_lbl)) +
  geom_line(aes(y = k_star_asymptotic, linetype = "1 - log10(1/eps)/log10(S)"), linewidth = 0.8) +
  geom_line(aes(y = k_star_exact_rmse, linetype = "Exact Beta-Oracle RMSE"), linewidth = 0.7, alpha = 0.85) +
  geom_point(aes(y = emp_psis_rmse, shape = "Fitted PSIS (Cap)"), size = 2.2) +
  geom_point(aes(y = emp_hz_rmse, shape = "Fitted HZ-PSIS (Uncap)"), size = 2.2) +
  scale_x_log10(breaks = c(100, 500, 2000, 10000, 50000, 100000),
                labels = c("100", "500", "2k", "10k", "50k", "100k")) +
  scale_y_continuous(limits = c(0.32, 0.92), breaks = seq(0.4, 0.9, 0.1)) +
  scale_color_manual(values = c(
    "eps = 5%"  = unname(pal["magenta"]),
    "eps = 10%" = unname(pal["primary"]),
    "eps = 20%" = unname(pal["teal"])
  )) +
  scale_linetype_manual(values = c(
    "1 - log10(1/eps)/log10(S)" = "solid",
    "Exact Beta-Oracle RMSE"    = "dashed"
  )) +
  scale_shape_manual(values = c(
    "Fitted PSIS (Cap)"      = 16,
    "Fitted HZ-PSIS (Uncap)" = 17
  )) +
  labs(
    title = "(a) Reliability Frontier k*(S; eps)",
    subtitle = "Exact Beta-oracle theory vs. empirical RMSE crossings",
    x = "Sample size S (log scale)",
    y = "Critical tail index k*",
    color = "Target error",
    linetype = "Theory",
    shape = "Empirical"
  ) +
  theme_numenomics(base_size = 8.8) +
  theme(legend.box = "vertical", legend.spacing.y = unit(0.05, "cm"))

# M6 FIX: Plot EXACT Theorem 3 event P((Z_hat_oracle - g(u_0)) / Z > t/Z) with 95% Wilson CI!
curve_sub <- e2_curve %>%
  filter(k %in% c(0.70, 0.85)) %>%
  mutate(k_lbl = sprintf("k = %.2f", k))

ci_df <- curve_sub %>%
  filter(emp_ora_g0_ci_hi >= 1e-4) %>%
  mutate(
    ymin_plot = pmax(emp_ora_g0_ci_lo, 1e-4),
    ymax_plot = pmin(emp_ora_g0_ci_hi, 1.0),
    y_emp_plot = if_else(emp_ora_g0_upper >= 1e-4, emp_ora_g0_upper, NA_real_)
  )

lines_df <- curve_sub %>%
  pivot_longer(
    cols = c(emp_raw_upper, emp_ora_g0_upper, th_psis_bound, emp_ora_g0_lower, th_psis_lower_bound),
    names_to = "series",
    values_to = "prob"
  ) %>%
  filter(prob >= 1e-4, prob <= 1.0) %>%
  mutate(
    series = factor(
      series,
      levels = c("emp_raw_upper", "emp_ora_g0_upper", "th_psis_bound", "emp_ora_g0_lower", "th_psis_lower_bound"),
      labels = c("Raw IS (upper, -Z)", "Oracle Upper (-g(u0))", "Thm. 3 Upper Bound", "Oracle Lower (-g(u0))", "Thm. 3 Lower Bound")
    )
  )

p2b <- ggplot() +
  geom_ribbon(
    data = ci_df,
    aes(x = t_rel, ymin = ymin_plot, ymax = ymax_plot),
    fill = unname(pal["primary"]), alpha = 0.18
  ) +
  geom_line(
    data = lines_df,
    aes(x = t_rel, y = prob, color = series, linetype = series),
    linewidth = 0.78
  ) +
  facet_wrap(~ k_lbl, scales = "free_x") +
  scale_x_log10() +
  scale_y_log10(limits = c(1e-4, 1.0), labels = label_log()) +
  scale_color_manual(values = c(
    "Raw IS (upper, -Z)"    = unname(pal["accent"]),
    "Oracle Upper (-g(u0))" = unname(pal["primary"]),
    "Thm. 3 Upper Bound"    = unname(pal["teal"]),
    "Oracle Lower (-g(u0))" = unname(pal["magenta"]),
    "Thm. 3 Lower Bound"    = unname(pal["gold"])
  )) +
  scale_linetype_manual(values = c(
    "Raw IS (upper, -Z)"    = "dotted",
    "Oracle Upper (-g(u0))" = "solid",
    "Thm. 3 Upper Bound"    = "dashed",
    "Oracle Lower (-g(u0))" = "solid",
    "Thm. 3 Lower Bound"    = "dotdash"
  )) +
  labs(
    title = "(b) Theorem 3 Two-Sided Oracle Bounds (0 Violations)",
    subtitle = "S = 2,000, R = 5,000; upper & lower tails around g(u0) (>= 1e-4)",
    x = "Relative deviation t / Z (log scale)",
    y = "Tail probability",
    color = NULL,
    linetype = NULL
  ) +
  theme_numenomics(base_size = 8.6)

fig2 <- arrangeGrob(p2a, p2b, ncol = 2)
save_fig_safe(fig2, file.path(fig_dir, "fig2_phase_diagram_concentration"), width = 7.5, height = 4.0)

# =============================================================================
# Figure 3: Matched Ablations (Cap vs Uncap vs Offset vs Analytic) Across Families
# =============================================================================
hz_plot_df <- e3_bench %>%
  filter(
    target == "Z",
    k %in% c(0.60, 0.80),
    method %in% c("Raw_IS", "TIS", "PSIS", "HZ_PSIS_Gated", "HZ_PSIS_Reg")
  ) %>%
  mutate(
    family = factor(family, levels = c("Pareto", "Gaussian", "StudentT"),
                    labels = c("Exact Pareto", "Shifted Gaussian", "Student-t")),
    k_lbl = sprintf("k = %.2f", k),
    method = factor(
      method,
      levels = c("Raw_IS", "TIS", "PSIS", "HZ_PSIS_Gated", "HZ_PSIS_Reg"),
      labels = c("Raw IS", "TIS (Ionides)", "PSIS (Cap)", "HZ-PSIS (Gated)", "HZ-PSIS (Ungated)")
    )
  )

p3 <- ggplot(hz_plot_df, aes(x = S, y = rel_rmse, color = method, shape = method, linetype = method)) +
  geom_line(linewidth = 0.78) +
  geom_point(size = 1.9) +
  facet_grid(k_lbl ~ family, scales = "free_y") +
  scale_x_log10(breaks = c(500, 2000, 10000, 50000, 100000),
                labels = c("500", "2k", "10k", "50k", "100k")) +
  scale_y_log10(labels = label_percent(accuracy = 0.1)) +
  scale_color_manual(values = c(
    "Raw IS"            = unname(pal["slate"]),
    "TIS (Ionides)"     = unname(pal["gold"]),
    "PSIS (Cap)"        = unname(pal["accent"]),
    "HZ-PSIS (Gated)"   = unname(pal["teal"]),
    "HZ-PSIS (Ungated)" = unname(pal["primary"])
  )) +
  scale_shape_manual(values = c(4, 0, 15, 17, 16)) +
  scale_linetype_manual(values = c("dotted", "longdash", "dashed", "solid", "dotdash")) +
  labs(
    title = "Regime-Gated HZ-PSIS vs. PSIS and Ionides (2008) TIS Across Families",
    subtitle = "Relative RMSE of Z_hat at k = 0.60 (light/moderate) and k = 0.80 (heavy tail)",
    x = "Sample size S (log scale)",
    y = "Relative RMSE (log scale)",
    color = "Estimator",
    shape = "Estimator",
    linetype = "Estimator"
  ) +
  theme_numenomics(base_size = 9.2)

save_fig_safe(p3, file.path(fig_dir, "fig3_hz_psis_benchmark"), width = 7.3, height = 4.6)

# =============================================================================
# Figure 4: Second-Order Bias & Matched-False-Alarm ROC vs Fisher Baseline (M10)
# =============================================================================
d4_bias <- e4_diag %>%
  filter(S == 10000, k_true %in% c(0.40, 0.50, 0.70, 0.80, 0.90),
         diagnostic %in% c("k_std", "k_2nd", "k_fisher", "k_safe")) %>%
  mutate(
    family = factor(family, levels = c("Pareto", "Gaussian", "StudentT"),
                    labels = c("Exact Pareto", "Shifted Gaussian", "Student-t")),
    diagnostic = factor(
      diagnostic,
      levels = c("k_std", "k_2nd", "k_fisher", "k_safe"),
      labels = c("Standard k_hat", "2nd-Order k_hat_2nd", "Fisher Baseline (z=1)", "Composite k_hat_safe (z=1)")
    )
  )

p4a <- ggplot(d4_bias, aes(x = k_true, y = mean, color = diagnostic, shape = diagnostic)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "#444444", linewidth = 0.55) +
  geom_hline(yintercept = 0.7, linetype = "dotted", color = "#999999", linewidth = 0.5) +
  geom_line(linewidth = 0.78) +
  geom_point(size = 2.0) +
  facet_wrap(~ family) +
  scale_color_manual(values = c(
    "Standard k_hat"             = unname(pal["accent"]),
    "2nd-Order k_hat_2nd"        = unname(pal["gold"]),
    "Fisher Baseline (z=1)"      = unname(pal["teal"]),
    "Composite k_hat_safe (z=1)" = unname(pal["primary"])
  )) +
  scale_shape_manual(values = c(15, 17, 1, 16)) +
  labs(
    title = "(a) Finite-Threshold Expectation of Tail-Index Diagnostics (S = 10,000)",
    subtitle = "Dashed diagonal = true asymptotic k; dotted horizontal = 0.7 warning line",
    x = "True asymptotic tail index k",
    y = "Expected diagnostic value E[k_hat]",
    color = NULL,
    shape = NULL
  ) +
  theme_numenomics(base_size = 8.8)

# M10 FIX: Matched-false-alarm ROC comparing k_hat_safe(z) vs simple Fisher baseline k_hat_fisher(z)
roc_fa <- e4_roc %>%
  filter(abs(k_true - 0.50) < 1e-6) %>%
  select(family, z, fa_safe = safe_flag_rate, fa_fisher = fisher_flag_rate)

roc_fs <- e4_roc %>%
  filter(k_true %in% c(0.70, 0.80)) %>%
  left_join(roc_fa, by = c("family", "z")) %>%
  transmute(
    family = factor(family, levels = c("Pareto", "Gaussian", "StudentT"),
                    labels = c("Exact Pareto", "Shifted Gaussian", "Student-t")),
    k_lbl = sprintf("k = %.1f", k_true),
    z = z,
    safe_fa = fa_safe,
    safe_fs = 1.0 - safe_flag_rate,
    fisher_fa = fa_fisher,
    fisher_fs = 1.0 - fisher_flag_rate
  )

roc_long <- bind_rows(
  roc_fs %>% transmute(family, k_lbl, method = "Composite k_hat_safe(z)", fa = safe_fa, fs = safe_fs),
  roc_fs %>% transmute(family, k_lbl, method = "Simple Fisher k_std + z*SE", fa = fisher_fa, fs = fisher_fs)
) %>%
  filter(fa <= 0.35)

p4b <- ggplot(roc_long, aes(x = fa, y = fs, color = method, linetype = k_lbl)) +
  geom_line(linewidth = 0.85) +
  facet_wrap(~ family) +
  scale_x_continuous(labels = label_percent(accuracy = 1), limits = c(0, 0.35)) +
  scale_y_continuous(labels = label_percent(accuracy = 1), limits = c(0, 1.0)) +
  scale_color_manual(values = c(
    "Simple Fisher k_std + z*SE" = unname(pal["teal"]),
    "Composite k_hat_safe(z)"    = unname(pal["primary"])
  )) +
  scale_linetype_manual(values = c("k = 0.7" = "solid", "k = 0.8" = "dashed")) +
  labs(
    title = "(b) Matched False-Alarm ROC Comparison (S = 10,000)",
    subtitle = "Fisher leads at 5%/10% FA on Pareto & Gaussian; small crossings on Student-t & 0.1% FA",
    x = "False-Alarm rate P(flag | k = 0.50)",
    y = "False-Safe rate P(no flag | k >= 0.70)",
    color = "Diagnostic",
    linetype = "True k"
  ) +
  theme_numenomics(base_size = 8.8)

fig4 <- arrangeGrob(p4a, p4b, ncol = 1, heights = c(1.0, 1.05))
save_fig_safe(fig4, file.path(fig_dir, "fig4_second_order_diagnostics"), width = 7.3, height = 5.5)

# =============================================================================
# Figure 5: Bayesian Benchmarks (Normalized Eight Schools LOO, LogReg & Radon)
# =============================================================================
es_sub <- e4_es %>%
  filter(
    S == 10000,
    (model == "EightSchools_Standard" & school == "TOTAL_ELPD") |
    (model == "EightSchools_HighLeverage" & school %in% c("School_1", "TOTAL_ELPD"))
  ) %>%
  select(model, school, raw_rmse, tis_rmse, psis_rmse, hz_gated_rmse, hz_uncap_rmse) %>%
  pivot_longer(
    cols = c(raw_rmse, tis_rmse, psis_rmse, hz_gated_rmse, hz_uncap_rmse),
    names_to = "method", values_to = "rmse"
  ) %>%
  mutate(
    task = case_when(
      model == "EightSchools_Standard" & school == "TOTAL_ELPD"     ~ "8-Schools Std\nTotal LOO",
      model == "EightSchools_HighLeverage" & school == "School_1"   ~ "8-Schools Hi-Lev\nSchool 1 LOO",
      model == "EightSchools_HighLeverage" & school == "TOTAL_ELPD" ~ "8-Schools Hi-Lev\nTotal LOO",
      TRUE ~ paste(model, school)
    ),
    method = factor(
      method,
      levels = c("raw_rmse", "tis_rmse", "psis_rmse", "hz_gated_rmse", "hz_uncap_rmse"),
      labels = c("Raw IS", "TIS (Ionides)", "PSIS (Cap)", "HZ-PSIS (Gated)", "HZ-PSIS (Ungated)")
    )
  ) %>%
  select(task, method, rmse)

bayes_sub <- e4_bayes %>%
  filter(S == 10000, method %in% c("Raw_IS", "TIS", "PSIS", "HZ_PSIS_Gated", "HZ_PSIS_Reg")) %>%
  mutate(
    task = case_when(
      task == "LogReg_DiagHess_Polishing"         ~ "Sim LogReg (d=6)\nDiag-Hess log Z",
      task == "LogReg_Laplace_085sd"              ~ "Sim LogReg (d=6)\n0.85^2 Lap log Z",
      task == "Radon_Sim_Hierarchical_t4_Laplace" ~ "Sim Radon t4 (d=22)\nLaplace log Z",
      TRUE ~ task
    ),
    method = factor(
      method,
      levels = c("Raw_IS", "TIS", "PSIS", "HZ_PSIS_Gated", "HZ_PSIS_Reg"),
      labels = c("Raw IS", "TIS (Ionides)", "PSIS (Cap)", "HZ-PSIS (Gated)", "HZ-PSIS (Ungated)")
    ),
    rmse = logz_rmse
  ) %>%
  select(task, method, rmse)

fig5_df <- bind_rows(es_sub, bayes_sub) %>%
  mutate(task = factor(task, levels = unique(task)))

p5 <- ggplot(fig5_df, aes(x = task, y = rmse, fill = method)) +
  geom_col(position = position_dodge(width = 0.80), width = 0.72) +
  scale_y_log10() +
  scale_fill_manual(values = c(
    "Raw IS"            = unname(pal["slate"]),
    "TIS (Ionides)"     = unname(pal["gold"]),
    "PSIS (Cap)"        = unname(pal["accent"]),
    "HZ-PSIS (Gated)"   = unname(pal["teal"]),
    "HZ-PSIS (Ungated)" = unname(pal["primary"])
  )) +
  labs(
    title = "Bayesian Benchmarks (S = 10,000): PSIS, Ionides TIS, and Gated HZ-PSIS",
    subtitle = "RMSE (nats, log scale) vs. exact 2D quadrature (Eight Schools) or defensive Student-t reference",
    x = NULL,
    y = "RMSE in nats (log scale)",
    fill = "Estimator"
  ) +
  theme_numenomics(base_size = 8.8)

save_fig_safe(p5, file.path(fig_dir, "fig5_real_bayesian"), width = 7.4, height = 3.9)

# =============================================================================
# Auto-Generated Typst Tables (6 Tables)
# =============================================================================

# Table 1: Exact Beta-Oracle Verification & Uncapped vs Capped Squared-Bias Share
tab1_wide <- e1_scale %>%
  filter(S %in% c(500, 2000, 10000, 50000, 200000)) %>%
  mutate(
    cell = sprintf("%.2f / %.2f / %.2f", bias_ratio_to_exact, var_ratio, oracle_bias_sq_frac),
    k_str = sprintf("%.2f", k),
    S_key = sprintf("%d", as.integer(S))
  ) %>%
  select(k_str, S_key, cell) %>%
  pivot_wider(names_from = S_key, values_from = cell, names_prefix = "S_")

plug_dom <- e1_scale %>%
  filter(S %in% c(500, 200000)) %>%
  mutate(S_key = sprintf("%d", as.integer(S))) %>%
  select(k, S_key, psis_uncap_bias_sq_frac, psis_bias_sq_frac) %>%
  pivot_wider(names_from = S_key, values_from = c(psis_uncap_bias_sq_frac, psis_bias_sq_frac)) %>%
  mutate(
    k_str = sprintf("%.2f", k),
    uncap_trend = sprintf("%.2f -> %.2f", psis_uncap_bias_sq_frac_500, psis_uncap_bias_sq_frac_200000),
    cap_trend   = sprintf("%.2f -> %.2f", psis_bias_sq_frac_500, psis_bias_sq_frac_200000)
  ) %>%
  select(k_str, uncap_trend, cap_trend)

tab1_df <- tab1_wide %>%
  left_join(plug_dom, by = "k_str")

write_typst_table_compact(
  tab1_df,
  file.path(tab_dir, "tab1_hurwitz_verification.typ"),
  col_names = c("k", "S=500 (B/V/F)", "S=2k (B/V/F)", "S=10k (B/V/F)", "S=50k (B/V/F)", "S=200k (B/V/F)", "Fit Uncap F", "Fit Cap F"),
  align = c("right", "center", "center", "center", "center", "center", "center", "center"),
  inset_x = "2.8pt",
  inset_y = "2.6pt"
)

# Table 2: M-Cancellation Sweep Verification (S = 10,000) including fitted columns
tab2_df <- e1_mc %>%
  filter(k %in% c(0.60, 0.70, 0.80, 0.90)) %>%
  transmute(
    k_str = sprintf("%.2f", k),
    M_str = sprintf("%d (%s)", M, M_label),
    th_b  = sprintf("%.4f", th_bias_lead),
    emp_b = sprintf("%.4f", emp_oracle_bias),
    b_rat = sprintf("%.3f", bias_ratio_to_lead),
    v_rat = sprintf("%.3f", var_ratio),
    ora_rmse = sprintf("%.4f", emp_oracle_rmse),
    hz_ora_rmse = sprintf("%.4f", emp_hz_ora_rmse),
    fit_psis = sprintf("%.4f", emp_psis_rmse),
    fit_hz = sprintf("%.4f", emp_hz_rmse)
  )

write_typst_table_compact(
  tab2_df,
  file.path(tab_dir, "tab2_m_cancellation.typ"),
  col_names = c("k", "Tail M", "Lead Bias", "Emp Bias", "B Ratio", "V Ratio", "Ora RMSE", "HZ-Ora", "Fit PSIS", "Fit HZ"),
  align = c("right", "left", "right", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.8pt",
  inset_y = "2.6pt"
)

# Table 3a: Phase Boundary k*(S; eps = 0.10) with Exact Beta-Oracle RMSE & Gated HZ-PSIS
tab3a_df <- e2_phase %>%
  filter(abs(eps - 0.10) < 1e-6) %>%
  transmute(
    S_str  = format(S, big.mark = ","),
    veht   = sprintf("%.3f", k_star_asymptotic),
    th_b   = sprintf("%.3f", k_star_exact_bias),
    th_r   = sprintf("%.3f", k_star_exact_rmse),
    emp_o  = sprintf("%.3f", emp_oracle_rmse),
    emp_p  = sprintf("%.3f", emp_psis_rmse),
    emp_hg = sprintf("%.3f", emp_hz_gated_rmse),
    emp_hz = sprintf("%.3f", emp_hz_rmse)
  )

write_typst_table_compact(
  tab3a_df,
  file.path(tab_dir, "tab3_phase_boundary.typ"),
  col_names = c("S", "1 - 1/log10(S)", "Th. Bias Root", "Th. Ora RMSE", "Emp. Ora", "PSIS (Cap)", "HZ (Gated)", "HZ (Ungated)"),
  align = rep("right", 8),
  inset_x = "3.0pt",
  inset_y = "2.6pt"
)

# Table 3b: Empirical Two-Sided |Z_hat - Z| / Z Quantiles (Operating Characteristics)
tab3b_df <- e2_q %>%
  transmute(
    k_str = sprintf("%.2f", k),
    r90   = sprintf("%.1f%%", 100 * raw_q90),
    r99   = sprintf("%.1f%%", 100 * raw_q99),
    r995  = sprintf("%.1f%%", 100 * raw_q995),
    p90   = sprintf("%.1f%%", 100 * psis_q90),
    p99   = sprintf("%.1f%%", 100 * psis_q99),
    p995  = sprintf("%.1f%%", 100 * psis_q995),
    h995  = sprintf("%.1f%%", 100 * hz_q995),
    red   = sprintf("%.2fx", q995_reduction_psis)
  )

write_typst_table_compact(
  tab3b_df,
  file.path(tab_dir, "tab3b_tail_quantiles.typ"),
  col_names = c("k", "Raw q90", "Raw q99", "Raw q99.5", "PSIS q90", "PSIS q99", "PSIS q99.5", "HZ q99.5", "Raw/PSIS"),
  align = rep("right", 9),
  inset_x = "3.4pt",
  inset_y = "2.6pt"
)

# Table 4: Matched Ablations at S = 50,000 including k = 0.60, Ionides TIS, and Gated HZ-PSIS
tab4_raw <- e3_bench %>%
  filter(
    ((family == "Pareto" & target == "Z" & S == 50000) |
     (family == "Gaussian" & target %in% c("Z", "SNIS_theta2", "SNIS_tanh") & S == 50000) |
     (family == "StudentT" & target %in% c("Z", "SNIS_tail_prob") & S == 50000)),
    k %in% c(0.50, 0.60, 0.70, 0.80, 0.90)
  ) %>%
  mutate(
    setting = factor(
      case_when(
        family == "Pareto" & target == "Z"                ~ "Pareto (Z)",
        family == "Gaussian" & target == "Z"              ~ "Gaussian (Z)",
        family == "Gaussian" & target == "SNIS_theta2"    ~ "Gaussian SNIS (theta^2)",
        family == "Gaussian" & target == "SNIS_tanh"      ~ "Gaussian SNIS (tanh)",
        family == "StudentT" & target == "Z"              ~ "Student-t (Z)",
        family == "StudentT" & target == "SNIS_tail_prob" ~ "Student-t SNIS (|theta|>1)",
        TRUE ~ paste(family, target)
      ),
      levels = c(
        "Pareto (Z)",
        "Gaussian (Z)",
        "Gaussian SNIS (theta^2)",
        "Gaussian SNIS (tanh)",
        "Student-t (Z)",
        "Student-t SNIS (|theta|>1)"
      )
    )
  ) %>%
  select(setting, k, method, rel_rmse) %>%
  pivot_wider(names_from = method, values_from = rel_rmse) %>%
  arrange(setting, k) %>%
  transmute(
    Setting = as.character(setting),
    k = sprintf("%.2f", k),
    Raw = sprintf("%.2f%%", 100 * Raw_IS),
    TIS_col = sprintf("%.2f%%", 100 * TIS),
    PSIS_Cap = sprintf("%.2f%%", 100 * PSIS),
    HZ_Gated = sprintf("%.2f%%", 100 * HZ_PSIS_Gated),
    HZ_Uncap = sprintf("%.2f%%", 100 * HZ_PSIS_Reg),
    HZ_Ana = sprintf("%.2f%%", 100 * HZ_PSIS_Analytic),
    GPD_Mean = if_else(is.na(GPD_TailMean),
                       if_else(is.na(PSIS_Split), "n/a", sprintf("%.2f%%†", 100 * PSIS_Split)),
                       sprintf("%.2f%%", 100 * GPD_TailMean))
  )

write_typst_table_compact(
  tab4_raw,
  file.path(tab_dir, "tab4_hz_psis_head_to_head.typ"),
  col_names = c("Family & Target (S=50k)", "k", "Raw IS", "TIS", "PSIS (Cap)", "HZ (Gated)", "HZ (Ungated)", "HZ (Ana)", "GPD / Split†"),
  align = c("left", "right", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.5pt",
  inset_y = "2.2pt"
)

# Table 5: Real & Simulated Bayesian Benchmarks (Standard Normalized PSIS-LOO, TIS, Gated HZ-PSIS + Paired SEs)
es_tab <- e4_es %>%
  filter(school %in% c("School_1", "TOTAL_ELPD"), S == 10000) %>%
  transmute(
    Task = case_when(
      model == "EightSchools_Standard" & school == "School_1"      ~ "8-Schools Std (School 1)",
      model == "EightSchools_Standard" & school == "TOTAL_ELPD"    ~ "8-Schools Std (Total LOO)",
      model == "EightSchools_HighLeverage" & school == "School_1"  ~ "8-Schools Hi-Lev (School 1)",
      model == "EightSchools_HighLeverage" & school == "TOTAL_ELPD"~ "8-Schools Hi-Lev (Total LOO)",
      TRUE ~ paste(model, school)
    ),
    Raw_RMSE = sprintf("%.4f", raw_rmse),
    TIS_RMSE = sprintf("%.4f", tis_rmse),
    PSIS_Cap = sprintf("%.4f", psis_rmse),
    HZ_Gated = sprintf("%.4f", hz_gated_rmse),
    HZ_Off = sprintf("%.4f", hz_uncap_rmse),
    Diff_SE = sprintf("%+.4f (%.4f)", hz_gated_rmse_diff_vs_psis, hz_gated_rmse_diff_se),
    k_std = sprintf("%.3f", k_std_mean)
  )

bayes_tab <- e4_bayes %>%
  filter(S == 10000) %>%
  select(task, method, logz_rmse, paired_rmse_diff_vs_psis, paired_rmse_diff_se, k_std_mean) %>%
  pivot_wider(names_from = method, values_from = c(logz_rmse, paired_rmse_diff_vs_psis, paired_rmse_diff_se)) %>%
  transmute(
    Task = case_when(
      task == "LogReg_DiagHess_Polishing"         ~ "Sim LogReg Diag-Hess (log Z)",
      task == "LogReg_Laplace_085sd"              ~ "Sim LogReg 0.85^2 Lap (log Z)",
      task == "Radon_Sim_Hierarchical_t4_Laplace" ~ "Sim Radon t4 Lap (log Z)",
      TRUE ~ task
    ),
    Raw_RMSE = sprintf("%.4f", logz_rmse_Raw_IS),
    TIS_RMSE = sprintf("%.4f", logz_rmse_TIS),
    PSIS_Cap = sprintf("%.4f", logz_rmse_PSIS),
    HZ_Gated = sprintf("%.4f", logz_rmse_HZ_PSIS_Gated),
    HZ_Off = sprintf("%.4f", logz_rmse_HZ_PSIS_Reg),
    Diff_SE = sprintf("%+.4f (%.4f)", paired_rmse_diff_vs_psis_HZ_PSIS_Gated, paired_rmse_diff_se_HZ_PSIS_Gated),
    k_std = sprintf("%.3f", k_std_mean)
  )

tab5_df <- bind_rows(es_tab, bayes_tab)
write_typst_table_compact(
  tab5_df,
  file.path(tab_dir, "tab5_real_bayesian.typ"),
  col_names = c("Bayesian Benchmark (S=10k)", "Raw", "TIS", "PSIS (Cap)", "HZ (Gated)", "HZ (Ung)", "Gated-PSIS (SE)", "E[k_std]"),
  align = c("left", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.6pt",
  inset_y = "2.5pt"
)

cat("R analysis complete: 5 figures and 6 Typst tables written cleanly.\n")
