#!/usr/bin/env Rscript
# Midpoint bias and clipping in Pareto-smoothed importance sampling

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

source(file.path(shared_r, "scholz_theme.R"))
source(file.path(shared_r, "typst_tables.R"))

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
e4_roc   <- read_csv(file.path(paper_root, "results/exp4_diag_roc_summary.csv"), show_col_types = FALSE)
e4_es    <- read_csv(file.path(paper_root, "results/exp4_eight_schools_loo.csv"), show_col_types = FALSE)
e4_bayes <- read_csv(file.path(paper_root, "results/exp4_real_bayesian.csv"), show_col_types = FALSE)

fig_dir <- file.path(paper_root, "results/figures")
tab_dir <- file.path(paper_root, "results/tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)

# Use one drawing for the standalone PDF and the SVG embedded in both Typst builds.
save_figure <- function(plot, name, height, width = 6.5) {
  path <- file.path(fig_dir, name)
  save_scholz_pdf(plot, paste0(path, ".pdf"), width, height)
  ggsave(paste0(path, ".svg"), plot, width = width, height = height,
         device = grDevices::svg, bg = "white")
}

paper_theme <- theme_scholz() + theme(
  legend.title = element_blank(),
  legend.key.width = unit(1.7, "lines"),
  panel.grid.minor = element_blank()
)
family_label <- function(x) {
  factor(x, c("Pareto", "Gaussian", "StudentT"),
         c("Exact Pareto", "Shifted Gaussian", "Student t"))
}
sample_axis <- function(breaks) {
  scale_x_log10(breaks = breaks, labels = function(x) ifelse(x < 1000, x, paste0(x / 1000, "k")))
}
series_scales <- function(colours, shapes = SCHOLZ_SHAPES, lines = SCHOLZ_LINETYPES) {
  list(scale_colour_manual(values = colours), scale_shape_manual(values = shapes),
       scale_linetype_manual(values = lines))
}
reference <- function(y) {
  geom_hline(yintercept = y, linetype = "dotted", linewidth = 0.5, colour = "#2B2B2B")
}

# Figure 1. Sampling variation in the bias estimate uses the replicate variance.
sweep <- e1_mc %>%
  filter(k %in% c(0.7, 0.8, 0.9)) %>%
  mutate(shape = sprintf("k = %.1f", k), sd = sqrt(emp_oracle_var) / Z_true)
moments <- bind_rows(
  sweep %>% transmute(shape, M, quantity = "Absolute bias", estimate = abs(emp_oracle_bias) / Z_true,
                      theory = abs(th_bias_lead) / Z_true, se = sd / sqrt(R)),
  sweep %>% transmute(shape, M, quantity = "Standard deviation", estimate = sd,
                      theory = sqrt(th_oracle_var) / Z_true)
)
p1a <- ggplot(moments, aes(M, estimate, colour = quantity)) +
  geom_line(aes(y = theory, linetype = quantity), linewidth = 0.55) +
  geom_errorbar(data = filter(moments, !is.na(se)),
                aes(ymin = estimate - 1.96 * se, ymax = estimate + 1.96 * se), width = 0.045) +
  geom_point(aes(shape = quantity), size = 1.9) +
  facet_wrap(~shape, nrow = 1) +
  sample_axis(c(100, 300, 1000, 2000)) +
  scale_y_log10(breaks = c(0.01, 0.03, 0.1, 0.3), labels = label_percent()) +
  series_scales(SCHOLZ_TOL_MUTED[c(1, 9)]) +
  labs(x = "Tail length M", y = "Error relative to Z") + paper_theme

shares <- e1_scale %>%
  filter(k %in% c(0.7, 0.8, 0.9)) %>%
  mutate(shape = sprintf("k = %.1f", k)) %>%
  pivot_longer(c(oracle_bias_sq_frac, ora_cap_bias_sq_frac, psis_uncap_bias_sq_frac, psis_bias_sq_frac),
               names_to = "method", values_to = "share") %>%
  mutate(method = factor(method,
    c("oracle_bias_sq_frac", "ora_cap_bias_sq_frac", "psis_uncap_bias_sq_frac", "psis_bias_sq_frac"),
    c("Uncapped oracle", "Clipped oracle", "Uncapped fit", "Clipped fit")))
p1b <- ggplot(shares, aes(S, share, colour = method, shape = method, linetype = method)) +
  reference(0.5) + geom_line(linewidth = 0.52) + geom_point(size = 1.8) +
  facet_wrap(~shape, nrow = 1) +
  sample_axis(c(100, 2000, 50000, 200000)) +
  scale_y_continuous(labels = label_percent(), breaks = seq(0.25, 1, 0.25)) +
  series_scales(SCHOLZ_TOL_MUTED[c(1, 9, 3, 6)]) +
  labs(x = "Sample size S", y = "Squared bias / MSE") + paper_theme
save_figure(arrangeGrob(p1a, p1b, ncol = 1), "fig1_hurwitz_bias_variance", 4.85)

# Figure 2. Crossings are values of k, not values of the RMSE.
phase <- e2_phase %>%
  mutate(tolerance = factor(eps, labels = c("5% tolerance", "10% tolerance", "20% tolerance"))) %>%
  pivot_longer(c(k_star_exact_bias, k_star_exact_rmse, emp_psis_rmse, emp_hz_gated_rmse),
               names_to = "method", values_to = "crossing") %>%
  mutate(method = factor(method,
    c("k_star_exact_bias", "k_star_exact_rmse", "emp_psis_rmse", "emp_hz_gated_rmse"),
    c("Oracle bias", "Oracle RMSE", "PSIS RMSE", "Gated RMSE")))
p2a <- ggplot(phase, aes(S, crossing, colour = method)) +
  geom_line(aes(linetype = method), linewidth = 0.52) +
  geom_point(aes(shape = method), size = 1.8) +
  facet_wrap(~tolerance, nrow = 1) +
  sample_axis(c(100, 1000, 10000, 100000)) +
  series_scales(SCHOLZ_TOL_MUTED[c(7, 6, 2, 3)]) +
  labs(x = "Sample size S", y = "Tail index at crossing") + paper_theme

tails <- e2_curve %>% filter(k %in% c(0.7, 0.85)) %>% mutate(shape = sprintf("k = %.2f", k))
frequencies <- bind_rows(
  tails %>% transmute(shape, t_rel, event = "Oracle upper", p = emp_ora_g0_upper,
                      lo = emp_ora_g0_ci_lo, hi = emp_ora_g0_ci_hi),
  tails %>% transmute(shape, t_rel, event = "Oracle lower", p = emp_ora_g0_lower,
                      lo = emp_ora_g0_lower_ci_lo, hi = emp_ora_g0_lower_ci_hi)
) %>% filter(p > 0)
curves <- tails %>%
  pivot_longer(c(th_psis_bound, th_psis_lower_bound, emp_raw_upper),
               names_to = "curve", values_to = "p") %>%
  filter(p >= 1e-4) %>%
  mutate(curve = factor(curve, c("th_psis_bound", "th_psis_lower_bound", "emp_raw_upper"),
                        c("Upper bound", "Lower bound", "Raw upper")))
p2b <- ggplot(frequencies, aes(t_rel, p)) +
  geom_line(data = curves, aes(linetype = curve), colour = "#333333", linewidth = 0.55) +
  geom_linerange(aes(ymin = pmax(lo, 1e-4), ymax = hi, colour = event), linewidth = 0.45) +
  geom_point(aes(colour = event, shape = event), size = 1.7) +
  facet_wrap(~shape, nrow = 1) +
  scale_x_log10(breaks = c(0.04, 0.1, 0.25, 0.6, 1.5)) +
  scale_y_log10(limits = c(1e-4, 1), labels = label_log()) +
  scale_colour_manual(values = SCHOLZ_TOL_MUTED[c(9, 1)]) +
  scale_shape_manual(values = SCHOLZ_SHAPES[c(2, 1)]) +
  scale_linetype_manual(values = SCHOLZ_LINETYPES[c(1, 2, 6)]) +
  labs(x = "Relative deviation t / Z", y = "Tail probability") + paper_theme
save_figure(arrangeGrob(p2a, p2b, ncol = 1, heights = c(1, 1.15)),
            "fig2_phase_diagram_concentration", 5.3)

# Figure 3. Include the intermediate shape where the gate often increases error.
methods <- c(TIS = "TIS", HZ_PSIS_Gated = "Gated HZ", HZ_PSIS_Reg = "Ungated HZ")
method_colours <- setNames(SCHOLZ_TOL_MUTED[c(6, 3, 1)], methods)
method_shapes <- setNames(SCHOLZ_SHAPES[c(7, 2, 1)], methods)
benchmark <- e3_bench %>%
  filter(target == "Z", k %in% c(0.6, 0.7, 0.8), method %in% names(methods)) %>%
  mutate(family = family_label(family), shape = sprintf("k = %.1f", k),
         method = factor(method, names(methods), methods),
         diff = 100 * paired_rmse_diff_vs_psis / truth,
         half = 1.96 * 100 * paired_rmse_diff_se / truth)
stopifnot(nrow(benchmark) == 3 * 3 * 13, all(is.finite(benchmark$half)))
p3 <- ggplot(benchmark, aes(S, diff, colour = method)) +
  reference(0) +
  geom_line(aes(linetype = method), linewidth = 0.45) +
  geom_linerange(aes(ymin = diff - half, ymax = diff + half), linewidth = 0.45) +
  geom_point(aes(shape = method), size = 1.8) +
  facet_grid(shape ~ family, scales = "free_y") +
  sample_axis(c(500, 2000, 10000, 100000)) +
  series_scales(method_colours, method_shapes, SCHOLZ_LINETYPES[c(2, 1, 3)]) +
  labs(x = "Sample size S", y = "Difference in relative RMSE (percentage points)") + paper_theme
save_figure(p3, "fig3_hz_psis_benchmark", 4.95)

# Figure 4. The bootstrap resamples the two methods together at matched false-alarm rates.
diagnostics <- e4_diag %>%
  filter(S == 10000, diagnostic %in% c("k_std", "k_fisher", "k_safe")) %>%
  mutate(family = family_label(family), se = sd / sqrt(R),
         method = factor(diagnostic, c("k_std", "k_fisher", "k_safe"),
                         c("Standard", "Adjusted threshold", "Composite")))
p4a <- ggplot(diagnostics, aes(k_true, mean, colour = method)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dotted", linewidth = 0.5) +
  reference(0.7) +
  geom_line(aes(linetype = method), linewidth = 0.5) +
  geom_linerange(aes(ymin = mean - 1.96 * se, ymax = mean + 1.96 * se)) +
  geom_point(aes(shape = method), size = 1.7) +
  facet_wrap(~family, nrow = 1) +
  series_scales(SCHOLZ_TOL_MUTED[c(1, 9, 3)]) +
  labs(x = "True tail index k", y = "Mean diagnostic") + paper_theme

operating_points <- e4_roc %>%
  mutate(family = family_label(family), setting = sprintf("%.2f to %.2f", k_cal, k_eval),
         diff = 100 * diff_fisher_minus_safe, half = 1.96 * 100 * boot_se)
p4b <- ggplot(operating_points, aes(factor(target_fa), diff, colour = setting, shape = setting)) +
  reference(0) +
  geom_pointrange(aes(ymin = diff - half, ymax = diff + half),
                  position = position_dodge(width = 0.58), linewidth = 0.45) +
  facet_wrap(~family, nrow = 1) +
  scale_x_discrete(labels = c("1%", "5%", "10%")) +
  scale_colour_manual(values = scholz_batlow(6)[c(1, 3, 5)]) +
  scale_shape_manual(values = SCHOLZ_SHAPES) +
  labs(x = "False-alarm rate", y = "Difference in misses\n(percentage points)",
       colour = "Calibration to evaluation k", shape = "Calibration to evaluation k") +
  paper_theme + theme(legend.title = element_text(size = 9))
save_figure(arrangeGrob(p4a, p4b, ncol = 1), "fig4_second_order_diagnostics", 5.05)

# Figure 5. Only differences have paired RMSE standard errors in both archives.
school_diffs <- e4_es %>%
  filter(S == 10000, school == "TOTAL_ELPD" |
           (model == "EightSchools_HighLeverage" & school == "School_1")) %>%
  mutate(task = case_when(
    model == "EightSchools_Standard" ~ "Original schools\nTotal LOO",
    school == "School_1" ~ "High leverage\nSchool 1 LOO",
    TRUE ~ "High leverage\nTotal LOO")) %>%
  pivot_longer(matches("^(tis|hz_gated|hz_uncap)_rmse_diff"),
               names_to = c("method", ".value"), names_pattern = "(.*)_rmse_diff_(.*)") %>%
  transmute(task, method = case_when(method == "tis" ~ "TIS", method == "hz_gated" ~ "HZ_PSIS_Gated",
                                     method == "hz_uncap" ~ "HZ_PSIS_Reg"),
            diff = vs_psis, se)
model_diffs <- e4_bayes %>%
  filter(S == 10000, method %in% school_diffs$method) %>%
  transmute(task = case_when(
    task == "LogReg_DiagHess_Polishing" ~ "Logistic, diagonal\nLog evidence",
    task == "LogReg_Laplace_085sd" ~ "Logistic, scaled Laplace\nLog evidence",
    task == "Radon_Sim_Hierarchical_t4_Laplace" ~ "Hierarchical, Laplace\nLog evidence"),
    method, diff = paired_rmse_diff_vs_psis, se = paired_rmse_diff_se)
differences <- bind_rows(school_diffs, model_diffs) %>%
  mutate(task = factor(task, unique(task)), method = factor(method, names(methods), methods))
stopifnot(nrow(differences) == 18, !anyNA(differences))
p5 <- ggplot(differences, aes(diff, method, colour = method, shape = method)) +
  geom_vline(xintercept = 0, linetype = "dotted", linewidth = 0.55) +
  geom_pointrange(aes(xmin = diff - 1.96 * se, xmax = diff + 1.96 * se), linewidth = 0.55) +
  facet_wrap(~task, ncol = 3, scales = "free_x") +
  scale_x_continuous(n.breaks = 3, labels = label_number()) +
  scale_colour_manual(values = method_colours) +
  scale_shape_manual(values = method_shapes) +
  labs(x = "RMSE difference from capped PSIS (nats)", y = NULL) +
  paper_theme + theme(legend.position = "none")
save_figure(p5, "fig5_real_bayesian", 3.25)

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
      task == "Radon_Sim_Hierarchical_t4_Laplace" ~ "Sim Hier t4 Lap (log Z)",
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
  col_names = c("Bayesian Benchmark (S=10k)", "Raw", "TIS", "PSIS (Cap)", "HZ (Gated)", "HZ (Ung)", "Gated-PSIS (SE)", "$EE[hat(k)]$"),
  align = c("left", "right", "right", "right", "right", "right", "right", "right"),
  inset_x = "2.6pt",
  inset_y = "2.5pt"
)

cat("R analysis complete: 5 figures and 6 Typst tables written cleanly.\n")
