#!/usr/bin/env Rscript
# Figures and tables for Estimating and Checking Bayes Factors on a Graph.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(jsonlite)
  library(scales)
  library(readr)
})

# Resolve paths relative to this script when invoked with Rscript.
script <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
paper_root <- if (length(script)) {
  script_dir <- dirname(normalizePath(sub("^--file=", "", script[1])))
  normalizePath(file.path(script_dir, "../.."))
} else if (file.exists("results/bench_results.csv")) "." else "../.."
shared_r <- file.path(paper_root, "..", "shared", "R")
source(file.path(shared_r, "scholz_theme.R"))
source(file.path(shared_r, "typst_tables.R"))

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

method_levels <- c(
  "FEP Graph (Gen. GLS)",
  "FEP Graph (Diag. GLS)",
  "Spanning-Tree Graph",
  "Independent Bridge Sampling",
  "Independent Warp-III Bridge",
  "Factored Indep. Bridge",
  "Independent Tempered SMC"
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

# Draw each figure from the archived replicates. The SVGs also work in Typst's
# HTML export and remain available in a clean checkout without generated PDFs.
save_plot <- function(plot, stem, height, width = 6.5) {
  path <- file.path(paper_root, "results/figures", stem)
  save_scholz_pdf(plot, paste0(path, ".pdf"), width, height)
  ggsave(paste0(path, ".svg"), plot, width = width, height = height,
         device = grDevices::svg, bg = "white")
}

method_scales <- function(n, lines = FALSE) {
  list(
    scale_colour_scholz_tol(name = NULL, values = SCHOLZ_TOL_MUTED[c(1, 2, 3, 6)[seq_len(n)]]),
    scale_shape_manual(name = NULL, values = SCHOLZ_SHAPES[seq_len(n)]),
    if (lines) scale_linetype_manual(name = NULL, values = SCHOLZ_LINETYPES[seq_len(n)])
  )
}

reference <- function(y) {
  geom_hline(yintercept = y, linetype = "dotted", colour = "#555555", linewidth = 0.45)
}

# Each interval describes variation across seeds. Quantiles avoid clipping
# intervals for positive quantities on logarithmic axes.
benchmark <- bench_df %>%
  mutate(estimator = factor(method, levels = method_levels,
    labels = c("Full GLS", "Diagonal GLS", "Tree", "Gaussian", "Warp-III",
               "Factored Gaussian", "Fixed SMC"))) %>%
  group_by(estimator, n_draws) %>%
  summarise(calls = mean(total_evals) / 1000,
            across(c(pairwise_bf_rmse, posterior_tvd),
                   list(mid = median, lo = ~quantile(.x, .25), hi = ~quantile(.x, .75))),
            .groups = "drop")

# Show costs alongside RMSE so that coincident budgets remain distinguishable.
# Fixed SMC used 99,328 calls at both of the lower draw counts.
budget_plot <- function(data) {
  ggplot(data, aes(mid, estimator, colour = factor(n_draws), shape = factor(n_draws))) +
    geom_pointrange(aes(xmin = lo, xmax = hi), orientation = "y",
                    position = position_dodge(.67), linewidth = .45) +
    scale_y_discrete(limits = rev) +
    scale_colour_manual("Draws per model", values = scholz_batlow(5)[c(1, 3, 4)]) +
    scale_shape_manual("Draws per model", values = SCHOLZ_SHAPES[1:3]) +
    labs(x = NULL, y = NULL) +
    theme_scholz()
}
cost_error <- bind_rows(
  benchmark %>% transmute(estimator, n_draws, metric = "Mean calls (thousands)",
                          mid = calls, lo = calls, hi = calls),
  benchmark %>% transmute(estimator, n_draws, metric = "Pairwise RMSE (nats)",
                          mid = pairwise_bf_rmse_mid, lo = pairwise_bf_rmse_lo,
                          hi = pairwise_bf_rmse_hi)
)
p1 <- budget_plot(cost_error) +
  facet_wrap(~metric, scales = "free_x") +
  scale_x_log10(breaks = function(x) if (x[1] > 1) c(25, 50, 100, 150) else c(.01, .1, 1, 10, 100),
                labels = function(x) format(x, scientific = FALSE, trim = TRUE, drop0trailing = TRUE))
save_plot(p1, "fig1_rmse_vs_budget", 3.5)

p2 <- budget_plot(benchmark %>% rename(mid = posterior_tvd_mid, lo = posterior_tvd_lo,
                                       hi = posterior_tvd_hi)) +
  scale_x_log10(breaks = c(.001, .003, .01, .03, .1, .3, 1),
                labels = label_number(accuracy = .001)) +
  labs(x = "Total variation distance between posterior model probabilities")
save_plot(p2, "fig2_posterior_tvd", 3.25)

# Wilson intervals are marginal for each magnitude. Trials share draws across
# magnitudes, and the weighting schemes agreed on first-place hits.
faults <- fault_df %>% filter(magnitude_nats > 0)
stopifnot(all(faults$diag_unique_top1 == faults$gen_unique_top1),
          all(faults$diag_tied_top1 == faults$gen_tied_top1))
z <- qnorm(.975)
localization <- faults %>%
  select(magnitude_nats, gen_unique_top1, gen_tied_top1, bi_unique_top1) %>%
  pivot_longer(-magnitude_nats, names_to = "rule") %>%
  group_by(magnitude_nats, rule) %>%
  summarise(n = n(), p = mean(value), .groups = "drop") %>%
  mutate(center = (p + z^2 / (2*n)) / (1 + z^2/n),
         radius = z * sqrt(p*(1-p)/n + z^2/(4*n^2)) / (1 + z^2/n),
         rule = factor(rule, levels = c("gen_unique_top1", "gen_tied_top1", "bi_unique_top1"),
                       labels = c("Unique first", "First including ties", "Unique after audit")))

p3 <- ggplot(localization, aes(factor(magnitude_nats), p, colour = rule, shape = rule)) +
  reference(1) +
  geom_pointrange(aes(ymin = center - radius, ymax = center + radius),
                  position = position_dodge(.55), linewidth = .5) +
  scale_y_continuous(labels = label_percent(), breaks = seq(0, 1, .25), expand = expansion(.06)) +
  expand_limits(y = 0) +
  method_scales(3) +
  labs(x = "Magnitude of injected error (nats)", y = "Fraction correctly localized") +
  theme_scholz()
save_plot(p3, "fig3_blame_localization", 2.9)

# Keep the sign of the SMC error and include the comparison with good overlap.
tempering <- tierc_df %>%
  select(regime, seed, uni_err, bi_ivw_err, bi_eq_err) %>%
  pivot_longer(ends_with("_err"), names_to = "method", values_to = "error") %>%
  mutate(regime = recode(regime, hard_shifted = "Prior shift", clean_overlap = "Greater overlap"),
         method = factor(method, levels = c("uni_err", "bi_ivw_err", "bi_eq_err"),
                         labels = c("Forward", "Inverse\nvariance", "Equal\nweights")))

p4 <- ggplot(tempering, aes(method, error, colour = method, shape = method)) +
  reference(0) +
  geom_point(position = position_jitter(width = .13, height = 0, seed = 6), alpha = .55, size = 1.65) +
  stat_summary(fun = median, fun.min = ~quantile(.x, .25), fun.max = ~quantile(.x, .75),
               geom = "pointrange", linewidth = .7) +
  facet_wrap(~regime, scales = "free_y") +
  method_scales(3) +
  labs(x = NULL, y = "Signed log Bayes factor error (nats)") +
  theme_scholz(legend_position = "none")
save_plot(p4, "fig4_bidirectional_tier_c", 2.7)

mixtures <- bimod_df %>%
  select(separation, seed, ends_with("_overlap"), ends_with("_abs_err")) %>%
  pivot_longer(-c(separation, seed), names_to = c("fit", "metric"), names_pattern = "([^_]+)_(.*)") %>%
  mutate(fit = factor(fit, levels = c("unimodal", "mixture"),
                      labels = c("One component", "Two components")),
         metric = recode(metric, overlap = "BAR overlap", abs_err = "Absolute error (nats)"))
p5 <- ggplot(mixtures, aes(factor(separation), value, colour = fit, shape = fit)) +
  stat_summary(fun = median, fun.min = ~quantile(.x, .25), fun.max = ~quantile(.x, .75),
               geom = "pointrange", position = position_dodge(.4), linewidth = .6) +
  facet_wrap(~metric, scales = "free_y") +
  expand_limits(y = 0) +
  method_scales(2) +
  labs(x = "Separation parameter", y = NULL) +
  theme_scholz()
save_plot(p5, "fig5_bimodal_ablation", 2.8)

# Independent bridges use exactly the same budget as incremental updates.
# Plot that curve once and show the matched-topology refit only where observed.
updates <- inc_df %>%
  mutate(method = factor(method_key,
    levels = c("incremental_attach", "full_rebuild", "indep_bridge_inc", "matched_topo_fresh"),
    labels = c("Update", "Rebuild", "Independent", "Refit, 31 edges"))) %>%
  transmute(m_models, method, `Cumulative calls (thousands)` = cum_evals/1000,
            `Pairwise RMSE (nats)` = pairwise_bf_rmse) %>%
  pivot_longer(-c(m_models, method), names_to = "metric") %>%
  filter(metric == "Pairwise RMSE (nats)" | method %in% c("Update", "Rebuild")) %>%
  group_by(method, m_models, metric) %>%
  summarise(mid = mean(value), lo = min(value), hi = max(value), .groups = "drop") %>%
  mutate(x = m_models + c(-.09, -.03, .03, .09)[as.integer(method)])

p6 <- ggplot(updates, aes(x, mid, colour = method, shape = method, linetype = method)) +
  geom_line(data = filter(updates, method != "Refit, 31 edges"), linewidth = .55) +
  geom_linerange(aes(ymin = lo, ymax = hi), linetype = "solid", linewidth = .5) +
  geom_point(size = 2.3) +
  facet_wrap(~metric, scales = "free_y") +
  scale_x_continuous(breaks = 13:16) +
  scale_y_log10(labels = label_number()) +
  method_scales(4, lines = TRUE) +
  labs(x = "Number of models", y = NULL) +
  theme_scholz()
save_plot(p6, "fig6_incremental_attachment", 3)

# Pair the two estimates on the same posterior draws. Select the graph
# with the smallest mean RMSE within each application, as in the manuscript.
application_pairs <- function(file, label) {
  runs <- read_csv(file.path(paper_root, "results", file), show_col_types = FALSE)
  best <- runs %>%
    filter(startsWith(method_key, "fep_")) %>%
    group_by(method_key) %>%
    summarise(error = mean(rmse), .groups = "drop") %>%
    slice_min(error, n = 1, with_ties = FALSE) %>%
    pull(method_key)
  pairs <- runs %>%
    filter(method_key %in% c("indep_warp3", best)) %>%
    transmute(application = label, replicate = rep + 1,
              method = if_else(method_key == "indep_warp3", "Independent Warp-III", "Selected graph"),
              rmse)
  stopifnot(length(best) == 1L, nrow(pairs) == 6L, all(table(pairs$replicate, pairs$method) == 1))
  pairs
}
pairs <- bind_rows(
  application_pairs("sota_posteriordb.csv", "PosteriorDB (16)"),
  application_pairs("linespots_8model.csv", "Linespots (8)"),
  application_pairs("sblrc_20model_chasm.csv", "PosteriorDB (20)")
) %>% mutate(application = factor(application, levels = unique(application)))

paired_plot <- ggplot(pairs, aes(rmse, replicate)) +
  geom_line(aes(group = replicate), colour = "#868686", linewidth = .5) +
  geom_point(aes(colour = method, shape = method), size = 1.9) +
  facet_wrap(~application, nrow = 1) +
  scale_y_reverse(breaks = 1:3, expand = expansion(add = .5)) +
  scale_x_log10(breaks = c(.01, .02, .05, .1), labels = label_number(accuracy = .01)) +
  method_scales(2) +
  labs(x = "Pairwise RMSE (nats)", y = "Replicate") +
  theme_scholz()
save_plot(paired_plot, "fig_paired_applications", 2.25)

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
bimod_agg <- bimod_df %>%
  group_by(separation, mode_distance_sigma) %>%
  summarise(
    uni_rmse = sqrt(mean(unimodal_abs_err^2)),
    mix_rmse = sqrt(mean(mixture_abs_err^2)),
    uni_ov   = mean(unimodal_overlap),
    mix_ov   = mean(mixture_overlap),
    .groups  = "drop"
  )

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
inc_levels <- c("Incremental Hot-Reload", "Full Graph Rebuild", "Independent Bridge Sampling")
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
# Typst Table 7: Configured sampler failures (Exp 1A + 1B)
# =============================================================================

if (!is.null(summary_json$real_mode_drop_localization)) {
  rmd <- summary_json$real_mode_drop_localization
  nt <- rmd$n_trials
  tab7_df <- tibble(
    Condition = c(
      "Clean BAR control",
      "1A. Forward SMC on one edge",
      "1B. NUTS at one vertex",
      "1C. Tier A without and with reverse check"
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
      sprintf("%d/%d (%d with split R-hat ≤ 1.01)", rmd$nuts_vertex_mode_drop$alarms, nt, rmd$nuts_vertex_mode_drop$n_silent_split_rhat_caught_by_holonomy),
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
    col_names = c("Condition (24 Trials)", "Sampler evidence", "Hol. Alarm (>3)", "LOEO Top-3", "Top-1 Localization"),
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

cat("Generated seven figures (PDF and SVG) and updated the available Typst tables.\n")
