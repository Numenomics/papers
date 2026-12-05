#!/usr/bin/env Rscript
# Analysis script for Paper 3: Bayes-AFL
# Generates vector figures (results/figures/*.svg, *.pdf) and Typst tables (results/tables/*.typ).

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(jsonlite)
  library(scales)
  library(readr)
  library(gridExtra)
  library(grid)
})

# Resolve paths relative to papers/03-bayes-afl/
source("../shared/R/theme_numenomics.R")
source("../shared/R/typst_tables.R")

# Use base grDevices::svg() + cairo_pdf so SVG export works without svglite.
save_fig_vector <- function(plot, path_no_ext, width = 6.2, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  grDevices::svg(paste0(path_no_ext, ".svg"), width = width, height = height)
  print(plot)
  grDevices::dev.off()
  invisible(paste0(path_no_ext, ".svg"))
}

results_dir <- "results"
fig_dir <- file.path(results_dir, "figures")
tab_dir <- file.path(results_dir, "tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)

trace_df <- read_csv(file.path(results_dir, "fuzz_trace.csv"), show_col_types = FALSE)
bench_df <- read_csv(file.path(results_dir, "bench_results.csv"), show_col_types = FALSE)
summary_json <- fromJSON(file.path(results_dir, "bench_summary.json"), simplifyDataFrame = TRUE)

# ---------------------------------------------------------------------------
# Figure 1: Fuzzing Discovery Curve & Diagnostic-Bitmap Growth
# ---------------------------------------------------------------------------

trace_long <- trace_df %>%
  mutate(
    method_label = recode(
      method,
      "bayes_afl" = "Bayes-AFL (coverage-guided)",
      "random_ast" = "Random AST (no feedback)"
    )
  ) %>%
  select(method_label, seed, iteration, cum_solvable_silent, unique_bitmap_states) %>%
  pivot_longer(
    cols = c(cum_solvable_silent, unique_bitmap_states),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = factor(
      metric,
      levels = c("cum_solvable_silent", "unique_bitmap_states"),
      labels = c(
        "A. Cumulative Solvable Silent Failures",
        "B. Diagnostic Coverage-Bitmap States"
      )
    )
  ) %>%
  group_by(method_label, metric_label, iteration) %>%
  summarise(
    mean_val = mean(value),
    se_val = sd(value) / sqrt(n()),
    .groups = "drop"
  )

p1 <- ggplot(trace_long, aes(x = iteration, y = mean_val, color = method_label, fill = method_label)) +
  geom_ribbon(aes(ymin = pmax(0, mean_val - se_val), ymax = mean_val + se_val), alpha = 0.18, color = NA) +
  geom_line(linewidth = 0.95) +
  facet_wrap(~ metric_label, scales = "free_y", ncol = 2) +
  scale_color_manual(
    values = c(
      "Bayes-AFL (coverage-guided)" = unname(numenomics_palette["primary"]),
      "Random AST (no feedback)" = unname(numenomics_palette["accent"])
    )
  ) +
  scale_fill_manual(
    values = c(
      "Bayes-AFL (coverage-guided)" = unname(numenomics_palette["primary"]),
      "Random AST (no feedback)" = unname(numenomics_palette["accent"])
    )
  ) +
  labs(
    x = "Fuzzing iteration",
    y = "Count (mean \u00B1 SE across 3 seeds)",
    color = NULL,
    fill = NULL
  ) +
  theme_numenomics(base_size = 9.5)

save_fig_vector(p1, file.path(fig_dir, "fig1_fuzz_discovery"), width = 6.4, height = 3.1)

# ---------------------------------------------------------------------------
# Figure 2: Solver Failure Taxonomy on Shrunk Counterexamples
# ---------------------------------------------------------------------------

tax_df <- bench_df %>%
  filter(suite == "bayes_afl_shrunk") %>%
  mutate(
    solver_label = factor(
      solver,
      levels = c("pathfinder_is", "bayessort_gen1", "local_hmc", "tempered_smc", "bayessort_gen2", "bayessort_gen3"),
      labels = c("Diag. Laplace IS", "BayesSort Gen-1", "Local HMC", "Tempered SMC", "BayesSort Gen-2", "BayesSort Gen-3")
    ),
    diag_alarm = (!is.na(rhat) & rhat > 1.05) | (!is.na(k_hat) & k_hat > 0.50),
    outcome = case_when(
      silent_fail == 1 ~ "Silent failure",
      flagged_fail == 1 ~ "Flagged failure",
      diag_alarm ~ "Flagged pass",
      TRUE ~ "Strict clean pass"
    )
  ) %>%
  count(solver_label, outcome) %>%
  group_by(solver_label) %>%
  mutate(frac = n / sum(n)) %>%
  ungroup() %>%
  mutate(
    outcome = factor(outcome, levels = c("Silent failure", "Flagged failure", "Flagged pass", "Strict clean pass"))
  )

p2 <- ggplot(tax_df, aes(x = solver_label, y = frac, fill = outcome)) +
  geom_col(width = 0.62, color = "white", linewidth = 0.35) +
  geom_text(
    aes(label = ifelse(frac >= 0.10, percent(frac, accuracy = 1), "")),
    position = position_stack(vjust = 0.5),
    color = "white",
    fontface = "bold",
    size = 3.0
  ) +
  coord_flip() +
  scale_y_continuous(labels = percent_format(accuracy = 1), expand = c(0, 0.01)) +
  scale_fill_manual(
    values = c(
      "Silent failure" = unname(numenomics_palette["accent"]),
      "Flagged failure" = unname(numenomics_palette["gold"]),
      "Flagged pass" = unname(numenomics_palette["secondary"]),
      "Strict clean pass" = unname(numenomics_palette["teal"])
    )
  ) +
  labs(
    x = NULL,
    y = "Share of 10 shrunk counterexamples (3D)",
    fill = NULL
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(panel.grid.major.y = element_blank())

save_fig_vector(p2, file.path(fig_dir, "fig2_solver_taxonomy"), width = 6.2, height = 3.2)

# ---------------------------------------------------------------------------
# Figure 3: Delta-Shrinking (ddmin) AST Compression
# ---------------------------------------------------------------------------

shrink_df <- as_tibble(summary_json$delta_shrinking$records) %>%
  mutate(
    ce_label = paste0("S", seed, "-", slot + 1),
    ce_label = factor(ce_label, levels = rev(ce_label))
  )

shrink_long <- shrink_df %>%
  select(ce_label, nodes_before, nodes_after, warps_before, warps_after) %>%
  pivot_longer(
    cols = -ce_label,
    names_to = c("quantity", "stage"),
    names_sep = "_",
    values_to = "count"
  ) %>%
  mutate(
    quantity_label = factor(
      quantity,
      levels = c("nodes", "warps"),
      labels = c("A. AST Node Count", "B. Diffeomorphic Warp Count")
    ),
    stage_label = factor(stage, levels = c("before", "after"), labels = c("Before ddmin", "After ddmin"))
  )

p3 <- ggplot(shrink_long, aes(x = ce_label, y = count, fill = stage_label)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.65) +
  coord_flip() +
  facet_wrap(~ quantity_label, scales = "free_x", ncol = 2) +
  scale_fill_manual(
    values = c(
      "Before ddmin" = unname(numenomics_palette["light"]),
      "After ddmin" = unname(numenomics_palette["primary"])
    )
  ) +
  labs(
    x = "Counterexample (seed-slot)",
    y = "Count",
    fill = NULL
  ) +
  theme_numenomics(base_size = 9.2) +
  theme(panel.grid.major.y = element_blank())

save_fig_vector(p3, file.path(fig_dir, "fig3_delta_shrinking"), width = 6.4, height = 3.3)

# ---------------------------------------------------------------------------
# Table 1: Fuzzing Campaign Comparison (Bayes-AFL vs Random AST vs Static Suite)
# ---------------------------------------------------------------------------

camp_df <- as_tibble(summary_json$campaigns)
tab1_fuzz <- camp_df %>%
  group_by(method) %>%
  summarise(
    Method = recode(first(method), "bayes_afl" = "Bayes-AFL (ours)", "random_ast" = "Random AST (ablation)"),
    `Solvable Silent` = sprintf("%.1f%% (%.2f\u00A0\u00B1\u00A0%.2f)", 100 * mean(silent_discovery_rate), mean(solvable_silent), sd(solvable_silent)),
    `Oracle Pass (Silent)` = sprintf("%.1f%% (%d/%d)", 100 * sum(solvable_silent) / sum(silent_failures), sum(solvable_silent), sum(silent_failures)),
    `Hygiene Pass` = sprintf("%.1f%%", 100 * mean(hygiene_pass_rate)),
    `Unique Silent Sigs` = sprintf("%.2f\u00A0\u00B1\u00A0%.2f", mean(unique_silent_sigs), sd(unique_silent_sigs)),
    `Bitmap States (SD)` = sprintf("%.1f\u00A0\u00B1\u00A0%.1f", mean(unique_bitmap_states), sd(unique_bitmap_states)),
    .groups = "drop"
  ) %>%
  select(-method)

static_row <- tibble(
  Method = "Static Suite (4 targets, 10D)",
  `Solvable Silent` = sprintf("%.1f%% (1/4 Gen-1)", 100 * summary_json$method_comparison$static_suite$gen1_silent_fail_rate),
  `Oracle Pass (Silent)` = "n/a (curated)",
  `Hygiene Pass` = "100.0%",
  `Unique Silent Sigs` = "1 (fixed)",
  `Bitmap States (SD)` = "n/a (4 targets)"
)

tab1_out <- bind_rows(tab1_fuzz, static_row)
write_typst_table(
  tab1_out,
  file.path(tab_dir, "tab1_campaign_comparison.typ"),
  align = c("left", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Table 2: Solver Failure Taxonomy on Shrunk Minimal Counterexamples
# ---------------------------------------------------------------------------

tax_summary <- bench_df %>%
  filter(suite == "bayes_afl_shrunk") %>%
  mutate(
    solver_order = match(
      solver,
      c("pathfinder_is", "bayessort_gen1", "local_hmc", "tempered_smc", "bayessort_gen2", "bayessort_gen3")
    ),
    Solver = recode(
      solver,
      "pathfinder_is" = "Diag. Laplace IS",
      "bayessort_gen1" = "BayesSort Gen-1",
      "local_hmc" = "Local HMC (4 chains)",
      "tempered_smc" = "Tempered SMC",
      "bayessort_gen2" = "BayesSort Gen-2 (audits)",
      "bayessort_gen3" = "BayesSort Gen-3 (probe)"
    ),
    diag_alarm = (!is.na(rhat) & rhat > 1.05) | (!is.na(k_hat) & k_hat > 0.50),
    strict_pass = (e_true < 0.25) & !diag_alarm
  ) %>%
  group_by(solver_order, Solver) %>%
  summarise(
    `Silent` = sprintf("%.0f%%", 100 * mean(silent_fail)),
    `Flagged` = sprintf("%.0f%%", 100 * mean(flagged_fail)),
    `Acc. / Strict Pass` = sprintf("%.0f%% / %.0f%%", 100 * mean(clean_pass), 100 * mean(strict_pass)),
    `Mean Err` = sprintf("%.3f", mean(e_true)),
    `Mean TVD` = sprintf("%.3f", mean(tvd)),
    `Mean SWD` = sprintf("%.3f", mean(swd)),
    `Mean Evals` = format(round(mean(evals)), big.mark = ","),
    .groups = "drop"
  ) %>%
  arrange(solver_order) %>%
  select(-solver_order)

write_typst_table(
  tax_summary,
  file.path(tab_dir, "tab2_solver_taxonomy.typ"),
  align = c("left", "right", "right", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Table 3: Tier B Non-Fuzzed Transfer Suite
# ---------------------------------------------------------------------------

tier_b_tab <- bench_df %>%
  filter(
    suite == "tier_b_hierarchical",
    solver %in% c("pathfinder_is", "local_hmc", "tempered_smc", "bayessort_gen3")
  ) %>%
  mutate(
    model_order = match(
      target,
      c(
        "tierB_centered_hier_funnel_6d",
        "tierB_bimodal_mix_regression_4d",
        "tierB_robust_student_t_reg_5d",
        "tierB_sparse_horseshoe_6d",
        "tierB_corr_logistic_reg_5d",
        "tierB_prior_data_conflict_4d"
      )
    ),
    solver_order = match(solver, c("pathfinder_is", "local_hmc", "tempered_smc", "bayessort_gen3")),
    Model = recode(
      target,
      "tierB_centered_hier_funnel_6d" = "Centered Funnel Prior (6D, syn.)",
      "tierB_bimodal_mix_regression_4d" = "Bimodal Gaussian Mix (4D, syn.)",
      "tierB_robust_student_t_reg_5d" = "Rotated Student-t (5D, syn.)",
      "tierB_sparse_horseshoe_6d" = "Global-Scale Shrinkage (6D)",
      "tierB_corr_logistic_reg_5d" = "Corr. Logistic Reg (5D)",
      "tierB_prior_data_conflict_4d" = "Prior-Data Conflict (4D)"
    ),
    Solver = recode(
      solver,
      "pathfinder_is" = "Diag. Laplace IS",
      "local_hmc" = "Local HMC",
      "tempered_smc" = "Tempered SMC",
      "bayessort_gen3" = "BayesSort Gen-3"
    ),
    Diagnostic = case_when(
      !is.na(rhat) ~ sprintf("R-hat=%.3f", rhat),
      !is.na(k_hat) ~ sprintf("k-hat=%.3f", k_hat),
      TRUE ~ "--"
    ),
    diag_alarm = (!is.na(rhat) & rhat > 1.05) | (!is.na(k_hat) & k_hat > 0.50),
    Outcome = case_when(
      silent_fail == 1 ~ "Silent fail",
      flagged_fail == 1 ~ "Flagged fail",
      diag_alarm ~ "Flagged pass",
      TRUE ~ "Strict pass"
    )
  ) %>%
  arrange(model_order, solver_order) %>%
  transmute(
    Model,
    Solver,
    Stage = as.character(stage_used),
    Evals = format(round(evals), big.mark = ","),
    Error = sprintf("%.3f", e_true),
    TVD = sprintf("%.3f", tvd),
    Diagnostic,
    Outcome
  )

write_typst_table(
  tier_b_tab,
  file.path(tab_dir, "tab3_tier_b_transfer.typ"),
  align = c("left", "left", "right", "right", "right", "right", "right", "left")
)

# ---------------------------------------------------------------------------
# Figure 4: Closed-Loop 8D Co-Evolution & Dimensional Scaling (4D -> 12D)
# ---------------------------------------------------------------------------

coevol_df <- read_csv(file.path(results_dir, "coevolution_redteam.csv"), show_col_types = FALSE)
scale_df <- read_csv(file.path(results_dir, "dim_scaling.csv"), show_col_types = FALSE)

coevol_plot_df <- coevol_df %>%
  mutate(
    gen_label = factor(
      target_solver,
      levels = c("bayessort_gen1", "bayessort_gen2", "bayessort_gen3"),
      labels = c("Gen-1", "Gen-2", "Gen-3")
    )
  ) %>%
  group_by(gen_label) %>%
  summarise(
    `Solvable silent fail` = mean(silent_discovery_rate),
    `Accuracy pass` = mean(clean_pass_rate),
    .groups = "drop"
  ) %>%
  pivot_longer(cols = c(`Solvable silent fail`, `Accuracy pass`), names_to = "metric", values_to = "rate") %>%
  mutate(metric = factor(metric, levels = c("Solvable silent fail", "Accuracy pass")))

p4a <- ggplot(coevol_plot_df, aes(x = gen_label, y = rate, fill = metric)) +
  geom_col(position = position_dodge(width = 0.68), width = 0.60, color = "white", linewidth = 0.3) +
  geom_text(
    aes(label = percent(rate, accuracy = 0.1)),
    position = position_dodge(width = 0.68),
    vjust = -0.35,
    size = 2.6,
    fontface = "bold",
    color = "#1F2937"
  ) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 0.88), expand = c(0, 0.01)) +
  scale_fill_manual(
    values = c(
      "Solvable silent fail" = unname(numenomics_palette["accent"]),
      "Accuracy pass" = unname(numenomics_palette["teal"])
    )
  ) +
  labs(
    title = "A. Direct 8D Red-Teaming (Gen-1 -> Gen-3)",
    x = "Target BayesSort generation",
    y = "Rate across 3 x 8 red-team evals",
    fill = NULL
  ) +
  theme_numenomics(base_size = 8.8) +
  theme(
    plot.title = element_text(size = 9.2, face = "bold"),
    legend.position = "bottom"
  )

scale_long <- scale_df %>%
  transmute(
    dim_label = factor(paste0(dim, "D"), levels = c("4D", "8D", "12D")),
    `Exact eval` = exact_eval_ms,
    `Sample + grad` = exact_sample_ms,
    `Red hygiene` = hygiene_ms,
    total_ms = pushforward_total_ms
  ) %>%
  pivot_longer(
    cols = c(`Exact eval`, `Sample + grad`, `Red hygiene`),
    names_to = "component",
    values_to = "ms"
  ) %>%
  mutate(component = factor(component, levels = c("Red hygiene", "Sample + grad", "Exact eval")))

p4b <- ggplot(scale_long, aes(x = dim_label, y = ms, fill = component)) +
  geom_col(width = 0.56, color = "white", linewidth = 0.3) +
  geom_text(
    data = scale_df %>% mutate(dim_label = factor(paste0(dim, "D"), levels = c("4D", "8D", "12D"))),
    aes(x = dim_label, y = pushforward_total_ms, label = sprintf("%.1f ms", pushforward_total_ms)),
    inherit.aes = FALSE,
    vjust = -0.35,
    size = 2.7,
    fontface = "bold",
    color = "#1F2937"
  ) +
  scale_y_continuous(limits = c(0, max(scale_df$pushforward_total_ms) * 1.24), expand = c(0, 0.01)) +
  scale_fill_manual(
    values = c(
      "Exact eval" = unname(numenomics_palette["primary"]),
      "Sample + grad" = unname(numenomics_palette["gold"]),
      "Red hygiene" = unname(numenomics_palette["light"])
    )
  ) +
  labs(
    title = "B. Exact Pushforward Cost (4D -> 12D)",
    x = "Target dimension",
    y = "Exact ground-truth time (ms / cand)",
    fill = NULL
  ) +
  theme_numenomics(base_size = 8.8) +
  theme(
    plot.title = element_text(size = 9.2, face = "bold"),
    legend.position = "bottom"
  )

pdf(NULL)
g4 <- arrangeGrob(p4a, p4b, ncol = 2)
invisible(dev.off())
cairo_pdf(file.path(fig_dir, "fig4_coevolution_scaling.pdf"), width = 6.6, height = 3.25)
grid.draw(g4)
invisible(dev.off())
grDevices::svg(file.path(fig_dir, "fig4_coevolution_scaling.svg"), width = 6.6, height = 3.25)
grid.draw(g4)
invisible(dev.off())

# ---------------------------------------------------------------------------
# Table 4: Closed-Loop Two-Player Co-Evolution (Direct 8D Red-Teaming)
# ---------------------------------------------------------------------------

coevol_by_gen <- summary_json$closed_loop_coevolution$by_generation
gen_keys <- c("bayessort_gen1", "bayessort_gen2", "bayessort_gen3")
gen_labels <- c("BayesSort Gen-1", "BayesSort Gen-2 (audits)", "BayesSort Gen-3 (probe)")

tab4_out <- bind_rows(lapply(seq_along(gen_keys), function(i) {
  g <- coevol_by_gen[[gen_keys[i]]]
  tibble(
    `Target Generation` = gen_labels[i],
    `Solvable / Raw Silent` = sprintf("%d/%d (%.1f%%) / %d/%d", g$total_solvable_silent, g$total_evaluations, 100 * g$mean_silent_discovery_rate, g$total_silent_failures, g$total_evaluations),
    `Acc. Pass` = sprintf("%.1f%%", 100 * g$mean_clean_pass_rate),
    `Mean Err` = sprintf("%.3f", g$mean_e_true),
    `Mean TVD` = sprintf("%.3f", g$mean_tvd),
    `Mean Evals` = format(round(g$mean_evals), big.mark = ",")
  )
}))

write_typst_table(
  tab4_out,
  file.path(tab_dir, "tab4_coevolution_redteam.typ"),
  align = c("left", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Table 5: Dimensional Scaling (4D -> 8D -> 12D)
# ---------------------------------------------------------------------------

tab5_out <- scale_df %>%
  transmute(
    Dim = paste0(dim, "D"),
    `Sample+Grad (ms)` = sprintf("%.2f", exact_sample_ms),
    `Exact Eval (ms)` = sprintf("%.2f", exact_eval_ms),
    `Hygiene (ms)` = sprintf("%.2f", hygiene_ms),
    `Total GT (ms/cand)` = sprintf("%.2f", pushforward_total_ms),
    `Solvable Silent` = sprintf("%.1f%%", 100 * mean_silent_discovery_rate),
    `Hygiene / Oracle` = sprintf("%.0f%% / %.0f%%", 100 * mean_hygiene_pass_rate, 100 * mean_oracle_pass_rate)
  )

write_typst_table(
  tab5_out,
  file.path(tab_dir, "tab5_dim_scaling.typ"),
  align = c("left", "right", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Table 6: BlackJAX SOTA Reference Points & posteriordb Static Comparison
# ---------------------------------------------------------------------------

sota_csv_path <- file.path(results_dir, "sota_posteriordb.csv")
sota_json_path <- file.path(results_dir, "sota_posteriordb.json")

if (file.exists(sota_csv_path) && file.exists(sota_json_path)) {
  sota_df <- read_csv(sota_csv_path, show_col_types = FALSE)
  sota_json <- fromJSON(sota_json_path, simplifyDataFrame = TRUE)

  agg_shrunk <- sota_json$aggregates$bayes_afl_shrunk
  agg_pdb <- sota_json$aggregates$posteriordb
  gen3_ref <- bench_df %>%
    filter(suite == "bayes_afl_shrunk", solver == "bayessort_gen3") %>%
    mutate(
      diag_alarm = (!is.na(rhat) & rhat > 1.05) | (!is.na(k_hat) & k_hat > 0.50),
      strict_pass = (e_true < 0.25) & !diag_alarm
    )

  sota_strict_rate <- function(suite_name, solver_name) {
    sub <- sota_df %>% filter(suite == suite_name, solver == solver_name)
    if (solver_name == "blackjax_nuts") {
      ok <- (sub$e_true < 0.25) & (is.na(sub$rhat) | sub$rhat <= 1.05) & (is.na(sub$divergences) | sub$divergences == 0)
    } else {
      ok <- (sub$e_true < 0.25) & (is.na(sub$k_hat) | sub$k_hat <= 0.50)
    }
    mean(ok)
  }

  pdb_models <- c("eight_schools_centered", "low_dim_gauss_mix", "blr")
  pdb_labels <- c("  eight-schools (10D)", "  gauss-mix (5D)", "  blr (6D)")

  pdb_detail_rows <- bind_rows(lapply(seq_along(pdb_models), function(i) {
    sub_n <- sota_df %>% filter(suite == "posteriordb", target == pdb_models[i], solver == "blackjax_nuts")
    sub_p <- sota_df %>% filter(suite == "posteriordb", target == pdb_models[i], solver == "blackjax_multipathfinder")
    n_alarm <- (!is.na(sub_n$rhat) & sub_n$rhat > 1.05) | (!is.na(sub_n$divergences) & sub_n$divergences > 0)
    p_alarm <- !is.na(sub_p$k_hat) & sub_p$k_hat > 0.50
    out_n <- ifelse(sub_n$silent_fail == 1, "Silent", ifelse(sub_n$flagged_fail == 1, "Flagged fail", ifelse(n_alarm, "Flagged pass", "Strict pass")))
    out_p <- ifelse(sub_p$silent_fail == 1, "Silent", ifelse(sub_p$flagged_fail == 1, "Flagged fail", ifelse(p_alarm, "Flagged pass", "Strict pass")))
    diag_n <- ifelse(!is.na(sub_n$divergences) & sub_n$divergences > 0,
                     sprintf("R-hat=%.3f (%d div)", sub_n$rhat, sub_n$divergences),
                     sprintf("R-hat=%.3f", sub_n$rhat))
    tibble(
      `Benchmark / Target` = pdb_labels[i],
      Solver = "NUTS / MPF",
      `Outcome (Silent / Acc. / Strict)` = paste0(out_n, " / ", out_p),
      Error = sprintf("%.3f / %.3f", sub_n$e_true, sub_p$e_true),
      TVD = "--",
      Diagnostic = sprintf("%s / k-hat=%.3f", diag_n, sub_p$k_hat)
    )
  }))

  tab6_out <- bind_rows(
    tibble(
      `Benchmark / Target` = c(
        "Bayes-AFL Shrunk (10, 3D)",
        "Bayes-AFL Shrunk (10, 3D)",
        "Bayes-AFL Shrunk (10, 3D)",
        "posteriordb Static (3)",
        "posteriordb Static (3)"
      ),
      Solver = c(
        "BlackJAX NUTS",
        "BlackJAX MPF",
        "BayesSort Gen-3",
        "BlackJAX NUTS",
        "BlackJAX MPF"
      ),
      `Outcome (Silent / Acc. / Strict)` = c(
        sprintf("%.0f%% / %.0f%% / %.0f%%", 100 * agg_shrunk$blackjax_nuts$silent_fail_rate, 100 * agg_shrunk$blackjax_nuts$clean_pass_rate, 100 * sota_strict_rate("bayes_afl_shrunk", "blackjax_nuts")),
        sprintf("%.0f%% / %.0f%% / %.0f%%", 100 * agg_shrunk$blackjax_multipathfinder$silent_fail_rate, 100 * agg_shrunk$blackjax_multipathfinder$clean_pass_rate, 100 * sota_strict_rate("bayes_afl_shrunk", "blackjax_multipathfinder")),
        sprintf("%.0f%% / %.0f%% / %.0f%%", 100 * mean(gen3_ref$silent_fail), 100 * mean(gen3_ref$clean_pass), 100 * mean(gen3_ref$strict_pass)),
        sprintf("%.0f%% / %.0f%% / %.1f%%", 100 * agg_pdb$blackjax_nuts$silent_fail_rate, 100 * agg_pdb$blackjax_nuts$clean_pass_rate, 100 * sota_strict_rate("posteriordb", "blackjax_nuts")),
        sprintf("%.0f%% / %.0f%% / %.0f%%", 100 * agg_pdb$blackjax_multipathfinder$silent_fail_rate, 100 * agg_pdb$blackjax_multipathfinder$clean_pass_rate, 100 * sota_strict_rate("posteriordb", "blackjax_multipathfinder"))
      ),
      Error = c(
        sprintf("%.3f", agg_shrunk$blackjax_nuts$mean_err),
        sprintf("%.3f", agg_shrunk$blackjax_multipathfinder$mean_err),
        sprintf("%.3f", mean(gen3_ref$e_true)),
        sprintf("%.3f", agg_pdb$blackjax_nuts$mean_err),
        sprintf("%.3f", agg_pdb$blackjax_multipathfinder$mean_err)
      ),
      TVD = c(
        sprintf("%.3f", agg_shrunk$blackjax_nuts$mean_tvd),
        sprintf("%.3f", agg_shrunk$blackjax_multipathfinder$mean_tvd),
        sprintf("%.3f", mean(gen3_ref$tvd)),
        "--",
        "--"
      ),
      Diagnostic = c(
        sprintf("med R-hat=%.3f", agg_shrunk$blackjax_nuts$median_rhat),
        sprintf("med k-hat=%.3f", agg_shrunk$blackjax_multipathfinder$median_khat),
        sprintf("med k-hat=%.3f", median(gen3_ref$k_hat, na.rm = TRUE)),
        sprintf("med R-hat=%.3f", agg_pdb$blackjax_nuts$median_rhat),
        sprintf("med k-hat=%.3f", agg_pdb$blackjax_multipathfinder$median_khat)
      )
    ),
    pdb_detail_rows
  )

  write_typst_table(
    tab6_out,
    file.path(tab_dir, "tab6_sota_posteriordb.typ"),
    align = c("left", "left", "left", "right", "right", "right")
  )
}

cat("[ok] Generated 4 vector figures and 6 Typst tables in results/\n")
