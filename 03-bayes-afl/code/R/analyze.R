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
    outcome = case_when(
      silent_fail == 1 ~ "Silent failure",
      flagged_fail == 1 ~ "Flagged failure",
      flagged_pass == 1 ~ "Flagged pass",
      strict_pass == 1 ~ "Strict clean pass",
      TRUE ~ "Flagged failure"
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
      "Flagged pass" = unname(numenomics_palette["purple"]),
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
# Figure 3: Greedy shrinking AST Compression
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
    stage_label = factor(stage, levels = c("before", "after"), labels = c("Before shrinking", "After shrinking"))
  )

p3 <- ggplot(shrink_long, aes(x = ce_label, y = count, fill = stage_label)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.65) +
  coord_flip() +
  facet_wrap(~ quantity_label, scales = "free_x", ncol = 2) +
  scale_fill_manual(
    values = c(
      "Before shrinking" = unname(numenomics_palette["light"]),
      "After shrinking" = unname(numenomics_palette["primary"])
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
  `Solvable Silent` = "n/a (no oracle gate)",
  `Oracle Pass (Silent)` = "n/a (curated)",
  `Hygiene Pass` = "n/a (static)",
  `Unique Silent Sigs` = "1 raw (Gen-1)",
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
    )
  ) %>%
  group_by(solver_order, Solver) %>%
  summarise(
    `Silent` = sprintf("%.0f%%", 100 * mean(silent_fail)),
    `Flagged fail` = sprintf("%.0f%%", 100 * mean(flagged_fail)),
    `Acc. / Strict Pass` = sprintf("%.0f%% / %.0f%%", 100 * mean(accuracy_pass), 100 * mean(strict_pass)),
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
      !is.na(rhat) ~ sprintf("$hat(R) = %.3f$", rhat),
      !is.na(k_hat) ~ sprintf("$hat(k) = %.3f$", k_hat),
      TRUE ~ "n/a"
    ),
    Outcome = case_when(
      silent_fail == 1 ~ "Silent fail",
      flagged_fail == 1 ~ "Flagged fail",
      flagged_pass == 1 ~ "Flagged pass",
      strict_pass == 1 ~ "Strict pass",
      TRUE ~ "Flagged fail"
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
    `Accuracy pass` = mean(accuracy_pass_rate),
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
    `4-Way (SP/FP/FF/SF)` = sprintf("%d / %d / %d / %d", g$total_strict_pass, g$total_flagged_pass, g$total_flagged_fail, g$total_silent_fail),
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
    `Hygiene / Oracle (chk)` = sprintf("%.0f%% / %.0f%%", 100 * mean_hygiene_pass_rate, 100 * mean_oracle_pass_rate)
  )

write_typst_table(
  tab5_out,
  file.path(tab_dir, "tab5_dim_scaling.typ"),
  align = c("left", "right", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Table 6: 5-Sampler Cross-Library Benchmark (Frozen Panel & posteriordb)
# ---------------------------------------------------------------------------

sota_csv_path <- file.path(results_dir, "sota_posteriordb.csv")
sota_json_path <- file.path(results_dir, "sota_posteriordb.json")

if (!file.exists(sota_csv_path) || !file.exists(sota_json_path)) {
  stop("Missing results/sota_posteriordb.csv or results/sota_posteriordb.json; run run_sota_posteriordb.py first.")
}

sota_df <- read_csv(sota_csv_path, show_col_types = FALSE)
sota_json <- fromJSON(sota_json_path, simplifyDataFrame = TRUE)

agg_shrunk <- sota_json$aggregates$bayes_afl_shrunk
agg_pdb <- sota_json$aggregates$posteriordb
gen3_ref <- bench_df %>%
  filter(suite == "bayes_afl_shrunk", solver == "bayessort_gen3")

solver_order_5 <- c(
  "blackjax_nuts_diag",
  "blackjax_nuts_dense",
  "numpyro_nuts_diag",
  "blackjax_adaptive_smc",
  "blackjax_multipathfinder"
)
solver_labels_5 <- c(
  "blackjax_nuts_diag" = "BlackJAX NUTS (diag)",
  "blackjax_nuts_dense" = "BlackJAX NUTS (dense)",
  "numpyro_nuts_diag" = "NumPyro NUTS (diag)",
  "blackjax_adaptive_smc" = "BlackJAX Adaptive SMC",
  "blackjax_multipathfinder" = "BlackJAX MPF (raw IS)"
)

fmt_k <- function(x) format(round(x), big.mark = ",", trim = TRUE)

shrunk_rows <- bind_rows(lapply(solver_order_5, function(sv) {
  m <- agg_shrunk[[sv]]
  tibble(
    Suite = "Frozen 3D (10)",
    Solver = unname(solver_labels_5[sv]),
    `Silent / Acc. / Strict` = sprintf("%d/10 / %d/10 / %d/10", m$silent_fail_count, m$accuracy_pass_count, m$strict_pass_count),
    `Mean Err` = sprintf("%.3f", m$mean_err),
    `Mean TVD` = sprintf("%.3f", m$mean_tvd),
    `Med. Grads (W+S)` = ifelse(m$median_total_grad == 0, "0", sprintf("%s (%s+%s)", fmt_k(m$median_total_grad), fmt_k(m$median_warmup_grad), fmt_k(m$median_sample_grad))),
    `Med. log_p` = fmt_k(m$median_total_val)
  )
}))

gen3_row <- tibble(
  Suite = "Frozen 3D (10)",
  Solver = "BayesSort Gen-3 (ours)",
  `Silent / Acc. / Strict` = sprintf("%d/10 / %d/10 / %d/10", sum(gen3_ref$silent_fail), sum(gen3_ref$accuracy_pass), sum(gen3_ref$strict_pass)),
  `Mean Err` = sprintf("%.3f", mean(gen3_ref$e_true)),
  `Mean TVD` = sprintf("%.3f", mean(gen3_ref$tvd)),
  `Med. Grads (W+S)` = "--",
  `Med. log_p` = fmt_k(median(gen3_ref$evals))
)

pdb_rows <- bind_rows(lapply(c("blackjax_nuts_diag", "blackjax_multipathfinder"), function(sv) {
  m <- agg_pdb[[sv]]
  tibble(
    Suite = "posteriordb (3)",
    Solver = unname(solver_labels_5[sv]),
    `Silent / Acc. / Strict` = sprintf("%d/3 / %d/3 / %d/3", m$silent_fail_count, m$accuracy_pass_count, m$strict_pass_count),
    `Mean Err` = sprintf("%.3f", m$mean_err),
    `Mean TVD` = "--",
    `Med. Grads (W+S)` = sprintf("%s (%s+%s)", fmt_k(m$median_total_grad), fmt_k(m$median_warmup_grad), fmt_k(m$median_sample_grad)),
    `Med. log_p` = fmt_k(m$median_total_val)
  )
}))

tab6_out <- bind_rows(shrunk_rows, gen3_row, pdb_rows)

write_typst_table(
  tab6_out,
  file.path(tab_dir, "tab6_sota_posteriordb.typ"),
  align = c("left", "left", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Table 7: Cross-Library Red-Team Suites (Oracle-Solvable, Hier. LC, 4D-8D Stress)
# ---------------------------------------------------------------------------

rt_suites <- c("oracle_solvable_redteam", "hierarchical_latent_class", "stress_redteam")
rt_suite_labels <- c(
  "oracle_solvable_redteam" = "Oracle-Solvable (4, 3D-4D)",
  "hierarchical_latent_class" = "Stan-Like Hier. LC (3, 4D-5D)",
  "stress_redteam" = "Stress Red-Team (6, 4D-8D)"
)

tab7_out <- bind_rows(lapply(rt_suites, function(sn) {
  agg_s <- sota_json$aggregates[[sn]]
  bind_rows(lapply(solver_order_5, function(sv) {
    m <- agg_s[[sv]]
    tibble(
      Suite = unname(rt_suite_labels[sn]),
      Solver = unname(solver_labels_5[sv]),
      `Silent Fail` = sprintf("%d/%d (%.0f%%)", m$silent_fail_count, m$n_targets, 100 * m$silent_fail_rate),
      `Strict / Flagged` = sprintf("%d / %d", m$strict_pass_count, m$flagged_pass_count + m$flagged_fail_count),
      `Mean Err` = sprintf("%.3f", m$mean_err),
      `Mean TVD` = sprintf("%.3f", m$mean_tvd),
      `Med. Total Grads` = fmt_k(m$median_total_grad),
      `Med. Total log_p` = fmt_k(m$median_total_val)
    )
  }))
}))

write_typst_table(
  tab7_out,
  file.path(tab_dir, "tab7_cross_library_redteam.typ"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Figure 5: Cross-Library Silent-Failure Rates & Exact Evaluation Budgets
# ---------------------------------------------------------------------------

fig5_suites <- c("bayes_afl_shrunk", "oracle_solvable_redteam", "hierarchical_latent_class", "stress_redteam")
fig5_suite_labels <- c(
  "bayes_afl_shrunk" = "Frozen 3D\n(10 targets)",
  "oracle_solvable_redteam" = "Oracle-Solvable\n(4 targets)",
  "hierarchical_latent_class" = "Stan Hier. LC\n(3 targets)",
  "stress_redteam" = "4D-8D Stress\n(6 targets)"
)

sf_plot_df <- sota_df %>%
  filter(suite %in% fig5_suites) %>%
  group_by(suite, solver) %>%
  summarise(sf_rate = mean(silent_fail), .groups = "drop") %>%
  mutate(
    suite_label = factor(suite, levels = fig5_suites, labels = unname(fig5_suite_labels[fig5_suites])),
    solver_label = factor(
      solver,
      levels = solver_order_5,
      labels = c("BJ NUTS\n(diag)", "BJ NUTS\n(dense)", "NumPyro\nNUTS", "BJ Adapt.\nSMC", "BJ MPF\n(raw IS)")
    )
  )

p5a <- ggplot(sf_plot_df, aes(x = solver_label, y = sf_rate, fill = suite_label)) +
  geom_col(position = position_dodge(width = 0.76), width = 0.68, color = "white", linewidth = 0.25) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1.08), expand = c(0, 0.01)) +
  scale_fill_manual(
    values = c(
      "Frozen 3D\n(10 targets)" = unname(numenomics_palette["primary"]),
      "Oracle-Solvable\n(4 targets)" = unname(numenomics_palette["accent"]),
      "Stan Hier. LC\n(3 targets)" = unname(numenomics_palette["gold"]),
      "4D-8D Stress\n(6 targets)" = unname(numenomics_palette["purple"])
    )
  ) +
  labs(
    title = "A. Silent-Failure Rate Across 5 Production Samplers",
    x = NULL,
    y = "Silent-failure rate",
    fill = NULL
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(
    plot.title = element_text(size = 8.9, face = "bold"),
    legend.position = "bottom",
    legend.key.size = unit(0.32, "cm"),
    axis.text.x = element_text(size = 7.4)
  )

budget_df <- sota_df %>%
  filter(suite == "bayes_afl_shrunk") %>%
  mutate(forward_only = pmax(0, total_val_evals - total_grad_evals)) %>%
  group_by(solver) %>%
  summarise(
    `Warmup / fit grads` = mean(warmup_grad_evals) / 1000,
    `Sampling grads` = mean(sample_grad_evals) / 1000,
    `Forward-only log_p` = mean(forward_only) / 1000,
    .groups = "drop"
  ) %>%
  pivot_longer(cols = -solver, names_to = "component", values_to = "k_evals") %>%
  mutate(
    solver_label = factor(
      solver,
      levels = rev(solver_order_5),
      labels = rev(c("BJ NUTS (diag)", "BJ NUTS (dense)", "NumPyro NUTS", "BJ Adapt. SMC", "BJ MPF (raw IS)"))
    ),
    component = factor(component, levels = c("Forward-only log_p", "Sampling grads", "Warmup / fit grads"))
  )

p5b <- ggplot(budget_df, aes(x = solver_label, y = k_evals, fill = component)) +
  geom_col(width = 0.62, color = "white", linewidth = 0.25) +
  coord_flip() +
  scale_y_continuous(expand = c(0, 0.5)) +
  scale_fill_manual(
    values = c(
      "Warmup / fit grads" = unname(numenomics_palette["gold"]),
      "Sampling grads" = unname(numenomics_palette["primary"]),
      "Forward-only log_p" = unname(numenomics_palette["teal"])
    )
  ) +
  labs(
    title = "B. Mean Reported Eval Budget (Frozen 3D)",
    x = NULL,
    y = "Mean reported evaluations (thousands)",
    fill = NULL
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(
    plot.title = element_text(size = 8.9, face = "bold"),
    legend.position = "bottom",
    legend.key.size = unit(0.32, "cm"),
    panel.grid.major.y = element_blank()
  )

pdf(NULL)
g5 <- arrangeGrob(p5a, p5b, ncol = 2, widths = c(1.15, 1.0))
invisible(dev.off())
cairo_pdf(file.path(fig_dir, "fig5_cross_library_silent.pdf"), width = 6.8, height = 3.45)
grid.draw(g5)
invisible(dev.off())
grDevices::svg(file.path(fig_dir, "fig5_cross_library_silent.svg"), width = 6.8, height = 3.45)
grid.draw(g5)
invisible(dev.off())

# ---------------------------------------------------------------------------
# Table 8: Automated 4D-5D Stan-Like Hierarchical AST Fuzzing and greedy shrinking
# ---------------------------------------------------------------------------

hier_csv_path <- file.path(results_dir, "hier_fuzz.csv")
if (file.exists(hier_csv_path)) {
  hier_df <- read_csv(hier_csv_path, show_col_types = FALSE)

  short_warp <- function(s) {
    s <- gsub("PartiallyCenteredGroupFunnel", "PCGF", s)
    s <- gsub("LocalGlobalHorseshoeWarp", "Horseshoe", s)
    s <- gsub("CorrelatedLogisticSkewBlock", "CorrLogit", s)
    s <- gsub("OrthogonalMix", "Orth", s)
    s
  }

  hier_tab <- hier_df %>%
    mutate(
      solver_order = match(solver, c("bayessort_gen1", "blackjax_nuts_diag", "bayessort_gen3")),
      Target = sprintf("%s (%dD)", hce_id, dim),
      `Reduced AST` = short_warp(sig_after),
      `Warps / Int.` = sprintf("%d->%d / %.2f->%.2f", warps_before, warps_after, intensity_before, intensity_after),
      Solver = recode(
        solver,
        "bayessort_gen1" = "BayesSort Gen-1",
        "blackjax_nuts_diag" = "BlackJAX NUTS",
        "bayessort_gen3" = "BayesSort Gen-3"
      ),
      Diagnostic = case_when(
        !is.na(rhat) ~ sprintf("$hat(R) = %.3f$ (%dd)", rhat, divergences),
        !is.na(k_hat) ~ sprintf("$hat(k) = %.3f$", k_hat),
        TRUE ~ "n/a"
      ),
      Outcome = case_when(
        silent_fail == 1 ~ "Silent fail",
        flagged_fail == 1 ~ "Flagged fail",
        strict_pass == 1 ~ "Strict pass",
        accuracy_pass == 1 ~ "Flagged pass",
        TRUE ~ "Flagged fail"
      )
    ) %>%
    arrange(hce_id, solver_order) %>%
    transmute(
      Target,
      `Reduced AST`,
      `Warps / Int.`,
      Solver,
      Err = sprintf("%.3f", e_true),
      TVD = sprintf("%.3f", tvd),
      Diagnostic,
      Outcome
    )

  write_typst_table(
    hier_tab,
    file.path(tab_dir, "tab8_hier_fuzz.typ"),
    align = c("left", "left", "right", "left", "right", "right", "right", "left")
  )
  cat("[ok] Generated 5 vector figures and 8 Typst tables in results/\n")
} else {
  cat("[ok] Generated 5 vector figures and 7 Typst tables in results/\n")
}
