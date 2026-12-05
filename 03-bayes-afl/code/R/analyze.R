#!/usr/bin/env Rscript
# Analysis script for Paper 3: Bayes-AFL (Harlequin #108 + #102)
# Generates vector figures (results/figures/*.svg, *.pdf) and Typst tables (results/tables/*.typ).

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(jsonlite)
  library(scales)
  library(readr)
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
    y = "Count (mean +/- SE across 3 seeds)",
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
      levels = c("pathfinder_is", "bayessort_gen1", "local_hmc", "bayessort_gen2", "tempered_smc"),
      labels = c("Pathfinder IS", "BayesSort Gen-1", "Local HMC", "BayesSort Gen-2", "Tempered SMC")
    ),
    outcome = case_when(
      silent_fail == 1 ~ "Silent failure",
      flagged_fail == 1 ~ "Flagged failure",
      TRUE ~ "Clean pass"
    )
  ) %>%
  count(solver_label, outcome) %>%
  group_by(solver_label) %>%
  mutate(frac = n / sum(n)) %>%
  ungroup() %>%
  mutate(
    outcome = factor(outcome, levels = c("Silent failure", "Flagged failure", "Clean pass"))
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
      "Clean pass" = unname(numenomics_palette["teal"])
    )
  ) +
  labs(
    x = NULL,
    y = "Share of 10 shrunk minimal counterexamples",
    fill = NULL
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(panel.grid.major.y = element_blank())

save_fig_vector(p2, file.path(fig_dir, "fig2_solver_taxonomy"), width = 6.2, height = 3.0)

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
    `Solvable Silent Rate` = sprintf("%.1f%% (%.2f/run)", 100 * mean(silent_discovery_rate), mean(solvable_silent)),
    `Oracle Gate Pass` = sprintf("%.1f%%", 100 * mean(oracle_pass_rate)),
    `Hygiene Pass` = sprintf("%.1f%%", 100 * mean(hygiene_pass_rate)),
    `Unique Silent Sigs` = sprintf("%.2f", mean(unique_silent_sigs)),
    `Bitmap States` = sprintf("%.1f +/- %.1f", mean(unique_bitmap_states), sd(unique_bitmap_states)),
    .groups = "drop"
  ) %>%
  select(-method)

static_row <- tibble(
  Method = "Static Suite (Harlequin, 4 targets)",
  `Solvable Silent Rate` = sprintf("%.1f%% (1/4 Gen-1)", 100 * summary_json$method_comparison$static_suite$gen1_silent_fail_rate),
  `Oracle Gate Pass` = "100.0% (curated)",
  `Hygiene Pass` = "100.0%",
  `Unique Silent Sigs` = "1 (fixed)",
  `Bitmap States` = "4 (static)"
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
    solver_order = match(solver, c("pathfinder_is", "bayessort_gen1", "local_hmc", "bayessort_gen2", "tempered_smc")),
    Solver = recode(
      solver,
      "pathfinder_is" = "Pathfinder IS",
      "bayessort_gen1" = "BayesSort Gen-1",
      "local_hmc" = "Local HMC (4 chains)",
      "bayessort_gen2" = "BayesSort Gen-2 (hardened)",
      "tempered_smc" = "Tempered SMC"
    )
  ) %>%
  group_by(solver_order, Solver) %>%
  summarise(
    `Silent Fail` = sprintf("%.0f%%", 100 * mean(silent_fail)),
    `Flagged Fail` = sprintf("%.0f%%", 100 * mean(flagged_fail)),
    `Clean Pass` = sprintf("%.0f%%", 100 * mean(clean_pass)),
    `Mean e_true` = sprintf("%.3f", mean(e_true)),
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
# Table 3: Tier B Realistic Hierarchical & Mixture Transfer
# ---------------------------------------------------------------------------

tier_b_tab <- bench_df %>%
  filter(suite == "tier_b_hierarchical") %>%
  mutate(
    Model = recode(
      target,
      "tierB_centered_hier_funnel_6d" = "Centered Funnel (6D)",
      "tierB_bimodal_mix_regression_4d" = "Bimodal Mix Reg (4D)",
      "tierB_robust_student_t_reg_5d" = "Student-t Reg (5D)"
    ),
    Solver = recode(
      solver,
      "pathfinder_is" = "Pathfinder IS",
      "local_hmc" = "Local HMC",
      "tempered_smc" = "Tempered SMC",
      "bayessort_gen1" = "BayesSort Gen-1",
      "bayessort_gen2" = "BayesSort Gen-2"
    ),
    Diagnostic = case_when(
      !is.na(rhat) ~ sprintf("Rhat=%.3f", rhat),
      !is.na(k_hat) ~ sprintf("khat=%.3f", k_hat),
      TRUE ~ "--"
    ),
    Outcome = case_when(
      silent_fail == 1 ~ "Silent fail",
      flagged_fail == 1 ~ "Flagged fail",
      TRUE ~ "Clean pass"
    )
  ) %>%
  transmute(
    Model,
    Solver,
    Stage = as.character(stage_used),
    `e_true` = sprintf("%.3f", e_true),
    TVD = sprintf("%.3f", tvd),
    Diagnostic,
    Outcome
  )

write_typst_table(
  tier_b_tab,
  file.path(tab_dir, "tab3_tier_b_transfer.typ"),
  align = c("left", "left", "right", "right", "right", "right", "left")
)

cat("[ok] Generated 3 vector figures and 3 Typst tables in results/\n")
