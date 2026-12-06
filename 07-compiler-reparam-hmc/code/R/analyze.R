# R analysis pipeline for Paper 7: White-Box Compiler-Pass Reparameterization & Local Flattening
# Reads results/bench_results.csv and results/compiler_summary.csv,
# writes vector figures (results/figures/*.svg, *.pdf) and Typst tables (results/tables/*.typ).

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(scales)
})

source("../shared/R/theme_numenomics.R")
source("../shared/R/typst_tables.R")

save_fig_local <- function(plot, path_no_ext, width = 6.2, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

bench_path <- "results/bench_results.csv"
comp_path <- "results/compiler_summary.csv"

if (!file.exists(bench_path) || !file.exists(comp_path)) {
  stop("Missing benchmark CSVs. Run `make bench` first.")
}

df <- read.csv(bench_path, stringsAsFactors = FALSE)
comp <- read.csv(comp_path, stringsAsFactors = FALSE)

# Clean display labels
target_order <- c(
  "neals_funnel_10d",
  "neals_funnel_20d",
  "mixed_hierarchical_funnel",
  "hierarchical_funnel_100d_2parent",
  "rosenbrock_10d",
  "ill_cond_gaussian_100d",
  "eight_schools_centered",
  "eight_schools_noncentered",
  "blr",
  "linespots_beta_glmm",
  "bodyfat_gamma"
)

target_labels <- c(
  neals_funnel_10d                 = "Neal's Funnel (10D)",
  neals_funnel_20d                 = "Neal's Funnel (20D)",
  mixed_hierarchical_funnel        = "Mixed Funnel (12D)",
  hierarchical_funnel_100d_2parent = "2-Parent Funnel (100D)",
  rosenbrock_10d                   = "Rosenbrock (10D)",
  ill_cond_gaussian_100d           = "Ill-Cond. Gaussian (100D)",
  eight_schools_centered           = "Eight Schools CP (10D)",
  eight_schools_noncentered        = "Eight Schools NCP (10D)",
  blr                              = "BLR (6D)",
  linespots_beta_glmm              = "Linespots Beta GLMM (47D)",
  bodyfat_gamma                    = "Bodyfat Gamma GLM (15D)"
)

cat_labels <- c(
  synthetic   = "Synthetic Pathologies",
  posteriordb = "posteriordb",
  real_world  = "Real-World Case Studies"
)

method_order <- c("nuts_diag", "nuts_dense", "laplace_nuts", "compiler_reparam_nuts")
method_labels <- c(
  nuts_diag             = "NUTS (Diag)",
  nuts_dense            = "NUTS (Dense)",
  laplace_nuts          = "Laplace + NUTS",
  compiler_reparam_nuts = "Compiler-Reparam + NUTS"
)

method_colors <- c(
  "NUTS (Diag)"             = unname(numenomics_palette["slate"]),
  "NUTS (Dense)"            = unname(numenomics_palette["purple"]),
  "Laplace + NUTS"          = unname(numenomics_palette["accent"]),
  "Compiler-Reparam + NUTS" = unname(numenomics_palette["primary"])
)

df <- df %>%
  mutate(
    target_f = factor(target, levels = target_order, labels = target_labels[target_order]),
    cat_f    = factor(category, levels = c("synthetic", "posteriordb", "real_world"),
                      labels = cat_labels[c("synthetic", "posteriordb", "real_world")]),
    method_f = factor(method, levels = method_order, labels = method_labels[method_order])
  )

# Aggregate across 3 seeds
agg <- df %>%
  group_by(target, target_f, category, cat_f, dim, method, method_f) %>%
  summarise(
    bulk_1k_mean = ifelse(all(is.na(bulk_ess_per_1k_grads)), NA_real_, mean(bulk_ess_per_1k_grads, na.rm = TRUE)),
    bulk_1k_sd   = ifelse(sum(!is.na(bulk_ess_per_1k_grads)) < 2, NA_real_, sd(bulk_ess_per_1k_grads, na.rm = TRUE)),
    tail_1k_mean = ifelse(all(is.na(tail_ess_per_1k_grads)), NA_real_, mean(tail_ess_per_1k_grads, na.rm = TRUE)),
    tail_1k_sd   = ifelse(sum(!is.na(tail_ess_per_1k_grads)) < 2, NA_real_, sd(tail_ess_per_1k_grads, na.rm = TRUE)),
    ess_sec_mean = ifelse(all(is.na(bulk_ess_per_sec)), NA_real_, mean(bulk_ess_per_sec, na.rm = TRUE)),
    max_rhat     = ifelse(all(is.na(max_rhat)), NA_real_, max(max_rhat, na.rm = TRUE)),
    total_divs   = sum(divergences, na.rm = TRUE),
    invalid_runs = sum(diag_invalid_coords > 0, na.rm = TRUE),
    mean_grads   = mean(total_grad_evals, na.rm = TRUE),
    comp_grads   = mean(compile_grad_evals, na.rm = TRUE),
    wall_mean    = mean(total_wall_s, na.rm = TRUE),
    wall_sd      = sd(total_wall_s, na.rm = TRUE),
    max_z_mean   = ifelse(all(is.na(max_mean_z)), NA_real_, mean(max_mean_z, na.rm = TRUE)),
    rms_z_mean   = ifelse(all(is.na(rms_mean_z)), NA_real_, mean(rms_mean_z, na.rm = TRUE)),
    max_sd_err   = ifelse(all(is.na(max_sd_rel_err)), NA_real_, mean(max_sd_rel_err, na.rm = TRUE)),
    .groups = "drop"
  )

# ---------------------------------------------------------------------------
# Figure 1: Total-Cost-Accounted Bulk Min-ESS per 1,000 Total Gradients
# ---------------------------------------------------------------------------
p1 <- ggplot(agg %>% filter(!is.na(bulk_1k_mean) & bulk_1k_mean > 0),
             aes(x = bulk_1k_mean, y = factor(target_f, levels = rev(levels(target_f))),
                 color = method_f, shape = method_f)) +
  geom_point(size = 2.6, position = position_dodge(width = 0.55)) +
  geom_errorbar(
    aes(xmin = pmax(bulk_1k_mean - ifelse(is.na(bulk_1k_sd), 0, bulk_1k_sd), 1e-3),
        xmax = bulk_1k_mean + ifelse(is.na(bulk_1k_sd), 0, bulk_1k_sd)),
    orientation = "y",
    width = 0.25,
    linewidth = 0.45,
    position = position_dodge(width = 0.55)
  ) +
  scale_x_log10(labels = label_number(accuracy = 0.1)) +
  scale_color_manual(values = method_colors) +
  facet_grid(cat_f ~ ., scales = "free_y", space = "free_y") +
  labs(
    title = "Total-Cost-Accounted Bulk Efficiency Across 11 Benchmarks",
    subtitle = "Min rank-normalized split bulk-ESS per 1,000 total gradients (Phase-1 + warmup + sampling, 3 seeds)",
    x = "Min Bulk-ESS per 1,000 Total Gradients (log scale)",
    y = NULL,
    color = "Sampler",
    shape = "Sampler"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(legend.position = "bottom")

save_fig_local(p1, "results/figures/fig1_ess_per_1k_grads", width = 6.5, height = 5.0)

# ---------------------------------------------------------------------------
# Figure 2: Tail Efficiency and Divergent Transitions
# ---------------------------------------------------------------------------
p2a <- ggplot(agg %>% filter(!is.na(tail_1k_mean) & tail_1k_mean > 0),
              aes(x = tail_1k_mean, y = factor(target_f, levels = rev(levels(target_f))),
                  color = method_f, shape = method_f)) +
  geom_point(size = 2.5, position = position_dodge(width = 0.55)) +
  scale_x_log10(labels = label_number(accuracy = 0.1)) +
  scale_color_manual(values = method_colors) +
  facet_grid(cat_f ~ ., scales = "free_y", space = "free_y") +
  labs(
    title = "Total-Cost-Accounted Tail Efficiency",
    subtitle = "Min rank-normalized split tail-ESS (5%/95% quantiles) per 1,000 total gradients",
    x = "Min Tail-ESS per 1,000 Total Gradients (log scale)",
    y = NULL,
    color = "Sampler",
    shape = "Sampler"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(legend.position = "bottom")

save_fig_local(p2a, "results/figures/fig2_tail_ess", width = 6.5, height = 4.8)

# ---------------------------------------------------------------------------
# Figure 3: Speedup Ratio vs NUTS (Diag) and Phase-1 Compiler Overhead
# ---------------------------------------------------------------------------
diag_base <- agg %>%
  filter(method == "nuts_diag") %>%
  select(target, diag_bulk_1k = bulk_1k_mean)

dense_base <- agg %>%
  filter(method == "nuts_dense") %>%
  select(target, dense_bulk_1k = bulk_1k_mean)

speedup_df <- agg %>%
  filter(method == "compiler_reparam_nuts") %>%
  left_join(diag_base, by = "target") %>%
  left_join(dense_base, by = "target") %>%
  mutate(
    vs_diag  = bulk_1k_mean / pmax(diag_bulk_1k, 1e-6),
    vs_dense = bulk_1k_mean / pmax(dense_bulk_1k, 1e-6),
    overhead_pct = 100.0 * comp_grads / pmax(mean_grads, 1.0)
  ) %>%
  select(target_f, cat_f, vs_diag, vs_dense, overhead_pct) %>%
  pivot_longer(cols = c(vs_diag, vs_dense), names_to = "baseline", values_to = "speedup") %>%
  mutate(
    baseline_f = ifelse(baseline == "vs_diag", "vs. NUTS (Diag)", "vs. NUTS (Dense)")
  )

p3 <- ggplot(speedup_df, aes(x = speedup, y = factor(target_f, levels = rev(levels(target_f))),
                             fill = baseline_f)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = "#444444", linewidth = 0.5) +
  geom_col(position = position_dodge(width = 0.65), width = 0.58) +
  scale_x_log10(labels = function(x) paste0(x, "x")) +
  scale_fill_manual(values = c(
    "vs. NUTS (Diag)"  = unname(numenomics_palette["primary"]),
    "vs. NUTS (Dense)" = unname(numenomics_palette["teal"])
  )) +
  facet_grid(cat_f ~ ., scales = "free_y", space = "free_y") +
  labs(
    title = "Total-Cost Speedup of Compiler-Reparam + NUTS",
    subtitle = "Ratio of Min Bulk-ESS per 1,000 total gradients (> 1x favors Compiler-Reparam)",
    x = "Efficiency Speedup Factor (log scale)",
    y = NULL,
    fill = "Baseline"
  ) +
  theme_numenomics(base_size = 9.5)

save_fig_local(p3, "results/figures/fig3_speedup", width = 6.5, height = 4.8)

# ---------------------------------------------------------------------------
# Table 1: White-Box Compiler Pass Diagnostics
# ---------------------------------------------------------------------------
t1 <- comp %>%
  mutate(
    target_name = target_labels[target],
    has_exp = jaxpr_has_exp %in% c(TRUE, "True"),
    nc_str = ifelse(
      !has_exp,
      "Skip (no exp)",
      ifelse(
        nc_active %in% c(TRUE, "True"),
        sprintf("%dp/%dch (%.2f-%.2f)", nc_num_parents, nc_num_children, nc_lambda_min, nc_lambda_max),
        "Off"
      )
    ),
    flat_str = ifelse(
      flat_active %in% c(TRUE, "True"),
      sprintf("%d edges", flat_num_edges),
      "Off"
    ),
    pass3_str = ifelse(
      aff_active %in% c(TRUE, "True"),
      sprintf("On (%.3f, W=%d)", rho_aff, recommended_warmup),
      sprintf("Off (%.3f, W=%d)", rho_aff, recommended_warmup)
    ),
    grads_str = format(compile_grad_evals, big.mark = ","),
    wall_str  = sprintf("%.2f s", compile_wall_s)
  ) %>%
  arrange(match(target, target_order)) %>%
  select(target_name, dim, nc_str, flat_str, pass3_str, grads_str, wall_str)

write_typst_table(
  t1,
  "results/tables/table1_compiler_passes.typ",
  col_names = c("Target", "d", "Pass 1 (Partial NC)", "Pass 2a", "Pass 3 (rho / W)", "Grads", "Time"),
  align = c("left", "right", "left", "center", "left", "right", "right")
)

# ---------------------------------------------------------------------------
# Table 2: Main 3-Seed Total-Cost-Accounted Benchmark Summary
# ---------------------------------------------------------------------------
fmt_val_sd <- function(m, s) {
  ifelse(is.na(m), "NaN", sprintf("%.2f +/- %.2f", m, ifelse(is.na(s), 0, s)))
}
fmt_num2 <- function(x) ifelse(is.na(x), "NaN", sprintf("%.2f", x))
fmt_num3 <- function(x) ifelse(is.na(x), "NaN", sprintf("%.3f", x))
fmt_num1 <- function(x) ifelse(is.na(x), "NaN", sprintf("%.1f", x))

t2 <- agg %>%
  arrange(match(target, target_order), match(method, method_order)) %>%
  mutate(
    target_col  = target_labels[target],
    method_col  = as.character(method_f),
    bulk_col    = fmt_val_sd(bulk_1k_mean, bulk_1k_sd),
    tail_col    = fmt_num2(tail_1k_mean),
    ess_sec_col = fmt_num1(ess_sec_mean),
    rhat_col    = ifelse(invalid_runs > 0, paste0(fmt_num3(max_rhat), " (inv)"), fmt_num3(max_rhat)),
    div_col     = as.character(total_divs),
    wall_col    = sprintf("%.2f", wall_mean)
  ) %>%
  select(target_col, method_col, bulk_col, tail_col, ess_sec_col, rhat_col, div_col, wall_col)

write_typst_table(
  t2,
  "results/tables/table2_main_benchmarks.typ",
  col_names = c("Target", "Method", "Bulk ESS/1k", "Tail ESS/1k", "ESS/s", "Max Rhat", "Divs", "Wall (s)"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Table 3: Reference Accuracy (posteriordb & exact) + Real-World Speedups
# ---------------------------------------------------------------------------
t3 <- agg %>%
  filter(method %in% c("nuts_diag", "nuts_dense", "compiler_reparam_nuts")) %>%
  filter(!is.na(max_z_mean) | category == "real_world") %>%
  arrange(match(target, target_order), match(method, method_order)) %>%
  mutate(
    target_col = target_labels[target],
    method_col = as.character(method_f),
    bulk_col   = fmt_num2(bulk_1k_mean),
    tail_col   = fmt_num2(tail_1k_mean),
    rhat_col   = fmt_num3(max_rhat),
    div_col    = as.character(total_divs),
    acc_col    = ifelse(is.na(max_z_mean), "--", sprintf("%.3f / %.3f", max_z_mean, rms_z_mean)),
    sd_col     = ifelse(is.na(max_sd_err), "--", sprintf("%.3f", max_sd_err))
  ) %>%
  select(target_col, method_col, bulk_col, tail_col, rhat_col, div_col, acc_col, sd_col)

write_typst_table(
  t3,
  "results/tables/table3_accuracy_and_realworld.typ",
  col_names = c("Target", "Method", "Bulk ESS/1k", "Tail ESS/1k", "Max Rhat", "Divs", "Max / RMS |z|", "Max SD Err"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Table 4: Matched Warmup-Budget Ablation (W=150 vs W=400)
# ---------------------------------------------------------------------------
ab_path <- "results/ablation_warmup.csv"
if (file.exists(ab_path)) {
  ab_raw <- read.csv(ab_path, stringsAsFactors = FALSE)
  if (nrow(ab_raw) > 0) {
    ab_targets <- unique(ab_raw$target)
    main_sub <- df %>%
      filter(target %in% ab_targets, method %in% c("laplace_nuts", "compiler_reparam_nuts")) %>%
      select(target, method, n_warmup, seed, bulk_ess_per_1k_grads, tail_ess_per_1k_grads, max_rhat, divergences, diag_invalid_coords)
    ab_sub <- ab_raw %>%
      select(target, method, n_warmup, seed, bulk_ess_per_1k_grads, tail_ess_per_1k_grads, max_rhat, divergences, diag_invalid_coords)
    ab_all <- bind_rows(main_sub, ab_sub) %>%
      mutate(
        arm = case_when(
          method == "laplace_nuts"          ~ "Laplace + NUTS (W=400)",
          method == "laplace_nuts_w150"     ~ "Laplace + NUTS (W=150)",
          method == "compiler_reparam_w400" ~ "Compiler-Reparam (W=400)",
          method == "compiler_reparam_nuts" ~ "Compiler-Reparam (W=150)",
          TRUE ~ method
        ),
        arm_order = case_when(
          method == "laplace_nuts"          ~ 1L,
          method == "laplace_nuts_w150"     ~ 2L,
          method == "compiler_reparam_w400" ~ 3L,
          method == "compiler_reparam_nuts" ~ 4L,
          TRUE ~ 5L
        )
      ) %>%
      group_by(target, arm, arm_order) %>%
      summarise(
        bulk_1k = ifelse(all(is.na(bulk_ess_per_1k_grads)), NA_real_, mean(bulk_ess_per_1k_grads, na.rm = TRUE)),
        tail_1k = ifelse(all(is.na(tail_ess_per_1k_grads)), NA_real_, mean(tail_ess_per_1k_grads, na.rm = TRUE)),
        max_rh  = ifelse(all(is.na(max_rhat)), NA_real_, max(max_rhat, na.rm = TRUE)),
        divs    = sum(divergences, na.rm = TRUE),
        .groups = "drop"
      ) %>%
      arrange(match(target, target_order), arm_order) %>%
      mutate(
        target_col = target_labels[target],
        bulk_col   = fmt_num2(bulk_1k),
        tail_col   = fmt_num2(tail_1k),
        rhat_col   = fmt_num3(max_rh),
        div_col    = as.character(divs)
      ) %>%
      select(target_col, arm, bulk_col, tail_col, rhat_col, div_col)

    write_typst_table(
      ab_all,
      "results/tables/table4_warmup_ablation.typ",
      col_names = c("Target", "Configuration", "Bulk ESS/1k", "Tail ESS/1k", "Max Rhat", "Divs"),
      align = c("left", "left", "right", "right", "right", "right")
    )
  }
}

# ---------------------------------------------------------------------------
# Table 5: Head-to-Head 4-Engine SOTA NUTS Bake-Off (Uncontended Colab VM)
# ---------------------------------------------------------------------------
colab_path <- "results/colab_sota_nuts_bakeoff.csv"
if (file.exists(colab_path)) {
  cb_raw <- read.csv(colab_path, stringsAsFactors = FALSE)
  if (nrow(cb_raw) > 0) {
    cb_target_order <- c(
      "neals_funnel_20d",
      "rosenbrock_10d",
      "eight_schools_centered",
      "eight_schools_noncentered",
      "bodyfat_gamma",
      "linespots_beta_glmm"
    )
    cb_engine_order <- c("nutpie", "cmdstan_diag", "blackjax_nuts_diag", "compiler_reparam_hmc")
    cb_engine_labels <- c(
      nutpie               = "nutpie 0.16.11",
      cmdstan_diag         = "CmdStan 2.40.0",
      blackjax_nuts_diag   = "BlackJAX NUTS",
      compiler_reparam_hmc = "Compiler-Reparam HMC"
    )

    t5 <- cb_raw %>%
      filter(target %in% cb_target_order, engine %in% cb_engine_order) %>%
      group_by(target, engine) %>%
      summarise(
        bulk_1k_mean = ifelse(all(is.na(bulk_ess_per_1k_grads)), NA_real_, mean(bulk_ess_per_1k_grads, na.rm = TRUE)),
        total_divs   = sum(divergences, na.rm = TRUE),
        max_rhat     = ifelse(all(is.na(max_rhat)), NA_real_, max(max_rhat, na.rm = TRUE)),
        wall_mean    = mean(sampling_wall_s, na.rm = TRUE),
        ess_sec_mean = ifelse(all(is.na(bulk_ess_per_sec_warmed)), NA_real_, mean(bulk_ess_per_sec_warmed, na.rm = TRUE)),
        .groups = "drop"
      ) %>%
      arrange(match(target, cb_target_order), match(engine, cb_engine_order)) %>%
      mutate(
        target_col  = target_labels[target],
        engine_col  = unname(cb_engine_labels[engine]),
        bulk_col    = fmt_num2(bulk_1k_mean),
        div_col     = as.character(total_divs),
        rhat_col    = fmt_num3(max_rhat),
        wall_col    = sprintf("%.3f", wall_mean),
        ess_sec_col = fmt_num1(ess_sec_mean)
      ) %>%
      select(target_col, engine_col, bulk_col, div_col, rhat_col, wall_col, ess_sec_col)

    write_typst_table(
      t5,
      "results/tables/table5_cmdstan_comparison.typ",
      col_names = c("Target", "Engine", "Bulk ESS/1kG", "Divs", "Max Rhat", "Warmed Wall (s)", "Warmed Bulk ESS/s"),
      align = c("left", "left", "right", "right", "right", "right", "right")
    )
  }
}

cat("R analysis complete: figures and Typst tables generated.\n")
