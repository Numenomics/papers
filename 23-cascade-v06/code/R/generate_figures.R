#!/usr/bin/env Rscript
# Publication-grade vector figures for Paper 23 (Cascade v0.6.1)
# Styled after Maximilian Scholz's dissertation and published papers
# (Scholz & Bürkner, 2023/2025) via ../../shared/R/scholz_theme.R.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(scales)
  library(grid)
})

source("../../../shared/R/scholz_theme.R")

res_dir <- "../../results"

summary_df <- read_csv(file.path(res_dir, "bakeoff_summary.csv"), show_col_types = FALSE)
seeds_df   <- read_csv(file.path(res_dir, "bakeoff_seeds.csv"),   show_col_types = FALSE)
schur_df   <- read_csv(file.path(res_dir, "schur_ablation.csv"),  show_col_types = FALSE)
simd_df    <- read_csv(file.path(res_dir, "simd_bench_v061.csv"), show_col_types = FALSE)

# Clean method display names and consistent colorblind-safe palette
method_levels <- c(
  "cascade_v06_whitebox",
  "cascade_v06_blackbox",
  "cmdstan_diag_e",
  "cmdstan_dense_e",
  "nutpie",
  "blackjax_nuts",
  "blackjax_smc",
  "numpyro",
  "walnutpie",
  "pathfinder"
)

method_labels <- c(
  cascade_v06_whitebox = "Cascade (white-box)",
  cascade_v06_blackbox = "Cascade (black-box)",
  cmdstan_diag_e       = "CmdStan (diagonal)",
  cmdstan_dense_e      = "CmdStan (dense)",
  nutpie               = "nutpie",
  blackjax_nuts        = "BlackJAX NUTS",
  blackjax_smc         = "BlackJAX SMC",
  numpyro              = "NumPyro",
  walnutpie            = "walnutpie",
  pathfinder           = "Pathfinder"
)

# Harmonious, colorblind-safe Okabe-Ito + Crameri Batlow palette (no harsh salmon/flat gray)
method_colors <- c(
  "Cascade (white-box)" = "#0E3254", # deep Batlow navy
  "Cascade (black-box)" = "#3B7EA1", # refined steel blue
  "CmdStan (diagonal)"  = "#1B7837", # forest green
  "CmdStan (dense)"     = "#4DAF9B", # muted teal
  "nutpie"              = "#D59A3B", # warm ochre-gold
  "BlackJAX NUTS"       = "#D55E00", # Okabe-Ito vermillion
  "BlackJAX SMC"        = "#8856A7", # muted violet
  "NumPyro"             = "#7A3E65", # deep plum
  "walnutpie"           = "#6E7B85", # cool slate
  "Pathfinder"          = "#A8B2BA"  # light slate
)

method_shapes <- c(
  "Cascade (white-box)" = 16,
  "Cascade (black-box)" = 15,
  "CmdStan (diagonal)"  = 17,
  "CmdStan (dense)"     = 2,
  "nutpie"              = 18,
  "BlackJAX NUTS"       = 1,
  "BlackJAX SMC"        = 5,
  "NumPyro"             = 0,
  "walnutpie"           = 4,
  "Pathfinder"          = 3
)

# ==============================================================================
# Figure 1: Two-Layer Architecture & Verification Boundary (Vector Diagram)
# ==============================================================================
draw_architecture <- function(out_path) {
  grDevices::cairo_pdf(out_path, width = 7.2, height = 4.3, bg = "white")
  grid.newpage()
  pushViewport(viewport(x = 0.5, y = 0.5, width = 0.98, height = 0.96))

  # Helper for crisp Scholz-styled rounded/bordered boxes
  box_node <- function(x, y, w, h, title, subtitle = NULL,
                       fill = "#F8F9FA", border = "#2B2B2B", title_col = "#1A1A1A",
                       title_size = 8.2, sub_size = 6.9, lwd = 1.1, lty = "solid") {
    grid.roundrect(
      x = unit(x, "npc"), y = unit(y, "npc"),
      width = unit(w, "npc"), height = unit(h, "npc"),
      r = unit(0.015, "snpc"),
      gp = gpar(fill = fill, col = border, lwd = lwd, lty = lty)
    )
    if (is.null(subtitle)) {
      grid.text(title, x = unit(x, "npc"), y = unit(y, "npc"),
                gp = gpar(fontfamily = "Liberation Sans", fontface = "bold",
                          fontsize = title_size, col = title_col))
    } else {
      grid.text(title, x = unit(x, "npc"), y = unit(y + h * 0.21, "npc"),
                gp = gpar(fontfamily = "Liberation Sans", fontface = "bold",
                          fontsize = title_size, col = title_col))
      grid.text(subtitle, x = unit(x, "npc"), y = unit(y - h * 0.16, "npc"),
                gp = gpar(fontfamily = "Liberation Sans",
                          fontsize = sub_size, col = "#333333", lineheight = 1.12))
    }
  }

  arr <- function(x0, y0, x1, y1, col = "#2B2B2B", lty = "solid", lwd = 1.0) {
    grid.lines(
      x = unit(c(x0, x1), "npc"), y = unit(c(y0, y1), "npc"),
      arrow = arrow(type = "closed", length = unit(0.06, "inches")),
      gp = gpar(col = col, lty = lty, lwd = lwd, fill = col)
    )
  }

  # Outer grouping bands (Layer 2, Layer 1, Verification Foundation)
  # Layer 2 box
  grid.rect(x = unit(0.50, "npc"), y = unit(0.755, "npc"),
            width = unit(0.96, "npc"), height = unit(0.24, "npc"),
            gp = gpar(fill = "#F2F5FA", col = "#4477AA", lwd = 0.9, lty = "solid"))
  grid.rect(x = unit(0.50, "npc"), y = unit(0.875, "npc"),
            width = unit(0.96, "npc"), height = unit(0.045, "npc"),
            gp = gpar(fill = "#D9E4F1", col = "#4477AA", lwd = 0.9))
  grid.text("Layer 2: Always-On White-Box Structural IR  (optional stanc3 --debug-mir -> PPL-agnostic ModelGraph)",
            x = unit(0.035, "npc"), y = unit(0.875, "npc"), just = "left",
            gp = gpar(fontfamily = "Liberation Sans", fontface = "bold", fontsize = 7.6, col = "#011959"))

  # Layer 1 box
  grid.rect(x = unit(0.50, "npc"), y = unit(0.455, "npc"),
            width = unit(0.96, "npc"), height = unit(0.27, "npc"),
            gp = gpar(fill = "#F8FBF8", col = "#117733", lwd = 0.9, lty = "solid"))
  grid.rect(x = unit(0.50, "npc"), y = unit(0.59, "npc"),
            width = unit(0.96, "npc"), height = unit(0.045, "npc"),
            gp = gpar(fill = "#D7E8DC", col = "#117733", lwd = 0.9))
  grid.text("Layer 1: Black-Box Posterior Engine  (frozen planning -> independent execution; seamless fallback when ModelGraph = None)",
            x = unit(0.035, "npc"), y = unit(0.59, "npc"), just = "left",
            gp = gpar(fontfamily = "Liberation Sans", fontface = "bold", fontsize = 7.6, col = "#0B4D20"))

  # Verification & Systems foundation band
  grid.rect(x = unit(0.50, "npc"), y = unit(0.095, "npc"),
            width = unit(0.96, "npc"), height = unit(0.155, "npc"),
            gp = gpar(fill = "#F5F5F5", col = "#555555", lwd = 0.9, lty = "dashed"))
  grid.text("Proof-First Verification & High-Performance Rust Core (v0.6.1)",
            x = unit(0.035, "npc"), y = unit(0.152, "npc"), just = "left",
            gp = gpar(fontfamily = "Liberation Sans", fontface = "bold", fontsize = 7.4, col = "#2B2B2B"))

  # Top input pill
  box_node(0.50, 0.955, 0.62, 0.068,
           "Target Log-Density & Gradient Oracle  +  Optional Stan / MIR Source",
           fill = "#FFFFFF", border = "#011959", title_col = "#011959", title_size = 8.0, lwd = 1.2)
  arr(0.50, 0.921, 0.50, 0.898, col = "#011959")

  # Layer 2 internal nodes (accurate mod.rs control flow: Pass 0 -> Pass 2 Schur tried first; Pass 1 Funnel fallback; Pass 3 LSE metadata)
  box_node(0.145, 0.74, 0.21, 0.145, "Pass 0: Affine Peeling",
           "Peels u = A z + delta\nrestores axis sparsity",
           fill = "#FFFFFF", border = "#4477AA")
  box_node(0.405, 0.74, 0.25, 0.145, "Pass 2: Schur (Tried First)",
           "Zero-opaque CPR coloring\nExactSecant + SymDiag (2 grads)",
           fill = "#FFFFFF", border = "#011959", lwd = 1.3)
  box_node(0.680, 0.74, 0.24, 0.145, "Pass 1: Funnel (Fallback)",
           "Kahn-ordered scale-loc DAG\nHorseshoe + Cholesky; SIMD VJP",
           fill = "#FFFFFF", border = "#4477AA")
  box_node(0.895, 0.74, 0.135, 0.145, "Pass 3: LSE",
           "Records LSE\nmetadata flags",
           fill = "#FFFFFF", border = "#4477AA", lty = "dashed")

  arr(0.250, 0.74, 0.280, 0.74, col = "#4477AA")
  arr(0.530, 0.74, 0.560, 0.74, col = "#4477AA", lty = "dashed")
  arr(0.800, 0.74, 0.827, 0.74, col = "#4477AA", lty = "dotted")

  # Arrow from Layer 2 to Layer 1
  arr(0.50, 0.635, 0.50, 0.613, col = "#2B2B2B")

  # Layer 1 internal nodes
  box_node(0.165, 0.445, 0.25, 0.17, "Phase-0 Multi-Start Scout",
           "Parallel L-BFGS + 16-eval\nHessian screen + Laplace\nscore pruning (max 15, 0.35d)",
           fill = "#FFFFFF", border = "#117733")
  box_node(0.505, 0.445, 0.34, 0.17, "Adaptive-WALNUTS (Primary)",
           "Dense Fisher SPD (d <= 100) or\nhigh-rank BdLr (rank <= 36) +\nbounded WALNUTS; frozen prod.",
           fill = "#FFFFFF", border = "#011959", lwd = 1.4)
  box_node(0.835, 0.498, 0.24, 0.088, "RowMhmc (Gaussian path)",
           "Delegates to v0.5 Newton-Cholesky",
           fill = "#FFFFFF", border = "#117733", title_size = 7.8, sub_size = 6.5)
  box_node(0.835, 0.392, 0.24, 0.088, "MultiChartBridge (Multimodal)",
           "Delegates to v0.5 bridge (d <= 96)",
           fill = "#FFFFFF", border = "#117733", title_size = 7.8, sub_size = 6.5)

  arr(0.290, 0.445, 0.335, 0.445, col = "#117733")
  arr(0.675, 0.475, 0.715, 0.498, col = "#117733", lty = "dashed")
  arr(0.675, 0.415, 0.715, 0.392, col = "#117733", lty = "dashed")

  # OutputContract split band
  box_node(0.265, 0.250, 0.43, 0.112, "OutputContract::IndependentBatch (Default)",
           "Fresh MCMC + exact Schur lifts;\nruntime gate blocks RQMC/antithetics",
           fill = "#FFFFFF", border = "#011959", title_col = "#011959", title_size = 7.4, sub_size = 6.5)
  box_node(0.735, 0.250, 0.45, 0.112, "OutputContract::IntegralEstimate (Opt-in)",
           "Frozen 2-round defensive t+Gauss IS;\nR0=8 XOR-Sobol RQMC + antithetics + MCSE",
           fill = "#FFFFFF", border = "#AA4499", title_col = "#661155", title_size = 7.4, sub_size = 6.5)

  arr(0.42, 0.320, 0.31, 0.306, col = "#011959")
  arr(0.58, 0.320, 0.69, 0.306, col = "#AA4499")

  # Foundation 3 pillars
  box_node(0.185, 0.078, 0.29, 0.095, "Lean 4 Exact-R Theory (pudding)",
           "88 v0.6 decls; 14 specs (262 stmts)",
           fill = "#FFFFFF", border = "#555555", title_size = 7.2, sub_size = 6.5)
  box_node(0.500, 0.078, 0.30, 0.095, "Rust MIR Predicates (cargo-anneal)",
           "16 units, 17/17 mutants; Miri (7 tests)",
           fill = "#FFFFFF", border = "#555555", title_size = 7.2, sub_size = 6.5)
  box_node(0.815, 0.078, 0.29, 0.095, "Symmetric AVX2+FMA SIMD (v0.6.1)",
           "4,793 vfmadd231pd; fixed tree fold",
           fill = "#FFFFFF", border = "#555555", title_size = 7.2, sub_size = 6.5)

  popViewport()
  dev.off()
}

# Figure 1 (fig_architecture.pdf) is generated separately by fig_architecture.R
if (file.exists("fig_architecture.R")) {
  source("fig_architecture.R")
}

# ==============================================================================
# Figure 2: Compute-Bound Textbook Suite (applied_v06, 7 models x 8 methods)
# Scholz-style horizontal pointrange / faceted comparison
# ==============================================================================
case_labels_v06 <- c(
  friends_horseshoe_sparse     = "Sparse Horseshoe (D=244)",
  friends_pk_ode_hier          = "Hierarchical PK ODE (D=49)",
  friends_hmm_regime           = "Three-Regime HMM (D=42)",
  friends_mrp_crossed_logistic = "Crossed MRP (D=95)",
  friends_meas_error_missing   = "Measurement Error (D=199)",
  friends_dyadic_network       = "Dyadic Network (D=188)",
  friends_weibull_survival     = "Weibull Survival (D=57)"
)

v06_methods <- c(
  "cascade_v06_whitebox", "cascade_v06_blackbox",
  "cmdstan_diag_e", "cmdstan_dense_e", "nutpie",
  "blackjax_nuts", "numpyro", "walnutpie"
)

df_v06 <- summary_df %>%
  filter(split == "applied_v06", method %in% v06_methods) %>%
  mutate(
    method_f = factor(method_labels[method], levels = rev(method_labels[v06_methods])),
    case_f   = factor(case_labels_v06[case_id], levels = rev(case_labels_v06)),
    all_clean = ifelse(n_diag_clean == n_seeds, "All seeds clean (4/4)", "Diagnostic issues (<4/4)")
  )

# Compute seed min/max for Bias-ESS pointrange (all positive; no artificial floor)
seed_ranges <- seeds_df %>%
  filter(split == "applied_v06", method %in% v06_methods, !is.na(seed_bias_ess)) %>%
  group_by(case_id, method) %>%
  summarise(
    bess_min = min(seed_bias_ess, na.rm = TRUE),
    bess_max = max(seed_bias_ess, na.rm = TRUE),
    .groups = "drop"
  )

bs_metered <- c("cascade_v06_whitebox", "cascade_v06_blackbox", "nutpie", "walnutpie")

df_v06_long <- df_v06 %>%
  left_join(seed_ranges, by = c("case_id", "method")) %>%
  mutate(
    bess_val    = bias_ess,
    bess_s_val  = bias_ess_per_s,
    bess_1k_val = ifelse(method %in% bs_metered, bias_ess_per_1k, NA_real_)
  )

df_v06_panels <- bind_rows(
  df_v06_long %>% transmute(case_f, method_f, all_clean,
                            metric = "Bias-ESS (seed range + agg.)",
                            val = bess_val, lo = bess_min, hi = bess_max),
  df_v06_long %>% transmute(case_f, method_f, all_clean,
                            metric = "Aggregate Bias-ESS / med. s",
                            val = bess_s_val, lo = NA_real_, hi = NA_real_),
  df_v06_long %>% filter(!is.na(bess_1k_val)) %>%
                  transmute(case_f, method_f, all_clean,
                            metric = "Bias-ESS / 1k (BridgeStan)",
                            val = bess_1k_val, lo = NA_real_, hi = NA_real_)
) %>%
  mutate(metric = factor(metric, levels = c(
    "Bias-ESS (seed range + agg.)",
    "Aggregate Bias-ESS / med. s",
    "Bias-ESS / 1k (BridgeStan)"
  )))

p_v06 <- ggplot(df_v06_panels, aes(x = val, y = case_f, colour = method_f, shape = all_clean)) +
  geom_linerange(data = filter(df_v06_panels, !is.na(lo)),
                 aes(xmin = lo, xmax = hi),
                 position = position_dodge(width = 0.72),
                 linewidth = 0.55, alpha = 0.85) +
  geom_point(position = position_dodge(width = 0.72), size = 1.9, stroke = 0.7) +
  facet_wrap(~ metric, scales = "free_x", nrow = 1) +
  scale_x_log10(
    breaks = trans_breaks("log10", function(x) 10^x, n = 4),
    labels = trans_format("log10", math_format(10^.x))
  ) +
  scale_colour_manual(values = method_colors, breaks = unname(method_labels[v06_methods]), name = "Method") +
  scale_shape_manual(values = c("All seeds clean (4/4)" = 16, "Diagnostic issues (<4/4)" = 1), name = "Diagnostics") +
  labs(x = NULL, y = NULL) +
  theme_scholz(base_size = 9.2, legend_position = "bottom") +
  theme(
    legend.box = "vertical",
    legend.spacing.y = unit(0.12, "lines"),
    legend.key.width = unit(0.9, "lines"),
    legend.text = element_text(size = 7.4),
    axis.text.y = element_text(size = 8.4)
  ) +
  guides(
    colour = guide_legend(nrow = 2, byrow = TRUE, override.aes = list(size = 2.2, shape = 16)),
    shape  = guide_legend(nrow = 1, override.aes = list(size = 2.2, colour = "#2B2B2B"))
  )

save_scholz_pdf(p_v06, file.path(res_dir, "fig_applied_v06_pointrange.pdf"), width = 7.2, height = 5.1)

# ==============================================================================
# Figure 3: 20-Case Multi-Split Suite (cpu-1 and cpu-4)
# Left: Cleanliness vs Throughput Pareto; Right: Paired Ratio vs Cascade WB
# ==============================================================================
suite_splits <- c("dev", "val", "holdout", "posteriordb", "posteriordb_holdout")
suite_df <- summary_df %>%
  filter(split %in% suite_splits, hw %in% c("cpu-1", "cpu-4"), !is.na(bias_ess))

# Build paired ratios against cascade_v06_whitebox per (hw, case_id)
wb_ref <- suite_df %>%
  filter(method == "cascade_v06_whitebox") %>%
  select(hw, case_id, wb_bess = bias_ess, wb_s = bias_ess_per_s, wb_1k = bias_ess_per_1k)

paired_df <- suite_df %>%
  inner_join(wb_ref, by = c("hw", "case_id")) %>%
  filter(method != "cascade_v06_whitebox", method != "pathfinder") %>%
  mutate(
    ratio_bess = bias_ess / wb_bess,
    ratio_s    = bias_ess_per_s / wb_s,
    # Restrict /1k ratio strictly to BridgeStan-metered engines with common evaluation unit
    ratio_1k   = ifelse(method %in% bs_metered, bias_ess_per_1k / wb_1k, NA_real_),
    method_f   = factor(method_labels[method], levels = rev(method_labels[setdiff(method_levels, c("cascade_v06_whitebox", "pathfinder"))])),
    hw_f       = factor(ifelse(hw == "cpu-1", "Single-threaded", "Four-threaded"),
                        levels = c("Single-threaded", "Four-threaded"))
  )

paired_summary <- paired_df %>%
  pivot_longer(cols = c(ratio_bess, ratio_s, ratio_1k), names_to = "metric", values_to = "ratio") %>%
  filter(!is.na(ratio), ratio > 0) %>%
  group_by(hw_f, method_f, metric) %>%
  summarise(
    med = median(ratio),
    q25 = quantile(ratio, 0.25),
    q75 = quantile(ratio, 0.75),
    n_cases = n(),
    .groups = "drop"
  ) %>%
  mutate(
    metric_f = factor(metric,
      levels = c("ratio_bess", "ratio_s", "ratio_1k"),
      labels = c("Paired Bias-ESS ratio", "Paired Bias-ESS/s ratio", "Paired /1k ratio (BridgeStan)")
    )
  )

p_paired <- ggplot(paired_summary, aes(x = med, y = method_f, colour = method_f)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", colour = "#0E3254", linewidth = 0.55) +
  geom_linerange(aes(xmin = q25, xmax = q75), linewidth = 0.75, alpha = 0.85) +
  geom_point(size = 2.2) +
  facet_grid(hw_f ~ metric_f) +
  scale_x_log10(
    breaks = c(0.001, 0.01, 0.1, 1.0),
    labels = c("0.001x", "0.01x", "0.1x", "1x")
  ) +
  scale_colour_manual(values = method_colors, guide = "none") +
  labs(
    x = "Ratio relative to Cascade (white-box) (median and IQR across shared cases; dashed line = parity)",
    y = NULL
  ) +
  theme_scholz(base_size = 9.0, legend_position = "none") +
  theme(axis.text.y = element_text(size = 8.4))

save_scholz_pdf(p_paired, file.path(res_dir, "fig_suite_paired_ratios.pdf"), width = 7.2, height = 4.2)

# Cleanliness vs Throughput Pareto across 20-case suite (exclude Pathfinder: clean rate unavailable)
pareto_df <- suite_df %>%
  filter(method != "pathfinder") %>%
  group_by(hw, method) %>%
  summarise(
    n_cases = n(),
    clean_pct = 100 * sum(n_diag_clean) / sum(n_seeds),
    med_bess_s = median(bias_ess_per_s, na.rm = TRUE),
    med_bess   = median(bias_ess, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(
    method_f = factor(method_labels[method], levels = method_labels[method_levels]),
    hw_f     = factor(ifelse(hw == "cpu-1", "Single-threaded", "Four-threaded"),
                      levels = c("Single-threaded", "Four-threaded")),
    subset_note = ifelse(n_cases < 20, "12-case subset (JAX)", "All 20 cases"),
    short_lbl = case_when(
      method == "cascade_v06_whitebox" ~ "Cascade WB",
      method == "cascade_v06_blackbox" ~ "Cascade BB",
      method == "cmdstan_diag_e"       ~ "CmdStan diag",
      method == "cmdstan_dense_e"      ~ "CmdStan dense",
      method == "nutpie"               ~ "nutpie",
      method == "blackjax_nuts"        ~ "BJX NUTS*",
      method == "blackjax_smc"         ~ "BJX SMC*",
      method == "numpyro"              ~ "NumPyro*",
      method == "walnutpie"            ~ "walnutpie"
    ),
    vjust_lbl = case_when(
      method == "cascade_v06_whitebox" ~ -0.80,
      method == "cascade_v06_blackbox" ~ 1.65,
      method == "cmdstan_diag_e"       ~ -0.85,
      method == "cmdstan_dense_e"      ~ ifelse(hw == "cpu-1", 0.35, 1.85),
      method == "nutpie"               ~ ifelse(hw == "cpu-1", 1.75, 1.75),
      method == "blackjax_smc"         ~ 1.65,
      method == "blackjax_nuts"        ~ -0.85,
      method == "numpyro"              ~ 1.70,
      method == "walnutpie"            ~ 1.65,
      TRUE ~ -0.85
    ),
    hjust_lbl = case_when(
      method == "cascade_v06_whitebox" ~ 0.95,
      method == "cascade_v06_blackbox" ~ 0.95,
      method == "cmdstan_dense_e"      ~ ifelse(hw == "cpu-1", -0.12, 0.64),
      method == "nutpie"               ~ ifelse(hw == "cpu-1", 0.15, 0.20),
      method == "blackjax_smc"         ~ 0.05,
      method == "numpyro"              ~ 0.05,
      method == "blackjax_nuts"        ~ ifelse(hw == "cpu-1", 0.05, 0.55),
      TRUE ~ 0.5
    )
  )

p_pareto <- ggplot(pareto_df, aes(x = med_bess_s, y = clean_pct, colour = method_f, shape = subset_note)) +
  geom_point(size = 2.8, stroke = 0.85) +
  geom_text(aes(label = short_lbl, vjust = vjust_lbl, hjust = hjust_lbl),
            size = 2.95, family = "Liberation Sans", show.legend = FALSE) +
  facet_wrap(~ hw_f, nrow = 1) +
  scale_x_log10(
    limits = c(5.5, 4800),
    breaks = c(10, 50, 200, 1000, 3000),
    labels = c("10", "50", "200", "1,000", "3,000")
  ) +
  scale_y_continuous(limits = c(18, 106), breaks = seq(20, 100, 20)) +
  scale_colour_manual(values = method_colors, guide = "none") +
  scale_shape_manual(values = c("All 20 cases" = 16, "12-case subset (JAX)" = 17), name = "Coverage") +
  labs(
    x = "Median Bias-ESS / s across evaluated cases (log scale)",
    y = "Diagnostic clean rate (% of runs)"
  ) +
  theme_scholz(base_size = 9.3, legend_position = "bottom")

save_scholz_pdf(p_pareto, file.path(res_dir, "fig_suite_pareto.pdf"), width = 7.0, height = 3.5)

# ==============================================================================
# Figure 4: Mechanistic Ablations (Left: Schur ExactSecant; Right: v0.6.1 SIMD)
# ==============================================================================
schur_plot_df <- schur_df %>%
  mutate(
    target_f = ifelse(target == "friends_meas_error_missing",
                      "Measurement Error (D=199, 180 elim.)",
                      "Centered Eight Schools (D=10, 8 elim.)"),
    mode_clean = case_when(
      mode == "SCHUR=0 (funnel only)"         ~ "Non-centering only",
      mode == "SCHUR=1 (FD-HVP)"              ~ "Schur (FD-HVP)",
      mode == "SCHUR=1 (ExactSecant+SymDiag)" ~ "Schur (secant + symbolic)",
      TRUE ~ mode
    ),
    mode_f = factor(mode_clean, levels = c(
      "Non-centering only",
      "Schur (FD-HVP)",
      "Schur (secant + symbolic)"
    ))
  ) %>%
  group_by(target_f) %>%
  mutate(
    base_s  = bias_ess_per_s[mode_clean == "Non-centering only"],
    base_1k = bias_ess_per_1k[mode_clean == "Non-centering only"],
    rel_s   = bias_ess_per_s / base_s,
    rel_1k  = bias_ess_per_1k / base_1k
  ) %>%
  ungroup() %>%
  pivot_longer(cols = c(rel_s, rel_1k), names_to = "metric", values_to = "rel_gain") %>%
  mutate(
    metric_f = factor(metric, levels = c("rel_s", "rel_1k"),
                      labels = c("Bias-ESS / s\n(vs non-centering)", "Bias-ESS / 1k\n(vs non-centering)"))
  )

p_schur <- ggplot(schur_plot_df, aes(x = mode_f, y = rel_gain, fill = mode_f)) +
  geom_hline(yintercept = 1.0, linetype = "dashed", colour = "#555555", linewidth = 0.45) +
  geom_col(width = 0.62, colour = "#2B2B2B", linewidth = 0.35) +
  geom_text(aes(label = sprintf("%.2fx", rel_gain)), vjust = -0.35, size = 2.7, family = "Liberation Sans") +
  facet_grid(metric_f ~ target_f) +
  scale_y_continuous(limits = c(0, 2.75), breaks = c(0, 0.5, 1.0, 1.5, 2.0, 2.5)) +
  scale_fill_manual(
    values = c(
      "Non-centering only"        = "#8FAAC2",
      "Schur (FD-HVP)"            = "#D59A3B",
      "Schur (secant + symbolic)" = "#0E3254"
    ),
    name = "Evaluation mode"
  ) +
  labs(x = NULL, y = "Relative efficiency gain") +
  theme_scholz(base_size = 8.8, legend_position = "bottom") +
  theme(axis.text.x = element_blank(), axis.ticks.x = element_blank())

save_scholz_pdf(p_schur, file.path(res_dir, "fig_schur_ablation.pdf"), width = 6.6, height = 3.9)

# Figure 5: v0.6.1 SIMD & Hot-Path Speedup Lollipop Plot (PR #85)
simd_plot_df <- simd_df %>%
  mutate(
    benchmark_f = factor(benchmark, levels = rev(benchmark)),
    category_f = factor(category, levels = c("IR / Transform", "Linear Algebra", "Metric / HMC", "End-to-End"))
  )

cat_colors <- c(
  "IR / Transform" = "#0E3254",
  "Linear Algebra" = "#3B7EA1",
  "Metric / HMC"   = "#1B7837",
  "End-to-End"     = "#D59A3B"
)

p_simd <- ggplot(simd_plot_df, aes(x = speedup, y = benchmark_f, colour = category_f, shape = category_f)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", colour = "#555555", linewidth = 0.45) +
  geom_segment(aes(x = 1.0, xend = speedup, yend = benchmark_f), linewidth = 0.8, alpha = 0.85) +
  geom_point(size = 2.7) +
  geom_text(aes(label = sprintf("%.2fx", speedup)), hjust = -0.25, size = 2.7,
            family = "Liberation Sans", show.legend = FALSE) +
  scale_x_log10(
    limits = c(1.0, 55),
    breaks = c(1, 2, 5, 10, 20, 40),
    labels = c("1x", "2x", "5x", "10x", "20x", "40x")
  ) +
  scale_colour_manual(values = cat_colors, name = "Component") +
  scale_shape_manual(values = c(16, 17, 15, 18), name = "Component") +
  labs(
    x = "Single-core speedup over v0.6.0 baseline (log scale; Ryzen 9 5900X)",
    y = NULL
  ) +
  theme_scholz(base_size = 9.2, legend_position = "bottom") +
  theme(axis.text.y = element_text(size = 8.4))

save_scholz_pdf(p_simd, file.path(res_dir, "fig_simd_speedups.pdf"), width = 6.8, height = 3.8)

cat("Generated all 5 publication-grade Scholz-styled vector PDFs in", res_dir, "\n")
