# Analysis, vector figures, and Typst tables for Paper 4: Lévy-Curl Transport.
suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(jsonlite)
  library(scales)
  library(readr)
})

# Resolve paths relative to papers/04-levy-curl-transport/
args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
if (length(file_arg) > 0) {
  script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[1])))
  paper_dir <- normalizePath(file.path(script_dir, "..", ".."))
} else {
  paper_dir <- normalizePath(".")
}

source(file.path(paper_dir, "..", "shared", "R", "theme_numenomics.R"))
source(file.path(paper_dir, "..", "shared", "R", "typst_tables.R"))

save_fig_vec <- function(plot, path_no_ext, width = 6.2, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

csv_path <- file.path(paper_dir, "results", "bench_results.csv")
fig_dir <- file.path(paper_dir, "results", "figures")
tab_dir <- file.path(paper_dir, "results", "tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)

raw <- read_csv(csv_path, show_col_types = FALSE)

method_levels <- c(
  "gaussian_bridge",
  "levy_only",
  "levy_curl",
  "full_levy_curl_wfr",
  "adaptive_levy_curl_wfr"
)
method_labels <- c(
  "gaussian_bridge"        = "Gaussian Bridge",
  "levy_only"              = "Lévy Only",
  "levy_curl"              = "Lévy + Curl",
  "full_levy_curl_wfr"     = "Fixed Lévy-Curl + WFR",
  "adaptive_levy_curl_wfr" = "Adaptive Lévy-Curl + WFR"
)
target_levels <- c(
  "student_t_10d",
  "student_t_mix_10d",
  "gmm_4mode_10d",
  "rosenbrock_10d",
  "neals_funnel_10d"
)
target_labels <- c(
  "student_t_10d"     = "Student-t (10D)",
  "student_t_mix_10d" = "Student-t Mix (\u03bd=1.5)",
  "gmm_4mode_10d"     = "GMM 4-Mode (10D)",
  "rosenbrock_10d"    = "Rosenbrock (10D)",
  "neals_funnel_10d"  = "Neal's Funnel (10D)"
)

method_colors <- c(
  "Gaussian Bridge"          = unname(numenomics_palette["slate"]),
  "Lévy Only"                = unname(numenomics_palette["gold"]),
  "Lévy + Curl"              = unname(numenomics_palette["purple"]),
  "Fixed Lévy-Curl + WFR"    = unname(numenomics_palette["teal"]),
  "Adaptive Lévy-Curl + WFR" = unname(numenomics_palette["primary"])
)

df <- raw %>%
  mutate(
    method_f = factor(method, levels = method_levels, labels = method_labels[method_levels]),
    target_f = factor(target, levels = target_levels, labels = target_labels[target_levels]),
    ess_pct = 100 * ess_ratio,
    abs_log_z_err = abs(log_z_err)
  )

agg <- df %>%
  group_by(target, target_f, method, method_f) %>%
  summarise(
    ess_pct_mean = mean(ess_pct),
    ess_pct_sd   = sd(ess_pct),
    log_z_rmse   = sqrt(mean(log_z_err^2)),
    log_z_bias   = mean(log_z_err),
    log_z_sd     = sd(log_z_err),
    swd_mean     = mean(swd),
    swd_sd       = sd(swd),
    tvd_mean     = if (all(is.na(mode_tvd))) NA_real_ else mean(mode_tvd, na.rm = TRUE),
    tvd_sd       = if (all(is.na(mode_tvd))) NA_real_ else sd(mode_tvd, na.rm = TRUE),
    khat_mean    = mean(pareto_khat),
    khat_sd      = sd(pareto_khat),
    wall_mean    = mean(wall_time_s),
    .groups = "drop"
  )

# =============================================================================
# Figure 1: Effective Sample Size (%) across targets and ablation variants
# =============================================================================
p_ess <- ggplot(agg, aes(x = target_f, y = ess_pct_mean, fill = method_f)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.72, color = "white", linewidth = 0.2) +
  geom_errorbar(
    aes(ymin = pmax(0, ess_pct_mean - ess_pct_sd), ymax = ess_pct_mean + ess_pct_sd),
    position = position_dodge(width = 0.78),
    width = 0.22,
    linewidth = 0.35,
    color = "#222222"
  ) +
  scale_fill_manual(values = method_colors, name = "Variant") +
  scale_y_continuous(labels = function(x) paste0(x, "%"), expand = expansion(mult = c(0, 0.12))) +
  labs(
    title = "Effective Sample Size Across Ablation Variants",
    subtitle = "Mean \u00b1 SD over 4 seeds (K = 24 steps, N = 1,024 particles)",
    x = NULL,
    y = "Terminal ESS (%)"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(
    axis.text.x = element_text(angle = 14, hjust = 0.85),
    legend.position = "bottom"
  ) +
  guides(fill = guide_legend(nrow = 2))

save_fig_vec(p_ess, file.path(fig_dir, "fig1_ess_ablation"), width = 6.4, height = 3.7)

# =============================================================================
# Figure 2: Pareto k-hat diagnostic vs Vehtari et al. (2024) 0.7 threshold
# =============================================================================
agg_k <- agg %>%
  mutate(
    khat_plot = pmin(khat_mean, 3.0),
    clipped = khat_mean > 3.0,
    khat_label = ifelse(clipped, sprintf("%.1f", khat_mean), "")
  )

p_khat <- ggplot(agg_k, aes(x = target_f, y = khat_plot, fill = method_f)) +
  geom_hline(yintercept = 0.7, linetype = "dashed", color = numenomics_palette["accent"], linewidth = 0.65) +
  geom_col(position = position_dodge(width = 0.78), width = 0.72, color = "white", linewidth = 0.2) +
  geom_text(
    aes(label = khat_label, y = 3.06),
    position = position_dodge(width = 0.78),
    size = 2.4,
    fontface = "bold",
    color = "#444444"
  ) +
  annotate(
    "label",
    x = 0.55,
    y = 1.05,
    label = "PSIS threshold (k-hat = 0.7)",
    hjust = 0,
    vjust = 0.5,
    size = 2.6,
    fontface = "italic",
    color = numenomics_palette["accent"],
    fill = "white",
    linewidth = 0,
    label.padding = unit(0.12, "lines")
  ) +
  scale_fill_manual(values = method_colors, name = "Variant") +
  scale_y_continuous(limits = c(0, 3.25), breaks = c(0, 0.7, 1.5, 2.25, 3.0)) +
  labs(
    title = "Importance-Weight Tail Diagnostic (Pareto k-hat)",
    subtitle = "Values > 3.0 capped for readability with exact mean printed above bar",
    x = NULL,
    y = "Mean Pareto k-hat (lower is better)"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(
    axis.text.x = element_text(angle = 14, hjust = 0.85),
    legend.position = "bottom"
  ) +
  guides(fill = guide_legend(nrow = 2))

save_fig_vec(p_khat, file.path(fig_dir, "fig2_pareto_khat"), width = 6.4, height = 3.7)

# =============================================================================
# Figure 3: Quality-Reliability Frontier (ESS vs Pareto k-hat across all runs)
# =============================================================================
df_front <- df %>%
  mutate(khat_cap = pmin(pmax(pareto_khat, -0.2), 3.5))

ymax_front <- max(78, max(df_front$ess_pct, na.rm = TRUE) * 1.22)

p_frontier <- ggplot(df_front, aes(x = khat_cap, y = ess_pct, color = method_f, shape = target_f)) +
  annotate(
    "rect",
    xmin = -Inf, xmax = 0.7, ymin = 5, ymax = Inf,
    fill = "#e8f4ee", alpha = 0.6
  ) +
  geom_vline(xintercept = 0.7, linetype = "dashed", color = numenomics_palette["teal"], linewidth = 0.55) +
  geom_point(size = 2.3, alpha = 0.85) +
  annotate(
    "text",
    x = -0.18, y = ymax_front * 0.98,
    label = "Reliable regime (k-hat < 0.7, ESS > 5%)",
    hjust = 0, vjust = 1,
    size = 2.6, fontface = "bold",
    color = numenomics_palette["teal"]
  ) +
  scale_color_manual(values = method_colors, name = "Variant") +
  scale_shape_manual(values = c(16, 17, 15, 18, 8), name = "Target") +
  scale_x_continuous(limits = c(-0.25, 3.6), breaks = c(0, 0.7, 1.5, 2.5, 3.5)) +
  scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(0, ymax_front)) +
  labs(
    title = "Terminal ESS vs. Pareto k-hat Across 100 Benchmark Runs",
    subtitle = "Residual post-cloning weights (frequent WFR cloning resets terminal weight dispersion)",
    x = "Pareto k-hat (capped at 3.5)",
    y = "Terminal ESS (%)"
  ) +
  theme_numenomics(base_size = 9.5) +
  theme(legend.position = "bottom", legend.box = "vertical") +
  guides(
    color = guide_legend(nrow = 2, order = 1),
    shape = guide_legend(nrow = 2, order = 2)
  )

save_fig_vec(p_frontier, file.path(fig_dir, "fig3_reliability_frontier"), width = 6.4, height = 4.2)

fmt_pm_u <- function(mean_val, sd_val, digits = 2) {
  sprintf(paste0("%.", digits, "f \u00b1 %.", digits, "f"), mean_val, sd_val)
}

tighten_typst_table <- function(path, inset_x = "4pt", inset_y = "3pt") {
  txt <- readLines(path, warn = FALSE)
  txt <- sub("inset: \\(x: 6pt, y: 4.5pt\\)", sprintf("inset: (x: %s, y: %s)", inset_x, inset_y), txt)
  writeLines(txt, path)
}

# =============================================================================
# Table 1: Full Factorial Ablation Table (all 5 targets x 5 methods)
# =============================================================================
tab1_df <- agg %>%
  arrange(target_f, method_f) %>%
  transmute(
    Target = as.character(target_f),
    Variant = as.character(method_f),
    `ESS (%)` = fmt_pm_u(ess_pct_mean, ess_pct_sd, 1),
    `log Z RMSE` = sprintf("%.3f", log_z_rmse),
    `log Z Bias` = sprintf("%+.3f", log_z_bias),
    `SWD` = fmt_pm_u(swd_mean, swd_sd, 2),
    `Pareto k-hat` = fmt_pm_u(khat_mean, khat_sd, 2)
  )

write_typst_table(
  tab1_df,
  file.path(tab_dir, "ablation_main.typ"),
  col_names = names(tab1_df),
  align = c("left", "left", "right", "right", "right", "right", "right")
)
tighten_typst_table(file.path(tab_dir, "ablation_main.typ"), inset_x = "4pt", inset_y = "2.8pt")

# =============================================================================
# Table 2: Multimodal & Heavy-Tailed Mode-Weight TVD + Runtime Summary
# =============================================================================
tab2_df <- agg %>%
  filter(target %in% c("student_t_mix_10d", "gmm_4mode_10d")) %>%
  arrange(target_f, method_f) %>%
  transmute(
    Target = as.character(target_f),
    Variant = as.character(method_f),
    `Mode TVD` = fmt_pm_u(tvd_mean, tvd_sd, 3),
    `SWD` = fmt_pm_u(swd_mean, swd_sd, 2),
    `ESS (%)` = fmt_pm_u(ess_pct_mean, ess_pct_sd, 1),
    `Pareto k-hat` = sprintf("%.2f", khat_mean),
    `Time (s)` = sprintf("%.2f", wall_mean)
  )

write_typst_table(
  tab2_df,
  file.path(tab_dir, "multimodal_tvd.typ"),
  col_names = names(tab2_df),
  align = c("left", "left", "right", "right", "right", "right", "right")
)
tighten_typst_table(file.path(tab_dir, "multimodal_tvd.typ"), inset_x = "4pt", inset_y = "3.2pt")

# =============================================================================
# Table 3: SOTA Reference Point (BlackJAX SMC & NUTS) + posteriordb Validation
# =============================================================================
sota_csv <- file.path(paper_dir, "results", "sota_posteriordb.csv")
if (file.exists(sota_csv)) {
  sota_raw <- read_csv(sota_csv, show_col_types = FALSE)

  sota_target_levels <- c(
    "student_t_10d",
    "student_t_mix_10d",
    "gmm_4mode_10d",
    "neals_funnel_10d",
    "low_dim_gauss_mix",
    "eight_schools_noncentered",
    "blr"
  )
  sota_target_labels <- c(
    "student_t_10d"             = "Student-t (10D)",
    "student_t_mix_10d"         = "Student-t Mix (\u03bd=1.5)",
    "gmm_4mode_10d"             = "GMM 4-Mode (10D)",
    "neals_funnel_10d"          = "Neal's Funnel (10D)",
    "low_dim_gauss_mix"         = "low_dim_gauss_mix (5D)",
    "eight_schools_noncentered" = "eight_schools_nc (10D)",
    "blr"                       = "blr (6D)"
  )
  sota_method_levels <- c("adaptive_levy_curl", "blackjax_smc", "blackjax_nuts")
  sota_method_labels <- c(
    "adaptive_levy_curl" = "Adaptive Lévy-Curl",
    "blackjax_smc"       = "BlackJAX SMC",
    "blackjax_nuts"      = "BlackJAX NUTS"
  )

  tab3_df <- sota_raw %>%
    mutate(
      target_f = factor(target, levels = sota_target_levels, labels = sota_target_labels[sota_target_levels]),
      method_f = factor(method, levels = sota_method_levels, labels = sota_method_labels[sota_method_levels])
    ) %>%
    arrange(target_f, method_f) %>%
    rowwise() %>%
    mutate(
      primary_acc = if (suite == "analytical") {
        sprintf("%.2f", swd)
      } else {
        sprintf("%.3f", rms_mean_z)
      },
      secondary_acc = if (suite == "analytical") {
        if (is.na(mode_tvd)) "--" else sprintf("%.3f", mode_tvd)
      } else {
        sprintf("%.3f", rms_sd_rel_err)
      },
      logz_col = if (method == "blackjax_nuts") {
        "--"
      } else if (suite == "analytical") {
        sprintf("%.3f", abs_log_z_err)
      } else {
        sprintf("%.1f", log_z_hat)
      },
      diag_col = if (method == "adaptive_levy_curl") {
        sprintf("k-hat=%.2f", pareto_khat)
      } else if (method == "blackjax_smc") {
        sprintf("%d steps", as.integer(smc_steps))
      } else {
        if (!is.na(divergences) && divergences > 0) {
          sprintf("R-hat=%.2f (%d div)", max_rhat, as.integer(divergences))
        } else {
          sprintf("R-hat=%.2f", max_rhat)
        }
      }
    ) %>%
    ungroup() %>%
    transmute(
      Target = as.character(target_f),
      Method = as.character(method_f),
      `SWD / RMS z` = primary_acc,
      `TVD / SD err` = secondary_acc,
      `|err| / log Z` = logz_col,
      Diagnostic = diag_col
    )

  write_typst_table(
    tab3_df,
    file.path(tab_dir, "sota_posteriordb.typ"),
    col_names = names(tab3_df),
    align = c("left", "left", "right", "right", "right", "right")
  )
  tighten_typst_table(file.path(tab_dir, "sota_posteriordb.typ"), inset_x = "4pt", inset_y = "2.6pt")
  # Visually separate analytical targets (top) from posteriordb models (bottom)
  tab3_lines <- readLines(file.path(tab_dir, "sota_posteriordb.typ"), warn = FALSE)
  pdb_idx <- grep("low\\\\_dim\\\\_gauss\\\\_mix", tab3_lines)
  if (length(pdb_idx) > 0) {
    split_at <- pdb_idx[1]
    tab3_lines <- append(tab3_lines, "  table.hline(stroke: 0.4pt),", after = split_at - 1)
    writeLines(tab3_lines, file.path(tab_dir, "sota_posteriordb.typ"))
  }
  cat("Generated 3 figures in", fig_dir, "and 3 Typst tables in", tab_dir, "\n")
} else {
  cat("Generated 3 figures in", fig_dir, "and 2 Typst tables in", tab_dir, "\n")
}
