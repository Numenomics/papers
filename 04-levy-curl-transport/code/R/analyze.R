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
  "adaptive_gauss_nocurl_wfr",
  "adaptive_gauss_curl_wfr",
  "adaptive_levy_nocurl_wfr",
  "adaptive_levy_curl_wfr"
)
method_labels <- c(
  "gaussian_bridge"           = "Gaussian Bridge",
  "levy_only"                 = "Lévy Only",
  "levy_curl"                 = "Lévy + Curl",
  "full_levy_curl_wfr"        = "Fixed Lévy-Curl + WFR",
  "adaptive_gauss_nocurl_wfr" = "Adapt. Gauss (No Curl)",
  "adaptive_gauss_curl_wfr"   = "Adapt. Gauss + Curl",
  "adaptive_levy_nocurl_wfr"  = "Adapt. Lévy (No Curl)",
  "adaptive_levy_curl_wfr"    = "Adaptive Lévy-Curl + WFR"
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
  "Adapt. Gauss (No Curl)"   = "#8fa8c8",
  "Adapt. Gauss + Curl"      = "#4f7cac",
  "Adapt. Lévy (No Curl)"    = "#d47a57",
  "Adaptive Lévy-Curl + WFR" = unname(numenomics_palette["primary"])
)

df <- raw %>%
  mutate(
    method_f = factor(method, levels = method_levels, labels = method_labels[method_levels]),
    target_f = factor(target, levels = target_levels, labels = target_labels[target_levels]),
    ess_pct = 100 * ess_ratio,
    anc_pct = 100 * ancestor_survival_frac,
    abs_log_z_err = abs(log_z_err)
  )

agg <- df %>%
  group_by(target, target_f, method, method_f) %>%
  summarise(
    ess_pct_mean  = mean(ess_pct),
    ess_pct_sd    = sd(ess_pct),
    anc_pct_mean  = mean(anc_pct),
    log_z_rmse    = sqrt(mean(log_z_err^2)),
    log_z_bias    = mean(log_z_err),
    log_z_sd      = sd(log_z_err),
    sw1_mean      = mean(sw1),
    sw1_sd        = sd(sw1),
    tvd_mean      = if (all(is.na(mode_tvd))) NA_real_ else mean(mode_tvd, na.rm = TRUE),
    tvd_sd        = if (all(is.na(mode_tvd))) NA_real_ else sd(mode_tvd, na.rm = TRUE),
    khat_mean     = if (all(is.na(pareto_khat))) NA_real_ else mean(pareto_khat, na.rm = TRUE),
    khat_sd       = if (sum(!is.na(pareto_khat)) > 1) sd(pareto_khat, na.rm = TRUE) else NA_real_,
    khat_n_ok     = sum(!is.na(pareto_khat)),
    wall_post_jit = mean(wall_time_s[seed > 0]),
    wall_mean     = mean(wall_time_s),
    .groups = "drop"
  )

# =============================================================================
# Figure 1: Effective Sample Size (%) across targets and ablation variants
# =============================================================================
p_ess <- ggplot(agg, aes(x = target_f, y = ess_pct_mean, fill = method_f)) +
  geom_col(position = position_dodge(width = 0.84), width = 0.78, color = "white", linewidth = 0.15) +
  geom_errorbar(
    aes(ymin = pmax(0, ess_pct_mean - ess_pct_sd), ymax = ess_pct_mean + ess_pct_sd),
    position = position_dodge(width = 0.84),
    width = 0.22,
    linewidth = 0.3,
    color = "#222222"
  ) +
  scale_fill_manual(values = method_colors, name = "Variant") +
  scale_y_continuous(labels = function(x) paste0(x, "%"), expand = expansion(mult = c(0, 0.12))) +
  labs(
    title = "Terminal Effective Sample Size Across Ablation and Adaptive Controls",
    subtitle = "Mean \u00b1 SD over 4 seeds (K = 24 steps, N = 1,024 particles, unclipped target potential)",
    x = NULL,
    y = "Terminal ESS (%)"
  ) +
  theme_numenomics(base_size = 9.0) +
  theme(
    axis.text.x = element_text(angle = 14, hjust = 0.85),
    legend.position = "bottom"
  ) +
  guides(fill = guide_legend(nrow = 3))

save_fig_vec(p_ess, file.path(fig_dir, "fig1_ess_ablation"), width = 6.6, height = 4.0)

# =============================================================================
# Figure 2: Pareto k-hat diagnostic vs single-step PSIS reference
# =============================================================================
agg_k <- agg %>%
  mutate(
    khat_plot = ifelse(is.na(khat_mean), 0, pmin(khat_mean, 3.0)),
    clipped = !is.na(khat_mean) & khat_mean > 3.0,
    khat_label = case_when(
      is.na(khat_mean) ~ "NA",
      clipped ~ sprintf("%.1f", khat_mean),
      khat_n_ok < 4 ~ sprintf("*%d", khat_n_ok),
      TRUE ~ ""
    )
  )

p_khat <- ggplot(agg_k, aes(x = target_f, y = khat_plot, fill = method_f)) +
  geom_hline(yintercept = 0.668, linetype = "dashed", color = numenomics_palette["accent"], linewidth = 0.6) +
  geom_col(position = position_dodge(width = 0.84), width = 0.78, color = "white", linewidth = 0.15) +
  geom_text(
    aes(label = khat_label, y = ifelse(is.na(khat_mean), 0.15, pmin(khat_plot, 3.0) + 0.08)),
    position = position_dodge(width = 0.84),
    size = 2.1,
    fontface = "bold",
    color = "#444444"
  ) +
  annotate(
    "label",
    x = 0.55,
    y = 1.05,
    label = "Single-step IS rule (k-hat = 0.67 at N = 1,024)",
    hjust = 0,
    vjust = 0.5,
    size = 2.5,
    fontface = "italic",
    color = numenomics_palette["accent"],
    fill = "white",
    linewidth = 0,
    label.padding = unit(0.12, "lines")
  ) +
  scale_fill_manual(values = method_colors, name = "Variant") +
  scale_y_continuous(limits = c(0, 3.25), breaks = c(0, 0.67, 1.5, 2.25, 3.0)) +
  labs(
    title = "Terminal Importance-Weight Tail Diagnostic (Validated PSIS k-hat)",
    subtitle = "Values > 3.0 capped with exact mean printed above bar; *m marks m < 4 valid GPD fits",
    x = NULL,
    y = "Mean Terminal Pareto k-hat (lower is better)"
  ) +
  theme_numenomics(base_size = 9.0) +
  theme(
    axis.text.x = element_text(angle = 14, hjust = 0.85),
    legend.position = "bottom"
  ) +
  guides(fill = guide_legend(nrow = 3))

save_fig_vec(p_khat, file.path(fig_dir, "fig2_pareto_khat"), width = 6.6, height = 4.0)

# =============================================================================
# Figure 3: Terminal ESS vs Pareto k-hat colored by |log Z error| (NO misleading
# "Reliable regime" box; shows multi-step evidence bias despite low terminal k-hat)
# =============================================================================
df_front <- df %>%
  filter(!is.na(pareto_khat)) %>%
  mutate(
    khat_cap = pmin(pmax(pareto_khat, -0.2), 3.5),
    err_band = cut(
      abs_log_z_err,
      breaks = c(-Inf, 0.25, 1.0, Inf),
      labels = c("|log Z err| <= 0.25", "0.25 < |log Z err| <= 1.0", "|log Z err| > 1.0")
    )
  )

ymax_front <- max(78, max(df_front$ess_pct, na.rm = TRUE) * 1.18)

err_colors <- c(
  "|log Z err| <= 0.25"       = unname(numenomics_palette["teal"]),
  "0.25 < |log Z err| <= 1.0" = unname(numenomics_palette["gold"]),
  "|log Z err| > 1.0"         = unname(numenomics_palette["accent"])
)

p_frontier <- ggplot(df_front, aes(x = khat_cap, y = ess_pct, color = err_band, shape = target_f)) +
  geom_vline(xintercept = 0.668, linetype = "dashed", color = "#555555", linewidth = 0.55) +
  geom_point(size = 2.2, alpha = 0.85) +
  annotate(
    "text",
    x = 0.72, y = ymax_front * 0.97,
    label = "Nominal IS cutoff (k-hat = 0.67);\ndoes not bound multi-step error under cloning",
    hjust = 0, vjust = 1,
    size = 2.45, fontface = "italic",
    color = "#444444"
  ) +
  scale_color_manual(values = err_colors, name = "Evidence Error") +
  scale_shape_manual(values = c(16, 17, 15, 18, 8), name = "Target") +
  scale_x_continuous(limits = c(-0.25, 3.6), breaks = c(0, 0.67, 1.5, 2.5, 3.5)) +
  scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(0, ymax_front)) +
  labs(
    title = "Terminal ESS vs. Terminal Pareto k-hat Colored by |log Z| Error",
    subtitle = "All valid-fit runs across 8 variants x 5 targets x 4 seeds; red points at low k-hat show large |log Z| error",
    x = "Terminal Pareto k-hat (capped at 3.5)",
    y = "Terminal ESS (%)"
  ) +
  theme_numenomics(base_size = 9.0) +
  theme(legend.position = "bottom", legend.box = "vertical") +
  guides(
    color = guide_legend(nrow = 1, order = 1),
    shape = guide_legend(nrow = 2, order = 2)
  )

save_fig_vec(p_frontier, file.path(fig_dir, "fig3_reliability_frontier"), width = 6.6, height = 4.3)

fmt_pm_u <- function(mean_val, sd_val, digits = 2) {
  ifelse(
    is.na(mean_val),
    "fail",
    ifelse(
      is.na(sd_val),
      sprintf(paste0("%.", digits, "f"), mean_val),
      sprintf(paste0("%.", digits, "f \u00b1 %.", digits, "f"), mean_val, sd_val)
    )
  )
}

tighten_typst_table <- function(path, inset_x = "4pt", inset_y = "3pt") {
  txt <- readLines(path, warn = FALSE)
  txt <- sub("inset: \\(x: 6pt, y: 4.5pt\\)", sprintf("inset: (x: %s, y: %s)", inset_x, inset_y), txt)
  writeLines(txt, path)
}

# =============================================================================
# Table 1: Full 8-Variant Ablation & Matched Adaptive Controls (5 targets x 8)
# =============================================================================
tab1_df <- agg %>%
  arrange(target_f, method_f) %>%
  transmute(
    Target = as.character(target_f),
    Variant = as.character(method_f),
    `ESS (%)` = fmt_pm_u(ess_pct_mean, ess_pct_sd, 1),
    `Anc. (%)` = sprintf("%.1f", anc_pct_mean),
    `log Z RMSE` = sprintf("%.3f", log_z_rmse),
    `log Z Bias` = sprintf("%+.3f", log_z_bias),
    `1-SWD` = fmt_pm_u(sw1_mean, sw1_sd, 2),
    `Pareto k-hat` = ifelse(
      khat_n_ok == 4,
      fmt_pm_u(khat_mean, khat_sd, 2),
      ifelse(khat_n_ok == 0, "fail (0/4)", sprintf("%.2f (%d/4)", khat_mean, khat_n_ok))
    )
  )

write_typst_table(
  tab1_df,
  file.path(tab_dir, "ablation_main.typ"),
  col_names = names(tab1_df),
  align = c("left", "left", "right", "right", "right", "right", "right", "right")
)
tighten_typst_table(file.path(tab_dir, "ablation_main.typ"), inset_x = "3.2pt", inset_y = "2.0pt")

# =============================================================================
# Table 2: Multimodal Responsibility Mode-TVD + Matched Post-JIT Runtime (s1-3)
# =============================================================================
tab2_df <- agg %>%
  filter(target %in% c("student_t_mix_10d", "gmm_4mode_10d")) %>%
  arrange(target_f, method_f) %>%
  transmute(
    Target = as.character(target_f),
    Variant = as.character(method_f),
    `Mode TVD` = fmt_pm_u(tvd_mean, tvd_sd, 3),
    `1-SWD` = fmt_pm_u(sw1_mean, sw1_sd, 2),
    `ESS (%)` = fmt_pm_u(ess_pct_mean, ess_pct_sd, 1),
    `Pareto k-hat` = ifelse(is.na(khat_mean), "fail", sprintf("%.2f", khat_mean)),
    `Post-JIT (s)` = sprintf("%.2f", wall_post_jit)
  )

write_typst_table(
  tab2_df,
  file.path(tab_dir, "multimodal_tvd.typ"),
  col_names = names(tab2_df),
  align = c("left", "left", "right", "right", "right", "right", "right")
)
tighten_typst_table(file.path(tab_dir, "multimodal_tvd.typ"), inset_x = "3.8pt", inset_y = "2.6pt")

# =============================================================================
# Table 3: Multi-Seed (4 Seeds) External Comparison (BlackJAX SMC & NUTS) + posteriordb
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
  sota_method_levels <- c(
    "adaptive_levy_curl",
    "laplace_t5_is",
    "laplace_adaptive_gauss",
    "laplace_adaptive_levy_curl",
    "blackjax_smc",
    "blackjax_nuts"
  )
  sota_method_labels <- c(
    "adaptive_levy_curl"         = "Adaptive Lévy-Curl",
    "laplace_t5_is"              = "Laplace t5 IS (K=0)",
    "laplace_adaptive_gauss"     = "Laplace + Adapt. Gauss",
    "laplace_adaptive_levy_curl" = "Laplace + Lévy-Curl",
    "blackjax_smc"               = "BlackJAX SMC",
    "blackjax_nuts"              = "BlackJAX NUTS"
  )

  tab3_df <- sota_raw %>%
    mutate(
      target_f = factor(target, levels = sota_target_levels, labels = sota_target_labels[sota_target_levels]),
      method_f = factor(method, levels = sota_method_levels, labels = sota_method_labels[sota_method_levels]),
      lz_err = ifelse(is.na(log_z_hat) | is.na(log_z_ref), NA_real_, log_z_hat - log_z_ref)
    ) %>%
    group_by(suite, target, target_f, method, method_f) %>%
    summarise(
      sw1_m    = if (all(is.na(sw1))) NA_real_ else mean(sw1, na.rm = TRUE),
      sw1_s    = if (sum(!is.na(sw1)) > 1) sd(sw1, na.rm = TRUE) else NA_real_,
      tvd_m    = if (all(is.na(mode_tvd))) NA_real_ else mean(mode_tvd, na.rm = TRUE),
      tvd_s    = if (sum(!is.na(mode_tvd)) > 1) sd(mode_tvd, na.rm = TRUE) else NA_real_,
      mz_m     = if (all(is.na(rms_mean_z))) NA_real_ else mean(rms_mean_z, na.rm = TRUE),
      mz_s     = if (sum(!is.na(rms_mean_z)) > 1) sd(rms_mean_z, na.rm = TRUE) else NA_real_,
      sr_m     = if (all(is.na(rms_sd_rel_err))) NA_real_ else mean(rms_sd_rel_err, na.rm = TRUE),
      sr_s     = if (sum(!is.na(rms_sd_rel_err)) > 1) sd(rms_sd_rel_err, na.rm = TRUE) else NA_real_,
      has_lz   = !all(is.na(log_z_hat)),
      has_ref  = !all(is.na(log_z_ref)),
      lz_m     = if (all(is.na(log_z_hat))) NA_real_ else mean(log_z_hat, na.rm = TRUE),
      lz_sd    = if (sum(!is.na(log_z_hat)) > 1) sd(log_z_hat, na.rm = TRUE) else NA_real_,
      lz_rmse  = if (all(is.na(lz_err))) NA_real_ else sqrt(mean(lz_err^2, na.rm = TRUE)),
      khat_m   = if (all(is.na(pareto_khat))) NA_real_ else mean(pareto_khat, na.rm = TRUE),
      ess_m    = if (all(is.na(ess_ratio))) NA_real_ else 100 * mean(ess_ratio, na.rm = TRUE),
      steps_m  = if (all(is.na(smc_steps))) NA_real_ else mean(smc_steps, na.rm = TRUE),
      rhat_m   = if (all(is.na(max_rhat))) NA_real_ else mean(max_rhat, na.rm = TRUE),
      div_tot  = if (all(is.na(divergences))) 0L else as.integer(sum(divergences, na.rm = TRUE)),
      .groups  = "drop"
    ) %>%
    arrange(target_f, method_f) %>%
    rowwise() %>%
    mutate(
      primary_acc = if (suite == "analytical") {
        fmt_pm_u(sw1_m, sw1_s, 2)
      } else if (mz_m >= 10) {
        sprintf("%.1f \u00b1 %.1f", mz_m, mz_s)
      } else {
        fmt_pm_u(mz_m, mz_s, 3)
      },
      secondary_acc = if (suite == "analytical") {
        if (is.na(tvd_m)) "--" else fmt_pm_u(tvd_m, tvd_s, 3)
      } else if (sr_m >= 10) {
        sprintf("%.1f \u00b1 %.1f", sr_m, sr_s)
      } else {
        fmt_pm_u(sr_m, sr_s, 3)
      },
      logz_col = if (method == "blackjax_nuts" || !has_lz) {
        "--"
      } else if (suite == "analytical") {
        sprintf("%.3f", lz_rmse)
      } else if (has_ref) {
        if (lz_rmse < 10.0) {
          sprintf("%.2f (%.3f)", lz_m, lz_rmse)
        } else {
          sprintf("%.1f (%.1f)", lz_m, lz_rmse)
        }
      } else {
        sprintf("%.2f \u00b1 %.2f", lz_m, lz_sd)
      },
      diag_col = if (method %in% c("adaptive_levy_curl", "laplace_t5_is", "laplace_adaptive_gauss", "laplace_adaptive_levy_curl")) {
        if (is.na(khat_m)) "k-hat=fail" else sprintf("k-hat=%.2f (ESS %.0f%%)", khat_m, ess_m)
      } else if (method == "blackjax_smc") {
        sprintf("%.1f steps (ESS %.0f%%)", steps_m, ess_m)
      } else {
        if (div_tot > 0) {
          sprintf("R-hat=%.2f (%d div)", rhat_m, div_tot)
        } else {
          sprintf("R-hat=%.2f", rhat_m)
        }
      }
    ) %>%
    ungroup() %>%
    transmute(
      Target = as.character(target_f),
      Method = as.character(method_f),
      `1-SWD / RMS z` = primary_acc,
      `TVD / SD err` = secondary_acc,
      `RMSE / log Z (RMSE)` = logz_col,
      Diagnostic = diag_col
    )

  write_typst_table(
    tab3_df,
    file.path(tab_dir, "sota_posteriordb.typ"),
    col_names = names(tab3_df),
    align = c("left", "left", "right", "right", "right", "right")
  )
  tighten_typst_table(file.path(tab_dir, "sota_posteriordb.typ"), inset_x = "3.4pt", inset_y = "2.4pt")
  # Visually separate analytical targets (top) from posteriordb models (bottom)
  tab3_lines <- readLines(file.path(tab_dir, "sota_posteriordb.typ"), warn = FALSE)
  pdb_idx <- grep("low\\\\_dim\\\\_gauss\\\\_mix", tab3_lines)
  if (length(pdb_idx) > 0) {
    split_at <- pdb_idx[1]
    tab3_lines <- append(tab3_lines, "  table.hline(stroke: 0.4pt),", after = split_at - 1)
    writeLines(tab3_lines, file.path(tab_dir, "sota_posteriordb.typ"))
  }

  # =============================================================================
  # Table 4: 4-Seed Frozen Phase-1 Laplace Affine Preconditioning on posteriordb
  # =============================================================================
  lap_csv <- file.path(paper_dir, "results", "laplace_posteriordb.csv")
  if (file.exists(lap_csv)) {
    lap_raw <- read_csv(lap_csv, show_col_types = FALSE)
    lap_target_levels <- c("blr", "eight_schools_noncentered", "low_dim_gauss_mix")
    lap_target_labels <- c(
      "blr"                       = "blr (6D)",
      "eight_schools_noncentered" = "eight_schools_nc (10D)",
      "low_dim_gauss_mix"         = "low_dim_gauss_mix (5D)"
    )
    lap_method_levels <- c("laplace_t5_is", "laplace_adaptive_gauss", "laplace_adaptive_levy_curl")
    lap_method_labels <- c(
      "laplace_t5_is"              = "Laplace t5 IS (K=0)",
      "laplace_adaptive_gauss"     = "Laplace + Adapt. Gauss",
      "laplace_adaptive_levy_curl" = "Laplace + Lévy-Curl"
    )

    tab4_df <- lap_raw %>%
      mutate(
        target_f = factor(target, levels = lap_target_levels, labels = lap_target_labels[lap_target_levels]),
        method_f = factor(method, levels = lap_method_levels, labels = lap_method_labels[lap_method_levels]),
        log_z_err = ifelse(is.na(log_z_ref), NA_real_, log_z_hat - log_z_ref)
      ) %>%
      group_by(target, target_f, method, method_f) %>%
      summarise(
        has_ref    = !all(is.na(log_z_ref)),
        lz_mean    = mean(log_z_hat),
        lz_sd      = sd(log_z_hat),
        lz_rmse    = if (all(is.na(log_z_err))) NA_real_ else sqrt(mean(log_z_err^2)),
        lz_bias    = if (all(is.na(log_z_err))) NA_real_ else mean(log_z_err),
        ess_pct    = 100 * mean(ess_ratio),
        khat_mean  = mean(pareto_khat, na.rm = TRUE),
        rms_z_mean = mean(rms_mean_z),
        sd_err     = mean(rms_sd_rel_err),
        .groups    = "drop"
      ) %>%
      arrange(target_f, method_f) %>%
      transmute(
        Model = as.character(target_f),
        Method = as.character(method_f),
        `log Z RMSE / Mean` = ifelse(has_ref, sprintf("%.3f", lz_rmse), sprintf("%.2f \u00b1 %.2f", lz_mean, lz_sd)),
        `log Z Bias` = ifelse(has_ref, sprintf("%+.3f", lz_bias), "--"),
        `ESS (%)` = sprintf("%.1f", ess_pct),
        `Pareto k-hat` = sprintf("%.2f", khat_mean),
        `RMS z` = sprintf("%.3f", rms_z_mean),
        `SD err` = sprintf("%.3f", sd_err)
      )

    write_typst_table(
      tab4_df,
      file.path(tab_dir, "laplace_posteriordb.typ"),
      col_names = names(tab4_df),
      align = c("left", "left", "right", "right", "right", "right", "right", "right")
    )
    tighten_typst_table(file.path(tab_dir, "laplace_posteriordb.typ"), inset_x = "3.6pt", inset_y = "2.4pt")
  }
}

# =============================================================================
# Table 5 & Figure 4: 4-Seed Heavy-Tail, Anisotropy & Curl-Isolation Stress Suite
# =============================================================================
stress_csv <- file.path(paper_dir, "results", "stress_suite.csv")
if (file.exists(stress_csv)) {
  stress_raw <- read_csv(stress_csv, show_col_types = FALSE)

  st_target_levels <- c(
    "cauchy_shifted_10d",
    "student_t_far6_10d",
    "aniso_rot_gauss_10d",
    "twisted_banana_10d"
  )
  st_target_labels <- c(
    "cauchy_shifted_10d"  = "Shifted Cauchy (10D)",
    "student_t_far6_10d"  = "Far Student-t Mix (\u00b16)",
    "aniso_rot_gauss_10d" = "Aniso. Rot. Gauss (\u03ba=400)",
    "twisted_banana_10d"  = "Twisted Banana (10D)"
  )
  st_method_levels <- c(
    "adaptive_full_gauss_wfr",
    "adaptive_tbase_gauss_nocurl",
    "adaptive_tbase_gauss_curl",
    "adaptive_levy_nocurl",
    "adaptive_levy_curl",
    "blackjax_smc"
  )
  st_method_labels <- c(
    "adaptive_full_gauss_wfr"     = "Full-Gaussian + WFR",
    "adaptive_tbase_gauss_nocurl" = "t-Base Gauss (No Curl)",
    "adaptive_tbase_gauss_curl"   = "t-Base Gauss + Curl",
    "adaptive_levy_nocurl"        = "Adapt. Lévy (No Curl)",
    "adaptive_levy_curl"          = "Adaptive Lévy-Curl + WFR",
    "blackjax_smc"                = "BlackJAX SMC"
  )
  st_colors <- c(
    "Full-Gaussian + WFR"      = unname(numenomics_palette["slate"]),
    "t-Base Gauss (No Curl)"   = "#8fa8c8",
    "t-Base Gauss + Curl"      = "#4f7cac",
    "Adapt. Lévy (No Curl)"    = "#d47a57",
    "Adaptive Lévy-Curl + WFR" = unname(numenomics_palette["primary"]),
    "BlackJAX SMC"             = unname(numenomics_palette["gold"])
  )

  st_agg <- stress_raw %>%
    mutate(
      target_f = factor(target, levels = st_target_levels, labels = st_target_labels[st_target_levels]),
      method_f = factor(method, levels = st_method_levels, labels = st_method_labels[st_method_levels])
    ) %>%
    group_by(target, target_f, method, method_f) %>%
    summarise(
      lz_rmse  = sqrt(mean(log_z_err^2)),
      lz_bias  = mean(log_z_err),
      sw1_m    = mean(sw1),
      sw1_s    = sd(sw1),
      tvd_m    = if (all(is.na(mode_tvd))) NA_real_ else mean(mode_tvd, na.rm = TRUE),
      tvd_s    = if (sum(!is.na(mode_tvd)) > 1) sd(mode_tvd, na.rm = TRUE) else NA_real_,
      ess_pct  = 100 * mean(ess_ratio),
      khat_m   = if (all(is.na(pareto_khat))) NA_real_ else mean(pareto_khat, na.rm = TRUE),
      .groups  = "drop"
    )

  p_stress <- ggplot(st_agg, aes(x = target_f, y = lz_rmse, fill = method_f)) +
    geom_col(position = position_dodge(width = 0.84), width = 0.78, color = "white", linewidth = 0.15) +
    scale_fill_manual(values = st_colors, name = "Method") +
    scale_y_continuous(expand = expansion(mult = c(0, 0.12))) +
    labs(
      title = "Log-Evidence RMSE Across Heavy-Tailed, Anisotropic, and Curved Stress Targets",
      subtitle = "4 seeds (K = 24, N = 1,024 for bridges; N = 512 weighted BlackJAX Adaptive SMC); lower is better",
      x = NULL,
      y = "log Z RMSE (nats)"
    ) +
    theme_numenomics(base_size = 9.0) +
    theme(
      axis.text.x = element_text(angle = 12, hjust = 0.8),
      legend.position = "bottom"
    ) +
    guides(fill = guide_legend(nrow = 2))

  save_fig_vec(p_stress, file.path(fig_dir, "fig4_stress_suite"), width = 6.6, height = 4.0)

  tab5_df <- st_agg %>%
    arrange(target_f, method_f) %>%
    transmute(
      Target = as.character(target_f),
      Method = as.character(method_f),
      `log Z RMSE` = sprintf("%.3f", lz_rmse),
      `log Z Bias` = sprintf("%+.3f", lz_bias),
      `1-SWD` = fmt_pm_u(sw1_m, sw1_s, 2),
      `Mode TVD` = ifelse(is.na(tvd_m), "--", fmt_pm_u(tvd_m, tvd_s, 3)),
      `ESS (%)` = sprintf("%.1f", ess_pct),
      `Pareto k-hat` = ifelse(is.na(khat_m), "--", sprintf("%.2f", khat_m))
    )

  write_typst_table(
    tab5_df,
    file.path(tab_dir, "stress_suite.typ"),
    col_names = names(tab5_df),
    align = c("left", "left", "right", "right", "right", "right", "right", "right")
  )
  tighten_typst_table(file.path(tab_dir, "stress_suite.typ"), inset_x = "3.4pt", inset_y = "2.2pt")
  cat("Generated 4 figures in", fig_dir, "and 5 Typst tables in", tab_dir, "\n")
} else {
  cat("Generated 3 figures in", fig_dir, "and 4 Typst tables in", tab_dir, "\n")
}
