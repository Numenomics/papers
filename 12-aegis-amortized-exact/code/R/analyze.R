#!/usr/bin/env Rscript
# Statistical analysis, publication figures (SVG + PDF), and Typst tables for Paper 12:
# Aegis-ABI: Certified, Prior-Disentangled, Self-Healing Amortized Bayesian Inference.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(jsonlite)
  library(scales)
  library(gridExtra)
  library(grid)
})

# Prevent stray Rplots.pdf from grid/arrangeGrob
pdf(NULL)

if (file.exists("results/exp1_gauntlet.json")) {
  paper_root <- "."
  shared_r <- "../shared/R"
} else if (file.exists("../../results/exp1_gauntlet.json")) {
  paper_root <- "../.."
  shared_r <- "../../../shared/R"
} else {
  stop("Cannot locate results/exp1_gauntlet.json. Run GPU benchmarks and parse_gpu_results.py first.")
}

source(file.path(shared_r, "theme_numenomics.R"))
source(file.path(shared_r, "typst_tables.R"))

save_fig_safe <- function(plot_obj, path_no_ext, width = 6.6, height = 3.8) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot_obj, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot_obj, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

write_typst_table_compact <- function(df, out_path, col_names = names(df), align = NULL, inset_x = "4.5pt", inset_y = "3.2pt") {
  write_typst_table(df, out_path = out_path, col_names = col_names, align = align)
  txt <- readLines(out_path, warn = FALSE)
  txt <- sub("inset: \\(x: 6pt, y: 4.5pt\\)", sprintf("inset: (x: %s, y: %s)", inset_x, inset_y), txt)
  writeLines(txt, out_path)
  invisible(out_path)
}

# Load JSON & CSV artifacts
exp1 <- fromJSON(file.path(paper_root, "results/exp1_gauntlet.json"))
exp2 <- fromJSON(file.path(paper_root, "results/exp2_pcpfn.json"))

t1_df      <- read_csv(file.path(paper_root, "results/task1_id_inference.csv"), show_col_types = FALSE)
t2_df      <- read_csv(file.path(paper_root, "results/task2_prior_sensitivity.csv"), show_col_types = FALSE)
t3_df      <- read_csv(file.path(paper_root, "results/task3_local_sbc.csv"), show_col_types = FALSE)
t3_sbc_df  <- read_csv(file.path(paper_root, "results/task3_sbc_ecdf.csv"), show_col_types = FALSE)
t3_roc_df  <- read_csv(file.path(paper_root, "results/task3_roc_curves.csv"), show_col_types = FALSE)
t4_df      <- read_csv(file.path(paper_root, "results/task4_misspecification.csv"), show_col_types = FALSE)
t4_eta_df  <- read_csv(file.path(paper_root, "results/task4_eta_samples.csv"), show_col_types = FALSE)
t5_ood_df  <- read_csv(file.path(paper_root, "results/task5_model_comparison_ood.csv"), show_col_types = FALSE)
t5_roc_df  <- read_csv(file.path(paper_root, "results/task5_roc_curves.csv"), show_col_types = FALSE)
t5_hol_df  <- read_csv(file.path(paper_root, "results/task5_holonomy_dist.csv"), show_col_types = FALSE)
e2_df      <- read_csv(file.path(paper_root, "results/exp2_pcpfn_edits.csv"), show_col_types = FALSE)
e2_ood_df  <- read_csv(file.path(paper_root, "results/exp2_pcpfn_ood.csv"), show_col_types = FALSE)

fig_dir <- file.path(paper_root, "results/figures")
tab_dir <- file.path(paper_root, "results/tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)

# =============================================================================
# FIGURE 1: The Global SBC Illusion & Local y_obs Certification (3 Panels)
# =============================================================================

band95 <- exp1$task_3$sbc$band_95
p1a <- ggplot(t3_sbc_df, aes(x = u, y = ecdf_diff, color = dim)) +
  geom_ribbon(aes(ymin = -band95, ymax = band95), fill = "#dfe8f5", color = NA, alpha = 0.7) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#666666", linewidth = 0.4) +
  geom_line(linewidth = 0.85) +
  scale_color_manual(
    values = c("theta_1" = unname(numenomics_palette["primary"]), "theta_2" = unname(numenomics_palette["accent"])),
    labels = c("theta_1" = expression(theta[1]), "theta_2" = expression(theta[2])),
    name = NULL
  ) +
  coord_cartesian(ylim = c(-0.068, 0.068)) +
  labs(
    title = "(A) Global SBC (1,000 Trials)",
    subtitle = sprintf("Max KS = %.3f <= %.3f joint band", exp1$task_3$sbc$max_ecdf_diff, band95),
    x = "Randomized Rank u",
    y = "ECDF(u) - u"
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(legend.position = c(0.82, 0.86), legend.background = element_rect(fill = alpha("white", 0.7), color = NA))

# M6: Include BOTH Joint (k, ESS) AND -log(ESS/M) alone!
det_labels <- c(
  "joint_certificate" = sprintf("Joint (k, ESS) [AUC=%.3f]", exp1$task_3$detectors$joint_certificate$roc_auc),
  "neg_log_ess"       = sprintf("-log(ESS/M) alone [AUC=%.3f]", exp1$task_3$detectors$neg_log_ess$roc_auc),
  "summary_mmd"       = sprintf("Summary-MMD [AUC=%.3f]", exp1$task_3$detectors$summary_mmd$roc_auc),
  "psis_khat_only"    = sprintf("PSIS k-hat only [AUC=%.3f]", exp1$task_3$detectors$psis_khat_only$roc_auc),
  "global_sbc"        = "Global SBC [AUC=0.500]"
)
t3_roc_plot <- t3_roc_df %>%
  filter(detector %in% names(det_labels)) %>%
  mutate(det_lab = factor(det_labels[detector], levels = unname(det_labels)))

roc_colors <- setNames(
  c(unname(numenomics_palette["primary"]), unname(numenomics_palette["purple"]),
    unname(numenomics_palette["teal"]), unname(numenomics_palette["accent"]),
    unname(numenomics_palette["slate"])),
  unname(det_labels)
)

p1b <- ggplot(t3_roc_plot, aes(x = fpr, y = tpr, color = det_lab, linetype = det_lab)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dotted", color = "#999999", linewidth = 0.4) +
  geom_line(linewidth = 0.85) +
  scale_color_manual(values = roc_colors, name = NULL) +
  scale_linetype_manual(values = setNames(c("solid", "longdash", "dashed", "dotdash", "dotted"), unname(det_labels)), name = NULL) +
  labs(
    title = "(B) Local Failure Detection ROC",
    subtitle = sprintf("%d/50 local fails despite SBC pass", exp1$task_3$summary$pre_fail_count),
    x = "False Positive Rate",
    y = "True Positive Rate"
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(legend.position = "bottom", legend.text = element_text(size = 6.6)) +
  guides(color = guide_legend(ncol = 1), linetype = guide_legend(ncol = 1))

stratum_order <- c("bulk_50", "q90", "q98", "q995_tail", "high_leverage_id")
stratum_pretty <- c("bulk_50" = "Bulk\n~44%", "q90" = "q90", "q98" = "q98", "q995_tail" = "q99.5\nTail", "high_leverage_id" = "High\nLev.")

t3_strat <- t3_df %>%
  group_by(stratum) %>%
  summarise(Pre = mean(pre_sw1), Post = mean(post_sw1), .groups = "drop") %>%
  pivot_longer(cols = c(Pre, Post), names_to = "Stage", values_to = "SW1") %>%
  mutate(
    stratum_lab = factor(stratum_pretty[stratum], levels = unname(stratum_pretty)),
    Stage = factor(Stage, levels = c("Pre", "Post"), labels = c("Custom OT-CFM", "Aegis-ABI L2 Repaired"))
  )

p1c <- ggplot(t3_strat, aes(x = stratum_lab, y = SW1, fill = Stage)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64) +
  scale_fill_manual(
    values = c("Custom OT-CFM" = unname(numenomics_palette["accent"]), "Aegis-ABI L2 Repaired" = unname(numenomics_palette["primary"])),
    name = NULL
  ) +
  labs(
    title = "(C) Pre vs. Post Repair",
    subtitle = sprintf("Fails: %d -> %d total (%d silent)", exp1$task_3$summary$pre_fail_count,
                       exp1$task_3$summary$post_fail_count, exp1$task_3$summary$silent_fail_count),
    x = "Observation Stratum",
    y = "Mean Sliced W1 Error"
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(legend.position = "bottom", legend.text = element_text(size = 7.2)) +
  guides(fill = guide_legend(ncol = 1))

fig1 <- arrangeGrob(p1a, p1b, p1c, ncol = 3, widths = c(1.0, 1.12, 1.0))
save_fig_safe(fig1, file.path(fig_dir, "fig1_global_sbc_vs_local_cert"), width = 7.5, height = 3.75)

# =============================================================================
# FIGURE 2: 12-Prior Zero-Retrain Sensitivity & PSIS-LOO
# =============================================================================

prior_pretty <- c(
  "tight_normal"     = "Tight N",
  "shifted_conflict" = "Shifted",
  "student_t2"       = "Student-t2",
  "cauchy"           = "Cauchy",
  "skew_normal"      = "Skew-N",
  "truncated"        = "Truncated",
  "bimodal"          = "Bimodal",
  "laplace_sparse"   = "Laplace",
  "power_alpha_0p25" = "alpha=0.25",
  "power_alpha_0p50" = "alpha=0.50",
  "power_alpha_2p00" = "alpha=2.00",
  "power_alpha_4p00" = "alpha=4.00"
)

t2_prim <- t2_df %>%
  filter(!is_oos) %>%
  mutate(
    prior_lab = factor(prior_pretty[prior], levels = unname(prior_pretty)),
    setting_lab = ifelse(setting == "tractable_4d",
                         "Tractable 4D Logistic (Exact Lik., n=3)",
                         "Intractable 3D Latent (0 Lik. Calls, Ungated All-5)")
  )

t2_long <- t2_prim %>%
  select(setting_lab, prior_lab,
         `Custom OT-CFM Retrain` = bf_retrain_w1,
         `Naive Fixed-Prior` = naive_fixed_w1,
         `Aegis-ABI (0s Retrain)` = aegis_polished_w1) %>%
  pivot_longer(cols = -c(setting_lab, prior_lab), names_to = "Method", values_to = "W1") %>%
  mutate(Method = factor(Method, levels = c("Aegis-ABI (0s Retrain)", "Custom OT-CFM Retrain", "Naive Fixed-Prior")))

p2a <- ggplot(t2_long, aes(x = prior_lab, y = W1, color = Method, shape = Method, group = Method)) +
  geom_line(linewidth = 0.75, alpha = 0.85) +
  geom_point(size = 2.0) +
  facet_wrap(~ setting_lab, ncol = 1, scales = "free_y") +
  scale_color_manual(
    values = c(
      "Aegis-ABI (0s Retrain)" = unname(numenomics_palette["primary"]),
      "Custom OT-CFM Retrain"  = unname(numenomics_palette["teal"]),
      "Naive Fixed-Prior"      = unname(numenomics_palette["accent"])
    ),
    name = NULL
  ) +
  scale_shape_manual(values = c(16, 17, 15), name = NULL) +
  labs(
    title = "(A) 12 Prior Settings (11 Distinct Laws): 0.0s Retrain",
    subtitle = sprintf("Cached reuse: %.0fx (4D) / %.0fx (3D) | E2E: %.1fx / %.1fx | 3D: ungated diag.",
                       exp1$tasks_1_2$task2_summary$setting_2a$speedup_vs_retrain,
                       exp1$tasks_1_2$task2_summary$setting_2b$speedup_vs_retrain,
                       exp1$tasks_1_2$task2_summary$setting_2a$e2e_speedup_vs_retrain,
                       exp1$tasks_1_2$task2_summary$setting_2b$e2e_speedup_vs_retrain),
    x = NULL,
    y = "Mean Marginal W1 Error"
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(axis.text.x = element_text(angle = 35, hjust = 1, size = 7.3), legend.position = "bottom")

t2_loo <- t2_prim %>%
  mutate(loo_panel = ifelse(setting == "tractable_4d",
                            "4D Exact Likelihood PSIS-LOO",
                            "3D MDN Approx. PSIS-LOO (Ungated)"))

p2b <- ggplot(t2_loo, aes(x = gt_elpd_loo, y = aegis_elpd_loo, color = loo_panel, shape = loo_panel)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "#555555", linewidth = 0.5) +
  geom_point(size = 2.4, alpha = 0.9) +
  facet_wrap(~ loo_panel, ncol = 1, scales = "free") +
  scale_color_manual(
    values = c("4D Exact Likelihood PSIS-LOO" = unname(numenomics_palette["primary"]),
               "3D MDN Approx. PSIS-LOO (Ungated)" = unname(numenomics_palette["purple"])),
    guide = "none"
  ) +
  scale_shape_manual(values = c(16, 17), guide = "none") +
  labs(
    title = "(B) Zero-Retrain PSIS-LOO",
    subtitle = sprintf("r = %.3f (4D Exact) | r = %.3f (3D MDN ungated)",
                       exp1$tasks_1_2$task2_summary$setting_2a$loo_pearson_r,
                       exp1$tasks_1_2$task2_summary$setting_2b$loo_pearson_r),
    x = "Reference NUTS elpd_loo",
    y = "Aegis-ABI Zero-Retrain elpd_loo"
  ) +
  theme_numenomics(base_size = 8.4)

fig2 <- arrangeGrob(p2a, p2b, ncol = 2, widths = c(1.55, 1.0))
save_fig_safe(fig2, file.path(fig_dir, "fig2_prior_disentanglement_sweep"), width = 7.3, height = 4.25)

# =============================================================================
# FIGURE 3: Self-Healing Misspecification Calibration (5 Regimes, n=250)
# =============================================================================

reg_pretty <- c(
  "R0_well_spec"    = "R0: Well-\nSpec.",
  "R1_outliers"     = "R1: Gross\nOutliers",
  "R2_ar1_overdisp" = "R2: AR(1)\nOverdisp.",
  "R3_struct_bias"  = "R3: Struct.\nBias",
  "R4_cov_shift"    = "R4: Cov.\nShift"
)

t4_plot <- t4_df %>%
  filter(method_key %in% c("std_cfm", "arcsinh_l2_cfm", "aegis_l3", "oracle_gb")) %>%
  mutate(
    reg_lab = factor(reg_pretty[regime], levels = unname(reg_pretty)),
    method = factor(method, levels = c("Custom OT-CFM", "Arcsinh-L2 Summary CFM", "Aegis-ABI Layer 3", "Exact HMC Gen-Bayes")),
    cov_pct = marg_cov95 * 100,
    se_pct = as.numeric(marg_cov95_se) * 100
  )

t4_colors <- c(
  "Custom OT-CFM"          = unname(numenomics_palette["accent"]),
  "Arcsinh-L2 Summary CFM" = unname(numenomics_palette["gold"]),
  "Aegis-ABI Layer 3"      = unname(numenomics_palette["primary"]),
  "Exact HMC Gen-Bayes"    = unname(numenomics_palette["teal"])
)

p3a <- ggplot(t4_plot, aes(x = reg_lab, y = cov_pct, fill = method)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.70) +
  geom_errorbar(
    aes(ymin = pmax(0, cov_pct - se_pct), ymax = pmin(100, cov_pct + se_pct)),
    position = position_dodge(width = 0.78), width = 0.22, linewidth = 0.35, color = "#333333"
  ) +
  geom_hline(yintercept = 95, linetype = "dashed", color = "#222222", linewidth = 0.55) +
  scale_fill_manual(values = t4_colors, name = NULL) +
  coord_cartesian(ylim = c(0, 105)) +
  labs(
    title = "(A) Marginal 95% Coverage Across 5 Regimes",
    subtitle = "50 datasets/regime (n = 250; bars +/- 1 SE; dashed = 95%)",
    x = NULL,
    y = "Marginal 95% Coverage (%)"
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(legend.position = "bottom") +
  guides(fill = guide_legend(nrow = 2))

t4_eta_plot <- t4_eta_df %>%
  mutate(reg_lab = factor(reg_pretty[regime], levels = unname(reg_pretty)))

p3b <- ggplot(t4_eta_plot, aes(x = reg_lab, y = eta_star)) +
  geom_boxplot(fill = unname(numenomics_palette["light"]), color = unname(numenomics_palette["primary"]),
               outlier.size = 1.0, linewidth = 0.45, width = 0.55) +
  geom_hline(yintercept = 1.0, linetype = "dashed", color = "#555555", linewidth = 0.45) +
  scale_y_log10(breaks = c(0.02, 0.05, 0.1, 0.25, 0.5, 1.0), labels = c("0.02", "0.05", "0.10", "0.25", "0.50", "1.00")) +
  labs(
    title = "(B) Learned Single-Pass Temperature eta*(y)",
    subtitle = "Exch. gate keeps eta*=1 on 96% of R0 (4% FA); tempers R1-R4",
    x = NULL,
    y = "Temperature eta* (log scale)"
  ) +
  theme_numenomics(base_size = 8.4)

fig3 <- arrangeGrob(p3a, p3b, ncol = 2, widths = c(1.35, 1.0))
save_fig_safe(fig3, file.path(fig_dir, "fig3_self_healing_misspec"), width = 7.3, height = 3.7)

# =============================================================================
# FIGURE 4: Cycle-Consistent Pairwise Model Comparison (K=5 + M6 + Shift)
# =============================================================================

t5_det_map <- c(
  "aegis_hybrid_hol_mmd" = "Aegis Hybrid (H + MMD)",
  "aegis_holonomy"       = "Aegis Holonomy H(y)",
  "summary_mmd"          = "Summary-MMD",
  "evidential_vacuity"   = "Evidential Vacuity",
  "softmax_entropy"      = "Softmax Entropy"
)

t5_roc_plot <- t5_roc_df %>%
  filter(detector %in% names(t5_det_map)) %>%
  mutate(
    det_lab = factor(t5_det_map[detector], levels = unname(t5_det_map)),
    cond_lab = factor(condition_label, levels = c("Unmodeled M6", "Scale/Loc Shift"))
  )

t5_colors <- c(
  "Aegis Hybrid (H + MMD)" = unname(numenomics_palette["primary"]),
  "Aegis Holonomy H(y)"    = unname(numenomics_palette["teal"]),
  "Summary-MMD"            = unname(numenomics_palette["purple"]),
  "Evidential Vacuity"     = unname(numenomics_palette["gold"]),
  "Softmax Entropy"        = unname(numenomics_palette["accent"])
)

p4a <- ggplot(t5_roc_plot, aes(x = fpr, y = tpr, color = det_lab, linetype = det_lab)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dotted", color = "#888888", linewidth = 0.4) +
  geom_line(linewidth = 0.85) +
  facet_wrap(~ cond_lab, ncol = 2) +
  scale_color_manual(values = t5_colors, name = NULL) +
  scale_linetype_manual(values = c("solid", "longdash", "dashed", "dotdash", "dotted"), name = NULL) +
  labs(
    title = "(A) OOD Detection ROC Curves (K = 5 Model Graph)",
    subtitle = "Ref-fit Hybrid & Holonomy detect unmodeled M6 and shift",
    x = "False Positive Rate",
    y = "True Positive Rate"
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2))

thresh95_h <- exp1$task_5$holonomy_distributions$thresh_95
t5_hol_plot <- t5_hol_df %>%
  mutate(split = factor(split, levels = c("In-Distribution (M1-M5)", "Unmodeled (M6)", "Scale/Loc Shift")))

# m2 fix: align vertical threshold line with the exact +0.01 plotted axis shift!
p4b <- ggplot(t5_hol_plot, aes(x = holonomy + 1e-2, fill = split, color = split)) +
  geom_density(alpha = 0.38, linewidth = 0.7) +
  geom_vline(xintercept = thresh95_h + 1e-2, linetype = "dashed", color = "#222222", linewidth = 0.55) +
  scale_x_log10() +
  scale_fill_manual(
    values = c("In-Distribution (M1-M5)" = unname(numenomics_palette["primary"]),
               "Unmodeled (M6)" = unname(numenomics_palette["accent"]),
               "Scale/Loc Shift" = unname(numenomics_palette["magenta"])),
    name = NULL
  ) +
  scale_color_manual(
    values = c("In-Distribution (M1-M5)" = unname(numenomics_palette["primary"]),
               "Unmodeled (M6)" = unname(numenomics_palette["accent"]),
               "Scale/Loc Shift" = unname(numenomics_palette["magenta"])),
    name = NULL
  ) +
  labs(
    title = "(B) Cycle-Holonomy H(y) Separation",
    subtitle = sprintf("Empirical ID 95%% cutoff tau = %.2f (at H+0.01)", thresh95_h),
    x = "Cycle-Holonomy H(y) + 0.01 (log scale)",
    y = "Density"
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(legend.position = "bottom") +
  guides(fill = guide_legend(nrow = 2), color = guide_legend(nrow = 2))

fig4 <- arrangeGrob(p4a, p4b, ncol = 2, widths = c(1.45, 1.0))
save_fig_safe(fig4, file.path(fig_dir, "fig4_cycle_holonomy_model_comp"), width = 7.3, height = 3.7)

# =============================================================================
# FIGURE 5: Program-Conditioned Zero-Shot Generalization (Held-Out p=7)
# =============================================================================

edit_pretty <- c(
  "edit_a_prior_scale"    = "(a) Prior scale\n(Gauss p=4)",
  "edit_b_prior_studentt" = "(b) Prior t3\n(Gauss p=4)",
  "edit_c_lik_studentt"   = "(c) Lik t4+out.\n(p=4)",
  "edit_d_lik_logistic"   = "(d) Lik Logistic\n(Laplace p=4)",
  "edit_e_lik_poisson"    = "(e) Lik Poisson\n(p=4)",
  "edit_f_heldout_p7"     = "(f) Held-out p=7\n(Logistic)"
)

e2_long <- bind_rows(
  e2_df %>% transmute(edit_short = c("(a)", "(b)", "(c)", "(d)", "(e)", "(f)"), edit = edit_pretty[id], Method = "Aegis PC-PFN (Zero-Shot)", RMSE = aegis_mean_rmse, Latency_ms = warm_snis_ms),
  e2_df %>% transmute(edit_short = c("(a)", "(b)", "(c)", "(d)", "(e)", "(f)"), edit = edit_pretty[id], Method = "Custom OT-CFM Retrain",    RMSE = bf_mean_rmse,    Latency_ms = bf_retrain_ms),
  e2_df %>% transmute(edit_short = c("(a)", "(b)", "(c)", "(d)", "(e)", "(f)"), edit = edit_pretty[id], Method = "Laplace (f64 BFGS)",       RMSE = laplace_mean_rmse, Latency_ms = laplace_ms)
) %>%
  mutate(
    edit = factor(edit, levels = unname(edit_pretty)),
    Method = factor(Method, levels = c("Aegis PC-PFN (Zero-Shot)", "Laplace (f64 BFGS)", "Custom OT-CFM Retrain")),
    RMSE_plot = pmax(RMSE, 1e-4)
  )

e2_colors <- c(
  "Aegis PC-PFN (Zero-Shot)" = unname(numenomics_palette["primary"]),
  "Laplace (f64 BFGS)"       = unname(numenomics_palette["teal"]),
  "Custom OT-CFM Retrain"    = unname(numenomics_palette["accent"])
)

p5a <- ggplot(e2_long, aes(x = edit, y = RMSE, fill = Method)) +
  geom_col(position = position_dodge(width = 0.76), width = 0.68) +
  scale_fill_manual(values = e2_colors, name = NULL) +
  labs(
    title = "(A) Zero-Shot Accuracy (5 Datasets / Edit)",
    subtitle = "Held-out dimension p = 7 and 4 likelihood families",
    x = NULL,
    y = "Mean Posterior RMSE vs. Ref."
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(axis.text.x = element_text(size = 7.4), legend.position = "bottom")

p5b <- ggplot(e2_long, aes(x = Latency_ms, y = RMSE_plot, color = Method, shape = Method)) +
  geom_line(aes(group = edit), color = "#bbbbbb", linewidth = 0.45, linetype = "dashed") +
  geom_point(size = 2.6, alpha = 0.92) +
  geom_text(
    data = e2_long %>% filter(Method == "Aegis PC-PFN (Zero-Shot)"),
    aes(label = edit_short),
    nudge_x = -0.14, size = 2.4, color = "#333333", show.legend = FALSE
  ) +
  scale_x_log10(labels = label_number(scale_cut = cut_short_scale())) +
  scale_y_log10() +
  scale_color_manual(values = e2_colors, name = NULL) +
  scale_shape_manual(values = c(16, 17, 15), name = NULL) +
  labs(
    title = "(B) Within-Edit Latency vs. RMSE",
    subtitle = sprintf("Dashed links match edits; warm SNIS %.1f ms vs CFM %.0f ms",
                       exp2$summary$mean_warm_snis_ms, exp2$summary$mean_bf_retrain_ms),
    x = "Warm Edit-to-Posterior Latency (ms, log scale)",
    y = "Posterior Mean RMSE (log scale, floor 1e-4)"
  ) +
  theme_numenomics(base_size = 8.4) +
  theme(legend.position = "bottom")

fig5 <- arrangeGrob(p5a, p5b, ncol = 2, widths = c(1.3, 1.0))
save_fig_safe(fig5, file.path(fig_dir, "fig5_program_pfn_and_ablation"), width = 7.3, height = 3.7)

# =============================================================================
# TYPST TABLES (7 Publication Tables)
# =============================================================================

# --- Table 1: Master 5-Task Unified Gauntlet Scorecard ---
t1s <- exp1$tasks_1_2$task1_summary
t2as <- exp1$tasks_1_2$task2_summary$setting_2a
t2bs <- exp1$tasks_1_2$task2_summary$setting_2b
t3s <- exp1$task_3$summary
t4_miss <- t4_df %>% filter(regime != "R0_well_spec")
t4_std_cov <- mean(t4_miss$marg_cov95[t4_miss$method_key == "std_cfm"]) * 100
t4_std_jcov <- mean(t4_miss$joint_cov95[t4_miss$method_key == "std_cfm"]) * 100
t4_sh_cov <- mean(t4_miss$marg_cov95[t4_miss$method_key == "aegis_l3"]) * 100
t4_sh_jcov <- mean(t4_miss$joint_cov95[t4_miss$method_key == "aegis_l3"]) * 100
t4_o1_cov <- mean(t4_miss$marg_cov95[t4_miss$method_key == "oracle_eta1"]) * 100
t4_o1_jcov <- mean(t4_miss$joint_cov95[t4_miss$method_key == "oracle_eta1"]) * 100
t5a <- exp1$task_5$cond_a_id
t5b <- exp1$task_5$cond_b_m6
t5c <- exp1$task_5$cond_c_shift

tab1_df <- tibble(
  Task = c(
    "Task 1: ID Inference (n=40)",
    "Task 1: GPU Latency (2,048 dr.)",
    "Task 2A: 12 Settings (4D Tract.)",
    "Task 2B: 12 Settings (3D Sim.-Only)",
    "Task 2B: 60 Gate Decisions (3D)",
    "Task 3: Global SBC Illusion (n=50)",
    "Task 3: Local Detector ROC-AUC",
    "Task 4: Misspec. R1-R4 (n=200)",
    "Task 5: Model Comp. M6 OOD",
    "Task 5: Model Comp. Shift OOD"
  ),
  Metric = c(
    "Mean W1 vs. NUTS (wt / unwt)",
    "Median ms: E2E / cached",
    "Retrain / Reuse / E2E | W1",
    "Retrain / Reuse / E2E | Acc./Ung. W1",
    "Strict-gate refusals / 60 (k>0.7)",
    "Total (Silent) Fails / SW1 (E2E ms)",
    "ROC-AUC / Recall (20% FPR)",
    "Marg. / Joint 95% Cov.",
    "ROC-AUC / Unflag >95% (Primary)",
    "ROC-AUC / Unflag >95% (Primary)"
  ),
  Baseline_Comparator = c(
    sprintf("%.4f (OT-CFM)", t1s$bf_mean_w1),
    sprintf("%.2f / %.2f ms (OT-CFM)", t1s$bf_median_e2e_ms, t1s$bf_median_ms),
    sprintf("%.1fs / -- / -- | %.4f (OT-CFM)", t2as$bf_retrain_total_s, t2as$bf_retrain_mean_w1),
    sprintf("%.1fs / -- / -- | %.4f (OT-CFM)", t2bs$bf_retrain_total_s, t2bs$bf_retrain_mean_w1),
    sprintf("%d/60 (%d/12) (Naive Narrow-Flow)", t2bs$naive_n_refused, t2bs$naive_khat_gt_07),
    sprintf("%d/50 (%d) / %.4f (OT-CFM)", t3s$pre_fail_count, t3s$pre_fail_count, t3s$pre_mean_sw1),
    sprintf("%.3f / %.1f%% (MMD)", exp1$task_3$detectors$summary_mmd$roc_auc, exp1$task_3$detectors$summary_mmd$recall_at_fpr * 100),
    sprintf("%.1f%% / %.1f%% (OT-CFM)", t4_std_cov, t4_std_jcov),
    sprintf("%.3f / %.1f%% (Softmax)", t5b$softmax_entropy$roc_auc, t5b$softmax_entropy$unflagged_halluc_95 * 100),
    sprintf("%.3f / %.1f%% (Softmax)", t5c$softmax_entropy$roc_auc, t5c$softmax_entropy$unflagged_halluc_95 * 100)
  ),
  Reference_MCMC_Exact = c(
    "0.0000 (2,400 NUTS ref)",
    sprintf("%.1f ms (2,400 NUTS)", t1s$nuts_median_ms),
    "0.0s | 0.0000 (NUTS ref)",
    "Intractable (64-pt GH oracle)",
    "Oracle (64-pt GH NUTS)",
    sprintf("%d/50 (2,400 NUTS, %.0f ms)", t3s$nuts_fail_count, t3s$median_nuts_ms),
    "N/A",
    sprintf("%.1f%% / %.1f%% (HMC eta=1)", t4_o1_cov, t4_o1_jcov),
    sprintf("%.1f%% ID Acc. (Quad./IS Ref)", t5a$exact_acc * 100),
    "Ref. log Z (Quad./IS)"
  ),
  Aegis_ABI = c(
    sprintf("%.4f / %.4f (-%.1f%% unwt)", t1s$aegis_mean_w1, t1s$aegis_mean_w1_resampled, 100 * (1 - t1s$aegis_mean_w1_resampled / t1s$bf_mean_w1)),
    sprintf("%.2f / %.2f ms (%.0fx E2E)", t1s$aegis_median_e2e_ms, t1s$aegis_median_ms, t1s$nuts_median_ms / t1s$aegis_median_e2e_ms),
    sprintf("0.0s / %.2fs / %.2fs | %.4f", t2as$aegis_sweep_s, t2as$aegis_e2e_s, t2as$aegis_polished_mean_w1),
    sprintf("0.0s / %.2fs / %.2fs | %.4f / %.4f", t2bs$aegis_sweep_s, t2bs$aegis_e2e_s, t2bs$aegis_accepted_mean_w1, t2bs$aegis_ungated_mean_w1),
    sprintf("%d/60 (%.1f%%; %d/12 k>0.7)", t2bs$n_refused, t2bs$refusal_rate_pct, t2bs$aegis_khat_gt_07),
    sprintf("%d/50 (%d) / %.4f (%.1f ms)", t3s$post_fail_count, t3s$silent_fail_count, t3s$post_mean_sw1, t3s$median_aegis_e2e_ms),
    sprintf("%.3f / %.1f%% (Joint)", exp1$task_3$detectors$joint_certificate$roc_auc, exp1$task_3$detectors$joint_certificate$recall_at_fpr * 100),
    sprintf("%.1f%% / %.1f%%", t4_sh_cov, t4_sh_jcov),
    sprintf("%.3f / %.1f%% (Hybrid)", t5b$aegis_hybrid_hol_mmd$roc_auc, t5b$aegis_hybrid_hol_mmd$unflagged_halluc_95 * 100),
    sprintf("%.3f / %.1f%% (Hybrid)", t5c$aegis_hybrid_hol_mmd$roc_auc, t5c$aegis_hybrid_hol_mmd$unflagged_halluc_95 * 100)
  )
)
write_typst_table_compact(
  tab1_df, file.path(tab_dir, "tab1_unified_gauntlet.typ"),
  col_names = c("Gauntlet Task", "Metric", "Baseline Comparator", "Reference (NUTS/Exact)", "Aegis-ABI (Ours)"),
  align = c("left", "left", "center", "center", "center"),
  inset_x = "3.4pt", inset_y = "2.8pt"
)

# --- Table 2: 12-Setting (11-Prior) Zero-Retrain Sensitivity & PSIS-LOO ---
t2a_sub <- t2_df %>% filter(setting == "tractable_4d")
t2b_sub <- t2_df %>% filter(setting == "intractable_3d")

tab2_df <- tibble(
  Prior = c(unname(prior_pretty[t2a_sub$prior[1:12]]), "Overlap Stress N(+9, 0.5)"),
  `4D CFM-Ret` = ifelse(is.na(t2a_sub$bf_retrain_w1), "--", sprintf("%.3f", t2a_sub$bf_retrain_w1)),
  `4D Naive`   = sprintf("%.3f", t2a_sub$naive_fixed_w1),
  `4D Aegis`   = sprintf("%.3f (k=%.2f)", t2a_sub$aegis_polished_w1, t2a_sub$aegis_khat),
  `3D CFM-Ret` = ifelse(is.na(t2b_sub$bf_retrain_w1), "--", sprintf("%.3f", t2b_sub$bf_retrain_w1)),
  `3D Naive`   = sprintf("%.3f (k=%.2f)", t2b_sub$naive_fixed_w1, t2b_sub$naive_khat),
  `3D Aegis Ungated (Acc, ESS)` = sprintf("%.3f (%d/%d, %.0f%%)", t2b_sub$aegis_psis_w1, t2b_sub$n_accepted, t2b_sub$n_datasets, t2b_sub$aegis_ess_pct),
  `3D MDN LOO Err (Ung.)` = ifelse(is.na(t2b_sub$gt_elpd_loo), "Refused", sprintf("%.2f", abs(t2b_sub$gt_elpd_loo - t2b_sub$aegis_elpd_loo)))
)
write_typst_table_compact(
  tab2_df, file.path(tab_dir, "tab2_prior_sensitivity.typ"),
  align = c("left", rep("right", 7)),
  inset_x = "3.4pt", inset_y = "2.6pt"
)

# --- Table 3: Global SBC Illusion & Stratified Local Certification ---
t3_strat_tab <- t3_df %>%
  mutate(stratum = factor(stratum, levels = stratum_order)) %>%
  group_by(stratum) %>%
  summarise(
    Esc_Pct  = sprintf("%.0f%%", 100 * mean(escalate)),
    Med_K    = sprintf("%.2f", median(k_hat)),
    Med_ESS  = sprintf("%.0f", median(ess)),
    SW1_Pre_Post = sprintf("%.3f -> %.3f", mean(pre_sw1), mean(post_sw1)),
    TVD_Pre_Post = sprintf("%.3f -> %.3f", mean(pre_tvd), mean(post_tvd)),
    Cov_Pre_Post = sprintf("%.1f%% -> %.1f%%", 100 * mean(pre_cov95), 100 * mean(post_cov95)),
    Fails_All = sprintf("%d -> %d (%d)", sum(pre_fail), sum(post_fail), sum(silent_fail)),
    .groups = "drop"
  ) %>%
  mutate(Stratum = c("Bulk ~44% (n=10)", "q90 (n=10)", "q98 (n=10)", "q99.5 Tail (n=10)", "High Lev. (n=10)")) %>%
  select(Stratum, Esc_Pct, Med_K, Med_ESS, SW1_Pre_Post, TVD_Pre_Post, Cov_Pre_Post, Fails_All)

write_typst_table_compact(
  t3_strat_tab, file.path(tab_dir, "tab3_local_sbc_illusion.typ"),
  col_names = c("Stratum", "Esc.%", "Med. k", "Med. ESS", "SW1 (Pre->Post)", "2D TVD (Pre->Post)", "Cov95 (Pre->Post)", "Fails Pre->Post (Silent)"),
  align = c("left", rep("right", 7)),
  inset_x = "3.4pt", inset_y = "2.9pt"
)

# --- Table 4: 5-Regime Self-Healing Misspecification Gauntlet ---
reg_labels_clean <- c(
  "R0_well_spec"    = "R0: Well-Spec. (n=50)",
  "R1_outliers"     = "R1: Gross Outliers (n=50)",
  "R2_ar1_overdisp" = "R2: AR(1) Overdisp. (n=50)",
  "R3_struct_bias"  = "R3: Struct. Bias (n=50)",
  "R4_cov_shift"    = "R4: Cov. Shift (n=50)"
)

tab4_rows <- lapply(names(reg_labels_clean), function(rk) {
  sub <- t4_df %>% filter(regime == rk)
  get_m <- function(k) sub %>% filter(method_key == k)
  s <- get_m("std_cfm"); r <- get_m("arcsinh_l2_cfm"); a <- get_m("aegis_l3"); o <- get_m("oracle_gb")
  tibble(
    Regime = reg_labels_clean[rk],
    `MMD Flag` = sprintf("%.0f%%", s$bf_mmd_flagged_pct),
    `Custom CFM (M/J)` = sprintf("%.1f%% / %.1f%%", s$marg_cov95 * 100, s$joint_cov95 * 100),
    `Arcsinh-L2 (M/J)` = sprintf("%.1f%% / %.1f%%", r$marg_cov95 * 100, r$joint_cov95 * 100),
    `Aegis L3 (M/J)` = sprintf("%.1f%% / %.1f%%", a$marg_cov95 * 100, a$joint_cov95 * 100),
    `Oracle GB (M/J)` = sprintf("%.1f%% / %.1f%%", o$marg_cov95 * 100, o$joint_cov95 * 100),
    `RMSE (CFM->L3)` = sprintf("%.3f -> %.3f", s$rmse, a$rmse),
    `Med. eta (Temp.%)` = sprintf("%.3f (%.0f%%)", a$eta_median, a$aegis_tempered_pct)
  )
})
tab4_df <- bind_rows(tab4_rows)
write_typst_table_compact(
  tab4_df, file.path(tab_dir, "tab4_misspecification.typ"),
  align = c("left", rep("right", 7)),
  inset_x = "3.3pt", inset_y = "2.9pt"
)

# --- Table 5: Cycle-Consistent Model Comparison (K=5) ---
det_tab5 <- c("softmax_entropy", "evidential_vacuity", "summary_mmd", "pairwise_raw_no_reg", "aegis_holonomy", "aegis_rel_holonomy", "aegis_hybrid_hol_mmd")
det_tab5_names <- c(
  "softmax_entropy"      = "Softmax Classifier (Entropy)",
  "evidential_vacuity"   = "Evidential Dirichlet (Vacuity)",
  "summary_mmd"          = "Summary-MMD (Emb.)",
  "pairwise_raw_no_reg"  = "Pairwise Raw (No Cycle Reg.)",
  "aegis_holonomy"       = "Aegis L4 Holonomy H(y)",
  "aegis_rel_holonomy"   = "Aegis L4 Rel. Holonomy H_rel",
  "aegis_hybrid_hol_mmd" = "Aegis L4 Hybrid (Primary)"
)

tab5_df <- bind_rows(lapply(det_tab5, function(dk) {
  rb <- t5_ood_df %>% filter(condition == "cond_b_m6", detector == dk)
  rc <- t5_ood_df %>% filter(condition == "cond_c_shift", detector == dk)
  tibble(
    Method = det_tab5_names[dk],
    `ID FPR` = sprintf("%.0f%%", as.numeric(rb$achieved_id_fpr) * 100),
    `M6 AUC` = sprintf("%.3f", rb$roc_auc),
    `M6 Flag / TPR (5%)` = sprintf("%.0f%% / %.0f%%", rb$flag_rate * 100, rb$tpr_at_5fpr * 100),
    `M6 Raw->Unfl >95%` = sprintf("%.0f%% -> %.0f%%", rb$raw_halluc_95 * 100, rb$unflagged_halluc_95 * 100),
    `Shift AUC` = sprintf("%.3f", rc$roc_auc),
    `Shift Flag / TPR (5%)` = sprintf("%.0f%% / %.0f%%", rc$flag_rate * 100, rc$tpr_at_5fpr * 100),
    `Shift Raw->Unfl >95% (Wr.)` = sprintf("%.0f%%->%.0f%% (%.0f%%)", rc$raw_halluc_95 * 100, rc$unflagged_halluc_95 * 100, as.numeric(rc$unflagged_conf_wrong_95) * 100)
  )
}))
write_typst_table_compact(
  tab5_df, file.path(tab_dir, "tab5_model_comparison.typ"),
  align = c("left", rep("right", 7)),
  inset_x = "3.0pt", inset_y = "2.9pt"
)

# --- Table 6: Experiment 2 Program-Conditioned Zero-Shot Generalization ---
tab6_df <- e2_df %>%
  transmute(
    Edit = c(
      "(a) Prior scale (Gauss, p=4)",
      "(b) Prior swap (t3, Gauss, p=4)",
      "(c) Lik swap (t4 + out., p=4)",
      "(d) Lik swap (Logistic, Lap., p=4)",
      "(e) Lik swap (Poisson, p=4)",
      "(f) Held-out dim p=7 (Logistic)"
    ),
    `Aegis ms (Warm)` = sprintf("%.1f (%d/5 T2)", warm_snis_ms, escalated_count),
    `CFM-Ret ms` = sprintf("%.0f", bf_retrain_ms),
    `NUTS ms` = sprintf("%.0f", nuts_ms),
    `Aegis RMSE` = sprintf("%.4f", aegis_mean_rmse),
    `Lap. RMSE` = sprintf("%.4f", laplace_mean_rmse),
    `CFM RMSE` = sprintf("%.4f", bf_mean_rmse),
    `|d logZ| Aegis / Lap.` = sprintf("%.4f / %.4f", logz_err, laplace_logz_err)
  )
write_typst_table_compact(
  tab6_df, file.path(tab_dir, "tab6_pcpfn_generalization.typ"),
  align = c("left", rep("right", 7)),
  inset_x = "3.1pt", inset_y = "2.9pt"
)

# --- Table 7: Honest Task-by-Component Evidence Matrix (Major 6: exact procedure labels & 3-row Task 5 decomposition!) ---
tab7_df <- tibble(
  Component_Configuration = c(
    "Baseline: Custom OT-CFM / Softmax",
    "Layer 1 Raw: Fitted Broad-Ref. RealNVP",
    "Broad-Ref. RealNVP + Exact-Lik. PSIS",
    "Broad-Ref. RealNVP + Exact-Lik. PSIS + Tier-2 HMC",
    "OT-CFM + Layer 2 (Disc.-Jac. + SMC)",
    "Layer 3: Coarsened CFM + Exch. HAC",
    "Layer 4: Unreg. Pairwise Holonomy",
    "Layer 4: Cycle-Reg. Pairwise Holonomy",
    "Layer 4: Cycle-Reg. Hybrid (H + MMD)"
  ),
  `T1 ID W1 (n=40)` = c(
    sprintf("%.4f", t1s$bf_mean_w1),
    sprintf("%.4f (raw q0)", t1s$l1_only_mean_w1),
    "--",
    sprintf("%.4f / %.4f", t1s$aegis_mean_w1, t1s$aegis_mean_w1_resampled),
    "--",
    "--",
    "--",
    "--",
    "--"
  ),
  `T2A 12-Setting W1` = c(
    sprintf("%.4f (unret)", t2as$bf_unretrained_mean_w1),
    "--",
    sprintf("%.4f (PSIS)", t2as$aegis_psis_mean_w1),
    sprintf("%.4f (L2 pol)", t2as$aegis_polished_mean_w1),
    "--",
    "--",
    "--",
    "--",
    "--"
  ),
  `T3 Fails Total (Silent)` = c(
    sprintf("%d/50 (%d)", t3s$pre_fail_count, t3s$pre_fail_count),
    "--",
    "--",
    "--",
    sprintf("%d/50 (%d)", t3s$post_fail_count, t3s$silent_fail_count),
    "--",
    "--",
    "--",
    "--"
  ),
  `T4 R1-R4 Cov95 (M/J)` = c(
    sprintf("%.1f%% / %.1f%%", t4_std_cov, t4_std_jcov),
    "--",
    "--",
    "--",
    "--",
    sprintf("%.1f%% / %.1f%%", t4_sh_cov, t4_sh_jcov),
    "--",
    "--",
    "--"
  ),
  `T5 M6 / Shift AUC` = c(
    sprintf("%.3f / %.3f", t5b$softmax_entropy$roc_auc, t5c$softmax_entropy$roc_auc),
    "--",
    "--",
    "--",
    "--",
    "--",
    sprintf("%.3f / %.3f", t5b$pairwise_raw_no_reg$roc_auc, t5c$pairwise_raw_no_reg$roc_auc),
    sprintf("%.3f / %.3f", t5b$aegis_holonomy$roc_auc, t5c$aegis_holonomy$roc_auc),
    sprintf("%.3f / %.3f", t5b$aegis_hybrid_hol_mmd$roc_auc, t5c$aegis_hybrid_hol_mmd$roc_auc)
  )
)
write_typst_table_compact(
  tab7_df, file.path(tab_dir, "tab7_ablation.typ"),
  col_names = c("Evaluated Procedure", "T1 ID W1 (wt/unwt)", "T2A 12-Set. W1", "T3 Fails (Silent)", "T4 R1-R4 (M/J)", "T5 M6 / Shift AUC"),
  align = c("left", rep("right", 5)),
  inset_x = "3.2pt", inset_y = "2.8pt"
)

# =============================================================================
# FIGURE 6 & TABLE 8: BayesFlow 2.x Standard sbibm Direct Comparison Suite
# =============================================================================

sbibm_sum_path  <- file.path(paper_root, "results/sbibm_bayesflow_eval.csv")
sbibm_obs_path  <- file.path(paper_root, "results/sbibm_bayesflow_per_obs.csv")
sbibm_ecdf_path <- file.path(paper_root, "results/sbibm_bayesflow_ecdf.csv")

if (file.exists(sbibm_sum_path) && file.exists(sbibm_obs_path) && file.exists(sbibm_ecdf_path)) {
  sbibm_sum  <- read_csv(sbibm_sum_path, show_col_types = FALSE)
  sbibm_obs  <- read_csv(sbibm_obs_path, show_col_types = FALSE)
  sbibm_ecdf <- read_csv(sbibm_ecdf_path, show_col_types = FALSE)

  task_labels <- c(
    "two_moons"       = "two_moons\n(d=2)",
    "slcp"            = "slcp\n(d=5)",
    "gaussian_linear" = "gaussian_lin\n(d=10)",
    "bernoulli_glm"   = "bernoulli_glm\n(d=10)"
  )
  method_levels <- c("BF-CouplingFlow", "BF-OT-CFM", "Aegis-ABI")
  method_colors <- c(
    "BF-CouplingFlow" = unname(numenomics_palette["accent"]),
    "BF-OT-CFM"       = unname(numenomics_palette["slate"]),
    "Aegis-ABI"       = unname(numenomics_palette["primary"])
  )

  # Panel (A): C2ST across 4 canonical sbibm tasks (mean +/- SD + per-obs points)
  sbibm_sum_p <- sbibm_sum %>%
    mutate(
      task_lab = factor(task_labels[task], levels = unname(task_labels)),
      method_f = factor(method, levels = method_levels)
    )
  sbibm_obs_p <- sbibm_obs %>%
    mutate(
      task_lab = factor(task_labels[task], levels = unname(task_labels)),
      method_f = factor(method, levels = method_levels)
    )

  p6a <- ggplot(sbibm_sum_p, aes(x = task_lab, y = c2st_mean, fill = method_f, color = method_f)) +
    geom_hline(yintercept = 0.50, linetype = "dashed", color = "#333333", linewidth = 0.45) +
    geom_col(position = position_dodge(width = 0.72), width = 0.64, alpha = 0.82, color = NA) +
    geom_errorbar(
      aes(ymin = pmax(0.48, c2st_mean - c2st_sd), ymax = pmin(1.0, c2st_mean + c2st_sd)),
      position = position_dodge(width = 0.72), width = 0.22, linewidth = 0.45, color = "#222222"
    ) +
    geom_point(
      data = sbibm_obs_p,
      aes(x = task_lab, y = c2st, group = method_f),
      position = position_jitterdodge(jitter.width = 0.08, dodge.width = 0.72),
      size = 0.75, alpha = 0.42, color = "#1a1a1a", inherit.aes = FALSE
    ) +
    scale_fill_manual(values = method_colors, name = NULL) +
    scale_color_manual(values = method_colors, guide = "none") +
    coord_cartesian(ylim = c(0.46, 0.96)) +
    labs(
      title = "(A) C2ST on Canonical sbibm (15 Obs)",
      subtitle = "Ideal = 0.50 (dashed); matched N_sim = 10,000",
      x = NULL,
      y = "5-Fold MLP C2ST Accuracy"
    ) +
    theme_numenomics(base_size = 8.0) +
    theme(
      legend.position = "top",
      legend.margin = margin(0, 0, -4, 0),
      axis.text.x = element_text(size = 7.0)
    )

  # Panel (B): SBC Rank ECDF-diff with Sailynoja et al. (2022) simultaneous 95% bands
  # Plot worst-case marginal coordinate per (task, method) on the two challenging tasks: slcp & bernoulli_glm
  ecdf_hard <- sbibm_ecdf %>%
    filter(task %in% c("slcp", "bernoulli_glm")) %>%
    group_by(task, method, dim_idx) %>%
    mutate(max_abs = max(abs(ecdf_diff))) %>%
    ungroup() %>%
    group_by(task, method) %>%
    filter(dim_idx == dim_idx[which.max(max_abs)][1]) %>%
    ungroup() %>%
    mutate(
      task_lab = factor(
        ifelse(task == "slcp", "slcp (d=5, 4-mode)", "bernoulli_glm (d=10)"),
        levels = c("slcp (d=5, 4-mode)", "bernoulli_glm (d=10)")
      ),
      method_f = factor(method, levels = method_levels)
    )

  p6b <- ggplot(ecdf_hard, aes(x = u, y = ecdf_diff, color = method_f)) +
    geom_ribbon(aes(ymin = band_lo, ymax = band_hi), fill = "#dfe8f5", color = NA, alpha = 0.75) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "#666666", linewidth = 0.35) +
    geom_line(linewidth = 0.85) +
    facet_wrap(~ task_lab, ncol = 1) +
    scale_color_manual(values = method_colors, name = NULL) +
    coord_cartesian(ylim = c(-0.25, 0.25)) +
    labs(
      title = "(B) SBC Rank ECDF-Diff (Worst Coord.)",
      subtitle = "Shaded: within-coord 95% MC ECDF band",
      x = "Normalized Rank u (N = 200 SBC Trials)",
      y = "ECDF(u) - u"
    ) +
    theme_numenomics(base_size = 8.0) +
    theme(
      legend.position = "none",
      strip.text = element_text(size = 7.4, face = "bold")
    )

  # Panel (C): BayesFlow Posterior Contraction vs. Posterior |z|-score
  p6c <- ggplot(sbibm_sum_p, aes(x = contraction, y = z_score_mean, color = method_f, shape = task_lab)) +
    geom_hline(yintercept = sqrt(2 / pi), linetype = "dashed", color = "#333333", linewidth = 0.45) +
    annotate("text", x = 0.20, y = sqrt(2 / pi) + 0.025, label = "Gaussian E|Z| = 0.798", size = 2.4, color = "#333333", hjust = 0) +
    geom_point(size = 2.9, alpha = 0.92) +
    scale_color_manual(values = method_colors, guide = "none") +
    scale_shape_manual(
      values = c(16, 17, 15, 18),
      labels = c("two_moons", "slcp", "gaussian_lin", "bernoulli_glm"),
      name = "Task"
    ) +
    coord_cartesian(xlim = c(0.12, 0.95), ylim = c(0.66, 1.02)) +
    labs(
      title = "(C) Contraction vs. |z|-Score",
      subtitle = "Mean over 200 calibration datasets",
      x = "Posterior Contraction (1 - Var_post / Var_prior)",
      y = "Mean Posterior |z|-Score"
    ) +
    theme_numenomics(base_size = 8.0) +
    theme(
      legend.position = c(0.28, 0.22),
      legend.background = element_rect(fill = alpha("white", 0.8), color = NA),
      legend.key.height = unit(0.32, "cm"),
      legend.text = element_text(size = 6.8),
      legend.title = element_text(size = 7.0, face = "bold")
    )

  fig_sbibm <- gridExtra::arrangeGrob(p6a, p6b, p6c, ncol = 3, widths = c(1.18, 0.98, 0.98))
  save_fig_safe(fig_sbibm, file.path(fig_dir, "fig_sbibm_bayesflow"), width = 10.6, height = 3.7)

  # Typst Table: tab_sbibm_bayesflow.typ
  task_pretty <- c(
    "two_moons"       = "two_moons (d=2)",
    "slcp"            = "slcp (d=5)",
    "gaussian_linear" = "gaussian_lin (d=10)",
    "bernoulli_glm"   = "bernoulli_glm (d=10)"
  )
  tab_sbibm_df <- sbibm_sum %>%
    mutate(
      Task = task_pretty[task],
      Method = method,
      `C2ST` = sprintf("%.3f +- %.3f", c2st_mean, c2st_sd),
      `MMD` = sprintf("%.4f", mmd_mean),
      `NRMSE` = sprintf("%.3f", nrmse),
      `Contr.` = sprintf("%.3f", contraction),
      `|z|` = sprintf("%.3f", z_score_mean),
      `SBC KS (Bonf.)` = sprintf("%.3f (%s)", sbc_max_ecdf_diff, ifelse(sbc_simultaneous_pass == 1, "Pass", "Fail")),
      `L2 k-hat / Esc` = ifelse(
        method == "Aegis-ABI",
        sprintf("%.2f / %.0f%%", psis_khat_mean, 100 * escalation_rate_obs),
        "--"
      )
    ) %>%
    select(Task, Method, `C2ST`, `MMD`, `NRMSE`, `Contr.`, `|z|`, `SBC KS (Bonf.)`, `L2 k-hat / Esc`)

  write_typst_table_compact(
    tab_sbibm_df, file.path(tab_dir, "tab_sbibm_bayesflow.typ"),
    align = c("left", "left", rep("right", 7)),
    inset_x = "3.0pt", inset_y = "2.7pt"
  )
  cat("[analyze.R] Successfully generated 6 SVG/PDF figures (including fig_sbibm_bayesflow) and 8 Typst tables (including tab_sbibm_bayesflow).\n")
} else {
  cat("[analyze.R] Successfully generated 5 SVG/PDF figures and 7 Typst tables.\n")
}
