# Figures for paper 22. Run from the paper directory after the Python scripts:
#   uv run -q --with mpmath python code/python/selection.py
#   uv run -q --with numpy --with scipy python code/python/transition.py
#   uv run -q --with numpy --with scipy python code/python/logistic_example.py
#   Rscript code/R/make_figures.R
# Every number plotted here is read from a CSV file in results/.
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script), "../../../shared/R/scholz_theme.R"))
suppressPackageStartupMessages(library(scales))

base <- theme_scholz() +
  theme(panel.grid.minor = element_blank(), legend.key.width = grid::unit(2, "lines"))
ref_colour <- "#525252"

# Shared colorblind-safe method colors across Figures 1 and 3 (Paul Tol Muted).
col_proj  <- SCHOLZ_TOL_MUTED[1]  # #4477AA blue
col_pvar  <- SCHOLZ_TOL_MUTED[8]  # #44AA99 teal
col_prio  <- SCHOLZ_TOL_MUTED[2]  # #CC6677 rose
col_varo  <- SCHOLZ_TOL_MUTED[6]  # #AA4499 purple
col_prod  <- SCHOLZ_TOL_MUTED[9]  # #882255 wine

# ---------------------------------------------------------------- Figure 1
# Exact joint total variation of one-spare selectors on the two-cell experiment.
sel <- read.csv("results/selection_exact.csv")
sel <- subset(sel, tv > 1e-15)
order1 <- c("Projected deletion", "Power-adjusted VAROPT", "Priority", "VAROPT",
            "Product-weight resampling", "Informed optimum", "Bound (m+1)(m+2)D/2")
sel <- subset(sel, series %in% order1)
sel$series <- factor(sel$series, levels = order1)
sel$panel <- factor(sprintf("m = %d", sel$m), levels = sprintf("m = %d", sort(unique(sel$m))))
cols1 <- c(col_proj, col_pvar, col_prio, col_varo, col_prod, "#000000", ref_colour)
lt1 <- c("solid", "longdash", "dashed", "dotdash", "twodash", "solid", "dotted")
pts1 <- subset(sel, abs(log10(d) - round(log10(d))) < 1e-9 & series != "Bound (m+1)(m+2)D/2")
fig1 <- ggplot(sel, aes(D, tv, colour = series, linetype = series)) +
  geom_line(linewidth = .58) +
  geom_point(data = pts1, aes(shape = series), size = 1.6) +
  scale_colour_manual(NULL, values = cols1) +
  scale_linetype_manual(NULL, values = lt1) +
  scale_shape_manual(NULL, values = c(16, 17, 15, 18, 1, 8, NA), drop = FALSE) +
  scale_x_log10(labels = label_log(), breaks = 10^seq(-14, -2, by = 3)) +
  scale_y_log10(labels = label_log(), breaks = 10^seq(-12, 0, by = 3)) +
  facet_wrap(~panel, nrow = 1) +
  guides(colour = guide_legend(nrow = 3), linetype = guide_legend(nrow = 3),
         shape = guide_legend(nrow = 3)) +
  labs(x = "KL(Q || P)", y = "Joint total variation") + base
save_scholz_pdf(fig1, "results/fig_selection_exact.pdf", height = 3.6)

# ---------------------------------------------------------------- Figure 2
# Sharp transition F(r, s) and the Lebedev-free bound U(r, s), scaled by s.
tr <- read.csv("results/transition.csv")
tr$series <- factor(tr$series, levels = c("F (sharp)", "U (direct)", "s/(2r)", "1/sqrt(e)"),
                    labels = c("F(r, s), sharp", "U(r, s), without Lebedev",
                               "s/(2r)", "1/sqrt(e)"))
asym <- subset(tr, series %in% c("s/(2r)", "1/sqrt(e)"))
asym <- subset(asym, (series == "s/(2r)" & ratio >= 1) | (series == "1/sqrt(e)" & ratio <= 1))
fig2 <- ggplot(subset(tr, series %in% levels(tr$series)[1:2]), aes(ratio, value)) +
  geom_line(data = asym, aes(group = series), colour = ref_colour, linetype = "dotted", linewidth = .5) +
  geom_line(aes(colour = series, linetype = series), linewidth = .62) +
  scale_colour_manual(NULL, values = c(col_proj, col_prio)) +
  scale_linetype_manual(NULL, values = c("solid", "dashed")) +
  scale_x_log10(labels = label_number(drop0trailing = TRUE), breaks = 10^(-2:2)) +
  scale_y_log10(labels = label_number(drop0trailing = TRUE), breaks = c(.005, .01, .05, .1, .5)) +
  annotate("text", x = 30, y = .03, label = "s / (2*r)", parse = TRUE, size = 3, colour = ref_colour) +
  annotate("text", x = .04, y = .45, label = "1 / sqrt(e)", parse = TRUE, size = 3, colour = ref_colour) +
  labs(x = "Spare fraction over root budget, r / s", y = "Worst-case risk / s") + base
save_scholz_pdf(fig2, "results/fig_transition.pdf", width = 5.2, height = 3.2)

# ---------------------------------------------------------------- Figure 3
# Bayesian logistic regression with Laplace proposal Q across sample sizes N.
lg <- read.csv("results/logistic_laplace.csv")
order3 <- c("Raw Laplace (k = 0)", "Projected deletion", "Power-adjusted VAROPT",
            "Priority", "VAROPT", "Theorem 1 bound")
lg <- subset(lg, series %in% order3)
lg$series <- factor(lg$series, levels = order3)
lg$panel <- factor(
  ifelse(lg$k == 1, "k = 1 spare (whole-batch joint TV)", "k = 4 spares (pre-shuffle grouped TV)"),
  levels = c("k = 1 spare (whole-batch joint TV)", "k = 4 spares (pre-shuffle grouped TV)")
)
cols3 <- c("#000000", col_proj, col_pvar, col_prio, col_varo, ref_colour)
lt3   <- c("solid", "solid", "longdash", "dashed", "dotdash", "dotted")
sh3   <- c(8, 16, 17, 15, 18, NA)
pts3  <- subset(lg, series != "Theorem 1 bound")
err3  <- subset(lg, se > 0)
vac_label <- data.frame(
  N = 5000, tv = 1.18,
  panel = factor("k = 1 spare (whole-batch joint TV)", levels = levels(lg$panel))
)
fig3 <- ggplot(lg, aes(N, tv, colour = series, linetype = series)) +
  geom_hline(yintercept = 1, colour = "#8C8C8C", linetype = "dashed", linewidth = .4) +
  geom_text(data = vac_label, aes(x = N, y = tv), inherit.aes = FALSE,
            label = "TV = 1 (vacuous)", hjust = 1, size = 2.7, colour = "#525252") +
  geom_line(linewidth = .58) +
  geom_errorbar(data = err3,
                aes(ymin = pmax(tv - 1.96 * se, 1e-5), ymax = tv + 1.96 * se),
                width = .07, linewidth = .32, linetype = "solid", show.legend = FALSE) +
  geom_point(data = pts3, aes(shape = series), size = 1.7) +
  scale_colour_manual(NULL, values = cols3) +
  scale_linetype_manual(NULL, values = lt3) +
  scale_shape_manual(NULL, values = sh3, drop = FALSE) +
  scale_x_log10(breaks = c(50, 200, 1000, 5000),
                labels = c("50", "200", "1,000", "5,000")) +
  scale_y_log10(breaks = c(0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1),
                labels = c("0.001", "0.003", "0.01", "0.03", "0.1", "0.3", "1")) +
  coord_cartesian(ylim = c(0.0015, 1.45)) +
  facet_wrap(~panel, nrow = 1) +
  guides(colour = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2),
         shape = guide_legend(nrow = 2)) +
  labs(x = "Sample size N", y = "Joint total variation (m = 16)") + base
save_scholz_pdf(fig3, "results/fig_logistic_laplace.pdf", height = 3.6)
