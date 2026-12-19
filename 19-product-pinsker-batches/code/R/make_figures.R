# Figures for paper 19. Run from the paper directory after the Python scripts:
#   uv run -q --with numpy --with scipy python code/python/curves.py
#   uv run -q --with mpmath python code/python/selection.py
#   Rscript code/R/make_figures.R
# Every number plotted here is read from a CSV file in results/.
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script), "../../../shared/R/scholz_theme.R"))
suppressPackageStartupMessages(library(scales))

base <- theme_scholz() +
  theme(panel.grid.minor = element_blank(), legend.key.width = grid::unit(2, "lines"))
ref_colour <- "#525252"

# ---------------------------------------------------------------- Figure 1
# Extremal curve T_m(c) for several batch sizes and its Poisson limit, with the
# generic bound min(1, sqrt(c/2)) from Pinsker's inequality applied to the product.
curve <- read.csv("results/curve_tv_vs_c.csv")
levels_m <- c("m = 1", "m = 2", "m = 4", "m = 16", "Poisson limit")
pinsker <- with(subset(curve, series == "Pinsker"), setNames(tv, c))
main <- subset(curve, series %in% levels_m)
main$series <- factor(main$series, levels = levels_m)
ratio <- transform(main, tv = tv / pinsker[as.character(c)], panel = "Ratio to Pinsker bound")
main$panel <- "Largest total variation"
refs <- transform(subset(curve, series == "Pinsker"), panel = "Largest total variation")
both <- rbind(main, ratio)
both$panel <- factor(both$panel, levels = c("Largest total variation", "Ratio to Pinsker bound"))
refs$panel <- factor(refs$panel, levels = levels(both$panel))
cols1 <- c(scholz_batlow(5)[1:4], "#000000")
fig1 <- ggplot(both, aes(c, tv)) +
  geom_line(data = refs, colour = ref_colour, linewidth = .45, linetype = "dotted") +
  geom_text(data = data.frame(c = 1.1, tv = .93, panel = factor("Largest total variation", levels = levels(both$panel))),
            label = "Pinsker", size = 2.8, colour = ref_colour, hjust = 1) +
  geom_line(aes(colour = series, linetype = series), linewidth = .62) +
  scale_colour_manual(NULL, values = cols1) +
  scale_linetype_manual(NULL, values = c("solid", "dashed", "dotdash", "longdash", "solid")) +
  facet_wrap(~panel, nrow = 1, scales = "free_y") +
  labs(x = "Total budget c = m KL(Q || P)", y = NULL) + base
save_scholz_pdf(fig1, "results/fig_extremal_curve.pdf", height = 3.0)

# ---------------------------------------------------------------- Figure 2
# T_m(c) against m with the Poisson limit V(c) and the first-order correction.
bym <- read.csv("results/curve_tv_vs_m.csv")
bym$panel <- factor(sprintf("c = %s", bym$c), levels = sprintf("c = %s", sort(unique(bym$c))))
long <- rbind(
  data.frame(m = bym$m, panel = bym$panel, value = bym$exact, series = "Exact T_m(c)"),
  data.frame(m = bym$m, panel = bym$panel, value = bym$first_order, series = "V(c) + c A V'(c) / (2m)"),
  data.frame(m = bym$m, panel = bym$panel, value = bym$limit, series = "Poisson limit V(c)"))
long$series <- factor(long$series, levels = unique(long$series))
labs2 <- c(expression("Exact " * T[m](c)), expression(V(c) + c * A * V * "'" * (c) / (2 * m)),
           expression("Poisson limit " * V(c)))
marks <- subset(long, series == "Exact T_m(c)" & m %in% c(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000))
fig2 <- ggplot(long, aes(m, value, colour = series, linetype = series)) +
  geom_line(linewidth = .62) +
  geom_point(data = marks, aes(shape = series), size = 1.7, show.legend = FALSE) +
  scale_colour_manual(NULL, values = c(SCHOLZ_TOL_MUTED[1], SCHOLZ_TOL_MUTED[2], "#000000"), labels = labs2) +
  scale_linetype_manual(NULL, values = c("solid", "dashed", "dotted"), labels = labs2) +
  scale_shape_manual(NULL, values = SCHOLZ_SHAPES) +
  scale_x_log10(breaks = 10^(0:3), labels = label_number()) +
  facet_wrap(~panel, nrow = 1, scales = "free_y") +
  labs(x = "Batch size m", y = "Largest total variation") + base
save_scholz_pdf(fig2, "results/fig_batch_size.pdf", height = 2.9)

# ---------------------------------------------------------------- Figure 3
# Exact joint total variation of one-spare selectors on the two-cell experiment.
sel <- read.csv("results/selection_exact.csv")
sel <- subset(sel, tv > 1e-15)
order3 <- c("Projected deletion", "Power-adjusted VAROPT", "Priority", "VAROPT",
            "Product-weight resampling", "Informed optimum", "Bound (m+1)(m+2)D/2")
sel <- subset(sel, series %in% order3)
sel$series <- factor(sel$series, levels = order3)
sel$panel <- factor(sprintf("m = %d", sel$m), levels = sprintf("m = %d", sort(unique(sel$m))))
cols3 <- c(SCHOLZ_TOL_MUTED[c(1, 8, 2, 4, 6)], "#000000", ref_colour)
lt3 <- c("solid", "longdash", "dashed", "dotdash", "twodash", "solid", "dotted")
pts3 <- subset(sel, abs(log10(d) - round(log10(d))) < 1e-9 & series != "Bound (m+1)(m+2)D/2")
fig3 <- ggplot(sel, aes(D, tv, colour = series, linetype = series)) +
  geom_line(linewidth = .58) +
  geom_point(data = pts3, aes(shape = series), size = 1.6) +
  scale_colour_manual(NULL, values = cols3) +
  scale_linetype_manual(NULL, values = lt3) +
  scale_shape_manual(NULL, values = c(16, 17, 15, 18, 1, 8, NA), drop = FALSE) +
  scale_x_log10(labels = label_log(), breaks = 10^seq(-14, -2, by = 3)) +
  scale_y_log10(labels = label_log(), breaks = 10^seq(-12, 0, by = 3)) +
  facet_wrap(~panel, nrow = 1) +
  guides(colour = guide_legend(nrow = 3), linetype = guide_legend(nrow = 3),
         shape = guide_legend(nrow = 3)) +
  labs(x = "KL(Q || P)", y = "Joint total variation") + base
save_scholz_pdf(fig3, "results/fig_selection_exact.pdf", height = 3.6)

# ---------------------------------------------------------------- Figure 4
# Sharp transition F(r, s) and the Lebedev-free bound U(r, s), scaled by s.
tr <- read.csv("results/transition.csv")
tr$series <- factor(tr$series, levels = c("F (sharp)", "U (direct)", "s/(2r)", "1/sqrt(e)"),
                    labels = c("F(r, s), sharp", "U(r, s), without Lebedev",
                               "s/(2r)", "1/sqrt(e)"))
asym <- subset(tr, series %in% c("s/(2r)", "1/sqrt(e)"))
asym <- subset(asym, (series == "s/(2r)" & ratio >= 1) | (series == "1/sqrt(e)" & ratio <= 1))
fig4 <- ggplot(subset(tr, series %in% levels(tr$series)[1:2]), aes(ratio, value)) +
  geom_line(data = asym, aes(group = series), colour = ref_colour, linetype = "dotted", linewidth = .5) +
  geom_line(aes(colour = series, linetype = series), linewidth = .62) +
  scale_colour_manual(NULL, values = SCHOLZ_TOL_MUTED[c(1, 2)]) +
  scale_linetype_manual(NULL, values = c("solid", "dashed")) +
  scale_x_log10(labels = label_number(drop0trailing = TRUE), breaks = 10^(-2:2)) +
  scale_y_log10(labels = label_number(drop0trailing = TRUE), breaks = c(.005, .01, .05, .1, .5)) +
  annotate("text", x = 30, y = .03, label = "s / (2*r)", parse = TRUE, size = 3, colour = ref_colour) +
  annotate("text", x = .04, y = .45, label = "1 / sqrt(e)", parse = TRUE, size = 3, colour = ref_colour) +
  labs(x = "Spare fraction over root budget, r / s", y = "Worst-case risk / s") + base
save_scholz_pdf(fig4, "results/fig_transition.pdf", width = 5.2, height = 3.2)
