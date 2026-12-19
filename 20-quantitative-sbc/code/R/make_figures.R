# Figures for Paper 20. Run from the paper directory:  Rscript code/R/make_figures.R
# Reads CSVs written by code/curves.py and code/replay.py; writes vector PDFs to results/.
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script), "../../../shared/R/scholz_theme.R"))

base <- theme_scholz() +
  theme(panel.grid.minor = element_blank(), legend.key.width = grid::unit(1.8, "lines"))
band_fill <- "#56B4E9"

# ---------------------------------------------------------------- Figure 1
# Achievable (D, g) region for the two-item score and the two hidden tables.
pts <- read.csv("results/fig_table_points.csv")
pts <- subset(pts, d %in% c(0.2, 0.5, 0.8))
pts$s_lab <- factor(sprintf("s = %d", pts$s), levels = sprintf("s = %d", c(4, 16, 64)))
pts$table <- factor(pts$table, levels = c("A (bijection)", "B (s-to-one)"))
x <- seq(0, 1, length.out = 401)
band <- data.frame(D = x, lo = x, hi = 2*x - x^2)
pairs <- subset(pts, s == 64)
pairs <- data.frame(d = unique(pairs$d),
                    xA = pairs$D[pairs$table == "A (bijection)"],
                    xB = pairs$D[pairs$table == "B (s-to-one)"],
                    g = pairs$g[pairs$table == "A (bijection)"])
region <- ggplot() +
  geom_ribbon(data = band, aes(D, ymin = lo, ymax = hi), fill = band_fill, alpha = .25) +
  geom_line(data = band, aes(D, lo), colour = "#1A1A1A", linewidth = .5) +
  geom_line(data = band, aes(D, hi), colour = "#1A1A1A", linewidth = .5, linetype = "dashed") +
  geom_segment(data = pairs, aes(x = xA, xend = xB, y = g, yend = g),
               colour = "#525252", linewidth = .4, linetype = "dotted") +
  geom_point(data = pts, aes(D, g, colour = s_lab, shape = table), size = 2.1) +
  scale_colour_manual("Map size", values = scholz_batlow(7)[c(2, 4, 6)]) +
  scale_shape_manual("Hidden table", values = c(17, 16)) +
  annotate("text", x = .73, y = .43, label = "g == D", parse = TRUE, size = 3.2) +
  annotate("text", x = .25, y = .66, label = "g == 2*D - D^2", parse = TRUE, size = 3.2) +
  scale_x_continuous(breaks = seq(0, 1, .25), expand = expansion(mult = .01)) +
  scale_y_continuous(breaks = seq(0, 1, .25), expand = expansion(mult = .01)) +
  coord_equal() +
  labs(x = "Mean posterior total variation D", y = "Expected two-item score g") +
  base + theme(legend.position = "right", legend.box = "vertical")
save_scholz_pdf(region, "results/fig_region.pdf", width = 5.6, height = 3.7)

# ---------------------------------------------------------------- Figure 2
# Worst-case upward bias of nonnegative honest scores under E_Q W^r <= 2.
rates <- read.csv("results/fig_rate_curves.csv")
rates$series <- factor(rates$series,
                       levels = c("Upper bound for U (von Bahr-Esseen)",
                                  "Excess of U on the hard family",
                                  "Lower bound for any nonnegative score"),
                       labels = c("Upper bound for U (von Bahr\u2013Esseen)",
                                  "Excess of U on the hard family",
                                  "Lower bound for any nonnegative score"))
rates$panel <- factor(sprintf("r = %s", ifelse(rates$r == 1.5, "3/2", "2")), levels = c("r = 3/2", "r = 2"))
rate_plot <- ggplot(rates, aes(S, value, colour = series, linetype = series, shape = series)) +
  geom_line(linewidth = .6) + geom_point(size = 1.8) +
  scale_colour_manual(NULL, values = SCHOLZ_TOL_MUTED[c(1, 2, 3)]) +
  scale_linetype_manual(NULL, values = SCHOLZ_LINETYPES[c(2, 1, 3)]) +
  scale_shape_manual(NULL, values = SCHOLZ_SHAPES[c(2, 1, 3)]) +
  scale_x_continuous(transform = "log2", breaks = 2^seq(3, 12, 3),
                     labels = function(b) format(b, big.mark = ",", trim = TRUE)) +
  scale_y_log10(breaks = 10^(-4:0), labels = c("0.0001", "0.001", "0.01", "0.1", "1")) +
  facet_wrap(~panel, nrow = 1) +
  labs(x = "Draws from the approximation (S)", y = "Worst-case upward bias") +
  base + theme(legend.spacing.x = grid::unit(0.6, "lines")) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE),
         shape = guide_legend(nrow = 2, byrow = TRUE),
         linetype = guide_legend(nrow = 2, byrow = TRUE))
save_scholz_pdf(rate_plot, "results/fig_rates.pdf", height = 3.1)

# ---------------------------------------------------------------- Figure 3
# Retrospective replay of the Cascade archive: limits, held-out loss and decisions.
rp <- read.csv("results/replay_summary.csv")
stopifnot(nrow(rp) == 12)
lo_edge <- 1e-4
rp$family <- factor(rp$family, levels = c("Gaussian", "Logit", "Funnel", "Remote"),
                    labels = c("Gaussian", "Logit", "Funnel", "Remote mixture"))
rp$cap_lab <- factor(formatC(rp$cap, big.mark = ",", format = "d"), levels = c("18,000", "7,000", "2,200"))
rp$decision <- factor(rp$decision, levels = c("clear", "abstain", "fail"),
                      labels = c("Cleared", "Abstained", "Failed"))
rp$lower <- ifelse(rp$lower96_truth > 0, rp$lower96_truth, lo_edge)
long <- rbind(
  data.frame(rp[c("family", "cap_lab")], what = "Cross-branch upper limit", value = rp$upper96_cross),
  data.frame(rp[c("family", "cap_lab")], what = "Pooled upper limit", value = rp$upper96_pooled),
  data.frame(rp[c("family", "cap_lab")], what = "Held-out mean loss", value = rp$heldout_loss),
  data.frame(subset(rp, lower96_truth > 0)[c("family", "cap_lab")], what = "Rank lower limit",
             value = subset(rp, lower96_truth > 0)$lower96_truth))
long$what <- factor(long$what, levels = c("Held-out mean loss", "Cross-branch upper limit",
                                          "Pooled upper limit", "Rank lower limit"))
replay <- ggplot(rp, aes(y = cap_lab)) +
  geom_vline(xintercept = 1/400, colour = "#525252", linewidth = .4, linetype = "dotted") +
  geom_segment(aes(x = lower, xend = upper96_cross, yend = cap_lab, colour = decision),
               linewidth = 1.6, alpha = .55, lineend = "butt") +
  geom_point(data = long, aes(value, cap_lab, shape = what), size = 1.9, colour = "#1A1A1A") +
  scale_colour_manual("Decision", values = c(SCHOLZ_OKABE_ITO[3], "#9E9E9E", SCHOLZ_OKABE_ITO[4])) +
  scale_shape_manual(NULL, values = c(18, 17, 0, 1)) +
  scale_x_log10(limits = c(lo_edge, .4), breaks = c(1e-4, 1e-3, 1e-2, 1e-1),
                labels = c("0.0001", "0.001", "0.01", "0.1")) +
  facet_wrap(~family, nrow = 2) +
  labs(x = "Mean squared CDF loss (log scale)", y = "Call cap") +
  base + theme(legend.box = "vertical", legend.spacing.y = grid::unit(0, "lines")) +
  guides(shape = guide_legend(nrow = 2, order = 1), colour = guide_legend(order = 2))
save_scholz_pdf(replay, "results/fig_replay.pdf", height = 4.2)
