# Figures for Paper 21. Run from the paper directory after the Python scripts:
#   Rscript code/R/make_figures.R
# Reads the CSV files in results/ and writes vector PDFs to results/.
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script), "../../../shared/R/scholz_theme.R"))

base <- theme_scholz() +
  theme(panel.grid.minor = element_blank(), legend.key.width = grid::unit(2, "lines"))
ref_line <- function(y, lt = "dashed") {
  geom_hline(yintercept = y, linetype = lt, linewidth = .45, colour = "#2B2B2B")
}

# ---------------------------------------------------------------- Figure 2: risk against n
mm <- read.csv("results/minimax_curve.csv")
two_phi <- 2 * pnorm(-1)
grid_lim <- function(M) 2 * (M - 1) / M * pnorm(-1 - 1e-3)
labs1 <- c(bennett_worst_grid = "Balanced Bennett, hard family",
           fixed_balanced_bayes_2 = "Two-point bound, balanced design",
           adaptive_bayes_2 = "Two-point bound, any allocation",
           fixed_balanced_bayes_32 = "32-point bound, balanced design")
key <- ifelse(mm$series == "bennett_worst_grid", "bennett_worst_grid", paste0(mm$series, "_", mm$M))
mm$label <- factor(labs1[key], levels = labs1)
mm$panel <- factor(sprintf("I = %.1f", mm$I), levels = c("I = 0.5", "I = 0.2"))
lines_df <- subset(mm, series != "adaptive_bayes")
pts_df <- subset(mm, series == "adaptive_bayes")
fig1 <- ggplot(mm, aes(n, value, colour = label, shape = label, linetype = label)) +
  geom_hline(yintercept = two_phi, linetype = "dashed", linewidth = .45, colour = "#2B2B2B") +
  geom_hline(yintercept = c(grid_lim(2), grid_lim(32)), linetype = "dotted", linewidth = .45,
             colour = "#2B2B2B") +
  geom_line(data = lines_df, linewidth = .6) +
  geom_point(data = lines_df, size = 1.5) +
  geom_point(data = pts_df, size = 2.5, stroke = .9) +
  scale_colour_manual(NULL, values = c(SCHOLZ_TOL_MUTED[c(2, 1)], "#000000", SCHOLZ_TOL_MUTED[3]), drop = FALSE) +
  scale_shape_manual(NULL, values = c(17, 16, 1, 15), drop = FALSE) +
  scale_linetype_manual(NULL, values = c("solid", "solid", "blank", "longdash"), drop = FALSE) +
  scale_x_continuous(transform = "log2", breaks = 2^seq(1, 16, by = 3),
                     labels = function(x) format(x, big.mark = ",", trim = TRUE)) +
  scale_y_continuous(breaks = seq(0, .4, by = .1)) +
  coord_cartesian(ylim = c(0, .42)) +
  facet_wrap(~panel, nrow = 1) +
  labs(x = "Target draws and probes per source (n)", y = "Probability that the error exceeds the radius") +
  base + guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2),
                linetype = guide_legend(nrow = 2))
save_scholz_pdf(fig1, "results/fig_minimax_curve.pdf", height = 3.5)

# ---------------------------------------------------------------- Figure 1: coordinates versus coins
cc <- read.csv("results/coin_vs_coordinate.csv")
coin <- cc$coin_adaptive_risk[1]
long <- rbind(
  data.frame(L = cc$L, value = cc$coordinate_risk, panel = "Bayes error with coordinates"),
  data.frame(L = cc$L, value = cc$L_times_advantage, panel = "L times advantage of coordinates"))
long$panel <- factor(long$panel, levels = unique(long$panel))
hl <- data.frame(panel = factor("Bayes error with coordinates", levels = levels(long$panel)), y = coin)
fig2 <- ggplot(long, aes(L, value)) +
  geom_hline(data = hl, aes(yintercept = y), linetype = "dashed", linewidth = .45, colour = "#2B2B2B") +
  geom_line(colour = SCHOLZ_TOL_MUTED[1], linewidth = .6) +
  geom_point(colour = SCHOLZ_TOL_MUTED[1], size = 1.9) +
  scale_x_log10(breaks = 10^(1:6), labels = scales::label_log()) +
  facet_wrap(~panel, nrow = 1, scales = "free_y") +
  labs(x = "Cells in the reference half (L)", y = NULL) + base
save_scholz_pdf(fig2, "results/fig_coin_vs_coordinate.pdf", height = 2.7)

# ---------------------------------------------------------------- Figure 3: unequal prices
cs <- read.csv("results/cost_constants.csv")
cs$design <- factor(cs$design, levels = c("Equal counts", "Equal spending",
                                          "Exact overlap, optimal", "Exact overlap, equal spending"))
cs$panel_I <- factor(sprintf("I = %.1f", cs$I), levels = sprintf("I = %.1f", c(.2, .5, .8)))
both <- rbind(
  data.frame(cs[, c("rho", "design", "panel_I")], value = cs$K / cs$K_floor,
             measure = "Relative scale"),
  data.frame(cs[, c("rho", "design", "panel_I")], value = cs$probes_per_draw,
             measure = "Probes per draw"))
both$measure <- factor(both$measure, levels = unique(both$measure))
rho_marks <- sort(unique(cs$rho))
pick <- rho_marks[c(seq(1, length(rho_marks), by = 20))]
marks <- subset(both, rho %in% pick)
fig3 <- ggplot(both, aes(rho, value, colour = design, linetype = design, shape = design)) +
  geom_vline(xintercept = 9, linewidth = .35, colour = "#7F7F7F", linetype = "dotted") +
  geom_line(linewidth = .6) +
  geom_point(data = marks, size = 1.7) +
  scale_colour_manual(NULL, values = SCHOLZ_TOL_MUTED[c(1, 2, 3, 6)]) +
  scale_linetype_manual(NULL, values = SCHOLZ_LINETYPES[1:4]) +
  scale_shape_manual(NULL, values = SCHOLZ_SHAPES[1:4]) +
  scale_x_log10(breaks = c(1/30, 1/9, 1/3, 1, 3, 9, 30),
                labels = c("1/30", "1/9", "1/3", "1", "3", "9", "30")) +
  scale_y_log10(breaks = c(.01, .03, .1, .3, 1, 3, 10, 30, 100),
                labels = c("0.01", "0.03", "0.1", "0.3", "1", "3", "10", "30", "100")) +
  facet_grid(measure ~ panel_I, scales = "free_y") +
  labs(x = "Price of a target draw / price of a probe", y = NULL) +
  base + guides(colour = guide_legend(nrow = 2))
save_scholz_pdf(fig3, "results/fig_cost_dichotomy.pdf", height = 4.4)

# ---------------------------------------------------------------- Figure 4: exact tails at B = 4000
tp <- subset(read.csv("results/tail_probabilities.csv"), B == 4000)
tp$overlap_info <- factor(ifelse(tp$overlap_info == "floor", "Overlap floor, hard center z = -0.4",
                                 "Exact overlap, hard center z = z*"),
                          levels = c("Overlap floor, hard center z = -0.4", "Exact overlap, hard center z = z*"))
tp$sampling <- factor(ifelse(tp$sampling == "independent", "Independent, prices 9:1",
                             "Chain, gap 0.2, prices 1:1"),
                      levels = c("Independent, prices 9:1", "Chain, gap 0.2, prices 1:1"))
rules <- c("Equal effective counts, BAR", "Equal spending, BAR", "Exact overlap, optimal split",
           "Exact overlap, equal spending", "Exact weights, wrong overlap 0.55",
           "Equal spending, independent tolerance")
tp$rule <- factor(tp$rule, levels = rev(rules))
fig4 <- ggplot(tp, aes(tail, rule, colour = sampling, shape = sampling)) +
  geom_vline(xintercept = .05, linewidth = .4, colour = "#525252", linetype = "dashed") +
  geom_point(size = 2.3, position = position_dodge(width = .7)) +
  geom_text(aes(label = sprintf("%.3f", tail), x = tail + .025), hjust = 0, size = 2.4,
            position = position_dodge(width = .7), family = "Liberation Sans", show.legend = FALSE) +
  scale_colour_manual(NULL, values = SCHOLZ_TOL_MUTED[c(1, 2)]) +
  scale_shape_manual(NULL, values = SCHOLZ_SHAPES[1:2]) +
  scale_x_continuous(limits = c(0, .60), breaks = c(0, .05, .1, .2, .3, .4, .5),
                     labels = c("0", ".05", ".1", ".2", ".3", ".4", ".5")) +
  facet_wrap(~overlap_info, ncol = 1, scales = "free_y") +
  labs(x = expression("Exact probability that the error exceeds " * 1.96 * sqrt(K / B)), y = NULL) +
  base + theme(panel.grid.major.y = element_blank())
save_scholz_pdf(fig4, "results/fig_tail_probabilities.pdf", height = 4.6)
