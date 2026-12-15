# Run from the paper directory. Resolve the shared theme relative to this file.
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script), "../../../shared/R/scholz_theme.R"))

base <- theme_scholz() +
  theme(panel.grid.minor = element_blank(), legend.key.width = grid::unit(2, "lines"))

# Mark integer powers of four on each curve. Keep the line legend readable in grayscale.
curve_plot <- function(data, colours, x, y, breaks) {
  ggplot(data, aes(n, value, colour = series, linetype = series, shape = series)) +
    geom_line(linewidth = .62) +
    geom_point(data = subset(data, n %in% 4^(0:6)), size = 1.95) +
    scale_colour_manual(NULL, values = colours) +
    scale_linetype_manual(NULL, values = SCHOLZ_LINETYPES) +
    scale_shape_manual(NULL, values = SCHOLZ_SHAPES) +
    scale_x_continuous(transform = "log2", breaks = breaks) +
    facet_wrap(~panel, nrow = 1) + labs(x = x, y = y) + base
}

# Independent N(0,1) errors. Only the paired contrast shares batches across methods.
n <- 2^(seq(0, 12, by = 1/16))
v <- 1/4
single <- (2 + 2*v)/n + v^2
curves <- rbind(
  data.frame(n, value = single, series = "One method", panel = "Absolute risk"),
  data.frame(n, value = 2*single, series = "Separate batches", panel = "Risk difference"),
  data.frame(n, value = 2*(2 + 2*v)/n, series = "Shared batches", panel = "Risk difference"))
curves$series <- factor(curves$series, levels = unique(curves$series))
limits <- data.frame(panel = unique(curves$panel), value = c(v^2, 2*v^2))
variance <- curve_plot(curves, SCHOLZ_TOL_MUTED[c(1, 9, 3)],
                       "Sampler runs per method (R)", "Variance of the estimate", 8^(0:4)) +
  geom_hline(data = limits, aes(yintercept = value), linetype = "dotted",
             linewidth = .5, colour = "#2B2B2B") +
  scale_y_log10(breaks = 10^(-3:1), labels = c("0.001", "0.01", "0.1", "1", "10"),
                limits = c(.001, 10))
save_scholz_pdf(variance, "results/fig_split_ref_variance.pdf", height = 2.85)

# Symmetric two-state chain. A meeting at C contributes C-1 corrections.
cap <- do.call(rbind, lapply(c(.01, .10), function(p) {
  n <- 1:256
  r <- 1 - 2*p
  missing <- p*r^(n-1)
  completed_bias <- .5*r^(n-1)*(1 + 2*p*(n-1) - p)/(1 - missing)
  panel <- sprintf("p = q = %.2f", p)
  rbind(data.frame(n, panel, value = completed_bias, series = "Completed pairs only"),
        data.frame(n, panel, value = .5*r^n, series = "Truncated correction"))
}))
cap$series <- factor(cap$series, levels = unique(cap$series))
bias <- curve_plot(cap, scholz_batlow(7)[c(1, 5)], "Meeting time cap (C)",
                   "Absolute bias", 4^(0:4)) +
  geom_hline(yintercept = 0, linetype = "dotted", linewidth = .5, colour = "#2B2B2B") +
  scale_y_continuous(breaks = (0:5)/10)
save_scholz_pdf(bias, "results/fig_coupled_cap_bias.pdf", height = 2.65)

# Use the same checked records as make verify. posteriordb has a separate accuracy rule.
records <- system2("python3", c("code/verify.py", "--counts"), stdout = TRUE)
stopifnot(is.null(attr(records, "status")))
counts <- subset(read.csv(text = records), group != "posteriordb")
groups <- c(bayes_afl_shrunk = "Shrunk", oracle_solvable_redteam = "Oracle-solvable",
            hierarchical_latent_class = "Hierarchical", stress_redteam = "Stress",
            paper1_jet_sheaf = "Jet-Sheaf", paper7_compiler_hmc = "Compiler HMC",
            paper8_polished_inla = "Polished INLA", paper10_ce_hmc = "Coupled HMC")
stopifnot(setequal(counts$group, names(groups)))
counts$panel <- ifelse(startsWith(counts$group, "paper"), "Self-evaluation", "External")
counts$group <- factor(counts$group, levels = rev(names(groups)), labels = rev(groups))
rates <- rbind(transform(counts, n = attempts, denominator = "All attempts"),
               transform(counts, n = clean, denominator = "Clean diagnostics"))
# Nominal Wilson score limits are descriptive here. Attempts share targets.
z <- qnorm(.975)
rates <- within(rates, {
  rate <- silent/n
  center <- (silent + z^2/2)/(n + z^2)
  radius <- z*sqrt(n*rate*(1-rate) + z^2/4)/(n + z^2)
  lower <- pmax(0, center - radius)
  upper <- pmin(1, center + radius)
})
stopifnot(all(rates$n > 0, rates$lower <= rates$rate, rates$rate <= rates$upper))
failures <- ggplot(rates, aes(rate, group)) +
  geom_vline(xintercept = .5, colour = "#525252", linewidth = .4, linetype = "dotted") +
  geom_pointrange(aes(xmin = lower, xmax = upper, colour = denominator, shape = denominator),
                  orientation = "y", linewidth = .65, size = .62) +
  geom_text(aes(x = ifelse(rate > .5, .015, .985), hjust = as.numeric(rate <= .5),
                label = paste0(silent, "/", n)), family = "Liberation Sans", size = 3) +
  facet_grid(panel ~ denominator, scales = "free_y") +
  scale_colour_scholz_tol(values = SCHOLZ_TOL_MUTED[c(1, 9)], guide = "none") +
  scale_shape_manual(values = SCHOLZ_SHAPES, guide = "none") +
  scale_x_continuous(limits = c(0, 1), breaks = (0:4)/4,
                     labels = paste0(25*(0:4), "%"), expand = expansion(add = .04)) +
  labs(x = "Proportion of silent failures", y = NULL) +
  base + theme(panel.grid.major.y = element_blank())
save_scholz_pdf(failures, "results/fig_redteam_silent_failures.pdf", height = 3.65)
