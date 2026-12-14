# Run from the paper directory. Both panels describe fixed designs.
library(ggplot2)

blue <- "#0072B2"
orange <- "#D55E00"
ink <- "#28333C"
base <- theme_minimal(base_size = 10, base_family = "Liberation Sans") +
  theme(text = element_text(colour = ink),
        axis.text = element_text(colour = ink, size = 9),
        panel.grid.minor = element_blank(),
        panel.grid.major = element_line(colour = "#E1E5E8", linewidth = .27),
        strip.text = element_text(hjust = 0, face = "bold", size = 10),
        panel.spacing = grid::unit(1.3, "lines"),
        plot.margin = margin(4, 9, 3, 5))
dir.create("results", showWarnings = FALSE)
save_plot <- function(plot, name, height) {
  ggsave(file.path("results", paste0("fig_", name, ".pdf")), plot,
         device = grDevices::cairo_pdf, width = 6.5, height = height, bg = "white")
}

# Independent N(0,1) errors for both methods. Centered reference halves have
# equal variance v. The two methods share both halves only in the paired curve.
R <- 2^seq(0, 12, length.out = 241)
v <- 1/4
single <- (2 + 2*v)/R + v^2
curves <- rbind(
  data.frame(R, value = single, series = "One method", panel = "A   Absolute risk"),
  data.frame(R, value = 2*single, series = "Separate halves", panel = "B   Risk difference"),
  data.frame(R, value = 2*(2 + 2*v)/R, series = "Paired halves", panel = "B   Risk difference"))
floor_lines <- data.frame(panel = unique(curves$panel), value = c(v^2, 2*v^2))
labels <- data.frame(panel = curves$panel[c(1, 242, 483)], R = c(310, 174, 14),
                     value = c(.125, .29, .009),
                     series = c("One method", "Separate halves", "Paired halves"))
variance <- ggplot(curves, aes(R, value)) +
  geom_hline(data = floor_lines, aes(yintercept = value), linetype = "dashed",
             colour = "#727D84", linewidth = .4) +
  geom_line(aes(colour = series), linewidth = .8) +
  geom_text(data = labels, aes(label = series, colour = series),
            family = "Liberation Sans", hjust = 0, size = 3.1) +
  scale_colour_manual(values = c("One method" = blue, "Separate halves" = orange,
                                "Paired halves" = blue), guide = "none") +
  scale_x_continuous(transform = "log2", breaks = 2^seq(0, 12, 3)) +
  scale_y_log10(breaks = 10^(-3:1), labels = c("0.001", "0.01", "0.1", "1", "10")) +
  facet_wrap(~panel) + labs(x = "Independent sampler replicates per method (R)",
                            y = "Variance of estimate") + base
save_plot(variance, "split_ref_variance", 2.55)

# Use the actual integer numerators, since the report rounds its percentages.
external <- read.csv("../03-bayes-afl/results/sota_posteriordb.csv")
suites <- c(bayes_afl_shrunk = "Shrunk", oracle_solvable_redteam = "Oracle-solvable",
            hierarchical_latent_class = "Hierarchical", stress_redteam = "Stress")
stopifnot(setequal(unique(external$suite), c(names(suites), "posteriordb")))
ext <- do.call(rbind, lapply(names(suites), function(s) {
  rows <- external[external$suite == s, ]
  data.frame(group = suites[[s]], fails = sum(rows$silent_fail), n = nrow(rows))
}))
report <- readLines("../results/bayes_afl_self_redteam.md", warn = FALSE)
lines <- grep("^\\| .*\\| Suite [ABC] ", report, value = TRUE)
stopifnot(length(lines) == 12)
cols <- trimws(do.call(rbind, strsplit(gsub("*", "", lines, fixed = TRUE), "|", fixed = TRUE)))
methods <- c("Jet-Sheaf", "Compiler HMC", "Polished INLA", "Coupled HMC")
stopifnot(all(grepl(methods[1], cols[1, 2], fixed = TRUE)),
          grepl("Compiler-Reparam", cols[4, 2]), grepl("INLA", cols[7, 2]),
          grepl("CE-HMC", cols[10, 2]), grepl("Skipped", cols[12, 5]))
ratios <- sub(".*[(]([0-9]+/[0-9]+)[)].*", "\\1", cols[1:11, 5])
pair <- do.call(rbind, strsplit(ratios, "/", fixed = TRUE))
stopifnot(all(as.integer(pair[, 2]) == as.integer(cols[1:11, 4])))
own <- aggregate(cbind(fails, n) ~ group, data.frame(
  group = factor(rep(methods, c(3, 3, 3, 2)), levels = methods),
  fails = as.integer(pair[, 1]), n = as.integer(pair[, 2])), sum)
counts <- rbind(transform(ext, panel = "External panel by suite"),
                transform(own, panel = "Self-evaluation by method"))
stopifnot(all(counts$fails == c(6,14,6,21,1,2,7,12)), all(counts$n == c(50,20,15,30,30,30,30,14)))
counts$group <- factor(as.character(counts$group), levels = rev(c(unname(suites), methods)))
failures <- ggplot(counts, aes(fails/n, group)) +
  geom_point(aes(colour = panel), size = 2.7) +
  geom_text(aes(label = paste0(fails, "/", n)), nudge_x = .038, hjust = 0,
            family = "Liberation Sans", colour = ink, size = 3.1) +
  facet_grid(panel ~ ., scales = "free_y", switch = "y") +
  scale_colour_manual(values = c(blue, orange), guide = "none") +
  scale_x_continuous(limits = c(0, 1), breaks = (0:4)/4,
                     labels = paste0(25*(0:4), "%"), expand = expansion(add = .025)) +
  labs(x = "Silent failures among all attempted runs", y = NULL) +
  base + theme(panel.grid.major.y = element_blank(),
               strip.placement = "outside", strip.text.y.left = element_text(angle = 90, size = 8.5, hjust = .5))
save_plot(failures, "redteam_silent_failures", 3.9)
print(counts, row.names = FALSE)
