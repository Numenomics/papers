# Shared ggplot2 theme and colorblind-safe palettes matching Maximilian Scholz's
# dissertation and published papers (Scholz & Bürkner, 2023/2025):
#   - theme_bw() with crisp panel borders and light-gray boxed facet strips
#   - Paul Tol Muted (qualitative) and Fabio Crameri Batlow (ordered/sequential)
#   - Redundant shape/linetype encodings for color-vision accessibility

suppressPackageStartupMessages({
  library(ggplot2)
})

# Okabe-Ito colorblind-safe palette (leading with dark blue & dark yellow/gold)
SCHOLZ_OKABE_ITO <- c(
  "#0072B2", # dark blue
  "#E69F00", # dark yellow / gold
  "#009E73", # bluish green
  "#D55E00", # vermillion
  "#CC79A7", # reddish purple
  "#56B4E9", # sky blue
  "#000000"  # black
)

# Paul Tol's Muted qualitative palette (colorblind-safe, high contrast)
SCHOLZ_TOL_MUTED <- c(
  "#4477AA", # blue
  "#CC6677", # rose
  "#117733", # green
  "#DDCC77", # sand
  "#88CCEE", # cyan
  "#AA4499", # purple
  "#332288", # indigo
  "#44AA99", # teal
  "#882255"  # wine
)

# Fabio Crameri's Batlow perceptually uniform colorblind-safe palette (7 stops)
SCHOLZ_BATLOW_7 <- c(
  "#011959", # deep navy
  "#164661", # slate blue
  "#35665B", # pine teal
  "#627C47", # olive green
  "#9B8A35", # ochre
  "#D6984C", # warm amber
  "#FDB1A1"  # soft coral
)

# Distinct point shapes for redundant color + shape encoding
SCHOLZ_SHAPES <- c(16, 17, 15, 18, 1, 2, 0, 5, 4)
SCHOLZ_LINETYPES <- c("solid", "dashed", "dotdash", "longdash", "twodash", "dotted")

scholz_batlow <- function(n) {
  grDevices::colorRampPalette(SCHOLZ_BATLOW_7)(n)
}

theme_scholz <- function(base_size = 10, base_family = "Liberation Sans", legend_position = "bottom") {
  theme_bw(base_size = base_size, base_family = base_family) +
    theme(
      text = element_text(colour = "#1A1A1A"),
      axis.text = element_text(colour = "#262626", size = rel(0.88)),
      axis.title = element_text(colour = "#1A1A1A", size = rel(0.98)),
      axis.ticks = element_line(colour = "#333333", linewidth = 0.35),
      panel.background = element_rect(fill = "white", colour = NA),
      panel.border = element_rect(colour = "#2B2B2B", fill = NA, linewidth = 0.55),
      panel.grid.major = element_line(colour = "#EAEAEA", linewidth = 0.35),
      panel.grid.minor = element_line(colour = "#F5F5F5", linewidth = 0.22),
      strip.background = element_rect(fill = "#D9D9D9", colour = "#2B2B2B", linewidth = 0.55),
      strip.text = element_text(colour = "#1A1A1A", size = rel(0.92), margin = margin(4, 6, 4, 6)),
      legend.position = legend_position,
      legend.background = element_rect(fill = NA, colour = NA),
      legend.key = element_rect(fill = "white", colour = NA),
      legend.key.width = grid::unit(1.35, "lines"),
      legend.title = element_text(size = rel(0.92), face = "plain"),
      legend.text = element_text(size = rel(0.86)),
      legend.margin = margin(2, 0, 0, 0),
      panel.spacing = grid::unit(0.75, "lines"),
      plot.margin = margin(6, 8, 5, 6)
    )
}

scale_colour_scholz_tol <- function(..., values = SCHOLZ_TOL_MUTED) {
  scale_colour_manual(values = values, ...)
}
scale_color_scholz_tol <- scale_colour_scholz_tol

scale_fill_scholz_tol <- function(..., values = SCHOLZ_TOL_MUTED) {
  scale_fill_manual(values = values, ...)
}

scale_colour_scholz_batlow <- function(n, ...) {
  scale_colour_manual(values = scholz_batlow(n), ...)
}
scale_color_scholz_batlow <- scale_colour_scholz_batlow

scale_fill_scholz_batlow <- function(n, ...) {
  scale_fill_manual(values = scholz_batlow(n), ...)
}

save_scholz_pdf <- function(plot, path, width = 6.5, height = 3.6) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  ggsave(path, plot, device = grDevices::cairo_pdf, width = width, height = height, bg = "white")
}
