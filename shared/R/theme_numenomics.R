# Shared ggplot2 theme and figure export utilities for Numenomics papers.
suppressPackageStartupMessages({
  library(ggplot2)
  library(scales)
})

# Colorblind-safe Okabe-Ito inspired palette
numenomics_palette <- c(
  primary   = "#1f3a5f",
  accent    = "#d95f02",
  teal      = "#1b9e77",
  purple    = "#7570b3",
  magenta   = "#e7298a",
  gold      = "#e6ab02",
  slate     = "#666666",
  light     = "#a6bddb"
)

theme_numenomics <- function(base_size = 10, base_family = "sans") {
  theme_minimal(base_size = base_size, base_family = base_family) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(color = "#e6e6e6", linewidth = 0.35),
      axis.line = element_line(color = "#333333", linewidth = 0.4),
      axis.ticks = element_line(color = "#333333", linewidth = 0.35),
      axis.title = element_text(face = "bold", size = base_size),
      axis.text = element_text(color = "#222222", size = base_size * 0.9),
      plot.title = element_text(face = "bold", size = base_size * 1.12, margin = margin(b = 4)),
      plot.subtitle = element_text(color = "#555555", size = base_size * 0.92, margin = margin(b = 8)),
      legend.position = "bottom",
      legend.title = element_text(face = "bold", size = base_size * 0.9),
      legend.text = element_text(size = base_size * 0.88),
      strip.text = element_text(face = "bold", size = base_size * 0.95),
      strip.background = element_rect(fill = "#f3f5f8", color = NA),
      plot.margin = margin(6, 8, 6, 6)
    )
}

save_paper_fig <- function(plot, path_no_ext, width = 6.2, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in")
  invisible(paste0(path_no_ext, ".svg"))
}
