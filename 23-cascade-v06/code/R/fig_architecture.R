#!/usr/bin/env Rscript
# Figure 1. Run directly or source from generate_figures.R.
# Coordinates are PDF points from the top left at the paper's 6.5-inch text width.
draw_architecture <- function(path) {
  width <- 468
  height <- 368
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  grDevices::cairo_pdf(path, width = width / 72, height = height / 72,
                       family = "Liberation Sans", bg = "white")
  on.exit(grDevices::dev.off())
  grid::grid.newpage()
  grid::pushViewport(grid::viewport(xscale = c(0, width), yscale = c(height, 0)))

  ink <- "#222222"
  navy <- "#164661"
  teal <- "#2E6B62"
  ochre <- "#C78A2B"
  amber_text <- "#865710"

  label <- function(x, y, text, size = 9, colour = ink, face = "plain", align = "centre") {
    grid::grid.text(text, x, y, just = c(align, "centre"), default.units = "native",
                    gp = grid::gpar(col = colour, fontface = face, fontsize = size))
  }
  path_line <- function(x, y, colour = ink, tip = FALSE, dashed = FALSE, weight = 1) {
    grid::grid.lines(x, y, default.units = "native",
                     arrow = if (tip) grid::arrow(type = "closed", angle = 25,
                                                  length = grid::unit(4.5, "bigpts")),
                     gp = grid::gpar(col = colour, fill = colour, lwd = weight,
                                     lty = if (dashed) "42" else "solid",
                                     lineend = "butt", linejoin = "mitre"))
  }
  band <- function(left, top, right, bottom, fill, accent) {
    grid::grid.rect((left + right) / 2, (top + bottom) / 2, right - left, bottom - top,
                    default.units = "native", gp = grid::gpar(fill = fill, col = NA))
    path_line(c(left, right), c(top, top), accent, weight = 1.8)
  }
  stage <- function(x, y, title, detail, colour, detail_size = 8.4) {
    label(x, y, title, 9.6, colour, "bold")
    label(x, y + 14.5, detail, detail_size)
  }

  # Top input header
  label(234, 14, "Log-density and gradient oracle   (ℓ, ∇ℓ)   +   optional program graph",
        10.8, ink, "bold")
  path_line(c(234, 234), c(26, 49), tip = TRUE)
  label(242, 40, "With graph", 8.8, ink, "plain", "left")
  path_line(c(234, 18, 18), c(31, 31, 154), tip = TRUE)
  label(36, 40, "No graph", 8.8, ink, "plain", "left")

  # Layer 2 band: White-box structural program analysis
  band(36, 52, 460, 128, "#F4F7FA", navy)
  label(48, 66, "LAYER 2", 8.5, navy, "bold", "left")
  label(98, 66, "White-box program analysis", 10.6, navy, "bold", "left")
  label(448, 66, "Native compiled density + post-run audit", 8.2, navy, "italic", "right")
  stage(82, 92, "Affine peeling", expression(italic(u) == italic(Az) + italic(b)), navy)
  path_line(c(121, 134), c(98, 98), navy, tip = TRUE)
  stage(202, 92, "Schur / Woodbury collapse", "Exact Gaussian marginalization", navy)
  path_line(c(273, 315), c(98, 98), navy, tip = TRUE)
  label(294, 88, "If declined", 8.0, navy)
  stage(387, 92, "Hierarchical non-centering", "Kahn-ordered bijection T₁", navy)
  path_line(c(202, 202), c(128, 154), tip = TRUE)
  path_line(c(387, 387, 202), c(128, 145, 145))
  label(194, 137, "2 grads / call (symbolic diag.)", 8.1, navy, "italic", "right")

  # Layer 1 band: Black-box adaptive inference
  band(8, 157, 460, 268, "#F3F8F6", teal)
  label(20, 171, "LAYER 1", 8.5, teal, "bold", "left")
  label(70, 171, "Black-box adaptive inference", 10.6, teal, "bold", "left")
  label(448, 171, "Plan frozen after warmup", 8.6, teal, "italic", "right")
  stage(78, 196, "Scouting & symmetry", "Mode barriers · G-folding", teal, 8.1)
  path_line(c(138, 152), c(202, 202), teal, tip = TRUE)
  stage(234, 196, "Adaptive warmup", "Basin evidence · Funnels · Fisher", teal, 8.1)
  path_line(c(316, 331), c(202, 202), teal, tip = TRUE)
  stage(394, 196, "Frozen production", "WALNUTS/NUTS + orbit spread", teal, 8.1)
  path_line(c(78, 78, 92), c(222, 246, 246), teal, dashed = TRUE)
  label(234, 246, "Delegated: Split-harmonic · Multi-Chart Bridge · Frozen Student-t IMH", 8.0, teal)
  path_line(c(234, 234), c(254, 268), teal, dashed = TRUE, tip = TRUE)

  # Runtime output-contract fork
  path_line(c(234, 234), c(268, 282))
  path_line(c(234, 111, 111), c(282, 282, 297), tip = TRUE)
  path_line(c(234, 345, 345), c(282, 282, 297), tip = TRUE)
  band(8, 300, 214, 360, "#F4F7FA", navy)
  label(111, 313, "DEFAULT", 8.5, navy, "bold")
  stage(111, 329, "Posterior sample batch", "MCMC + exact lifts · No RQMC or antithetics", navy, 8.2)
  band(230, 300, 460, 360, "#FDF8EE", ochre)
  label(345, 313, "OPT-IN", 8.5, amber_text, "bold")
  stage(345, 329, "Integral estimate (optional log-Z)",
        "Frozen defensive RQMC + antithetics · Replicate MCSE", amber_text, 8.2)
}

local({
  script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  here <- if (length(script)) dirname(normalizePath(script[1])) else getwd()
  draw_architecture(file.path(here, "../../results/fig_architecture.pdf"))
})
