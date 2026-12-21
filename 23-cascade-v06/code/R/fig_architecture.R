#!/usr/bin/env Rscript
# Figure 1. Run directly or source from generate_figures.R.
# Coordinates are PDF points from the top left at the paper's 6.5-inch text width.
draw_architecture <- function(path) {
  width <- 468
  height <- 352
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
  stage <- function(x, y, title, detail, colour, detail_size = 8.8) {
    label(x, y, title, 10, colour, "bold")
    label(x, y + 15, detail, detail_size)
  }

  # The oracle alone suffices. A graph enables the optional structural passes.
  label(234, 14, "Log-density and gradient oracle   (ℓ, ∇ℓ)   +   optional program graph",
        11, ink, "bold")
  path_line(c(234, 234), c(26, 49), tip = TRUE)
  label(242, 41, "With graph", align = "left")
  path_line(c(234, 18, 18), c(31, 31, 154), tip = TRUE)
  label(36, 41, "No graph", align = "left")

  # Only a declined Schur attempt leads to hierarchical non-centering.
  band(36, 52, 460, 124, "#F4F7FA", navy)
  label(48, 66, "LAYER 2", 8.5, navy, "bold", "left")
  label(98, 66, "White-box program analysis", 11, navy, "bold", "left")
  stage(80, 90, "Affine peeling", expression(italic(u) == italic(Az) + italic(b)), navy)
  path_line(c(119, 134), c(96, 96), navy, tip = TRUE)
  stage(201, 90, "Schur collapse (checked)", "Marginalize Gaussian block", navy)
  path_line(c(269, 314), c(96, 96), navy, tip = TRUE)
  label(291.5, 86, "If declined", 8.3, navy)
  stage(385, 90, "Hierarchical non-centering", "Acyclic scale–location bijection T₁", navy)
  path_line(c(201, 201), c(124, 154), tip = TRUE)
  path_line(c(385, 385, 201), c(124, 145, 145))
  label(193, 134, "2 gradients / call (symbolic diag.)", 8.4, navy, "italic", "right")

  # Scouting can select a specialized kernel before WALNUTS adaptation.
  band(8, 157, 460, 252, "#F3F8F6", teal)
  label(20, 171, "LAYER 1", 8.5, teal, "bold", "left")
  label(70, 171, "Black-box adaptive inference", 11, teal, "bold", "left")
  label(448, 171, "Plan fixed after warmup", 9, teal, "italic", "right")
  stage(76, 195, "Multi-start scouting", "Entropy-adjusted probe scores", teal, 8.2)
  path_line(c(133, 155), c(201, 201), teal, tip = TRUE)
  stage(234, 195, "Bounded WALNUTS warmup", "Fisher or block-plus-low-rank metric", teal)
  path_line(c(311, 333), c(201, 201), teal, tip = TRUE)
  stage(394, 195, "Frozen production", "Parallel chains (frozen plan)", teal, 8.4)
  path_line(c(76, 76, 150), c(220, 235, 235), teal, dashed = TRUE)
  label(234, 235, "Gaussian kernel or multi-chart bridge", 9, teal)
  path_line(c(318, 394, 394), c(235, 235, 228), teal, dashed = TRUE)
  path_line(c(394, 394), c(227, 220), teal, tip = TRUE)

  # The estimator may use variance reduction. The posterior batch never does.
  path_line(c(234, 234), c(252, 268))
  path_line(c(234, 111, 111), c(268, 268, 282), tip = TRUE)
  path_line(c(234, 345, 345), c(268, 268, 282), tip = TRUE)
  band(8, 285, 214, 344, "#F4F7FA", navy)
  label(111, 298, "DEFAULT", 8.5, navy, "bold")
  stage(111, 314, "Posterior sample batch", "MCMC + exact Schur lifts · No RQMC or antithetics", navy, 8.5)
  band(230, 285, 460, 344, "#FDF8EE", ochre)
  label(345, 298, "OPT-IN", 8.5, amber_text, "bold")
  stage(345, 314, "Integral estimate (optional log-Z)",
        "Frozen defensive RQMC + antithetics · Replicate MCSE", amber_text, 8.5)
}

local({
  script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  here <- if (length(script)) dirname(normalizePath(script[1])) else getwd()
  draw_architecture(file.path(here, "../../results/fig_architecture.pdf"))
})
