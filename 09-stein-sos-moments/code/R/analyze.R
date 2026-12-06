# R analysis pipeline for Paper 9:
# Sampling-Free Certified Global Posterior Inference via Stein-Constrained
# Lasserre Moment-SOS Hierarchies.
#
# Reads CSV outputs from results/data/ and emits publication vector figures
# (SVG + PDF) to results/figures/ and Typst tables to results/tables/.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(scales)
})

source("../shared/R/theme_numenomics.R")
source("../shared/R/typst_tables.R")

# Use built-in Cairo SVG device (avoids requiring optional svglite package)
save_fig <- function(plot, path_no_ext, width = 6.2, height = 3.6) {
  dir.create(dirname(path_no_ext), recursive = TRUE, showWarnings = FALSE)
  ggsave(paste0(path_no_ext, ".pdf"), plot = plot, width = width, height = height, units = "in", device = cairo_pdf)
  ggsave(paste0(path_no_ext, ".svg"), plot = plot, width = width, height = height, units = "in", device = grDevices::svg)
  invisible(paste0(path_no_ext, ".svg"))
}

# Exact rational comparison between a decimal string and an IEEE-754 binary64 double
.bigint_trim <- function(a) {
  n <- length(a)
  while (n > 1L && a[n] == 0) n <- n - 1L
  a[seq_len(n)]
}

.bigint_from_int <- function(n) {
  if (n == 0) return(0)
  base <- 1e7
  d <- numeric(0)
  while (n > 0) {
    rem <- n %% base
    d <- c(d, rem)
    n <- (n - rem) / base
  }
  d
}

.bigint_from_dec_digits <- function(digits_str) {
  digits_str <- sub("^0+", "", digits_str)
  if (!nzchar(digits_str)) return(0)
  len <- nchar(digits_str)
  out <- numeric(0)
  pos <- len
  while (pos > 0L) {
    start <- max(1L, pos - 6L)
    out <- c(out, as.numeric(substr(digits_str, start, pos)))
    pos <- start - 1L
  }
  .bigint_trim(out)
}

.bigint_mul_small <- function(a, factor) {
  if (length(a) == 1L && a[1] == 0) return(0)
  base <- 1e7
  carry <- 0
  out <- numeric(length(a))
  for (i in seq_along(a)) {
    v <- a[i] * factor + carry
    rem <- v %% base
    out[i] <- rem
    carry <- (v - rem) / base
  }
  while (carry > 0) {
    rem <- carry %% base
    out <- c(out, rem)
    carry <- (carry - rem) / base
  }
  .bigint_trim(out)
}

.bigint_mul_pow2 <- function(a, p) {
  while (p >= 20L) {
    a <- .bigint_mul_small(a, 1048576)
    p <- p - 20L
  }
  if (p > 0L) a <- .bigint_mul_small(a, 2^p)
  a
}

.bigint_mul_pow10 <- function(a, d) {
  while (d >= 6L) {
    a <- .bigint_mul_small(a, 1000000)
    d <- d - 6L
  }
  if (d > 0L) a <- .bigint_mul_small(a, 10^d)
  a
}

.bigint_cmp <- function(a, b) {
  a <- .bigint_trim(a)
  b <- .bigint_trim(b)
  if (length(a) != length(b)) return(if (length(a) < length(b)) -1L else 1L)
  for (i in rev(seq_along(a))) {
    if (a[i] != b[i]) return(if (a[i] < b[i]) -1L else 1L)
  }
  0L
}

.double_to_exact_dyadic <- function(x) {
  stopifnot(is.finite(x), x > 0)
  k <- floor(log2(x))
  while (x < 2^k) k <- k - 1
  while (x >= 2^(k + 1)) k <- k + 1
  e <- max(k - 52, -1074)
  s <- -e
  m <- x
  while (s > 512) {
    m <- m * 2^512
    s <- s - 512
  }
  while (s < -512) {
    m <- m * 2^(-512)
    s <- s + 512
  }
  m <- m * 2^s
  stopifnot(m == floor(m), m > 0)
  list(mantissa = m, exp2 = as.integer(e))
}

cmp_decimal_str_to_double <- function(s, x) {
  stopifnot(length(s) == 1L, length(x) == 1L, is.finite(x))
  s_clean <- trimws(s)
  neg <- startsWith(s_clean, "-")
  if (neg || startsWith(s_clean, "+")) {
    s_clean <- substr(s_clean, 2L, nchar(s_clean))
  }
  parts <- strsplit(s_clean, ".", fixed = TRUE)[[1]]
  stopifnot(length(parts) %in% c(1L, 2L))
  int_part <- parts[1]
  frac_part <- if (length(parts) == 2L) parts[2] else ""
  d <- nchar(frac_part)
  m_big <- .bigint_from_dec_digits(paste0(int_part, frac_part))

  if (length(m_big) == 1L && m_big[1] == 0) {
    return(if (x > 0) -1L else if (x < 0) 1L else 0L)
  }
  if (neg && x >= 0) return(-1L)
  if (!neg && x <= 0) return(1L)

  dy <- .double_to_exact_dyadic(abs(x))
  M_big <- .bigint_from_int(dy$mantissa)
  e <- dy$exp2
  if (e >= 0L) {
    lhs <- m_big
    rhs <- .bigint_mul_pow10(.bigint_mul_pow2(M_big, e), d)
  } else {
    lhs <- .bigint_mul_pow2(m_big, -e)
    rhs <- .bigint_mul_pow10(M_big, d)
  }
  cmp <- .bigint_cmp(lhs, rhs)
  if (neg) -cmp else cmp
}

# Strict outward decimal rounding helpers for certified intervals (exact rational check)
fmt_interval_outward <- function(lo, hi, digits = 4, signed = FALSE) {
  stopifnot(length(lo) == length(hi), all(is.finite(lo)), all(is.finite(hi)), all(lo <= hi))
  scale <- 10^digits
  fmt_one <- if (signed) paste0("%+.", digits, "f") else paste0("%.", digits, "f")

  n_lo <- floor(lo * scale)
  s_lo <- sprintf(fmt_one, n_lo / scale)
  for (i in seq_along(lo)) {
    while (cmp_decimal_str_to_double(s_lo[i], lo[i]) > 0L) {
      n_lo[i] <- n_lo[i] - 1
      s_lo[i] <- sprintf(fmt_one, n_lo[i] / scale)
    }
  }

  n_hi <- ceiling(hi * scale)
  s_hi <- sprintf(fmt_one, n_hi / scale)
  for (i in seq_along(hi)) {
    while (cmp_decimal_str_to_double(s_hi[i], hi[i]) < 0L) {
      n_hi[i] <- n_hi[i] + 1
      s_hi[i] <- sprintf(fmt_one, n_hi[i] / scale)
    }
  }

  res <- paste0("[", s_lo, ", ", s_hi, "]")
  # Automated exact-rational publication check: verify displayed decimal endpoints
  # enclose exact binary64 source values [lo, hi] without float round-trip masking
  cmp_lo <- mapply(cmp_decimal_str_to_double, s_lo, lo)
  cmp_hi <- mapply(cmp_decimal_str_to_double, s_hi, hi)
  stopifnot(all(cmp_lo <= 0L), all(cmp_hi >= 0L))
  res
}

data_dir <- "results/data"
fig_dir  <- "results/figures"
tab_dir  <- "results/tables"
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tab_dir, recursive = TRUE, showWarnings = FALSE)

exp1 <- read.csv(file.path(data_dir, "exp1_convergence.csv"), stringsAsFactors = FALSE)
exp2 <- read.csv(file.path(data_dir, "exp2_mcmc_comparison.csv"), stringsAsFactors = FALSE)
exp3 <- read.csv(file.path(data_dir, "exp3_nonpoly_transfer.csv"), stringsAsFactors = FALSE)
exp4 <- read.csv(file.path(data_dir, "exp4_chordal_scaling.csv"), stringsAsFactors = FALSE)
exp5 <- read.csv(file.path(data_dir, "exp5_certified_logz.csv"), stringsAsFactors = FALSE)
exp6 <- read.csv(file.path(data_dir, "exp6_unbounded_student_t.csv"), stringsAsFactors = FALSE)

# ---------------------------------------------------------------------------
# Figure 1: Certified interval width vs relaxation order r
# ---------------------------------------------------------------------------
target_labels <- c(
  "1d_skewed_quartic"   = "1D Skewed Quartic",
  "1d_bimodal_moderate" = "1D Bimodal (barrier = 1.8)",
  "1d_bimodal_deep"     = "1D Deep Bimodal (barrier = 10.9)",
  "2d_coupled_quartic"  = "2D Coupled Quartic"
)

df1_plot <- exp1 %>%
  filter(observable %in% c("E[x]", "E[x^2]", "E[x1]", "E[x1^2]")) %>%
  mutate(
    obs_group = ifelse(observable %in% c("E[x]", "E[x1]"), "First moment E[x_1]", "Second moment E[x_1^2]"),
    target_label = factor(target_labels[target], levels = unname(target_labels))
  )

p1 <- ggplot(df1_plot, aes(x = order, y = width, color = target_label, shape = target_label)) +
  geom_line(linewidth = 0.85) +
  geom_point(size = 2.3) +
  facet_wrap(~ obs_group, ncol = 2) +
  scale_y_log10(
    breaks = 10^(-5:1),
    labels = trans_format("log10", math_format(10^.x))
  ) +
  scale_x_continuous(breaks = c(2, 3, 4, 5, 6, 8, 10)) +
  scale_color_manual(values = c(
    "1D Skewed Quartic"                = unname(numenomics_palette["primary"]),
    "1D Bimodal (barrier = 1.8)"       = unname(numenomics_palette["teal"]),
    "1D Deep Bimodal (barrier = 10.9)" = unname(numenomics_palette["accent"]),
    "2D Coupled Quartic"               = unname(numenomics_palette["purple"])
  )) +
  labs(
    title = "Certified Enclosure Width vs. Lasserre Relaxation Order r",
    subtitle = "A posteriori verified dual SOS bounds (0 containment violations across all targets and orders)",
    x = "Relaxation order r",
    y = "Certified interval width (log scale)",
    color = "Target posterior",
    shape = "Target posterior"
  ) +
  theme_numenomics(base_size = 9.5) +
  guides(color = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

save_fig(p1, file.path(fig_dir, "fig1_convergence"), width = 6.5, height = 3.7)

# ---------------------------------------------------------------------------
# Figure 2: Multimodal trapping (Stein-SOS vs NUTS & Adaptive SMC)
# ---------------------------------------------------------------------------
t2_labels <- c(
  "1d_bimodal_moderate" = "1D Bimodal (barrier 1.8)",
  "1d_bimodal_deep"     = "1D Deep Bimodal (barrier 10.9)",
  "2d_bimodal_deep"     = "2D Deep Bimodal"
)

method_levels <- c("Stein-SOS", "Adaptive SMC", "NUTS (diffuse init)", "NUTS (local init)")

df2_plot <- exp2 %>%
  mutate(
    target_label = factor(t2_labels[target], levels = unname(t2_labels)),
    method = factor(method, levels = rev(method_levels)),
    status = ifelse(contains_truth == "True" | contains_truth == TRUE, "Contains truth", "Misses truth"),
    obs_label = ifelse(observable == "E[x1]", "First moment E[x_1]", "Second moment E[x_1^2]")
  )

p2 <- ggplot(df2_plot, aes(y = method, x = estimate, xmin = lo, xmax = hi, color = status)) +
  geom_vline(aes(xintercept = truth), linetype = "dashed", color = "#222222", linewidth = 0.55) +
  geom_errorbar(width = 0.25, linewidth = 0.85, orientation = "y") +
  geom_point(size = 2.0) +
  facet_grid(target_label ~ obs_label, scales = "free_x") +
  scale_color_manual(values = c(
    "Contains truth" = unname(numenomics_palette["teal"]),
    "Misses truth"   = unname(numenomics_palette["accent"])
  )) +
  labs(
    title = "Global Containment vs. Multimodal Trapping",
    subtitle = "Dashed vertical line marks high-precision quadrature reference; Stein-SOS shows certified enclosure, MCMC/SMC show 95% MC intervals",
    x = "Posterior expectation estimate / enclosure",
    y = NULL,
    color = "Truth containment"
  ) +
  theme_numenomics(base_size = 9)

save_fig(p2, file.path(fig_dir, "fig2_multimodal_trapping"), width = 6.5, height = 4.4)

# ---------------------------------------------------------------------------
# Figure 3: Non-polynomial potential transfer (Theorem 5)
# ---------------------------------------------------------------------------
t3_labels <- c(
  "2d_bayesian_logistic" = "2D Bayesian Logistic Regression",
  "2d_student_t_trig"    = "2D Student-t + Trigonometric"
)

df3_plot <- exp3 %>%
  filter(observable == "E[x1]") %>%
  mutate(
    target_label = factor(t3_labels[target], levels = unname(t3_labels)),
    transfer_width = 2.0 * transfer_shift
  ) %>%
  select(target_label, poly_deg, surrogate_width, transfer_width, cert_width, delta_v) %>%
  pivot_longer(
    cols = c(surrogate_width, transfer_width, cert_width),
    names_to = "component",
    values_to = "value"
  ) %>%
  mutate(
    component = factor(
      component,
      levels = c("cert_width", "transfer_width", "surrogate_width"),
      labels = c("Total certified width", "Transfer inflation 2*osc(f)*tanh(delta_V/2)", "Surrogate SDP width")
    )
  )

p3 <- ggplot(df3_plot, aes(x = poly_deg, y = value, color = component, linetype = component, shape = component)) +
  geom_line(linewidth = 0.85) +
  geom_point(size = 2.4) +
  facet_wrap(~ target_label, ncol = 2) +
  scale_x_continuous(breaks = c(2, 4, 6)) +
  scale_y_log10(
    breaks = 10^(-4:1),
    labels = trans_format("log10", math_format(10^.x))
  ) +
  scale_color_manual(values = c(
    "Total certified width"                       = unname(numenomics_palette["primary"]),
    "Transfer inflation 2*osc(f)*tanh(delta_V/2)" = unname(numenomics_palette["accent"]),
    "Surrogate SDP width"                         = unname(numenomics_palette["teal"])
  )) +
  labs(
    title = "Certified Non-Polynomial Transfer Decomposition (Theorem 5)",
    subtitle = "Outward-rounded interval sup-norm bound delta_V vs. surrogate polynomial degree for E[x_1]",
    x = "Polynomial surrogate degree d_Vhat",
    y = "Interval width (log scale)",
    color = "Width component",
    linetype = "Width component",
    shape = "Width component"
  ) +
  theme_numenomics(base_size = 9.5) +
  guides(color = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

save_fig(p3, file.path(fig_dir, "fig3_nonpoly_transfer"), width = 6.5, height = 3.6)

# ---------------------------------------------------------------------------
# Figure 4: Chordal clique sparsity scaling (Theorem 4)
# ---------------------------------------------------------------------------
df4_sp <- exp4 %>%
  filter(mode == "Chordal-Sparse", order == 4)

df4_blk <- df4_sp %>%
  select(dim, `Chordal-Sparse` = max_block_size, `Dense (analytical)` = dense_max_block_size) %>%
  pivot_longer(cols = c(`Chordal-Sparse`, `Dense (analytical)`), names_to = "formulation", values_to = "block_size")

p4a <- ggplot(df4_blk, aes(x = dim, y = block_size, color = formulation, shape = formulation)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.5) +
  scale_y_log10(breaks = c(10, 15, 50, 100, 500, 1000)) +
  scale_x_continuous(breaks = c(2, 4, 6, 8, 10)) +
  scale_color_manual(values = c(
    "Chordal-Sparse"     = unname(numenomics_palette["teal"]),
    "Dense (analytical)" = unname(numenomics_palette["accent"])
  )) +
  labs(
    title = "Chordal Clique Scaling at Relaxation Order r = 4 (Theorem 4)",
    subtitle = "Maximal PSD block size stays constant (15 x 15) on sparse chains up to d = 10 vs. 1,001 x 1,001 dense",
    x = "Dimension d",
    y = "Max PSD block dimension (log scale)",
    color = "Formulation",
    shape = "Formulation"
  ) +
  theme_numenomics(base_size = 9.5)

save_fig(p4a, file.path(fig_dir, "fig4_chordal_scaling"), width = 6.2, height = 3.5)

# ---------------------------------------------------------------------------
# Typst Table 1: Convergence & Dual SOS Certification (Experiment 1)
# ---------------------------------------------------------------------------
tab1_df <- exp1 %>%
  filter(
    (target == "1d_skewed_quartic"   & observable == "E[x]"  & order %in% c(3, 5, 8, 10)) |
    (target == "1d_bimodal_moderate" & observable == "E[x]"  & order %in% c(4, 6, 8, 10)) |
    (target == "1d_bimodal_deep"     & observable == "E[x^2]" & order %in% c(4, 6, 10)) |
    (target == "2d_coupled_quartic"  & observable == "E[x1]" & order %in% c(3, 4, 5, 6))
  ) %>%
  mutate(
    Target = target_labels[target],
    Obs = observable,
    r = as.character(order),
    Truth = sprintf("%.5f", truth),
    Enclosure = fmt_interval_outward(cert_lo, cert_hi, digits = 5, signed = FALSE),
    Width = sprintf("%.2e", width),
    Res = sprintf("%.1e", residual_l1),
    Time = sprintf("%.3fs", solve_time_sec)
  ) %>%
  select(Target, Obs, r, Truth, Enclosure, Width, Res, Time)

write_typst_table(
  tab1_df,
  file.path(tab_dir, "tab1_convergence.typ"),
  col_names = c("Target", "Obs.", "r", "Ref. Value", "Verified Dual Enclosure", "Width", "||r||_1", "Time"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Typst Table 2: Multimodal Trapping Comparison (Experiment 2)
# ---------------------------------------------------------------------------
tab2_df <- exp2 %>%
  filter(observable == "E[x1]") %>%
  mutate(
    Target = t2_labels[target],
    Method = method,
    Truth = sprintf("%+.4f", truth),
    Interval = fmt_interval_outward(lo, hi, digits = 4, signed = TRUE),
    AbsErr = sprintf("%.4f", abs_error),
    Rhat = ifelse(grepl("NUTS", method), sprintf("%.3f", rhat), "--"),
    Time = sprintf("%.2fs", runtime_sec),
    Valid = ifelse(contains_truth == "True" | contains_truth == TRUE, "Yes", "No")
  ) %>%
  select(Target, Method, Truth, Interval, AbsErr, Rhat, Time, Valid)

write_typst_table(
  tab2_df,
  file.path(tab_dir, "tab2_mcmc_comparison.typ"),
  col_names = c("Target", "Method", "Truth", "Interval / Enclosure", "Abs. Err.", "R-hat", "Time", "Contains"),
  align = c("left", "left", "right", "right", "right", "right", "right", "center")
)

# ---------------------------------------------------------------------------
# Typst Table 3: Non-Polynomial Certified Transfer (Experiment 3)
# ---------------------------------------------------------------------------
tab3_df <- exp3 %>%
  filter(observable == "E[x1]") %>%
  mutate(
    Target = t3_labels[target],
    Deg = as.character(poly_deg),
    r = as.character(order),
    DeltaV = sprintf("%.3e", delta_v),
    SurrW = sprintf("%.2e", surrogate_width),
    CertInt = fmt_interval_outward(cert_lo, cert_hi, digits = 4, signed = FALSE),
    CertW = sprintf("%.3e", cert_width),
    Time = sprintf("%.2fs", cert_time_sec + sdp_time_sec)
  ) %>%
  select(Target, Deg, r, DeltaV, SurrW, CertInt, CertW, Time)

write_typst_table(
  tab3_df,
  file.path(tab_dir, "tab3_nonpoly_transfer.typ"),
  col_names = c("Non-Poly Target", "Deg.", "r", "delta_V", "Surr. Width", "Certified Enclosure (E[x1])", "Total Width", "Time"),
  align = c("left", "right", "right", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Typst Table 4: Chordal Clique Scaling (Experiment 4)
# ---------------------------------------------------------------------------
tab4_df <- exp4 %>%
  filter(order == 4) %>%
  mutate(
    Dim = as.character(dim),
    Mode = mode,
    Moments = sprintf("%d / %d", n_moments, dense_moments),
    MaxBlk = sprintf("%d / %d", max_block_size, dense_max_block_size),
    Truth = sprintf("%+.4f", truth),
    Enclosure = fmt_interval_outward(cert_lo, cert_hi, digits = 4, signed = TRUE),
    Width = sprintf("%.3e", width),
    Time = sprintf("%.2fs", solve_time_sec)
  ) %>%
  select(Dim, Mode, Moments, MaxBlk, Truth, Enclosure, Width, Time)

write_typst_table(
  tab4_df,
  file.path(tab_dir, "tab4_chordal_scaling.typ"),
  col_names = c("d", "Mode", "Moments (Sp/Dn)", "Max Blk (Sp/Dn)", "Truth", "Certified Enclosure", "Width", "Time"),
  align = c("right", "left", "right", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Figure 5: Certified log Z via Dual-SOS Thermodynamic Integration (Exp 5)
# ---------------------------------------------------------------------------
t5_labels <- c(
  "1d_skewed_quartic"    = "1D Skewed Quartic",
  "1d_bimodal_moderate"  = "1D Bimodal (barrier 1.8)",
  "1d_bimodal_deep"      = "1D Deep Bimodal (barrier 10.9)",
  "2d_coupled_quartic"   = "2D Coupled Quartic",
  "2d_bayesian_logistic" = "2D Logistic Reg. (non-poly)"
)

df5_conv <- exp5 %>%
  filter(grepl("^uniform", grid_type), target %in% c("1d_skewed_quartic", "1d_bimodal_moderate")) %>%
  mutate(
    M = n_grid - 1,
    target_label = factor(t5_labels[target], levels = unname(t5_labels))
  )

p5 <- ggplot(df5_conv, aes(x = M, y = width, color = target_label, shape = target_label)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.6) +
  scale_x_log10(breaks = c(10, 20, 40)) +
  scale_y_log10(
    breaks = c(0.005, 0.01, 0.02, 0.05, 0.1),
    labels = c("0.005", "0.01", "0.02", "0.05", "0.10")
  ) +
  scale_color_manual(values = c(
    "1D Skewed Quartic"        = unname(numenomics_palette["primary"]),
    "1D Bimodal (barrier 1.8)" = unname(numenomics_palette["teal"])
  )) +
  labs(
    title = "Certified log Z Enclosure Width vs. Tempering Grid Size M",
    subtitle = "Monotone-envelope Riemann sums yield O(1/M) discretization contraction with 0 containment violations",
    x = "Number of tempering intervals M (log scale)",
    y = "Certified log Z width (nats, log scale)",
    color = "Target posterior",
    shape = "Target posterior"
  ) +
  theme_numenomics(base_size = 9.5)

save_fig(p5, file.path(fig_dir, "fig5_certified_logz"), width = 6.2, height = 3.4)

# ---------------------------------------------------------------------------
# Typst Table 5: Sampling-Free Certified log Z (Experiment 5)
# ---------------------------------------------------------------------------
tab5_df <- exp5 %>%
  filter(
    (target == "1d_skewed_quartic"    & grid_type %in% c("uniform(M=10)", "uniform(M=40)")) |
    (target == "1d_bimodal_moderate"  & grid_type %in% c("uniform(M=10)", "uniform(M=40)")) |
    (target == "1d_bimodal_deep"      & grid_type == "adaptive(M=30)") |
    (target == "2d_coupled_quartic"   & grid_type == "adaptive(M=16)") |
    (target == "2d_bayesian_logistic" & order %in% c(4, 5))
  ) %>%
  mutate(
    Target = t5_labels[target],
    Grid = grid_type,
    r = as.character(order),
    Enclosure = fmt_interval_outward(log_z_lo, log_z_hi, digits = 4, signed = TRUE),
    Truth = sprintf("%+.4f", log_z_true),
    Width = sprintf("%.4f", width),
    DeltaV = ifelse(delta_v > 0, sprintf("%.4f", delta_v), "0"),
    Time = sprintf("%.2fs", total_time_sec)
  ) %>%
  select(Target, Grid, r, Enclosure, Truth, Width, DeltaV, Time)

write_typst_table(
  tab5_df,
  file.path(tab_dir, "tab5_certified_logz.typ"),
  col_names = c("Target", "Grid", "r", "Certified [log Z_lo, log Z_hi]", "Truth", "Width", "delta_V", "Time"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right")
)

# ---------------------------------------------------------------------------
# Typst Table 6: Zero-Truncation Unbounded R^d Student-t Certification (Exp 6)
# ---------------------------------------------------------------------------
t6_labels <- c(
  "1d_student_t3"         = "1D Student-t3(0.7, 1.2)",
  "1d_bimodal_t3_mix"     = "1D Bimodal t3 Mix",
  "2d_coupled_student_t3" = "2D Coupled Student-t3"
)

tab6_df <- exp6 %>%
  filter(
    (target == "1d_student_t3"         & deg_surr == 8) |
    (target == "1d_bimodal_t3_mix"     & deg_surr == 10 & observable == "E[X]") |
    (target == "1d_bimodal_t3_mix"     & deg_surr == 10 & observable == "E[U] (raw)") |
    (target == "2d_coupled_student_t3" & deg_surr == 8)
  ) %>%
  mutate(
    Target = t6_labels[target],
    Obs = observable,
    DegR = sprintf("%d / %d", deg_surr, order),
    DeltaW = sprintf("%.4f", delta_w),
    Enclosure = fmt_interval_outward(cert_lo, cert_hi, digits = 4, signed = TRUE),
    Truth = sprintf("%+.4f", truth),
    Width = sprintf("%.4f", width),
    Time = sprintf("%.2fs", time_sec)
  ) %>%
  select(Target, Obs, DegR, DeltaW, Enclosure, Truth, Width, Time)

write_typst_table(
  tab6_df,
  file.path(tab_dir, "tab6_unbounded_student_t.typ"),
  col_names = c("Unbounded Target (R^d)", "Obs.", "d / r", "delta_W", "Certified Enclosure", "Truth", "Width", "Time"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right")
)

cat("R analysis complete: 5 figures and 6 Typst tables written.\n")
