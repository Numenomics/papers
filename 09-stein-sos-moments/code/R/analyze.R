# Run from the paper directory with make analyze.
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(scales)
})

source("../shared/R/scholz_theme.R")
source("../shared/R/typst_tables.R")

# Keep the tracked SVGs and the standalone vector PDFs at the same size.
save_fig <- function(plot, name, height, width = 6.5) {
  path <- file.path(fig_dir, name)
  save_scholz_pdf(plot, paste0(path, ".pdf"), width, height)
  ggsave(paste0(path, ".svg"), plot, device = grDevices::svg,
         width = width, height = height, bg = "white")
}

series_scales <- function(colours) {
  i <- seq_along(colours)
  list(
    scale_colour_scholz_tol(NULL, values = colours),
    scale_shape_manual(NULL, values = SCHOLZ_SHAPES[i]),
    scale_linetype_manual(NULL, values = SCHOLZ_LINETYPES[i])
  )
}

width_scale <- function() {
  scale_y_log10(breaks = 10^(-5:0), labels = label_log())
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
    moment = ifelse(observable %in% c("E[x]", "E[x1]"), "Mean", "Second moment"),
    model = factor(target, names(target_labels),
                   c("Skewed", "Bimodal (1.8)", "Bimodal (10.9)", "Coupled"))
  )

p1 <- ggplot(df1_plot, aes(order, width, colour = model, shape = model, linetype = model)) +
  geom_line(linewidth = 0.6) +
  geom_point(size = 2.2) +
  facet_wrap(~moment) +
  scale_x_continuous(breaks = sort(unique(df1_plot$order))) +
  width_scale() +
  series_scales(SCHOLZ_TOL_MUTED[c(1, 3, 2, 6)]) +
  labs(x = "Relaxation order", y = "Enclosure width") +
  theme_scholz()

save_fig(p1, "fig1_convergence", height = 3.1)

# ---------------------------------------------------------------------------
# Figure 2: Multimodal trapping (Stein-SOS vs NUTS & Adaptive SMC)
# ---------------------------------------------------------------------------
t2_labels <- c(
  "1d_bimodal_moderate" = "1D Bimodal (barrier 1.8)",
  "1d_bimodal_deep"     = "1D Deep Bimodal (barrier 10.9)",
  "2d_bimodal_deep"     = "2D Deep Bimodal"
)

df2_plot <- exp2 %>%
  mutate(
    model = factor(target, names(t2_labels), c("1D, barrier 1.8", "1D, barrier 10.9", "2D, deep wells")),
    moment = ifelse(observable == "E[x1]", "Mean", "Second moment"),
    method = factor(method, c("NUTS (local init)", "NUTS (diffuse init)", "Adaptive SMC", "Stein-SOS"),
                    c("NUTS, local", "NUTS, diffuse", "Adaptive SMC", "Stein-SOS")),
    status = ifelse(lo <= truth & truth <= hi, "Includes reference", "Excludes reference")
  )

p2 <- ggplot(df2_plot, aes(estimate, method)) +
  geom_vline(data = distinct(df2_plot, model, moment, truth), aes(xintercept = truth),
             linetype = "dotted", linewidth = 0.6, colour = "#2B2B2B") +
  geom_pointrange(aes(xmin = lo, xmax = hi, colour = status, shape = status),
                  orientation = "y", linewidth = 0.65, size = 0.45) +
  facet_wrap(vars(model, moment), ncol = 2, scales = "free_x", labeller = label_wrap_gen(40, multi_line = FALSE)) +
  scale_colour_scholz_tol(NULL, values = SCHOLZ_TOL_MUTED[c(9, 1)]) +
  scale_shape_manual(NULL, values = SCHOLZ_SHAPES[c(2, 1)]) +
  labs(x = "Posterior moment", y = NULL) +
  theme_scholz() +
  theme(panel.grid.minor = element_blank())

save_fig(p2, "fig2_multimodal_trapping", height = 4.5)

# ---------------------------------------------------------------------------
# Figure 3: Non-polynomial potential transfer (Theorem 5)
# ---------------------------------------------------------------------------
t3_labels <- c(
  "2d_bayesian_logistic" = "2D Bayesian Logistic Regression",
  "2d_student_t_trig"    = "2D Student-t + Trigonometric"
)

# The two widths nearly coincide with their components in some fits.
# Compare the widths before and after transfer for all three observables.
df3_plot <- exp3 %>%
  mutate(
    model = factor(target, names(t3_labels), c("Logistic regression", "Student-t and cosine")),
    moment = factor(observable, c("E[x1]", "E[x2]", "E[x1^2]"),
                    c("Mean of X₁", "Mean of X₂", "Second moment of X₁"))
  ) %>%
  pivot_longer(c(surrogate_width, cert_width), names_to = "stage", values_to = "width") %>%
  mutate(stage = factor(stage, c("surrogate_width", "cert_width"),
                        c("Surrogate", "After transfer")))

p3 <- ggplot(df3_plot, aes(poly_deg, width, colour = stage, shape = stage, linetype = stage)) +
  geom_line(linewidth = 0.6) +
  geom_point(size = 2.2) +
  facet_grid(model ~ moment) +
  scale_x_continuous(breaks = c(2, 4, 6), expand = expansion(mult = 0.09)) +
  width_scale() +
  series_scales(SCHOLZ_TOL_MUTED[c(3, 6)]) +
  labs(x = "Surrogate degree", y = "Enclosure width") +
  theme_scholz() +
  theme(strip.text.y = element_text(size = 8.5))

save_fig(p3, "fig3_nonpoly_transfer", height = 4.1)

# ---------------------------------------------------------------------------
# Figure 4: Chordal clique sparsity scaling (Theorem 4)
# ---------------------------------------------------------------------------
# Dense sizes are combinatorial counts, including dimensions with no dense solve.
chains <- exp4 %>% filter(mode == "Chordal-Sparse", order == 4)
df4_plot <- bind_rows(
  transmute(chains, dim, formulation = "Edge cliques", moments = n_moments, side = max_block_size),
  transmute(chains, dim, formulation = "Dense", moments = dense_moments, side = dense_max_block_size)
) %>%
  pivot_longer(c(moments, side), names_to = "quantity", values_to = "count") %>%
  mutate(quantity = factor(quantity, c("side", "moments"),
                           c("Largest block side", "Number of moments")))

p4 <- ggplot(df4_plot, aes(dim, count, colour = formulation, shape = formulation, linetype = formulation)) +
  geom_line(linewidth = 0.6) +
  geom_point(size = 2.2) +
  facet_wrap(~quantity) +
  scale_y_log10(breaks = c(15, 100, 1000, 10000, 50000), labels = label_comma()) +
  scale_x_continuous(breaks = chains$dim) +
  series_scales(SCHOLZ_TOL_MUTED[c(6, 3)]) +
  labs(x = "Chain length", y = "Count") +
  theme_scholz()

save_fig(p4, "fig4_chordal_scaling", height = 2.8)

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
  col_names = c("Target", "Method", "Ref.", "Interval / Enclosure", "Abs. Err.", "R-hat", "Time", "Contains"),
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
  col_names = c("d", "Mode", "Moments (Sp/Dn)", "Max Blk (Sp/Dn)", "Ref.", "Certified Enclosure", "Width", "Time"),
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

# Center each enclosure on its quadrature reference to compare grid rules.
df5_plot <- exp5 %>%
  filter(target %in% names(t5_labels)[1:2]) %>%
  mutate(
    model = factor(target, names(t5_labels)[1:2], c("Skewed, order 8", "Bimodal (1.8), order 10")),
    rule = ifelse(startsWith(grid_type, "uniform"), "Uniform", "Adaptive"),
    cells = factor(n_grid - 1),
    grid = factor(paste(rule, cells), c("Adaptive 20", "Uniform 40", "Uniform 20", "Uniform 10")),
    lower = log_z_lo - log_z_true,
    upper = log_z_hi - log_z_true
  )

p5 <- ggplot(df5_plot, aes((lower + upper) / 2, grid, colour = cells, shape = cells)) +
  geom_vline(xintercept = 0, linetype = "dotted", colour = "#2B2B2B", linewidth = 0.6) +
  geom_pointrange(aes(xmin = lower, xmax = upper), orientation = "y", linewidth = 0.7, size = 0.45) +
  facet_wrap(~model) +
  scale_colour_manual(values = scholz_batlow(7)[c(1, 3, 5)]) +
  scale_shape_manual(values = SCHOLZ_SHAPES[1:3]) +
  scale_x_continuous(breaks = c(-0.02, 0, 0.02)) +
  labs(x = "Log normalizer minus quadrature reference (nats)", y = NULL) +
  theme_scholz(legend_position = "none") +
  theme(panel.grid.minor = element_blank())

save_fig(p5, "fig5_certified_logz", height = 2.05)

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
  col_names = c("Target", "Grid", "r", "Certified [log Z_lo, log Z_hi]", "Ref.", "Width", "delta_V", "Time"),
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
  col_names = c("Unbounded Target (R^d)", "Obs.", "d / r", "delta_W", "Certified Enclosure", "Ref.", "Width", "Time"),
  align = c("left", "left", "right", "right", "right", "right", "right", "right")
)

cat("R analysis complete: 5 figures and 6 Typst tables written.\n")
