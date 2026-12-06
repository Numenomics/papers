"""
Core-Shell 1D-Factorized Non-Gaussian Prior CROWN-OS* (Laplace & Student-t).

Extends CROWN-OS* beyond Gaussian priors while keeping CROWN strictly on the
log-likelihood o(theta) and integrating p_0(theta_j) * exp(a_j theta_j) in
1D-factorized closed form at O(M * d) cost:
  - Laplace prior: log p_0(t) = -log(2b) - |t - mu|/b is exactly piecewise
    linear with 1 breakpoint at t = mu (zero integration gap, exact 2-segment
    truncated-exponential sampling).
  - Student-t(nu) prior: log p_0(t) is strictly concave on |t - mu| <= s*sqrt(nu)
    and strictly convex outside. Splitting at +/- s*sqrt(nu) plus M sinh-spaced
    breakpoints yields exact tangent/secant piecewise-linear upper and lower
    bounds on log p_0(t), bracketing int p_0(t) exp(a_j t) dt in closed form
    with rejection-free 1D mixture-of-truncated-exponentials sampling.
  - Exact Core-Shell initialization partitions [-R_outer, R_outer]^d into 1 core
    box [-R_core, R_core]^d plus 2d disjoint outer slabs, paired with exact
    heavy-tailed exterior slab sampling on R^d \\ [-R_outer, R_outer]^d.
  - Damped fixed-point box-tangent optimization for log-concave likelihoods
    prevents exponential tilt blowup on wide heavy-tail boxes while preserving
    100% global soundness at every iterate.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy import special as sp_special
from scipy import stats as sp_stats

import crown_os_star as cos


# =============================================================================
# 1. Exact Closed-Form 1D Truncated Exponential Primitives
# =============================================================================


def _log_sinh_over_x_np(x: np.ndarray) -> np.ndarray:
    """Numerically exact log(sinh(x) / x) for all x in (-inf, inf), zero overflow."""
    ax = np.abs(x)
    small = ax < 1e-3
    x2 = x * x
    taylor = x2 / 6.0 - (x2 * x2) / 180.0 + (x2 * x2 * x2) / 2835.0
    ax_s = np.where(small, 1.0, ax)
    exact = ax_s + np.log1p(-np.exp(-2.0 * ax_s)) - np.log(2.0 * ax_s)
    return np.where(small, taylor, exact)


def _seg_log_int_and_moments_np(
    t0: np.ndarray,
    t1: np.ndarray,
    prior_slope: np.ndarray,
    prior_val0: np.ndarray,
    a_tilt: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact log int_{t0}^{t1} exp(prior_val0 + prior_slope * (t - t0) + a_tilt * t) dt,
    plus E[t] and E[t^2] under the normalized truncated exponential on [t0, t1].
    Anchored at t = t0 so large prior_slope * t0 products never cancel.
    """
    w = np.maximum(t1 - t0, 1e-300)
    m = 0.5 * (t0 + t1)
    h = 0.5 * w
    tot_slope = prior_slope + a_tilt
    x = tot_slope * h
    ax = np.abs(x)
    small = ax < 1e-3
    x2 = x * x

    # Value of exponent at midpoint m = t0 + h: prior_val0 + a_tilt * t0 + tot_slope * h
    log_int = (prior_val0 + a_tilt * t0) + x + np.log(w) + _log_sinh_over_x_np(x)

    L_small = x / 3.0 - (x * x2) / 45.0 + (2.0 * x * x2 * x2) / 945.0
    ax_s = np.where(small, 1.0, ax)
    e2 = np.exp(-2.0 * ax_s)
    coth_ax = (1.0 + e2) / (1.0 - e2)
    L_val = np.where(small, L_small, np.sign(x) * (coth_ax - 1.0 / ax_s))
    mean = m + h * L_val

    v_small = (1.0 / 3.0) - x2 / 15.0 + (2.0 * x2 * x2) / 189.0
    v_large = 1.0 / (ax_s * ax_s) - 4.0 * e2 / ((1.0 - e2) ** 2)
    var = (h * h) * np.maximum(0.0, np.where(small, v_small, v_large))
    return log_int, mean, mean * mean + var


def sample_tilted_lebesgue_box_np(
    l: np.ndarray, u: np.ndarray, a: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """
    Exact inverse-CDF sampling from p(x) proportional to exp(a_j x_j) on [l_j, u_j].
    Uses a 4th-order Taylor expansion of (1/aw)*log(1 + u*(exp(aw)-1)) for |aw| < 1e-4
    (truncation error < 1e-18 << eps_mach), avoiding uniform-fallback bias for 0 < |aw| < 1e-7.
    Shapes: l, u, a: (M, d).
    """
    u_uni = rng.uniform(0.0, 1.0, size=l.shape)
    w = u - l
    aw = a * w
    small = np.abs(aw) < 1e-4

    pos = a > 0.0
    a_safe = np.where(small, 1.0, a)
    aw_pos = np.where(pos & (~small), aw, 1.0)
    aw_neg = np.where((~pos) & (~small), aw, -1.0)

    x_pos = u + np.log1p((u_uni - 1.0) * (-np.expm1(-aw_pos))) / a_safe
    x_neg = l + np.log1p(-u_uni * (-np.expm1(aw_neg))) / a_safe

    # Exact 4-term Taylor expansion of y = (1/aw)*log(1 + u*(exp(aw)-1)) for |aw| < 1e-4:
    # y = u + 0.5*u*(1-u)*aw + (1/6)*u*(1-u)*(1-2u)*aw^2 + (1/24)*u*(1-u)*(1-6u+6u^2)*aw^3 + O(aw^4)
    aw_s = np.where(small, aw, 0.0)
    u1m = u_uni * (1.0 - u_uni)
    y_small = (
        u_uni
        + (0.5 * u1m) * aw_s
        + ((1.0 / 6.0) * u1m * (1.0 - 2.0 * u_uni)) * (aw_s * aw_s)
        + ((1.0 / 24.0) * u1m * (1.0 - 6.0 * u_uni + 6.0 * u_uni * u_uni)) * (aw_s * aw_s * aw_s)
    )
    x_small = l + y_small * w

    out = np.where(small, x_small, np.where(pos, x_pos, x_neg))
    return np.clip(out, l, u)


# =============================================================================
# 2. Exact 1D-Factorized Non-Gaussian Prior Classes (Laplace & Student-t)
# =============================================================================


class FactorizedPrior:
    """Base interface for exact 1D-factorized non-Gaussian priors."""

    name: str
    dim: int
    mu: np.ndarray
    scale: np.ndarray

    def log_pdf_jax(self, x: jax.Array) -> jax.Array:
        raise NotImplementedError

    def log_pdf_np(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def log_interval_prob_1d(self, l: np.ndarray, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def log_left_tail_1d(self, l: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def log_right_tail_1d(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def sample_truncated_1d(
        self, l: np.ndarray, u: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        raise NotImplementedError

    def sample_left_tail_1d(
        self, l: np.ndarray, j: int, rng: np.random.Generator
    ) -> np.ndarray:
        raise NotImplementedError

    def sample_right_tail_1d(
        self, u_bound: np.ndarray, j: int, rng: np.random.Generator
    ) -> np.ndarray:
        raise NotImplementedError

    def sample_uncond_1d(
        self, n: int, j: int, rng: np.random.Generator
    ) -> np.ndarray:
        raise NotImplementedError


class StudentTPrior(FactorizedPrior):
    """Independent Student-t prior: theta_j ~ t_nu(mu_j, scale_j)."""

    def __init__(
        self,
        dim: int,
        nu: float = 5.0,
        mu: np.ndarray | None = None,
        scale: np.ndarray | None = None,
    ):
        self.dim = int(dim)
        self.nu = float(nu)
        self.mu = np.zeros(dim, dtype=np.float64) if mu is None else np.asarray(mu, dtype=np.float64)
        self.scale = np.ones(dim, dtype=np.float64) if scale is None else np.asarray(scale, dtype=np.float64)
        self.name = f"Student-t(nu={nu:g})"
        self.log_norm_const = float(
            np.sum(
                sp_special.gammaln(0.5 * (self.nu + 1.0))
                - sp_special.gammaln(0.5 * self.nu)
                - 0.5 * math.log(math.pi * self.nu)
                - np.log(self.scale)
            )
        )
        self._mu_j = jnp.asarray(self.mu, dtype=jnp.float64)
        self._inv_nu_s2_j = jnp.asarray(1.0 / (self.nu * (self.scale ** 2)), dtype=jnp.float64)
        self._half_nup1 = 0.5 * (self.nu + 1.0)

    def log_pdf_jax(self, x: jax.Array) -> jax.Array:
        d = x - self._mu_j
        return self.log_norm_const - self._half_nup1 * jnp.sum(jnp.log1p((d ** 2) * self._inv_nu_s2_j))

    def log_pdf_np(self, x: np.ndarray) -> np.ndarray:
        d = x - self.mu
        return self.log_norm_const - self._half_nup1 * np.sum(
            np.log1p((d ** 2) / (self.nu * (self.scale ** 2))), axis=-1
        )

    def _std(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) / self.scale

    def log_interval_prob_1d(self, l: np.ndarray, u: np.ndarray) -> np.ndarray:
        zl = self._std(l)
        zu = self._std(u)
        pos = zl > 0.0
        p_neg = sp_stats.t.cdf(zu, df=self.nu) - sp_stats.t.cdf(zl, df=self.nu)
        p_pos = sp_stats.t.sf(zl, df=self.nu) - sp_stats.t.sf(zu, df=self.nu)
        p = np.where(pos, p_pos, p_neg)
        return np.log(np.maximum(p, 1e-300))

    def log_left_tail_1d(self, l: np.ndarray) -> np.ndarray:
        return sp_stats.t.logcdf(self._std(l), df=self.nu)

    def log_right_tail_1d(self, u: np.ndarray) -> np.ndarray:
        return sp_stats.t.logsf(self._std(u), df=self.nu)

    def sample_truncated_1d(
        self, l: np.ndarray, u: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        zl = self._std(l)
        zu = self._std(u)
        u_uni = rng.uniform(0.0, 1.0, size=l.shape)
        pos = zl > 0.0
        fl = sp_stats.t.cdf(zl, df=self.nu)
        fu = sp_stats.t.cdf(zu, df=self.nu)
        sl = sp_stats.t.sf(zl, df=self.nu)
        su = sp_stats.t.sf(zu, df=self.nu)
        z_neg = sp_stats.t.ppf(np.clip(fl + u_uni * (fu - fl), 1e-300, 1.0 - 1e-16), df=self.nu)
        z_pos = sp_stats.t.isf(np.clip(su + u_uni * (sl - su), 1e-300, 1.0 - 1e-16), df=self.nu)
        z = np.where(pos, z_pos, z_neg)
        return np.clip(self.mu + self.scale * z, l, u)

    def sample_left_tail_1d(self, l: np.ndarray, j: int, rng: np.random.Generator) -> np.ndarray:
        zl = (l - self.mu[j]) / self.scale[j]
        p_left = sp_stats.t.cdf(zl, df=self.nu)
        u = rng.uniform(0.0, 1.0, size=l.shape)
        z = sp_stats.t.ppf(np.maximum(u * p_left, 1e-300), df=self.nu)
        return np.minimum(self.mu[j] + self.scale[j] * z, l)

    def sample_right_tail_1d(self, u_bound: np.ndarray, j: int, rng: np.random.Generator) -> np.ndarray:
        zu = (u_bound - self.mu[j]) / self.scale[j]
        p_right = sp_stats.t.sf(zu, df=self.nu)
        u = rng.uniform(0.0, 1.0, size=u_bound.shape)
        z = sp_stats.t.isf(np.maximum(u * p_right, 1e-300), df=self.nu)
        return np.maximum(self.mu[j] + self.scale[j] * z, u_bound)

    def sample_uncond_1d(self, n: int, j: int, rng: np.random.Generator) -> np.ndarray:
        return self.mu[j] + self.scale[j] * rng.standard_t(df=self.nu, size=(n,))


class LaplacePrior(FactorizedPrior):
    """Independent Laplace prior: theta_j ~ Laplace(mu_j, b_j)."""

    def __init__(
        self,
        dim: int,
        mu: np.ndarray | None = None,
        scale: np.ndarray | None = None,
    ):
        self.dim = int(dim)
        self.mu = np.zeros(dim, dtype=np.float64) if mu is None else np.asarray(mu, dtype=np.float64)
        self.scale = np.ones(dim, dtype=np.float64) if scale is None else np.asarray(scale, dtype=np.float64)
        self.name = "Laplace"
        self.log_norm_const = float(-np.sum(np.log(2.0 * self.scale)))
        self._mu_j = jnp.asarray(self.mu, dtype=jnp.float64)
        self._inv_b_j = jnp.asarray(1.0 / self.scale, dtype=jnp.float64)

    def log_pdf_jax(self, x: jax.Array) -> jax.Array:
        d = x - self._mu_j
        abs_d = jnp.maximum(d, 0.0) + jnp.maximum(-d, 0.0)
        return self.log_norm_const - jnp.sum(abs_d * self._inv_b_j)

    def log_pdf_np(self, x: np.ndarray) -> np.ndarray:
        return self.log_norm_const - np.sum(np.abs(x - self.mu) / self.scale, axis=-1)

    def _std(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) / self.scale

    def log_interval_prob_1d(self, l: np.ndarray, u: np.ndarray) -> np.ndarray:
        zl = self._std(l)
        zu = self._std(u)
        pos = zl > 0.0
        p_neg = sp_stats.laplace.cdf(zu) - sp_stats.laplace.cdf(zl)
        p_pos = sp_stats.laplace.sf(zl) - sp_stats.laplace.sf(zu)
        p = np.where(pos, p_pos, p_neg)
        return np.log(np.maximum(p, 1e-300))

    def log_left_tail_1d(self, l: np.ndarray) -> np.ndarray:
        return sp_stats.laplace.logcdf(self._std(l))

    def log_right_tail_1d(self, u: np.ndarray) -> np.ndarray:
        return sp_stats.laplace.logsf(self._std(u))

    def sample_truncated_1d(
        self, l: np.ndarray, u: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        zl = self._std(l)
        zu = self._std(u)
        u_uni = rng.uniform(0.0, 1.0, size=l.shape)
        pos = zl > 0.0
        fl = sp_stats.laplace.cdf(zl)
        fu = sp_stats.laplace.cdf(zu)
        sl = sp_stats.laplace.sf(zl)
        su = sp_stats.laplace.sf(zu)
        z_neg = sp_stats.laplace.ppf(np.clip(fl + u_uni * (fu - fl), 1e-300, 1.0 - 1e-16))
        z_pos = sp_stats.laplace.isf(np.clip(su + u_uni * (sl - su), 1e-300, 1.0 - 1e-16))
        z = np.where(pos, z_pos, z_neg)
        return np.clip(self.mu + self.scale * z, l, u)

    def sample_left_tail_1d(self, l: np.ndarray, j: int, rng: np.random.Generator) -> np.ndarray:
        zl = (l - self.mu[j]) / self.scale[j]
        p_left = sp_stats.laplace.cdf(zl)
        u = rng.uniform(0.0, 1.0, size=l.shape)
        z = sp_stats.laplace.ppf(np.maximum(u * p_left, 1e-300))
        return np.minimum(self.mu[j] + self.scale[j] * z, l)

    def sample_right_tail_1d(self, u_bound: np.ndarray, j: int, rng: np.random.Generator) -> np.ndarray:
        zu = (u_bound - self.mu[j]) / self.scale[j]
        p_right = sp_stats.laplace.sf(zu)
        u = rng.uniform(0.0, 1.0, size=u_bound.shape)
        z = sp_stats.laplace.isf(np.maximum(u * p_right, 1e-300))
        return np.maximum(self.mu[j] + self.scale[j] * z, u_bound)

    def sample_uncond_1d(self, n: int, j: int, rng: np.random.Generator) -> np.ndarray:
        return rng.laplace(loc=self.mu[j], scale=self.scale[j], size=(n,))


# =============================================================================
# 3. Exact 1D Piecewise-Exponential Tilted-Prior Integration & Sampling
# =============================================================================


def _student_t_1d_log_pdf_and_deriv(
    t: np.ndarray, nu: float, mu: float, scale: float, log_c1d: float
) -> tuple[np.ndarray, np.ndarray]:
    z = (t - mu) / scale
    denom = nu + z * z
    val = log_c1d - 0.5 * (nu + 1.0) * np.log1p((z * z) / nu)
    deriv = -(nu + 1.0) * z / (scale * denom)
    return val, deriv


def _build_1d_prior_segments(
    prior: FactorizedPrior,
    l_j: float,
    u_j: float,
    j: int,
    n_seg_t: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact 1D piecewise-linear upper & lower bounds on log p_{0,j}(t) over [l_j, u_j]
    in local anchor-shifted form (anchored at t = t0[m], zero slope*t0 cancellation):
      lo_val0[m] + lo_slope[m] * (t - t0[m]) <= log p_{0,j}(t) <= hi_val0[m] + hi_slope[m] * (t - t0[m])
      for all t in [t0[m], t1[m]].

    For Laplace: EXACT (0 gap) with at most 2 segments (split at mu_j).
    For Student-t: EXACT tangent/secant bounds on concave/convex regions split at +/- s_j*sqrt(nu)
      plus sinh-spaced breakpoints (dense near mode, geometric in heavy tails).
    """
    if isinstance(prior, LaplacePrior):
        mu_j = float(prior.mu[j])
        b_j = float(prior.scale[j])
        log_c = -math.log(2.0 * b_j)
        pts = [l_j]
        if l_j < mu_j < u_j:
            pts.append(mu_j)
        pts.append(u_j)
        t0 = np.asarray(pts[:-1], dtype=np.float64)
        t1 = np.asarray(pts[1:], dtype=np.float64)
        mid = 0.5 * (t0 + t1)
        sgn = np.where(mid < mu_j, 1.0, -1.0)
        slope = sgn / b_j
        val0 = log_c - np.abs(t0 - mu_j) / b_j
        return t0, t1, slope, val0, slope, val0

    if isinstance(prior, StudentTPrior):
        nu = prior.nu
        mu_j = float(prior.mu[j])
        s_j = float(prior.scale[j])
        log_c1d = (
            sp_special.gammaln(0.5 * (nu + 1.0))
            - sp_special.gammaln(0.5 * nu)
            - 0.5 * math.log(math.pi * nu)
            - math.log(s_j)
        )
        # Split and classify strictly in standardized coordinates z = (t - mu_j) / s_j
        # where inflection points are at z = +-sqrt(nu) (scale-invariant!).
        z_infl = math.sqrt(nu)
        zl = (l_j - mu_j) / s_j
        zu = (u_j - mu_j) / s_j
        asinh_grid = np.linspace(math.asinh(zl), math.asinh(zu), n_seg_t + 1)
        z_pts = np.sinh(asinh_grid)
        z_pts[0] = zl
        z_pts[-1] = zu
        extra_z = [zk for zk in (-z_infl, 0.0, z_infl) if zl < zk < zu]
        if extra_z:
            z_pts = np.unique(np.concatenate([z_pts, np.asarray(extra_z, dtype=np.float64)]))
        z0 = z_pts[:-1]
        z1 = z_pts[1:]
        t0 = mu_j + s_j * z0
        t1 = mu_j + s_j * z1
        t0[0] = l_j
        t1[-1] = u_j
        valid = t1 > t0
        z0, z1, t0, t1 = z0[valid], z1[valid], t0[valid], t1[valid]
        # Recompute standardized endpoints from exact binary64 t0, t1 so bounds match [t0, t1]
        z0_ex = (t0 - mu_j) / s_j
        z1_ex = (t1 - mu_j) / s_j
        zm = 0.5 * (z0_ex + z1_ex)
        dt = t1 - t0

        half_nup1 = 0.5 * (nu + 1.0)
        g0 = log_c1d - half_nup1 * np.log1p((z0_ex * z0_ex) / nu)
        g1 = log_c1d - half_nup1 * np.log1p((z1_ex * z1_ex) / nu)
        gm = log_c1d - half_nup1 * np.log1p((zm * zm) / nu)
        dgm_z = -(nu + 1.0) * zm / (nu + zm * zm)
        dgm = dgm_z / s_j

        sec_slope = (g1 - g0) / dt
        sec_val0 = g0
        tan_slope = dgm
        # Value of tangent at t0 = tm - 0.5*dt: gm - 0.5 * dgm * dt (zero slope*t0 cancellation!)
        tan_val0 = gm - 0.5 * dgm * dt

        # No segment straddles +-z_infl because +-z_infl were inserted as exact knots
        is_concave = np.abs(zm) < z_infl
        hi_slope = np.where(is_concave, tan_slope, sec_slope)
        hi_val0 = np.where(is_concave, tan_val0, sec_val0)
        lo_slope = np.where(is_concave, sec_slope, tan_slope)
        lo_val0 = np.where(is_concave, sec_val0, tan_val0)
        return t0, t1, lo_slope, lo_val0, hi_slope, hi_val0

    raise NotImplementedError(f"Unsupported prior: {type(prior)}")


def tilted_prior_box_upper_and_moments(
    prior: FactorizedPrior,
    l: np.ndarray,
    u: np.ndarray,
    a: np.ndarray,
    c: float,
    n_seg_t: int = 24,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Exact upper bound on log int_{[l, u]} p_0(theta) exp(a^T theta + c) dtheta,
    plus exact E[theta] and Var(theta) under the factorized 1D piecewise-exponential envelope.
    """
    d = prior.dim
    log_mass = float(c)
    ez = np.empty(d, dtype=np.float64)
    varz = np.empty(d, dtype=np.float64)
    for j in range(d):
        t0, t1, _, _, hi_s, hi_v0 = _build_1d_prior_segments(prior, float(l[j]), float(u[j]), j, n_seg_t=n_seg_t)
        log_w, e1, e2 = _seg_log_int_and_moments_np(t0, t1, hi_s, hi_v0, float(a[j]))
        lm_j = float(sp_special.logsumexp(log_w))
        log_mass += lm_j
        w = np.exp(log_w - lm_j)
        m1 = float(np.sum(w * e1))
        m2 = float(np.sum(w * e2))
        ez[j] = m1
        varz[j] = max(0.0, m2 - m1 * m1)
    return log_mass, ez, varz


def tilted_prior_box_lower(
    prior: FactorizedPrior,
    l: np.ndarray,
    u: np.ndarray,
    a: np.ndarray,
    c: float,
    n_seg_t: int = 24,
) -> float:
    """Exact lower bound on log int_{[l, u]} p_0(theta) exp(a^T theta + c) dtheta."""
    d = prior.dim
    log_mass = float(c)
    for j in range(d):
        t0, t1, lo_s, lo_v0, _, _ = _build_1d_prior_segments(prior, float(l[j]), float(u[j]), j, n_seg_t=n_seg_t)
        log_w, _, _ = _seg_log_int_and_moments_np(t0, t1, lo_s, lo_v0, float(a[j]))
        log_mass += float(sp_special.logsumexp(log_w))
    return log_mass


def sample_tilted_prior_box_exact(
    prior: FactorizedPrior,
    l: np.ndarray,
    u: np.ndarray,
    a: np.ndarray,
    c: float,
    n_samples: int,
    rng: np.random.Generator,
    n_seg_t: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact rejection-free sampling from the factorized 1D piecewise-exponential upper envelope
    on a single box [l, u]. Returns (thetas (n_samples, d), log_env_density (n_samples,)).
    """
    d = prior.dim
    thetas = np.empty((n_samples, d), dtype=np.float64)
    log_env = np.full(n_samples, float(c), dtype=np.float64)
    for j in range(d):
        t0, t1, _, _, hi_s, hi_v0 = _build_1d_prior_segments(prior, float(l[j]), float(u[j]), j, n_seg_t=n_seg_t)
        aj = float(a[j])
        tot_s = hi_s + aj
        log_w, _, _ = _seg_log_int_and_moments_np(t0, t1, hi_s, hi_v0, aj)
        probs = np.exp(log_w - sp_special.logsumexp(log_w))
        probs /= np.sum(probs)
        seg_ids = rng.choice(len(t0), size=n_samples, p=probs)
        th_j = sample_tilted_lebesgue_box_np(
            t0[seg_ids, None], t1[seg_ids, None], tot_s[seg_ids, None], rng
        )[:, 0]
        thetas[:, j] = th_j
        log_env += hi_v0[seg_ids] + hi_s[seg_ids] * (th_j - t0[seg_ids]) + aj * th_j
    return thetas, log_env


# =============================================================================
# 4. Exact Exterior Tail Slabs & Core-Shell Partitioning
# =============================================================================


def _compute_prior_tail_slabs(
    prior: FactorizedPrior, L0: np.ndarray, U0: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact disjoint slab decomposition of Omega_tail = R^d \\ [L0, U0].
    Returns (log_p_tail, log_slab_weights (d,), log_left (d,), log_right (d,)).
    """
    d = prior.dim
    log_in = prior.log_interval_prob_1d(L0, U0)
    log_left = prior.log_left_tail_1d(L0)
    log_right = prior.log_right_tail_1d(U0)
    log_out = np.logaddexp(log_left, log_right)
    pref = np.zeros(d, dtype=np.float64)
    for j in range(1, d):
        pref[j] = pref[j - 1] + log_in[j - 1]
    log_slabs = pref + log_out
    log_p_tail = float(sp_special.logsumexp(log_slabs))
    return log_p_tail, log_slabs, log_left, log_right


def _sample_prior_tail_exact(
    prior: FactorizedPrior,
    L0: np.ndarray,
    U0: np.ndarray,
    log_slabs: np.ndarray,
    log_left: np.ndarray,
    log_right: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact rejection-free sampling from prior | (theta not in [L0, U0])."""
    d = prior.dim
    if n_samples == 0:
        return np.zeros((0, d), dtype=np.float64)
    probs = np.exp(log_slabs - sp_special.logsumexp(log_slabs))
    probs /= np.sum(probs)
    slabs = rng.choice(d, size=n_samples, p=probs)
    out = np.empty((n_samples, d), dtype=np.float64)

    for j in range(d):
        mask = slabs == j
        m_cnt = int(np.sum(mask))
        if m_cnt == 0:
            continue
        if j > 0:
            full_l = np.broadcast_to(L0, (m_cnt, d))
            full_u = np.broadcast_to(U0, (m_cnt, d))
            out[mask, :j] = prior.sample_truncated_1d(full_l, full_u, rng)[:, :j]
        p_l = float(np.exp(log_left[j] - np.logaddexp(log_left[j], log_right[j])))
        go_left = rng.uniform(0.0, 1.0, size=m_cnt) < p_l
        x_j = np.empty(m_cnt, dtype=np.float64)
        n_l = int(np.sum(go_left))
        n_r = m_cnt - n_l
        if n_l > 0:
            x_j[go_left] = prior.sample_left_tail_1d(np.full(n_l, L0[j]), j, rng)
        if n_r > 0:
            x_j[~go_left] = prior.sample_right_tail_1d(np.full(n_r, U0[j]), j, rng)
        out[mask, j] = x_j
        for m_idx in range(j + 1, d):
            out[mask, m_idx] = prior.sample_uncond_1d(m_cnt, m_idx, rng)
    return out


def _make_core_shell_boxes(
    L_outer: np.ndarray, U_outer: np.ndarray, L_core: np.ndarray, U_core: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Exact disjoint partition of [L_outer, U_outer] into:
      - 1 core box [L_core, U_core], plus
      - 2d disjoint outer slabs covering [L_outer, U_outer] \\ [L_core, U_core].
    """
    d = L_outer.shape[0]
    boxes: list[tuple[np.ndarray, np.ndarray]] = [(L_core.copy(), U_core.copy())]
    for j in range(d):
        l_l = np.concatenate([L_core[:j], [L_outer[j]], L_outer[j + 1 :]])
        u_l = np.concatenate([U_core[:j], [L_core[j]], U_outer[j + 1 :]])
        if u_l[j] > l_l[j]:
            boxes.append((l_l, u_l))
        l_r = np.concatenate([L_core[:j], [U_core[j]], L_outer[j + 1 :]])
        u_r = np.concatenate([U_core[:j], [U_outer[j]], U_outer[j + 1 :]])
        if u_r[j] > l_r[j]:
            boxes.append((l_r, u_r))
    return boxes


def _optimize_box_tangent_logreg_nongaussian(
    prior: FactorizedPrior,
    X: np.ndarray,
    y: np.ndarray,
    l_b: np.ndarray,
    u_b: np.ndarray,
    theta_init: np.ndarray,
    n_seg_t: int = 24,
    n_iter: int = 6,
    damping: float = 0.65,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    """
    Damped fixed-point box-tangent optimization for globally concave logistic log-likelihood
    under any FactorizedPrior (Laplace or Student-t).
    Every iterate yields a 100% globally sound upper bound o(theta) <= a^T theta + c.
    """
    th = np.clip(theta_init, l_b, u_b).copy()
    best = None
    for _ in range(n_iter):
        eta = X @ th
        sig = 1.0 / (1.0 + np.exp(-np.clip(eta, -500.0, 500.0)))
        phi = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        a = X.T @ (y - sig)
        c = phi - float(np.dot(a, th))
        lm, ez, varz = tilted_prior_box_upper_and_moments(prior, l_b, u_b, a, c, n_seg_t=n_seg_t)
        if best is None or lm < best[2]:
            best = (a, c, lm, ez, varz)
        if np.linalg.norm(ez - th) < 1e-6:
            break
        th = (1.0 - damping) * th + damping * ez
    assert best is not None
    return best


# =============================================================================
# 5. Core-Shell + 1D-Factorized Tilted-Prior CROWN-OS* Entry Point
# =============================================================================


def run_nongaussian_crown_os_star(
    name: str,
    prior: FactorizedPrior,
    o_fn_jax: Callable[[jax.Array], jax.Array],
    o_fn_np: Callable[[np.ndarray], np.ndarray],
    X_logreg: np.ndarray | None = None,
    y_logreg: np.ndarray | None = None,
    m_global: float = 0.0,
    core_radius: float = 4.5,
    outer_radius: float = 45.0,
    max_boxes: int = 256,
    n_proposals: int = 16384,
    n_seg_t: int = 28,
    seed: int = 0,
    tol: float = 1e-9,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Exact Tier-0 CROWN-OS* for non-Gaussian factorized priors (Laplace & Student-t):
      - Core-Shell initialization isolates [-R_core, R_core]^d from heavy-tail outer slabs.
      - CROWN (or concave box-tangent for logistic regression) bounds ONLY o(theta).
      - Exact 1D-factorized tilted-prior integration & rejection-free sampling.
      - Exact heavy-tailed exterior slab sampling on R^d \\ [-R_outer, R_outer]^d.
    """
    d = prior.dim
    t0 = time.perf_counter()

    alpha_b, _ = cos._make_alpha_crown_with_ibp_bounder(o_fn_jax, d)

    @jax.jit
    def _crown_upper_o(l_b: jax.Array, u_b: jax.Array):
        return alpha_b(l_b, u_b, None, 1.0)

    @jax.jit
    def _crown_lower_o(l_b: jax.Array, u_b: jax.Array):
        return alpha_b(l_b, u_b, None, -1.0)

    def _eval_box(l_np: np.ndarray, u_np: np.ndarray, th_hint: np.ndarray | None = None):
        if X_logreg is not None and y_logreg is not None:
            th0 = 0.5 * (l_np + u_np) if th_hint is None else th_hint
            a_best, c_best, lm_best, ez_best, varz_best = _optimize_box_tangent_logreg_nongaussian(
                prior, X_logreg, y_logreg, l_np, u_np, th0, n_seg_t=n_seg_t, n_iter=6
            )
            lm_ceil, ez_ceil, varz_ceil = tilted_prior_box_upper_and_moments(
                prior, l_np, u_np, np.zeros(d, dtype=np.float64), float(m_global), n_seg_t=n_seg_t
            )
            if lm_ceil < lm_best:
                return np.zeros(d, dtype=np.float64), float(m_global), lm_ceil, ez_ceil, varz_ceil
            return a_best, c_best, lm_best, ez_best, varz_best

        a_j, c_j, c_ibp_j = _crown_upper_o(
            jnp.asarray(l_np, dtype=jnp.float64), jnp.asarray(u_np, dtype=jnp.float64)
        )
        a_cr = np.asarray(a_j, dtype=np.float64)
        c_cr = float(c_j)
        c_ibp = min(float(c_ibp_j), float(m_global))
        lm_cr, ez_cr, varz_cr = tilted_prior_box_upper_and_moments(prior, l_np, u_np, a_cr, c_cr, n_seg_t=n_seg_t)
        lm_ibp, ez_ibp, varz_ibp = tilted_prior_box_upper_and_moments(
            prior, l_np, u_np, np.zeros(d, dtype=np.float64), c_ibp, n_seg_t=n_seg_t
        )
        if math.isfinite(lm_cr) and lm_cr <= lm_ibp:
            return a_cr, c_cr, lm_cr, ez_cr, varz_cr
        return np.zeros(d, dtype=np.float64), c_ibp, lm_ibp, ez_ibp, varz_ibp

    L0 = prior.mu - outer_radius * prior.scale
    U0 = prior.mu + outer_radius * prior.scale
    L_core = prior.mu - min(core_radius, outer_radius) * prior.scale
    U_core = prior.mu + min(core_radius, outer_radius) * prior.scale

    init_boxes = _make_core_shell_boxes(L0, U0, L_core, U_core)
    ls_list, us_list, a_list, c_list, lm_list, ez_list, varz_list = [], [], [], [], [], [], []
    for l_b, u_b in init_boxes:
        a_b, c_b, lm_b, ez_b, varz_b = _eval_box(l_b, u_b)
        ls_list.append(l_b); us_list.append(u_b)
        a_list.append(a_b); c_list.append(c_b); lm_list.append(lm_b)
        ez_list.append(ez_b); varz_list.append(varz_b)

    while len(ls_list) < max_boxes:
        idx = int(np.argmax(lm_list))
        l_p, u_p = ls_list[idx], us_list[idx]
        a_p, c_p = a_list[idx], c_list[idx]
        ez_p, varz_p = ez_list[idx], varz_list[idx]

        widths = u_p - l_p
        scores = np.where(widths > 1e-9, varz_p, -1.0)
        j_split = int(np.argmax(scores))
        mid = float(
            np.clip(
                ez_p[j_split],
                l_p[j_split] + 0.2 * widths[j_split],
                l_p[j_split] + 0.8 * widths[j_split],
            )
        )

        l_L, u_L = l_p.copy(), u_p.copy(); u_L[j_split] = mid
        l_R, u_R = l_p.copy(), u_p.copy(); l_R[j_split] = mid

        children = []
        for l_c, u_c in [(l_L, u_L), (l_R, u_R)]:
            a_c, c_c, lm_c, ez_c, varz_c = _eval_box(l_c, u_c, th_hint=ez_p)
            lm_inh, ez_inh, varz_inh = tilted_prior_box_upper_and_moments(
                prior, l_c, u_c, a_p, c_p, n_seg_t=n_seg_t
            )
            if lm_inh < lm_c:
                a_c, c_c, lm_c, ez_c, varz_c = a_p.copy(), c_p, lm_inh, ez_inh, varz_inh
            children.append((l_c, u_c, a_c, c_c, lm_c, ez_c, varz_c))

        ls_list[idx], us_list[idx], a_list[idx], c_list[idx], lm_list[idx], ez_list[idx], varz_list[idx] = children[0]
        c1 = children[1]
        ls_list.append(c1[0]); us_list.append(c1[1]); a_list.append(c1[2])
        c_list.append(c1[3]); lm_list.append(c1[4]); ez_list.append(c1[5]); varz_list.append(c1[6])

    ls_arr = np.stack(ls_list, axis=0)
    us_arr = np.stack(us_list, axis=0)
    a_arr = np.stack(a_list, axis=0)
    c_arr = np.asarray(c_list, dtype=np.float64)
    lm_arr = np.asarray(lm_list, dtype=np.float64)
    K = ls_arr.shape[0]

    # Exact exterior tail log-mass under p_0 with global ceiling m_global
    log_p_tail, log_slabs, log_left, log_right = _compute_prior_tail_slabs(prior, L0, U0)
    log_mass_tail = float(m_global + log_p_tail)
    build_time_s = time.perf_counter() - t0

    # Certified Upper & Lower log Z
    t_low = time.perf_counter()
    all_upper = np.concatenate([lm_arr, np.array([log_mass_tail], dtype=np.float64)])
    log_z_upper = float(sp_special.logsumexp(all_upper))

    a_neg_j, c_neg_j, c_ibp_neg_j = jax.vmap(_crown_lower_o)(
        jnp.asarray(ls_arr), jnp.asarray(us_arr)
    )
    a_neg_np = np.asarray(a_neg_j, dtype=np.float64)
    c_neg_np = np.asarray(c_neg_j, dtype=np.float64)
    c_ibp_neg_np = np.asarray(c_ibp_neg_j, dtype=np.float64)

    lower_a = np.empty((K, d), dtype=np.float64)
    lower_c = np.empty(K, dtype=np.float64)
    lower_lms = np.empty(K, dtype=np.float64)
    for k in range(K):
        lm_l_cr = tilted_prior_box_lower(prior, ls_arr[k], us_arr[k], -a_neg_np[k], -float(c_neg_np[k]), n_seg_t=n_seg_t)
        lm_l_ibp = tilted_prior_box_lower(prior, ls_arr[k], us_arr[k], np.zeros(d), -float(c_ibp_neg_np[k]), n_seg_t=n_seg_t)
        if math.isfinite(lm_l_cr) and lm_l_cr >= lm_l_ibp:
            lower_a[k] = -a_neg_np[k]
            lower_c[k] = -float(c_neg_np[k])
            lower_lms[k] = lm_l_cr
        else:
            lower_a[k] = 0.0
            lower_c[k] = -float(c_ibp_neg_np[k])
            lower_lms[k] = lm_l_ibp
    log_z_lower = float(sp_special.logsumexp(lower_lms))
    lower_time_s = time.perf_counter() - t_low

    assert log_z_lower <= log_z_upper + 1e-9, f"[{name}] {log_z_lower} > {log_z_upper}"

    # Exact Tier-0 OS* Sampling on unbounded R^d
    t_samp = time.perf_counter()
    rng = np.random.default_rng(72000 + 37 * seed + d)
    comp_probs = np.exp(all_upper - log_z_upper)
    comp_probs /= np.sum(comp_probs)
    counts = rng.multinomial(n_proposals, comp_probs)

    thetas_chunks, log_env_chunks, box_id_chunks, is_int_chunks = [], [], [], []
    for k in range(K):
        cnt = int(counts[k])
        if cnt == 0:
            continue
        th_k, le_k = sample_tilted_prior_box_exact(
            prior, ls_arr[k], us_arr[k], a_arr[k], float(c_arr[k]), cnt, rng, n_seg_t=n_seg_t
        )
        thetas_chunks.append(th_k)
        log_env_chunks.append(le_k)
        box_id_chunks.append(np.full(cnt, k, dtype=np.int32))
        is_int_chunks.append(np.ones(cnt, dtype=bool))

    n_tail = int(counts[K])
    if n_tail > 0:
        th_t = _sample_prior_tail_exact(prior, L0, U0, log_slabs, log_left, log_right, n_tail, rng)
        thetas_chunks.append(th_t)
        log_env_chunks.append(prior.log_pdf_np(th_t) + m_global)
        box_id_chunks.append(np.full(n_tail, K, dtype=np.int32))
        is_int_chunks.append(np.zeros(n_tail, dtype=bool))

    thetas = np.concatenate(thetas_chunks, axis=0)
    log_env = np.concatenate(log_env_chunks, axis=0)
    box_ids = np.concatenate(box_id_chunks, axis=0)
    is_int = np.concatenate(is_int_chunks, axis=0)

    # Apply uniformly random permutation so concatenated component draws form an ordered i.i.d. sample
    perm = rng.permutation(n_proposals)
    thetas = thetas[perm]
    log_env = log_env[perm]
    box_ids = box_ids[perm]
    is_int = is_int[perm]

    log_p0_true = prior.log_pdf_np(thetas)
    log_o_true = o_fn_np(thetas)
    log_target = log_p0_true + log_o_true

    gap = log_target - log_env
    n_viol_u = int(np.sum((~np.isfinite(gap)) | (gap > tol)))
    max_gap_u = float(np.max(gap))

    # Verify BOTH likelihood lower plane AND prior piecewise-linear lower envelope on all interior draws
    n_viol_l = 0
    min_gap_l = float("nan")
    if np.any(is_int):
        idx_i = box_ids[is_int]
        th_i = thetas[is_int]
        o_low = np.sum(lower_a[idx_i] * th_i, axis=-1) + lower_c[idx_i]
        # Evaluate piecewise-linear prior lower envelope on each interior box
        p0_low = np.zeros(th_i.shape[0], dtype=np.float64)
        for k_box in np.unique(idx_i):
            mask_k = idx_i == k_box
            th_k = th_i[mask_k]
            lp_k = np.zeros(th_k.shape[0], dtype=np.float64)
            for j in range(d):
                t0, t1, lo_s, lo_v0, _, _ = _build_1d_prior_segments(
                    prior, float(ls_arr[k_box, j]), float(us_arr[k_box, j]), j, n_seg_t=n_seg_t
                )
                seg_idx = np.clip(np.searchsorted(t1, th_k[:, j], side="right"), 0, len(t0) - 1)
                lp_k += lo_v0[seg_idx] + lo_s[seg_idx] * (th_k[:, j] - t0[seg_idx])
            p0_low[mask_k] = lp_k
        low_lik_gap = log_o_true[is_int] - o_low
        low_prior_gap = log_p0_true[is_int] - p0_low
        low_tot_gap = log_target[is_int] - (p0_low + o_low)
        min_gap_per_pt = np.minimum(np.minimum(low_lik_gap, low_prior_gap), low_tot_gap)
        n_viol_l = int(np.sum((~np.isfinite(min_gap_per_pt)) | (min_gap_per_pt < -tol)))
        min_gap_l = float(np.min(min_gap_per_pt))

    assert n_viol_u == 0 and n_viol_l == 0, (
        f"[{name}] Soundness violation! upper={n_viol_u} (max={max_gap_u:.3e}), "
        f"lower={n_viol_l} (min={min_gap_l:.3e})"
    )

    u_acc = rng.uniform(0.0, 1.0, size=n_proposals)
    accepted = np.log(u_acc) <= gap
    n_acc = int(np.sum(accepted))
    acc_rate = float(n_acc / n_proposals)
    samp_time_s = time.perf_counter() - t_samp
    log_z_hat = float("-inf") if n_acc == 0 else float(log_z_upper + math.log(acc_rate))

    row = {
        "name": name,
        "prior": prior.name,
        "dim": d,
        "core_radius": core_radius,
        "outer_radius": outer_radius,
        "max_boxes": K,
        "build_time_s": build_time_s,
        "lower_time_s": lower_time_s,
        "sample_time_s": samp_time_s,
        "log_z_lower": log_z_lower,
        "log_z_upper": log_z_upper,
        "enclosure_width": log_z_upper - log_z_lower,
        "log_mass_tail": log_mass_tail,
        "log_z_hat": log_z_hat,
        "n_proposals": n_proposals,
        "n_exact_draws": n_acc,
        "accept_rate": acc_rate,
        "exact_draws_per_sec": float(n_acc / samp_time_s) if samp_time_s > 0 else 0.0,
        "n_tail_draws": n_tail,
        "upper_violations": n_viol_u,
        "lower_violations": n_viol_l,
        "max_upper_gap": max_gap_u,
        "min_lower_gap": min_gap_l,
    }
    if verbose:
        print(
            f"[NG-PRIOR {name:24s}] {prior.name:15s} d={d} K={K:3d} R={core_radius:3.1f}/{outer_radius:5.1f} | "
            f"[{log_z_lower:.4f}, {log_z_upper:.4f}] w={row['enclosure_width']:6.4f} "
            f"logZ_hat={log_z_hat:.4f} | acc={100*acc_rate:5.1f}% ({row['exact_draws_per_sec']:7.0f}/s) | "
            f"t={build_time_s:.2f}s | viol={n_viol_u}/{n_viol_l}"
        )
    return row


# =============================================================================
# 6. Benchmark Target Generators
# =============================================================================


def make_logreg_problem(dim: int, n_obs: int = 20, seed: int = 0):
    rng = np.random.default_rng(9000 + 17 * dim + seed)
    X = rng.normal(0.0, 1.0, size=(n_obs, dim)) / math.sqrt(dim)
    w_true = rng.normal(0.0, 0.8, size=(dim,))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(X @ w_true)))).astype(np.float64)
    X_j = jnp.asarray(X, dtype=jnp.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)

    def o_jax(theta: jax.Array) -> jax.Array:
        eta = X_j @ theta
        return jnp.sum(y_j * eta - jnp.logaddexp(0.0, eta))

    def o_np(thetas: np.ndarray) -> np.ndarray:
        eta = thetas @ X.T
        return np.sum(y[None, :] * eta - np.logaddexp(0.0, eta), axis=-1)

    return o_jax, o_np, X, y


def make_student_t_lik_problem(dim: int, n_obs: int = 12, nu_lik: float = 4.0, tau: float = 1.0, seed: int = 0):
    rng = np.random.default_rng(9500 + 17 * dim + seed)
    X = rng.normal(0.0, 1.0, size=(n_obs, dim)) / math.sqrt(dim)
    w_true = rng.normal(0.0, 0.8, size=(dim,))
    y = X @ w_true + tau * rng.standard_t(df=nu_lik, size=(n_obs,))
    X_j = jnp.asarray(X, dtype=jnp.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)
    s2 = nu_lik * (tau ** 2)
    half_nup1 = 0.5 * (nu_lik + 1.0)

    def o_jax(theta: jax.Array) -> jax.Array:
        r = y_j - X_j @ theta
        return -half_nup1 * jnp.sum(jnp.log1p((r ** 2) / s2))

    def o_np(thetas: np.ndarray) -> np.ndarray:
        r = y[None, :] - thetas @ X.T
        return -half_nup1 * np.sum(np.log1p((r ** 2) / s2), axis=-1)

    return o_jax, o_np, X, y
