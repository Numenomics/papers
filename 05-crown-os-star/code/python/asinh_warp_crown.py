"""
Harlequin #36 `asinh` Coordinate Warp for Heavy-Tailed Priors in CROWN-OS*.

Under a factorized Student-t(nu) prior with location mu_j and scale s_j > 0
(including Cauchy at nu = 1), applying the exact smooth bijection

    theta_j = mu_j + sqrt(nu) * s_j * sinh(z_j),   z_j = asinh((theta_j - mu_j) / (sqrt(nu) * s_j))

transforms the polynomial-tailed prior into the globally strictly log-concave,
exponentially decaying density

    log p_{z,j}(z_j) = log Gamma((nu+1)/2) - 0.5*log(pi) - log Gamma(nu/2) - nu * log cosh(z_j),

with tail decay O(exp(-nu |z_j|)) for every nu > 0 (even Cauchy nu = 1, where
p_{z,j}(z_j) = 1 / (pi * cosh(z_j))).

We implement:
  1. Exact sound linear upper/lower bounds on sinh(z) over any interval [l, u],
     including crossing intervals l < 0 < u via exact stationary-point intercept.
  2. Exact 1D-factorized concave LogCoshPrior (tangent upper / secant lower
     piecewise-exponential brackets and exact Student-t-mapped exterior tails).
  3. Sound sign-switched CROWN upper/lower linear bounds for warped logistic
     regression o(mu + sqrt(nu)*s*sinh(z)) on z-space boxes.
  4. Core-Shell greedy partitioner, exact i.i.d. OS* sampler (pushing z -> theta),
     empirical grid + proposal soundness checks, and independent Prior-IS
     reference log Z verification.

Writes:
  - results/asinh_warp_results.csv
  - results/asinh_warp_results.json
  - results/tables/table_asinh_warp.typ
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
from scipy import special as sp_special
from scipy import stats as sp_stats

THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parents[1]
RESULTS_DIR = PAPER_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(THIS_DIR))

import nongaussian_prior_crown as ngp


# =============================================================================
# 1. Exact Sound Linear Upper / Lower Bounds for sinh(z) on [l, u]
# =============================================================================


def _sinh_upper_crossing(l: float, u: float) -> tuple[float, float]:
    """
    Sound linear upper bound a*z + b >= sinh(z) on crossing interval l < 0 < u.
    sinh is concave on [l, 0] and convex on [0, u].
    If secant slope a_sec >= cosh(l), then h(z) = sinh(z) - a_sec*z is
    decreasing on [l, 0] and convex on [0, u], so max on [l, u] is at {l, u}.
    Otherwise bisect t_U in [l, 0] solving sinh(u) - sinh(t) = cosh(t)*(u - t),
    set a = cosh(t_U), and set b = max_{v in {l, 0, u, t_U}} (sinh(v) - a*v),
    which is exact in real arithmetic for the chosen slope a.
    """
    sl = math.sinh(l)
    su = math.sinh(u)
    a_sec = (su - sl) / (u - l)
    if a_sec >= math.cosh(l):
        b = max(sl - a_sec * l, su - a_sec * u, 0.0)
        return a_sec, b

    # f(t) = sinh(t) + cosh(t)*(u - t) - sinh(u)
    # f'(t) = sinh(t)*(u - t) <= 0 on [l, 0], f(0) = u - sinh(u) < 0,
    # f(l) = sinh(l) + cosh(l)*(u - l) - sinh(u) > 0 since a_sec < cosh(l).
    lo_t, hi_t = l, 0.0
    for _ in range(32):
        mid = 0.5 * (lo_t + hi_t)
        f_mid = math.sinh(mid) + math.cosh(mid) * (u - mid) - su
        if f_mid > 0.0:
            lo_t = mid
        else:
            hi_t = mid
    t_u = min(0.0, max(l, 0.5 * (lo_t + hi_t)))
    a = math.cosh(t_u)
    b = max(
        sl - a * l,
        0.0,
        su - a * u,
        math.sinh(t_u) - a * t_u,
    )
    return a, b


def sinh_linear_bounds_1d(l: float, u: float) -> tuple[float, float, float, float]:
    """
    Return (a_lo, b_lo, a_hi, b_hi) such that for all z in [l, u]:
        a_lo * z + b_lo <= sinh(z) <= a_hi * z + b_hi.
    Uses tiny outward safety margin (1e-12 * max(1, |sinh|)) for float64 rounding.
    """
    if u - l < 1e-13:
        m = 0.5 * (l + u)
        a = math.cosh(m)
        sm = math.sinh(m)
        pad = 1e-12 * max(1.0, abs(sm) + abs(a * m))
        b = sm - a * m
        return a, b - pad, a, b + pad

    sl = math.sinh(l)
    su = math.sinh(u)
    scale = max(1.0, abs(sl), abs(su))
    pad = 1e-12 * scale

    if l >= 0.0:
        # Convex on [l, u]: upper = secant, lower = midpoint tangent
        a_hi = (su - sl) / (u - l)
        b_hi = max(sl - a_hi * l, su - a_hi * u) + pad
        m = 0.5 * (l + u)
        a_lo = math.cosh(m)
        b_lo = (math.sinh(m) - a_lo * m) - pad
        return a_lo, b_lo, a_hi, b_hi
    elif u <= 0.0:
        # Concave on [l, u]: upper = midpoint tangent, lower = secant
        m = 0.5 * (l + u)
        a_hi = math.cosh(m)
        b_hi = (math.sinh(m) - a_hi * m) + pad
        a_lo = (su - sl) / (u - l)
        b_lo = min(sl - a_lo * l, su - a_lo * u) - pad
        return a_lo, b_lo, a_hi, b_hi
    else:
        # Crossing l < 0 < u
        a_hi, b_hi = _sinh_upper_crossing(l, u)
        # By odd symmetry: sinh(z) >= -(a_u * (-z) + b_u) = a_u * z - b_u
        # where (a_u, b_u) is upper bound on [-u, -l]
        a_lo, b_u_ref = _sinh_upper_crossing(-u, -l)
        b_lo = -b_u_ref
        return a_lo, b_lo - pad, a_hi, b_hi + pad


def sinh_linear_bounds_vec(l: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized wrapper over 1D coordinates."""
    d = l.shape[0]
    a_lo = np.empty(d, dtype=np.float64)
    b_lo = np.empty(d, dtype=np.float64)
    a_hi = np.empty(d, dtype=np.float64)
    b_hi = np.empty(d, dtype=np.float64)
    for j in range(d):
        a_lo[j], b_lo[j], a_hi[j], b_hi[j] = sinh_linear_bounds_1d(float(l[j]), float(u[j]))
    return a_lo, b_lo, a_hi, b_hi


# =============================================================================
# 2. Exact Globally Log-Concave LogCoshPrior in z-space
# =============================================================================


def _log_cosh_np(z: np.ndarray) -> np.ndarray:
    az = np.abs(z)
    return az + np.log1p(np.exp(-2.0 * az)) - math.log(2.0)


class LogCoshPrior:
    """
    Exact induced prior on z under theta_j = mu_j + sqrt(nu)*s_j*sinh(z_j)
    when theta_j ~ Student-t(nu, mu_j, s_j):
        log p_{z,j}(z_j) = C_nu - nu * log cosh(z_j),
    which is globally strictly concave and decays exponentially as exp(-nu |z_j|).
    """

    def __init__(self, dim: int, nu: float, mu: np.ndarray | None = None, scale: np.ndarray | None = None, n_seg: int = 24):
        self.dim = dim
        self.nu = float(nu)
        self.mu = np.zeros(dim, dtype=np.float64) if mu is None else np.asarray(mu, dtype=np.float64)
        self.scale = np.ones(dim, dtype=np.float64) if scale is None else np.asarray(scale, dtype=np.float64)
        self.warp_scale = math.sqrt(self.nu) * self.scale
        self.n_seg = int(n_seg)
        self.log_norm = (
            sp_special.gammaln(0.5 * (self.nu + 1.0))
            - 0.5 * math.log(math.pi)
            - sp_special.gammaln(0.5 * self.nu)
        )

    def z_to_theta(self, z: np.ndarray) -> np.ndarray:
        return self.mu + self.warp_scale * np.sinh(z)

    def log_pdf_1d(self, z: np.ndarray) -> np.ndarray:
        return self.log_norm - self.nu * _log_cosh_np(z)

    def log_pdf_deriv_1d(self, z: np.ndarray) -> np.ndarray:
        return -self.nu * np.tanh(z)

    def log_pdf_np(self, z: np.ndarray) -> np.ndarray:
        return np.sum(self.log_pdf_1d(z), axis=-1)

    def _log_tail_right_scalar(self, u: float) -> float:
        """Exact log P(Z > u) for Z ~ LogCosh(nu)."""
        if self.nu == 1.0:
            # Exact Cauchy survival: (1/pi) * (pi/2 - atan(sinh(u))) = (2/pi)*atan(exp(-u)) for u >= 0
            if u >= 0.0:
                if u > 30.0:
                    # atan(e^-u) = e^-u * (1 - e^{-2u}/3 + ...)
                    return math.log(2.0 / math.pi) - u + math.log1p(-math.exp(-2.0 * u) / 3.0)
                return math.log((2.0 / math.pi) * math.atan(math.exp(-u)))
            else:
                return math.log1p(-(2.0 / math.pi) * math.atan(math.exp(u)))
        # General nu: theta_std = sqrt(nu) * sinh(u) ~ Student-t(nu)
        if u > 20.0:
            # Asymptotic exactness: for t >> 1, logsf(t, nu) works up to t ~ 1e150 (u ~ 345)
            t_val = math.sqrt(self.nu) * math.sinh(min(u, 300.0))
            return float(sp_stats.t.logsf(t_val, df=self.nu))
        return float(sp_stats.t.logsf(math.sqrt(self.nu) * math.sinh(u), df=self.nu))

    def log_tail_exterior(self, R: float) -> tuple[float, np.ndarray]:
        """Exact log P(Z in R^d \\ [-R, R]^d) via disjoint slabs."""
        # By symmetry, P(|Z_j| > R) = 2 * P(Z_j > R)
        log_1mp = math.log(2.0) + self._log_tail_right_scalar(R)
        p_out = math.exp(log_1mp)
        log_p_in = math.log1p(-p_out) if p_out < 0.5 else math.log(max(1.0 - p_out, 1e-300))
        log_slab = np.array([j * log_p_in + log_1mp for j in range(self.dim)], dtype=np.float64)
        log_tot = float(sp_special.logsumexp(log_slab))
        return log_tot, log_slab

    def sample_exterior_slabs(self, n: int, R: float, rng: np.random.Generator) -> np.ndarray:
        """Exact i.i.d. draws from p_z restricted to R^d \\ [-R, R]^d."""
        _, log_slab = self.log_tail_exterior(R)
        probs = np.exp(log_slab - sp_special.logsumexp(log_slab))
        j_star = rng.choice(self.dim, size=n, p=probs)
        out = np.empty((n, self.dim), dtype=np.float64)

        # Sample via exact Student-t inverse CDF mapped by asinh(t / sqrt(nu))
        # p_tail = P(Z > R) = P(T > sqrt(nu)*sinh(R))
        log_p_right = self._log_tail_right_scalar(R)
        p_right = math.exp(log_p_right)
        sqrt_nu = math.sqrt(self.nu)

        for i in range(n):
            js = int(j_star[i])
            for j in range(self.dim):
                if j < js:
                    # Truncated to [-R, R]: u in [p_right, 1 - p_right]
                    u = rng.uniform(p_right, 1.0 - p_right)
                    t_draw = float(sp_stats.t.ppf(u, df=self.nu))
                    out[i, j] = np.clip(math.asinh(t_draw / sqrt_nu), -R, R)
                elif j == js:
                    # Exterior |Z| > R: pick sign +/- with prob 0.5, sample right tail > R
                    sgn = 1.0 if rng.random() < 0.5 else -1.0
                    if self.nu == 1.0 and R > 10.0:
                        # Exact Cauchy right-tail inverse CDF: Z = -log(tan(u * atan(e^-R)))
                        u = rng.uniform(1e-15, 1.0)
                        arg = u * math.atan(math.exp(-R))
                        z_pos = -math.log(max(math.tan(arg), 1e-300))
                    else:
                        u = rng.uniform(1e-15, 1.0)
                        # SF = u * p_right -> isf(u * p_right)
                        t_draw = float(sp_stats.t.isf(u * p_right, df=self.nu))
                        z_pos = math.asinh(t_draw / sqrt_nu)
                    out[i, j] = sgn * max(z_pos, R)
                else:
                    # Unconstrained Z ~ LogCosh(nu)
                    t_draw = float(sp_stats.t.rvs(df=self.nu, random_state=rng))
                    out[i, j] = math.asinh(t_draw / sqrt_nu)
        return out

    def _segments_1d(self, l: float, u: float, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Since log p_z(z) = C_nu - nu * log cosh(z) is GLOBALLY STRICTLY CONCAVE:
          - mode == "upper": midpoint tangents on each sub-segment [t0, t1]
          - mode == "lower": secant chords on each sub-segment [t0, t1]
        Returns (t0, t1, prior_slope, prior_val0) anchored at t0.
        """
        # Include 0 in breakpoints if l < 0 < u so curvature peak at 0 is well resolved
        n_s = self.n_seg
        pts = np.linspace(l, u, n_s + 1)
        if l < 0.0 < u:
            pts = np.unique(np.concatenate([pts, [0.0]]))
        t0 = pts[:-1]
        t1 = pts[1:]
        if mode == "upper":
            tm = 0.5 * (t0 + t1)
            slope = self.log_pdf_deriv_1d(tm)
            val_m = self.log_pdf_1d(tm)
            # Tangent at tm evaluated at t0: val_m + slope * (t0 - tm)
            val0 = val_m + slope * (t0 - tm) + 1e-13
        elif mode == "lower":
            v0 = self.log_pdf_1d(t0)
            v1 = self.log_pdf_1d(t1)
            w = np.maximum(t1 - t0, 1e-300)
            slope = (v1 - v0) / w
            val0 = v0 - 1e-13
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return t0, t1, slope, val0

    def tilted_box_log_mass_and_moments(
        self, l: np.ndarray, u: np.ndarray, a: np.ndarray, c: float, mode: str = "upper"
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """
        Exact log integral_{B} p_z^{mode}(z) exp(a^T z + c) dz, plus mean and var
        of the normalized 1D-factorized piecewise-exponential proposal on B.
        """
        d = self.dim
        log_mass = float(c)
        means = np.empty(d, dtype=np.float64)
        vars_ = np.empty(d, dtype=np.float64)
        for j in range(d):
            t0, t1, p_slope, p_val0 = self._segments_1d(float(l[j]), float(u[j]), mode=mode)
            seg_lm, seg_m1, seg_m2 = ngp._seg_log_int_and_moments_np(
                t0, t1, p_slope, p_val0, a_tilt=float(a[j])
            )
            lj = float(sp_special.logsumexp(seg_lm))
            w = np.exp(seg_lm - lj)
            m1 = float(np.sum(w * seg_m1))
            m2 = float(np.sum(w * seg_m2))
            log_mass += lj
            means[j] = m1
            vars_[j] = max(0.0, m2 - m1 * m1)
        return log_mass, means, vars_

    def sample_tilted_box(
        self, l: np.ndarray, u: np.ndarray, a: np.ndarray, n: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Exact rejection-free i.i.d. sampling from p_z^{upper}(z) exp(a^T z) on [l, u].
        Returns (z_draws [n, d], log_p_z_upper_vals [n]).
        """
        d = self.dim
        z_out = np.empty((n, d), dtype=np.float64)
        log_p_u = np.zeros(n, dtype=np.float64)
        for j in range(d):
            t0, t1, p_slope, p_val0 = self._segments_1d(float(l[j]), float(u[j]), mode="upper")
            seg_lm, _, _ = ngp._seg_log_int_and_moments_np(
                t0, t1, p_slope, p_val0, a_tilt=float(a[j])
            )
            probs = np.exp(seg_lm - sp_special.logsumexp(seg_lm))
            idx = rng.choice(len(t0), size=n, p=probs)
            l_seg = t0[idx][:, None]
            u_seg = t1[idx][:, None]
            tot_slope = (p_slope[idx] + float(a[j]))[:, None]
            zj = ngp.sample_tilted_lebesgue_box_np(l_seg, u_seg, tot_slope, rng)[:, 0]
            z_out[:, j] = zj
            log_p_u += p_val0[idx] + p_slope[idx] * (zj - t0[idx])
        return z_out, log_p_u


# =============================================================================
# 3. Sound CROWN Upper/Lower Bounds for Warped Logistic Regression in z-space
# =============================================================================


def _softplus_np(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return sp_special.expit(x)


def warped_logreg_upper_crown(
    l: np.ndarray,
    u: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    prior: LogCoshPrior,
    theta_tan: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    Sound linear upper bound a_z^T z + c_z >= o_lr(mu + warp_scale * sinh(z)) on [l, u].
    1. By concavity of logistic log-likelihood o(theta) = sum(y*eta - softplus(eta)):
       o(theta) <= o(theta_tan) + g_theta^T (theta - theta_tan) = g_theta^T theta + c_theta
       for ALL theta in R^d!
    2. Substitute theta_j = mu_j + warp_scale_j * sinh(z_j) using sign-switched
       exact linear bounds on sinh(z_j) over [l_j, u_j].
    """
    if theta_tan is None:
        theta_tan = prior.z_to_theta(0.5 * (l + u))
    eta_tan = X @ theta_tan
    o_tan = float(np.sum(y * eta_tan - _softplus_np(eta_tan)))
    g_theta = X.T @ (y - _sigmoid_np(eta_tan))
    c_theta = o_tan - float(np.dot(g_theta, theta_tan))

    a_lo, b_lo, a_hi, b_hi = sinh_linear_bounds_vec(l, u)
    w = g_theta * prior.warp_scale
    pos = w >= 0.0
    a_z = np.where(pos, w * a_hi, w * a_lo)
    b_sel = np.where(pos, b_hi, b_lo)
    c_z = c_theta + float(np.dot(g_theta, prior.mu)) + float(np.dot(w, b_sel))
    return a_z, c_z


def warped_logreg_lower_crown(
    l: np.ndarray,
    u: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    prior: LogCoshPrior,
) -> tuple[np.ndarray, float]:
    """
    Sound linear lower bound a_z^T z + c_z <= o_lr(mu + warp_scale * sinh(z)) on [l, u].
    1. Forward IBP: theta in [theta_l, theta_u] (since sinh is monotone),
       eta_n = X_n^T theta in [eta_l, eta_u].
    2. Secant upper bound on convex softplus(eta_n) over [eta_l, eta_u]:
       softplus(eta_n) <= s_n * eta_n + d_n  =>  o(theta) >= g_L^T theta + c_L.
    3. Sign-switched CROWN substitution of theta_j = mu_j + warp_scale_j * sinh(z_j).
    """
    th_l = prior.z_to_theta(l)
    th_u = prior.z_to_theta(u)
    th_m = 0.5 * (th_l + th_u)
    th_r = 0.5 * (th_u - th_l)
    eta_m = X @ th_m
    eta_r = np.abs(X) @ th_r
    eta_l = eta_m - eta_r
    eta_u = eta_m + eta_r

    sp_l = _softplus_np(eta_l)
    sp_u = _softplus_np(eta_u)
    span = eta_u - eta_l
    narrow = span < 1e-12
    s_sec = np.where(narrow, _sigmoid_np(eta_m), (sp_u - sp_l) / np.where(narrow, 1.0, span))
    # Ensure secant lies above both endpoints
    d_sec = np.maximum(sp_l - s_sec * eta_l, sp_u - s_sec * eta_u) + 1e-12 * np.maximum(1.0, np.abs(sp_u))

    # o(theta) >= sum((y - s_sec) * (X @ theta) - d_sec)
    g_theta = X.T @ (y - s_sec)
    c_theta = -float(np.sum(d_sec))

    a_lo, b_lo, a_hi, b_hi = sinh_linear_bounds_vec(l, u)
    w = g_theta * prior.warp_scale
    pos = w >= 0.0
    # For LOWER bound: w >= 0 needs lower bound of sinh; w < 0 needs upper bound of sinh
    a_z = np.where(pos, w * a_lo, w * a_hi)
    b_sel = np.where(pos, b_lo, b_hi)
    c_z = c_theta + float(np.dot(g_theta, prior.mu)) + float(np.dot(w, b_sel))
    return a_z, c_z


# =============================================================================
# 4. Core-Shell Warped Partitioner + Exact Sampler
# =============================================================================


def _init_core_shell_boxes(dim: int, r_core: float, r_outer: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Exact disjoint partition of [-r_outer, r_outer]^d into 1 core + 2d outer slabs."""
    ls = [np.full(dim, -r_core, dtype=np.float64)]
    us = [np.full(dim, r_core, dtype=np.float64)]
    for j in range(dim):
        # Slab j-: x_i in [-r_core, r_core] for i < j, [-r_outer, -r_core] for i == j, [-r_outer, r_outer] for i > j
        l_neg = np.full(dim, -r_outer, dtype=np.float64)
        u_neg = np.full(dim, r_outer, dtype=np.float64)
        l_neg[:j] = -r_core
        u_neg[:j] = r_core
        l_neg[j] = -r_outer
        u_neg[j] = -r_core
        ls.append(l_neg)
        us.append(u_neg)

        l_pos = l_neg.copy()
        u_pos = u_neg.copy()
        l_pos[j] = r_core
        u_pos[j] = r_outer
        ls.append(l_pos)
        us.append(u_pos)
    return ls, us


def _best_upper_bound_box(
    l: np.ndarray,
    u: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    prior: LogCoshPrior,
    m_global: float = 0.0,
    parent_ac: tuple[np.ndarray, float] | None = None,
    n_tan_iters: int = 3,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    """
    Compute best sound upper plane (a, c) on box [l, u], comparing:
      - global ceiling (0, m_global)
      - parent plane (if provided)
      - damped fixed-point warped CROWN planes
    """
    best_a = np.zeros(prior.dim, dtype=np.float64)
    best_c = float(m_global)
    best_lm, best_mean, best_var = prior.tilted_box_log_mass_and_moments(l, u, best_a, best_c, mode="upper")

    if parent_ac is not None:
        pa, pc = parent_ac
        lm_p, m_p, v_p = prior.tilted_box_log_mass_and_moments(l, u, pa, pc, mode="upper")
        if lm_p < best_lm:
            best_a, best_c, best_lm, best_mean, best_var = pa, pc, lm_p, m_p, v_p

    # Candidate 1: midpoint tangent, then damped fixed-point updates toward E_q[z]
    z_tan = 0.5 * (l + u)
    for it in range(n_tan_iters):
        th_tan = prior.z_to_theta(z_tan)
        a_c, c_c = warped_logreg_upper_crown(l, u, X, y, prior, theta_tan=th_tan)
        lm_c, m_c, v_c = prior.tilted_box_log_mass_and_moments(l, u, a_c, c_c, mode="upper")
        if lm_c < best_lm:
            best_a, best_c, best_lm, best_mean, best_var = a_c, c_c, lm_c, m_c, v_c
        # Move tangent toward tilted proposal mean (damped)
        z_tan = np.clip(0.5 * z_tan + 0.5 * m_c, l, u)

    return best_a, best_c, best_lm, best_mean, best_var


def run_asinh_warped_crown_os_star(
    name: str,
    nu: float,
    X: np.ndarray,
    y: np.ndarray,
    r_core: float,
    r_outer: float,
    max_boxes: int = 512,
    n_proposals: int = 16384,
    n_seg: int = 24,
    seed: int = 0,
) -> dict[str, Any]:
    dim = X.shape[1]
    prior = LogCoshPrior(dim=dim, nu=nu, n_seg=n_seg)
    m_global = 0.0

    # 1. Build Core-Shell partition in z-space
    t0 = time.perf_counter()
    ls, us = _init_core_shell_boxes(dim, r_core, r_outer)
    a_list: list[np.ndarray] = []
    c_list: list[float] = []
    lm_list: list[float] = []
    mean_list: list[np.ndarray] = []
    var_list: list[np.ndarray] = []

    for l_b, u_b in zip(ls, us):
        a_b, c_b, lm_b, m_b, v_b = _best_upper_bound_box(l_b, u_b, X, y, prior, m_global=m_global)
        a_list.append(a_b)
        c_list.append(c_b)
        lm_list.append(lm_b)
        mean_list.append(m_b)
        var_list.append(v_b)

    while len(ls) < max_boxes:
        k = int(np.argmax(lm_list))
        l_k, u_k = ls[k], us[k]
        a_k, c_k = a_list[k], c_list[k]
        m_k, v_k = mean_list[k], var_list[k]

        # Variance-weighted gradient-gap axis selection in z-space
        z_probe = np.clip(m_k, l_k, u_k)
        th_p = prior.z_to_theta(z_probe)
        g_th = X.T @ (y - _sigmoid_np(X @ th_p))
        g_z = g_th * (prior.warp_scale * np.cosh(z_probe))
        w_k = u_k - l_k
        w_eff = np.sqrt(np.maximum(v_k, 1e-12) * w_k)
        scores = w_eff * np.abs(a_k - g_z) + 1e-3 * w_eff
        j_star = int(np.argmax(scores))

        cut = 0.5 * (l_k[j_star] + u_k[j_star])
        l_L, u_L = l_k.copy(), u_k.copy()
        u_L[j_star] = cut
        l_R, u_R = l_k.copy(), u_k.copy()
        l_R[j_star] = cut

        a_L, c_L, lm_L, m_L, v_L = _best_upper_bound_box(
            l_L, u_L, X, y, prior, m_global=m_global, parent_ac=(a_k, c_k)
        )
        a_R, c_R, lm_R, m_R, v_R = _best_upper_bound_box(
            l_R, u_R, X, y, prior, m_global=m_global, parent_ac=(a_k, c_k)
        )

        # Replace k with left child, append right child
        ls[k], us[k], a_list[k], c_list[k], lm_list[k], mean_list[k], var_list[k] = (
            l_L, u_L, a_L, c_L, lm_L, m_L, v_L
        )
        ls.append(l_R)
        us.append(u_R)
        a_list.append(a_R)
        c_list.append(c_R)
        lm_list.append(lm_R)
        mean_list.append(m_R)
        var_list.append(v_R)

    t_build = time.perf_counter() - t0

    # Exterior tail mass in z-space
    log_tail_prob, _ = prior.log_tail_exterior(r_outer)
    log_mass_tail = m_global + log_tail_prob
    all_lms = np.array(lm_list + [log_mass_tail], dtype=np.float64)
    log_z_upper = float(sp_special.logsumexp(all_lms))

    # 2. Lower evidence bound across all K boxes
    t_lb0 = time.perf_counter()
    a_lo_list = []
    c_lo_list = []
    lm_lo_list = []
    for l_b, u_b in zip(ls, us):
        a_lb, c_lb = warped_logreg_lower_crown(l_b, u_b, X, y, prior)
        lm_lb, _, _ = prior.tilted_box_log_mass_and_moments(l_b, u_b, a_lb, c_lb, mode="lower")
        a_lo_list.append(a_lb)
        c_lo_list.append(c_lb)
        lm_lo_list.append(lm_lb)
    log_z_lower = float(sp_special.logsumexp(lm_lo_list))
    t_lower = time.perf_counter() - t_lb0
    width = log_z_upper - log_z_lower

    # 3. Exact i.i.d. OS* rejection sampling in z-space -> push forward to theta
    t_s0 = time.perf_counter()
    rng = np.random.default_rng(7000 + seed)
    K = len(ls)
    comp_probs = np.exp(all_lms - log_z_upper)
    comp_counts = rng.multinomial(n_proposals, comp_probs)

    n_acc = 0
    n_tail = int(comp_counts[K])
    upper_viols = 0
    lower_viols = 0
    max_upper_gap = -float("inf")
    min_lower_gap = float("inf")

    for k in range(K):
        nk = int(comp_counts[k])
        if nk == 0:
            continue
        z_k, log_pz_u = prior.sample_tilted_box(ls[k], us[k], a_list[k], nk, rng)
        log_pz_true = prior.log_pdf_np(z_k)
        th_k = prior.z_to_theta(z_k)
        eta_k = th_k @ X.T
        o_true = np.sum(y[None, :] * eta_k - _softplus_np(eta_k), axis=-1)
        o_u = z_k @ a_list[k] + c_list[k]
        o_l = z_k @ a_lo_list[k] + c_lo_list[k]

        # Joint upper envelope in z-space: log_pz_u + o_u >= log_pz_true + o_true
        u_gap = (log_pz_true + o_true) - (log_pz_u + o_u)
        l_gap = o_true - o_l
        max_upper_gap = max(max_upper_gap, float(np.max(u_gap)))
        min_lower_gap = min(min_lower_gap, float(np.min(l_gap)))
        upper_viols += int(np.sum(u_gap > 1e-9))
        lower_viols += int(np.sum(l_gap < -1e-9))

        log_u_rand = np.log(rng.uniform(1e-300, 1.0, size=nk))
        n_acc += int(np.sum(log_u_rand <= u_gap))

    if n_tail > 0:
        z_t = prior.sample_exterior_slabs(n_tail, r_outer, rng)
        th_t = prior.z_to_theta(z_t)
        eta_t = th_t @ X.T
        o_true = np.sum(y[None, :] * eta_t - _softplus_np(eta_t), axis=-1)
        u_gap = o_true - m_global
        max_upper_gap = max(max_upper_gap, float(np.max(u_gap)))
        upper_viols += int(np.sum(u_gap > 1e-9))
        log_u_rand = np.log(rng.uniform(1e-300, 1.0, size=n_tail))
        n_acc += int(np.sum(log_u_rand <= u_gap))

    t_sample = time.perf_counter() - t_s0
    acc_rate = n_acc / n_proposals
    log_z_hat = log_z_upper + math.log(acc_rate) if acc_rate > 0 else float("-inf")

    # 4. Independent Prior-IS reference log Z in theta-space (5 x 400,000 draws from Student-t(nu))
    rng_ref = np.random.default_rng(55555 + dim * 10 + int(nu))
    ref_lzs = []
    for _ in range(5):
        th_ref = rng_ref.standard_t(df=nu, size=(400_000, dim))
        # Chunked eval
        lws = []
        for i in range(0, 400_000, 50_000):
            et = th_ref[i : i + 50_000] @ X.T
            lws.append(np.sum(y[None, :] * et - _softplus_np(et), axis=-1))
        lw = np.concatenate(lws, axis=0)
        ref_lzs.append(float(sp_special.logsumexp(lw)) - math.log(400_000))
    log_z_ref = float(np.mean(ref_lzs))
    log_z_ref_sd = float(np.std(ref_lzs, ddof=1))

    assert upper_viols == 0 and lower_viols == 0, f"{name}: viol u={upper_viols} l={lower_viols}"
    assert log_z_lower <= log_z_ref <= log_z_upper, (
        f"{name}: ref {log_z_ref:.4f} outside [{log_z_lower:.4f}, {log_z_upper:.4f}]"
    )

    r_outer_theta = math.sqrt(nu) * math.sinh(r_outer)
    print(
        f"[asinh-warp {name:22s}] d={dim} nu={nu:g} R_z={r_core}/{r_outer} "
        f"(R_th={r_outer_theta:.1e}) K={K} | acc={100*acc_rate:5.2f}% ({n_acc}/{n_proposals}) | "
        f"enc=[{log_z_lower:.3f}, {log_z_upper:.3f}] W={width:.3f} "
        f"(ref={log_z_ref:.3f}+/-{log_z_ref_sd:.3f}) | tail={n_tail} viol={upper_viols}/{lower_viols} "
        f"t_bld={t_build:.2f}s"
    )
    return {
        "name": name,
        "dim": dim,
        "nu": nu,
        "r_core_z": r_core,
        "r_outer_z": r_outer,
        "r_outer_theta_equiv": r_outer_theta,
        "K": K,
        "accept_rate": acc_rate,
        "n_exact_draws": n_acc,
        "n_proposals": n_proposals,
        "n_tail_draws": n_tail,
        "log_z_lower": log_z_lower,
        "log_z_upper": log_z_upper,
        "width": width,
        "log_z_hat": log_z_hat,
        "log_z_ref": log_z_ref,
        "log_z_ref_sd": log_z_ref_sd,
        "log_mass_tail": log_mass_tail,
        "build_time_s": t_build,
        "lower_time_s": t_lower,
        "sample_time_s": t_sample,
        "draws_per_sec": n_acc / max(t_sample, 1e-9),
        "upper_violations": upper_viols,
        "lower_violations": lower_viols,
        "max_upper_gap": max_upper_gap,
        "min_lower_gap": min_lower_gap,
    }


def verify_sinh_and_logcosh_soundness() -> None:
    """Empirical grid soundness check for sinh linear bounds and LogCoshPrior segments."""
    rng = np.random.default_rng(1234)
    # 1. Test 2,000 random intervals (convex, concave, crossing, narrow, wide)
    for _ in range(2000):
        a = float(rng.uniform(-12.0, 12.0))
        b = float(rng.uniform(-12.0, 12.0))
        l, u = min(a, b), max(a, b)
        a_lo, b_lo, a_hi, b_hi = sinh_linear_bounds_1d(l, u)
        zs = np.linspace(l, u, 101)
        vals = np.sinh(zs)
        assert np.all(a_lo * zs + b_lo <= vals + 1e-11), f"sinh lower viol on [{l}, {u}]"
        assert np.all(a_hi * zs + b_hi >= vals - 1e-11), f"sinh upper viol on [{l}, {u}]"

    # 2. Test LogCoshPrior tangent upper and secant lower bounds
    for nu in (1.0, 3.0, 5.0):
        pr = LogCoshPrior(dim=1, nu=nu, n_seg=24)
        for l, u in [(-20.0, 20.0), (-3.0, 5.0), (2.0, 15.0), (-10.0, -1.0)]:
            for mode in ("upper", "lower"):
                t0, t1, slope, val0 = pr._segments_1d(l, u, mode=mode)
                for i in range(len(t0)):
                    zs = np.linspace(t0[i], t1[i], 25)
                    exact = pr.log_pdf_1d(zs)
                    bnd = val0[i] + slope[i] * (zs - t0[i])
                    if mode == "upper":
                        assert np.all(bnd >= exact - 1e-12)
                    else:
                        assert np.all(bnd <= exact + 1e-12)
    print("Grid soundness verification for sinh bounds & LogCoshPrior: PASSED (2000 intervals + 3 nu values)")


def run_asinh_chart_theta_crown(
    name: str,
    nu: float,
    X: np.ndarray,
    y: np.ndarray,
    r_core_z: float,
    r_outer_z: float,
    max_boxes: int = 512,
    n_proposals: int = 16384,
    n_seg: int = 40,
    seed: int = 0,
) -> dict[str, Any]:
    """
    `asinh`-chart partitioning + theta-space concave CROWN-OS*.
    Partitions and bisects boxes in warped coordinates z_j = asinh(theta_j / (sqrt(nu)*s_j))
    on [-r_outer_z, r_outer_z]^d (covering theta up to sqrt(nu)*sinh(r_outer_z) with
    exponentially suppressed exterior tail mass), while keeping the linear likelihood
    envelope o(theta) <= a_theta^T theta + c_theta in theta-space (zero sinh-linearization
    slack!) and integrating against the exact 1D-factorized StudentTPrior on each
    mapped box [theta_l, theta_u] = [sqrt(nu)*sinh(l_z), sqrt(nu)*sinh(u_z)].
    """
    dim = X.shape[1]
    z_prior = LogCoshPrior(dim=dim, nu=nu, n_seg=24)
    th_prior = ngp.StudentTPrior(dim=dim, nu=nu)
    m_global = 0.0

    def _box_upper_theta(
        l_th: np.ndarray,
        u_th: np.ndarray,
        parent_ac: tuple[np.ndarray, float] | None = None,
        n_tan_iters: int = 3,
    ) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
        best_a = np.zeros(dim, dtype=np.float64)
        best_c = float(m_global)
        best_lm, best_m, best_v = ngp.tilted_prior_box_upper_and_moments(
            th_prior, l_th, u_th, best_a, best_c, n_seg_t=n_seg
        )
        if parent_ac is not None:
            pa, pc = parent_ac
            lm_p, m_p, v_p = ngp.tilted_prior_box_upper_and_moments(
                th_prior, l_th, u_th, pa, pc, n_seg_t=n_seg
            )
            if lm_p < best_lm:
                best_a, best_c, best_lm, best_m, best_v = pa, pc, lm_p, m_p, v_p

        # Start tangent at asinh-midpoint (which is near the mode even on huge shells!)
        th_tan = z_prior.z_to_theta(0.5 * (np.arcsinh(l_th / z_prior.warp_scale) + np.arcsinh(u_th / z_prior.warp_scale)))
        for _ in range(n_tan_iters):
            eta = X @ th_tan
            o_val = float(np.sum(y * eta - _softplus_np(eta)))
            g_th = X.T @ (y - _sigmoid_np(eta))
            c_th = o_val - float(np.dot(g_th, th_tan))
            lm_c, m_c, v_c = ngp.tilted_prior_box_upper_and_moments(
                th_prior, l_th, u_th, g_th, c_th, n_seg_t=n_seg
            )
            if lm_c < best_lm:
                best_a, best_c, best_lm, best_m, best_v = g_th, c_th, lm_c, m_c, v_c
            # Damped update in z-space so large outer shells don't overshoot
            z_cur = np.arcsinh(th_tan / z_prior.warp_scale)
            z_mc = np.arcsinh(np.clip(m_c, l_th, u_th) / z_prior.warp_scale)
            th_tan = np.clip(z_prior.z_to_theta(0.5 * z_cur + 0.5 * z_mc), l_th, u_th)

        return best_a, best_c, best_lm, best_m, best_v

    def _box_lower_theta(l_th: np.ndarray, u_th: np.ndarray) -> tuple[np.ndarray, float, float]:
        th_m = 0.5 * (l_th + u_th)
        th_r = 0.5 * (u_th - l_th)
        eta_m = X @ th_m
        eta_r = np.abs(X) @ th_r
        eta_l = eta_m - eta_r
        eta_u = eta_m + eta_r
        sp_l = _softplus_np(eta_l)
        sp_u = _softplus_np(eta_u)
        span = eta_u - eta_l
        narrow = span < 1e-12
        s_sec = np.where(narrow, _sigmoid_np(eta_m), (sp_u - sp_l) / np.where(narrow, 1.0, span))
        d_sec = np.maximum(sp_l - s_sec * eta_l, sp_u - s_sec * eta_u) + 1e-12 * np.maximum(1.0, np.abs(sp_u))
        g_l = X.T @ (y - s_sec)
        c_l = -float(np.sum(d_sec))
        lm_l = ngp.tilted_prior_box_lower(
            th_prior, l_th, u_th, g_l, c_l, n_seg_t=n_seg
        )
        return g_l, c_l, lm_l

    t0 = time.perf_counter()
    # Core-Shell initialization in z-space -> exact mapped theta-boxes!
    ls_z, us_z = _init_core_shell_boxes(dim, r_core_z, r_outer_z)
    a_list, c_list, lm_list, m_list, v_list = [], [], [], [], []
    for lz, uz in zip(ls_z, us_z):
        l_th, u_th = z_prior.z_to_theta(lz), z_prior.z_to_theta(uz)
        a_b, c_b, lm_b, m_b, v_b = _box_upper_theta(l_th, u_th)
        a_list.append(a_b)
        c_list.append(c_b)
        lm_list.append(lm_b)
        m_list.append(m_b)
        v_list.append(v_b)

    while len(ls_z) < max_boxes:
        k = int(np.argmax(lm_list))
        lz, uz = ls_z[k], us_z[k]
        l_th, u_th = z_prior.z_to_theta(lz), z_prior.z_to_theta(uz)
        a_k, c_k = a_list[k], c_list[k]
        m_k, v_k = m_list[k], v_list[k]

        # Score axes in z-space width * |grad gap| so huge outer shells get bisected cleanly
        th_probe = np.clip(m_k, l_th, u_th)
        g_th = X.T @ (y - _sigmoid_np(X @ th_probe))
        w_z = uz - lz
        # Effective spread in z-space
        z_probe = np.arcsinh(th_probe / z_prior.warp_scale)
        std_th = np.sqrt(np.maximum(v_k, 1e-12))
        dtheta_dz = z_prior.warp_scale * np.cosh(z_probe)
        std_z = np.minimum(w_z, std_th / np.maximum(dtheta_dz, 1e-12))
        w_eff = np.sqrt(np.maximum(std_z * std_z, 1e-12) * w_z)
        scores = w_eff * np.abs((a_k - g_th) * dtheta_dz) + 1e-3 * w_eff
        j_star = int(np.argmax(scores))

        # Bisect at z-midpoint (= geometric / asinh-midpoint in theta!)
        cut_z = 0.5 * (lz[j_star] + uz[j_star])
        lz_L, uz_L = lz.copy(), uz.copy()
        uz_L[j_star] = cut_z
        lz_R, uz_R = lz.copy(), uz.copy()
        lz_R[j_star] = cut_z

        a_L, c_L, lm_L, m_L, v_L = _box_upper_theta(
            z_prior.z_to_theta(lz_L), z_prior.z_to_theta(uz_L), parent_ac=(a_k, c_k)
        )
        a_R, c_R, lm_R, m_R, v_R = _box_upper_theta(
            z_prior.z_to_theta(lz_R), z_prior.z_to_theta(uz_R), parent_ac=(a_k, c_k)
        )

        ls_z[k], us_z[k], a_list[k], c_list[k], lm_list[k], m_list[k], v_list[k] = (
            lz_L, uz_L, a_L, c_L, lm_L, m_L, v_L
        )
        ls_z.append(lz_R)
        us_z.append(uz_R)
        a_list.append(a_R)
        c_list.append(c_R)
        lm_list.append(lm_R)
        m_list.append(m_R)
        v_list.append(v_R)

    t_build = time.perf_counter() - t0

    # Exact exterior tail mass in z-space (identical to theta outside [-R_th, R_th]^d!)
    log_tail_prob, _ = z_prior.log_tail_exterior(r_outer_z)
    log_mass_tail = m_global + log_tail_prob
    all_lms = np.array(lm_list + [log_mass_tail], dtype=np.float64)
    log_z_upper = float(sp_special.logsumexp(all_lms))

    # Lower evidence bound
    t_lb0 = time.perf_counter()
    a_lo_list, c_lo_list, lm_lo_list = [], [], []
    for lz, uz in zip(ls_z, us_z):
        a_lb, c_lb, lm_lb = _box_lower_theta(z_prior.z_to_theta(lz), z_prior.z_to_theta(uz))
        a_lo_list.append(a_lb)
        c_lo_list.append(c_lb)
        lm_lo_list.append(lm_lb)
    log_z_lower = float(sp_special.logsumexp(lm_lo_list))
    t_lower = time.perf_counter() - t_lb0
    width = log_z_upper - log_z_lower

    # Exact i.i.d. OS* rejection sampling
    t_s0 = time.perf_counter()
    rng = np.random.default_rng(7100 + seed)
    K = len(ls_z)
    comp_probs = np.exp(all_lms - log_z_upper)
    comp_counts = rng.multinomial(n_proposals, comp_probs)

    n_acc = 0
    n_tail = int(comp_counts[K])
    upper_viols = 0
    lower_viols = 0
    max_upper_gap = -float("inf")
    min_lower_gap = float("inf")

    for k in range(K):
        nk = int(comp_counts[k])
        if nk == 0:
            continue
        l_th, u_th = z_prior.z_to_theta(ls_z[k]), z_prior.z_to_theta(us_z[k])
        th_k, log_env_u = ngp.sample_tilted_prior_box_exact(
            th_prior, l_th, u_th, a_list[k], c_list[k], nk, rng, n_seg_t=n_seg
        )
        log_p0_true = th_prior.log_pdf_np(th_k)
        eta_k = th_k @ X.T
        o_true = np.sum(y[None, :] * eta_k - _softplus_np(eta_k), axis=-1)
        o_l = th_k @ a_lo_list[k] + c_lo_list[k]

        u_gap = (log_p0_true + o_true) - log_env_u
        l_gap = o_true - o_l
        max_upper_gap = max(max_upper_gap, float(np.max(u_gap)))
        min_lower_gap = min(min_lower_gap, float(np.min(l_gap)))
        upper_viols += int(np.sum(u_gap > 1e-9))
        lower_viols += int(np.sum(l_gap < -1e-9))

        log_u_rand = np.log(rng.uniform(1e-300, 1.0, size=nk))
        n_acc += int(np.sum(log_u_rand <= u_gap))

    if n_tail > 0:
        z_t = z_prior.sample_exterior_slabs(n_tail, r_outer_z, rng)
        th_t = z_prior.z_to_theta(z_t)
        eta_t = th_t @ X.T
        o_true = np.sum(y[None, :] * eta_t - _softplus_np(eta_t), axis=-1)
        u_gap = o_true - m_global
        max_upper_gap = max(max_upper_gap, float(np.max(u_gap)))
        upper_viols += int(np.sum(u_gap > 1e-9))
        log_u_rand = np.log(rng.uniform(1e-300, 1.0, size=n_tail))
        n_acc += int(np.sum(log_u_rand <= u_gap))

    t_sample = time.perf_counter() - t_s0
    acc_rate = n_acc / n_proposals
    log_z_hat = log_z_upper + math.log(acc_rate) if acc_rate > 0 else float("-inf")

    # Independent Prior-IS reference log Z (5 x 400,000 draws from Student-t(nu))
    rng_ref = np.random.default_rng(55555 + dim * 10 + int(nu))
    ref_lzs = []
    for _ in range(5):
        th_ref = rng_ref.standard_t(df=nu, size=(400_000, dim))
        lws = []
        for i in range(0, 400_000, 50_000):
            et = th_ref[i : i + 50_000] @ X.T
            lws.append(np.sum(y[None, :] * et - _softplus_np(et), axis=-1))
        lw = np.concatenate(lws, axis=0)
        ref_lzs.append(float(sp_special.logsumexp(lw)) - math.log(400_000))
    log_z_ref = float(np.mean(ref_lzs))
    log_z_ref_sd = float(np.std(ref_lzs, ddof=1))

    assert upper_viols == 0 and lower_viols == 0, f"{name}: viol u={upper_viols} l={lower_viols}"
    assert log_z_lower <= log_z_ref <= log_z_upper, (
        f"{name}: ref {log_z_ref:.4f} outside [{log_z_lower:.4f}, {log_z_upper:.4f}]"
    )

    r_outer_theta = math.sqrt(nu) * math.sinh(r_outer_z)
    print(
        f"[asinh-chart {name:24s}] d={dim} nu={nu:g} R_z={r_core_z}/{r_outer_z} "
        f"(R_th={r_outer_theta:.1e}) K={K} | acc={100*acc_rate:5.2f}% ({n_acc}/{n_proposals}) | "
        f"enc=[{log_z_lower:.3f}, {log_z_upper:.3f}] W={width:.3f} "
        f"(ref={log_z_ref:.3f}+/-{log_z_ref_sd:.3f}) | tail={n_tail} viol={upper_viols}/{lower_viols} "
        f"t_bld={t_build:.2f}s"
    )
    return {
        "name": name,
        "variant": "asinh_chart_theta_crown",
        "dim": dim,
        "nu": nu,
        "r_core_z": r_core_z,
        "r_outer_z": r_outer_z,
        "r_outer_theta_equiv": r_outer_theta,
        "K": K,
        "accept_rate": acc_rate,
        "n_exact_draws": n_acc,
        "n_proposals": n_proposals,
        "n_tail_draws": n_tail,
        "log_z_lower": log_z_lower,
        "log_z_upper": log_z_upper,
        "width": width,
        "log_z_hat": log_z_hat,
        "log_z_ref": log_z_ref,
        "log_z_ref_sd": log_z_ref_sd,
        "log_mass_tail": log_mass_tail,
        "build_time_s": t_build,
        "lower_time_s": t_lower,
        "sample_time_s": t_sample,
        "draws_per_sec": n_acc / max(t_sample, 1e-9),
        "upper_violations": upper_viols,
        "lower_violations": lower_viols,
        "max_upper_gap": max_upper_gap,
        "min_lower_gap": min_lower_gap,
    }


def main() -> None:
    verify_sinh_and_logcosh_soundness()

    # Exact same problems as run_nongaussian_prior_suite() in run_scaleup_bench.py
    _, _, X4, y4 = ngp.make_logreg_problem(dim=4, n_obs=20, seed=0)
    _, _, X6, y6 = ngp.make_logreg_problem(dim=6, n_obs=20, seed=0)

    rows = []

    # 1. Pure z-space asinh CROWN (linearizing sinh(z) in z-space)
    specs_z = [
        ("logreg_4d_cauchy_z_k256", 1.0, X4, y4, 2.0, 20.0, 256, 28),
        ("logreg_4d_t3_z_k512", 3.0, X4, y4, 2.0, 8.0, 512, 24),
        ("logreg_6d_t5_z_k512", 5.0, X6, y6, 2.0, 6.0, 512, 24),
    ]
    for name, nu, X, y, rc, ro, K, nseg in specs_z:
        r = run_asinh_warped_crown_os_star(
            name, nu, X, y, r_core=rc, r_outer=ro, max_boxes=K, n_proposals=16384, n_seg=nseg
        )
        r["variant"] = "pure_z_crown"
        rows.append(r)

    # 2. asinh-chart partitioning + theta-space concave CROWN
    specs_chart = [
        ("logreg_4d_cauchy_chart_k256", 1.0, X4, y4, 2.0, 20.0, 256, 48),
        ("logreg_4d_cauchy_chart_k512", 1.0, X4, y4, 2.0, 20.0, 512, 48),
        ("logreg_4d_t3_chart_k512", 3.0, X4, y4, 2.0, 8.0, 512, 40),
        ("logreg_4d_t5_chart_k512", 5.0, X4, y4, 2.0, 6.0, 512, 32),
        ("logreg_6d_t5_chart_k512", 5.0, X6, y6, 2.0, 6.0, 512, 32),
    ]
    for name, nu, X, y, rc, ro, K, nseg in specs_chart:
        rows.append(
            run_asinh_chart_theta_crown(
                name, nu, X, y, r_core_z=rc, r_outer_z=ro, max_boxes=K, n_proposals=16384, n_seg=nseg
            )
        )

    csv_path = RESULTS_DIR / "asinh_warp_results.csv"
    fieldnames = sorted({k for r in rows for k in r.keys()})
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = RESULTS_DIR / "asinh_warp_results.json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    # Write Typst comparison table (unwarped theta-space vs pure z-CROWN vs asinh-chart theta-CROWN)
    _write_typst_table(rows, TABLES_DIR / "table_asinh_warp.typ")
    print(f"\nSaved {len(rows)} rows to {csv_path}, {json_path}, and table_asinh_warp.typ")


def _write_typst_table(rows: list[dict[str, Any]], out_path: Path) -> None:
    unwarped = {}
    with open(RESULTS_DIR / "nongaussian_prior_results.csv") as f:
        for r in csv.DictReader(f):
            unwarped[r["name"]] = r

    by_name = {r["name"]: r for r in rows}

    groups = [
        ("LogReg 4D, Cauchy ($nu=1, K=256$)", "logreg_4d_cauchy_nu1", "logreg_4d_cauchy_z_k256", "logreg_4d_cauchy_chart_k256"),
        ("LogReg 4D, Cauchy ($nu=1, K=512$)", None, None, "logreg_4d_cauchy_chart_k512"),
        ("LogReg 4D, Student-$t_3$ ($K=512$)", "logreg_4d_t3_k512", "logreg_4d_t3_z_k512", "logreg_4d_t3_chart_k512"),
        ("LogReg 4D, Student-$t_5$ ($K=512$)", "logreg_4d_t5_k512", None, "logreg_4d_t5_chart_k512"),
        ("LogReg 6D, Student-$t_5$ ($K=512$)", "logreg_6d_t5_k512", "logreg_6d_t5_z_k512", "logreg_6d_t5_chart_k512"),
    ]

    lines = [
        "#table(",
        "  columns: (auto, auto, auto, auto, auto, auto, auto),",
        "  align: (left, left, right, right, right, right, right),",
        "  stroke: none,",
        "  table.hline(stroke: 1pt),",
        "  table.header(",
        "    [*Target*], [*Chart / Bounds*], [*$R_" + '"outer"' + "$*], [*Accept (%)*], [*Width*], [*$log Z_" + '"ref"' + "$*], [*Tail draws*],",
        "  ),",
        "  table.hline(stroke: 0.5pt),",
    ]
    for idx, (label, u_key, z_key, c_key) in enumerate(groups):
        rc = by_name[c_key]
        ref_str = f"{rc['log_z_ref']:.2f}"
        first = True
        if u_key is not None and u_key in unwarped:
            ru = unwarped[u_key]
            lines.append(
                f"  [{label}], [Unwarped $theta$], [{float(ru['outer_radius']):.0f}], "
                f"[{100*float(ru['accept_rate']):.2f}], [{float(ru['enclosure_width']):.2f}], "
                f"[{ref_str}], [{int(ru['n_tail_draws'])}],"
            )
            first = False
        if z_key is not None and z_key in by_name:
            rz = by_name[z_key]
            lbl = label if first else ""
            first = False
            lines.append(
                f"  [{lbl}], [Pure $op(\"asinh\")$ $z$-CROWN], "
                f"[{rz['r_outer_z']:.0f} ($theta approx {rz['r_outer_theta_equiv']:.0e}$)], "
                f"[{100*rz['accept_rate']:.2f}], [{rz['width']:.2f}], "
                f"[{ref_str}], [{rz['n_tail_draws']}],"
            )
        lbl = label if first else ""
        lines.append(
            f"  [{lbl}], [$op(\"asinh\")$-chart + $theta$-CROWN], "
            f"[{rc['r_outer_z']:.0f} ($theta approx {rc['r_outer_theta_equiv']:.0e}$)], "
            f"[*{100*rc['accept_rate']:.2f}*], [*{rc['width']:.2f}*], "
            f"[{ref_str}], [{rc['n_tail_draws']}],"
        )
        if idx < len(groups) - 1:
            lines.append("  table.hline(stroke: 0.3pt),")

    lines.append("  table.hline(stroke: 1pt),")
    lines.append(")")
    out_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
