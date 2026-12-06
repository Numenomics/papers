"""Jet-Sheaf Atlas: Radial Taylor-Mode Collapse on Overlap-Glued Local Atlases.

Combines 4th-order jax.experimental.jet radial-ray collapse in log-radius
coordinates with overlap-graph synchronized local atlases, smooth Partition of
Unity, pilot-gated curved-chart triangular affine-quadratic-scale radial jets,
holonomy-driven chart splitting, frozen Angular Central Gaussian (ACG)
directional tilting, and a spectral-residual-gated Matrix-Free DPLR backend
for high-dimensional (d > 150) structured posteriors.

Strict two-phase execution:
  Phase 0/1 (plan_key): discover_charts -> plan_atlas -> FrozenAtlas
  Phase 2   (exec_key): execute_frozen_atlas -> exact Tier 2 IS draws & log Z
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.jet import jet
from jax.scipy.special import gammaln, logsumexp
from scipy.optimize import minimize
from scipy.special import ndtri
from scipy.stats import qmc

jax.config.update("jax_enable_x64", True)


# =============================================================================
# 1. Atlas Data Structure & Smooth Partition of Unity
# =============================================================================


@dataclass(frozen=True)
class FrozenAtlas:
    """Immutable atlas frozen at the end of Phase 1 (plan_key)."""

    mus: jax.Array            # (M, d) chart origins
    Ls: jax.Array             # (M, d, d) lower-triangular Cholesky factors
    L_invs: jax.Array         # (M, d, d) precomputed L_k^{-1}
    log_det_Ls: jax.Array     # (M,) log |det L_k|
    acg_As: jax.Array         # (M, d, d) lower-triangular ACG shape factors A_k (Lambda_k = A_k A_k^T)
    acg_A_invs: jax.Array     # (M, d, d) precomputed A_k^{-1}
    log_det_acg_As: jax.Array # (M,) log |det A_k|
    pis: jax.Array            # (M,) frozen synchronized chart allocation weights
    pou_beta: float           # overlap temperature parameter
    t_df: float               # radial Student-t degrees of freedom
    infl: float               # radial scale inflation safety factor
    nerve_holonomy: float     # max triple-overlap cycle residual diagnostic
    n_nerve_edges: int        # number of edges in the overlap graph
    n_nerve_triangles: int    # number of 3-cliques (triangles) in the overlap graph
    n_holonomy_splits: int = 0 # bridge charts inserted by cycle-residual splitting
    n_ridge_spawns: int = 0    # tangent charts spawned by pilot-residual ridge-chain spawning
    n_acg_tilted: int = 0      # charts with non-identity frozen ACG shape factor
    # Optional curved-chart triangular affine-quadratic-scale diffeomorphism parameters
    is_curved: bool = False
    n_curved_charts: int = 0
    curved_Qs: jax.Array | None = None      # (M, d, d) orthogonal frames Q_k in SO(d)
    curved_log_ss: jax.Array | None = None  # (M, d) diagonal log-scales
    curved_As: jax.Array | None = None      # (M, d, d) strictly lower-triangular scale-shear
    curved_Cs: jax.Array | None = None      # (M, d, d) strictly lower-triangular linear shear
    curved_Ws: jax.Array | None = None      # (M, d, d) strictly lower-triangular quadratic shear
    curved_c_max: float = 12.0


def log_sphere_area(d: int) -> jax.Array:
    """Log surface area of the unit sphere S^{d-1} in R^d."""
    return jnp.log(2.0) + 0.5 * d * jnp.log(jnp.pi) - gammaln(0.5 * d)


def acg_log_density(
    u: jax.Array,
    A_inv: jax.Array,
    log_det_A: jax.Array,
) -> jax.Array:
    """Exact log-density of ACG(A A^T) on S^{d-1} w.r.t. surface area measure d sigma(u).

    log q_{k,ang}(u) = -log Omega_d - (1/2) log |det Lambda_k| - (d/2) log(u^T Lambda_k^{-1} u)
    where Lambda_k = A_k A_k^T, so (1/2) log |det Lambda_k| = log |det A_k|
    and u^T Lambda_k^{-1} u = ||A_k^{-1} u||_2^2.
    """
    d = u.shape[0]
    w = A_inv @ u
    quad = jnp.maximum(jnp.sum(w**2), 1e-30)
    return -log_sphere_area(d) - log_det_A - 0.5 * d * jnp.log(quad)


def log_pou_weights(
    theta: jax.Array,
    mus: jax.Array,
    L_invs: jax.Array,
    log_det_Ls: jax.Array,
    beta: float,
    shift: jax.Array | None = None,
    chart_mask: jax.Array | None = None,
) -> jax.Array:
    """Compute log rho_k(theta) for all charts k=1..M simultaneously. Shape: (M,).

    When ``shift`` is supplied (a constant primal scalar), uses shift-stabilized
    ``shift + log(sum(mask * exp(logits - shift)))`` which traces cleanly through
    ``jax.experimental.jet`` to arbitrary Taylor order.
    """
    diffs = theta[None, :] - mus                        # (M, d)
    whitened = jnp.einsum("mij,mj->mi", L_invs, diffs)  # (M, d)
    maha_sq = jnp.sum(whitened**2, axis=-1)             # (M,)
    logits = -0.5 * maha_sq / beta - log_det_Ls
    if chart_mask is None:
        if shift is None:
            return logits - logsumexp(logits)
        lse = shift + jnp.log(jnp.sum(jnp.exp(logits - shift)))
        return logits - lse
    if shift is None:
        masked_logits = jnp.where(chart_mask > 0.5, logits, -jnp.inf)
        return logits - logsumexp(masked_logits)
    # Mask padded slots BEFORE exponentiation so inactive logits cannot produce 0 * inf = NaN
    safe_diff = jnp.where(chart_mask > 0.5, logits - shift, 0.0)
    exp_terms = jnp.where(chart_mask > 0.5, jnp.exp(safe_diff), 0.0)
    lse = shift + jnp.log(jnp.sum(exp_terms))
    return logits - lse


# =============================================================================
# 2. Core #77 Primitive: 4th-Order jax.jet Ray Builder + SAS-Student-t Law
# =============================================================================


def _student_t_logpdf(xi: jax.Array, df: float) -> jax.Array:
    c = gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df) - 0.5 * jnp.log(df * jnp.pi)
    return c - 0.5 * (df + 1.0) * jnp.log1p((xi**2) / df)


def _scalar_jet4(
    fn: Callable[[jax.Array], jax.Array],
    s_cur: jax.Array,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Evaluate exact (h0, (h1, h2, h3, h4)) via 4th-order jax.experimental.jet.

    Falls back to exact 4th-order scalar AD only if the user's log_prob_fn
    contains a primitive without a jet rule (e.g., jax.scipy.special.logsumexp).
    """
    one = jnp.asarray(1.0, dtype=s_cur.dtype)
    zero = jnp.asarray(0.0, dtype=s_cur.dtype)
    try:
        h0, (h1, h2, h3, h4) = jet(fn, (s_cur,), ((one, zero, zero, zero),))
        return h0, (h1, h2, h3, h4)
    except (jax.errors.UnexpectedTracerError, NotImplementedError, AttributeError, KeyError, TypeError):
        d1_fn = jax.grad(fn)
        d2_fn = jax.grad(d1_fn)
        d3_fn = jax.grad(d2_fn)
        d4_fn = jax.grad(d3_fn)
        return fn(s_cur), (d1_fn(s_cur), d2_fn(s_cur), d3_fn(s_cur), d4_fn(s_cur))


def fit_ray_sas_t(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    k_idx: int,
    u: jax.Array,
    mus: jax.Array,
    Ls: jax.Array,
    L_invs: jax.Array,
    log_det_Ls: jax.Array,
    pou_beta: float,
    t_df: float = 5.0,
    infl: float = 1.08,
    chart_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Deterministic ray builder using 2 scalar 4th-order jax.jet calls.

    Evaluates h_{k,u}(s) = log_p(mu_k + e^s L_k u) + log_rho_k(...) + d * s
    and fits exact SAS-Student-t parameters (s_loc, tau, eps, delta).
    """
    d = u.shape[0]
    mu_k = mus[k_idx]
    ray_dir = Ls[k_idx] @ u
    kappa_min = 0.25

    def _damped_halley_step(s_cur: jax.Array, max_step: float):
        s_clamped = jnp.clip(s_cur, -10.0, 10.0)
        # Constant primal shift for overflow-free jet-compatible log_pou_weights
        th_cur = mu_k + jnp.exp(s_clamped) * ray_dir
        diffs_cur = th_cur[None, :] - mus
        w_cur = jnp.einsum("mij,mj->mi", L_invs, diffs_cur)
        logits_cur = -0.5 * jnp.sum(w_cur**2, axis=-1) / pou_beta - log_det_Ls
        if chart_mask is not None:
            logits_cur = jnp.where(chart_mask > 0.5, logits_cur, -jnp.inf)
        pou_shift = jax.lax.stop_gradient(jnp.max(logits_cur))

        def h_ku(s: jax.Array) -> jax.Array:
            theta = mu_k + jnp.exp(s) * ray_dir
            lp = log_prob_fn(theta)
            l_rho = log_pou_weights(
                theta, mus, L_invs, log_det_Ls, pou_beta, shift=pou_shift, chart_mask=chart_mask
            )[k_idx]
            return lp + l_rho + d * s

        h0, (h1, h2, h3, h4) = _scalar_jet4(h_ku, s_clamped)
        denom = 2.0 * h2 * h2 - h1 * h3
        safe_denom = jnp.where(jnp.abs(denom) > 1e-8, denom, jnp.copysign(1e-8, denom))
        halley = -2.0 * h1 * h2 / safe_denom
        good_concave = (h2 < -kappa_min) & (denom > 0.0) & jnp.isfinite(halley)
        ascent = jnp.where(jnp.isfinite(h1), 0.25 * h1, 0.0)
        delta_s = jnp.clip(jnp.where(good_concave, halley, ascent), -max_step, max_step)
        return jnp.clip(s_clamped + delta_s, -10.0, 10.0), (h0, h1, h2, h3, h4)

    # 5 damped Halley steps from whitened Gaussian thin-shell anchor s0 = 0.5 * log(d)
    # so high-d heavy-tailed targets (where shell shift Delta_s = 0.5 * log(1 + d / nu)
    # reaches +2.56 at d=500, nu=3) converge to s* and evaluate (h2, h3, h4) at the peak.
    s0 = 0.5 * jnp.log(jnp.asarray(d, dtype=u.dtype))
    s1, _ = _damped_halley_step(s0, max_step=3.0)
    s2, _ = _damped_halley_step(s1, max_step=2.0)
    s3, _ = _damped_halley_step(s2, max_step=1.5)
    s4, _ = _damped_halley_step(s3, max_step=1.0)
    s_star, (_, h1, h2, h3, h4) = _damped_halley_step(s4, max_step=0.5)

    kappa2 = jnp.clip(jnp.where(jnp.isfinite(h2), -h2, 1.0), kappa_min, 1e6)
    gamma3 = jnp.where(jnp.isfinite(h3), h3 / (kappa2**1.5), 0.0)
    gamma4 = jnp.where(jnp.isfinite(h4), h4 / (kappa2**2.0), 0.0)

    delta = jnp.clip(1.0 - 0.12 * gamma4, 0.90, 1.40)
    eps = jnp.clip(gamma3 / 3.0, -0.90, 0.90)
    tau = infl * jnp.sqrt((1.0 + (delta**2) / t_df) / kappa2)
    s_loc = s_star - tau * jnp.sinh(eps / delta)
    return s_loc, tau, eps, delta


def _generate_rqmc_normals_np(
    counts: list[int],
    dim: int,
    key: jax.Array,
) -> jax.Array:
    """Generate randomized Sobol spherical prevectors per chart with exact uniform directions.

    For each chart k with R_k rays:
      1. Draws R_k scrambled Sobol points v_{k,r} in [0, 1)^d (SciPy default
         30-bit linear matrix scramble plus digital shift) and clips to
         [1e-12, 1 - 1e-12].
      2. Maps via inverse-normal CDF z'_{k,r} = Phi^{-1}(v_{k,r}), replacing any
         exact zero prevector (e.g., v = 0.5 in 1D) with e_1.
      3. Applies an independent Haar-uniform random orthogonal rotation Q_k in O(d):
         z_{k,r} = Q_k z'_{k,r}.

    Conditional on any fixed nonzero prevector z'_{k,r}, the independent Haar
    rotation makes z_{k,r} / ||z_{k,r}||_2 exactly uniform on S^{d-1} (regardless
    of coordinate clipping or non-power-of-2 R_k), so projecting through any
    frozen ACG factor A_k yields exact marginal ACG(A_k A_k^T) on S^{d-1}.
    """
    seed = int(jax.random.randint(key, (), 0, 2**31 - 1))
    master_rng = np.random.default_rng(seed)
    blocks: list[np.ndarray] = []

    for r_k in counts:
        if r_k <= 0:
            continue
        chart_seed = int(master_rng.integers(0, 2**31 - 1))
        rng_k = np.random.default_rng(chart_seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            sampler = qmc.Sobol(d=dim, scramble=True, rng=rng_k)
            u_qmc = sampler.random(n=r_k)
        u_qmc = np.clip(u_qmc, 1e-12, 1.0 - 1e-12)
        z_sobol = ndtri(u_qmc)
        # Guard against exact zero prevector (e.g. 1D grid hitting 0.5 -> ndtri(0.5) = 0)
        zero_rows = np.linalg.norm(z_sobol, axis=1) == 0.0
        if np.any(zero_rows):
            z_sobol[zero_rows, 0] = 1.0

        # Exact Haar-uniform random orthogonal matrix Q_k in O(d) via QR
        G = rng_k.standard_normal((dim, dim))
        Q, R = np.linalg.qr(G)
        diag_sign = np.sign(np.diag(R))
        diag_sign[diag_sign == 0.0] = 1.0
        Q = Q * diag_sign[None, :]
        blocks.append(z_sobol @ Q.T)

    return jnp.asarray(np.concatenate(blocks, axis=0), dtype=jnp.float64)


def _estimate_pareto_khat_np(log_weights: np.ndarray) -> float:
    """Lightweight Zhang & Stephens (2009) PSIS Pareto k-hat diagnostic for Phase 1."""
    lw = np.asarray(log_weights, dtype=np.float64).ravel()
    if lw.size < 20 or np.any(np.isnan(lw)) or np.any(np.isposinf(lw)):
        return float("inf")
    max_lw = float(np.max(lw))
    if not np.isfinite(max_lw):
        return float("inf")
    lw_c = lw - max_lw
    if np.allclose(lw_c, lw_c[0], atol=1e-12):
        return 0.0

    w = np.exp(lw_c)
    w_sorted = np.sort(w)
    s = len(w_sorted)
    m_tail = max(5, min(int(np.ceil(3.0 * np.sqrt(s))), s // 5))
    u = w_sorted[s - m_tail - 1]
    x = w_sorted[s - m_tail :] - u
    x = x[x > 0.0]
    n = len(x)
    if n < 5:
        return float("inf")

    m_grid = 30 + int(np.floor(np.sqrt(n)))
    q25 = x[max(0, int(np.floor(n / 4.0 + 0.5)) - 1)]
    if q25 <= 1e-15:
        q25 = float(np.mean(x))
    j = np.arange(1, m_grid + 1, dtype=np.float64)
    theta = (1.0 / x[-1]) + (1.0 - np.sqrt(m_grid / (j - 0.5))) / (3.0 * q25)
    prod = np.clip(1.0 - theta[:, None] * x[None, :], 1e-15, None)
    k_zs = -np.mean(np.log(prod), axis=1)
    valid = np.abs(k_zs) > 1e-12
    log_lik = np.full(m_grid, -np.inf, dtype=np.float64)
    log_lik[valid] = n * (np.log(theta[valid] / k_zs[valid]) + k_zs[valid] - 1.0)
    if not np.any(np.isfinite(log_lik)):
        return 0.0
    log_lik -= np.max(log_lik)
    weights = np.exp(log_lik)
    weights /= np.sum(weights)
    return float(-np.sum(weights * k_zs))


def sample_and_logq_ray(
    ray_key: jax.Array,
    raw_z: jax.Array,
    log_prob_fn: Callable[[jax.Array], jax.Array],
    k_idx: int,
    mus: jax.Array,
    Ls: jax.Array,
    L_invs: jax.Array,
    log_det_Ls: jax.Array,
    acg_As: jax.Array,
    acg_A_invs: jax.Array,
    log_det_acg_As: jax.Array,
    pou_beta: float,
    t_df: float,
    infl: float,
    n_radial_pairs: int = 2,
    chart_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project 1 ACG ray u on S^{d-1} from raw_z ~ N(0, I_d), run 2 jax.jet calls, emit G draws."""
    d = mus.shape[1]
    k_g, k_chi = jax.random.split(ray_key, 2)

    raw_u = acg_As[k_idx] @ raw_z
    max_abs_u = jnp.max(jnp.abs(raw_u))
    is_zero_u = max_abs_u == 0.0
    safe_scale_u = jnp.where(is_zero_u, 1.0, max_abs_u)
    u_scaled = raw_u / safe_scale_u
    u_norm = jnp.linalg.norm(u_scaled)
    safe_u_norm = jnp.where(is_zero_u, 1.0, u_norm)
    e0 = jnp.zeros_like(raw_u).at[0].set(1.0)
    u = jnp.where(is_zero_u, e0, u_scaled / safe_u_norm)
    log_q_ang = acg_log_density(u, acg_A_invs[k_idx], log_det_acg_As[k_idx])

    s_loc, tau, eps, delta = fit_ray_sas_t(
        log_prob_fn, k_idx, u, mus, Ls, L_invs, log_det_Ls, pou_beta, t_df, infl, chart_mask=chart_mask
    )

    # Antithetic Student-t(df) draws (exact marginal, lower radial variance)
    g = jax.random.normal(k_g, (n_radial_pairs,), dtype=mus.dtype)
    chi2 = 2.0 * jax.random.gamma(k_chi, 0.5 * t_df, shape=(n_radial_pairs,), dtype=mus.dtype)
    xi_half = g / jnp.sqrt(chi2 / t_df)
    xi = jnp.concatenate([xi_half, -xi_half], axis=0)  # (G,)

    # Pushforward to log-radius s and exact log q_rad(s | u)
    y = jnp.sinh((jnp.arcsinh(xi) + eps) / delta)
    s = s_loc + tau * y
    log_q_rad = (
        _student_t_logpdf(xi, t_df)
        + jnp.log(delta)
        - jnp.log(tau)
        + 0.5 * jnp.log1p(xi**2)
        - 0.5 * jnp.log1p(y**2)
    )

    # Map to Euclidean theta and evaluate exact chart density & PoU-localized target
    # Keep s unclipped so log_q_chart is the exact Jacobian of Phi_k(s, u) everywhere.
    ray_dir = Ls[k_idx] @ u
    thetas = mus[k_idx][None, :] + jnp.exp(s)[:, None] * ray_dir[None, :]
    log_q_chart = log_q_rad + log_q_ang - log_det_Ls[k_idx] - d * s

    def _eval_pou_target(th: jax.Array) -> jax.Array:
        lp = log_prob_fn(th)
        l_rho = log_pou_weights(th, mus, L_invs, log_det_Ls, pou_beta, chart_mask=chart_mask)[k_idx]
        return lp + l_rho

    log_p_pou = jax.vmap(_eval_pou_target)(thetas)
    return thetas, log_p_pou, log_q_chart


def eval_chart_log_q(
    theta: jax.Array,
    k_idx: int,
    log_prob_fn: Callable[[jax.Array], jax.Array],
    atlas: FrozenAtlas,
    chart_mask: jax.Array | None = None,
) -> jax.Array:
    """Exact pointwise log q_k(theta) at arbitrary theta (used for Rao-Blackwell MIS).

    Uses a scaled norm for every representable nonzero whitened displacement z != 0
    (no positive-radius floor), and returns +inf at the measure-zero exact center z == 0
    (matching lim_{r->0} q_k(theta) = +inf, which sets w_MIS(mu_k) = 0).
    """
    d = theta.shape[0]
    z = atlas.L_invs[k_idx] @ (theta - atlas.mus[k_idx])
    max_abs = jnp.max(jnp.abs(z))
    is_zero = max_abs == 0.0
    safe_scale = jnp.where(is_zero, 1.0, max_abs)
    z_scaled = z / safe_scale
    r_scaled = jnp.linalg.norm(z_scaled)
    s = jnp.where(is_zero, -700.0, jnp.log(safe_scale) + jnp.log(r_scaled))
    e0 = jnp.zeros_like(z).at[0].set(1.0)
    u = jnp.where(is_zero, e0, z_scaled / r_scaled)

    s_loc, tau, eps, delta = fit_ray_sas_t(
        log_prob_fn,
        k_idx,
        u,
        atlas.mus,
        atlas.Ls,
        atlas.L_invs,
        atlas.log_det_Ls,
        atlas.pou_beta,
        atlas.t_df,
        atlas.infl,
        chart_mask=chart_mask,
    )
    y = (s - s_loc) / tau
    xi = jnp.sinh(delta * jnp.arcsinh(y) - eps)
    log_q_rad = (
        _student_t_logpdf(xi, atlas.t_df)
        + jnp.log(delta)
        - jnp.log(tau)
        + 0.5 * jnp.log1p(xi**2)
        - 0.5 * jnp.log1p(y**2)
    )
    log_q_ang = acg_log_density(u, atlas.acg_A_invs[k_idx], atlas.log_det_acg_As[k_idx])
    log_q = log_q_rad + log_q_ang - atlas.log_det_Ls[k_idx] - d * s
    return jnp.where(is_zero, jnp.inf, log_q)


# =============================================================================
# 3. Phase 1: Cech-Nerve Overlap Synchronization, Holonomy & ACG Fitting
# =============================================================================


def synchronize_cech_nerve(
    pilot_thetas: jax.Array,   # (M, N0, d)
    pilot_log_w: jax.Array,    # (M, N0) unnormalized log(rho_k * p / q_k)
    mus: jax.Array,            # (M, d)
    Ls: jax.Array,             # (M, d, d)
    L_invs: jax.Array,         # (M, d, d)
    log_det_Ls: jax.Array,     # (M,)
    pou_beta: float,
    ov_thresh: float = 3.5,
    return_details: bool = False,
):
    """Synchronize chart log-masses via Sheaf Laplacian and compute triple holonomy.

    Returns (z_sync[M], max_triple_holonomy, n_edges, n_triangles) by default,
    or appends a details dict (worst_pair, max_edge_disc, log_rhos_np) when
    ``return_details=True``.
    """
    M, N0, d = pilot_thetas.shape
    sigmas = jnp.einsum("mij,mkj->mik", Ls, Ls)

    # 1. Unary log-mass & delta-method variance per chart
    log_z_unary = logsumexp(pilot_log_w, axis=1) - jnp.log(N0)  # (M,)
    norm_w = jax.nn.softmax(pilot_log_w, axis=1)                # (M, N0)
    ess = 1.0 / jnp.sum(norm_w**2, axis=1)
    var_unary = jnp.maximum(1.0 / jnp.maximum(ess, 1.5) - 1.0 / N0, 1e-4)

    if M == 1:
        if return_details:
            return log_z_unary, float("nan"), 0, 0, {
                "worst_pair": None,
                "max_edge_disc": 0.0,
                "log_rhos_np": np.zeros((1, N0, 1), dtype=np.float64),
            }
        return log_z_unary, float("nan"), 0, 0

    # Precompute all log_rho_j(theta_{i, n}) -> shape (M, N0, M), ZERO target calls
    log_rhos = jax.vmap(
        jax.vmap(lambda th: log_pou_weights(th, mus, L_invs, log_det_Ls, pou_beta))
    )(pilot_thetas)

    log_rhos_np = np.asarray(log_rhos, dtype=np.float64)
    norm_w_np = np.asarray(norm_w, dtype=np.float64)
    log_z_np = np.asarray(log_z_unary, dtype=np.float64)
    var_u_np = np.asarray(var_unary, dtype=np.float64)
    mus_np = np.asarray(mus, dtype=np.float64)
    sigmas_np = np.asarray(sigmas, dtype=np.float64)

    # 2. Build Cech 1-skeleton edges (i < j) & Meng-Wong bridge cocycles Delta_{ij}
    D_u = np.diag(1.0 / var_u_np)
    L_graph = np.zeros((M, M), dtype=np.float64)
    rhs_edge = np.zeros((M,), dtype=np.float64)
    delta_mat = np.zeros((M, M), dtype=np.float64)
    var_mat = np.full((M, M), np.inf, dtype=np.float64)
    edge_disc_mat = np.zeros((M, M), dtype=np.float64)
    adj = np.zeros((M, M), dtype=bool)
    n_edges = 0
    max_edge_disc = 0.0
    worst_edge: tuple[int, int] | None = None

    eye_d = 1e-6 * np.eye(d, dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            diff = mus_np[i] - mus_np[j]
            maha_ij = float(np.sqrt(max(0.0, diff @ np.linalg.solve(sigmas_np[i] + sigmas_np[j] + eye_d, diff))))
            if maha_ij > ov_thresh:
                continue

            lr0 = float(log_z_np[j] - log_z_np[i])
            # Overflow-free log-space Meng-Wong bridge integrands (both strictly in [0, 1]):
            # f_i = rho_j / (rho_j + exp(lr0) * rho_i)
            # g_j_scaled = exp(lr0) * rho_i / (rho_j + exp(lr0) * rho_i)
            denom_i = np.logaddexp(log_rhos_np[i, :, j], lr0 + log_rhos_np[i, :, i])
            f_i = np.exp(log_rhos_np[i, :, j] - denom_i)

            denom_j = np.logaddexp(log_rhos_np[j, :, j], lr0 + log_rhos_np[j, :, i])
            g_j = np.exp(lr0 + log_rhos_np[j, :, i] - denom_j)

            I_ij = float(np.sum(norm_w_np[i] * f_i))
            I_ji = float(np.sum(norm_w_np[j] * g_j))
            if I_ij < 1e-8 or I_ji < 1e-8:
                continue

            delta_ij = float(lr0 + np.log(I_ij) - np.log(I_ji))
            v_i = float(np.sum((norm_w_np[i] ** 2) * ((f_i - I_ij) ** 2)) / (I_ij**2 + 1e-16))
            v_j = float(np.sum((norm_w_np[j] ** 2) * ((g_j - I_ji) ** 2)) / (I_ji**2 + 1e-16))
            v_ij = max(v_i + v_j, 1e-4)
            prec = 1.0 / v_ij

            L_graph[i, i] += prec
            L_graph[j, j] += prec
            L_graph[i, j] -= prec
            L_graph[j, i] -= prec
            rhs_edge[i] -= prec * delta_ij
            rhs_edge[j] += prec * delta_ij

            delta_mat[i, j] = delta_ij
            delta_mat[j, i] = -delta_ij
            var_mat[i, j] = v_ij
            var_mat[j, i] = v_ij
            adj[i, j] = True
            adj[j, i] = True
            n_edges += 1

            disc = abs(delta_ij - lr0) / float(np.sqrt(v_ij + var_u_np[i] + var_u_np[j]))
            edge_disc_mat[i, j] = disc
            edge_disc_mat[j, i] = disc
            if disc > max_edge_disc:
                max_edge_disc = disc
                worst_edge = (i, j)

    # 3. Solve strictly PD Sheaf Laplacian synchronization system
    z_sync_np = np.linalg.solve(D_u + L_graph, (D_u @ log_z_np) + rhs_edge)

    # 4. Triple-overlap holonomy diagnostic around all Cech triangles (i < j < k)
    max_hol = 0.0
    n_triangles = 0
    worst_tri: tuple[int, int, int] | None = None
    for i in range(M):
        for j in range(i + 1, M):
            if not adj[i, j]:
                continue
            for k in range(j + 1, M):
                if adj[j, k] and adj[k, i]:
                    n_triangles += 1
                    curl = abs(delta_mat[i, j] + delta_mat[j, k] + delta_mat[k, i])
                    se = float(np.sqrt(var_mat[i, j] + var_mat[j, k] + var_mat[k, i]))
                    hol = curl / max(se, 1e-6)
                    if hol > max_hol:
                        max_hol = hol
                        worst_tri = (i, j, k)

    worst_pair = worst_edge
    if worst_tri is not None and max_hol >= max_edge_disc:
        a, b, c = worst_tri
        tri_edges = [(a, b), (b, c), (a, c)]
        worst_pair = max(tri_edges, key=lambda e: (edge_disc_mat[e[0], e[1]], var_mat[e[0], e[1]]))

    hol_out = float(max_hol) if n_triangles > 0 else float("nan")
    z_sync = jnp.asarray(z_sync_np, dtype=jnp.float64)
    if return_details:
        return z_sync, hol_out, n_edges, n_triangles, {
            "worst_pair": worst_pair,
            "max_edge_disc": max_edge_disc,
            "log_rhos_np": log_rhos_np,
        }
    return z_sync, hol_out, n_edges, n_triangles


def _identity_acg(M: int, d: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return isotropic ACG parameters (A_k = I_d, A_k^{-1} = I_d, log|det A_k| = 0)."""
    eye = jnp.broadcast_to(jnp.eye(d, dtype=jnp.float64), (M, d, d))
    return eye, eye, jnp.zeros((M,), dtype=jnp.float64)


def fit_acg_shapes(
    pilot_thetas: jax.Array,   # (M, N0, d)
    pilot_lw: jax.Array,       # (M, N0)
    mus: jax.Array,            # (M, d)
    L_invs: jax.Array,         # (M, d, d)
    shrinkage: float = 0.25,
    ess_skip_thresh: float = 0.65,
    n_tyler_steps: int = 3,
    eig_min: float = 0.25,
    eig_max: float = 4.0,
) -> tuple[jax.Array, jax.Array, jax.Array, int]:
    """Fit shrinkage-regularized ACG shape matrices Lambda_k = A_k A_k^T in Phase 1.

    For each chart k, aligns Lambda_k to the weighted pilot whitened unit directions
    u_{k,n} = L_k^{-1}(theta_{k,n} - mu_k) / ||L_k^{-1}(theta_{k,n} - mu_k)||_2 using
    adaptive empirical-Bayes shrinkage toward I_d (and damped Tyler refinement only
    when ESS_k >= 2d). Charts already achieving pilot ESS ratio >= ``ess_skip_thresh``
    keep Lambda_k = I_d.
    """
    M, N0, d = pilot_thetas.shape
    thetas_np = np.asarray(pilot_thetas, dtype=np.float64)
    lw_np = np.asarray(pilot_lw, dtype=np.float64)
    mus_np = np.asarray(mus, dtype=np.float64)
    L_invs_np = np.asarray(L_invs, dtype=np.float64)

    As = np.empty((M, d, d), dtype=np.float64)
    A_invs = np.empty((M, d, d), dtype=np.float64)
    log_det_As = np.zeros((M,), dtype=np.float64)
    n_tilted = 0
    eye_d = np.eye(d, dtype=np.float64)

    for k in range(M):
        lw_k = lw_np[k]
        finite = np.isfinite(lw_k)
        if np.sum(finite) < max(8, d):
            As[k] = eye_d
            A_invs[k] = eye_d
            log_det_As[k] = 0.0
            continue

        lw_f = lw_k[finite]
        w_f = np.exp(lw_f - np.max(lw_f))
        w_sum = float(np.sum(w_f))
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            As[k] = eye_d
            A_invs[k] = eye_d
            log_det_As[k] = 0.0
            continue
        w_f /= w_sum
        ess_k = float(1.0 / np.sum(w_f**2))
        ess_ratio_k = ess_k / N0

        if ess_ratio_k >= ess_skip_thresh or ess_k < 2.0:
            As[k] = eye_d
            A_invs[k] = eye_d
            log_det_As[k] = 0.0
            continue

        diffs = thetas_np[k, finite] - mus_np[k][None, :]
        z = diffs @ L_invs_np[k].T
        norms = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        u = z / norms  # (n_f, d)

        # Empirical-Bayes shrinkage toward I_d: scales safely with d / (d + ESS_k)
        lam_shrink = float(np.clip(max(shrinkage, d / (d + ess_k)), shrinkage, 0.85))

        # Weighted directional second moment S_k = d * sum w_n u_n u_n^T
        S_k = d * ((u * w_f[:, None]).T @ u)
        Lam = (1.0 - lam_shrink) * S_k + lam_shrink * eye_d
        Lam = 0.5 * (Lam + Lam.T)
        Lam *= d / max(float(np.trace(Lam)), 1e-12)

        # Damped Tyler M-estimator refinement only when ESS_k >= 2d (well-posed regime)
        if ess_k >= 2.0 * d:
            for _ in range(n_tyler_steps):
                try:
                    Lam_inv_u = np.linalg.solve(Lam, u.T)  # (d, n_f)
                except np.linalg.LinAlgError:
                    break
                quad = np.maximum(np.sum(u.T * Lam_inv_u, axis=0), 1e-12)
                t_weights = w_f / quad
                T_k = d * ((u * t_weights[:, None]).T @ u)
                Lam_new = (1.0 - lam_shrink) * T_k + lam_shrink * eye_d
                Lam_new = 0.5 * (Lam_new + Lam_new.T)
                tr = float(np.trace(Lam_new))
                if np.isfinite(tr) and tr > 1e-12:
                    Lam = Lam_new * (d / tr)
                else:
                    break

        # Eigen-clip for guaranteed full support and safe condition number on S^{d-1}
        vals, vecs = np.linalg.eigh(Lam)
        vals = np.clip(vals, eig_min, eig_max)
        vals *= d / float(np.sum(vals))
        Lam_reg = (vecs * vals) @ vecs.T
        A_k = _safe_cholesky_np(Lam_reg, reg=1e-8)
        A_k_inv = np.linalg.inv(A_k)
        As[k] = A_k
        A_invs[k] = A_k_inv
        log_det_As[k] = float(np.sum(np.log(np.diag(A_k))))
        n_tilted += 1

    return (
        jnp.asarray(As, dtype=jnp.float64),
        jnp.asarray(A_invs, dtype=jnp.float64),
        jnp.asarray(log_det_As, dtype=jnp.float64),
        n_tilted,
    )


# =============================================================================
# 4. Stage 0: Target-Agnostic Multi-Start Chart Discovery (plan_key ONLY)
# =============================================================================


def _safe_cholesky_np(cov: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    d = cov.shape[0]
    sym = 0.5 * (cov + cov.T) + reg * np.eye(d, dtype=np.float64)
    try:
        L = np.linalg.cholesky(sym)
        if np.all(np.isfinite(L)):
            return L
    except np.linalg.LinAlgError:
        pass
    vals, vecs = np.linalg.eigh(sym)
    vals = np.clip(vals, reg, 1e4)
    return np.linalg.cholesky((vecs * vals) @ vecs.T)


DEFAULT_HESS_MIN_EIG = 1e-3
DEFAULT_HESS_MAX_EIG = 1e9
DEFAULT_COV_JITTER = 1e-12


def _laplace_cholesky(
    hess_fn,
    mu: np.ndarray,
    min_eig: float = DEFAULT_HESS_MIN_EIG,
    max_eig: float = DEFAULT_HESS_MAX_EIG,
    cov_jitter: float = DEFAULT_COV_JITTER,
) -> np.ndarray:
    """Compute regularized inverse-neg-Hessian Cholesky factor at mu."""
    H = np.asarray(hess_fn(jnp.asarray(mu, dtype=jnp.float64)), dtype=np.float64)
    H = 0.5 * (H + H.T)
    if not np.all(np.isfinite(H)):
        return np.eye(len(mu), dtype=np.float64)
    vals, vecs = np.linalg.eigh(-H)
    vals = np.clip(vals, min_eig, max_eig)
    cov = (vecs * (1.0 / vals)) @ vecs.T
    return _safe_cholesky_np(cov, reg=cov_jitter)


_DISCOVER_CACHE: dict[int, tuple[Callable, Callable, Callable]] = {}


def _get_discover_fns(log_prob_fn: Callable[[jax.Array], jax.Array]):
    key = id(log_prob_fn)
    if key not in _DISCOVER_CACHE:
        _DISCOVER_CACHE[key] = (
            jax.jit(jax.value_and_grad(log_prob_fn)),
            jax.jit(jax.vmap(log_prob_fn)),
            jax.jit(jax.hessian(log_prob_fn)),
        )
    return _DISCOVER_CACHE[key]


def _symmetric_mahalanobis(
    mu_a: np.ndarray,
    cov_a: np.ndarray,
    mu_b: np.ndarray,
    cov_b: np.ndarray,
) -> float:
    """Symmetric Mahalanobis distance sqrt((mu_a - mu_b)^T (0.5(Sigma_a + Sigma_b))^{-1} (mu_a - mu_b))."""
    d = len(mu_a)
    diff = mu_a - mu_b
    avg_cov = 0.5 * (cov_a + cov_b) + 1e-6 * np.eye(d, dtype=np.float64)
    try:
        dist_sq = float(diff @ np.linalg.solve(avg_cov, diff))
    except np.linalg.LinAlgError:
        dist_sq = float(np.sum(diff**2))
    return float(np.sqrt(max(0.0, dist_sq)))


def _merge_mahalanobis_charts(
    mus: list[np.ndarray],
    Ls: list[np.ndarray],
    maha_thresh: float = 1.5,
    max_charts: int = 12,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Greedily merge redundant charts (ordered by priority) within Mahalanobis < maha_thresh."""
    kept_mus: list[np.ndarray] = []
    kept_Ls: list[np.ndarray] = []
    kept_covs: list[np.ndarray] = []
    for mu, L in zip(mus, Ls):
        cov = L @ L.T
        if all(_symmetric_mahalanobis(mu, cov, km, kc) >= maha_thresh for km, kc in zip(kept_mus, kept_covs)):
            kept_mus.append(mu)
            kept_Ls.append(L)
            kept_covs.append(cov)
            if len(kept_mus) >= max_charts:
                break
    return kept_mus, kept_Ls


def _student_t_logpdf_mv(x: np.ndarray, mu: np.ndarray, L: np.ndarray, df: float) -> np.ndarray:
    """Multivariate Student-t log-density at rows of x (N, d)."""
    from scipy.special import gammaln as sp_gammaln

    d = x.shape[1]
    z = np.linalg.solve(L, (x - mu[None, :]).T).T
    maha = np.sum(z**2, axis=1)
    logdet = float(np.sum(np.log(np.diag(L))))
    c_t = (
        sp_gammaln(0.5 * (df + d))
        - sp_gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - logdet
    )
    return c_t - 0.5 * (df + d) * np.log1p(maha / df)


def discover_charts(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    plan_key: jax.Array,
    n_starts: int = 32,
    max_charts: int = 12,
    ridge_charts: int = 6,
    merge_maha_thresh: float = 1.5,
) -> tuple[jax.Array, jax.Array]:
    """Stage 0 (uses plan_key ONLY): discover local charts {(mu_k, L_k)}.

    1. Runs multi-start L-BFGS-B from diverse initializations to discover modes.
    2. Computes local Laplace Cholesky factors and merges redundant scouts within
       symmetric Mahalanobis distance < ``merge_maha_thresh`` (default 1.5).
    3. If only 1 mode is found and a heavy-tailed defensive probe reveals low
       elliptical ESS, large mean shift, or boundary divergence (e.g., curved
       ridge or funnel), seeds overlapping local tangent charts via
       importance-weighted k-means++ so the Cech nerve covers the curved manifold.
    """
    from scipy.special import logsumexp as sp_lse

    rng = np.random.default_rng(int(jax.random.randint(plan_key, (), 0, 2**31 - 1)))
    vag_fn, lp_batch, hess_fn = _get_discover_fns(log_prob_fn)

    def neg_vag(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        val, g = vag_fn(jnp.asarray(x_np, dtype=jnp.float64))
        vf = float(val)
        gf = np.asarray(g, dtype=np.float64)
        if not np.isfinite(vf) or not np.all(np.isfinite(gf)):
            return 1e12, np.zeros_like(x_np)
        return -vf, -gf

    # Diverse initializations: origin + medium + wide Gaussian draws
    eff_starts = min(n_starts, 12) if dim > 30 else n_starts
    starts = [np.zeros(dim, dtype=np.float64)]
    n_med = (eff_starts - 1) // 3
    n_wide = eff_starts - 1 - n_med
    for _ in range(n_med):
        starts.append(rng.normal(0.0, 2.0, size=dim))
    for _ in range(n_wide):
        starts.append(rng.normal(0.0, 5.0, size=dim))

    endpoints: list[tuple[float, float, np.ndarray]] = []
    bounds = [(-15.0, 15.0)] * dim
    for x0 in starts:
        res = minimize(
            neg_vag,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 250, "ftol": 1e-11, "gtol": 1e-6},
        )
        x_opt = np.asarray(res.x, dtype=np.float64)
        if np.all(np.isfinite(x_opt)):
            v_opt, g_opt = vag_fn(jnp.asarray(x_opt, dtype=jnp.float64))
            lp_val = float(v_opt)
            g_inf = float(np.max(np.abs(np.asarray(g_opt, dtype=np.float64))))
            if np.isfinite(lp_val) and np.isfinite(g_inf):
                endpoints.append((lp_val, g_inf, x_opt))

    if not endpoints:
        z0 = np.zeros(dim, dtype=np.float64)
        endpoints.append((float(vag_fn(jnp.asarray(z0, dtype=jnp.float64))[0]), 0.0, z0))

    # Filter non-converged L-BFGS-B endpoints (prevents spurious charts on ill-conditioned high-d targets)
    stationary = [e for e in endpoints if e[1] <= 1e-2]
    pool = stationary if stationary else endpoints

    # Sort descending by log_prob, fast near-exact dedup, then Mahalanobis scout merging
    pool.sort(key=lambda t: t[0], reverse=True)
    max_lp = pool[0][0]
    cand_mus: list[np.ndarray] = []
    for lp_val, _, x_opt in pool:
        if lp_val < max_lp - 25.0:
            continue
        if all(np.linalg.norm(x_opt - m) > 1e-2 for m in cand_mus):
            cand_mus.append(x_opt)
        if len(cand_mus) >= 2 * max_charts:
            break

    cand_Ls = [_laplace_cholesky(hess_fn, m) for m in cand_mus]
    mode_mus, mode_Ls = _merge_mahalanobis_charts(
        cand_mus, cand_Ls, maha_thresh=merge_maha_thresh, max_charts=max_charts
    )

    # Check whether a single discovered mode hides a curved ridge / funnel
    if len(mode_mus) == 1 and dim <= 30 and ridge_charts > 1:
        mu0 = mode_mus[0]
        L0 = mode_Ls[0]
        boundary_hit = bool(np.any(np.abs(mu0) > 14.0))
        n_probe = 768
        df_p = 1.5  # Heavy-tailed probe strictly dominates polynomial tails (e.g. nu=2.5)
        L_wide = 1.6 * L0

        if boundary_hit:
            # Box-boundary optimum (e.g., funnel throat): mix local + broad origin probe
            n_loc = n_probe // 2
            n_glob = n_probe - n_loc
            L_glob = 3.0 * np.eye(dim, dtype=np.float64)
            mu_glob = np.zeros(dim, dtype=np.float64)

            g1 = rng.standard_normal((n_loc, dim))
            c1 = rng.chisquare(df_p, size=(n_loc, 1))
            x1 = mu0[None, :] + (g1 / np.sqrt(c1 / df_p)) @ L_wide.T

            g2 = rng.standard_normal((n_glob, dim))
            c2 = rng.chisquare(df_p, size=(n_glob, 1))
            x2 = mu_glob[None, :] + (g2 / np.sqrt(c2 / df_p)) @ L_glob.T

            x_p = np.concatenate([x1, x2], axis=0)
            lq1 = _student_t_logpdf_mv(x_p, mu0, L_wide, df_p)
            lq2 = _student_t_logpdf_mv(x_p, mu_glob, L_glob, df_p)
            lq_p = np.logaddexp(np.log(n_loc / n_probe) + lq1, np.log(n_glob / n_probe) + lq2)
        else:
            g_p = rng.standard_normal((n_probe, dim))
            chi_p = rng.chisquare(df_p, size=(n_probe, 1))
            z_t = g_p / np.sqrt(chi_p / df_p)
            x_p = mu0[None, :] + z_t @ L_wide.T
            lq_p = _student_t_logpdf_mv(x_p, mu0, L_wide, df_p)

        lp_p = np.asarray(lp_batch(jnp.asarray(x_p, dtype=jnp.float64)), dtype=np.float64)
        lw_p = lp_p - lq_p
        finite = np.isfinite(lw_p)
        if np.sum(finite) >= 32:
            lw_f = lw_p[finite]
            x_f = x_p[finite]
            w_f = np.exp(lw_f - sp_lse(lw_f))
            ess_ratio = float(1.0 / (len(w_f) * np.sum(w_f**2)))
            w_mean = w_f @ x_f
            shift_norm = float(np.linalg.norm(np.linalg.solve(L0, w_mean - mu0)))
            if ess_ratio < 0.12 or shift_norm > 1.5 or boundary_hit:
                # Seed overlapping tangent charts via weighted k-means++
                k_c = min(ridge_charts, max_charts)
                centered = x_f - w_mean[None, :]
                glob_cov = (centered * w_f[:, None]).T @ centered + 1e-3 * np.eye(dim)
                glob_inv = np.linalg.inv(glob_cov)

                anchors = np.empty((k_c, dim), dtype=np.float64)
                # Anchor 0: highest-weight probe point if boundary_hit, else mode mu0
                anchors[0] = x_f[int(np.argmax(lw_f))] if boundary_hit else mu0
                d0 = x_f - anchors[0]
                closest = np.einsum("ni,ij,nj->n", d0, glob_inv, d0)
                for j in range(1, k_c):
                    score = w_f * (closest + 1e-12)
                    tot = float(np.sum(score))
                    pick = int(rng.choice(len(x_f), p=score / tot)) if tot > 0 else int(rng.integers(len(x_f)))
                    anchors[j] = x_f[pick]
                    dj = x_f - anchors[j]
                    closest = np.minimum(closest, np.einsum("ni,ij,nj->n", dj, glob_inv, dj))

                # Local tangent covariances within Cech neighborhoods
                pair_d = anchors[:, None, :] - anchors[None, :, :]
                pair_d2 = np.einsum("jki,il,jkl->jk", pair_d, glob_inv, pair_d)
                np.fill_diagonal(pair_d2, np.inf)
                bw2 = np.maximum(1.5 * np.min(pair_d2, axis=1), 0.35)

                new_mus, new_Ls = [], []
                for j in range(k_c):
                    diff = x_f - anchors[j]
                    d2 = np.einsum("ni,ij,nj->n", diff, glob_inv, diff)
                    lw_loc = w_f * np.exp(-0.5 * d2 / bw2[j])
                    s_loc = float(np.sum(lw_loc))
                    if s_loc > 1e-10:
                        lw_loc /= s_loc
                        mu_j = lw_loc @ x_f
                        dl = x_f - mu_j[None, :]
                        cov_j = (dl * lw_loc[:, None]).T @ dl
                        cov_j = 0.8 * cov_j + 0.2 * glob_cov * (k_c ** (-2.0 / dim)) + 1e-3 * np.eye(dim)
                    else:
                        mu_j = anchors[j]
                        cov_j = glob_cov * 0.5
                    new_mus.append(mu_j)
                    new_Ls.append(_safe_cholesky_np(cov_j, reg=1e-4))
                # Keep overlapping ridge charts so the Cech nerve covers the curved manifold
                mode_mus, mode_Ls = new_mus, new_Ls

    return (
        jnp.asarray(np.stack(mode_mus, axis=0), dtype=jnp.float64),
        jnp.asarray(np.stack(mode_Ls, axis=0), dtype=jnp.float64),
    )


# =============================================================================
# 5. Two-Phase Engine: plan_atlas (plan_key) -> execute_frozen_atlas (exec_key)
# =============================================================================


def _fit_bridge_cholesky(
    hess_fn: Callable,
    mu_new: np.ndarray,
    pilot_thetas_np: np.ndarray,
    pilot_lw_np: np.ndarray,
    cov_ref: np.ndarray,
    lap_weight_if_pd: float = 0.75,
) -> np.ndarray:
    """Fit tangent-aligned local Cholesky metric for a spawned or bridge chart."""
    d = len(mu_new)
    L_lap = _laplace_cholesky(hess_fn, mu_new)
    cov_lap = L_lap @ L_lap.T

    # Check if negative Hessian is genuinely positive-definite at mu_new
    H = np.asarray(hess_fn(jnp.asarray(mu_new, dtype=jnp.float64)), dtype=np.float64)
    H = 0.5 * (H + H.T)
    hess_ok = bool(np.all(np.isfinite(H)) and np.min(np.linalg.eigvalsh(-H)) > 1e-2)

    # Local weighted pilot covariance around mu_new
    all_pts = pilot_thetas_np.reshape(-1, d)
    all_lw = pilot_lw_np.reshape(-1)
    finite = np.isfinite(all_lw)
    if np.sum(finite) >= d + 2:
        pts_f = all_pts[finite]
        lw_f = all_lw[finite]
        diff = pts_f - mu_new[None, :]
        ref_inv = np.linalg.inv(cov_ref + 1e-4 * np.eye(d, dtype=np.float64))
        d2 = np.einsum("ni,ij,nj->n", diff, ref_inv, diff)
        log_k = lw_f - 0.5 * d2 / 2.0
        w_loc = np.exp(log_k - np.max(log_k))
        w_sum = float(np.sum(w_loc))
        if np.isfinite(w_sum) and w_sum > 1e-12:
            w_loc /= w_sum
            ess_loc = float(1.0 / np.sum(w_loc**2))
            if ess_loc >= 3.0:
                cov_loc = (diff * w_loc[:, None]).T @ diff + 1e-4 * np.eye(d, dtype=np.float64)
                w_lap = lap_weight_if_pd if hess_ok else 0.35
                cov_blend = w_lap * cov_lap + (1.0 - w_lap) * cov_loc
                return _safe_cholesky_np(cov_blend, reg=1e-4)

    return _safe_cholesky_np(cov_lap if hess_ok else 0.5 * (cov_lap + cov_ref), reg=1e-4)


def _pilot_chart_diagnostics_np(pilot_lw_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-chart pilot ESS ratio and Pareto k-hat on Phase 1 pilot weights."""
    M, N0 = pilot_lw_np.shape
    ess_ratios = np.zeros((M,), dtype=np.float64)
    khats = np.full((M,), np.inf, dtype=np.float64)
    for k in range(M):
        lw_k = pilot_lw_np[k]
        finite = np.isfinite(lw_k)
        if np.sum(finite) < 8:
            continue
        lw_f = lw_k[finite]
        w_f = np.exp(lw_f - np.max(lw_f))
        w_sum = float(np.sum(w_f))
        if np.isfinite(w_sum) and w_sum > 0.0:
            w_f /= w_sum
            ess_ratios[k] = float(1.0 / (N0 * np.sum(w_f**2)))
        khats[k] = _estimate_pareto_khat_np(lw_f)
    return ess_ratios, khats


def _spawn_ridge_chain_candidates(
    hess_fn: Callable,
    cur_mus_np: np.ndarray,
    cur_Ls_np: np.ndarray,
    cur_L_invs_np: np.ndarray,
    pilot_thetas_np: np.ndarray,
    pilot_lw_np: np.ndarray,
    failing_charts: list[int],
    n_to_spawn: int,
    min_maha_sep: float = 1.25,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Select 2-4 new tangent-aligned charts along the uncovered manifold via farthest-point selection.

    Extracts top high-importance-weight pilot residual draws from failing charts
    (which lie further along an uncovered curved ridge or funnel throat) and
    greedily selects well-separated origins maximizing distance from all existing
    and newly placed charts.
    """
    M_cur, N0, d = pilot_thetas_np.shape
    covs_np = np.einsum("mij,mkj->mik", cur_Ls_np, cur_Ls_np)

    # Pool top high-importance-weight pilot draws from each failing chart
    cand_pts_list: list[np.ndarray] = []
    cand_lw_list: list[np.ndarray] = []
    top_per_chart = max(12, N0 // 4)

    for k in failing_charts:
        lw_k = pilot_lw_np[k]
        pts_k = pilot_thetas_np[k]
        finite = np.isfinite(lw_k) & np.all(np.isfinite(pts_k), axis=1)
        if not np.any(finite):
            continue
        lw_f = lw_k[finite]
        pts_f = pts_k[finite]
        max_lw = float(np.max(lw_f))
        keep = lw_f >= (max_lw - 6.0)
        lw_f = lw_f[keep]
        pts_f = pts_f[keep]
        order = np.argsort(lw_f)[::-1][:top_per_chart]
        cand_pts_list.append(pts_f[order])
        cand_lw_list.append(lw_f[order])

    if not cand_pts_list:
        return [], []

    cand_pts = np.concatenate(cand_pts_list, axis=0)
    cand_lw = np.concatenate(cand_lw_list, axis=0)

    # Focus on the top residual-weight quantile so origins sit on genuine high-density regions
    order_all = np.argsort(cand_lw)[::-1]
    n_pool = min(len(order_all), max(24, len(order_all) // 2))
    cand_pts = cand_pts[order_all[:n_pool]]
    cand_lw = cand_lw[order_all[:n_pool]]

    # Initial min whitened distance from each candidate to all existing charts
    min_d = np.full((len(cand_pts),), np.inf, dtype=np.float64)
    nearest_chart = np.zeros((len(cand_pts),), dtype=np.int64)
    for m in range(M_cur):
        diffs = cand_pts - cur_mus_np[m][None, :]
        z = diffs @ cur_L_invs_np[m].T
        dists = np.linalg.norm(z, axis=1)
        closer = dists < min_d
        min_d = np.where(closer, dists, min_d)
        nearest_chart = np.where(closer, m, nearest_chart)

    new_mus: list[np.ndarray] = []
    new_Ls: list[np.ndarray] = []
    anchor_mus = [cur_mus_np[m] for m in range(M_cur)]
    anchor_covs = [covs_np[m] for m in range(M_cur)]

    for _ in range(n_to_spawn):
        # Require separation from all existing and already-spawned charts
        valid = min_d >= min_maha_sep
        if not np.any(valid):
            break
        # Farthest-point selection among the high-weight residual pool
        scores = np.where(valid, min_d, -1.0)
        pick = int(np.argmax(scores))
        mu_new = cand_pts[pick]
        cov_ref = anchor_covs[int(nearest_chart[pick])]
        L_new = _fit_bridge_cholesky(
            hess_fn, mu_new, pilot_thetas_np, pilot_lw_np, cov_ref, lap_weight_if_pd=0.80
        )
        cov_new = L_new @ L_new.T

        # Verify symmetric Mahalanobis separation against all anchors
        if any(_symmetric_mahalanobis(mu_new, cov_new, am, ac) < 0.75 for am, ac in zip(anchor_mus, anchor_covs)):
            min_d[pick] = -1.0
            continue

        new_mus.append(mu_new)
        new_Ls.append(L_new)
        anchor_mus.append(mu_new)
        anchor_covs.append(cov_new)

        # Update min_d with the newly spawned chart's metric
        L_new_inv = np.linalg.inv(L_new)
        diffs_new = cand_pts - mu_new[None, :]
        dists_new = np.linalg.norm(diffs_new @ L_new_inv.T, axis=1)
        closer = dists_new < min_d
        min_d = np.where(closer, dists_new, min_d)
        nearest_chart = np.where(closer, len(anchor_mus) - 1, nearest_chart)
        min_d[pick] = -1.0

    return new_mus, new_Ls


_MAX_PAD_CHARTS = 16


def _pad_atlas_arrays(
    mus: jax.Array,
    Ls: jax.Array,
    L_invs: jax.Array,
    log_det_Ls: jax.Array,
    acg_As: jax.Array,
    acg_A_invs: jax.Array,
    log_det_acg_As: jax.Array,
    pis: jax.Array | None = None,
    m_pad: int = _MAX_PAD_CHARTS,
):
    """Pad chart arrays along axis 0 to fixed ``m_pad`` so XLA compiles once for all M."""
    M, d = mus.shape
    pad = max(0, m_pad - M)
    mask = jnp.concatenate([jnp.ones((M,), dtype=jnp.float64), jnp.zeros((pad,), dtype=jnp.float64)])
    if pad == 0:
        return mus, Ls, L_invs, log_det_Ls, acg_As, acg_A_invs, log_det_acg_As, mask, pis

    z_m = jnp.zeros((pad, d), dtype=jnp.float64)
    eye_pad = jnp.broadcast_to(jnp.eye(d, dtype=jnp.float64), (pad, d, d))
    z_s = jnp.zeros((pad,), dtype=jnp.float64)
    mus_p = jnp.concatenate([mus, z_m], axis=0)
    Ls_p = jnp.concatenate([Ls, eye_pad], axis=0)
    L_invs_p = jnp.concatenate([L_invs, eye_pad], axis=0)
    ldL_p = jnp.concatenate([log_det_Ls, z_s], axis=0)
    acg_As_p = jnp.concatenate([acg_As, eye_pad], axis=0)
    acg_A_invs_p = jnp.concatenate([acg_A_invs, eye_pad], axis=0)
    ld_acg_p = jnp.concatenate([log_det_acg_As, z_s], axis=0)
    pis_p = jnp.concatenate([pis, z_s], axis=0) if pis is not None else None
    return mus_p, Ls_p, L_invs_p, ldL_p, acg_As_p, acg_A_invs_p, ld_acg_p, mask, pis_p


def _allocate_exact_ray_counts(pis: jax.Array, total_rays: int) -> list[int]:
    """Stratified exact-sum integer ray allocation (every chart >= 1, sum == total_rays)."""
    pis_np = np.asarray(pis, dtype=np.float64)
    M = len(pis_np)
    if total_rays < M:
        raise ValueError(f"total_rays ({total_rays}) must be >= number of charts M ({M})")
    if total_rays == M:
        return [1] * M
    rem_budget = total_rays - M
    raw = pis_np * rem_budget
    floors = np.floor(raw).astype(np.int64)
    leftover = int(rem_budget - int(np.sum(floors)))
    if leftover > 0:
        order = np.argsort(raw - floors)[::-1]
        floors[order[:leftover]] += 1
    counts = (1 + floors).tolist()
    return [int(c) for c in counts]


def plan_atlas(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    chart_mus: jax.Array,
    chart_Ls: jax.Array,
    plan_key: jax.Array,
    n_pilot_rays: int = 48,
    n_radial_pairs: int = 2,
    pou_beta: float = 2.0,
    t_df: float = 5.0,
    infl: float = 1.08,
    defensive_eps: float = 0.05,
    ov_thresh: float = 3.5,
    use_acg: bool = True,
    holonomy_split: bool = True,
    holonomy_thresh: float = 3.0,
    max_splits: int = 2,
    ridge_spawn: bool = True,
    ridge_ess_thresh: float = 0.25,
    ridge_khat_thresh: float = 0.70,
    max_ridge_rounds: int = 2,
    spawn_per_round: int = 2,
    max_charts: int = 12,
    use_rqmc: bool = True,
    enable_curved: bool = True,
    curve_ess_gate: float = 0.45,
    curve_khat_gate: float = 0.55,
    n_qmc_elbo: int = 512,
    maxiter_elbo: int = 180,
) -> FrozenAtlas:
    """Phase 1 (uses plan_key ONLY): pilot jet rays, ridge-chain spawning, holonomy splitting, ACG tilting, overlap sync & pilot-gated curved chart."""
    cur_mus = jnp.asarray(chart_mus, dtype=jnp.float64)
    cur_Ls = jnp.asarray(chart_Ls, dtype=jnp.float64)
    d = cur_mus.shape[1]
    batch_fn = _get_batched_ray_sampler(log_prob_fn, n_radial_pairs)
    _, _, hess_fn = _get_discover_fns(log_prob_fn)

    def _run_pilot(mus_in, Ls_in, acg_As_in, acg_A_invs_in, log_det_acg_in, key_in):
        m_cur = mus_in.shape[0]
        l_invs = jax.vmap(jnp.linalg.inv)(Ls_in)
        log_det_ls = jnp.sum(jnp.log(jnp.diagonal(Ls_in, axis1=-2, axis2=-1)), axis=-1)
        m_pad = max(_MAX_PAD_CHARTS, m_cur)
        mus_p, Ls_p, L_invs_p, ldL_p, acg_As_p, acg_A_invs_p, ld_acg_p, mask_p, _ = _pad_atlas_arrays(
            mus_in, Ls_in, l_invs, log_det_ls, acg_As_in, acg_A_invs_in, log_det_acg_in, m_pad=m_pad
        )
        k_dir, k_rad = jax.random.split(key_in, 2)
        counts = [n_pilot_rays] * m_cur
        if use_rqmc:
            all_raw_z = _generate_rqmc_normals_np(counts, d, k_dir)
        else:
            all_raw_z = jax.random.normal(k_dir, (m_cur * n_pilot_rays, d), dtype=jnp.float64)
        chart_keys = jax.random.split(k_rad, m_cur)
        n0 = n_pilot_rays * 2 * n_radial_pairs
        th_list, lw_list = [], []
        for k_i in range(m_cur):
            r_keys = jax.random.split(chart_keys[k_i], n_pilot_rays)
            rz_k = all_raw_z[k_i * n_pilot_rays : (k_i + 1) * n_pilot_rays]
            k_idx = jnp.full((n_pilot_rays,), k_i, dtype=jnp.int32)
            th_k, lp_k, lq_k = batch_fn(
                r_keys,
                rz_k,
                k_idx,
                mus_p,
                Ls_p,
                L_invs_p,
                ldL_p,
                acg_As_p,
                acg_A_invs_p,
                ld_acg_p,
                mask_p,
                pou_beta,
                t_df,
                infl,
            )
            th_list.append(th_k.reshape(n0, d))
            lw_list.append((lp_k - lq_k).reshape(n0))
        p_thetas = jnp.stack(th_list, axis=0)
        p_lw = jnp.stack(lw_list, axis=0)
        z_s, hol, n_e, n_t, det = synchronize_cech_nerve(
            p_thetas, p_lw, mus_in, Ls_in, l_invs, log_det_ls, pou_beta, ov_thresh=ov_thresh, return_details=True
        )
        return l_invs, log_det_ls, p_thetas, p_lw, z_s, hol, n_e, n_t, det

    k_init, k_ridge, k_splits, k_acg, k_curve = jax.random.split(plan_key, 5)
    acg_As, acg_A_invs, log_det_acg_As = _identity_acg(cur_mus.shape[0], d)
    L_invs, log_det_Ls, pilot_thetas, pilot_lw, z_sync, max_hol, n_edges, n_tri, details = _run_pilot(
        cur_mus, cur_Ls, acg_As, acg_A_invs, log_det_acg_As, k_init
    )

    # Pilot-Residual Ridge-Chain Chart Spawning (100% Phase 1, plan_key only)
    n_ridge_spawns = 0
    if ridge_spawn and max_ridge_rounds > 0:
        ridge_keys = jax.random.split(k_ridge, max_ridge_rounds)
        for r_idx in range(max_ridge_rounds):
            M_cur = cur_mus.shape[0]
            if M_cur >= max_charts:
                break
            p_lw_np = np.asarray(pilot_lw, dtype=np.float64)
            ess_ratios, khats = _pilot_chart_diagnostics_np(p_lw_np)
            failing = [
                k for k in range(M_cur)
                if (ess_ratios[k] < ridge_ess_thresh) or (khats[k] > ridge_khat_thresh)
            ]
            if not failing:
                break

            n_to_spawn = min(spawn_per_round, max_charts - M_cur)
            new_mus, new_Ls = _spawn_ridge_chain_candidates(
                hess_fn,
                np.asarray(cur_mus, dtype=np.float64),
                np.asarray(cur_Ls, dtype=np.float64),
                np.asarray(L_invs, dtype=np.float64),
                np.asarray(pilot_thetas, dtype=np.float64),
                p_lw_np,
                failing,
                n_to_spawn=n_to_spawn,
            )
            if not new_mus:
                break

            cand_mus = jnp.concatenate([cur_mus, jnp.asarray(np.stack(new_mus, axis=0), dtype=jnp.float64)], axis=0)
            cand_Ls = jnp.concatenate([cur_Ls, jnp.asarray(np.stack(new_Ls, axis=0), dtype=jnp.float64)], axis=0)
            c_acg_As, c_acg_A_invs, c_ld_acg = _identity_acg(cand_mus.shape[0], d)
            (
                c_L_invs,
                c_ld_Ls,
                c_p_thetas,
                c_p_lw,
                c_z_sync,
                c_max_hol,
                c_n_edges,
                c_n_tri,
                c_details,
            ) = _run_pilot(cand_mus, cand_Ls, c_acg_As, c_acg_A_invs, c_ld_acg, ridge_keys[r_idx])

            c_pis = np.asarray(jax.nn.softmax(c_z_sync), dtype=np.float64)
            new_mass = float(np.sum(c_pis[M_cur:]))
            c_ess, c_khats = _pilot_chart_diagnostics_np(np.asarray(c_p_lw, dtype=np.float64))
            cur_med_k = float(np.median(np.clip(khats, -5.0, 10.0)))
            c_med_k = float(np.median(np.clip(c_khats, -5.0, 10.0)))
            cur_mean_ess = float(np.mean(ess_ratios))
            c_mean_ess = float(np.mean(c_ess))
            improved_diag = (
                (c_med_k <= cur_med_k - 0.10)
                or (c_mean_ess >= cur_mean_ess * 1.10 and c_med_k <= cur_med_k + 0.15)
                or (new_mass >= 0.05 and c_med_k <= cur_med_k + 0.10)
            )
            if np.all(np.isfinite(c_pis)) and improved_diag:
                cur_mus, cur_Ls = cand_mus, cand_Ls
                acg_As, acg_A_invs, log_det_acg_As = c_acg_As, c_acg_A_invs, c_ld_acg
                L_invs, log_det_Ls = c_L_invs, c_ld_Ls
                pilot_thetas, pilot_lw = c_p_thetas, c_p_lw
                z_sync, max_hol, n_edges, n_tri, details = c_z_sync, c_max_hol, c_n_edges, c_n_tri, c_details
                n_ridge_spawns += len(new_mus)
            else:
                break

    # Holonomy-driven automatic chart splitting (100% Phase 1, plan_key only)
    n_splits = 0
    if holonomy_split and max_splits > 0:
        split_keys = jax.random.split(k_splits, max_splits)
        for s_idx in range(max_splits):
            M_cur = cur_mus.shape[0]
            needs_split = (max_hol > holonomy_thresh) or (details["max_edge_disc"] > holonomy_thresh)
            if (not needs_split) or M_cur >= max_charts or details["worst_pair"] is None:
                break

            i_star, j_star = details["worst_pair"]
            p_thetas_np = np.asarray(pilot_thetas, dtype=np.float64)
            p_lw_np = np.asarray(pilot_lw, dtype=np.float64)
            log_rhos_np = details["log_rhos_np"]

            # Score pilot points inside the offending overlap (i*, j*)
            cand_pts = np.concatenate([p_thetas_np[i_star], p_thetas_np[j_star]], axis=0)
            score_i = p_lw_np[i_star] + log_rhos_np[i_star, :, j_star]
            score_j = p_lw_np[j_star] + log_rhos_np[j_star, :, i_star]
            cand_scores = np.concatenate([score_i, score_j], axis=0)

            order = np.argsort(cand_scores)[::-1]
            mus_np = np.asarray(cur_mus, dtype=np.float64)
            Ls_np = np.asarray(cur_Ls, dtype=np.float64)
            covs_np = np.einsum("mij,mkj->mik", Ls_np, Ls_np)
            cov_ref = 0.5 * (covs_np[i_star] + covs_np[j_star])

            mu_new = None
            for idx in order:
                if not np.isfinite(cand_scores[idx]) or not np.all(np.isfinite(cand_pts[idx])):
                    continue
                pt = cand_pts[idx]
                if all(_symmetric_mahalanobis(pt, cov_ref, mus_np[m], covs_np[m]) >= 0.75 for m in range(M_cur)):
                    mu_new = pt
                    break

            if mu_new is None:
                break

            L_new = _fit_bridge_cholesky(hess_fn, mu_new, p_thetas_np, p_lw_np, cov_ref)
            cand_mus = jnp.concatenate([cur_mus, jnp.asarray(mu_new[None, :], dtype=jnp.float64)], axis=0)
            cand_Ls = jnp.concatenate([cur_Ls, jnp.asarray(L_new[None, :, :], dtype=jnp.float64)], axis=0)

            c_acg_As, c_acg_A_invs, c_ld_acg = _identity_acg(cand_mus.shape[0], d)
            (
                c_L_invs,
                c_ld_Ls,
                c_p_thetas,
                c_p_lw,
                c_z_sync,
                c_max_hol,
                c_n_edges,
                c_n_tri,
                c_details,
            ) = _run_pilot(cand_mus, cand_Ls, c_acg_As, c_acg_A_invs, c_ld_acg, split_keys[s_idx])

            # Accept bridge chart if it reduces holonomy or overlap discrepancy
            cur_hol_cmp = max_hol if np.isfinite(max_hol) else 0.0
            cand_hol_cmp = c_max_hol if np.isfinite(c_max_hol) else 0.0
            improved = (cand_hol_cmp < cur_hol_cmp) or (
                cand_hol_cmp <= cur_hol_cmp + 0.5 and c_details["max_edge_disc"] < details["max_edge_disc"]
            )
            if improved:
                cur_mus, cur_Ls = cand_mus, cand_Ls
                acg_As, acg_A_invs, log_det_acg_As = c_acg_As, c_acg_A_invs, c_ld_acg
                L_invs, log_det_Ls = c_L_invs, c_ld_Ls
                pilot_thetas, pilot_lw = c_p_thetas, c_p_lw
                z_sync, max_hol, n_edges, n_tri, details = c_z_sync, c_max_hol, c_n_edges, c_n_tri, c_details
                n_splits += 1
            else:
                break

    # Frozen ACG directional tilting aligned to each chart's weighted pilot tangent covariance
    n_acg_tilted = 0
    if use_acg:
        acg_As, acg_A_invs, log_det_acg_As, n_acg_tilted = fit_acg_shapes(
            pilot_thetas, pilot_lw, cur_mus, L_invs
        )
        if n_acg_tilted > 0:
            L_invs, log_det_Ls, pilot_thetas, pilot_lw, z_sync, max_hol, n_edges, n_tri, details = _run_pilot(
                cur_mus, cur_Ls, acg_As, acg_A_invs, log_det_acg_As, k_acg
            )
    else:
        acg_As, acg_A_invs, log_det_acg_As = _identity_acg(cur_mus.shape[0], d)

    M_final = cur_mus.shape[0]
    pis = (1.0 - defensive_eps) * jax.nn.softmax(z_sync) + defensive_eps / M_final

    base_atlas = FrozenAtlas(
        mus=cur_mus,
        Ls=cur_Ls,
        L_invs=L_invs,
        log_det_Ls=log_det_Ls,
        acg_As=acg_As,
        acg_A_invs=acg_A_invs,
        log_det_acg_As=log_det_acg_As,
        pis=pis,
        pou_beta=pou_beta,
        t_df=t_df,
        infl=infl,
        nerve_holonomy=max_hol,
        n_nerve_edges=n_edges,
        n_nerve_triangles=n_tri,
        n_holonomy_splits=n_splits,
        n_ridge_spawns=n_ridge_spawns,
        n_acg_tilted=n_acg_tilted,
    )

    # Pilot-gated Curved-Chart Triangular Affine-Quadratic-Scale Radial Jets (Phase 1 only, d <= 30)
    if enable_curved and d <= 30:
        ess_ratios_cur, khats_cur = _pilot_chart_diagnostics_np(np.asarray(pilot_lw, dtype=np.float64))
        # Fast-path gate: if every straight-ray chart is already healthy, zero overhead!
        if np.any(ess_ratios_cur < curve_ess_gate) or np.any(khats_cur > curve_khat_gate):
            k_eval_base, k_fit_c, k_eval_c = jax.random.split(k_curve, 3)
            _, lw_base, _, diag_base = execute_frozen_atlas(
                log_prob_fn,
                base_atlas,
                k_eval_base,
                total_rays=max(32, n_pilot_rays),
                n_radial_pairs=n_radial_pairs,
                use_balance_heuristic=False,
                use_rqmc=use_rqmc,
            )
            base_ess = float(diag_base["ess_ratio"])
            base_khat = _estimate_pareto_khat_np(np.asarray(lw_base, dtype=np.float64))
            if base_ess < curve_ess_gate or base_khat > curve_khat_gate:
                mus_np = np.asarray(chart_mus, dtype=np.float64)
                Ls_np = np.asarray(chart_Ls, dtype=np.float64)
                mu_init = np.mean(mus_np, axis=0)
                covs = np.einsum("mij,mkj->mik", Ls_np, Ls_np)
                diffs = mus_np - mu_init[None, :]
                cov_init = np.mean(covs, axis=0) + (diffs.T @ diffs) / max(len(mus_np), 1)
                best_params = fit_single_curved_chart_rqmc(
                    log_prob_fn,
                    d,
                    k_fit_c,
                    mu_init=mu_init,
                    cov_init=cov_init,
                    n_qmc=n_qmc_elbo,
                    maxiter=maxiter_elbo,
                )
                if best_params is not None:
                    mu_c, Q_c, log_s_c, A_c, C_c, W_c = best_params
                    c_acg_As, c_acg_A_invs, c_ld_acg = _identity_acg(1, d)
                    eye_1 = jnp.eye(d, dtype=jnp.float64)[None, :, :]
                    curved_atlas = FrozenAtlas(
                        mus=mu_c[None, :],
                        Ls=eye_1,
                        L_invs=eye_1,
                        log_det_Ls=jnp.zeros((1,), dtype=jnp.float64),
                        acg_As=c_acg_As,
                        acg_A_invs=c_acg_A_invs,
                        log_det_acg_As=c_ld_acg,
                        pis=jnp.ones((1,), dtype=jnp.float64),
                        pou_beta=pou_beta,
                        t_df=t_df,
                        infl=infl,
                        nerve_holonomy=float("nan"),
                        n_nerve_edges=0,
                        n_nerve_triangles=0,
                        n_holonomy_splits=0,
                        n_ridge_spawns=0,
                        n_acg_tilted=0,
                        is_curved=True,
                        n_curved_charts=1,
                        curved_Qs=Q_c[None, :, :],
                        curved_log_ss=log_s_c[None, :],
                        curved_As=A_c[None, :, :],
                        curved_Cs=C_c[None, :, :],
                        curved_Ws=W_c[None, :, :],
                        curved_c_max=CURVED_C_MAX_DEFAULT,
                    )
                    _, lw_curv, _, diag_curv = execute_frozen_atlas(
                        log_prob_fn,
                        curved_atlas,
                        k_eval_c,
                        total_rays=max(32, n_pilot_rays),
                        n_radial_pairs=n_radial_pairs,
                        use_balance_heuristic=False,
                        use_rqmc=use_rqmc,
                    )
                    curv_ess = float(diag_curv["ess_ratio"])
                    lw_curv_np = np.asarray(lw_curv, dtype=np.float64)
                    curv_khat = _estimate_pareto_khat_np(lw_curv_np)
                    has_bad_w = bool(np.any(np.isnan(lw_curv_np)) or np.any(np.isposinf(lw_curv_np)))
                    improved = (curv_ess > base_ess * 1.15) or (
                        curv_khat < base_khat - 0.15 and curv_ess >= base_ess * 0.9
                    )
                    if improved and (not has_bad_w):
                        return curved_atlas

    return base_atlas


_RAY_SAMPLER_CACHE: dict[tuple[int, int], Callable] = {}
_MIS_EVAL_CACHE: dict[int, Callable] = {}


def _get_batched_ray_sampler(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    n_radial_pairs: int,
) -> Callable:
    key = (id(log_prob_fn), int(n_radial_pairs))
    if key not in _RAY_SAMPLER_CACHE:
        @jax.jit
        def _batch(
            ray_keys,
            raw_zs,
            k_indices,
            mus,
            Ls,
            L_invs,
            log_det_Ls,
            acg_As,
            acg_A_invs,
            log_det_acg_As,
            chart_mask,
            pou_beta,
            t_df,
            infl,
        ):
            return jax.vmap(
                lambda rk, rz, ki: sample_and_logq_ray(
                    rk,
                    rz,
                    log_prob_fn,
                    ki,
                    mus,
                    Ls,
                    L_invs,
                    log_det_Ls,
                    acg_As,
                    acg_A_invs,
                    log_det_acg_As,
                    pou_beta,
                    t_df,
                    infl,
                    n_radial_pairs,
                    chart_mask=chart_mask,
                )
            )(ray_keys, raw_zs, k_indices)

        _RAY_SAMPLER_CACHE[key] = _batch
    return _RAY_SAMPLER_CACHE[key]


def _get_mis_evaluator(log_prob_fn: Callable[[jax.Array], jax.Array]) -> Callable:
    key = id(log_prob_fn)
    if key not in _MIS_EVAL_CACHE:
        @jax.jit
        def _mis_log_w_batch(
            thetas_batch,
            k_gen_batch,
            lq_gen_batch,
            tilde_pis_p,
            mus_p,
            Ls_p,
            L_invs_p,
            log_det_Ls_p,
            acg_As_p,
            acg_A_invs_p,
            log_det_acg_As_p,
            chart_mask,
            pou_beta,
            t_df,
            infl,
        ):
            m_pad = mus_p.shape[0]
            atlas_proxy = FrozenAtlas(
                mus=mus_p,
                Ls=Ls_p,
                L_invs=L_invs_p,
                log_det_Ls=log_det_Ls_p,
                acg_As=acg_As_p,
                acg_A_invs=acg_A_invs_p,
                log_det_acg_As=log_det_acg_As_p,
                pis=tilde_pis_p,
                pou_beta=pou_beta,
                t_df=t_df,
                infl=infl,
                nerve_holonomy=0.0,
                n_nerve_edges=0,
                n_nerve_triangles=0,
                n_holonomy_splits=0,
                n_ridge_spawns=0,
            )
            log_pis = jnp.log(jnp.maximum(tilde_pis_p, 1e-300))
            k_arr = jnp.arange(m_pad, dtype=jnp.int32)

            def _one(th: jax.Array, k_gen: jax.Array, lq_gen: jax.Array) -> tuple[jax.Array, jax.Array]:
                lqs_inv = jax.vmap(
                    lambda j: eval_chart_log_q(th, j, log_prob_fn, atlas_proxy, chart_mask=chart_mask)
                )(k_arr)
                # Retain the generating chart's exact forward density directly
                lqs = jnp.where(k_arr == k_gen, lq_gen, lqs_inv)
                cross_center_inf = jnp.any((chart_mask > 0.5) & (k_arr != k_gen) & jnp.isposinf(lqs_inv))
                terms = jnp.where(chart_mask > 0.5, log_pis + lqs, -jnp.inf)
                log_q_mix = logsumexp(terms)
                return log_prob_fn(th) - log_q_mix, cross_center_inf

            log_w, cross_center_infs = jax.vmap(_one)(thetas_batch, k_gen_batch, lq_gen_batch)
            return log_w, cross_center_infs

        _MIS_EVAL_CACHE[key] = _mis_log_w_batch
    return _MIS_EVAL_CACHE[key]


def execute_frozen_atlas(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    atlas: FrozenAtlas,
    exec_key: jax.Array,
    total_rays: int = 512,
    n_radial_pairs: int = 2,
    use_balance_heuristic: bool = False,
    use_rqmc: bool = True,
) -> tuple[jax.Array, jax.Array, float, dict[str, float]]:
    """Phase 2 (uses exec_key ONLY): strictly frozen Tier 2 exact IS execution.

    Returns (draws[N, d], normalized_log_w[N], log_Z_hat, diagnostics).
    """
    M, d = atlas.mus.shape
    if n_radial_pairs < 1:
        raise ValueError(f"n_radial_pairs ({n_radial_pairs}) must be >= 1")

    if atlas.is_curved:
        return _execute_frozen_curved_atlas(
            log_prob_fn,
            atlas,
            exec_key,
            total_rays=total_rays,
            n_radial_pairs=n_radial_pairs,
            use_balance_heuristic=use_balance_heuristic,
            use_rqmc=use_rqmc,
        )

    # Exact-sum stratified ray allocation (strictly >= 1 ray per chart, sum == total_rays)
    counts = _allocate_exact_ray_counts(atlas.pis, total_rays)
    total_actual_rays = sum(counts)
    tilde_pis = jnp.asarray([c / total_actual_rays for c in counts], dtype=jnp.float64)

    k_list = np.concatenate([np.full(c, k, dtype=np.int32) for k, c in enumerate(counts)])
    k_indices = jnp.asarray(k_list, dtype=jnp.int32)

    k_dir, k_rad = jax.random.split(exec_key, 2)
    if use_rqmc:
        raw_zs = _generate_rqmc_normals_np(counts, d, k_dir)
    else:
        raw_zs = jax.random.normal(k_dir, (total_actual_rays, d), dtype=jnp.float64)
    ray_keys = jax.random.split(k_rad, total_actual_rays)

    m_pad = max(_MAX_PAD_CHARTS, M)
    mus_p, Ls_p, L_invs_p, ldL_p, acg_As_p, acg_A_invs_p, ld_acg_p, mask_p, pis_p = _pad_atlas_arrays(
        atlas.mus,
        atlas.Ls,
        atlas.L_invs,
        atlas.log_det_Ls,
        atlas.acg_As,
        atlas.acg_A_invs,
        atlas.log_det_acg_As,
        pis=tilde_pis,
        m_pad=m_pad,
    )

    batch_fn = _get_batched_ray_sampler(log_prob_fn, n_radial_pairs)
    thetas_all, lp_pou_all, lq_all = batch_fn(
        ray_keys,
        raw_zs,
        k_indices,
        mus_p,
        Ls_p,
        L_invs_p,
        ldL_p,
        acg_As_p,
        acg_A_invs_p,
        ld_acg_p,
        mask_p,
        atlas.pou_beta,
        atlas.t_df,
        atlas.infl,
    )

    draws = thetas_all.reshape(-1, d)  # (N, d)
    log_tilde_pis = jnp.log(tilde_pis)[k_indices][:, None]
    # Extended-space exact weight: log(rho_k * p / (tilde_pi_k * q_k))
    log_w_raw = (lp_pou_all - lq_all - log_tilde_pis).reshape(-1)  # (N,)

    # Direct coordinate-equality center-hit diagnostics across all active charts (PoU and MIS)
    g_per_ray = 2 * n_radial_pairs
    k_gen_draws = jnp.repeat(k_indices, g_per_ray)
    eq_centers = jnp.all(draws[:, None, :] == atlas.mus[None, :, :], axis=-1)  # (N, M)
    gen_mask = jax.nn.one_hot(k_gen_draws, M, dtype=jnp.bool_)  # (N, M)
    is_gen_center_hit = jnp.any(eq_centers & gen_mask, axis=-1)  # (N,)
    is_cross_center_hit = jnp.any(eq_centers & (~gen_mask), axis=-1)  # (N,)

    # Optional Rao-Blackwellized balance heuristic (no greater single-draw variance, O(NM) jet cost)
    if use_balance_heuristic and M > 1:
        lq_gen_draws = lq_all.reshape(-1)
        mis_fn = _get_mis_evaluator(log_prob_fn)
        log_w_raw, mis_cross_infs = mis_fn(
            draws,
            k_gen_draws,
            lq_gen_draws,
            pis_p,
            mus_p,
            Ls_p,
            L_invs_p,
            ldL_p,
            acg_As_p,
            acg_A_invs_p,
            ld_acg_p,
            mask_p,
            atlas.pou_beta,
            atlas.t_df,
            atlas.infl,
        )
        is_cross_center_hit = is_cross_center_hit | mis_cross_infs

    n_gen_center_hits = int(jnp.sum(is_gen_center_hit))
    n_cross_center_hits = int(jnp.sum(is_cross_center_hit))
    n_center_hits = int(jnp.sum(is_gen_center_hit | is_cross_center_hit))
    n_nonfinite_draws = int(jnp.sum(~jnp.all(jnp.isfinite(draws), axis=-1)))

    n_draws = draws.shape[0]
    n_nonfinite_weights = int(jnp.sum(~jnp.isfinite(log_w_raw)))
    log_z_hat = float(logsumexp(log_w_raw) - jnp.log(n_draws))
    log_w_norm = log_w_raw - logsumexp(log_w_raw)
    ess = float(1.0 / jnp.sum(jnp.exp(2.0 * log_w_norm)))

    return draws, log_w_norm, log_z_hat, {
        "ess": ess,
        "ess_ratio": ess / n_draws,
        "nerve_holonomy": atlas.nerve_holonomy,
        "n_charts": float(M),
        "n_nerve_edges": float(atlas.n_nerve_edges),
        "n_nerve_triangles": float(atlas.n_nerve_triangles),
        "n_holonomy_splits": float(atlas.n_holonomy_splits),
        "n_ridge_spawns": float(atlas.n_ridge_spawns),
        "n_acg_tilted": float(atlas.n_acg_tilted),
        "n_curved_charts": float(atlas.n_curved_charts),
        "is_curved": float(1.0 if atlas.is_curved else 0.0),
        "n_center_hits": float(n_center_hits),
        "n_generating_center_hits": float(n_gen_center_hits),
        "n_cross_chart_center_hits": float(n_cross_center_hits),
        "n_nonfinite_draws": float(n_nonfinite_draws),
        "n_nonfinite_weights": float(n_nonfinite_weights),
        "n_draws": float(n_draws),
    }


# =============================================================================
# 6. Curved-Chart Triangular Affine-Quadratic-Scale Radial Jets (d <= 30)
# =============================================================================

CURVED_C_MAX_DEFAULT = 12.0
CURVED_LOG_SCALE_CLIP = 14.0


def cayley_orth(s_tril_vec: jax.Array, d: int) -> jax.Array:
    """Exact SO(d) orthogonal matrix via Cayley transform Q = (I - S)(I + S)^{-1}."""
    idx = jnp.tril_indices(d, k=-1)
    m = jnp.zeros((d, d), dtype=jnp.float64).at[idx].set(s_tril_vec)
    skew = m - m.T
    eye = jnp.eye(d, dtype=jnp.float64)
    return jnp.linalg.solve(eye + skew, eye - skew)


def vec_to_tril(v: jax.Array, d: int) -> jax.Array:
    idx = jnp.tril_indices(d, k=-1)
    return jnp.zeros((d, d), dtype=jnp.float64).at[idx].set(v)


def psi_forward(
    z: jax.Array,
    mu: jax.Array,
    Q: jax.Array,
    log_s: jax.Array,
    A: jax.Array,
    C: jax.Array,
    W: jax.Array,
    c_max: float = CURVED_C_MAX_DEFAULT,
) -> tuple[jax.Array, jax.Array]:
    """Forward curved diffeomorphism theta = Psi(z) and exact log|det DPsi(z)| in O(d^2)."""
    alpha = c_max * jnp.tanh((A @ z) / c_max)
    log_scale = jnp.clip(log_s + alpha, -CURVED_LOG_SCALE_CLIP, CURVED_LOG_SCALE_CLIP)
    y = jnp.exp(log_scale) * z + C @ z + W @ (z**2)
    theta = mu + Q @ y
    return theta, jnp.sum(log_scale)


def psi_inverse(
    theta: jax.Array,
    mu: jax.Array,
    Q: jax.Array,
    log_s: jax.Array,
    A: jax.Array,
    C: jax.Array,
    W: jax.Array,
    c_max: float = CURVED_C_MAX_DEFAULT,
) -> tuple[jax.Array, jax.Array]:
    """Exact O(d^2) analytical inverse z = Psi^{-1}(theta) and log|det DPsi(z)|."""
    y = Q.T @ (theta - mu)
    d = y.shape[0]
    z0 = jnp.zeros_like(y)

    def body(i, carry):
        z_cur, ld_cur = carry
        a_i = c_max * jnp.tanh((A[i] @ z_cur) / c_max)
        ls_i = jnp.clip(log_s[i] + a_i, -CURVED_LOG_SCALE_CLIP, CURVED_LOG_SCALE_CLIP)
        lin_i = C[i] @ z_cur
        quad_i = W[i] @ (z_cur**2)
        z_i = jnp.exp(-ls_i) * (y[i] - lin_i - quad_i)
        return z_cur.at[i].set(z_i), ld_cur + ls_i

    return jax.lax.fori_loop(0, d, body, (z0, jnp.asarray(0.0, dtype=y.dtype)))


def fit_curved_ray_sas_t(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    k_idx: int,
    u: jax.Array,
    mus: jax.Array,
    Qs: jax.Array,
    log_ss: jax.Array,
    As: jax.Array,
    Cs: jax.Array,
    Ws: jax.Array,
    pou_L_invs: jax.Array,
    pou_log_det_Ls: jax.Array,
    pou_beta: float,
    t_df: float,
    infl: float,
    c_max: float = CURVED_C_MAX_DEFAULT,
    chart_mask: jax.Array | None = None,
    single_chart: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """5-step damped Halley 4th-order jax.jet SAS-Student-t ray builder along Psi_k(e^s u)."""
    d = u.shape[0]
    mu_k = mus[k_idx]
    Q_k = Qs[k_idx]
    log_s_k = log_ss[k_idx]
    A_k = As[k_idx]
    C_k = Cs[k_idx]
    W_k = Ws[k_idx]
    kappa_min = 0.25

    def _damped_halley_step(s_cur: jax.Array, max_step: float):
        s_clamped = jnp.clip(s_cur, -10.0, 10.0)
        if not single_chart:
            th_cur, _ = psi_forward(jnp.exp(s_clamped) * u, mu_k, Q_k, log_s_k, A_k, C_k, W_k, c_max=c_max)
            diffs_cur = th_cur[None, :] - mus
            w_cur = jnp.einsum("mij,mj->mi", pou_L_invs, diffs_cur)
            logits_cur = -0.5 * jnp.sum(w_cur**2, axis=-1) / pou_beta - pou_log_det_Ls
            if chart_mask is not None:
                logits_cur = jnp.where(chart_mask > 0.5, logits_cur, -jnp.inf)
            pou_shift = jax.lax.stop_gradient(jnp.max(logits_cur))
        else:
            pou_shift = None

        def h_ku(s: jax.Array) -> jax.Array:
            z = jnp.exp(s) * u
            theta, ld_psi = psi_forward(z, mu_k, Q_k, log_s_k, A_k, C_k, W_k, c_max=c_max)
            lp = log_prob_fn(theta)
            if single_chart:
                return lp + ld_psi + d * s
            l_rho = log_pou_weights(
                theta, mus, pou_L_invs, pou_log_det_Ls, pou_beta, shift=pou_shift, chart_mask=chart_mask
            )[k_idx]
            return lp + ld_psi + l_rho + d * s

        h0, (h1, h2, h3, h4) = _scalar_jet4(h_ku, s_clamped)
        denom = 2.0 * h2 * h2 - h1 * h3
        safe_denom = jnp.where(jnp.abs(denom) > 1e-8, denom, jnp.copysign(1e-8, denom))
        halley = -2.0 * h1 * h2 / safe_denom
        good_concave = (h2 < -kappa_min) & (denom > 0.0) & jnp.isfinite(halley)
        ascent = jnp.where(jnp.isfinite(h1), 0.25 * h1, 0.0)
        delta_s = jnp.clip(jnp.where(good_concave, halley, ascent), -max_step, max_step)
        return jnp.clip(s_clamped + delta_s, -10.0, 10.0), (h0, h1, h2, h3, h4)

    s0 = 0.5 * jnp.log(jnp.asarray(d, dtype=u.dtype))
    s1, _ = _damped_halley_step(s0, max_step=3.0)
    s2, _ = _damped_halley_step(s1, max_step=2.0)
    s3, _ = _damped_halley_step(s2, max_step=1.5)
    s4, _ = _damped_halley_step(s3, max_step=1.0)
    s_star, (_, h1, h2, h3, h4) = _damped_halley_step(s4, max_step=0.5)

    kappa2 = jnp.clip(jnp.where(jnp.isfinite(h2), -h2, 1.0), kappa_min, 1e6)
    gamma3 = jnp.where(jnp.isfinite(h3), h3 / (kappa2**1.5), 0.0)
    gamma4 = jnp.where(jnp.isfinite(h4), h4 / (kappa2**2.0), 0.0)

    delta = jnp.clip(1.0 - 0.12 * gamma4, 0.90, 1.40)
    eps = jnp.clip(gamma3 / 3.0, -0.90, 0.90)
    tau = infl * jnp.sqrt((1.0 + (delta**2) / t_df) / kappa2)
    s_loc = s_star - tau * jnp.sinh(eps / delta)
    return s_loc, tau, eps, delta


def sample_and_logq_curved_ray(
    ray_key: jax.Array,
    raw_z: jax.Array,
    log_prob_fn: Callable[[jax.Array], jax.Array],
    k_idx: int,
    mus: jax.Array,
    Qs: jax.Array,
    log_ss: jax.Array,
    As: jax.Array,
    Cs: jax.Array,
    Ws: jax.Array,
    pou_L_invs: jax.Array,
    pou_log_det_Ls: jax.Array,
    acg_As: jax.Array,
    acg_A_invs: jax.Array,
    log_det_acg_As: jax.Array,
    pou_beta: float,
    t_df: float,
    infl: float,
    n_radial_pairs: int = 2,
    c_max: float = CURVED_C_MAX_DEFAULT,
    chart_mask: jax.Array | None = None,
    single_chart: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project 1 ACG ray u on S^{d-1}, fit curved 4th-order jet SAS-t, emit G exact draws."""
    d = mus.shape[1]
    k_g, k_chi = jax.random.split(ray_key, 2)

    raw_u = acg_As[k_idx] @ raw_z
    max_abs_u = jnp.max(jnp.abs(raw_u))
    is_zero_u = max_abs_u == 0.0
    safe_scale_u = jnp.where(is_zero_u, 1.0, max_abs_u)
    u_scaled = raw_u / safe_scale_u
    u_norm = jnp.linalg.norm(u_scaled)
    safe_u_norm = jnp.where(is_zero_u, 1.0, u_norm)
    e0 = jnp.zeros_like(raw_u).at[0].set(1.0)
    u = jnp.where(is_zero_u, e0, u_scaled / safe_u_norm)
    log_q_ang = acg_log_density(u, acg_A_invs[k_idx], log_det_acg_As[k_idx])

    s_loc, tau, eps, delta = fit_curved_ray_sas_t(
        log_prob_fn,
        k_idx,
        u,
        mus,
        Qs,
        log_ss,
        As,
        Cs,
        Ws,
        pou_L_invs,
        pou_log_det_Ls,
        pou_beta,
        t_df,
        infl,
        c_max=c_max,
        chart_mask=chart_mask,
        single_chart=single_chart,
    )

    g = jax.random.normal(k_g, (n_radial_pairs,), dtype=mus.dtype)
    chi2 = 2.0 * jax.random.gamma(k_chi, 0.5 * t_df, shape=(n_radial_pairs,), dtype=mus.dtype)
    xi_half = g / jnp.sqrt(chi2 / t_df)
    xi = jnp.concatenate([xi_half, -xi_half], axis=0)

    y_rad = jnp.sinh((jnp.arcsinh(xi) + eps) / delta)
    s = s_loc + tau * y_rad
    log_q_rad = (
        _student_t_logpdf(xi, t_df)
        + jnp.log(delta)
        - jnp.log(tau)
        + 0.5 * jnp.log1p(xi**2)
        - 0.5 * jnp.log1p(y_rad**2)
    )

    mu_k = mus[k_idx]
    Q_k = Qs[k_idx]
    log_s_k = log_ss[k_idx]
    A_k = As[k_idx]
    C_k = Cs[k_idx]
    W_k = Ws[k_idx]

    def _eval_s(si: jax.Array):
        z = jnp.exp(si) * u
        th, ld_psi = psi_forward(z, mu_k, Q_k, log_s_k, A_k, C_k, W_k, c_max=c_max)
        lp = log_prob_fn(th)
        if not single_chart:
            l_rho = log_pou_weights(
                th, mus, pou_L_invs, pou_log_det_Ls, pou_beta, chart_mask=chart_mask
            )[k_idx]
            lp_pou = lp + l_rho
        else:
            lp_pou = lp
        lq_geom = log_q_ang - ld_psi - d * si
        return th, lp_pou, lq_geom

    thetas, log_p_pou, lq_geom = jax.vmap(_eval_s)(s)
    log_q_chart = log_q_rad + lq_geom
    return thetas, log_p_pou, log_q_chart


def eval_curved_chart_log_q(
    theta: jax.Array,
    k_idx: int,
    log_prob_fn: Callable[[jax.Array], jax.Array],
    atlas: FrozenAtlas,
    chart_mask: jax.Array | None = None,
    single_chart: bool = False,
) -> jax.Array:
    """Exact pointwise log q_k(theta) at arbitrary theta via exact O(d^2) inverse."""
    assert atlas.curved_Qs is not None and atlas.curved_log_ss is not None
    assert atlas.curved_As is not None and atlas.curved_Cs is not None and atlas.curved_Ws is not None
    d = theta.shape[0]
    z, ld_psi = psi_inverse(
        theta,
        atlas.mus[k_idx],
        atlas.curved_Qs[k_idx],
        atlas.curved_log_ss[k_idx],
        atlas.curved_As[k_idx],
        atlas.curved_Cs[k_idx],
        atlas.curved_Ws[k_idx],
        c_max=atlas.curved_c_max,
    )
    max_abs = jnp.max(jnp.abs(z))
    is_zero = max_abs == 0.0
    safe_scale = jnp.where(is_zero, 1.0, max_abs)
    z_scaled = z / safe_scale
    r_scaled = jnp.linalg.norm(z_scaled)
    s = jnp.where(is_zero, -700.0, jnp.log(safe_scale) + jnp.log(r_scaled))
    e0 = jnp.zeros_like(z).at[0].set(1.0)
    u = jnp.where(is_zero, e0, z_scaled / r_scaled)

    s_loc, tau, eps, delta = fit_curved_ray_sas_t(
        log_prob_fn,
        k_idx,
        u,
        atlas.mus,
        atlas.curved_Qs,
        atlas.curved_log_ss,
        atlas.curved_As,
        atlas.curved_Cs,
        atlas.curved_Ws,
        atlas.L_invs,
        atlas.log_det_Ls,
        atlas.pou_beta,
        atlas.t_df,
        atlas.infl,
        c_max=atlas.curved_c_max,
        chart_mask=chart_mask,
        single_chart=single_chart,
    )
    y_rad = (s - s_loc) / tau
    xi = jnp.sinh(delta * jnp.arcsinh(y_rad) - eps)
    log_q_rad = (
        _student_t_logpdf(xi, atlas.t_df)
        + jnp.log(delta)
        - jnp.log(tau)
        + 0.5 * jnp.log1p(xi**2)
        - 0.5 * jnp.log1p(y_rad**2)
    )
    log_q_ang = acg_log_density(u, atlas.acg_A_invs[k_idx], atlas.log_det_acg_As[k_idx])
    log_q = log_q_rad + log_q_ang - ld_psi - d * s
    return jnp.where(is_zero, jnp.inf, log_q)


_CURVED_ELBO_CACHE: dict[tuple[int, int], Callable] = {}
_CURVED_SAMPLER_CACHE: dict[tuple[int, int, bool], Callable] = {}


def _get_curved_elbo_vag(log_prob_fn: Callable[[jax.Array], jax.Array], d: int) -> Callable:
    key = (id(log_prob_fn), d)
    if key not in _CURVED_ELBO_CACHE:
        n_tril = d * (d - 1) // 2

        def _loss(x, z_batch, Q0, reg_aw, c_max):
            i = 0
            mu = x[i : i + d]; i += d
            log_s = x[i : i + d]; i += d
            a_v = x[i : i + n_tril]; i += n_tril
            c_v = x[i : i + n_tril]; i += n_tril
            w_v = x[i : i + n_tril]; i += n_tril
            s_v = x[i : i + n_tril]
            Q = Q0 @ cayley_orth(s_v, d)
            A = vec_to_tril(a_v, d)
            C = vec_to_tril(c_v, d)
            W = vec_to_tril(w_v, d)

            def _one(z):
                th, ld = psi_forward(z, mu, Q, log_s, A, C, W, c_max=c_max)
                lp = log_prob_fn(th)
                return lp + ld + 0.5 * jnp.sum(z**2)

            elbo = jnp.mean(jax.vmap(_one)(z_batch))
            reg = reg_aw * (jnp.sum(A**2) + jnp.sum(W**2))
            return -elbo + reg

        _CURVED_ELBO_CACHE[key] = jax.jit(jax.value_and_grad(_loss))
    return _CURVED_ELBO_CACHE[key]


def _get_curved_ray_sampler(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    n_radial_pairs: int,
    single_chart: bool,
) -> Callable:
    key = (id(log_prob_fn), int(n_radial_pairs), bool(single_chart))
    if key not in _CURVED_SAMPLER_CACHE:
        @jax.jit
        def _batch(
            ray_keys,
            raw_zs,
            k_indices,
            mus,
            Qs,
            log_ss,
            As,
            Cs,
            Ws,
            pou_L_invs,
            pou_log_det_Ls,
            acg_As,
            acg_A_invs,
            log_det_acg_As,
            chart_mask,
            pou_beta,
            t_df,
            infl,
            c_max,
        ):
            return jax.vmap(
                lambda rk, rz, ki: sample_and_logq_curved_ray(
                    rk,
                    rz,
                    log_prob_fn,
                    ki,
                    mus,
                    Qs,
                    log_ss,
                    As,
                    Cs,
                    Ws,
                    pou_L_invs,
                    pou_log_det_Ls,
                    acg_As,
                    acg_A_invs,
                    log_det_acg_As,
                    pou_beta,
                    t_df,
                    infl,
                    n_radial_pairs=n_radial_pairs,
                    c_max=c_max,
                    chart_mask=chart_mask,
                    single_chart=single_chart,
                )
            )(ray_keys, raw_zs, k_indices)

        _CURVED_SAMPLER_CACHE[key] = _batch
    return _CURVED_SAMPLER_CACHE[key]


def _unpack_curved_params(x: jax.Array, Q0: jax.Array, d: int):
    n_tril = d * (d - 1) // 2
    i = 0
    mu = x[i : i + d]; i += d
    log_s = x[i : i + d]; i += d
    a_v = x[i : i + n_tril]; i += n_tril
    c_v = x[i : i + n_tril]; i += n_tril
    w_v = x[i : i + n_tril]; i += n_tril
    s_v = x[i : i + n_tril]
    Q = Q0 @ cayley_orth(s_v, d)
    A = vec_to_tril(a_v, d)
    C = vec_to_tril(c_v, d)
    W = vec_to_tril(w_v, d)
    return mu, Q, log_s, A, C, W


_GAUSS_VI_CACHE: dict[tuple[int, int], Callable] = {}
_HESS_BATCH_CACHE: dict[int, Callable] = {}


def _get_gauss_vi_vag(log_prob_fn: Callable[[jax.Array], jax.Array], d: int) -> Callable:
    key = (id(log_prob_fn), d)
    if key not in _GAUSS_VI_CACHE:
        idx_tril = jnp.tril_indices(d, k=-1)

        def _loss(x: jax.Array, z_batch: jax.Array) -> jax.Array:
            mu = x[:d]
            log_diag = jnp.clip(x[d : 2 * d], -8.0, 8.0)
            off = x[2 * d :]
            L = jnp.diag(jnp.exp(log_diag)).at[idx_tril].set(off)
            thetas = mu[None, :] + z_batch @ L.T
            lps = jax.vmap(log_prob_fn)(thetas)
            return -(jnp.mean(lps) + jnp.sum(log_diag))

        _GAUSS_VI_CACHE[key] = jax.jit(jax.value_and_grad(_loss))
    return _GAUSS_VI_CACHE[key]


def _get_hess_batch_fn(log_prob_fn: Callable[[jax.Array], jax.Array]) -> Callable:
    key = id(log_prob_fn)
    if key not in _HESS_BATCH_CACHE:
        h_single = jax.hessian(lambda x: -log_prob_fn(x))
        _HESS_BATCH_CACHE[key] = jax.jit(jax.vmap(h_single))
    return _HESS_BATCH_CACHE[key]


def fit_gaussian_vi_rqmc(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    d: int,
    plan_key: jax.Array,
    mu_init: np.ndarray | None = None,
    n_qmc: int = 256,
    maxiter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-covariance Gaussian RQMC-ELBO warm-start (entropy prevents funnel-neck collapse)."""
    n_tril = d * (d - 1) // 2
    z_half = _generate_rqmc_normals_np([n_qmc // 2], d, plan_key)
    z_batch = jnp.concatenate([z_half, -z_half], axis=0)
    vag_fn = _get_gauss_vi_vag(log_prob_fn, d)

    starts = [np.zeros(2 * d + n_tril, dtype=np.float64)]
    if mu_init is not None and np.all(np.isfinite(mu_init)) and np.linalg.norm(mu_init) > 0.5:
        x_m = np.zeros(2 * d + n_tril, dtype=np.float64)
        x_m[:d] = np.clip(mu_init, -20.0, 20.0)
        starts.append(x_m)

    best_fun = float("inf")
    best_x = starts[0]
    for s in starts:
        def obj(x_np: np.ndarray) -> tuple[float, np.ndarray]:
            v, g = vag_fn(jnp.asarray(x_np, dtype=jnp.float64), z_batch)
            vf = float(v)
            gf = np.asarray(g, dtype=np.float64)
            if not np.isfinite(vf) or not np.all(np.isfinite(gf)):
                return 1e12, np.clip(x_np - s, -1.0, 1.0) * 1e3
            return vf, gf

        res = minimize(obj, s, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-9})
        v_end, g_end = vag_fn(jnp.asarray(res.x, dtype=jnp.float64), z_batch)
        vf_end = float(v_end)
        gf_end = np.asarray(g_end, dtype=np.float64)
        if np.isfinite(vf_end) and np.all(np.isfinite(gf_end)) and vf_end < best_fun:
            best_fun = vf_end
            best_x = res.x

    mu = best_x[:d]
    log_diag = np.clip(best_x[d : 2 * d], -8.0, 8.0)
    L = np.diag(np.exp(log_diag))
    tril_i, tril_j = np.tril_indices(d, k=-1)
    L[tril_i, tril_j] = best_x[2 * d :]
    Sigma = L @ L.T
    return mu, Sigma


def compute_hv_pca_basis(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    mu: np.ndarray,
    Sigma: np.ndarray,
) -> np.ndarray:
    """PCA eigenvectors of Sigma_VI ordered by whitened Hessian sensitivity (causal parents first)."""
    d = len(mu)
    vals, Q_pca = np.linalg.eigh(0.5 * (Sigma + Sigma.T))
    order_desc = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order_desc], 1e-8)
    Q_pca = Q_pca[:, order_desc]
    stds = np.sqrt(vals)
    S_half = (Q_pca * stds[None, :]) @ Q_pca.T

    deltas = (Q_pca * (0.5 * stds)[None, :]).T  # (d, d)
    pts = np.vstack([mu[None, :] + deltas, mu[None, :] - deltas])  # (2d, d)
    hess_batch = _get_hess_batch_fn(log_prob_fn)
    Hs = np.asarray(hess_batch(jnp.asarray(pts, dtype=jnp.float64)), dtype=jnp.float64)
    dH = Hs[:d] - Hs[d:]

    scores = np.zeros(d, dtype=np.float64)
    for k in range(d):
        W_k = S_half @ dH[k] @ S_half
        scores[k] = float(np.linalg.norm(W_k, "fro")) if np.all(np.isfinite(W_k)) else -np.inf

    order_hv = np.argsort(scores)[::-1]
    Q_hv = Q_pca[:, order_hv]
    if np.linalg.det(Q_hv) < 0:
        Q_hv[:, -1] *= -1.0
    return Q_hv


def _init_curved_x0_from_gauss(mu: np.ndarray, Sigma: np.ndarray, Q0: np.ndarray, d: int) -> np.ndarray:
    """Exact algebraic Cholesky warm-start of (mu, log_s, C) in basis Q0."""
    n_tril = d * (d - 1) // 2
    x0 = np.zeros(2 * d + 4 * n_tril, dtype=np.float64)
    x0[:d] = mu
    S_y = Q0.T @ Sigma @ Q0
    S_y = 0.5 * (S_y + S_y.T) + 1e-8 * np.eye(d)
    try:
        L_y = np.linalg.cholesky(S_y)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(S_y)
        vals = np.maximum(vals, 1e-6)
        L_y = np.linalg.cholesky((vecs * vals[None, :]) @ vecs.T)
    x0[d : 2 * d] = np.log(np.clip(np.diag(L_y), 1e-4, 1e4))
    tril_i, tril_j = np.tril_indices(d, k=-1)
    # Parameter layout: mu (d), log_s (d), a_v (n_tril), c_v (n_tril), w_v (n_tril), s_v (n_tril)
    c_start = 2 * d + n_tril
    x0[c_start : c_start + n_tril] = L_y[tril_i, tril_j]
    return x0


def fit_single_curved_chart_rqmc(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    d: int,
    plan_key: jax.Array,
    mu_init: np.ndarray | None = None,
    cov_init: np.ndarray | None = None,
    n_qmc: int = 512,
    reg_aw: float = 1e-3,
    maxiter: int = 180,
    c_max: float = CURVED_C_MAX_DEFAULT,
):
    """Fit curved diffeomorphism Psi(z) via Gaussian-VI warm-start + Hessian-Variation PCA basis (plan_key ONLY)."""
    k_g, k_c = jax.random.split(plan_key, 2)

    # Step 1: Full-covariance Gaussian RQMC-ELBO warm-start (avoids funnel-neck singularities)
    mu_vi, Sigma_vi = fit_gaussian_vi_rqmc(log_prob_fn, d, k_g, mu_init=mu_init, n_qmc=256, maxiter=100)

    # Step 2: Whitened Hessian-variation ordered PCA basis Q_hv (nonlinear causal parents first)
    Q_hv = compute_hv_pca_basis(log_prob_fn, mu_vi, Sigma_vi)

    # Candidate bases: Q_hv (always) and I (when Q_hv differs meaningfully from I)
    q0_list = [Q_hv]
    if np.max(np.abs(np.abs(Q_hv) - np.eye(d))) > 0.15:
        q0_list.append(np.eye(d, dtype=np.float64))

    z_half = _generate_rqmc_normals_np([n_qmc // 2], d, k_c)
    z_batch = jnp.concatenate([z_half, -z_half], axis=0)
    vag = _get_curved_elbo_vag(log_prob_fn, d)

    best_fun = float("inf")
    best_params = None

    for Q0_np in q0_list:
        Q0 = jnp.asarray(Q0_np, dtype=jnp.float64)
        x0 = _init_curved_x0_from_gauss(mu_vi, Sigma_vi, Q0_np, d)

        def obj(x_np: np.ndarray) -> tuple[float, np.ndarray]:
            val, g = vag(jnp.asarray(x_np, dtype=jnp.float64), z_batch, Q0, reg_aw, c_max)
            vf = float(val)
            gf = np.asarray(g, dtype=np.float64)
            if not np.isfinite(vf) or not np.all(np.isfinite(gf)):
                # Push line search back toward safe x0 instead of zero-grad early termination
                return 1e12, np.clip(x_np - x0, -1.0, 1.0) * 1e3
            return vf, gf

        res = minimize(
            obj,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-5},
        )
        v_end, g_end = vag(jnp.asarray(res.x, dtype=jnp.float64), z_batch, Q0, reg_aw, c_max)
        vf_end = float(v_end)
        gf_end = np.asarray(g_end, dtype=np.float64)
        if np.isfinite(vf_end) and np.all(np.isfinite(gf_end)) and vf_end < best_fun:
            best_fun = vf_end
            best_params = _unpack_curved_params(jnp.asarray(res.x, dtype=jnp.float64), Q0, d)

    return best_params


def _execute_frozen_curved_atlas(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    atlas: FrozenAtlas,
    exec_key: jax.Array,
    total_rays: int = 512,
    n_radial_pairs: int = 2,
    use_balance_heuristic: bool = False,
    use_rqmc: bool = True,
) -> tuple[jax.Array, jax.Array, float, dict[str, float]]:
    """Phase 2 (exec_key ONLY): exact Tier 2 IS execution on a curved FrozenAtlas."""
    assert atlas.curved_Qs is not None and atlas.curved_log_ss is not None
    assert atlas.curved_As is not None and atlas.curved_Cs is not None and atlas.curved_Ws is not None
    M, d = atlas.mus.shape
    single_chart = M == 1

    counts = _allocate_exact_ray_counts(atlas.pis, total_rays)
    total_actual_rays = sum(counts)
    tilde_pis = jnp.asarray([c / total_actual_rays for c in counts], dtype=jnp.float64)

    k_list = np.concatenate([np.full(c, k, dtype=np.int32) for k, c in enumerate(counts)])
    k_indices = jnp.asarray(k_list, dtype=jnp.int32)

    k_dir, k_rad = jax.random.split(exec_key, 2)
    if use_rqmc:
        raw_zs = _generate_rqmc_normals_np(counts, d, k_dir)
    else:
        raw_zs = jax.random.normal(k_dir, (total_actual_rays, d), dtype=jnp.float64)
    ray_keys = jax.random.split(k_rad, total_actual_rays)

    mask = jnp.ones((M,), dtype=jnp.float64)
    batch_fn = _get_curved_ray_sampler(log_prob_fn, n_radial_pairs, single_chart=single_chart)
    thetas_all, lp_pou_all, lq_all = batch_fn(
        ray_keys,
        raw_zs,
        k_indices,
        atlas.mus,
        atlas.curved_Qs,
        atlas.curved_log_ss,
        atlas.curved_As,
        atlas.curved_Cs,
        atlas.curved_Ws,
        atlas.L_invs,
        atlas.log_det_Ls,
        atlas.acg_As,
        atlas.acg_A_invs,
        atlas.log_det_acg_As,
        mask,
        atlas.pou_beta,
        atlas.t_df,
        atlas.infl,
        atlas.curved_c_max,
    )

    draws = thetas_all.reshape(-1, d)
    log_tilde_pis = jnp.log(tilde_pis)[k_indices][:, None]
    log_w_raw = (lp_pou_all - lq_all - log_tilde_pis).reshape(-1)

    g_per_ray = 2 * n_radial_pairs
    k_gen_draws = jnp.repeat(k_indices, g_per_ray)
    eq_centers = jnp.all(draws[:, None, :] == atlas.mus[None, :, :], axis=-1)
    gen_mask = jax.nn.one_hot(k_gen_draws, M, dtype=jnp.bool_)
    is_gen_center_hit = jnp.any(eq_centers & gen_mask, axis=-1)
    is_cross_center_hit = jnp.any(eq_centers & (~gen_mask), axis=-1)

    if use_balance_heuristic and M > 1:
        lq_gen_draws = lq_all.reshape(-1)
        log_pis = jnp.log(jnp.maximum(tilde_pis, 1e-300))
        k_arr = jnp.arange(M, dtype=jnp.int32)

        def _mis_one(th, k_gen, lq_gen):
            lqs_inv = jax.vmap(
                lambda j: eval_curved_chart_log_q(th, j, log_prob_fn, atlas, chart_mask=mask, single_chart=False)
            )(k_arr)
            lqs = jnp.where(k_arr == k_gen, lq_gen, lqs_inv)
            return log_prob_fn(th) - logsumexp(log_pis + lqs)

        log_w_raw = jax.vmap(_mis_one)(draws, k_gen_draws, lq_gen_draws)

    n_gen_center_hits = int(jnp.sum(is_gen_center_hit))
    n_cross_center_hits = int(jnp.sum(is_cross_center_hit))
    n_center_hits = int(jnp.sum(is_gen_center_hit | is_cross_center_hit))
    n_nonfinite_draws = int(jnp.sum(~jnp.all(jnp.isfinite(draws), axis=-1)))

    n_draws = draws.shape[0]
    n_nonfinite_weights = int(jnp.sum(~jnp.isfinite(log_w_raw)))
    log_z_hat = float(logsumexp(log_w_raw) - jnp.log(n_draws))
    log_w_norm = log_w_raw - logsumexp(log_w_raw)
    ess = float(1.0 / jnp.sum(jnp.exp(2.0 * log_w_norm)))

    return draws, log_w_norm, log_z_hat, {
        "ess": ess,
        "ess_ratio": ess / n_draws,
        "nerve_holonomy": atlas.nerve_holonomy,
        "n_charts": float(M),
        "n_nerve_edges": float(atlas.n_nerve_edges),
        "n_nerve_triangles": float(atlas.n_nerve_triangles),
        "n_holonomy_splits": float(atlas.n_holonomy_splits),
        "n_ridge_spawns": float(atlas.n_ridge_spawns),
        "n_acg_tilted": float(atlas.n_acg_tilted),
        "n_curved_charts": float(atlas.n_curved_charts),
        "is_curved": 1.0,
        "n_center_hits": float(n_center_hits),
        "n_generating_center_hits": float(n_gen_center_hits),
        "n_cross_chart_center_hits": float(n_cross_center_hits),
        "n_nonfinite_draws": float(n_nonfinite_draws),
        "n_nonfinite_weights": float(n_nonfinite_weights),
        "n_draws": float(n_draws),
    }


# =============================================================================
# 7. Matrix-Free DPLR High-Dimensional Backend (d > 150, Spectral-Gated)
# =============================================================================

DPLR_DEFAULT_MU_MIN = 1e-4
DPLR_DEFAULT_MU_MAX = 1e6
DPLR_SPECTRAL_SPREAD_GATE = 2.5


@dataclass(frozen=True)
class DPLRCharts:
    """Collection of M charts with exact O(k d) Diagonal-Plus-Low-Rank factors."""

    mus: jax.Array            # (M, d)
    diag_sqrt: jax.Array      # (M, d)  D_k^{1/2}
    diag_inv_sqrt: jax.Array  # (M, d)  D_k^{-1/2}
    Qs: jax.Array             # (M, d, k) orthonormal columns per chart
    c_fwd: jax.Array          # (M, k)  mu_k^{-1/2} - 1
    c_inv: jax.Array          # (M, k)  mu_k^{1/2} - 1
    alphas: jax.Array         # (M, k)  mu_k - 1
    log_det_Ls: jax.Array     # (M,)    exact log |det L_k|
    max_bulk_spread: float = 1.0  # Pass-2 uncaptured bulk Ritz ratio max(mu_bulk)/min(mu_bulk)


@dataclass(frozen=True)
class FrozenDPLRAtlas:
    """Immutable DPLR atlas frozen at the end of Phase 1 (plan_key)."""

    charts: DPLRCharts
    pis: jax.Array
    pou_beta: float
    t_df: float
    infl: float
    nerve_holonomy: float
    n_nerve_edges: int
    n_nerve_triangles: int


def dplr_apply_L(
    u: jax.Array,
    diag_inv_sqrt: jax.Array,
    Q: jax.Array,
    c_fwd: jax.Array,
) -> jax.Array:
    """Compute L_k @ u = D_k^{-1/2} (u + Q_k (c_fwd * (Q_k^T u))) in O(k d)."""
    proj = Q.T @ u
    return diag_inv_sqrt * (u + Q @ (c_fwd * proj))


def dplr_apply_L_inv(
    diff: jax.Array,
    diag_sqrt: jax.Array,
    Q: jax.Array,
    c_inv: jax.Array,
) -> jax.Array:
    """Compute L_k^{-1} @ diff = w + Q_k (c_inv * (Q_k^T w)), w = D_k^{1/2} diff, in O(k d)."""
    w = diag_sqrt * diff
    proj = Q.T @ w
    return w + Q @ (c_inv * proj)


def dplr_maha_sq_all_charts(
    theta: jax.Array,
    mus: jax.Array,
    diag_sqrt: jax.Array,
    Qs: jax.Array,
    alphas: jax.Array,
) -> jax.Array:
    """Compute ||L_m^{-1}(theta - mu_m)||_2^2 for all M charts simultaneously in O(M k d)."""
    diffs = theta[None, :] - mus
    w = diag_sqrt * diffs
    proj = jnp.einsum("mdk,md->mk", Qs, w)
    return jnp.sum(w * w, axis=-1) + jnp.sum(alphas * (proj * proj), axis=-1)


def dplr_log_pou_weights(
    theta: jax.Array,
    mus: jax.Array,
    diag_sqrt: jax.Array,
    Qs: jax.Array,
    alphas: jax.Array,
    log_det_Ls: jax.Array,
    beta: float,
    shift: jax.Array | None = None,
    chart_mask: jax.Array | None = None,
) -> jax.Array:
    """Exact smooth Partition of Unity log rho_m(theta) in O(M k d), jet-compatible."""
    maha_sq = dplr_maha_sq_all_charts(theta, mus, diag_sqrt, Qs, alphas)
    logits = -0.5 * maha_sq / beta - log_det_Ls
    if chart_mask is None:
        if shift is None:
            return logits - logsumexp(logits)
        lse = shift + jnp.log(jnp.sum(jnp.exp(logits - shift)))
        return logits - lse
    if shift is None:
        masked_logits = jnp.where(chart_mask > 0.5, logits, -jnp.inf)
        return logits - logsumexp(masked_logits)
    safe_diff = jnp.where(chart_mask > 0.5, logits - shift, 0.0)
    exp_terms = jnp.where(chart_mask > 0.5, jnp.exp(safe_diff), 0.0)
    lse = shift + jnp.log(jnp.sum(exp_terms))
    return logits - lse


def _lanczos_tridiag_np(
    matvec_np: Callable[[np.ndarray], np.ndarray],
    d: int,
    m_steps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-reorthogonalized (CGS2) Lanczos in NumPy calling JIT-compiled HVP."""
    V = np.zeros((d, m_steps), dtype=np.float64)
    q0 = rng.standard_normal(d)
    q0 /= max(float(np.linalg.norm(q0)), 1e-12)
    V[:, 0] = q0
    alphas = np.zeros((m_steps,), dtype=np.float64)
    betas = np.zeros((m_steps,), dtype=np.float64)
    beta_prev = 0.0

    for j in range(m_steps):
        q_j = V[:, j]
        w = matvec_np(q_j)
        a_j = float(q_j @ w)
        w = w - a_j * q_j - (beta_prev * V[:, j - 1] if j > 0 else 0.0)
        Vj = V[:, : j + 1]
        w -= Vj @ (Vj.T @ w)
        w -= Vj @ (Vj.T @ w)
        b_j = float(np.linalg.norm(w))
        alphas[j] = a_j
        if b_j < 1e-11:
            betas[j] = 0.0
            if j + 1 < m_steps:
                q_new = rng.standard_normal(d)
                q_new -= Vj @ (Vj.T @ q_new)
                q_new -= Vj @ (Vj.T @ q_new)
                V[:, j + 1] = q_new / max(float(np.linalg.norm(q_new)), 1e-12)
            beta_prev = 0.0
        else:
            betas[j] = b_j
            if j + 1 < m_steps:
                V[:, j + 1] = w / b_j
            beta_prev = b_j

    T = np.diag(alphas) + np.diag(betas[:-1], k=1) + np.diag(betas[:-1], k=-1)
    evals, evecs = np.linalg.eigh(T)
    return evals, V @ evecs


_HVP_CACHE: dict[int, tuple[Callable, Callable]] = {}


def _get_hvp_fns(log_prob_fn: Callable[[jax.Array], jax.Array]) -> tuple[Callable, Callable]:
    key = id(log_prob_fn)
    if key not in _HVP_CACHE:
        grad_fn = jax.grad(log_prob_fn)

        @jax.jit
        def _neg_hvp(mu: jax.Array, v: jax.Array) -> jax.Array:
            _, hv = jax.jvp(grad_fn, (mu,), (v,))
            return -hv

        @jax.jit
        def _neg_hvp_batch(mu: jax.Array, V: jax.Array) -> jax.Array:
            return jax.vmap(lambda v: -jax.jvp(grad_fn, (mu,), (v,))[1])(V)

        _HVP_CACHE[key] = (_neg_hvp, _neg_hvp_batch)
    return _HVP_CACHE[key]


def fit_dplr_factor(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    mu_np: np.ndarray,
    rng: np.random.Generator,
    rank: int = 16,
    m_lanczos: int | None = None,
    m_diag_probes: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Matrix-free Deflated Two-Stage Lanczos/HVP DPLR preconditioner at mu_np.

    Returns (diag_sqrt, diag_inv_sqrt, Q_final, c_fwd, c_inv, alphas, log_det_L, bulk_spread),
    where ``bulk_spread = max(mu_bulk) / min(mu_bulk)`` over uncaptured Pass-2 Ritz values
    gates DPLR vs. dense Cholesky fallback on continuous-spectrum targets.
    """
    d = len(mu_np)
    k_eff = min(rank, d)
    m_eff = min(m_lanczos if m_lanczos is not None else rank + 12, d)
    neg_hvp, neg_hvp_batch = _get_hvp_fns(log_prob_fn)
    mu_j = jnp.asarray(mu_np, dtype=jnp.float64)

    def mv1(v: np.ndarray) -> np.ndarray:
        out = np.asarray(neg_hvp(mu_j, jnp.asarray(v, dtype=jnp.float64)), dtype=np.float64)
        return np.where(np.isfinite(out), out, 0.0)

    # Pass 1: Lanczos on P to identify stiff delocalized spikes for variance-reduced diagonal
    ev1, U1 = _lanczos_tridiag_np(mv1, d, m_eff, rng)
    ev1_clean = np.where(np.isfinite(ev1), ev1, 1.0)
    ev1_pos = np.clip(ev1_clean, DEFAULT_HESS_MIN_EIG, DEFAULT_HESS_MAX_EIG)
    med1 = float(np.median(ev1_pos))
    ipr1 = np.sum(U1**4, axis=0)
    is_spike = (ev1_clean > 3.5 * med1) & (ipr1 < 0.25)
    spike_idx = np.where(is_spike)[0][-k_eff:]
    U_ext = U1[:, spike_idx]
    dlam_ext = ev1_clean[spike_idx]

    # Deflated Rademacher Diagonal Estimation (single batched vmap HVP call)
    Z = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(m_diag_probes, d))
    PZ = np.asarray(neg_hvp_batch(mu_j, jnp.asarray(Z, dtype=jnp.float64)), dtype=np.float64)
    PZ = np.where(np.isfinite(PZ), PZ, 0.0)
    if len(spike_idx) > 0:
        defl = ((Z @ U_ext) * dlam_ext[None, :]) @ U_ext.T
        d_res = np.mean(Z * (PZ - defl), axis=0)
    else:
        d_res = np.mean(Z * PZ, axis=0)
    d_res = np.where(np.isfinite(d_res), d_res, 1.0)
    d_diag = np.clip(d_res, DEFAULT_HESS_MIN_EIG, DEFAULT_HESS_MAX_EIG)
    diag_sqrt = np.sqrt(d_diag)
    diag_inv_sqrt = 1.0 / diag_sqrt

    # Pass 2: Lanczos on diagonally preconditioned A = D^{-1/2} P D^{-1/2}
    def mv2(v: np.ndarray) -> np.ndarray:
        return diag_inv_sqrt * mv1(diag_inv_sqrt * v)

    ev2, U2 = _lanczos_tridiag_np(mv2, d, m_eff, rng)
    mu_all = np.clip(np.where(np.isfinite(ev2), ev2, 1.0), DPLR_DEFAULT_MU_MIN, DPLR_DEFAULT_MU_MAX)
    order_log = np.argsort(np.abs(np.log(mu_all)))
    top_idx = order_log[-k_eff:]
    bulk_idx = order_log[:-k_eff]
    if len(bulk_idx) >= 2:
        mu_bulk = mu_all[bulk_idx]
        bulk_spread = float(np.max(mu_bulk) / max(float(np.min(mu_bulk)), 1e-12))
    else:
        bulk_spread = 1.0

    mu_eigs = mu_all[top_idx]
    Q_final, _ = np.linalg.qr(U2[:, top_idx], mode="reduced")

    c_fwd = (1.0 / np.sqrt(mu_eigs)) - 1.0
    c_inv = np.sqrt(mu_eigs) - 1.0
    alphas = mu_eigs - 1.0
    log_det_L = float(-0.5 * np.sum(np.log(d_diag)) - 0.5 * np.sum(np.log(mu_eigs)))
    return diag_sqrt, diag_inv_sqrt, Q_final, c_fwd, c_inv, alphas, log_det_L, bulk_spread


def dplr_fit_ray_sas_t(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    k_idx: int,
    u: jax.Array,
    mus: jax.Array,
    diag_sqrt: jax.Array,
    diag_inv_sqrt: jax.Array,
    Qs: jax.Array,
    c_fwd: jax.Array,
    alphas: jax.Array,
    log_det_Ls: jax.Array,
    pou_beta: float,
    t_df: float = 5.0,
    infl: float = 1.08,
    chart_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """5-step damped Halley 4th-order jax.jet SAS-Student-t ray builder in O(k d)."""
    d = u.shape[0]
    mu_k = mus[k_idx]
    ray_dir = dplr_apply_L(u, diag_inv_sqrt[k_idx], Qs[k_idx], c_fwd[k_idx])
    kappa_min = 0.25

    def _damped_halley_step(s_cur: jax.Array, max_step: float):
        s_clamped = jnp.clip(s_cur, -10.0, 10.0)
        th_cur = mu_k + jnp.exp(s_clamped) * ray_dir
        maha_cur = dplr_maha_sq_all_charts(th_cur, mus, diag_sqrt, Qs, alphas)
        logits_cur = -0.5 * maha_cur / pou_beta - log_det_Ls
        if chart_mask is not None:
            logits_cur = jnp.where(chart_mask > 0.5, logits_cur, -jnp.inf)
        pou_shift = jax.lax.stop_gradient(jnp.max(logits_cur))

        def h_ku(s: jax.Array) -> jax.Array:
            theta = mu_k + jnp.exp(s) * ray_dir
            lp = log_prob_fn(theta)
            l_rho = dplr_log_pou_weights(
                theta, mus, diag_sqrt, Qs, alphas, log_det_Ls, pou_beta,
                shift=pou_shift, chart_mask=chart_mask,
            )[k_idx]
            return lp + l_rho + d * s

        h0, (h1, h2, h3, h4) = _scalar_jet4(h_ku, s_clamped)
        denom = 2.0 * h2 * h2 - h1 * h3
        safe_denom = jnp.where(jnp.abs(denom) > 1e-8, denom, jnp.copysign(1e-8, denom))
        halley = -2.0 * h1 * h2 / safe_denom
        good_concave = (h2 < -kappa_min) & (denom > 0.0) & jnp.isfinite(halley)
        ascent = jnp.where(jnp.isfinite(h1), 0.25 * h1, 0.0)
        delta_s = jnp.clip(jnp.where(good_concave, halley, ascent), -max_step, max_step)
        return jnp.clip(s_clamped + delta_s, -10.0, 10.0), (h0, h1, h2, h3, h4)

    s0 = 0.5 * jnp.log(jnp.asarray(d, dtype=u.dtype))
    s1, _ = _damped_halley_step(s0, max_step=3.0)
    s2, _ = _damped_halley_step(s1, max_step=2.0)
    s3, _ = _damped_halley_step(s2, max_step=1.5)
    s4, _ = _damped_halley_step(s3, max_step=1.0)
    s_star, (_, h1, h2, h3, h4) = _damped_halley_step(s4, max_step=0.5)

    kappa2 = jnp.clip(jnp.where(jnp.isfinite(h2), -h2, 1.0), kappa_min, 1e6)
    gamma3 = jnp.where(jnp.isfinite(h3), h3 / (kappa2**1.5), 0.0)
    gamma4 = jnp.where(jnp.isfinite(h4), h4 / (kappa2**2.0), 0.0)

    delta = jnp.clip(1.0 - 0.12 * gamma4, 0.90, 1.40)
    eps = jnp.clip(gamma3 / 3.0, -0.90, 0.90)
    tau = infl * jnp.sqrt((1.0 + (delta**2) / t_df) / kappa2)
    s_loc = s_star - tau * jnp.sinh(eps / delta)
    return s_loc, tau, eps, delta


def dplr_sample_and_logq_ray(
    ray_key: jax.Array,
    raw_z: jax.Array,
    log_prob_fn: Callable[[jax.Array], jax.Array],
    k_idx: int,
    mus: jax.Array,
    diag_sqrt: jax.Array,
    diag_inv_sqrt: jax.Array,
    Qs: jax.Array,
    c_fwd: jax.Array,
    alphas: jax.Array,
    log_det_Ls: jax.Array,
    pou_beta: float,
    t_df: float,
    infl: float,
    n_radial_pairs: int = 2,
    chart_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample 1 isotropic ray u on S^{d-1}, fit DPLR 4th-order jet SAS-t, emit G exact draws."""
    d = mus.shape[1]
    k_g, k_chi = jax.random.split(ray_key, 2)

    max_abs_u = jnp.max(jnp.abs(raw_z))
    is_zero_u = max_abs_u == 0.0
    safe_scale_u = jnp.where(is_zero_u, 1.0, max_abs_u)
    u_scaled = raw_z / safe_scale_u
    u_norm = jnp.linalg.norm(u_scaled)
    safe_u_norm = jnp.where(is_zero_u, 1.0, u_norm)
    e0 = jnp.zeros_like(raw_z).at[0].set(1.0)
    u = jnp.where(is_zero_u, e0, u_scaled / safe_u_norm)
    log_q_ang = -log_sphere_area(d)

    s_loc, tau, eps, delta = dplr_fit_ray_sas_t(
        log_prob_fn, k_idx, u, mus, diag_sqrt, diag_inv_sqrt, Qs, c_fwd, alphas, log_det_Ls,
        pou_beta, t_df, infl, chart_mask=chart_mask,
    )

    g = jax.random.normal(k_g, (n_radial_pairs,), dtype=mus.dtype)
    chi2 = 2.0 * jax.random.gamma(k_chi, 0.5 * t_df, shape=(n_radial_pairs,), dtype=mus.dtype)
    xi_half = g / jnp.sqrt(chi2 / t_df)
    xi = jnp.concatenate([xi_half, -xi_half], axis=0)

    y = jnp.sinh((jnp.arcsinh(xi) + eps) / delta)
    s = s_loc + tau * y
    log_q_rad = (
        _student_t_logpdf(xi, t_df)
        + jnp.log(delta)
        - jnp.log(tau)
        + 0.5 * jnp.log1p(xi**2)
        - 0.5 * jnp.log1p(y**2)
    )

    ray_dir = dplr_apply_L(u, diag_inv_sqrt[k_idx], Qs[k_idx], c_fwd[k_idx])
    thetas = mus[k_idx][None, :] + jnp.exp(s)[:, None] * ray_dir[None, :]
    log_q_chart = log_q_rad + log_q_ang - log_det_Ls[k_idx] - d * s

    def _eval_pou_target(th: jax.Array) -> jax.Array:
        lp = log_prob_fn(th)
        l_rho = dplr_log_pou_weights(
            th, mus, diag_sqrt, Qs, alphas, log_det_Ls, pou_beta, chart_mask=chart_mask
        )[k_idx]
        return lp + l_rho

    log_p_pou = jax.vmap(_eval_pou_target)(thetas)
    return thetas, log_p_pou, log_q_chart


def dplr_eval_chart_log_q(
    theta: jax.Array,
    k_idx: int,
    log_prob_fn: Callable[[jax.Array], jax.Array],
    mus: jax.Array,
    diag_sqrt: jax.Array,
    diag_inv_sqrt: jax.Array,
    Qs: jax.Array,
    c_fwd: jax.Array,
    c_inv: jax.Array,
    alphas: jax.Array,
    log_det_Ls: jax.Array,
    pou_beta: float,
    t_df: float,
    infl: float,
    chart_mask: jax.Array | None = None,
) -> jax.Array:
    """Exact pointwise log q_k(theta) in O(k d) for Rao-Blackwellized MIS."""
    d = theta.shape[0]
    z = dplr_apply_L_inv(theta - mus[k_idx], diag_sqrt[k_idx], Qs[k_idx], c_inv[k_idx])
    max_abs = jnp.max(jnp.abs(z))
    is_zero = max_abs == 0.0
    safe_scale = jnp.where(is_zero, 1.0, max_abs)
    z_scaled = z / safe_scale
    r_scaled = jnp.linalg.norm(z_scaled)
    s = jnp.where(is_zero, -700.0, jnp.log(safe_scale) + jnp.log(r_scaled))
    e0 = jnp.zeros_like(z).at[0].set(1.0)
    u = jnp.where(is_zero, e0, z_scaled / r_scaled)

    s_loc, tau, eps, delta = dplr_fit_ray_sas_t(
        log_prob_fn, k_idx, u, mus, diag_sqrt, diag_inv_sqrt, Qs, c_fwd, alphas, log_det_Ls,
        pou_beta, t_df, infl, chart_mask=chart_mask,
    )
    y = (s - s_loc) / tau
    xi = jnp.sinh(delta * jnp.arcsinh(y) - eps)
    log_q_rad = (
        _student_t_logpdf(xi, t_df)
        + jnp.log(delta)
        - jnp.log(tau)
        + 0.5 * jnp.log1p(xi**2)
        - 0.5 * jnp.log1p(y**2)
    )
    log_q_ang = -log_sphere_area(d)
    log_q = log_q_rad + log_q_ang - log_det_Ls[k_idx] - d * s
    return jnp.where(is_zero, jnp.inf, log_q)


def _dplr_sym_maha(
    mu_a: np.ndarray,
    ds_a: np.ndarray,
    Q_a: np.ndarray,
    al_a: np.ndarray,
    mu_b: np.ndarray,
    ds_b: np.ndarray,
    Q_b: np.ndarray,
    al_b: np.ndarray,
) -> float:
    """Fast O(k d) symmetric Mahalanobis proxy: sqrt(0.5*(||L_a^{-1} d||^2 + ||L_b^{-1} d||^2))."""
    diff = mu_a - mu_b
    wa = ds_a * diff
    pa = Q_a.T @ wa
    d2_a = float(np.sum(wa * wa) + np.sum(al_a * (pa * pa)))
    wb = ds_b * diff
    pb = Q_b.T @ wb
    d2_b = float(np.sum(wb * wb) + np.sum(al_b * (pb * pb)))
    return float(np.sqrt(max(0.0, 0.5 * (d2_a + d2_b))))


def dplr_discover_charts(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    plan_key: jax.Array,
    rank: int = 16,
    m_lanczos: int | None = None,
    m_diag_probes: int = 64,
    n_starts: int = 12,
    max_charts: int = 12,
    merge_maha_thresh: float = 1.5,
) -> DPLRCharts:
    """Stage 0 (matrix-free): multi-start L-BFGS-B + Lanczos/HVP DPLR factors."""
    if m_lanczos is None:
        m_lanczos = min(dim, rank + 12)
    rng = np.random.default_rng(int(jax.random.randint(plan_key, (), 0, 2**31 - 1)))
    vag_fn, _, _ = _get_discover_fns(log_prob_fn)

    def neg_vag(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        val, g = vag_fn(jnp.asarray(x_np, dtype=jnp.float64))
        vf = float(val)
        gf = np.asarray(g, dtype=np.float64)
        if not np.isfinite(vf) or not np.all(np.isfinite(gf)):
            return 1e12, np.zeros_like(x_np)
        return -vf, -gf

    eff_starts = min(n_starts, 12) if dim > 30 else n_starts
    starts = [np.zeros(dim, dtype=np.float64)]
    n_med = (eff_starts - 1) // 3
    n_wide = eff_starts - 1 - n_med
    for _ in range(n_med):
        starts.append(rng.normal(0.0, 2.0, size=dim))
    for _ in range(n_wide):
        starts.append(rng.normal(0.0, 5.0, size=dim))

    endpoints: list[tuple[float, float, np.ndarray]] = []
    bounds = [(-15.0, 15.0)] * dim
    for x0 in starts:
        res = minimize(
            neg_vag,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 250, "ftol": 1e-11, "gtol": 1e-6},
        )
        x_opt = np.asarray(res.x, dtype=np.float64)
        if np.all(np.isfinite(x_opt)):
            v_opt, g_opt = vag_fn(jnp.asarray(x_opt, dtype=jnp.float64))
            lp_val = float(v_opt)
            g_inf = float(np.max(np.abs(np.asarray(g_opt, dtype=np.float64))))
            if np.isfinite(lp_val) and np.isfinite(g_inf):
                endpoints.append((lp_val, g_inf, x_opt))

    if not endpoints:
        z0 = np.zeros(dim, dtype=np.float64)
        endpoints.append((float(vag_fn(jnp.asarray(z0))[0]), 0.0, z0))

    stationary = [e for e in endpoints if e[1] <= 1e-2]
    pool = stationary if stationary else endpoints
    pool.sort(key=lambda t: t[0], reverse=True)
    max_lp = pool[0][0]
    cand_mus: list[np.ndarray] = []
    for lp_val, _, x_opt in pool:
        if lp_val < max_lp - 25.0:
            continue
        if all(np.linalg.norm(x_opt - m) > 1e-2 for m in cand_mus):
            cand_mus.append(x_opt)
        if len(cand_mus) >= 2 * max_charts:
            break

    kept_mus, kept_ds, kept_dis, kept_Q, kept_cf, kept_ci, kept_al, kept_ld = (
        [], [], [], [], [], [], [], []
    )
    max_spread = 1.0
    for m_np in cand_mus:
        ds_np, dis_np, Q_np, cf_np, ci_np, al_np, ld_val, spread = fit_dplr_factor(
            log_prob_fn, m_np, rng, rank=rank, m_lanczos=m_lanczos, m_diag_probes=m_diag_probes,
        )
        if all(
            _dplr_sym_maha(m_np, ds_np, Q_np, al_np, km, kds, kQ, kal) >= merge_maha_thresh
            for km, kds, kQ, kal in zip(kept_mus, kept_ds, kept_Q, kept_al)
        ):
            kept_mus.append(m_np)
            kept_ds.append(ds_np)
            kept_dis.append(dis_np)
            kept_Q.append(Q_np)
            kept_cf.append(cf_np)
            kept_ci.append(ci_np)
            kept_al.append(al_np)
            kept_ld.append(ld_val)
            max_spread = max(max_spread, spread)
            if len(kept_mus) >= max_charts:
                break

    return DPLRCharts(
        mus=jnp.asarray(np.stack(kept_mus, axis=0), dtype=jnp.float64),
        diag_sqrt=jnp.asarray(np.stack(kept_ds, axis=0), dtype=jnp.float64),
        diag_inv_sqrt=jnp.asarray(np.stack(kept_dis, axis=0), dtype=jnp.float64),
        Qs=jnp.asarray(np.stack(kept_Q, axis=0), dtype=jnp.float64),
        c_fwd=jnp.asarray(np.stack(kept_cf, axis=0), dtype=jnp.float64),
        c_inv=jnp.asarray(np.stack(kept_ci, axis=0), dtype=jnp.float64),
        alphas=jnp.asarray(np.stack(kept_al, axis=0), dtype=jnp.float64),
        log_det_Ls=jnp.asarray(np.array(kept_ld, dtype=np.float64), dtype=jnp.float64),
        max_bulk_spread=max_spread,
    )


def dplr_synchronize_cech_nerve(
    pilot_thetas: jax.Array,
    pilot_log_w: jax.Array,
    charts: DPLRCharts,
    pou_beta: float,
    ov_thresh: float = 3.5,
) -> tuple[jax.Array, float, int, int]:
    """O(M^2 k d) overlap-graph synchronization without d x d covariance matrices."""
    M, N0, d = pilot_thetas.shape
    log_z_unary = logsumexp(pilot_log_w, axis=1) - jnp.log(N0)
    norm_w = jax.nn.softmax(pilot_log_w, axis=1)
    ess = 1.0 / jnp.sum(norm_w**2, axis=1)
    var_unary = jnp.maximum(1.0 / jnp.maximum(ess, 1.5) - 1.0 / N0, 1e-4)

    if M == 1:
        return log_z_unary, float("nan"), 0, 0

    from scipy.special import logsumexp as sp_lse

    norm_w_np = np.asarray(norm_w, dtype=np.float64)
    log_z_np = np.asarray(log_z_unary, dtype=np.float64)
    var_u_np = np.asarray(var_unary, dtype=np.float64)
    mus_np = np.asarray(charts.mus, dtype=np.float64)
    ds_np = np.asarray(charts.diag_sqrt, dtype=np.float64)
    Qs_np = np.asarray(charts.Qs, dtype=np.float64)
    al_np = np.asarray(charts.alphas, dtype=np.float64)
    ld_np = np.asarray(charts.log_det_Ls, dtype=np.float64)
    pts_np = np.asarray(pilot_thetas, dtype=np.float64)

    log_rhos_np = np.empty((M, N0, M), dtype=np.float64)
    for src in range(M):
        diffs = pts_np[src, :, None, :] - mus_np[None, :, :]
        w = diffs * ds_np[None, :, :]
        proj = np.einsum("mdk,nmd->nmk", Qs_np, w)
        maha_sq = np.sum(w * w, axis=-1) + np.sum(al_np[None, :, :] * (proj * proj), axis=-1)
        logits = -0.5 * maha_sq / pou_beta - ld_np[None, :]
        log_rhos_np[src] = logits - sp_lse(logits, axis=-1, keepdims=True)

    D_u = np.diag(1.0 / var_u_np)
    L_graph = np.zeros((M, M), dtype=np.float64)
    rhs_edge = np.zeros((M,), dtype=np.float64)
    delta_mat = np.zeros((M, M), dtype=np.float64)
    var_mat = np.full((M, M), np.inf, dtype=np.float64)
    adj = np.zeros((M, M), dtype=bool)
    n_edges = 0

    for i in range(M):
        for j in range(i + 1, M):
            maha_ij = _dplr_sym_maha(
                mus_np[i], ds_np[i], Qs_np[i], al_np[i],
                mus_np[j], ds_np[j], Qs_np[j], al_np[j],
            )
            if maha_ij > ov_thresh:
                continue
            lr0 = float(log_z_np[j] - log_z_np[i])
            denom_i = np.logaddexp(log_rhos_np[i, :, j], lr0 + log_rhos_np[i, :, i])
            f_i = np.exp(log_rhos_np[i, :, j] - denom_i)
            denom_j = np.logaddexp(log_rhos_np[j, :, j], lr0 + log_rhos_np[j, :, i])
            g_j = np.exp(lr0 + log_rhos_np[j, :, i] - denom_j)
            I_ij = float(np.sum(norm_w_np[i] * f_i))
            I_ji = float(np.sum(norm_w_np[j] * g_j))
            if I_ij < 1e-8 or I_ji < 1e-8:
                continue
            delta_ij = float(lr0 + np.log(I_ij) - np.log(I_ji))
            v_i = float(np.sum((norm_w_np[i] ** 2) * ((f_i - I_ij) ** 2)) / (I_ij**2 + 1e-16))
            v_j = float(np.sum((norm_w_np[j] ** 2) * ((g_j - I_ji) ** 2)) / (I_ji**2 + 1e-16))
            v_ij = max(v_i + v_j, 1e-4)
            prec = 1.0 / v_ij
            L_graph[i, i] += prec
            L_graph[j, j] += prec
            L_graph[i, j] -= prec
            L_graph[j, i] -= prec
            rhs_edge[i] -= prec * delta_ij
            rhs_edge[j] += prec * delta_ij
            delta_mat[i, j] = delta_ij
            delta_mat[j, i] = -delta_ij
            var_mat[i, j] = v_ij
            var_mat[j, i] = v_ij
            adj[i, j] = True
            adj[j, i] = True
            n_edges += 1

    z_sync_np = np.linalg.solve(D_u + L_graph, (D_u @ log_z_np) + rhs_edge)
    max_hol = 0.0
    n_triangles = 0
    for i in range(M):
        for j in range(i + 1, M):
            if not adj[i, j]:
                continue
            for k in range(j + 1, M):
                if adj[j, k] and adj[k, i]:
                    n_triangles += 1
                    curl = abs(delta_mat[i, j] + delta_mat[j, k] + delta_mat[k, i])
                    se = float(np.sqrt(var_mat[i, j] + var_mat[j, k] + var_mat[k, i]))
                    hol = curl / max(se, 1e-6)
                    if hol > max_hol:
                        max_hol = hol
    hol_out = float(max_hol) if n_triangles > 0 else float("nan")
    return jnp.asarray(z_sync_np, dtype=jnp.float64), hol_out, n_edges, n_triangles


_DPLR_RAY_CACHE: dict[tuple[int, int], Callable] = {}
_DPLR_MIS_CACHE: dict[int, Callable] = {}


def _pad_dplr_charts(charts: DPLRCharts, pis: jax.Array | None = None, m_pad: int = _MAX_PAD_CHARTS):
    M, d, k = charts.Qs.shape
    pad = max(0, m_pad - M)
    mask = jnp.concatenate([jnp.ones((M,), dtype=jnp.float64), jnp.zeros((pad,), dtype=jnp.float64)])
    if pad == 0:
        return (
            charts.mus, charts.diag_sqrt, charts.diag_inv_sqrt, charts.Qs,
            charts.c_fwd, charts.c_inv, charts.alphas, charts.log_det_Ls, mask, pis,
        )
    z_md = jnp.zeros((pad, d), dtype=jnp.float64)
    o_md = jnp.ones((pad, d), dtype=jnp.float64)
    z_mdk = jnp.zeros((pad, d, k), dtype=jnp.float64)
    z_mk = jnp.zeros((pad, k), dtype=jnp.float64)
    z_m = jnp.zeros((pad,), dtype=jnp.float64)
    return (
        jnp.concatenate([charts.mus, z_md], axis=0),
        jnp.concatenate([charts.diag_sqrt, o_md], axis=0),
        jnp.concatenate([charts.diag_inv_sqrt, o_md], axis=0),
        jnp.concatenate([charts.Qs, z_mdk], axis=0),
        jnp.concatenate([charts.c_fwd, z_mk], axis=0),
        jnp.concatenate([charts.c_inv, z_mk], axis=0),
        jnp.concatenate([charts.alphas, z_mk], axis=0),
        jnp.concatenate([charts.log_det_Ls, z_m], axis=0),
        mask,
        jnp.concatenate([pis, z_m], axis=0) if pis is not None else None,
    )


def _get_dplr_batched_ray_sampler(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    n_radial_pairs: int,
) -> Callable:
    key = (id(log_prob_fn), int(n_radial_pairs))
    if key not in _DPLR_RAY_CACHE:
        @jax.jit
        def _batch(
            ray_keys, raw_zs, k_indices,
            mus, diag_sqrt, diag_inv_sqrt, Qs, c_fwd, alphas, log_det_Ls,
            chart_mask, pou_beta, t_df, infl,
        ):
            return jax.vmap(
                lambda rk, rz, ki: dplr_sample_and_logq_ray(
                    rk, rz, log_prob_fn, ki,
                    mus, diag_sqrt, diag_inv_sqrt, Qs, c_fwd, alphas, log_det_Ls,
                    pou_beta, t_df, infl, n_radial_pairs, chart_mask=chart_mask,
                )
            )(ray_keys, raw_zs, k_indices)

        _DPLR_RAY_CACHE[key] = _batch
    return _DPLR_RAY_CACHE[key]


def _get_dplr_mis_evaluator(log_prob_fn: Callable[[jax.Array], jax.Array]) -> Callable:
    key = id(log_prob_fn)
    if key not in _DPLR_MIS_CACHE:
        @jax.jit
        def _mis_batch(
            thetas_batch, k_gen_batch, lq_gen_batch, tilde_pis_p,
            mus_p, ds_p, dis_p, Qs_p, cf_p, ci_p, al_p, ldL_p,
            chart_mask, pou_beta, t_df, infl,
        ):
            m_pad = mus_p.shape[0]
            log_pis = jnp.log(jnp.maximum(tilde_pis_p, 1e-300))
            k_arr = jnp.arange(m_pad, dtype=jnp.int32)

            def _one(th, k_gen, lq_gen):
                lqs_inv = jax.vmap(
                    lambda j: dplr_eval_chart_log_q(
                        th, j, log_prob_fn, mus_p, ds_p, dis_p, Qs_p, cf_p, ci_p, al_p, ldL_p,
                        pou_beta, t_df, infl, chart_mask=chart_mask,
                    )
                )(k_arr)
                lqs = jnp.where(k_arr == k_gen, lq_gen, lqs_inv)
                terms = jnp.where(chart_mask > 0.5, log_pis + lqs, -jnp.inf)
                return log_prob_fn(th) - logsumexp(terms)

            return jax.vmap(_one)(thetas_batch, k_gen_batch, lq_gen_batch)

        _DPLR_MIS_CACHE[key] = _mis_batch
    return _DPLR_MIS_CACHE[key]


def dplr_plan_atlas(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    charts: DPLRCharts,
    plan_key: jax.Array,
    n_pilot_rays: int = 32,
    n_radial_pairs: int = 2,
    pou_beta: float = 2.0,
    t_df: float = 5.0,
    infl: float = 1.08,
    defensive_eps: float = 0.05,
    ov_thresh: float = 3.5,
) -> FrozenDPLRAtlas:
    """Phase 1 (plan_key only): pilot jet rays & O(M^2 k d) overlap-graph synchronization."""
    M, d = charts.mus.shape
    batch_fn = _get_dplr_batched_ray_sampler(log_prob_fn, n_radial_pairs)
    m_pad = max(_MAX_PAD_CHARTS, M)
    mus_p, ds_p, dis_p, Qs_p, cf_p, _, al_p, ldL_p, mask_p, _ = _pad_dplr_charts(charts, m_pad=m_pad)

    k_dir, k_rad = jax.random.split(plan_key, 2)
    all_raw_z = jax.random.normal(k_dir, (M * n_pilot_rays, d), dtype=jnp.float64)
    chart_keys = jax.random.split(k_rad, M)
    n0 = n_pilot_rays * 2 * n_radial_pairs
    th_list, lw_list = [], []
    for k_i in range(M):
        r_keys = jax.random.split(chart_keys[k_i], n_pilot_rays)
        rz_k = all_raw_z[k_i * n_pilot_rays : (k_i + 1) * n_pilot_rays]
        k_idx = jnp.full((n_pilot_rays,), k_i, dtype=jnp.int32)
        th_k, lp_k, lq_k = batch_fn(
            r_keys, rz_k, k_idx,
            mus_p, ds_p, dis_p, Qs_p, cf_p, al_p, ldL_p,
            mask_p, pou_beta, t_df, infl,
        )
        th_list.append(th_k.reshape(n0, d))
        lw_list.append((lp_k - lq_k).reshape(n0))

    p_thetas = jnp.stack(th_list, axis=0)
    p_lw = jnp.stack(lw_list, axis=0)
    z_sync, max_hol, n_edges, n_tri = dplr_synchronize_cech_nerve(
        p_thetas, p_lw, charts, pou_beta, ov_thresh=ov_thresh
    )
    pis = (1.0 - defensive_eps) * jax.nn.softmax(z_sync) + defensive_eps / M
    return FrozenDPLRAtlas(
        charts=charts,
        pis=pis,
        pou_beta=pou_beta,
        t_df=t_df,
        infl=infl,
        nerve_holonomy=max_hol,
        n_nerve_edges=n_edges,
        n_nerve_triangles=n_tri,
    )


def dplr_execute_frozen_atlas(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    atlas: FrozenDPLRAtlas,
    exec_key: jax.Array,
    total_rays: int = 256,
    n_radial_pairs: int = 2,
    use_balance_heuristic: bool = False,
) -> tuple[jax.Array, jax.Array, float, dict[str, float]]:
    """Phase 2 (exec_key only): strictly frozen Tier 2 exact IS execution in O(N k d)."""
    M, d = atlas.charts.mus.shape
    counts = _allocate_exact_ray_counts(atlas.pis, total_rays)
    total_actual_rays = sum(counts)
    tilde_pis = jnp.asarray([c / total_actual_rays for c in counts], dtype=jnp.float64)
    k_indices = jnp.asarray(
        np.concatenate([np.full(c, k, dtype=np.int32) for k, c in enumerate(counts)]),
        dtype=jnp.int32,
    )

    k_dir, k_rad = jax.random.split(exec_key, 2)
    raw_zs = jax.random.normal(k_dir, (total_actual_rays, d), dtype=jnp.float64)
    ray_keys = jax.random.split(k_rad, total_actual_rays)

    m_pad = max(_MAX_PAD_CHARTS, M)
    mus_p, ds_p, dis_p, Qs_p, cf_p, ci_p, al_p, ldL_p, mask_p, pis_p = _pad_dplr_charts(
        atlas.charts, pis=tilde_pis, m_pad=m_pad
    )

    batch_fn = _get_dplr_batched_ray_sampler(log_prob_fn, n_radial_pairs)
    thetas_all, lp_pou_all, lq_all = batch_fn(
        ray_keys, raw_zs, k_indices,
        mus_p, ds_p, dis_p, Qs_p, cf_p, al_p, ldL_p,
        mask_p, atlas.pou_beta, atlas.t_df, atlas.infl,
    )

    draws = thetas_all.reshape(-1, d)
    log_tilde_pis = jnp.log(tilde_pis)[k_indices][:, None]
    log_w_raw = (lp_pou_all - lq_all - log_tilde_pis).reshape(-1)

    if use_balance_heuristic and M > 1:
        g_per_ray = 2 * n_radial_pairs
        k_gen_draws = jnp.repeat(k_indices, g_per_ray)
        lq_gen_draws = lq_all.reshape(-1)
        mis_fn = _get_dplr_mis_evaluator(log_prob_fn)
        log_w_raw = mis_fn(
            draws, k_gen_draws, lq_gen_draws, pis_p,
            mus_p, ds_p, dis_p, Qs_p, cf_p, ci_p, al_p, ldL_p,
            mask_p, atlas.pou_beta, atlas.t_df, atlas.infl,
        )

    n_draws = draws.shape[0]
    n_nonfinite_weights = int(jnp.sum(~jnp.isfinite(log_w_raw)))
    log_z_hat = float(logsumexp(log_w_raw) - jnp.log(n_draws))
    log_w_norm = log_w_raw - logsumexp(log_w_raw)
    ess = float(1.0 / jnp.sum(jnp.exp(2.0 * log_w_norm)))
    return draws, log_w_norm, log_z_hat, {
        "ess": ess,
        "ess_ratio": ess / n_draws,
        "n_charts": float(M),
        "n_draws": float(n_draws),
        "n_nonfinite_weights": float(n_nonfinite_weights),
        "nerve_holonomy": atlas.nerve_holonomy,
        "max_bulk_spread": float(atlas.charts.max_bulk_spread),
    }


def run_auto_atlas(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    plan_key: jax.Array,
    exec_key: jax.Array,
    precond: str = "auto",
    dplr_dim_threshold: int = 150,
    spectral_spread_gate: float = DPLR_SPECTRAL_SPREAD_GATE,
    dplr_rank: int = 16,
    dplr_m_diag_probes: int = 64,
    n_pilot_rays: int = 32,
    total_rays: int = 256,
    n_radial_pairs: int = 2,
    use_balance_heuristic: bool = False,
) -> tuple[jax.Array, jax.Array, float, dict[str, float]]:
    """Unified auto-dispatched two-phase Jet-Sheaf Atlas (dense for d <= 150, spectral-gated DPLR for d > 150)."""
    k_disc, k_plan = jax.random.split(plan_key, 2)
    use_dplr = (precond == "dplr") or (precond == "auto" and dim > dplr_dim_threshold)

    if use_dplr:
        charts = dplr_discover_charts(
            log_prob_fn, dim, k_disc, rank=dplr_rank, m_diag_probes=dplr_m_diag_probes,
        )
        if precond == "auto" and charts.max_bulk_spread > spectral_spread_gate:
            # Dense continuous-spectrum regime: fall back to exact dense Cholesky at the same modes
            _, _, hess_fn = _get_discover_fns(log_prob_fn)
            mus_np = np.asarray(charts.mus, dtype=np.float64)
            Ls_np = np.stack([_laplace_cholesky(hess_fn, m) for m in mus_np], axis=0)
            atlas_dense = plan_atlas(
                log_prob_fn, charts.mus, jnp.asarray(Ls_np, dtype=jnp.float64), k_plan,
                n_pilot_rays=n_pilot_rays, n_radial_pairs=n_radial_pairs,
                use_acg=False, holonomy_split=False, ridge_spawn=False, use_rqmc=False,
                enable_curved=False,
            )
            draws, lw, lz, diag = execute_frozen_atlas(
                log_prob_fn, atlas_dense, exec_key,
                total_rays=total_rays, n_radial_pairs=n_radial_pairs,
                use_balance_heuristic=use_balance_heuristic, use_rqmc=False,
            )
            diag["backend"] = 0.0  # dense fallback
            diag["max_bulk_spread"] = float(charts.max_bulk_spread)
            return draws, lw, lz, diag

        atlas_dplr = dplr_plan_atlas(
            log_prob_fn, charts, k_plan,
            n_pilot_rays=n_pilot_rays, n_radial_pairs=n_radial_pairs,
        )
        draws, lw, lz, diag = dplr_execute_frozen_atlas(
            log_prob_fn, atlas_dplr, exec_key,
            total_rays=total_rays, n_radial_pairs=n_radial_pairs,
            use_balance_heuristic=use_balance_heuristic,
        )
        diag["backend"] = 1.0  # DPLR
        return draws, lw, lz, diag

    mus, Ls = discover_charts(log_prob_fn, dim, k_disc)
    atlas = plan_atlas(
        log_prob_fn, mus, Ls, k_plan,
        n_pilot_rays=n_pilot_rays, n_radial_pairs=n_radial_pairs,
    )
    draws, lw, lz, diag = execute_frozen_atlas(
        log_prob_fn, atlas, exec_key,
        total_rays=total_rays, n_radial_pairs=n_radial_pairs,
        use_balance_heuristic=use_balance_heuristic,
    )
    diag["backend"] = 0.0
    return draws, lw, lz, diag


def run_dplr_gaussian_balance_mis(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    charts: DPLRCharts,
    exec_key: jax.Array,
    n_draws: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """O(N M k d) equal-allocation Gaussian mixture balance heuristic on DPLR charts."""
    M, d = charts.mus.shape
    log_2pi = math.log(2.0 * math.pi)
    _, k_z = jax.random.split(exec_key)
    base = n_draws // M
    rem = n_draws - base * M
    counts = [base + (1 if k < rem else 0) for k in range(M)]
    pis = jnp.asarray([c / n_draws for c in counts], dtype=jnp.float64)
    log_pis = jnp.log(pis)
    k_idx = jnp.asarray(
        np.concatenate([np.full(c, k, dtype=np.int32) for k, c in enumerate(counts)]),
        dtype=jnp.int32,
    )
    z = jax.random.normal(k_z, (n_draws, d), dtype=jnp.float64)
    draws = jax.vmap(
        lambda ki, zi: charts.mus[ki] + dplr_apply_L(
            zi, charts.diag_inv_sqrt[ki], charts.Qs[ki], charts.c_fwd[ki]
        )
    )(k_idx, z)

    maha_sq = jax.vmap(
        lambda th: dplr_maha_sq_all_charts(th, charts.mus, charts.diag_sqrt, charts.Qs, charts.alphas)
    )(draws)
    log_q_all = -0.5 * maha_sq - charts.log_det_Ls[None, :] - 0.5 * d * log_2pi
    log_q_mix = logsumexp(log_pis[None, :] + log_q_all, axis=-1)

    lp = jax.vmap(log_prob_fn)(draws)
    log_w_raw = lp - log_q_mix
    log_z_hat = logsumexp(log_w_raw) - jnp.log(n_draws)
    log_w_norm = log_w_raw - logsumexp(log_w_raw)
    jax.block_until_ready((draws, log_w_norm, log_z_hat))
    return np.asarray(draws, dtype=np.float64), np.asarray(log_w_norm, dtype=np.float64), float(log_z_hat)


def run_dplr_student_t_balance_mis(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    charts: DPLRCharts,
    exec_key: jax.Array,
    n_draws: int,
    df: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """O(N M k d) equal-allocation Student-t (df=5) mixture balance heuristic on DPLR charts."""
    M, d = charts.mus.shape
    c_t = gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * jnp.log(df * jnp.pi)
    k_g, k_chi = jax.random.split(exec_key)
    base = n_draws // M
    rem = n_draws - base * M
    counts = [base + (1 if k < rem else 0) for k in range(M)]
    pis = jnp.asarray([c / n_draws for c in counts], dtype=jnp.float64)
    log_pis = jnp.log(pis)
    k_idx = jnp.asarray(
        np.concatenate([np.full(c, k, dtype=np.int32) for k, c in enumerate(counts)]),
        dtype=jnp.int32,
    )
    g = jax.random.normal(k_g, (n_draws, d), dtype=jnp.float64)
    chi2 = 2.0 * jax.random.gamma(k_chi, 0.5 * df, shape=(n_draws, 1), dtype=jnp.float64)
    z_t = g / jnp.sqrt(chi2 / df)
    draws = jax.vmap(
        lambda ki, zi: charts.mus[ki] + dplr_apply_L(
            zi, charts.diag_inv_sqrt[ki], charts.Qs[ki], charts.c_fwd[ki]
        )
    )(k_idx, z_t)

    maha_sq = jax.vmap(
        lambda th: dplr_maha_sq_all_charts(th, charts.mus, charts.diag_sqrt, charts.Qs, charts.alphas)
    )(draws)
    log_q_all = c_t - charts.log_det_Ls[None, :] - 0.5 * (df + d) * jnp.log1p(maha_sq / df)
    log_q_mix = logsumexp(log_pis[None, :] + log_q_all, axis=-1)

    lp = jax.vmap(log_prob_fn)(draws)
    log_w_raw = lp - log_q_mix
    log_z_hat = logsumexp(log_w_raw) - jnp.log(n_draws)
    log_w_norm = log_w_raw - logsumexp(log_w_raw)
    jax.block_until_ready((draws, log_w_norm, log_z_hat))
    return np.asarray(draws, dtype=np.float64), np.asarray(log_w_norm, dtype=np.float64), float(log_z_hat)
