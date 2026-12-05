"""Jet-Sheaf Atlas: Radial Taylor-Mode Collapse on Sheaf-Glued Local Atlases.

Combines 4th-order jax.experimental.jet radial-ray collapse in log-radius
coordinates with Cech-nerve sheaf-glued local atlases, smooth Partition of
Unity, holonomy-driven chart splitting, and frozen Angular Central Gaussian
(ACG) directional tilting.

Strict two-phase execution:
  Phase 0/1 (plan_key): discover_charts -> plan_atlas -> FrozenAtlas
  Phase 2   (exec_key): execute_frozen_atlas -> exact Tier 2 IS draws & log Z
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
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
    nerve_holonomy: float     # max triple-overlap cohomology diagnostic
    n_nerve_edges: int        # number of edges in the Cech 1-skeleton
    n_nerve_triangles: int    # number of triangles (2-simplices) in the Cech nerve
    n_holonomy_splits: int = 0 # bridge charts inserted by holonomy-driven splitting
    n_ridge_spawns: int = 0    # tangent charts spawned by pilot-residual ridge-chain spawning
    n_acg_tilted: int = 0      # charts with non-identity frozen ACG shape factor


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
    except (jax.errors.UnexpectedTracerError, NotImplementedError, AttributeError):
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

    # Call 1: jump from whitened Gaussian thin-shell anchor s0 = 0.5 * log(d)
    s0 = 0.5 * jnp.log(jnp.asarray(d, dtype=u.dtype))
    s1, _ = _damped_halley_step(s0, max_step=1.5)

    # Call 2: exact 4th-order jet at updated shell peak + clipped Halley polish
    s_star, (_, h1, h2, h3, h4) = _damped_halley_step(s1, max_step=0.5)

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
    if lw.size < 20 or not np.all(np.isfinite(lw)):
        return float("inf")
    lw_c = lw - np.max(lw)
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

    endpoints: list[tuple[float, np.ndarray]] = []
    bounds = [(-15.0, 15.0)] * dim
    for x0 in starts:
        res = minimize(
            neg_vag,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 100, "ftol": 1e-11, "gtol": 1e-6},
        )
        x_opt = np.asarray(res.x, dtype=np.float64)
        if np.all(np.isfinite(x_opt)):
            lp_val = float(log_prob_fn(jnp.asarray(x_opt, dtype=jnp.float64)))
            if np.isfinite(lp_val):
                endpoints.append((lp_val, x_opt))

    if not endpoints:
        endpoints.append((float(log_prob_fn(jnp.zeros(dim, dtype=jnp.float64))), np.zeros(dim, dtype=jnp.float64)))

    # Sort descending by log_prob, fast near-exact dedup, then Mahalanobis scout merging
    endpoints.sort(key=lambda t: t[0], reverse=True)
    max_lp = endpoints[0][0]
    cand_mus: list[np.ndarray] = []
    for lp_val, x_opt in endpoints:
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
) -> FrozenAtlas:
    """Phase 1 (uses plan_key ONLY): pilot jet rays, ridge-chain spawning, holonomy splitting, ACG tilting & Cech sync."""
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

    k_init, k_ridge, k_splits, k_acg = jax.random.split(plan_key, 4)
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

    return FrozenAtlas(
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
        "n_center_hits": float(n_center_hits),
        "n_generating_center_hits": float(n_gen_center_hits),
        "n_cross_chart_center_hits": float(n_cross_center_hits),
        "n_nonfinite_draws": float(n_nonfinite_draws),
        "n_nonfinite_weights": float(n_nonfinite_weights),
        "n_draws": float(n_draws),
    }
