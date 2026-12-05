"""Jet-Sheaf Atlas: Radial Taylor-Mode Collapse on Sheaf-Glued Local Atlases.

Fuses Harlequin #77 (4th-order jax.experimental.jet radial-ray collapse in
log-radius coordinates) with Harlequin #79 (Cech-nerve sheaf-glued local
atlases with smooth Partition of Unity and triple-overlap holonomy).

Strict two-phase execution:
  Phase 0/1 (plan_key): discover_charts -> plan_atlas -> FrozenAtlas
  Phase 2   (exec_key): execute_frozen_atlas -> exact Tier 2 IS draws & log Z
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.jet import jet
from jax.scipy.special import gammaln, logsumexp
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)


# =============================================================================
# 1. Atlas Data Structure & Smooth Partition of Unity
# =============================================================================


@dataclass(frozen=True)
class FrozenAtlas:
    """Immutable atlas frozen at the end of Phase 1 (plan_key)."""

    mus: jax.Array          # (M, d) chart origins
    Ls: jax.Array           # (M, d, d) lower-triangular Cholesky factors
    L_invs: jax.Array       # (M, d, d) precomputed L_k^{-1}
    log_det_Ls: jax.Array   # (M,) log |det L_k|
    pis: jax.Array          # (M,) frozen synchronized chart allocation weights
    pou_beta: float         # overlap temperature parameter
    t_df: float             # radial Student-t degrees of freedom
    infl: float             # radial scale inflation safety factor
    nerve_holonomy: float   # max triple-overlap cohomology diagnostic
    n_nerve_edges: int      # number of edges in the Cech 1-skeleton
    n_nerve_triangles: int  # number of triangles (2-simplices) in the Cech nerve


def log_sphere_area(d: int) -> jax.Array:
    """Log surface area of the unit sphere S^{d-1} in R^d."""
    return jnp.log(2.0) + 0.5 * d * jnp.log(jnp.pi) - gammaln(0.5 * d)


def log_pou_weights(
    theta: jax.Array,
    mus: jax.Array,
    L_invs: jax.Array,
    log_det_Ls: jax.Array,
    beta: float,
    shift: jax.Array | None = None,
) -> jax.Array:
    """Compute log rho_k(theta) for all charts k=1..M simultaneously. Shape: (M,).

    When ``shift`` is supplied (a constant primal scalar), uses shift-stabilized
    ``shift + log(sum(exp(logits - shift)))`` which traces cleanly through
    ``jax.experimental.jet`` to arbitrary Taylor order.
    """
    diffs = theta[None, :] - mus                        # (M, d)
    whitened = jnp.einsum("mij,mj->mi", L_invs, diffs)  # (M, d)
    maha_sq = jnp.sum(whitened**2, axis=-1)             # (M,)
    logits = -0.5 * maha_sq / beta - log_det_Ls
    if shift is None:
        return logits - logsumexp(logits)
    lse = shift + jnp.log(jnp.sum(jnp.exp(logits - shift)))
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
    except (jax.errors.UnexpectedTracerError, NotImplementedError):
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
        pou_shift = jax.lax.stop_gradient(jnp.max(logits_cur))

        def h_ku(s: jax.Array) -> jax.Array:
            theta = mu_k + jnp.exp(s) * ray_dir
            lp = log_prob_fn(theta)
            l_rho = log_pou_weights(theta, mus, L_invs, log_det_Ls, pou_beta, shift=pou_shift)[k_idx]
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


def sample_and_logq_ray(
    ray_key: jax.Array,
    log_prob_fn: Callable[[jax.Array], jax.Array],
    k_idx: int,
    mus: jax.Array,
    Ls: jax.Array,
    L_invs: jax.Array,
    log_det_Ls: jax.Array,
    pou_beta: float,
    t_df: float,
    infl: float,
    n_radial_pairs: int = 2,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Draw 1 uniform ray u on S^{d-1}, run 2 jax.jet calls, and emit G=2*n_radial_pairs draws."""
    d = mus.shape[1]
    k_u, k_g, k_chi = jax.random.split(ray_key, 3)

    raw_u = jax.random.normal(k_u, (d,), dtype=mus.dtype)
    u = raw_u / jnp.linalg.norm(raw_u)

    s_loc, tau, eps, delta = fit_ray_sas_t(
        log_prob_fn, k_idx, u, mus, Ls, L_invs, log_det_Ls, pou_beta, t_df, infl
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
    log_q_chart = log_q_rad - log_sphere_area(d) - log_det_Ls[k_idx] - d * s

    def _eval_pou_target(th: jax.Array) -> jax.Array:
        lp = log_prob_fn(th)
        l_rho = log_pou_weights(th, mus, L_invs, log_det_Ls, pou_beta)[k_idx]
        return lp + l_rho

    log_p_pou = jax.vmap(_eval_pou_target)(thetas)
    return thetas, log_p_pou, log_q_chart


def eval_chart_log_q(
    theta: jax.Array,
    k_idx: int,
    log_prob_fn: Callable[[jax.Array], jax.Array],
    atlas: FrozenAtlas,
) -> jax.Array:
    """Exact pointwise log q_k(theta) at arbitrary theta (used for Rao-Blackwell MIS)."""
    d = theta.shape[0]
    z = atlas.L_invs[k_idx] @ (theta - atlas.mus[k_idx])
    r = jnp.maximum(jnp.linalg.norm(z), 1e-12)
    s = jnp.log(r)
    u = z / r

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
    return log_q_rad - log_sphere_area(d) - atlas.log_det_Ls[k_idx] - d * s


# =============================================================================
# 3. Phase 1 (#79): Cech-Nerve Overlap Synchronization & Holonomy Diagnostic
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
) -> tuple[jax.Array, float, int, int]:
    """Synchronize chart log-masses via Sheaf Laplacian and compute triple holonomy.

    Returns (z_sync[M], max_triple_holonomy, n_edges, n_triangles).
    """
    M, N0, d = pilot_thetas.shape
    sigmas = jnp.einsum("mij,mkj->mik", Ls, Ls)

    # 1. Unary log-mass & delta-method variance per chart
    log_z_unary = logsumexp(pilot_log_w, axis=1) - jnp.log(N0)  # (M,)
    norm_w = jax.nn.softmax(pilot_log_w, axis=1)                # (M, N0)
    ess = 1.0 / jnp.sum(norm_w**2, axis=1)
    var_unary = jnp.maximum(1.0 / jnp.maximum(ess, 1.5) - 1.0 / N0, 1e-4)

    if M == 1:
        return log_z_unary, 0.0, 0, 0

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
    adj = np.zeros((M, M), dtype=bool)
    n_edges = 0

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

    # 3. Solve strictly PD Sheaf Laplacian synchronization system
    z_sync_np = np.linalg.solve(D_u + L_graph, (D_u @ log_z_np) + rhs_edge)

    # 4. Triple-overlap holonomy diagnostic around all Cech triangles (i < j < k)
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
                    max_hol = max(max_hol, curl / max(se, 1e-6))

    return jnp.asarray(z_sync_np, dtype=jnp.float64), max_hol, n_edges, n_triangles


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


def _laplace_cholesky(hess_fn, mu: np.ndarray, min_eig: float = 1e-3, max_eig: float = 1e4) -> np.ndarray:
    """Compute regularized inverse-neg-Hessian Cholesky factor at mu."""
    H = np.asarray(hess_fn(jnp.asarray(mu, dtype=jnp.float64)), dtype=np.float64)
    H = 0.5 * (H + H.T)
    if not np.all(np.isfinite(H)):
        return np.eye(len(mu), dtype=np.float64)
    vals, vecs = np.linalg.eigh(-H)
    vals = np.clip(vals, min_eig, max_eig)
    cov = (vecs * (1.0 / vals)) @ vecs.T
    return _safe_cholesky_np(cov, reg=1e-6)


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


def discover_charts(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    plan_key: jax.Array,
    n_starts: int = 32,
    max_charts: int = 12,
    ridge_charts: int = 6,
) -> tuple[jax.Array, jax.Array]:
    """Stage 0 (uses plan_key ONLY): discover local charts {(mu_k, L_k)}.

    1. Runs multi-start L-BFGS-B from diverse initializations to discover modes.
    2. Deduplicates modes and computes exact local Laplace Cholesky factors.
    3. If only 1 mode is found and a quick defensive pilot reveals low Gaussian
       Laplace ESS (e.g., curved ridge or funnel), seeds overlapping local
       tangent charts via importance-weighted k-means++ so the Cech nerve
       covers the curved manifold.
    """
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
    starts = [np.zeros(dim, dtype=np.float64)]
    n_med = (n_starts - 1) // 3
    n_wide = n_starts - 1 - n_med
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

    # Sort descending by log_prob and cluster nearby endpoints
    endpoints.sort(key=lambda t: t[0], reverse=True)
    max_lp = endpoints[0][0]
    mode_mus: list[np.ndarray] = []
    for lp_val, x_opt in endpoints:
        if lp_val < max_lp - 25.0:
            continue
        if all(np.linalg.norm(x_opt - m) > 0.75 for m in mode_mus):
            mode_mus.append(x_opt)
        if len(mode_mus) >= max_charts:
            break

    mode_Ls = [_laplace_cholesky(hess_fn, m) for m in mode_mus]

    # Check whether a single discovered mode hides a curved ridge / funnel
    if len(mode_mus) == 1 and dim <= 30 and ridge_charts > 1:
        mu0 = mode_mus[0]
        L0 = mode_Ls[0]
        n_probe = 512
        df_p = 4.0
        g_p = rng.standard_normal((n_probe, dim))
        chi_p = rng.chisquare(df_p, size=(n_probe, 1))
        z_t = g_p / np.sqrt(chi_p / df_p)
        L_wide = 1.6 * L0
        x_p = mu0[None, :] + z_t @ L_wide.T
        lp_p = np.asarray(lp_batch(jnp.asarray(x_p, dtype=jnp.float64)), dtype=np.float64)
        # Student-t log density
        maha = np.sum(z_t**2, axis=1)
        logdet = float(np.sum(np.log(np.diag(L_wide))))
        from scipy.special import gammaln as sp_gammaln
        from scipy.special import logsumexp as sp_lse

        c_t = (
            sp_gammaln(0.5 * (df_p + dim))
            - sp_gammaln(0.5 * df_p)
            - 0.5 * dim * np.log(df_p * np.pi)
            - logdet
        )
        lq_p = c_t - 0.5 * (df_p + dim) * np.log1p(maha / df_p)
        lw_p = lp_p - lq_p
        finite = np.isfinite(lw_p)
        if np.sum(finite) >= 32:
            lw_f = lw_p[finite]
            x_f = x_p[finite]
            w_f = np.exp(lw_f - sp_lse(lw_f))
            ess_ratio = float(1.0 / (len(w_f) * np.sum(w_f**2)))
            # Also check skewness/asymmetry of weighted cloud vs mode
            w_mean = w_f @ x_f
            shift_norm = float(np.linalg.norm(np.linalg.solve(L0, w_mean - mu0)))
            if ess_ratio < 0.15 or shift_norm > 1.2:
                # Seed overlapping tangent charts via weighted k-means++
                k_c = min(ridge_charts, max_charts)
                centered = x_f - w_mean[None, :]
                glob_cov = (centered * w_f[:, None]).T @ centered + 1e-3 * np.eye(dim)
                glob_inv = np.linalg.inv(glob_cov)

                anchors = np.empty((k_c, dim), dtype=np.float64)
                anchors[0] = mu0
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
                mode_mus, mode_Ls = new_mus, new_Ls

    return (
        jnp.asarray(np.stack(mode_mus, axis=0), dtype=jnp.float64),
        jnp.asarray(np.stack(mode_Ls, axis=0), dtype=jnp.float64),
    )


# =============================================================================
# 5. Two-Phase Engine: plan_atlas (plan_key) -> execute_frozen_atlas (exec_key)
# =============================================================================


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
) -> FrozenAtlas:
    """Phase 1 (uses plan_key ONLY): pilot jet rays + Cech-Nerve synchronization."""
    M, d = chart_mus.shape
    L_invs = jax.vmap(jnp.linalg.inv)(chart_Ls)
    log_det_Ls = jnp.sum(jnp.log(jnp.diagonal(chart_Ls, axis1=-2, axis2=-1)), axis=-1)

    batch_fn = _get_batched_ray_sampler(log_prob_fn, n_radial_pairs)
    total_pilot_rays = M * n_pilot_rays
    ray_keys = jax.random.split(plan_key, total_pilot_rays)
    k_indices = jnp.repeat(jnp.arange(M, dtype=jnp.int32), n_pilot_rays)

    thetas_all, lp_pou_all, lq_all = batch_fn(
        ray_keys, k_indices, chart_mus, chart_Ls, L_invs, log_det_Ls, pou_beta, t_df, infl
    )
    n0 = n_pilot_rays * 2 * n_radial_pairs
    pilot_thetas = thetas_all.reshape(M, n0, d)
    pilot_lw = (lp_pou_all - lq_all).reshape(M, n0)

    z_sync, max_hol, n_edges, n_tri = synchronize_cech_nerve(
        pilot_thetas, pilot_lw, chart_mus, chart_Ls, L_invs, log_det_Ls, pou_beta, ov_thresh=ov_thresh
    )
    pis = (1.0 - defensive_eps) * jax.nn.softmax(z_sync) + defensive_eps / M

    return FrozenAtlas(
        mus=chart_mus,
        Ls=chart_Ls,
        L_invs=L_invs,
        log_det_Ls=log_det_Ls,
        pis=pis,
        pou_beta=pou_beta,
        t_df=t_df,
        infl=infl,
        nerve_holonomy=max_hol,
        n_nerve_edges=n_edges,
        n_nerve_triangles=n_tri,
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
        def _batch(ray_keys, k_indices, mus, Ls, L_invs, log_det_Ls, pou_beta, t_df, infl):
            return jax.vmap(
                lambda rk, ki: sample_and_logq_ray(
                    rk, log_prob_fn, ki, mus, Ls, L_invs, log_det_Ls, pou_beta, t_df, infl, n_radial_pairs
                )
            )(ray_keys, k_indices)

        _RAY_SAMPLER_CACHE[key] = _batch
    return _RAY_SAMPLER_CACHE[key]


def _get_mis_evaluator(log_prob_fn: Callable[[jax.Array], jax.Array]) -> Callable:
    key = id(log_prob_fn)
    if key not in _MIS_EVAL_CACHE:
        @jax.jit
        def _mis_log_w_batch(thetas_batch, tilde_pis, mus, Ls, L_invs, log_det_Ls, pou_beta, t_df, infl):
            M = mus.shape[0]
            atlas_proxy = FrozenAtlas(
                mus=mus, Ls=Ls, L_invs=L_invs, log_det_Ls=log_det_Ls,
                pis=tilde_pis, pou_beta=pou_beta, t_df=t_df, infl=infl,
                nerve_holonomy=0.0, n_nerve_edges=0, n_nerve_triangles=0,
            )
            log_pis = jnp.log(tilde_pis)
            k_arr = jnp.arange(M, dtype=jnp.int32)

            def _one(th: jax.Array) -> jax.Array:
                lqs = jax.vmap(lambda j: eval_chart_log_q(th, j, log_prob_fn, atlas_proxy))(k_arr)
                log_q_mix = logsumexp(log_pis + lqs)
                return log_prob_fn(th) - log_q_mix

            return jax.vmap(_one)(thetas_batch)

        _MIS_EVAL_CACHE[key] = _mis_log_w_batch
    return _MIS_EVAL_CACHE[key]


def execute_frozen_atlas(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    atlas: FrozenAtlas,
    exec_key: jax.Array,
    total_rays: int = 512,
    n_radial_pairs: int = 2,
    use_balance_heuristic: bool = False,
) -> tuple[jax.Array, jax.Array, float, dict[str, float]]:
    """Phase 2 (uses exec_key ONLY): strictly frozen Tier 2 exact IS execution.

    Returns (draws[N, d], normalized_log_w[N], log_Z_hat, diagnostics).
    """
    M, d = atlas.mus.shape

    # Stratified ray allocation (strictly >= 1 ray per chart, exact unbiasedness)
    raw_counts = jnp.maximum(1, jnp.round(atlas.pis * total_rays).astype(jnp.int32))
    counts = [int(c) for c in raw_counts]
    total_actual_rays = sum(counts)
    tilde_pis = jnp.asarray([c / total_actual_rays for c in counts], dtype=jnp.float64)

    k_list = np.concatenate([np.full(c, k, dtype=np.int32) for k, c in enumerate(counts)])
    k_indices = jnp.asarray(k_list, dtype=jnp.int32)
    ray_keys = jax.random.split(exec_key, total_actual_rays)

    batch_fn = _get_batched_ray_sampler(log_prob_fn, n_radial_pairs)
    thetas_all, lp_pou_all, lq_all = batch_fn(
        ray_keys,
        k_indices,
        atlas.mus,
        atlas.Ls,
        atlas.L_invs,
        atlas.log_det_Ls,
        atlas.pou_beta,
        atlas.t_df,
        atlas.infl,
    )

    draws = thetas_all.reshape(-1, d)  # (N, d)
    log_tilde_pis = jnp.log(tilde_pis)[k_indices][:, None]
    # Extended-space exact weight: log(rho_k * p / (tilde_pi_k * q_k))
    log_w_raw = (lp_pou_all - lq_all - log_tilde_pis).reshape(-1)  # (N,)

    # Optional Rao-Blackwellized balance heuristic (strictly lower variance, O(NM) jet cost)
    if use_balance_heuristic and M > 1:
        mis_fn = _get_mis_evaluator(log_prob_fn)
        log_w_raw = mis_fn(
            draws,
            tilde_pis,
            atlas.mus,
            atlas.Ls,
            atlas.L_invs,
            atlas.log_det_Ls,
            atlas.pou_beta,
            atlas.t_df,
            atlas.infl,
        )

    n_draws = draws.shape[0]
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
        "n_draws": float(n_draws),
    }
