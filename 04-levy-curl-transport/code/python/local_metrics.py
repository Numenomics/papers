"""Paper-4 local evaluation metrics, validated PSIS k-hat, weighted BlackJAX SMC,
and exact 1D quadrature references for applied posteriordb models.

All code lives strictly inside papers/04-levy-curl-transport/code/python/.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, logsumexp
from scipy.stats import wasserstein_distance


def sliced_w1_distance(
    x: np.ndarray,
    y: np.ndarray,
    wx: np.ndarray | None = None,
    wy: np.ndarray | None = None,
    n_projections: int = 64,
    seed: int = 0,
) -> float:
    """Compute exact empirical 1-Sliced Wasserstein Distance (sliced W1).

    Supports arbitrary nonnegative particle weights `wx`, `wy` directly via
    exact 1D weighted Wasserstein-1 distance along random unit projections.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 2 or y_arr.ndim != 2 or x_arr.shape[1] != y_arr.shape[1]:
        raise ValueError(f"Incompatible shapes for sliced W1: {x_arr.shape} vs {y_arr.shape}")

    u_w = None if wx is None else np.asarray(wx, dtype=np.float64).ravel()
    v_w = None if wy is None else np.asarray(wy, dtype=np.float64).ravel()
    if u_w is not None:
        u_w = np.maximum(u_w, 0.0)
        u_w = u_w / np.sum(u_w)
    if v_w is not None:
        v_w = np.maximum(v_w, 0.0)
        v_w = v_w / np.sum(v_w)

    rng = np.random.default_rng(seed)
    dim = x_arr.shape[1]
    dirs = rng.standard_normal((dim, n_projections))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12

    px = x_arr @ dirs  # (Nx, P)
    py = y_arr @ dirs  # (Ny, P)

    total = 0.0
    for j in range(n_projections):
        total += float(wasserstein_distance(px[:, j], py[:, j], u_weights=u_w, v_weights=v_w))
    return total / float(n_projections)


def psis_pareto_khat(log_weights: np.ndarray) -> tuple[float, str]:
    """Reference PSIS Pareto shape k-hat (Zhang & Stephens 2009; Vehtari et al. 2024).

    Matches BlackJAX `psis_weights` tail selection: selects the upper tail
    M = min(floor(3 * sqrt(S)), S // 5), computes exceedances above the
    (S - M - 1)-th order statistic in ratio space without dropping zeros or
    altering the lower-quartile scale q25, evaluates the profile-likelihood
    posterior mean of b, and applies empirical Bayes shrinkage toward k = 0.5
    with weight 10 / (n + 10). Returns (k_hat, status) where failed or
    degenerate fits return (nan, 'failed_*') rather than a numeric sentinel.
    """
    lw = np.asarray(log_weights, dtype=np.float64).ravel()
    s = lw.size
    if s < 20:
        return float("nan"), "failed_too_few"
    if not np.all(np.isfinite(lw)):
        return float("nan"), "failed_nonfinite"
    lw_c = lw - np.max(lw)
    if np.all(lw_c == 0.0):
        return 0.0, "ok_constant"

    lw_s = np.sort(lw_c)
    m_tail = min(int(3.0 * np.sqrt(s)), s // 5)
    if m_tail < 5:
        return float("nan"), "failed_too_few"

    cutoff_idx = s - m_tail - 1
    u = float(np.exp(lw_s[cutoff_idx]))
    x = np.exp(lw_s[cutoff_idx + 1 :]) - u
    n = x.size
    tiny = float(np.finfo(np.float64).tiny)
    if x[-1] < tiny:
        return float("nan"), "failed_zero_scale"

    # Zhang & Stephens (2009) empirical Bayes grid (exact ArviZ / BlackJAX formula)
    m_grid = 30 + int(np.sqrt(n))
    q25_idx = max(0, int(n / 4.0 + 0.5) - 1)
    q25 = float(x[q25_idx])
    if q25 < tiny:
        return float("nan"), "failed_zero_scale"

    j = np.arange(1, m_grid + 1, dtype=np.float64)
    # b_j = 1/x_max + (1 - sqrt(m/(j-0.5))) / (3 * q25)
    b_grid = (1.0 / x[-1]) + (1.0 - np.sqrt(m_grid / (j - 0.5))) / (3.0 * q25)
    if not np.all(np.isfinite(b_grid)):
        return float("nan"), "failed_nonfinite_grid"

    # k(b) = mean(log1p(-b * x))
    neg_bx = -b_grid[:, None] * x[None, :]
    if np.any(neg_bx <= -1.0):
        valid_domain = np.all(neg_bx > -1.0, axis=1) & (b_grid != 0.0)
        if not np.any(valid_domain):
            return float("nan"), "failed_domain"
        b_grid = b_grid[valid_domain]
        neg_bx = neg_bx[valid_domain]

    k_v = np.mean(np.log1p(neg_bx), axis=1)
    valid_k = (k_v != 0.0) & (b_grid != 0.0) & np.isfinite(k_v)
    if not np.any(valid_k):
        return float("nan"), "failed_zero_k"

    b_v = b_grid[valid_k]
    k_v = k_v[valid_k]
    ratio = -b_v / k_v
    pos = (ratio > 0.0) & np.isfinite(ratio)
    if not np.any(pos):
        return float("nan"), "failed_profile"

    b_v = b_v[pos]
    k_v = k_v[pos]
    log_lik = n * (np.log(-b_v / k_v) - k_v - 1.0)
    if not np.all(np.isfinite(log_lik)):
        return float("nan"), "failed_loglik"

    w_grid = np.exp(log_lik - logsumexp(log_lik))
    b_hat = float(np.sum(w_grid * b_v))
    if not math.isfinite(b_hat) or np.any(-b_hat * x <= -1.0):
        return float("nan"), "failed_bhat_domain"

    k_raw = float(np.mean(np.log1p(-b_hat * x)))
    # Vehtari et al. (2024) / ArviZ empirical Bayes prior shrinkage toward 0.5
    k_hat = (n * k_raw + 10.0 * 0.5) / (n + 10.0)
    if not math.isfinite(k_hat):
        return float("nan"), "failed_nonfinite_k"
    return float(k_hat), "ok"


def responsibility_mode_tvd(
    samples: np.ndarray,
    target_name: str,
    weights: np.ndarray | None = None,
) -> float:
    """Compute Total Variation Distance between weighted mean posterior
    component responsibilities and true mixture weights.

    Using exact posterior responsibilities r_j(x) = pi_j p_j(x) / sum_m pi_m p_m(x)
    guarantees E_pi[r_j(X)] == pi_j identically even when mixture components
    overlap (unlike Voronoi nearest-center assignment).
    """
    s = np.asarray(samples, dtype=np.float64)
    n, dim = s.shape
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        w = np.maximum(w, 0.0)
        w = w / np.sum(w)

    centers = np.zeros((4, dim), dtype=np.float64)
    centers[:, :2] = np.array(
        [[-4.0, -4.0], [-4.0, 4.0], [4.0, -4.0], [4.0, 4.0]], dtype=np.float64
    )
    true_w = np.array([0.15, 0.25, 0.35, 0.25], dtype=np.float64)
    log_tw = np.log(true_w)

    if target_name == "gmm_4mode_10d":
        sigma = 0.6
        diff = s[:, None, :] - centers[None, :, :]  # (N, 4, D)
        comp_lp = -0.5 * np.sum(diff**2, axis=-1) / (sigma**2) - 0.5 * dim * np.log(
            2.0 * np.pi * sigma**2
        )
    elif target_name == "student_t_mix_10d":
        nu = 1.5
        scale = 0.8
        diff = (s[:, None, :] - centers[None, :, :]) / scale  # (N, 4, D)
        quad_form = np.sum(diff**2, axis=-1)
        log_c = (
            gammaln(0.5 * (nu + dim))
            - gammaln(0.5 * nu)
            - 0.5 * dim * np.log(nu * np.pi)
            - dim * np.log(scale)
        )
        comp_lp = log_c - 0.5 * (nu + dim) * np.log1p(quad_form / nu)
    else:
        raise ValueError(f"Unsupported mixture target for responsibility TVD: {target_name}")

    log_joint = comp_lp + log_tw[None, :]  # (N, 4)
    log_norm = logsumexp(log_joint, axis=1, keepdims=True)
    resp = np.exp(log_joint - log_norm)  # (N, 4)
    est_w = np.sum(w[:, None] * resp, axis=0)
    return float(0.5 * np.sum(np.abs(est_w - true_w)))


def _normal_lpdf(x: jax.Array, mu: float, sigma: float) -> jax.Array:
    return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2


def run_blackjax_adaptive_smc_weighted(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    key: jax.Array,
    n_particles: int = 512,
    n_mcmc_steps: int = 5,
    prior_scale: float = 2.5,
    max_steps: int = 120,
) -> dict[str, Any]:
    """Run BlackJAX Adaptive Tempered SMC and return its weighted terminal measure.

    Unlike the shared wrapper that dropped `state.weights`, this returns the
    terminal normalized weights, final tempering parameter, completion status,
    and terminal ESS so downstream scoring uses the exact terminal SMC measure.
    """
    t0 = time.perf_counter()
    k_init, k_run = jax.random.split(key)

    def log_prior(x: jax.Array) -> jax.Array:
        return jnp.sum(_normal_lpdf(x, 0.0, prior_scale))

    def log_lik(x: jax.Array) -> jax.Array:
        return log_prob(x) - log_prior(x)

    init_particles = jax.random.normal(k_init, (n_particles, dim), dtype=jnp.float64) * prior_scale
    rmh_step = blackjax.rmh.build_kernel()
    rmh_init = blackjax.rmh.init

    def _rmh_proposal(rng_key, position):
        return position + jax.random.normal(rng_key, position.shape, dtype=jnp.float64) * (
            0.5 / jnp.sqrt(float(dim))
        )

    smc = blackjax.adaptive_tempered_smc(
        logprior_fn=log_prior,
        loglikelihood_fn=log_lik,
        mcmc_step_fn=lambda rng, state, lpdf: rmh_step(rng, state, lpdf, _rmh_proposal),
        mcmc_init_fn=rmh_init,
        mcmc_parameters={},
        resampling_fn=blackjax.smc.resampling.systematic,
        target_ess=0.75,
        num_mcmc_steps=n_mcmc_steps,
    )

    step_jit = jax.jit(smc.step)
    state = smc.init(init_particles)
    log_z_acc = 0.0
    n_steps = 0
    k_cur = k_run
    while float(state.tempering_param) < 1.0 and n_steps < max_steps:
        k_cur, k_step = jax.random.split(k_cur)
        state, info = step_jit(k_step, state)
        log_z_acc += float(info.log_likelihood_increment)
        n_steps += 1

    draws = np.asarray(state.particles, dtype=np.float64)
    # BlackJAX smc.base.step returns normalized linear weights in state.weights
    raw_w = np.asarray(state.weights, dtype=np.float64)
    temp_final = float(state.tempering_param)
    completed = temp_final >= 1.0 - 1e-9

    if np.all(np.isfinite(raw_w)) and np.sum(np.maximum(raw_w, 0.0)) > 0.0:
        weights = np.maximum(raw_w, 0.0)
        weights = weights / np.sum(weights)
        lw_norm = np.log(np.maximum(weights, 1e-300))
    else:
        weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
        lw_norm = np.full(n_particles, -np.log(n_particles), dtype=np.float64)

    ess_ratio = float(1.0 / (n_particles * np.sum(weights**2)))
    wall_s = time.perf_counter() - t0
    return {
        "draws": draws,
        "log_w_norm": lw_norm,
        "weights": weights,
        "tempering_param": temp_final,
        "completed": completed,
        "log_z_hat": float(log_z_acc),
        "n_steps": n_steps,
        "ess_ratio": ess_ratio,
        "wall_s": float(wall_s),
    }


def exact_quadrature_log_z_eight_schools(apin_data_dir: Path) -> float:
    """Exact 1D quadrature log Z for eight_schools_noncentered under the shipped
    JAX unnormalized log-density (which uses full Cauchy(0, 5) density on tau > 0,
    omitting the factor of 2 relative to a normalized half-Cauchy prior).
    """
    data = json.loads((apin_data_dir / "eight_schools.json").read_text(encoding="utf-8"))
    y = np.asarray(data["y"], dtype=np.float64)
    sigma = np.asarray(data["sigma"], dtype=np.float64)
    n = len(y)
    ones = np.ones((n, 1), dtype=np.float64)

    def log_integrand_u(log_tau: float) -> float:
        tau = math.exp(log_tau)
        # Marginal y | tau ~ N(0, diag(sigma^2 + tau^2) + 25 * 1 1^T)
        d_vec = sigma**2 + tau**2
        cov = np.diag(d_vec) + 25.0 * (ones @ ones.T)
        sign, logdet = np.linalg.slogdet(cov)
        assert sign > 0
        quad_term = float(y @ np.linalg.solve(cov, y))
        log_lik = -0.5 * (n * math.log(2.0 * math.pi) + logdet + quad_term)
        log_prior = -math.log(math.pi * 5.0) - math.log1p((tau / 5.0) ** 2) + log_tau
        return log_lik + log_prior

    # Find peak on log_tau grid for numerical stability
    grid = np.linspace(-15.0, 15.0, 3001)
    vals = np.array([log_integrand_u(u) for u in grid])
    m = float(np.max(vals))
    integral, _ = quad(
        lambda u: math.exp(log_integrand_u(u) - m),
        -30.0,
        30.0,
        epsabs=1e-12,
        epsrel=1e-12,
        limit=200,
    )
    return float(m + math.log(integral))


def exact_quadrature_log_z_blr(apin_data_dir: Path) -> float:
    """Exact 1D quadrature log Z for blr under the shipped JAX unnormalized
    log-density (which uses full Normal(0, 10^2) density on sigma > 0, omitting
    the factor of 2 relative to a normalized half-normal prior).
    """
    data = json.loads((apin_data_dir / "sblrc.json").read_text(encoding="utf-8"))
    X = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64)
    n, d = X.shape
    xtx = X.T @ X
    xty = X.T @ y
    yty = float(y @ y)
    eye_d = np.eye(d, dtype=np.float64)

    def log_integrand_u(log_sigma: float) -> float:
        sigma = math.exp(log_sigma)
        s2 = sigma**2
        # Marginal y | sigma ~ N(0, sigma^2 I_n + 100 X X^T)
        # Use matrix determinant lemma & Woodbury for O(d^3) stability:
        # det(s2 I_n + 100 X X^T) = s2^n * det(I_d + (100/s2) X^T X)
        a_mat = eye_d + (100.0 / s2) * xtx
        sign, logdet_a = np.linalg.slogdet(a_mat)
        assert sign > 0
        logdet = n * math.log(s2) + logdet_a
        # y^T (s2 I + 100 X X^T)^{-1} y = (1/s2) y^T y - (100 / s2^2) (X^T y)^T A^{-1} (X^T y)
        quad_term = (yty / s2) - (100.0 / (s2**2)) * float(xty @ np.linalg.solve(a_mat, xty))
        log_lik = -0.5 * (n * math.log(2.0 * math.pi) + logdet + quad_term)
        log_prior = (
            -0.5 * math.log(2.0 * math.pi)
            - math.log(10.0)
            - 0.5 * (sigma / 10.0) ** 2
            + log_sigma
        )
        return log_lik + log_prior

    grid = np.linspace(-10.0, 10.0, 2001)
    vals = np.array([log_integrand_u(u) for u in grid])
    m = float(np.max(vals))
    integral, _ = quad(
        lambda u: math.exp(log_integrand_u(u) - m),
        -15.0,
        15.0,
        epsabs=1e-12,
        epsrel=1e-12,
        limit=200,
    )
    return float(m + math.log(integral))
