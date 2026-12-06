"""Lévy-Curl Transport: Heavy-Tailed Subordinated Bridges with Curl Gauges & Partial WFR.

Unifies:
- Heavy-Tailed Subordinated Lévy Bridges: Student-t base and exact
  Chambers-Mallows-Stuck positive (alpha_k/2)-stable subordinators with optional
  pilot-adapted dynamic alpha_k annealing from aggressive early exploration to
  exact Gaussian (or heavy-tail-preserving) late settling.
- Adaptive Fisher-Rao / Thermodynamic-Length Annealing: re-spaces beta_{1:K-1}
  in Phase 1 to equalize Delta beta_k * sqrt(Var_{gamma_k}(ell(x) - log p0(x))).
- Low-Rank Skew-Symmetric Curl-Gauge Straightening:
  w_curl(x, t_k) = J_tilde_k s_tilde_k(x), J_tilde_k = -J_tilde_k^T.
- Strictly Unbiased Partial WFR Birth-Death Cloning:
  frozen schedule lambda_k in [0, 1] preserving E[Z_hat] = Z for every finite N.
- Anisotropic Matrix-SL Covariance Control:
  adapted bridge covariance controls C_k = L_k L_k^T with early eigen-boost.

Strict two-phase split (`plan_hypertransport` on `plan_key` -> `execute_hypertransport`
on `exec_key`) guarantees zero adaptive bias and exact finite-K Girsanov-Jarzynski
weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import math
import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, logsumexp
from scipy.optimize import minimize


# =============================================================================
# 1. Data Structures, Base Distributions & Dynamic CMS Lévy Subordinator
# =============================================================================


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "mu0",
        "L0",
        "L0_inv",
        "log_det_L0",
        "base_df",
        "use_gaussian_base",
        "tau_cap",
        "use_antithetic",
        "betas",
        "dts",
        "alphas",
        "Ls",
        "L_invs",
        "mus",
        "wfr_lambdas",
        "curl_scale",
        "ctrl_params",
        "precond_mu",
        "precond_L",
        "precond_log_det",
    ],
    meta_fields=[
        "tame_kappa",
        "has_precond",
    ],
)
@dataclass(frozen=True)
class FrozenHyperTransport:
    """Frozen transport plan produced by Phase 1 (`plan_hypertransport`)."""

    mu0: jax.Array  # (d,) base location
    L0: jax.Array  # (d, d) base Cholesky scale
    L0_inv: jax.Array  # (d, d) precomputed L0^{-1}
    log_det_L0: jax.Array  # () log |det L0|
    base_df: jax.Array  # () Student-t df (ignored if use_gaussian_base=True)
    use_gaussian_base: jax.Array  # scalar bool: True -> Gaussian; False -> Student-t
    tau_cap: jax.Array  # () subordinator upper cap for float64 & tail safety
    use_antithetic: jax.Array  # scalar bool: pair (eps, -eps) on shared subordinator
    tame_kappa: float  # score-taming strength
    betas: jax.Array  # (K+1,) frozen annealing schedule 0 -> 1
    dts: jax.Array  # (K,) step sizes
    alphas: jax.Array  # (K,) frozen per-step tail index schedule in (1.0, 2.0]
    Ls: jax.Array  # (K, d, d) anisotropic Cholesky controls L_k
    L_invs: jax.Array  # (K, d, d) precomputed L_k^{-1}
    mus: jax.Array  # (K, d) bridge centering anchors
    wfr_lambdas: jax.Array  # (K,) frozen partial WFR birth-death strengths in [0, 1]
    curl_scale: jax.Array  # scalar 1.0 (enabled) or 0.0 (disabled) for shared XLA compilation
    ctrl_params: dict[str, jax.Array]  # frozen drift MLP + low-rank curl (U_k, V_k)
    precond_mu: jax.Array  # (d,) frozen Phase-1 affine shift (zeros if unpreconditioned)
    precond_L: jax.Array  # (d, d) frozen Phase-1 affine Cholesky (eye if unpreconditioned)
    precond_log_det: jax.Array  # () log |det precond_L| (0.0 if unpreconditioned)
    has_precond: bool = False  # True when bridge runs in whitened z-space x = precond_mu + precond_L z


def student_t_log_prob(
    x: jax.Array,
    mu0: jax.Array,
    L0_inv: jax.Array,
    log_det_L0: jax.Array,
    df: jax.Array | float,
) -> jax.Array:
    """Exact log-density of Multivariate Student-t(mu0, L0 L0^T, df)."""
    d = x.shape[-1]
    z = (x - mu0) @ L0_inv.T
    quad = jnp.sum(z**2, axis=-1)
    c = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * jnp.log(df * jnp.pi)
        - log_det_L0
    )
    return c - 0.5 * (df + d) * jnp.log1p(quad / df)


def gaussian_log_prob(
    x: jax.Array,
    mu0: jax.Array,
    L0_inv: jax.Array,
    log_det_L0: jax.Array,
) -> jax.Array:
    """Exact log-density of Multivariate Normal(mu0, L0 L0^T)."""
    d = x.shape[-1]
    z = (x - mu0) @ L0_inv.T
    quad = jnp.sum(z**2, axis=-1)
    return -0.5 * quad - 0.5 * d * jnp.log(2.0 * jnp.pi) - log_det_L0


def sample_student_t(
    key: jax.Array,
    n: int,
    mu0: jax.Array,
    L0: jax.Array,
    df: jax.Array | float,
    use_antithetic: jax.Array | bool = False,
) -> jax.Array:
    """Draw n exact samples from Multivariate Student-t(mu0, L0 L0^T, df)."""
    d = mu0.shape[0]
    k_g, k_c = jax.random.split(key)

    def _iid(_):
        g = jax.random.normal(k_g, (n, d), dtype=mu0.dtype)
        chi2 = 2.0 * jax.random.gamma(k_c, 0.5 * df, shape=(n, 1), dtype=mu0.dtype)
        return g / jnp.sqrt(chi2 / df)

    if n % 2 == 0:
        half = n // 2

        def _anti(_):
            g_h = jax.random.normal(k_g, (half, d), dtype=mu0.dtype)
            chi2_h = 2.0 * jax.random.gamma(k_c, 0.5 * df, shape=(half, 1), dtype=mu0.dtype)
            z_h = g_h / jnp.sqrt(chi2_h / df)
            return jnp.stack([z_h, -z_h], axis=1).reshape((n, d))

        z = jax.lax.cond(jnp.asarray(use_antithetic, dtype=jnp.bool_), _anti, _iid, operand=None)
    else:
        z = _iid(None)
    return mu0[None, :] + z @ L0.T


def sample_gaussian(
    key: jax.Array,
    n: int,
    mu0: jax.Array,
    L0: jax.Array,
    use_antithetic: jax.Array | bool = False,
) -> jax.Array:
    """Draw n exact samples from Multivariate Normal(mu0, L0 L0^T)."""
    d = mu0.shape[0]

    def _iid(_):
        return jax.random.normal(key, (n, d), dtype=mu0.dtype)

    if n % 2 == 0:
        half = n // 2

        def _anti(_):
            g_h = jax.random.normal(key, (half, d), dtype=mu0.dtype)
            return jnp.stack([g_h, -g_h], axis=1).reshape((n, d))

        g = jax.lax.cond(jnp.asarray(use_antithetic, dtype=jnp.bool_), _anti, _iid, operand=None)
    else:
        g = _iid(None)
    return mu0[None, :] + g @ L0.T


def sample_levy_subordinator(
    key: jax.Array,
    shape: tuple[int, ...],
    alpha: jax.Array | float,
    tau_cap: jax.Array | float,
    dtype: Any = jnp.float64,
) -> jax.Array:
    """Chambers-Mallows-Stuck positive (alpha/2)-stable subordinator.

    Accepts a traced JAX scalar `alpha` in (1.0, 2.0]. At alpha >= 1.999,
    returns identically 1.0 (exact Gaussian Brownian motion).
    """
    alpha_arr = jnp.asarray(alpha, dtype=dtype)

    def _gaussian(_):
        return jnp.ones(shape, dtype=dtype)

    def _cms(_):
        gamma = jnp.clip(0.5 * alpha_arr, 0.505, 0.9995)
        k_u, k_e = jax.random.split(key)
        u = jax.random.uniform(
            k_u, shape, minval=1e-5, maxval=jnp.pi - 1e-5, dtype=dtype
        )
        e = jax.random.exponential(k_e, shape, dtype=dtype) + 1e-12
        term1 = jnp.sin(gamma * u) / (jnp.sin(u) ** (1.0 / gamma))
        term2 = (jnp.sin((1.0 - gamma) * u) / e) ** ((1.0 - gamma) / gamma)
        return jnp.clip(term1 * term2, 1e-4, tau_cap)

    return jax.lax.cond(alpha_arr >= 1.999, _gaussian, _cms, operand=None)


# =============================================================================
# 2. Compact Drift + Low-Rank Skew-Symmetric Curl-Gauge Field
# =============================================================================


def init_ctrl_params(
    key: jax.Array,
    k_steps: int,
    d: int,
    hidden: int = 24,
    curl_rank: int = 6,
    dtype: Any = jnp.float64,
) -> dict[str, jax.Array]:
    """Initialize whitened drift MLP and low-rank skew-symmetric curl parameters."""
    r = min(d, curl_rank)
    k1, k2 = jax.random.split(key, 2)
    return {
        "w1": jax.random.normal(k1, (d + 1, hidden), dtype=dtype) * (1.0 / jnp.sqrt(d + 1.0)),
        "b1": jnp.zeros((hidden,), dtype=dtype),
        "w2": jnp.zeros((hidden, d), dtype=dtype),  # zero-init -> starts at pure score bridge
        "b2": jnp.zeros((d,), dtype=dtype),
        "alpha_s": jnp.zeros((k_steps,), dtype=dtype),
        "U": jax.random.normal(k2, (k_steps, d, r), dtype=dtype) * (0.2 / jnp.sqrt(float(d))),
        "V": jnp.zeros((k_steps, d, r), dtype=dtype),  # zero-init -> J_k = U V^T - V U^T starts at 0
    }


def eval_velocity_and_curl(
    x: jax.Array,  # (N, d)
    score: jax.Array,  # (N, d)
    k_idx: jax.Array,  # scalar int
    t_norm: jax.Array,  # scalar in [0, 1]
    mu_k: jax.Array,  # (d,)
    L_k: jax.Array,  # (d, d)
    L_k_inv: jax.Array,  # (d, d)
    params: dict[str, jax.Array],
    curl_scale: jax.Array,
) -> jax.Array:
    """Compute v_grad(x, t_k) + J_tilde_k @ score(x) in O(N * (d*h + d*r)) time.

    The whitened skew-symmetric curl gauge uses
        J_tilde_k = L_k (U_k V_k^T - V_k U_k^T) L_k^T = -J_tilde_k^T
    so div(J_tilde_k s_k) = tr(J_tilde_k Hess log gamma_k) = 0 and
    (J_tilde_k s_k)^T s_k = 0 identically.
    """
    # 1. Whitened lightweight MLP for irrotational transport v_grad
    x_white = (x - mu_k[None, :]) @ L_k_inv.T
    x_white = jnp.clip(x_white, -20.0, 20.0)
    t_feat = jnp.broadcast_to(t_norm, (x.shape[0], 1))
    h = jnp.tanh(jnp.concatenate([x_white, t_feat], axis=-1) @ params["w1"] + params["b1"])
    v_white = h @ params["w2"] + params["b2"]
    g_white = score @ L_k  # (N, d)
    v_grad = v_white @ L_k.T + jnp.tanh(params["alpha_s"][k_idx]) * (g_white @ L_k.T)

    # 2. Exact whitened skew-symmetric low-rank curl gauge:
    #    w_curl = L_k (U_k V_k^T - V_k U_k^T) L_k^T score
    U_k = 0.5 * jnp.tanh(params["U"][k_idx])  # (d, r)
    V_k = 0.5 * jnp.tanh(params["V"][k_idx])  # (d, r)
    w_curl_white = (g_white @ V_k) @ U_k.T - (g_white @ U_k) @ V_k.T
    w_curl = curl_scale * (w_curl_white @ L_k.T)
    return v_grad + w_curl


def _tame_score(
    score: jax.Array,
    L_k: jax.Array,
    eta: jax.Array,
    dt: jax.Array,
    kappa: float,
) -> jax.Array:
    """Softly bound whitened score displacement during giant Lévy jumps or steep ridges."""
    g_white = score @ L_k  # (N, d)
    norm_g = jnp.linalg.norm(g_white, axis=-1, keepdims=True)
    return score / (1.0 + kappa * (eta[:, None] + dt) * norm_g)


# =============================================================================
# 3. Unbiased Partial WFR Birth-Death Cloning
# =============================================================================


def wfr_partial_clone(
    key: jax.Array,
    x: jax.Array,
    lpt: jax.Array,
    gt: jax.Array,
    lp0: jax.Array,
    g0: jax.Array,
    log_w: jax.Array,
    anc_idx: jax.Array,
    lam: jax.Array,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Strictly unbiased partial WFR birth-death cloning (lam in [0, 1]).

    When lam <= 1e-6, executes a zero-noise no-op. Propagates `anc_idx` to track
    initial-ancestor survival through repeated partial cloning steps.
    """

    def _do_clone(_):
        n = log_w.shape[0]
        log_a = lam * log_w
        delta_log_z = logsumexp(log_a) - jnp.log(float(n))
        probs = jax.nn.softmax(log_a)
        cdf = jnp.cumsum(probs)
        cdf = cdf / jnp.maximum(cdf[-1], 1e-30)
        u = (jax.random.uniform(key, dtype=log_w.dtype) + jnp.arange(n, dtype=log_w.dtype)) / float(n)
        anc = jnp.clip(jnp.searchsorted(cdf, u), 0, n - 1)
        return (
            x[anc],
            lpt[anc],
            gt[anc],
            lp0[anc],
            g0[anc],
            (1.0 - lam) * log_w[anc],
            anc_idx[anc],
            delta_log_z,
        )

    def _no_op(_):
        return x, lpt, gt, lp0, g0, log_w, anc_idx, jnp.asarray(0.0, dtype=log_w.dtype)

    return jax.lax.cond(lam > 1e-6, _do_clone, _no_op, operand=None)


# =============================================================================
# 4. Core Fused Rollout (Single lax.scan, 1 Target Grad Call / Step)
# =============================================================================


@lru_cache(maxsize=32)
def _get_target_vg(target_log_prob: Callable[[jax.Array], jax.Array]):
    """Cache jax.value_and_grad(target_log_prob) so XLA compiles once per target."""
    return jax.value_and_grad(target_log_prob)


def _safe_target_vg(
    target_val_grad: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    x: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate raw target log-density and safeguarded proposal gradient.

    The target log-density `lp` is NEVER clipped or shifted: finite-K path
    identities require a strictly positive target density (finite `lp`) on R^d.
    Nonfinite target log-densities (`NaN`, `+inf`, `-inf`) are counted in
    `~lp_finite` and rejected explicitly in both Phase 1 and Phase 2 without
    silent masking. Only the proposal score `g` is safeguarded against
    overflow/nonfinite gradients.
    """
    lp, g = target_val_grad(x)
    lp_finite = jnp.isfinite(lp)
    g_finite = jnp.all(jnp.isfinite(g))
    g_clipped_flag = (~lp_finite) | (~g_finite) | jnp.any(jnp.abs(g) > 1e4)
    g_safe = jnp.where(lp_finite & g_finite, jnp.clip(g, -1e4, 1e4), 0.0)
    return lp, g_safe, ~lp_finite, g_clipped_flag


def _safe_whitened_target_vg(
    target_val_grad: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    z: jax.Array,
    precond_mu: jax.Array,
    precond_L: jax.Array,
    precond_log_det: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate exact change-of-variables whitened target log-density and safeguarded z-score.

    For x = precond_mu + precond_L @ z,
      log ptilde_z(z) = log ptilde(x) + log |det precond_L|,
      grad_z log ptilde_z(z) = precond_L^T grad_x log ptilde(x).
    Applying the gradient safeguard in whitened z-space avoids prematurely clipping
    sharp x-space gradients before rescaling by precond_L^T.
    """
    x = precond_mu + precond_L @ z
    lp_x, g_x = target_val_grad(x)
    lp = lp_x + precond_log_det
    g = precond_L.T @ g_x
    lp_finite = jnp.isfinite(lp)
    g_finite = jnp.all(jnp.isfinite(g))
    g_clipped_flag = (~lp_finite) | (~g_finite) | jnp.any(jnp.abs(g) > 1e4)
    g_safe = jnp.where(lp_finite & g_finite, jnp.clip(g, -1e4, 1e4), 0.0)
    return lp, g_safe, ~lp_finite, g_clipped_flag


def fit_laplace_preconditioner(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    plan_key: jax.Array,
    n_restarts: int = 3,
    init_scale: float = 0.5,
    eig_min: float = 1e-10,
    eig_max: float = 1e6,
) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, Any]]:
    """Frozen Phase-1 MAP + regularized inverse-Hessian Cholesky preconditioner.

    Uses ONLY `plan_key` (strictly independent of Phase-2 `exec_key`), so freezing
    `(mu_pre, L_pre, log_det_L_pre)` in Phase 1 preserves exact finite-K, finite-N
    unbiasedness E[Z_hat] = Z via exact change of variables.
    """
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    t0 = time.perf_counter()
    val_grad_jit = jax.jit(jax.value_and_grad(log_prob))
    hess_jit = jax.jit(jax.hessian(log_prob))

    def neg_obj(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        lp, g = val_grad_jit(jnp.asarray(x_np, dtype=dtype))
        lp_f = float(lp)
        g_np = np.asarray(g, dtype=np.float64)
        if (not math.isfinite(lp_f)) or (not np.all(np.isfinite(g_np))):
            return 1e30, np.zeros_like(x_np)
        return -lp_f, -g_np

    keys = jax.random.split(plan_key, max(1, n_restarts))
    best_x = np.zeros(dim, dtype=np.float64)
    best_lp = -np.inf
    for i in range(max(1, n_restarts)):
        x0 = (
            np.zeros(dim, dtype=np.float64)
            if i == 0
            else np.asarray(
                jax.random.normal(keys[i], (dim,), dtype=jnp.float64) * init_scale
            )
        )
        res = minimize(
            neg_obj,
            x0,
            method="BFGS",
            jac=True,
            options={"maxiter": 200, "gtol": 1e-6},
        )
        lp_val = -float(res.fun)
        if math.isfinite(lp_val) and lp_val > best_lp:
            best_lp = lp_val
            best_x = np.asarray(res.x, dtype=np.float64)

    H = np.asarray(hess_jit(jnp.asarray(best_x, dtype=dtype)), dtype=np.float64)
    H = 0.5 * (H + H.T)
    neg_H = -H
    eigvals, eigvecs = np.linalg.eigh(neg_H)
    prec_eigs = np.clip(eigvals, 1.0 / eig_max, 1.0 / eig_min)
    cov_eigs = 1.0 / prec_eigs
    cov = (eigvecs * cov_eigs[None, :]) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)
    L_pre = np.linalg.cholesky(cov)
    log_det = float(np.sum(np.log(np.diag(L_pre))))
    wall_s = time.perf_counter() - t0
    return (
        jnp.asarray(best_x, dtype=dtype),
        jnp.asarray(L_pre, dtype=dtype),
        jnp.asarray(log_det, dtype=dtype),
        {
            "map_lp": float(best_lp),
            "min_sd": float(np.sqrt(np.min(cov_eigs))),
            "max_sd": float(np.sqrt(np.max(cov_eigs))),
            "cond_cov": float(np.max(cov_eigs) / np.min(cov_eigs)),
            "n_neg_prec_eigs": int(np.sum(eigvals <= 0.0)),
            "wall_s": float(wall_s),
        },
    )


def make_whitened_log_prob(
    log_prob: Callable[[jax.Array], jax.Array],
    mu_pre: jax.Array,
    L_pre: jax.Array,
    log_det_L_pre: jax.Array | float,
) -> Callable[[jax.Array], jax.Array]:
    """Exact change-of-variables log density in whitened z-space: x = mu_pre + L_pre z."""
    log_det_j = jnp.asarray(log_det_L_pre, dtype=mu_pre.dtype)

    def log_prob_z(z: jax.Array) -> jax.Array:
        x = mu_pre + L_pre @ z
        return log_prob(x) + log_det_j

    return log_prob_z


def _mix_potential(beta: jax.Array, lp0: jax.Array, lpt: jax.Array) -> jax.Array:
    """Compute (1 - beta) * lp0 + beta * lpt without masking nonfinite target values."""
    return (1.0 - beta) * lp0 + beta * lpt


def _mix_score(beta: jax.Array, g0: jax.Array, gt: jax.Array) -> jax.Array:
    """Compute (1 - beta) * g0 + beta * gt cleanly at endpoints."""
    return jnp.where(
        beta == 0.0,
        g0,
        jnp.where(beta == 1.0, gt, (1.0 - beta) * g0 + beta * gt),
    )


def _run_bridge_scan(
    target_val_grad: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    plan: FrozenHyperTransport,
    rng_key: jax.Array,
    n_particles: int,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Execute one full subordinated Lévy-Curl bridge via jax.lax.scan."""
    dtype = plan.mu0.dtype
    k_init, k_scan = jax.random.split(rng_key)
    k_steps = plan.dts.shape[0]

    def _base_lp(z: jax.Array) -> jax.Array:
        return jax.lax.cond(
            plan.use_gaussian_base,
            lambda _: gaussian_log_prob(z, plan.mu0, plan.L0_inv, plan.log_det_L0),
            lambda _: student_t_log_prob(
                z, plan.mu0, plan.L0_inv, plan.log_det_L0, plan.base_df
            ),
            operand=None,
        )

    base_vg = jax.vmap(jax.value_and_grad(_base_lp))
    x0 = jax.lax.cond(
        plan.use_gaussian_base,
        lambda _: sample_gaussian(
            k_init, n_particles, plan.mu0, plan.L0, plan.use_antithetic
        ),
        lambda _: sample_student_t(
            k_init, n_particles, plan.mu0, plan.L0, plan.base_df, plan.use_antithetic
        ),
        operand=None,
    )

    if plan.has_precond:
        tgt_vg = jax.vmap(
            lambda z: _safe_whitened_target_vg(
                target_val_grad, z, plan.precond_mu, plan.precond_L, plan.precond_log_det
            )
        )
    else:
        tgt_vg = jax.vmap(lambda z: _safe_target_vg(target_val_grad, z))

    lp0_0, g0_0 = base_vg(x0)
    lpt_0, gt_0, nf_0, gc_0 = tgt_vg(x0)
    init_nonfinite = jnp.sum(nf_0.astype(jnp.int32))
    init_grad_clipped = jnp.sum(gc_0.astype(jnp.int32))

    step_keys = jax.random.split(k_scan, k_steps)
    ts_norm = jnp.linspace(1.0 / k_steps, 1.0, k_steps, dtype=dtype)
    scan_inputs = (
        jnp.arange(k_steps),
        step_keys,
        ts_norm,
        plan.betas[:-1],
        plan.betas[1:],
        plan.dts,
        plan.alphas,
        plan.Ls,
        plan.L_invs,
        plan.mus,
        plan.wfr_lambdas,
    )

    def _step(carry, inp):
        (
            x_prev,
            lpt_prev,
            gt_prev,
            lp0_prev,
            g0_prev,
            log_w,
            log_z_acc,
            anc_idx,
            nonfinite_cnt,
            grad_clip_cnt,
        ) = carry
        k_idx, sk, t_norm, b_prev, b_next, dt, alpha_k, L_k, L_k_inv, mu_k, lam_k = inp
        k_tau, k_eps, k_wfr = jax.random.split(sk, 3)

        # 1. Sample per-step subordinator tau_k(alpha_k) and Gaussian increment eps
        #    When use_antithetic=True and n_particles is even, adjacent pairs
        #    (2m, 2m+1) share tau_m and use antithetic (eps_m, -eps_m), preserving
        #    exact marginal transition kernels and exact finite-N unbiasedness.
        d = x_prev.shape[-1]
        if n_particles % 2 == 0:
            half = n_particles // 2

            def _draw_anti(_):
                tau_h = sample_levy_subordinator(
                    k_tau, (half,), alpha_k, plan.tau_cap, dtype=dtype
                )
                eps_h = jax.random.normal(k_eps, (half, d), dtype=dtype)
                return (
                    jnp.repeat(tau_h, 2, axis=0),
                    jnp.stack([eps_h, -eps_h], axis=1).reshape((n_particles, d)),
                )

            def _draw_iid(_):
                tau_f = sample_levy_subordinator(
                    k_tau, (n_particles,), alpha_k, plan.tau_cap, dtype=dtype
                )
                eps_f = jax.random.normal(k_eps, (n_particles, d), dtype=dtype)
                return tau_f, eps_f

            tau_k, eps = jax.lax.cond(
                plan.use_antithetic, _draw_anti, _draw_iid, operand=None
            )
        else:
            tau_k = sample_levy_subordinator(
                k_tau, (n_particles,), alpha_k, plan.tau_cap, dtype=dtype
            )
            eps = jax.random.normal(k_eps, x_prev.shape, dtype=dtype)

        sigma2 = 2.0 * (dt ** (2.0 / alpha_k)) * tau_k  # (N,)
        eta = 0.5 * sigma2  # (N,)

        # 2. Forward controlled + curl-gauge transition M_k(x_next | x_prev, tau_k)
        s_prev = _mix_score(b_prev, g0_prev, gt_prev)
        s_prev_t = _tame_score(s_prev, L_k, eta, dt, plan.tame_kappa)
        v_prev = eval_velocity_and_curl(
            x_prev,
            s_prev_t,
            k_idx,
            t_norm,
            mu_k,
            L_k,
            L_k_inv,
            plan.ctrl_params,
            plan.curl_scale,
        )
        dmu_fwd = eta[:, None] * ((s_prev_t @ L_k) @ L_k.T) + dt * v_prev

        noise = (jnp.sqrt(sigma2)[:, None] * eps) @ L_k.T
        x_next = x_prev + dmu_fwd + noise

        # 3. Single target evaluation per particle at x_next
        lp0_next, g0_next = base_vg(x_next)
        lpt_next, gt_next, nf_next, gc_next = tgt_vg(x_next)
        nonfinite_cnt = nonfinite_cnt + jnp.sum(nf_next.astype(jnp.int32))
        grad_clip_cnt = grad_clip_cnt + jnp.sum(gc_next.astype(jnp.int32))

        # 4. Backward reference drift & exact discrete Girsanov log-weight log G_k
        s_next = _mix_score(b_next, g0_next, gt_next)
        s_next_t = _tame_score(s_next, L_k, eta, dt, plan.tame_kappa)
        v_next = eval_velocity_and_curl(
            x_next,
            s_next_t,
            k_idx,
            t_norm,
            mu_k,
            L_k,
            L_k_inv,
            plan.ctrl_params,
            plan.curl_scale,
        )
        dmu_bwd = eta[:, None] * ((s_next_t @ L_k) @ L_k.T) - dt * v_next

        # Whitened residuals: r_fwd = noise (exact), r_bwd = x_prev - x_next - dmu_bwd
        sq_fwd = jnp.sum(eps**2, axis=-1) * sigma2  # ||L_k^{-1} r_fwd||^2
        r_bwd_w = (x_prev - x_next - dmu_bwd) @ L_k_inv.T
        sq_bwd = jnp.sum(r_bwd_w**2, axis=-1)

        log_gam_prev = _mix_potential(b_prev, lp0_prev, lpt_prev)
        log_gam_next = _mix_potential(b_next, lp0_next, lpt_next)
        log_g = (log_gam_next - log_gam_prev) + (sq_fwd - sq_bwd) / (2.0 * sigma2)
        log_w = log_w + log_g

        # Pre-cloning ESS diagnostic and normalized weights
        w_norm = jax.nn.softmax(log_w)
        ess_frac = 1.0 / (float(n_particles) * jnp.sum(w_norm**2))
        log_w_pre = log_w - logsumexp(log_w)

        # 5. Unbiased partial WFR birth-death cloning (frozen schedule in exec)
        x_next_c, lpt_next_c, gt_next_c, lp0_next_c, g0_next_c, log_w_c, anc_idx_c, dz = (
            wfr_partial_clone(
                k_wfr, x_next, lpt_next, gt_next, lp0_next, g0_next, log_w, anc_idx, lam_k
            )
        )
        log_z_acc = log_z_acc + dz

        new_carry = (
            x_next_c,
            lpt_next_c,
            gt_next_c,
            lp0_next_c,
            g0_next_c,
            log_w_c,
            log_z_acc,
            anc_idx_c,
            nonfinite_cnt,
            grad_clip_cnt,
        )
        if record_trace:
            # Detached trace for zero-BPTT optimization, Fisher-Rao beta_k & dynamic alpha_k
            dE_next = lpt_next - lp0_next
            trace = (
                x_prev,
                x_next,
                s_prev,
                s_next,
                log_gam_prev,
                log_gam_next,
                tau_k,
                ess_frac,
                log_w_pre,
                dE_next,
            )
        else:
            trace = (ess_frac, log_w_pre, log_g)
        return new_carry, trace

    init_carry = (
        x0,
        lpt_0,
        gt_0,
        lp0_0,
        g0_0,
        jnp.zeros((n_particles,), dtype=dtype),
        jnp.asarray(0.0, dtype=dtype),
        jnp.arange(n_particles, dtype=jnp.int32),
        init_nonfinite,
        init_grad_clipped,
    )
    final_carry, aux = jax.lax.scan(_step, init_carry, scan_inputs)
    x_f, _, _, _, _, log_w_f, log_z_acc, anc_idx_f, nonfinite_cnt, grad_clip_cnt = final_carry
    log_z_hat = log_z_acc + logsumexp(log_w_f) - jnp.log(float(n_particles))
    log_w_norm = log_w_f - logsumexp(log_w_f)
    return {
        "draws": x_f,
        "log_w_norm": log_w_norm,
        "log_z_hat": log_z_hat,
        "anc_idx": anc_idx_f,
        "n_nonfinite_lp": nonfinite_cnt,
        "n_grad_clipped": grad_clip_cnt,
        "dE_0": lpt_0 - lp0_0,
        "aux": aux,
    }


_run_bridge_scan_jit = jax.jit(_run_bridge_scan, static_argnums=(0, 3, 4))


def _detached_lv_curv_loss(
    ctrl_params: dict[str, jax.Array],
    trace: tuple[jax.Array, ...],
    plan_cur: FrozenHyperTransport,
    k_steps: int,
    use_wfr: bool,
    lambda_curv: float,
) -> jax.Array:
    """Zero-BPTT detached Log-Variance + whitened trajectory curvature loss."""
    dtype = plan_cur.mu0.dtype
    x_prevs, x_nexts, s_prevs, s_nexts, lg_prevs, lg_nexts, taus, _, _, _ = trace
    ts_norm = jnp.linspace(1.0 / k_steps, 1.0, k_steps, dtype=dtype)

    def _eval_k(k_idx):
        dt = plan_cur.dts[k_idx]
        alpha_k = plan_cur.alphas[k_idx]
        L_k = plan_cur.Ls[k_idx]
        L_k_inv = plan_cur.L_invs[k_idx]
        mu_k = plan_cur.mus[k_idx]
        sigma2 = 2.0 * (dt ** (2.0 / alpha_k)) * taus[k_idx]
        eta = 0.5 * sigma2
        sp_t = _tame_score(s_prevs[k_idx], L_k, eta, dt, plan_cur.tame_kappa)
        sn_t = _tame_score(s_nexts[k_idx], L_k, eta, dt, plan_cur.tame_kappa)
        vp = eval_velocity_and_curl(
            x_prevs[k_idx],
            sp_t,
            k_idx,
            ts_norm[k_idx],
            mu_k,
            L_k,
            L_k_inv,
            ctrl_params,
            plan_cur.curl_scale,
        )
        vn = eval_velocity_and_curl(
            x_nexts[k_idx],
            sn_t,
            k_idx,
            ts_norm[k_idx],
            mu_k,
            L_k,
            L_k_inv,
            ctrl_params,
            plan_cur.curl_scale,
        )
        dmu_f = eta[:, None] * ((sp_t @ L_k) @ L_k.T) + dt * vp
        dmu_b = eta[:, None] * ((sn_t @ L_k) @ L_k.T) - dt * vn

        rf_w = (x_nexts[k_idx] - x_prevs[k_idx] - dmu_f) @ L_k_inv.T
        rb_w = (x_prevs[k_idx] - x_nexts[k_idx] - dmu_b) @ L_k_inv.T
        log_g = (lg_nexts[k_idx] - lg_prevs[k_idx]) + (
            jnp.sum(rf_w**2, axis=-1) - jnp.sum(rb_w**2, axis=-1)
        ) / (2.0 * sigma2)
        return log_g, dmu_f @ L_k_inv.T

    log_gs, dmu_ws = jax.vmap(_eval_k)(jnp.arange(k_steps))  # (K, N), (K, N, d)
    # Guard detached Phase-1 loss against nonfinite log_g from valid -inf support zeros
    finite_g = jnp.isfinite(log_gs)
    log_gs_clean = jnp.where(finite_g, log_gs, 0.0)
    step_lv = jnp.sum(jnp.var(log_gs_clean, axis=1))
    path_lv = jnp.var(jnp.sum(log_gs_clean, axis=0))
    lv_loss = step_lv if use_wfr else (0.5 * path_lv + 0.5 * step_lv)
    if k_steps > 1:
        curv_loss = jnp.mean(jnp.sum((dmu_ws[1:] - dmu_ws[:-1]) ** 2, axis=-1))
    else:
        curv_loss = jnp.asarray(0.0, dtype=dtype)
    reg_loss = 1e-4 * (
        jnp.sum(ctrl_params["w2"] ** 2)
        + jnp.sum(ctrl_params["U"] ** 2)
        + jnp.sum(ctrl_params["V"] ** 2)
    )
    return lv_loss + lambda_curv * curv_loss + reg_loss


_grad_lv_curv_loss_jit = jax.jit(
    jax.grad(_detached_lv_curv_loss), static_argnums=(3, 4, 5)
)


# =============================================================================
# 5. Two-Phase Public API: plan_hypertransport -> execute_hypertransport
# =============================================================================


@jax.jit
def _adapt_all_covs(
    x_nexts: jax.Array,  # (K, N, d)
    log_w_pres: jax.Array,  # (K, N)
    boosts: jax.Array,  # (K,)
    old_mus: jax.Array,  # (K, d)
    old_Ls: jax.Array,  # (K, d, d)
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Vectorized robust anisotropic Matrix SL control update across all K steps."""
    dtype = x_nexts.dtype
    d = x_nexts.shape[-1]
    eye = jnp.eye(d, dtype=dtype)
    reg = 1e-2

    def _one_step(x, lw, boost, old_mu, old_L):
        w = jax.nn.softmax(lw)
        # Robust center & Huber-damped covariance so heavy tails do not blow up L_k
        mu = jnp.sum(w[:, None] * x, axis=0)
        diff = x - mu[None, :]
        dist = jnp.linalg.norm(diff, axis=-1, keepdims=True)
        huber = jnp.minimum(1.0, 12.0 / jnp.maximum(dist, 1e-6))
        diff_r = diff * huber
        cov = jnp.einsum("n,ni,nj->ij", w, diff_r, diff_r)
        cov = 0.5 * (cov + cov.T) + reg * eye
        eigvals, eigvecs = jnp.linalg.eigh(cov)
        eigvals_boosted = jnp.clip(eigvals, reg, 12.0) ** boost
        C_k = (eigvecs * eigvals_boosted[None, :]) @ eigvecs.T
        C_k = 0.5 * (C_k + C_k.T) + 1e-5 * eye
        L_k = jnp.linalg.cholesky(C_k)
        mu_ema = 0.5 * old_mu + 0.5 * mu
        L_ema = 0.5 * old_L + 0.5 * L_k
        return mu_ema, L_ema, jnp.linalg.inv(L_ema)

    return jax.vmap(_one_step)(x_nexts, log_w_pres, boosts, old_mus, old_Ls)


@jax.jit
def _adapt_fisher_rao_betas(
    betas_old: jax.Array,  # (K+1,)
    dE_0: jax.Array,  # (N,)
    dE_nexts: jax.Array,  # (K, N)
    log_w_pres: jax.Array,  # (K, N)
    ema: float = 0.4,
    min_step_frac: float = 0.35,
) -> jax.Array:
    """Re-space betas_{1:K-1} to equalize Fisher-Rao / thermodynamic step length:
        Delta beta_k * sqrt(Var_{gamma_k}(ell(x) - log p0(x))) ≈ const.
    """
    dtype = betas_old.dtype
    k_steps = dE_nexts.shape[0]
    del dE_0  # exclude raw beta=0 prior draws to avoid quartic outlier spikes

    def _robust_std(dE, lw):
        w = jax.nn.softmax(lw)
        dE_clean = jnp.where(jnp.isfinite(dE), dE, 0.0)
        order = jnp.argsort(dE_clean)
        dE_s = dE_clean[order]
        w_s = w[order]
        cdf = jnp.cumsum(w_s)
        cdf = cdf / jnp.maximum(cdf[-1], 1e-30)
        q10 = jnp.interp(0.10, cdf, dE_s)
        q90 = jnp.interp(0.90, cdf, dE_s)
        dE_c = jnp.clip(dE_clean, q10, q90)
        mu = jnp.sum(w * dE_c)
        var = jnp.sum(w * (dE_c - mu) ** 2)
        return jnp.sqrt(jnp.maximum(var, 1e-4))

    sk = jax.vmap(_robust_std)(dE_nexts, log_w_pres)  # (K,)
    s_all = jnp.concatenate([sk[0:1], sk], axis=0)  # (K+1,)

    # Clamp dynamic range of sqrt(V(beta)) so early spikes cannot starve late steps
    s_med = jnp.median(s_all)
    s_all = jnp.clip(s_all, 0.4 * s_med + 1e-3, 2.5 * s_med + 1e-3)

    # Cumulative thermodynamic length via trapezoidal rule
    db_old = jnp.diff(betas_old)
    d_len = 0.5 * (s_all[:-1] + s_all[1:]) * db_old
    cum_len = jnp.concatenate([jnp.zeros((1,), dtype=dtype), jnp.cumsum(d_len)])
    total_len = jnp.maximum(cum_len[-1], 1e-12)

    # Invert cum_len(beta) at uniform thermodynamic-length grid
    u_grid = jnp.linspace(0.0, total_len, k_steps + 1, dtype=dtype)
    betas_target = jnp.interp(u_grid, cum_len, betas_old)

    # EMA smoothing + strict monotone clamping with minimum step size
    betas_mix = (1.0 - ema) * betas_old + ema * betas_target
    db = jnp.maximum(jnp.diff(betas_mix), min_step_frac / float(k_steps))
    db = db / jnp.sum(db)
    betas_new = jnp.concatenate([jnp.zeros((1,), dtype=dtype), jnp.cumsum(db)])
    return betas_new.at[-1].set(1.0)


def _build_alpha_schedule(
    k_steps: int,
    alpha_start: float | jax.Array,
    alpha_end: float | jax.Array,
    dtype: Any = jnp.float64,
) -> jax.Array:
    """Smooth cosine ramp from alpha_start (early exploration) to alpha_end (late settling).

    Reaches alpha_end by 85% of the bridge so the final steps settle cleanly at
    exact Gaussian (alpha_k = 2.0) on light-tailed targets or at alpha_end ~ 1.65
    on heavy-tailed targets.
    """
    s = jnp.linspace(0.0, 1.0, k_steps, dtype=dtype)
    u = jnp.clip(s / 0.85, 0.0, 1.0)
    ramp = 0.5 * (1.0 - jnp.cos(jnp.pi * u))
    alphas = alpha_start + (alpha_end - alpha_start) * ramp
    return jnp.where(alphas >= 1.995, 2.0, alphas)


@jax.jit
def _estimate_pilot_alpha_end(
    x_term: jax.Array,  # (N, d)
    lw_term: jax.Array,  # (N,)
    mu_term: jax.Array,  # (d,)
    L_inv_term: jax.Array,  # (d, d)
    alpha_end_light: float = 2.0,
    alpha_end_heavy: float = 1.65,
) -> tuple[jax.Array, jax.Array]:
    """Pilot radial tail diagnostic mapping heavy-tailedness -> terminal alpha_K.

    Computes the weighted 95th-to-50th percentile ratio of whitened radii
    normalized by the exact d-dimensional Gaussian reference ratio (Wilson-Hilferty).
    Light-tailed targets yield tau_tail <= 1.25 (alpha_K -> 2.0); heavy-tailed
    Student-t / funnel targets yield tau_tail >= 1.85 (alpha_K -> 1.65).
    """
    d = float(x_term.shape[-1])
    w = jax.nn.softmax(lw_term)
    r = jnp.linalg.norm((x_term - mu_term[None, :]) @ L_inv_term.T, axis=-1)
    order = jnp.argsort(r)
    r_s = r[order]
    w_s = w[order]
    cdf = jnp.cumsum(w_s)
    cdf = cdf / jnp.maximum(cdf[-1], 1e-30)
    q50 = jnp.interp(0.50, cdf, r_s)
    q95 = jnp.interp(0.95, cdf, r_s)

    c_d = 1.0 - 2.0 / (9.0 * d)
    s_d = jnp.sqrt(2.0 / (9.0 * d))
    rho_gauss = ((c_d + 1.6448536 * s_d) / c_d) ** 1.5
    tau_tail = (q95 / jnp.maximum(q50, 1e-6)) / rho_gauss

    heavy_frac = jnp.clip((tau_tail - 1.25) / 0.60, 0.0, 1.0)
    alpha_end = (1.0 - heavy_frac) * alpha_end_light + heavy_frac * alpha_end_heavy
    return alpha_end, tau_tail


@jax.jit
def _adapt_base_distribution(
    x_term: jax.Array,  # (N, d)
    lw_term: jax.Array,  # (N,)
    old_mu0: jax.Array,  # (d,)
    old_L0: jax.Array,  # (d, d)
    inflate: float = 1.25,
    ema: float = 0.5,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Adapt and inflate the Student-t base (mu0, L0) from the pilot cloud.

    Tempering pilot log-weights by max(1, std(lw)/2) prevents early weight
    collapse from shrinking p0 onto a single mode, while inflating the
    Cholesky scale by `inflate` (1.25x) guarantees tail dominance over the
    target core and modes.
    """
    dtype = x_term.dtype
    d = x_term.shape[-1]
    eye = jnp.eye(d, dtype=dtype)

    lw_centered = lw_term - jnp.max(lw_term)
    temp = jnp.maximum(1.0, jnp.std(lw_centered) / 2.0)
    w = jax.nn.softmax(lw_centered / temp)

    mu = jnp.sum(w[:, None] * x_term, axis=0)
    diff = x_term - mu[None, :]
    dist = jnp.linalg.norm(diff, axis=-1, keepdims=True)
    huber = jnp.minimum(1.0, 16.0 / jnp.maximum(dist, 1e-6))
    diff_r = diff * huber
    cov = jnp.einsum("n,ni,nj->ij", w, diff_r, diff_r)
    cov = 0.5 * (cov + cov.T) + 0.1 * eye

    eigvals, eigvecs = jnp.linalg.eigh(cov)
    eigvals_infl = jnp.clip(eigvals * (inflate**2), 0.25, 36.0)
    C0 = (eigvecs * eigvals_infl[None, :]) @ eigvecs.T
    C0 = 0.5 * (C0 + C0.T) + 1e-5 * eye
    L0_new = jnp.linalg.cholesky(C0)

    mu0_next = (1.0 - ema) * old_mu0 + ema * mu
    L0_next = (1.0 - ema) * old_L0 + ema * L0_new
    L0_inv_next = jnp.linalg.inv(L0_next)
    log_det_L0_next = jnp.sum(jnp.log(jnp.maximum(jnp.diag(L0_next), 1e-12)))
    return mu0_next, L0_next, L0_inv_next, log_det_L0_next


def plan_hypertransport(
    target_log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    plan_key: jax.Array,
    k_steps: int = 16,
    n_plan_particles: int = 128,
    n_plan_iters: int = 8,
    base_df: float = 2.5,
    base_scale: float = 1.8,
    use_gaussian_base: bool = False,
    use_adaptive_base: bool = False,
    base_inflate: float = 1.25,
    levy_alpha: float = 1.75,
    use_dynamic_alpha: bool = False,
    alpha_start: float = 1.45,
    alpha_end_light: float = 2.0,
    alpha_end_heavy: float = 1.65,
    use_adaptive_beta: bool = False,
    use_antithetic: bool = False,
    use_proportional_wfr: bool = False,
    tau_cap: float = 15.0,
    tame_kappa: float = 0.35,
    use_curl: bool = True,
    use_wfr: bool = True,
    use_matrix_sl: bool = True,
    wfr_ess_thresh: float = 0.65,
    wfr_strength: float = 0.55,
    wfr_max_strength: float = 0.75,
    curl_rank: int = 6,
    hidden: int = 24,
    lr: float = 2e-2,
    lambda_curv: float = 1e-2,
    use_laplace_precond: bool = False,
    laplace_restarts: int = 3,
    laplace_init_scale: float = 0.5,
    laplace_eig_min: float = 1e-10,
    laplace_eig_max: float = 1e6,
) -> FrozenHyperTransport:
    """Phase 1 (uses plan_key ONLY): adapt controls and freeze the transport plan.

    Jointly adapts:
    - Optional frozen Phase-1 Laplace affine preconditioning (MAP + inverse-Hessian
      Cholesky) mapping the bridge into whitened coordinates with exact Jacobian
    - Optional tail-dominant Student-t base calibration (mu0, L0, base_df, tau_cap)
    - Optional Fisher-Rao / thermodynamic-length annealing schedule beta_{0:K}
    - Optional pilot-tail-adapted dynamic Levy-to-Gaussian schedule alpha_{1:K}
    - Anisotropic Matrix-SL covariance controls C_k = L_k L_k^T
    - Drift + low-rank skew-symmetric curl-gauge fields via detached zero-BPTT
      Log-Variance + Curvature loss with Adam
    - Frozen partial WFR birth-death cloning schedule lambda_{1:K} (binary or
      proportional to pilot ESS deficit)
    """
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    eye = jnp.eye(dim, dtype=dtype)
    if use_laplace_precond:
        k_lap, plan_key = jax.random.split(plan_key)
        precond_mu, precond_L, precond_log_det, _ = fit_laplace_preconditioner(
            target_log_prob,
            dim,
            k_lap,
            n_restarts=laplace_restarts,
            init_scale=laplace_init_scale,
            eig_min=laplace_eig_min,
            eig_max=laplace_eig_max,
        )
    else:
        precond_mu = jnp.zeros((dim,), dtype=dtype)
        precond_L = eye
        precond_log_det = jnp.asarray(0.0, dtype=dtype)

    k_p, k_loop = jax.random.split(plan_key)
    target_vg = _get_target_vg(target_log_prob)
    betas = jnp.linspace(0.0, 1.0, k_steps + 1, dtype=dtype) ** 1.5
    dts = jnp.full((k_steps,), 1.0 / k_steps, dtype=dtype)
    if use_dynamic_alpha:
        alpha_end_cur = jnp.asarray(alpha_end_light, dtype=dtype)
        alphas = _build_alpha_schedule(k_steps, alpha_start, alpha_end_cur, dtype=dtype)
    else:
        alpha_end_cur = jnp.asarray(levy_alpha, dtype=dtype)
        alphas = jnp.full((k_steps,), levy_alpha, dtype=dtype)
    base_df_cur = jnp.asarray(base_df, dtype=dtype)
    tau_cap_cur = jnp.asarray(tau_cap, dtype=dtype)

    params = init_ctrl_params(
        k_p, k_steps, dim, hidden=hidden, curl_rank=curl_rank, dtype=dtype
    )
    m_adam = jax.tree.map(jnp.zeros_like, params)
    v_adam = jax.tree.map(jnp.zeros_like, params)
    adam_step = 0

    plan = FrozenHyperTransport(
        mu0=jnp.zeros((dim,), dtype=dtype),
        L0=eye * base_scale,
        L0_inv=eye * (1.0 / base_scale),
        log_det_L0=jnp.asarray(dim * jnp.log(base_scale), dtype=dtype),
        base_df=base_df_cur,
        use_gaussian_base=jnp.asarray(use_gaussian_base, dtype=jnp.bool_),
        tau_cap=tau_cap_cur,
        use_antithetic=jnp.asarray(use_antithetic, dtype=jnp.bool_),
        tame_kappa=tame_kappa,
        betas=betas,
        dts=dts,
        alphas=alphas,
        Ls=jnp.broadcast_to(eye * base_scale, (k_steps, dim, dim)),
        L_invs=jnp.broadcast_to(eye * (1.0 / base_scale), (k_steps, dim, dim)),
        mus=jnp.zeros((k_steps, dim), dtype=dtype),
        wfr_lambdas=jnp.zeros((k_steps,), dtype=dtype),
        curl_scale=jnp.asarray(1.0 if use_curl else 0.0, dtype=dtype),
        ctrl_params=params,
        precond_mu=precond_mu,
        precond_L=precond_L,
        precond_log_det=precond_log_det,
        has_precond=bool(use_laplace_precond),
    )

    boosts = jnp.linspace(1.12, 1.0, k_steps, dtype=dtype)
    iter_keys = jax.random.split(k_loop, n_plan_iters)
    sched_freeze_iter = max(1, n_plan_iters // 2)

    for it in range(n_plan_iters):
        out = _run_bridge_scan_jit(target_vg, plan, iter_keys[it], n_plan_particles, True)
        n_nonfinite_plan = int(out["n_nonfinite_lp"])
        if n_nonfinite_plan > 0 or not bool(jnp.isfinite(out["log_z_hat"])):
            raise FloatingPointError(
                f"Phase 1 (plan iter {it}) encountered nonfinite target evaluation "
                f"(n_nonfinite_lp={n_nonfinite_plan}, log_z_hat={float(out['log_z_hat'])}). "
                "Finite-K guarantees require a finite, strictly positive target density on R^d."
            )
        trace = jax.lax.stop_gradient(out["aux"])
        dE_0 = jax.lax.stop_gradient(out["dE_0"])
        x_nexts, ess_fracs, log_w_pres, dE_nexts = trace[1], trace[7], trace[8], trace[9]

        # 1. Update anisotropic Matrix SL controls C_k along the bridge
        if use_matrix_sl:
            mus_next, Ls_next, Linvs_next = _adapt_all_covs(
                x_nexts, log_w_pres, boosts, plan.mus, plan.Ls
            )
        else:
            mus_next, Ls_next, Linvs_next = plan.mus, plan.Ls, plan.L_invs

        # 2. Adapt base (mu0, L0, base_df, tau_cap), Fisher-Rao beta_k, and dynamic
        #    alpha_k during first half of planning, then freeze them so drift/curl/
        #    Matrix-SL/WFR converge on the exact final base & grid.
        if use_adaptive_base and (not use_gaussian_base) and it < sched_freeze_iter:
            mu0_next, L0_next, L0_inv_next, log_det_L0_next = _adapt_base_distribution(
                x_nexts[-1],
                log_w_pres[-1],
                plan.mu0,
                plan.L0,
                inflate=base_inflate,
            )
        else:
            mu0_next, L0_next, L0_inv_next, log_det_L0_next = (
                plan.mu0,
                plan.L0,
                plan.L0_inv,
                plan.log_det_L0,
            )

        if use_adaptive_beta and it < sched_freeze_iter:
            betas_next = _adapt_fisher_rao_betas(
                plan.betas, dE_0, dE_nexts, log_w_pres
            )
        else:
            betas_next = plan.betas

        if (use_dynamic_alpha or use_adaptive_base) and it < sched_freeze_iter:
            alpha_end_est, tau_tail = _estimate_pilot_alpha_end(
                x_nexts[-1],
                log_w_pres[-1],
                mus_next[-1],
                Linvs_next[-1],
                alpha_end_light=alpha_end_light,
                alpha_end_heavy=alpha_end_heavy,
            )
            heavy_frac = jnp.clip((tau_tail - 1.25) / 0.60, 0.0, 1.0)
            if use_dynamic_alpha:
                alpha_end_cur = 0.4 * alpha_end_cur + 0.6 * alpha_end_est
                alphas_next = _build_alpha_schedule(
                    k_steps, alpha_start, alpha_end_cur, dtype=dtype
                )
            else:
                alphas_next = plan.alphas

            if use_adaptive_base and (not use_gaussian_base):
                # Tail-dominant finite-variance Student-t base df (2.2 on heavy-tailed,
                # 3.5 on light-tailed) and tail-safe subordinator tempering (3.5 to 6.0)
                df_target = 3.5 - 1.3 * heavy_frac
                cap_target = 6.0 - 2.5 * heavy_frac
                base_df_cur = 0.4 * base_df_cur + 0.6 * df_target
                tau_cap_cur = 0.4 * tau_cap_cur + 0.6 * cap_target
        else:
            alphas_next = plan.alphas

        # 3. Freeze partial WFR cloning schedule (never on last step)
        if use_wfr:
            if use_proportional_wfr:
                deficit = jnp.clip(
                    (wfr_ess_thresh - ess_fracs) / jnp.maximum(wfr_ess_thresh, 1e-6),
                    0.0,
                    1.0,
                )
                lam_raw = wfr_max_strength * (deficit**0.75)
                lam_raw = jnp.where(lam_raw < 0.05, 0.0, lam_raw).at[-1].set(0.0)
                if it >= sched_freeze_iter:
                    wfr_lams = 0.5 * plan.wfr_lambdas + 0.5 * lam_raw
                else:
                    wfr_lams = lam_raw
                wfr_lams = (
                    jnp.where(wfr_lams < 0.05, 0.0, wfr_lams)
                    .astype(dtype)
                    .at[-1]
                    .set(0.0)
                )
            else:
                wfr_lams = (
                    jnp.where(ess_fracs < wfr_ess_thresh, wfr_strength, 0.0)
                    .astype(dtype)
                    .at[-1]
                    .set(0.0)
                )
        else:
            wfr_lams = jnp.zeros((k_steps,), dtype=dtype)

        # 4. 4 cheap zero-BPTT Adam updates on drift + curl-gauge parameters
        params = plan.ctrl_params
        for _ in range(4):
            adam_step += 1
            grads = _grad_lv_curv_loss_jit(
                params, trace, plan, k_steps, use_wfr, lambda_curv
            )
            grads = jax.tree.map(
                lambda g: jnp.where(jnp.isfinite(g), jnp.clip(g, -5.0, 5.0), 0.0),
                grads,
            )
            m_adam = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m_adam, grads)
            v_adam = jax.tree.map(lambda v, g: 0.99 * v + 0.01 * (g * g), v_adam, grads)
            bc1 = 1.0 - 0.9**adam_step
            bc2 = 1.0 - 0.99**adam_step
            params = jax.tree.map(
                lambda p, m, v: p - lr * (m / bc1) / (jnp.sqrt(v / bc2) + 1e-8),
                params,
                m_adam,
                v_adam,
            )

        plan = FrozenHyperTransport(
            mu0=mu0_next,
            L0=L0_next,
            L0_inv=L0_inv_next,
            log_det_L0=log_det_L0_next,
            base_df=base_df_cur,
            use_gaussian_base=plan.use_gaussian_base,
            tau_cap=tau_cap_cur,
            use_antithetic=plan.use_antithetic,
            tame_kappa=plan.tame_kappa,
            betas=betas_next,
            dts=plan.dts,
            alphas=alphas_next,
            Ls=Ls_next,
            L_invs=Linvs_next,
            mus=mus_next,
            wfr_lambdas=wfr_lams,
            curl_scale=plan.curl_scale,
            ctrl_params=params,
            precond_mu=plan.precond_mu,
            precond_L=plan.precond_L,
            precond_log_det=plan.precond_log_det,
            has_precond=plan.has_precond,
        )

    return plan


def execute_hypertransport(
    target_log_prob: Callable[[jax.Array], jax.Array],
    plan: FrozenHyperTransport,
    exec_key: jax.Array,
    n_particles: int = 1024,
) -> tuple[jax.Array, jax.Array, float, dict[str, Any]]:
    """Phase 2 (uses exec_key ONLY): strictly frozen execution.

    Guarantees E[exp(log_z_hat)] == Z for every finite n_particles (even N under
    antithetic coupling) for the true unclipped target log-density. When
    `plan.has_precond` is True, terminal particles are mapped back to original
    x-space via `x = precond_mu + precond_L @ z` while `log_z_hat` and
    `log_w_norm` remain exact for the original target density via change of
    variables.
    """
    target_vg = _get_target_vg(target_log_prob)
    out = _run_bridge_scan_jit(target_vg, plan, exec_key, n_particles, False)
    log_w_norm = out["log_w_norm"]
    log_z_hat = float(out["log_z_hat"])
    ess_fracs, log_w_pres, log_gs = out["aux"]
    anc_idx = out["anc_idx"]
    n_unique_ancestors = int(jnp.sum(jnp.bincount(anc_idx, length=n_particles) > 0))
    n_nonfinite_lp = int(out["n_nonfinite_lp"])
    n_grad_clipped = int(out["n_grad_clipped"])
    if (
        n_nonfinite_lp > 0
        or not bool(jnp.isfinite(out["log_z_hat"]))
        or not bool(jnp.all(jnp.isfinite(log_w_norm)))
    ):
        raise FloatingPointError(
            f"Phase 2 encountered nonfinite target evaluation "
            f"(n_nonfinite_lp={n_nonfinite_lp}, log_z_hat={log_z_hat}). "
            "Finite-K guarantees require a finite, strictly positive target density on R^d."
        )
    ess = float(1.0 / jnp.sum(jnp.exp(2.0 * log_w_norm)))
    draws = (
        plan.precond_mu[None, :] + out["draws"] @ plan.precond_L.T
        if plan.has_precond
        else out["draws"]
    )
    return (
        draws,
        log_w_norm,
        log_z_hat,
        {
            "ess": ess,
            "ess_ratio": ess / float(n_particles),
            "min_step_ess_ratio": float(jnp.min(ess_fracs)),
            "n_wfr_clones": float(jnp.sum(plan.wfr_lambdas > 0.0)),
            "n_unique_ancestors": n_unique_ancestors,
            "ancestor_survival_frac": n_unique_ancestors / float(n_particles),
            "n_nonfinite_lp": n_nonfinite_lp,
            "n_grad_clipped": n_grad_clipped,
            "log_w_pres": log_w_pres,
            "log_gs": log_gs,
            "alpha_start": float(plan.alphas[0]),
            "alpha_end": float(plan.alphas[-1]),
            "beta_mid": float(plan.betas[plan.betas.shape[0] // 2]),
            "base_df": float(plan.base_df),
            "tau_cap": float(plan.tau_cap),
            "has_precond": plan.has_precond,
        },
    )
