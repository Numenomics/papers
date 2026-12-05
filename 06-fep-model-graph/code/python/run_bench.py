"""Benchmark suite for Paper 6: FEP-Style Cycle-Closure Perturbation Graphs.

Evaluates:
1. 16-model Bayesian multi-model family with exact analytical log-evidences:
   every model combines a shared 10-dimensional non-Gaussian latent block
   (coupled Rosenbrock/banana geometry, matching harlequin/shared/targets.py)
   with varying nested and non-nested Bayesian regression covariates,
   interaction terms, quadratic basis terms, and prior specifications
   (including a shifted-mean informative prior that exercises Tier C SMC).
   Compares:
     - FEP Cycle-Closure Graph (2-connected + 3-tier router + GLS Laplacian)
     - Spanning-Tree-Only Perturbation Graph (ablation without cycle chords)
     - Independent Tempered SMC per model (matched evaluation budget)
     - Independent Bridge Sampling per model (matched evaluation budget)
2. Synthetic silent mode-drop corruption stress test measuring global
   cycle-closure alarm recall, false-positive rate, and exact Sherman-Morrison
   leave-one-edge-out (LOEO) blame localization accuracy.

Outputs:
  - results/bench_results.csv
  - results/fault_localization.csv
  - results/bench_summary.json
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from scipy import stats

PAPER_ROOT = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_ROOT.parent / "shared" / "python"
sys.path.insert(0, str(PAPER_ROOT / "code" / "python"))
sys.path.insert(0, str(SHARED_PY))

from bench_bridge import write_results_csv, write_results_json
from model_fep_graph import (
    ModelSpec,
    execute_frozen_fep_graph,
    plan_and_refine_fep_graph,
    solve_cycle_closure_laplacian,
)


# =============================================================================
# 1. Exact Analytical 16-Model Family (Shared 10D Rosenbrock + Regression)
# =============================================================================

SHARED_DIM = 10
ROSEN_B = 6.0
ROSEN_SQRT_B = float(np.sqrt(ROSEN_B))
ROSEN_PAIR_LOG_NORM = float(
    -0.5 * np.log(2.0 * np.pi) + 0.5 * np.log(ROSEN_B) - 0.5 * np.log(2.0 * np.pi)
)


def _rosenbrock_log_prob(u: jax.Array) -> jax.Array:
    """Exact normalized 10D Rosenbrock/banana density (log Z = 0 identically)."""
    x_even = u[0::2]
    x_odd = u[1::2]
    lp = -0.5 * (x_even - 1.0) ** 2 - 0.5 * ROSEN_B * (x_odd - x_even**2) ** 2 + ROSEN_PAIR_LOG_NORM
    return jnp.sum(lp)


def _rosenbrock_log_prob_batch(u: jax.Array) -> jax.Array:
    x_even = u[:, 0::2]
    x_odd = u[:, 1::2]
    lp = -0.5 * (x_even - 1.0) ** 2 - 0.5 * ROSEN_B * (x_odd - x_even**2) ** 2 + ROSEN_PAIR_LOG_NORM
    return jnp.sum(lp, axis=-1)


def _sample_rosenbrock(key: jax.Array, n: int) -> jax.Array:
    k1, k2 = jax.random.split(key)
    pairs = SHARED_DIM // 2
    x_even = 1.0 + jax.random.normal(k1, (n, pairs), dtype=jnp.float64)
    x_odd = x_even**2 + (1.0 / ROSEN_SQRT_B) * jax.random.normal(k2, (n, pairs), dtype=jnp.float64)
    out = jnp.empty((n, SHARED_DIM), dtype=jnp.float64)
    out = out.at[:, 0::2].set(x_even)
    out = out.at[:, 1::2].set(x_odd)
    return out


@dataclass(frozen=True)
class ExactHybridModel:
    """Model combining shared 10D non-Gaussian block u with exact Bayesian regression beta."""

    spec: ModelSpec
    true_log_z: float
    beta_mean: np.ndarray
    beta_chol: np.ndarray
    beta_prior_mean: np.ndarray
    beta_prior_std: np.ndarray
    X_j: jax.Array
    y_j: jax.Array
    beta_prior_mean_j: jax.Array
    beta_prior_var_j: jax.Array
    beta_prior_const: float
    inv_sig2: float
    lik_const: float


def build_16_model_family(data_seed: int = 2026) -> list[ExactHybridModel]:
    """Construct 16 nested, non-nested, interaction, and prior-shifted Bayesian models."""
    rng = np.random.default_rng(data_seed)
    n_obs = 120
    sigma_y = 0.85

    X_raw = rng.normal(0.0, 1.0, size=(n_obs, 4))
    X_raw[:, 1] = 0.55 * X_raw[:, 0] + np.sqrt(1.0 - 0.55**2) * X_raw[:, 1]
    X_raw[:, 3] = -0.45 * X_raw[:, 2] + np.sqrt(1.0 - 0.45**2) * X_raw[:, 3]
    X_raw = (X_raw - X_raw.mean(axis=0)) / (X_raw.std(axis=0) + 1e-8)

    x1, x2, x3, x4 = X_raw[:, 0], X_raw[:, 1], X_raw[:, 2], X_raw[:, 3]
    x12 = (x1 * x2 - np.mean(x1 * x2)) / (np.std(x1 * x2) + 1e-8)
    x34 = (x3 * x4 - np.mean(x3 * x4)) / (np.std(x3 * x4) + 1e-8)
    x1sq = (x1**2 - np.mean(x1**2)) / (np.std(x1**2) + 1e-8)
    x2sq = (x2**2 - np.mean(x2**2)) / (np.std(x2**2) + 1e-8)

    y_np = (
        0.5
        + 0.70 * x1
        - 0.45 * x2
        + 0.32 * x3
        + 0.28 * x12
        + rng.normal(0.0, sigma_y, size=n_obs)
    )

    feature_bank: dict[str, np.ndarray] = {
        "b0": np.ones(n_obs, dtype=np.float64),
        "b_x1": x1,
        "b_x2": x2,
        "b_x3": x3,
        "b_x4": x4,
        "b_x12": x12,
        "b_x34": x34,
        "b_x1sq": x1sq,
        "b_x2sq": x2sq,
    }
    shared_names = tuple(f"u_{g}" for g in range(SHARED_DIM))

    # (name, fixed_effect_names, prior_std, prior_mean_shift)
    model_defs: list[tuple[str, tuple[str, ...], float, float]] = [
        ("M01_base", ("b0",), 1.5, 0.0),
        ("M02_x1", ("b0", "b_x1"), 1.5, 0.0),
        ("M03_x1_x2", ("b0", "b_x1", "b_x2"), 1.5, 0.0),
        ("M04_x1_x2_x3", ("b0", "b_x1", "b_x2", "b_x3"), 1.5, 0.0),
        ("M05_all_lin", ("b0", "b_x1", "b_x2", "b_x3", "b_x4"), 1.5, 0.0),
        ("M06_x12_int", ("b0", "b_x1", "b_x2", "b_x12"), 1.5, 0.0),
        ("M07_x123_int", ("b0", "b_x1", "b_x2", "b_x3", "b_x12"), 1.5, 0.0),
        ("M08_full_int", ("b0", "b_x1", "b_x2", "b_x3", "b_x4", "b_x12", "b_x34"), 1.5, 0.0),
        ("M09_quad_x1", ("b0", "b_x1", "b_x2", "b_x1sq"), 1.5, 0.0),
        ("M10_quad_12", ("b0", "b_x1", "b_x2", "b_x1sq", "b_x2sq"), 1.5, 0.0),
        ("M11_quad_int", ("b0", "b_x1", "b_x2", "b_x3", "b_x12", "b_x1sq"), 1.5, 0.0),
        ("M12_x34_only", ("b0", "b_x3", "b_x4", "b_x34"), 1.5, 0.0),
        ("M13_tight_lin", ("b0", "b_x1", "b_x2", "b_x3"), 0.4, 0.0),
        ("M14_tight_int", ("b0", "b_x1", "b_x2", "b_x3", "b_x12"), 0.4, 0.0),
        ("M15_wide_int", ("b0", "b_x1", "b_x2", "b_x3", "b_x12"), 3.5, 0.0),
        ("M16_shifted_prior", ("b0", "b_x1", "b_x2", "b_x3", "b_x12"), 0.12, 0.85),
    ]

    y_j = jnp.asarray(y_np, dtype=jnp.float64)
    inv_sig2 = 1.0 / (sigma_y**2)
    lik_const = float(-0.5 * n_obs * np.log(2.0 * np.pi * sigma_y**2))

    out: list[ExactHybridModel] = []
    for name, fixed_names, beta_std, beta_mu0 in model_defs:
        param_names = shared_names + fixed_names
        X_np = np.column_stack([feature_bank[f] for f in fixed_names])
        d_beta = X_np.shape[1]

        prior_mean_np = np.full(d_beta, beta_mu0, dtype=np.float64)
        prior_std_np = np.full(d_beta, beta_std, dtype=np.float64)
        prior_var_np = prior_std_np**2
        prec0 = np.diag(1.0 / prior_var_np)
        prec_post = prec0 + inv_sig2 * (X_np.T @ X_np)
        cov_post = np.linalg.inv(prec_post)
        cov_post = 0.5 * (cov_post + cov_post.T)
        chol_post = np.linalg.cholesky(cov_post)
        mu_post = cov_post @ (prec0 @ prior_mean_np + inv_sig2 * (X_np.T @ y_np))

        # Exact marginal likelihood: y ~ N(X @ prior_mean, sigma_y^2 I + X diag(prior_var) X^T)
        y_centered = y_np - X_np @ prior_mean_np
        cov_y = (sigma_y**2) * np.eye(n_obs) + (X_np * prior_var_np[None, :]) @ X_np.T
        sign, logdet_y = np.linalg.slogdet(cov_y)
        assert sign > 0
        quad_y = float(y_centered @ np.linalg.solve(cov_y, y_centered))
        true_log_z = float(-0.5 * (n_obs * np.log(2.0 * np.pi) + logdet_y + quad_y))

        X_j = jnp.asarray(X_np, dtype=jnp.float64)
        prior_mean_j = jnp.asarray(prior_mean_np, dtype=jnp.float64)
        prior_var_j = jnp.asarray(prior_var_np, dtype=jnp.float64)
        prior_const = float(-0.5 * np.sum(np.log(2.0 * np.pi * prior_var_np)))

        def _make_log_prob(X_mat=X_j, pm=prior_mean_j, pv=prior_var_j, p_const=prior_const):
            def log_prob(theta: jax.Array) -> jax.Array:
                u = theta[:SHARED_DIM]
                beta = theta[SHARED_DIM:]
                lp_u = _rosenbrock_log_prob(u)
                lp_b = p_const - 0.5 * jnp.sum(((beta - pm) ** 2) / pv)
                resid = y_j - X_mat @ beta
                ll = lik_const - 0.5 * inv_sig2 * jnp.sum(resid**2)
                return lp_u + lp_b + ll

            return log_prob

        spec = ModelSpec(name=name, param_names=param_names, log_prob=_make_log_prob())
        out.append(
            ExactHybridModel(
                spec=spec,
                true_log_z=true_log_z,
                beta_mean=mu_post,
                beta_chol=chol_post,
                beta_prior_mean=prior_mean_np,
                beta_prior_std=prior_std_np,
                X_j=X_j,
                y_j=y_j,
                beta_prior_mean_j=prior_mean_j,
                beta_prior_var_j=prior_var_j,
                beta_prior_const=prior_const,
                inv_sig2=inv_sig2,
                lik_const=lik_const,
            )
        )
    return out


def sample_exact_posteriors(
    family: list[ExactHybridModel], n_draws: int, key: jax.Array
) -> list[jax.Array]:
    """Draw exact posterior samples for each model in the family."""
    keys = jax.random.split(key, len(family))
    draws: list[jax.Array] = []
    for m, k in zip(family, keys):
        ku, kb = jax.random.split(k)
        u = _sample_rosenbrock(ku, n_draws)
        z = jax.random.normal(kb, (n_draws, len(m.beta_mean)), dtype=jnp.float64)
        mu = jnp.asarray(m.beta_mean, dtype=jnp.float64)
        chol = jnp.asarray(m.beta_chol, dtype=jnp.float64)
        beta = mu[None, :] + z @ chol.T
        draws.append(jnp.concatenate([u, beta], axis=-1))
    return draws


# =============================================================================
# 2. Competing Baselines (Top-Level JIT for Fast CPU Execution)
# =============================================================================


@partial(jax.jit, static_argnames=("n_prop_draws",))
def _single_model_bridge_jit(
    p_d: jax.Array,
    e_d: jax.Array,
    X_j: jax.Array,
    y_j: jax.Array,
    beta_prior_mean_j: jax.Array,
    beta_prior_var_j: jax.Array,
    beta_prior_const: float,
    inv_sig2: float,
    lik_const: float,
    key: jax.Array,
    n_prop_draws: int,
) -> jax.Array:
    d = p_d.shape[1]
    mu = jnp.mean(p_d, axis=0)
    centered = p_d - mu[None, :]
    cov = (centered.T @ centered) / max(p_d.shape[0] - 1, 1)
    cov = 0.5 * (cov + cov.T) * 1.15 + 1e-4 * jnp.eye(d, dtype=jnp.float64)
    L = jnp.linalg.cholesky(cov)
    L_inv = jnp.linalg.inv(L)
    log_det_L = jnp.sum(jnp.log(jnp.diag(L)))
    prop_const = -0.5 * d * jnp.log(2.0 * jnp.pi) - log_det_L

    prop_samples = mu[None, :] + jax.random.normal(key, (n_prop_draws, d), dtype=jnp.float64) @ L.T

    def _log_q(xs: jax.Array) -> jax.Array:
        z = (xs - mu[None, :]) @ L_inv.T
        return prop_const - 0.5 * jnp.sum(z**2, axis=-1)

    def _log_p(xs: jax.Array) -> jax.Array:
        lp_u = _rosenbrock_log_prob_batch(xs[:, :SHARED_DIM])
        beta = xs[:, SHARED_DIM:]
        lp_b = beta_prior_const - 0.5 * jnp.sum(((beta - beta_prior_mean_j[None, :]) ** 2) / beta_prior_var_j[None, :], axis=-1)
        resid = y_j[None, :] - beta @ X_j.T
        ll = lik_const - 0.5 * inv_sig2 * jnp.sum(resid**2, axis=-1)
        return lp_u + lp_b + ll

    l_prop = _log_p(prop_samples) - _log_q(prop_samples)
    l_post = _log_p(e_d) - _log_q(e_d)

    n1, n2 = n_prop_draws, e_d.shape[0]
    log_s1 = jnp.log(n1 / (n1 + n2))
    log_s2 = jnp.log(n2 / (n1 + n2))
    r0 = 0.5 * (jnp.median(l_prop) + jnp.median(l_post))

    def _step(_, r):
        log_f1 = -jnp.logaddexp(log_s1 + r - l_prop, log_s2)
        log_f2 = -jnp.logaddexp(log_s1, log_s2 + l_post - r)
        num = logsumexp(log_f1) - jnp.log(n1)
        den = logsumexp(log_f2) - jnp.log(n2)
        return r + (num - den)

    return jax.lax.fori_loop(0, 35, _step, r0)


def run_independent_bridge_sampling(
    family: list[ExactHybridModel],
    pilot_draws: list[jax.Array],
    exec_draws: list[jax.Array],
    exec_key: jax.Array,
    n_prop_draws: int,
) -> tuple[np.ndarray, int]:
    """Independent per-model Meng-Wong bridge sampling against a fitted Gaussian proposal."""
    keys = jax.random.split(exec_key, len(family))
    log_zs = np.zeros(len(family), dtype=np.float64)
    total_evals = 0

    for idx, (m, p_d, e_d, k) in enumerate(zip(family, pilot_draws, exec_draws, keys)):
        r_hat = _single_model_bridge_jit(
            p_d,
            e_d,
            m.X_j,
            m.y_j,
            m.beta_prior_mean_j,
            m.beta_prior_var_j,
            m.beta_prior_const,
            m.inv_sig2,
            m.lik_const,
            k,
            n_prop_draws=n_prop_draws,
        )
        log_zs[idx] = float(r_hat)
        total_evals += e_d.shape[0] + n_prop_draws

    return log_zs, total_evals


@partial(jax.jit, static_argnames=("n_betas", "n_rejuv"))
def _run_hybrid_tempered_smc_jit(
    X_j: jax.Array,
    y_j: jax.Array,
    beta_prior_mean_j: jax.Array,
    beta_prior_var_j: jax.Array,
    beta_prior_const: float,
    inv_sig2: float,
    lik_const: float,
    x0: jax.Array,
    run_key: jax.Array,
    n_betas: int = 24,
    n_rejuv: int = 4,
) -> jax.Array:
    """Tempered SMC from a centered Gaussian reference on u and prior on beta -> target."""
    n_particles, d = x0.shape
    betas = jnp.linspace(0.0, 1.0, n_betas + 1, dtype=jnp.float64) ** 2.2
    ref_u_mu = jnp.array([1.0, 2.0] * (SHARED_DIM // 2), dtype=jnp.float64)
    ref_u_var = jnp.array([1.5**2, 2.5**2] * (SHARED_DIM // 2), dtype=jnp.float64)
    ref_u_const = -0.5 * jnp.sum(jnp.log(2.0 * jnp.pi * ref_u_var))

    def _log_ref(xs: jax.Array) -> jax.Array:
        u = xs[:, :SHARED_DIM]
        b = xs[:, SHARED_DIM:]
        lp_u = ref_u_const - 0.5 * jnp.sum(((u - ref_u_mu[None, :]) ** 2) / ref_u_var[None, :], axis=-1)
        lp_b = beta_prior_const - 0.5 * jnp.sum(((b - beta_prior_mean_j[None, :]) ** 2) / beta_prior_var_j[None, :], axis=-1)
        return lp_u + lp_b

    def _log_target(xs: jax.Array) -> jax.Array:
        u = xs[:, :SHARED_DIM]
        b = xs[:, SHARED_DIM:]
        lp_u = _rosenbrock_log_prob_batch(u)
        lp_b = beta_prior_const - 0.5 * jnp.sum(((b - beta_prior_mean_j[None, :]) ** 2) / beta_prior_var_j[None, :], axis=-1)
        resid = y_j[None, :] - b @ X_j.T
        ll = lik_const - 0.5 * inv_sig2 * jnp.sum(resid**2, axis=-1)
        return lp_u + lp_b + ll

    lr0 = _log_ref(x0)
    lt0 = _log_target(x0)
    step_keys = jax.random.split(run_key, n_betas)

    def _step(carry, inp):
        x, lr, lt, log_z = carry
        b_prev, b_next, sk = inp
        db = b_next - b_prev
        log_w = db * (lt - lr)
        log_z = log_z + (logsumexp(log_w) - jnp.log(n_particles))
        w_norm = jax.nn.softmax(log_w)

        k_res, k_mh = jax.random.split(sk)
        cdf = jnp.cumsum(w_norm)
        u_sys = (jax.random.uniform(k_res, dtype=jnp.float64) + jnp.arange(n_particles)) / n_particles
        anc = jnp.clip(jnp.searchsorted(cdf, u_sys), 0, n_particles - 1)
        x, lr, lt = x[anc], lr[anc], lt[anc]

        step_std = jnp.maximum(jnp.std(x, axis=0), 1e-3) * (0.45 / jnp.sqrt(max(d, 1)))

        def _rejuv(rcarry, rk):
            xr, lrr, ltr = rcarry
            k_prop, k_u = jax.random.split(rk)
            xp = xr + jax.random.normal(k_prop, xr.shape, dtype=jnp.float64) * step_std[None, :]
            lrp, ltp = _log_ref(xp), _log_target(xp)
            cur_t = (1.0 - b_next) * lrr + b_next * ltr
            prop_t = (1.0 - b_next) * lrp + b_next * ltp
            acc = jnp.log(jax.random.uniform(k_u, (n_particles,), dtype=jnp.float64)) < (prop_t - cur_t)
            return (
                jnp.where(acc[:, None], xp, xr),
                jnp.where(acc, lrp, lrr),
                jnp.where(acc, ltp, ltr),
            ), None

        (x, lr, lt), _ = jax.lax.scan(_rejuv, (x, lr, lt), jax.random.split(k_mh, n_rejuv))
        return (x, lr, lt, log_z), None

    (_, _, _, log_z_fin), _ = jax.lax.scan(
        _step,
        (x0, lr0, lt0, jnp.asarray(0.0, dtype=jnp.float64)),
        (betas[:-1], betas[1:], step_keys),
    )
    return log_z_fin


def run_independent_tempered_smc(
    family: list[ExactHybridModel],
    exec_key: jax.Array,
    n_particles: int,
    n_betas: int = 24,
    n_rejuv: int = 4,
) -> tuple[np.ndarray, int]:
    """Independent per-model Tempered SMC with power-spaced annealing schedule."""
    keys = jax.random.split(exec_key, len(family))
    log_zs = np.zeros(len(family), dtype=np.float64)
    total_evals = 0
    ref_u_mu = jnp.array([1.0, 2.0] * (SHARED_DIM // 2), dtype=jnp.float64)
    ref_u_std = jnp.array([1.5, 2.5] * (SHARED_DIM // 2), dtype=jnp.float64)

    for idx, (m, k) in enumerate(zip(family, keys)):
        k_u, k_b, k_run = jax.random.split(k, 3)
        u0 = ref_u_mu[None, :] + jax.random.normal(k_u, (n_particles, SHARED_DIM), dtype=jnp.float64) * ref_u_std[None, :]
        b_mu = jnp.asarray(m.beta_prior_mean, dtype=jnp.float64)
        b_std = jnp.asarray(m.beta_prior_std, dtype=jnp.float64)
        b0 = b_mu[None, :] + jax.random.normal(k_b, (n_particles, len(m.beta_mean)), dtype=jnp.float64) * b_std[None, :]
        x0 = jnp.concatenate([u0, b0], axis=-1)
        lz = _run_hybrid_tempered_smc_jit(
            m.X_j,
            m.y_j,
            m.beta_prior_mean_j,
            m.beta_prior_var_j,
            m.beta_prior_const,
            m.inv_sig2,
            m.lik_const,
            x0,
            k_run,
            n_betas=n_betas,
            n_rejuv=n_rejuv,
        )
        log_zs[idx] = float(lz)
        total_evals += n_particles * (1 + n_betas * n_rejuv)

    return log_zs, total_evals


# =============================================================================
# 3. Metrics: Pairwise Log-BF RMSE & Posterior Model Probability TVD
# =============================================================================


def evaluate_log_evidences(
    log_z_hat: np.ndarray, log_z_true: np.ndarray
) -> dict[str, float]:
    """Compute pairwise log-Bayes factor RMSE across all M*(M-1)/2 pairs and posterior TVD."""
    m = len(log_z_true)
    sq_errs = []
    abs_errs = []
    for i in range(m):
        for j in range(i + 1, m):
            d_hat = log_z_hat[j] - log_z_hat[i]
            d_true = log_z_true[j] - log_z_true[i]
            err = d_hat - d_true
            sq_errs.append(err**2)
            abs_errs.append(abs(err))

    p_hat = np.exp(log_z_hat - np.max(log_z_hat))
    p_hat /= np.sum(p_hat)
    p_true = np.exp(log_z_true - np.max(log_z_true))
    p_true /= np.sum(p_true)
    tvd = float(0.5 * np.sum(np.abs(p_hat - p_true)))

    return {
        "pairwise_bf_rmse": float(np.sqrt(np.mean(sq_errs))),
        "pairwise_bf_mae": float(np.mean(abs_errs)),
        "pairwise_bf_max_err": float(np.max(abs_errs)),
        "posterior_tvd": tvd,
    }


# =============================================================================
# 4. Synthetic Silent Mode-Drop Corruption & Blame Localization Stress Test
# =============================================================================


def run_fault_localization_stress_test(
    family: list[ExactHybridModel],
    n_draws: int = 512,
    holonomy_thresh: float = 3.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Inject synthetic silent mode-drop bias on single edges and test alarm + LOEO blame."""
    models = [m.spec for m in family]
    base_key = jax.random.PRNGKey(9001)
    k_pilot, k_plan, k_exec_base = jax.random.split(base_key, 3)

    pilot_draws = sample_exact_posteriors(family, n_draws // 2, k_pilot)
    plan_2c = plan_and_refine_fep_graph(
        models, pilot_draws, k_plan, extra_chords_ratio=0.85, spanning_tree_only=False
    )
    plan_st = plan_and_refine_fep_graph(
        models, pilot_draws, k_plan, spanning_tree_only=True
    )

    magnitudes = [0.0, 0.5, 1.0, 2.0, 4.0]
    trials_per_mag = 12
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(777)
    n_edges = len(plan_2c.edges)

    clean_runs = []
    for t in range(trials_per_mag):
        k_draw, k_exec = jax.random.split(jax.random.fold_in(k_exec_base, 100 + t))
        exec_draws = sample_exact_posteriors(family, n_draws, k_draw)
        _, base_ests = execute_frozen_fep_graph(models, exec_draws, plan_2c, k_exec)
        clean_runs.append(base_ests)

    for mag in magnitudes:
        for t in range(trials_per_mag):
            base_ests = clean_runs[t]
            corrupted_edge = int(rng.integers(0, n_edges))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            mod_ests = list(base_ests)
            if mag > 0.0:
                orig = mod_ests[corrupted_edge]
                mod_ests[corrupted_edge] = replace(orig, delta=orig.delta + sign * mag)

            sol = solve_cycle_closure_laplacian(len(models), plan_2c.edges, mod_ests, plan_2c.cycles)
            max_hol = float(jnp.max(sol.cycle_holonomy_z)) if plan_2c.cycles else 0.0
            chi2_pval = float(1.0 - stats.chi2.cdf(sol.global_chi2, df=max(sol.cycle_df, 1)))
            alarm_hol = max_hol > holonomy_thresh
            alarm_chi2 = chi2_pval < 0.01

            blames = np.asarray(sol.edge_blame_z, dtype=np.float64)
            order = np.argsort(-blames)
            top1_hit = int(order[0] == corrupted_edge) if mag > 0.0 else 0
            top2_hit = int(corrupted_edge in order[:2]) if mag > 0.0 else 0
            corrupt_blame = float(blames[corrupted_edge]) if mag > 0.0 else float("nan")
            clean_mask = np.ones(n_edges, dtype=bool)
            if mag > 0.0:
                clean_mask[corrupted_edge] = False
            max_clean_blame = float(np.max(blames[clean_mask]))
            median_clean_blame = float(np.median(blames[clean_mask]))

            rows.append(
                {
                    "magnitude_nats": mag,
                    "trial": t,
                    "corrupted_edge": corrupted_edge if mag > 0.0 else -1,
                    "max_holonomy_z": max_hol,
                    "global_chi2": sol.global_chi2,
                    "cycle_df": sol.cycle_df,
                    "chi2_pval": chi2_pval,
                    "alarm_holonomy": int(alarm_hol),
                    "alarm_chi2": int(alarm_chi2),
                    "top1_localized": top1_hit,
                    "top2_localized": top2_hit,
                    "corrupted_edge_blame_z": corrupt_blame,
                    "max_clean_edge_blame_z": max_clean_blame,
                    "median_clean_edge_blame_z": median_clean_blame,
                    "spanning_tree_alarm": 0,
                }
            )

    corrupt_rows = [r for r in rows if r["magnitude_nats"] > 0.0]
    strong_rows = [r for r in rows if r["magnitude_nats"] >= 1.0]
    null_rows = [r for r in rows if r["magnitude_nats"] == 0.0]

    fault_summary = {
        "n_edges_2connected": len(plan_2c.edges),
        "n_cycles_2connected": len(plan_2c.cycles),
        "n_edges_spanning_tree": len(plan_st.edges),
        "null_false_positive_rate_holonomy": float(np.mean([r["alarm_holonomy"] for r in null_rows])),
        "overall_alarm_recall_holonomy": float(np.mean([r["alarm_holonomy"] for r in corrupt_rows])),
        "strong_ge1nat_alarm_recall_holonomy": float(np.mean([r["alarm_holonomy"] for r in strong_rows])),
        "overall_top1_blame_precision": float(np.mean([r["top1_localized"] for r in corrupt_rows])),
        "strong_ge1nat_top1_blame_precision": float(np.mean([r["top1_localized"] for r in strong_rows])),
        "strong_ge1nat_top2_blame_precision": float(np.mean([r["top2_localized"] for r in strong_rows])),
        "spanning_tree_alarm_recall": 0.0,
    }
    return rows, fault_summary


# =============================================================================
# 5. Main Benchmark Entrypoint
# =============================================================================


def main() -> None:
    t_global_start = time.perf_counter()
    results_dir = PAPER_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    family = build_16_model_family(data_seed=2026)
    models = [m.spec for m in family]
    true_log_z = np.array([m.true_log_z for m in family], dtype=np.float64)
    n_models = len(family)

    budgets = [256, 512, 1024]
    n_seeds = 3
    bench_rows: list[dict[str, Any]] = []
    tier_counts_agg: dict[str, int] = {"tier_a_is": 0, "tier_b_bridge": 0, "tier_c_smc": 0}

    for n_draws in budgets:
        for seed in range(n_seeds):
            root_key = jax.random.PRNGKey(1000 * n_draws + 37 * seed + 7)
            k_pilot, k_exec_draws, k_plan, k_exec, k_st_plan, k_st_exec, k_br, k_smc = (
                jax.random.split(root_key, 8)
            )
            pilot_draws = sample_exact_posteriors(family, max(192, n_draws // 2), k_pilot)
            exec_draws = sample_exact_posteriors(family, n_draws, k_exec_draws)

            # 1) FEP Cycle-Closure Graph
            t0 = time.perf_counter()
            plan = plan_and_refine_fep_graph(
                models, pilot_draws, k_plan, holonomy_thresh=3.0, max_refine_rounds=3, extra_chords_ratio=0.6
            )
            sol, ests = execute_frozen_fep_graph(models, exec_draws, plan, k_exec)
            dt_fep = time.perf_counter() - t0
            fep_exec_evals = sum(e.n_evals for e in ests)
            fep_total_evals = plan.plan_evals + fep_exec_evals
            fep_metrics = evaluate_log_evidences(np.asarray(sol.log_z_hat), true_log_z)

            t_a = sum(1 for e in ests if e.tier_used == "tier_a_is")
            t_b = sum(1 for e in ests if e.tier_used == "tier_b_bridge")
            t_c = sum(1 for e in ests if e.tier_used == "tier_c_smc")
            tier_counts_agg["tier_a_is"] += t_a
            tier_counts_agg["tier_b_bridge"] += t_b
            tier_counts_agg["tier_c_smc"] += t_c

            bench_rows.append(
                {
                    "method": "FEP Cycle-Closure Graph",
                    "method_key": "fep_graph",
                    "n_draws": n_draws,
                    "seed": seed,
                    "total_evals": fep_total_evals,
                    "exec_evals": fep_exec_evals,
                    "wall_time_s": dt_fep,
                    "n_edges": len(plan.edges),
                    "n_cycles": len(plan.cycles),
                    "tier_a_edges": t_a,
                    "tier_b_edges": t_b,
                    "tier_c_edges": t_c,
                    "max_holonomy_z": float(jnp.max(sol.cycle_holonomy_z)) if plan.cycles else 0.0,
                    **fep_metrics,
                }
            )

            # 2) Spanning-Tree-Only Perturbation Graph (ablation)
            t0 = time.perf_counter()
            plan_st = plan_and_refine_fep_graph(
                models, pilot_draws, k_st_plan, spanning_tree_only=True
            )
            sol_st, ests_st = execute_frozen_fep_graph(models, exec_draws, plan_st, k_st_exec)
            dt_st = time.perf_counter() - t0
            st_exec_evals = sum(e.n_evals for e in ests_st)
            st_total_evals = plan_st.plan_evals + st_exec_evals
            st_metrics = evaluate_log_evidences(np.asarray(sol_st.log_z_hat), true_log_z)

            bench_rows.append(
                {
                    "method": "Spanning-Tree Graph",
                    "method_key": "spanning_tree",
                    "n_draws": n_draws,
                    "seed": seed,
                    "total_evals": st_total_evals,
                    "exec_evals": st_exec_evals,
                    "wall_time_s": dt_st,
                    "n_edges": len(plan_st.edges),
                    "n_cycles": 0,
                    "tier_a_edges": sum(1 for e in ests_st if e.tier_used == "tier_a_is"),
                    "tier_b_edges": sum(1 for e in ests_st if e.tier_used == "tier_b_bridge"),
                    "tier_c_edges": sum(1 for e in ests_st if e.tier_used == "tier_c_smc"),
                    "max_holonomy_z": 0.0,
                    **st_metrics,
                }
            )

            # 3) Independent Bridge Sampling per model (matched total eval budget)
            evals_per_model_target = max(n_draws, fep_total_evals // n_models)
            n_prop_draws = max(n_draws, evals_per_model_target - n_draws)
            t0 = time.perf_counter()
            lz_br, evals_br = run_independent_bridge_sampling(
                family, pilot_draws, exec_draws, k_br, n_prop_draws=n_prop_draws
            )
            dt_br = time.perf_counter() - t0
            br_metrics = evaluate_log_evidences(lz_br, true_log_z)

            bench_rows.append(
                {
                    "method": "Independent Bridge Sampling",
                    "method_key": "indep_bridge",
                    "n_draws": n_draws,
                    "seed": seed,
                    "total_evals": evals_br,
                    "exec_evals": evals_br,
                    "wall_time_s": dt_br,
                    "n_edges": 0,
                    "n_cycles": 0,
                    "tier_a_edges": 0,
                    "tier_b_edges": 0,
                    "tier_c_edges": 0,
                    "max_holonomy_z": 0.0,
                    **br_metrics,
                }
            )

            # 4) Independent Tempered SMC per model (matched total eval budget)
            n_betas_smc = 24
            n_rejuv_smc = 4
            smc_steps_factor = 1 + n_betas_smc * n_rejuv_smc
            n_particles_smc = max(64, int(round(fep_total_evals / (n_models * smc_steps_factor))))
            t0 = time.perf_counter()
            lz_smc, evals_smc = run_independent_tempered_smc(
                family, k_smc, n_particles=n_particles_smc, n_betas=n_betas_smc, n_rejuv=n_rejuv_smc
            )
            dt_smc = time.perf_counter() - t0
            smc_metrics = evaluate_log_evidences(lz_smc, true_log_z)

            bench_rows.append(
                {
                    "method": "Independent Tempered SMC",
                    "method_key": "indep_smc",
                    "n_draws": n_draws,
                    "seed": seed,
                    "total_evals": evals_smc,
                    "exec_evals": evals_smc,
                    "wall_time_s": dt_smc,
                    "n_edges": 0,
                    "n_cycles": 0,
                    "tier_a_edges": 0,
                    "tier_b_edges": 0,
                    "tier_c_edges": 0,
                    "max_holonomy_z": 0.0,
                    **smc_metrics,
                }
            )
        print(f"Completed budget N={n_draws} ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    fault_rows, fault_summary = run_fault_localization_stress_test(family, n_draws=512)

    write_results_csv(bench_rows, results_dir / "bench_results.csv")
    write_results_csv(fault_rows, results_dir / "fault_localization.csv")

    summary_by_method: dict[str, Any] = {}
    for m_key in ("fep_graph", "spanning_tree", "indep_bridge", "indep_smc"):
        summary_by_method[m_key] = {}
        for nd in budgets:
            sub = [r for r in bench_rows if r["method_key"] == m_key and r["n_draws"] == nd]
            summary_by_method[m_key][str(nd)] = {
                "pairwise_bf_rmse_mean": float(np.mean([r["pairwise_bf_rmse"] for r in sub])),
                "pairwise_bf_rmse_sd": float(np.std([r["pairwise_bf_rmse"] for r in sub], ddof=1)),
                "posterior_tvd_mean": float(np.mean([r["posterior_tvd"] for r in sub])),
                "posterior_tvd_sd": float(np.std([r["posterior_tvd"] for r in sub], ddof=1)),
                "total_evals_mean": float(np.mean([r["total_evals"] for r in sub])),
                "wall_time_s_mean": float(np.mean([r["wall_time_s"] for r in sub])),
            }

    total_runtime = time.perf_counter() - t_global_start
    payload = {
        "n_models": n_models,
        "n_pairs": n_models * (n_models - 1) // 2,
        "model_names": [m.spec.name for m in family],
        "model_dims": [m.spec.dim for m in family],
        "true_log_z": [float(x) for x in true_log_z],
        "budgets": budgets,
        "n_seeds": n_seeds,
        "fep_tier_counts_total": tier_counts_agg,
        "summary_by_method": summary_by_method,
        "fault_localization": fault_summary,
        "total_benchmark_wall_time_s": total_runtime,
    }
    write_results_json(payload, results_dir / "bench_summary.json")

    print(f"Benchmark completed in {total_runtime:.2f}s.")
    print("Tier counts (across all FEP runs):", tier_counts_agg)
    for nd in budgets:
        print(f"\n--- Budget N={nd} ---")
        for mk in ("fep_graph", "spanning_tree", "indep_bridge", "indep_smc"):
            s = summary_by_method[mk][str(nd)]
            print(
                f"  {mk:15s}: RMSE={s['pairwise_bf_rmse_mean']:.4f} +/- {s['pairwise_bf_rmse_sd']:.4f}, "
                f"TVD={s['posterior_tvd_mean']:.4f}, evals={s['total_evals_mean']:.0f}, "
                f"time={s['wall_time_s_mean']:.3f}s"
            )
    print("\nFault localization summary:", json.dumps(fault_summary, indent=2))


if __name__ == "__main__":
    main()
