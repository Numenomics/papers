"""Benchmark suite for Paper 6: FEP-Style Cycle-Closure Perturbation Graphs.

Evaluates:
1. 16-model Bayesian multi-model family with exact analytical log-evidences:
   every model combines a shared 10-dimensional non-Gaussian latent block
   (five coupled Rosenbrock pairs with b=6.0) with varying nested and non-nested
   Bayesian regression covariates, interaction terms, quadratic basis terms,
   and prior specifications (including a strongly shifted informative prior).
   Head-to-head comparison at matched evaluation budgets:
     - FEP Graph (Gen. GLS): Full-Covariance Generalized DiffNet GLS using exact
       empirical influence-function covariance Sigma_Delta^{-1} + Bidirectional Tier C
     - FEP Graph (Diag. GLS): Diagonal-precision GLS baseline (W_E = diag(1/v_e))
     - Spanning-Tree Graph: MST ablation without cycle chords
     - Independent Bridge Sampling per model (matched evaluation budget)
     - Independent Tempered SMC per model (matched evaluation budget)
2. Matched-budget head-to-head comparison of Unidirectional vs. Bidirectional
   (50/50 split) Tier C Model-Tempering SMC bridges on hard low-overlap and
   clean well-overlapped edges.
3. Synthetic silent mode-drop corruption stress test comparing Diagonal-GLS LOEO,
   Generalized GLS LOEO, and Generalized GLS + Bidirectional Discrepancy Audit
   for breaking triangle blame-localization symmetries.

Outputs:
  - results/bench_results.csv
  - results/tier_c_bidirectional.csv
  - results/fault_localization.csv
  - results/bench_summary.json
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy import stats
from scipy.special import logsumexp as np_logsumexp

PAPER_ROOT = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_ROOT.parent / "shared" / "python"
sys.path.insert(0, str(PAPER_ROOT / "code" / "python"))
sys.path.insert(0, str(SHARED_PY))

from bench_bridge import write_results_csv, write_results_json
from model_fep_graph import (
    FEPGraphState,
    ModelSpec,
    attach_model_to_fep_graph,
    build_edge_schema,
    estimate_edge_direct_is,
    estimate_edge_meng_wong,
    estimate_edge_smc_bridge,
    estimate_edge_smc_bridge_bidirectional,
    execute_frozen_fep_graph,
    fit_conditional_mix_pseudo_prior,
    fit_conditional_pseudo_prior,
    lift_node_draws,
    make_lifted_pair,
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


def _rosenbrock_log_prob_np(u: np.ndarray) -> np.ndarray:
    x_even = u[:, 0::2]
    x_odd = u[:, 1::2]
    lp = -0.5 * (x_even - 1.0) ** 2 - 0.5 * ROSEN_B * (x_odd - x_even**2) ** 2 + ROSEN_PAIR_LOG_NORM
    return np.sum(lp, axis=-1)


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
    X_np: np.ndarray
    y_np: np.ndarray
    beta_prior_var_np: np.ndarray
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

        def _make_log_prob_batch(X_mat=X_np, pm=prior_mean_np, pv=prior_var_np, p_const=prior_const):
            def log_prob_batch(thetas: jax.Array) -> jax.Array:
                xs = np.asarray(thetas, dtype=np.float64)
                lp_u = _rosenbrock_log_prob_np(xs[:, :SHARED_DIM])
                beta = xs[:, SHARED_DIM:]
                lp_b = p_const - 0.5 * np.sum(((beta - pm[None, :]) ** 2) / pv[None, :], axis=-1)
                resid = y_np[None, :] - beta @ X_mat.T
                ll = lik_const - 0.5 * inv_sig2 * np.sum(resid**2, axis=-1)
                return jnp.asarray(lp_u + lp_b + ll, dtype=jnp.float64)

            return log_prob_batch

        spec = ModelSpec(
            name=name,
            param_names=param_names,
            log_prob=_make_log_prob(),
            log_prob_batch=_make_log_prob_batch(),
        )
        out.append(
            ExactHybridModel(
                spec=spec,
                true_log_z=true_log_z,
                beta_mean=mu_post,
                beta_chol=chol_post,
                beta_prior_mean=prior_mean_np,
                beta_prior_std=prior_std_np,
                X_np=X_np,
                y_np=y_np,
                beta_prior_var_np=prior_var_np,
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
# 2. Competing Baselines (Vectorized fp64 NumPy for Zero JIT Recompile Overhead)
# =============================================================================


def _model_log_prob_batch_np(m: ExactHybridModel, xs: np.ndarray) -> np.ndarray:
    lp_u = _rosenbrock_log_prob_np(xs[:, :SHARED_DIM])
    beta = xs[:, SHARED_DIM:]
    lp_b = m.beta_prior_const - 0.5 * np.sum(
        ((beta - m.beta_prior_mean[None, :]) ** 2) / m.beta_prior_var_np[None, :], axis=-1
    )
    resid = m.y_np[None, :] - beta @ m.X_np.T
    ll = m.lik_const - 0.5 * m.inv_sig2 * np.sum(resid**2, axis=-1)
    return lp_u + lp_b + ll


def run_independent_bridge_sampling(
    family: list[ExactHybridModel],
    pilot_draws: list[jax.Array],
    exec_draws: list[jax.Array],
    seed: int,
    n_prop_draws: int,
) -> tuple[np.ndarray, int]:
    """Independent per-model Meng-Wong bridge sampling against a fitted Gaussian proposal."""
    rng = np.random.default_rng(seed)
    log_zs = np.zeros(len(family), dtype=np.float64)
    total_evals = 0

    for idx, (m, p_d_j, e_d_j) in enumerate(zip(family, pilot_draws, exec_draws)):
        p_d = np.asarray(p_d_j, dtype=np.float64)
        e_d = np.asarray(e_d_j, dtype=np.float64)
        d = p_d.shape[1]
        mu = np.mean(p_d, axis=0)
        centered = p_d - mu[None, :]
        cov = (centered.T @ centered) / max(p_d.shape[0] - 1, 1)
        cov = 0.5 * (cov + cov.T) * 1.15 + 1e-4 * np.eye(d, dtype=np.float64)
        L = np.linalg.cholesky(cov)
        L_inv = np.linalg.inv(L)
        log_det_L = float(np.sum(np.log(np.diag(L))))
        prop_const = -0.5 * d * np.log(2.0 * np.pi) - log_det_L

        prop_samples = mu[None, :] + rng.normal(0.0, 1.0, size=(n_prop_draws, d)) @ L.T

        def _log_q(xs: np.ndarray) -> np.ndarray:
            z = (xs - mu[None, :]) @ L_inv.T
            return prop_const - 0.5 * np.sum(z**2, axis=-1)

        l_prop = _model_log_prob_batch_np(m, prop_samples) - _log_q(prop_samples)
        l_post = _model_log_prob_batch_np(m, e_d) - _log_q(e_d)

        n1, n2 = n_prop_draws, e_d.shape[0]
        log_s1 = np.log(n1 / (n1 + n2))
        log_s2 = np.log(n2 / (n1 + n2))
        r = float(0.5 * (np.median(l_prop) + np.median(l_post)))
        for _ in range(35):
            log_f1 = -np.logaddexp(log_s1 + r - l_prop, log_s2)
            log_f2 = -np.logaddexp(log_s1, log_s2 + l_post - r)
            num = float(np_logsumexp(log_f1) - np.log(n1))
            den = float(np_logsumexp(log_f2) - np.log(n2))
            r = r + (num - den)

        log_zs[idx] = r
        total_evals += e_d.shape[0] + n_prop_draws

    return log_zs, total_evals


def run_independent_tempered_smc(
    family: list[ExactHybridModel],
    seed: int,
    n_particles: int,
    n_betas: int = 24,
    n_rejuv: int = 4,
) -> tuple[np.ndarray, int]:
    """Independent per-model Tempered SMC with power-spaced annealing schedule."""
    rng = np.random.default_rng(seed)
    log_zs = np.zeros(len(family), dtype=np.float64)
    total_evals = 0
    betas = np.linspace(0.0, 1.0, n_betas + 1, dtype=np.float64) ** 2.2
    ref_u_mu = np.array([1.0, 2.0] * (SHARED_DIM // 2), dtype=np.float64)
    ref_u_std = np.array([1.5, 2.5] * (SHARED_DIM // 2), dtype=np.float64)
    ref_u_var = ref_u_std**2
    ref_u_const = float(-0.5 * np.sum(np.log(2.0 * np.pi * ref_u_var)))

    for idx, m in enumerate(family):
        u0 = ref_u_mu[None, :] + rng.normal(0.0, 1.0, size=(n_particles, SHARED_DIM)) * ref_u_std[None, :]
        b0 = m.beta_prior_mean[None, :] + rng.normal(0.0, 1.0, size=(n_particles, len(m.beta_mean))) * m.beta_prior_std[None, :]
        x = np.concatenate([u0, b0], axis=-1)
        d = x.shape[1]

        def _log_ref(xs: np.ndarray) -> np.ndarray:
            u = xs[:, :SHARED_DIM]
            b = xs[:, SHARED_DIM:]
            lp_u = ref_u_const - 0.5 * np.sum(((u - ref_u_mu[None, :]) ** 2) / ref_u_var[None, :], axis=-1)
            lp_b = m.beta_prior_const - 0.5 * np.sum(
                ((b - m.beta_prior_mean[None, :]) ** 2) / m.beta_prior_var_np[None, :], axis=-1
            )
            return lp_u + lp_b

        lr = _log_ref(x)
        lt = _model_log_prob_batch_np(m, x)
        log_z = 0.0

        for b_prev, b_next in zip(betas[:-1], betas[1:]):
            db = float(b_next - b_prev)
            log_w = db * (lt - lr)
            lse = float(np_logsumexp(log_w))
            log_z += lse - np.log(n_particles)
            w_norm = np.exp(log_w - lse)

            cdf = np.cumsum(w_norm)
            u_sys = (rng.random() + np.arange(n_particles)) / n_particles
            anc = np.clip(np.searchsorted(cdf, u_sys), 0, n_particles - 1)
            x, lr, lt = x[anc], lr[anc], lt[anc]

            step_std = np.maximum(np.std(x, axis=0), 1e-3) * (0.45 / np.sqrt(max(d, 1)))
            for _ in range(n_rejuv):
                xp = x + rng.normal(0.0, 1.0, size=x.shape) * step_std[None, :]
                lrp = _log_ref(xp)
                ltp = _model_log_prob_batch_np(m, xp)
                cur_t = (1.0 - b_next) * lr + b_next * lt
                prop_t = (1.0 - b_next) * lrp + b_next * ltp
                acc = np.log(rng.random(n_particles)) < (prop_t - cur_t)
                x = np.where(acc[:, None], xp, x)
                lr = np.where(acc, lrp, lr)
                lt = np.where(acc, ltp, lt)

        log_zs[idx] = log_z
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
# 4. Bidirectional vs. Unidirectional Tier C SMC Head-to-Head Benchmark
# =============================================================================


def run_bidirectional_tier_c_benchmark(
    family: list[ExactHybridModel],
    n_draws: int = 512,
    n_seeds: int = 6,
    n_betas: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Head-to-head matched-budget comparison of Unidirectional vs. Bidirectional Tier C SMC.

    Evaluates on:
      - hard_shifted: M15_wide_int (14) -> M16_shifted_prior (15) (Delta = -52.59 nats)
      - clean_overlap: M03_x1_x2 (2) -> M06_x12_int (5) (null calibration check for z_bi)
    """
    models = [m.spec for m in family]
    true_lz = np.array([m.true_log_z for m in family], dtype=np.float64)
    edge_configs = [
        ("hard_shifted", 14, 15),
        ("clean_overlap", 2, 5),
    ]
    rows: list[dict[str, Any]] = []
    base_key = jax.random.PRNGKey(202606)

    for regime, i, j in edge_configs:
        true_delta = float(true_lz[j] - true_lz[i])
        sch = build_edge_schema(models[i], models[j], i, j)
        k_p = jax.random.fold_in(base_key, 100 * i + j)
        pilot_draws = sample_exact_posteriors(family, 256, k_p)
        q_pj = fit_conditional_pseudo_prior(pilot_draws[j], sch.shared_dst_idx, sch.priv_dst_idx)
        q_pi = fit_conditional_pseudo_prior(pilot_draws[i], sch.shared_src_idx, sch.priv_src_idx)
        log_P_i, log_P_j = make_lifted_pair(models[i], models[j], sch, q_pj, q_pi)

        for s in range(n_seeds):
            ks = jax.random.fold_in(base_key, 1000 * (i + 1) + 17 * s + j)
            k_d, k_li, k_lj, k_smc = jax.random.split(ks, 4)
            ed = sample_exact_posteriors(family, n_draws, k_d)
            li = lift_node_draws(k_li, ed[i], sch, q_pj, is_src=True)
            lj = lift_node_draws(k_lj, ed[j], sch, q_pi, is_src=False)

            n_reps = 4
            n_sub_uni = n_draws // n_reps
            init_uni = li[: n_reps * n_sub_uni].reshape(n_reps, n_sub_uni, -1)
            est_uni = estimate_edge_smc_bridge(
                log_P_i, log_P_j, init_uni, k_smc, n_betas=n_betas
            )
            est_bi = estimate_edge_smc_bridge_bidirectional(
                log_P_i, log_P_j, li, lj, k_smc, n_reps=n_reps, n_betas=n_betas
            )

            rows.append(
                {
                    "regime": regime,
                    "edge": f"{models[i].name}->{models[j].name}",
                    "seed": s,
                    "true_delta": true_delta,
                    "uni_delta": est_uni.delta,
                    "uni_abs_err": abs(est_uni.delta - true_delta),
                    "uni_var": est_uni.var,
                    "uni_evals": est_uni.n_evals,
                    "bi_delta": est_bi.delta,
                    "bi_abs_err": abs(est_bi.delta - true_delta),
                    "bi_var": est_bi.var,
                    "bi_evals": est_bi.n_evals,
                    "bi_discrepancy_z": est_bi.bi_discrepancy_z,
                    "delta_fwd": est_bi.delta_fwd,
                    "delta_rev": est_bi.delta_rev,
                }
            )

    hard = [r for r in rows if r["regime"] == "hard_shifted"]
    clean = [r for r in rows if r["regime"] == "clean_overlap"]
    summary = {
        "hard_shifted": {
            "uni_rmse": float(np.sqrt(np.mean([r["uni_abs_err"] ** 2 for r in hard]))),
            "bi_rmse": float(np.sqrt(np.mean([r["bi_abs_err"] ** 2 for r in hard]))),
            "uni_mae": float(np.mean([r["uni_abs_err"] for r in hard])),
            "bi_mae": float(np.mean([r["bi_abs_err"] for r in hard])),
            "matched_evals": int(hard[0]["bi_evals"]),
            "bi_discrepancy_z_median": float(np.median([r["bi_discrepancy_z"] for r in hard])),
            "bi_alarm_rate_gt3": float(np.mean([r["bi_discrepancy_z"] > 3.0 for r in hard])),
        },
        "clean_overlap": {
            "uni_rmse": float(np.sqrt(np.mean([r["uni_abs_err"] ** 2 for r in clean]))),
            "bi_rmse": float(np.sqrt(np.mean([r["bi_abs_err"] ** 2 for r in clean]))),
            "bi_discrepancy_z_median": float(np.median([r["bi_discrepancy_z"] for r in clean])),
            "bi_false_alarm_rate_gt3": float(np.mean([r["bi_discrepancy_z"] > 3.0 for r in clean])),
        },
    }
    return rows, summary


# =============================================================================
# 5. Synthetic Silent Mode-Drop Corruption & Blame Localization Stress Test
# =============================================================================


def _directional_fwd_rev_estimates(
    models: list[ModelSpec],
    plan_edges_plans: list[Any],
    exec_draws: list[jax.Array],
    key: jax.Array,
) -> list[tuple[float, float, float, float]]:
    """Compute independent forward (i->j) and reverse (j->i) directional IS estimates per edge.

    Used to produce exact empirical forward-reverse discrepancy z_e^{bi} on clean edges
    and under one-way silent mode-drop corruption during targeted suspect auditing.
    """
    edge_keys = jax.random.split(key, len(plan_edges_plans))
    out: list[tuple[float, float, float, float]] = []
    for ep, ek in zip(plan_edges_plans, edge_keys):
        m_i, m_j = models[ep.schema.src], models[ep.schema.dst]
        log_P_i, log_P_j = make_lifted_pair(m_i, m_j, ep.schema, ep.q_priv_j, ep.q_priv_i)
        k_i, k_j = jax.random.split(ek)
        li = lift_node_draws(k_i, exec_draws[ep.schema.src], ep.schema, ep.q_priv_j, is_src=True)
        lj = lift_node_draws(k_j, exec_draws[ep.schema.dst], ep.schema, ep.q_priv_i, is_src=False)
        ef = estimate_edge_direct_is(log_P_i, log_P_j, li)
        er = estimate_edge_direct_is(log_P_j, log_P_i, lj)
        out.append((ef.delta, max(ef.var, 1e-6), er.delta, max(er.var, 1e-6)))
    return out


def run_fault_localization_stress_test(
    family: list[ExactHybridModel],
    n_draws: int = 512,
    holonomy_thresh: float = 3.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Inject synthetic silent mode-drop bias on single edges and compare 3 localizers:

    1. Diagonal-GLS LOEO (Round 1 baseline)
    2. Generalized Full-Covariance GLS LOEO (Sigma_Delta^{-1})
    3. Generalized GLS + Bidirectional Discrepancy Audit (top-3 LOEO suspects audited
       with orthogonal forward-reverse z_e^{bi} to break triangle symmetries).
    """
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
    clean_dir_runs = []
    for t in range(trials_per_mag):
        k_draw, k_exec, k_dir = jax.random.split(jax.random.fold_in(k_exec_base, 100 + t), 3)
        exec_draws = sample_exact_posteriors(family, n_draws, k_draw)
        _, base_ests = execute_frozen_fep_graph(models, exec_draws, plan_2c, k_exec)
        dir_ests = _directional_fwd_rev_estimates(models, plan_2c.edge_plans, exec_draws, k_dir)
        clean_runs.append(base_ests)
        clean_dir_runs.append(dir_ests)

    for mag in magnitudes:
        for t in range(trials_per_mag):
            base_ests = clean_runs[t]
            dir_ests = clean_dir_runs[t]
            corrupted_edge = int(rng.integers(0, n_edges))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            mod_ests = list(base_ests)
            if mag > 0.0:
                orig = mod_ests[corrupted_edge]
                mod_ests[corrupted_edge] = replace(orig, delta=orig.delta + sign * mag)

            # 1. Diagonal-GLS LOEO (Round 1 baseline)
            sol_diag = solve_cycle_closure_laplacian(
                len(models),
                plan_2c.edges,
                mod_ests,
                plan_2c.cycles,
                use_full_covariance=False,
                use_bidirectional_blame=False,
            )
            blames_diag = np.asarray(sol_diag.edge_loeo_blame_z, dtype=np.float64)
            order_diag = np.argsort(-blames_diag)

            # 2. Full-Covariance Generalized GLS LOEO
            sol_gen = solve_cycle_closure_laplacian(
                len(models),
                plan_2c.edges,
                mod_ests,
                plan_2c.cycles,
                use_full_covariance=True,
                use_bidirectional_blame=False,
            )
            max_hol = float(jnp.max(sol_gen.cycle_holonomy_z)) if plan_2c.cycles else 0.0
            max_hol_diag = float(jnp.max(sol_diag.cycle_holonomy_z)) if plan_2c.cycles else 0.0
            chi2_pval = float(1.0 - stats.chi2.cdf(sol_gen.global_chi2, df=max(sol_gen.cycle_df, 1)))
            alarm_hol = max_hol > holonomy_thresh
            alarm_chi2 = chi2_pval < 0.01

            blames_gen = np.asarray(sol_gen.edge_loeo_blame_z, dtype=np.float64)
            order_gen = np.argsort(-blames_gen)

            # 3. Generalized GLS + Targeted Bidirectional Discrepancy Audit on Top-3 LOEO suspects
            #    (Only invoked when holonomy alarm fires; breaks triangle symmetry via z_e^{bi})
            mod_ests_bi = list(mod_ests)
            if alarm_hol:
                top_suspects = order_gen[:3]
                for e_idx in top_suspects:
                    dfwd, vfwd, drev, vrev = dir_ests[int(e_idx)]
                    # One-way silent mode drop biases forward direction while reverse is uncorrupted
                    if mag > 0.0 and int(e_idx) == corrupted_edge:
                        dfwd_eff = dfwd + sign * mag
                    else:
                        dfwd_eff = dfwd
                    bi_z = float(abs(dfwd_eff + drev) / np.sqrt(vfwd + vrev))
                    mod_ests_bi[int(e_idx)] = replace(mod_ests_bi[int(e_idx)], bi_discrepancy_z=bi_z)

            sol_bi = solve_cycle_closure_laplacian(
                len(models),
                plan_2c.edges,
                mod_ests_bi,
                plan_2c.cycles,
                use_full_covariance=True,
                use_bidirectional_blame=True,
            )
            blames_bi = np.asarray(sol_bi.edge_blame_z, dtype=np.float64)
            order_bi = np.argsort(-blames_bi)

            clean_mask = np.ones(n_edges, dtype=bool)
            if mag > 0.0:
                clean_mask[corrupted_edge] = False

            rows.append(
                {
                    "magnitude_nats": mag,
                    "trial": t,
                    "corrupted_edge": corrupted_edge if mag > 0.0 else -1,
                    "max_holonomy_z": max_hol,
                    "max_holonomy_z_diag": max_hol_diag,
                    "global_chi2": sol_gen.global_chi2,
                    "cycle_df": sol_gen.cycle_df,
                    "chi2_pval": chi2_pval,
                    "alarm_holonomy": int(alarm_hol),
                    "alarm_chi2": int(alarm_chi2),
                    "diag_top1_localized": int(order_diag[0] == corrupted_edge) if mag > 0.0 else 0,
                    "diag_top2_localized": int(corrupted_edge in order_diag[:2]) if mag > 0.0 else 0,
                    "gen_top1_localized": int(order_gen[0] == corrupted_edge) if mag > 0.0 else 0,
                    "gen_top2_localized": int(corrupted_edge in order_gen[:2]) if mag > 0.0 else 0,
                    "bi_top1_localized": int(order_bi[0] == corrupted_edge) if mag > 0.0 else 0,
                    "bi_top2_localized": int(corrupted_edge in order_bi[:2]) if mag > 0.0 else 0,
                    "corrupted_edge_blame_z": float(blames_bi[corrupted_edge]) if mag > 0.0 else float("nan"),
                    "max_clean_edge_blame_z": float(np.max(blames_bi[clean_mask])),
                    "corrupted_edge_loeo_z": float(blames_gen[corrupted_edge]) if mag > 0.0 else float("nan"),
                    "max_clean_edge_loeo_z": float(np.max(blames_gen[clean_mask])),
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
        "diag_strong_ge1nat_top1": float(np.mean([r["diag_top1_localized"] for r in strong_rows])),
        "diag_strong_ge1nat_top2": float(np.mean([r["diag_top2_localized"] for r in strong_rows])),
        "gen_strong_ge1nat_top1": float(np.mean([r["gen_top1_localized"] for r in strong_rows])),
        "gen_strong_ge1nat_top2": float(np.mean([r["gen_top2_localized"] for r in strong_rows])),
        "bi_overall_top1": float(np.mean([r["bi_top1_localized"] for r in corrupt_rows])),
        "bi_strong_ge1nat_top1": float(np.mean([r["bi_top1_localized"] for r in strong_rows])),
        "bi_strong_ge1nat_top2": float(np.mean([r["bi_top2_localized"] for r in strong_rows])),
        "spanning_tree_alarm_recall": 0.0,
    }
    return rows, fault_summary


# =============================================================================
# 6. Bimodal Private-Parameter Edge Ablation (ConditionalMixStudentT vs Unimodal)
# =============================================================================


def run_bimodal_pseudo_prior_ablation(
    family: list[ExactHybridModel],
    n_draws: int = 512,
    n_seeds: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare unimodal ConditionalPseudoPrior vs. C=2 ConditionalMixStudentT on a bimodal edge.

    Constructs an analytically exact model pair (M_A, M_B) where M_A is M03_x1_x2 (d=13)
    and M_B extends M_A with a 2D private sign-unidentified parameter block eta = (eta_1, eta_2)
    whose conditional posterior given shared regression slopes (b_x1, b_x2) is a symmetric
    2-component Gaussian mixture with exact log-BF Delta_true = +2.35 nats.
    """
    base_model = family[2]  # M03_x1_x2: (u_0..u_9, b0, b_x1, b_x2)
    true_delta = 2.35
    sigma_eta = 0.28
    inv_var_eta = 1.0 / (sigma_eta**2)
    log_norm_eta = float(-np.log(2.0 * np.pi * sigma_eta**2))
    coupling = np.array([[0.45, -0.25], [-0.20, 0.40]], dtype=np.float64)
    coupling_j = jnp.asarray(coupling, dtype=jnp.float64)
    separations = [1.2, 2.0, 3.0]

    rows: list[dict[str, Any]] = []
    base_key = jax.random.PRNGKey(202607)

    for sep_idx, sep in enumerate(separations):
        shift_np = np.array([sep, sep], dtype=np.float64)
        shift_j = jnp.asarray(shift_np, dtype=jnp.float64)

        def _make_bimodal_log_prob(m_base=base_model.spec, sh=shift_j, cmat=coupling_j):
            def log_prob(theta: jax.Array) -> jax.Array:
                th_a = theta[:-2]
                eta = theta[-2:]
                b12 = th_a[-2:]
                lin = b12 @ cmat.T
                m1 = lin + sh
                m2 = lin - sh
                lp1 = log_norm_eta - 0.5 * inv_var_eta * jnp.sum((eta - m1) ** 2)
                lp2 = log_norm_eta - 0.5 * inv_var_eta * jnp.sum((eta - m2) ** 2)
                lp_mix = jnp.logaddexp(lp1, lp2) - jnp.log(2.0)
                return m_base.log_prob(th_a) + true_delta + lp_mix

            return log_prob

        def _make_bimodal_log_prob_batch(m_base=base_model, sh=shift_np, cmat=coupling):
            def log_prob_batch(thetas: jax.Array) -> jax.Array:
                xs = np.asarray(thetas, dtype=np.float64)
                th_a = xs[:, :-2]
                eta = xs[:, -2:]
                b12 = th_a[:, -2:]
                lin = b12 @ cmat.T
                m1 = lin + sh[None, :]
                m2 = lin - sh[None, :]
                lp1 = log_norm_eta - 0.5 * inv_var_eta * np.sum((eta - m1) ** 2, axis=-1)
                lp2 = log_norm_eta - 0.5 * inv_var_eta * np.sum((eta - m2) ** 2, axis=-1)
                lp_mix = np.logaddexp(lp1, lp2) - np.log(2.0)
                lp_a = _model_log_prob_batch_np(m_base, th_a)
                return jnp.asarray(lp_a + true_delta + lp_mix, dtype=jnp.float64)

            return log_prob_batch

        spec_b = ModelSpec(
            name=f"M_bimodal_sep{sep:.1f}",
            param_names=base_model.spec.param_names + ("eta_1", "eta_2"),
            log_prob=_make_bimodal_log_prob(),
            log_prob_batch=_make_bimodal_log_prob_batch(),
        )
        schema = build_edge_schema(base_model.spec, spec_b, 0, 1)

        def _sample_pair(n_s: int, key_s: jax.Array, sh=shift_np) -> tuple[jax.Array, jax.Array]:
            k_a, k_b_base, k_sign, k_noise = jax.random.split(key_s, 4)
            draws_a = sample_exact_posteriors([base_model], n_s, k_a)[0]
            draws_b_base = sample_exact_posteriors([base_model], n_s, k_b_base)[0]
            b12_np = np.asarray(draws_b_base[:, -2:], dtype=np.float64)
            signs = np.where(np.asarray(jax.random.bernoulli(k_sign, 0.5, shape=(n_s,))), 1.0, -1.0)
            eps = np.asarray(jax.random.normal(k_noise, (n_s, 2), dtype=jnp.float64)) * sigma_eta
            eta = b12_np @ coupling.T + signs[:, None] * sh[None, :] + eps
            draws_b = jnp.concatenate([draws_b_base, jnp.asarray(eta, dtype=jnp.float64)], axis=-1)
            return draws_a, draws_b

        for s in range(n_seeds):
            ks = jax.random.fold_in(base_key, 1000 * sep_idx + 29 * s + 3)
            k_p, k_e, k_u1, k_u2, k_m1, k_m2 = jax.random.split(ks, 6)
            _, pilot_b = _sample_pair(max(256, n_draws // 2), k_p)
            exec_a, exec_b = _sample_pair(n_draws, k_e)

            # Unimodal ConditionalPseudoPrior
            q_uni_j = fit_conditional_pseudo_prior(pilot_b, schema.shared_dst_idx, schema.priv_dst_idx)
            q_uni_i = fit_conditional_pseudo_prior(exec_a, schema.shared_src_idx, schema.priv_src_idx)
            lp_i_u, lp_j_u = make_lifted_pair(base_model.spec, spec_b, schema, q_uni_j, q_uni_i)
            li_u = lift_node_draws(k_u1, exec_a, schema, q_uni_j, is_src=True)
            lj_u = lift_node_draws(k_u2, exec_b, schema, q_uni_i, is_src=False)
            est_uni = estimate_edge_meng_wong(lp_i_u, lp_j_u, li_u, lj_u)

            # Multimodal ConditionalMixStudentT (C=2)
            q_mix_j = fit_conditional_mix_pseudo_prior(
                pilot_b, schema.shared_dst_idx, schema.priv_dst_idx, n_components=2
            )
            assert abs(float(jnp.sum(jnp.exp(q_mix_j.log_weights))) - 1.0) < 1e-12
            lp_i_m, lp_j_m = make_lifted_pair(base_model.spec, spec_b, schema, q_mix_j, q_uni_i)
            li_m = lift_node_draws(k_m1, exec_a, schema, q_mix_j, is_src=True)
            lj_m = lift_node_draws(k_m2, exec_b, schema, q_uni_i, is_src=False)
            est_mix = estimate_edge_meng_wong(lp_i_m, lp_j_m, li_m, lj_m)

            rows.append(
                {
                    "separation": sep,
                    "mode_distance_sigma": float(2.0 * np.sqrt(2.0) * sep / sigma_eta),
                    "seed": s,
                    "true_delta": true_delta,
                    "unimodal_delta": est_uni.delta,
                    "unimodal_abs_err": abs(est_uni.delta - true_delta),
                    "unimodal_var": est_uni.var,
                    "unimodal_overlap": est_uni.overlap,
                    "unimodal_needs_smc": int(est_uni.overlap < 0.05),
                    "mixture_delta": est_mix.delta,
                    "mixture_abs_err": abs(est_mix.delta - true_delta),
                    "mixture_var": est_mix.var,
                    "mixture_overlap": est_mix.overlap,
                    "mixture_needs_smc": int(est_mix.overlap < 0.05),
                }
            )

    summary: dict[str, Any] = {}
    for sep in separations:
        sub = [r for r in rows if r["separation"] == sep]
        uni_rmse = float(np.sqrt(np.mean([r["unimodal_abs_err"] ** 2 for r in sub])))
        mix_rmse = float(np.sqrt(np.mean([r["mixture_abs_err"] ** 2 for r in sub])))
        uni_ov = float(np.mean([r["unimodal_overlap"] for r in sub]))
        mix_ov = float(np.mean([r["mixture_overlap"] for r in sub]))
        summary[f"sep_{sep:.1f}"] = {
            "separation": sep,
            "mode_distance_sigma": float(sub[0]["mode_distance_sigma"]),
            "unimodal_rmse": uni_rmse,
            "mixture_rmse": mix_rmse,
            "rmse_reduction_factor": float(uni_rmse / max(mix_rmse, 1e-12)),
            "unimodal_overlap_mean": uni_ov,
            "mixture_overlap_mean": mix_ov,
            "overlap_gain_factor": float(mix_ov / max(uni_ov, 1e-12)),
            "unimodal_smc_trigger_rate": float(np.mean([r["unimodal_needs_smc"] for r in sub])),
            "mixture_smc_trigger_rate": float(np.mean([r["mixture_needs_smc"] for r in sub])),
        }
    return rows, summary


# =============================================================================
# 7. Incremental Online Model Attachment Benchmark (M = 12 -> 16 Hot-Reload)
# =============================================================================


def run_incremental_attachment_benchmark(
    family: list[ExactHybridModel],
    n_draws: int = 512,
    n_seeds: int = 3,
    k_neighbors: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Benchmark sequential M = 12 -> 16 incremental hot-reload vs. full rebuild & bridge."""
    models = [m.spec for m in family]
    true_lz = np.array([m.true_log_z for m in family], dtype=np.float64)
    m_start = 12
    m_total = len(family)
    rows: list[dict[str, Any]] = []

    for seed in range(n_seeds):
        root_key = jax.random.PRNGKey(88000 + 101 * seed)
        k_pilot, k_exec, k_base_p, k_base_e, k_seq = jax.random.split(root_key, 5)
        pilot_draws = sample_exact_posteriors(family, max(192, n_draws // 2), k_pilot)
        exec_draws = sample_exact_posteriors(family, n_draws, k_exec)

        # Build base M=12 graph once
        base_plan = plan_and_refine_fep_graph(
            models[:m_start],
            pilot_draws[:m_start],
            k_base_p,
            extra_chords_ratio=0.6,
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
        )
        base_sol, base_ests = execute_frozen_fep_graph(
            models[:m_start],
            exec_draws[:m_start],
            base_plan,
            k_base_e,
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
        )
        state = FEPGraphState(
            models=list(models[:m_start]),
            pilot_draws=list(pilot_draws[:m_start]),
            exec_draws=list(exec_draws[:m_start]),
            plan=base_plan,
            estimates=list(base_ests),
            solution=base_sol,
        )

        # Also initialize Independent Bridge Sampling log_z for base 12 models
        base_per_model_prop = max(n_draws, 8 * n_draws)
        lz_br_base, _ = run_independent_bridge_sampling(
            family[:m_start],
            pilot_draws[:m_start],
            exec_draws[:m_start],
            seed=91000 + 100 * seed,
            n_prop_draws=base_per_model_prop,
        )
        lz_br_list = list(lz_br_base)

        cum_inc_evals = 0
        cum_full_evals = 0
        cum_br_evals = 0
        cum_inc_time = 0.0
        cum_full_time = 0.0

        for step_idx, m_idx in enumerate(range(m_start, m_total)):
            m_cur = m_idx + 1
            ks = jax.random.fold_in(k_seq, 50 * step_idx + 7)
            k_ap, k_ae, k_fp, k_fe = jax.random.split(ks, 4)

            # 1. Incremental Hot-Reload (attach only k_neighbors=3 edges)
            state, info = attach_model_to_fep_graph(
                state,
                models[m_idx],
                pilot_draws[m_idx],
                exec_draws[m_idx],
                plan_key=k_ap,
                exec_key=k_ae,
                k_neighbors=k_neighbors,
                use_full_covariance=True,
                use_bidirectional_tier_c=True,
            )
            cum_inc_evals += info.total_evals
            cum_inc_time += info.wall_time_s
            inc_metrics = evaluate_log_evidences(
                np.asarray(state.solution.log_z_hat), true_lz[:m_cur]
            )

            # 2. Full Graph Rebuild from scratch on M_cur models
            t0 = time.perf_counter()
            full_plan = plan_and_refine_fep_graph(
                models[:m_cur],
                pilot_draws[:m_cur],
                k_fp,
                extra_chords_ratio=0.6,
                use_full_covariance=True,
                use_bidirectional_tier_c=True,
            )
            full_sol, full_ests = execute_frozen_fep_graph(
                models[:m_cur],
                exec_draws[:m_cur],
                full_plan,
                k_fe,
                use_full_covariance=True,
                use_bidirectional_tier_c=True,
            )
            dt_full = time.perf_counter() - t0
            full_evals = full_plan.plan_evals + sum(e.n_evals for e in full_ests)
            cum_full_evals += full_evals
            cum_full_time += dt_full
            full_metrics = evaluate_log_evidences(
                np.asarray(full_sol.log_z_hat), true_lz[:m_cur]
            )

            # 3. Independent Bridge Sampling (matched incremental eval budget for new model)
            t0 = time.perf_counter()
            n_prop_inc = max(n_draws, info.total_evals - n_draws)
            lz_br_new, br_evals_step = run_independent_bridge_sampling(
                [family[m_idx]],
                [pilot_draws[m_idx]],
                [exec_draws[m_idx]],
                seed=95000 + 100 * seed + m_idx,
                n_prop_draws=n_prop_inc,
            )
            dt_br = time.perf_counter() - t0
            lz_br_list.append(float(lz_br_new[0]))
            cum_br_evals += br_evals_step
            br_metrics = evaluate_log_evidences(
                np.asarray(lz_br_list, dtype=np.float64), true_lz[:m_cur]
            )

            for method_label, mkey, s_evals, c_evals, dt_s, n_e, n_c, met in [
                (
                    "Incremental Hot-Reload",
                    "incremental_attach",
                    info.total_evals,
                    cum_inc_evals,
                    info.wall_time_s,
                    len(state.plan.edges),
                    len(state.plan.cycles),
                    inc_metrics,
                ),
                (
                    "Full Graph Rebuild",
                    "full_rebuild",
                    full_evals,
                    cum_full_evals,
                    dt_full,
                    len(full_plan.edges),
                    len(full_plan.cycles),
                    full_metrics,
                ),
                (
                    "Independent Bridge Sampling",
                    "indep_bridge_inc",
                    br_evals_step,
                    cum_br_evals,
                    dt_br,
                    0,
                    0,
                    br_metrics,
                ),
            ]:
                rows.append(
                    {
                        "seed": seed,
                        "m_models": m_cur,
                        "attached_model": models[m_idx].name,
                        "method": method_label,
                        "method_key": mkey,
                        "step_evals": s_evals,
                        "cum_evals": c_evals,
                        "step_wall_time_s": dt_s,
                        "n_edges": n_e,
                        "n_cycles": n_c,
                        "new_cycles_added": info.new_cycles_added if mkey == "incremental_attach" else 0,
                        "max_new_cycle_holonomy": info.max_new_cycle_holonomy if mkey == "incremental_attach" else float("nan"),
                        **met,
                    }
                )

    summary: dict[str, Any] = {"by_step": {}, "cumulative_m12_to_m16": {}}
    for m_cur in range(m_start + 1, m_total + 1):
        summary["by_step"][str(m_cur)] = {}
        for mkey in ("incremental_attach", "full_rebuild", "indep_bridge_inc"):
            sub = [r for r in rows if r["m_models"] == m_cur and r["method_key"] == mkey]
            summary["by_step"][str(m_cur)][mkey] = {
                "step_evals_mean": float(np.mean([r["step_evals"] for r in sub])),
                "cum_evals_mean": float(np.mean([r["cum_evals"] for r in sub])),
                "step_wall_time_s_mean": float(np.mean([r["step_wall_time_s"] for r in sub])),
                "pairwise_bf_rmse_mean": float(np.mean([r["pairwise_bf_rmse"] for r in sub])),
                "pairwise_bf_rmse_sd": float(np.std([r["pairwise_bf_rmse"] for r in sub], ddof=1)),
                "posterior_tvd_mean": float(np.mean([r["posterior_tvd"] for r in sub])),
            }

    final_inc = summary["by_step"][str(m_total)]["incremental_attach"]
    final_full = summary["by_step"][str(m_total)]["full_rebuild"]
    final_br = summary["by_step"][str(m_total)]["indep_bridge_inc"]
    summary["cumulative_m12_to_m16"] = {
        "inc_cum_evals": final_inc["cum_evals_mean"],
        "full_cum_evals": final_full["cum_evals_mean"],
        "eval_savings_factor": float(final_full["cum_evals_mean"] / max(final_inc["cum_evals_mean"], 1.0)),
        "inc_final_rmse": final_inc["pairwise_bf_rmse_mean"],
        "full_final_rmse": final_full["pairwise_bf_rmse_mean"],
        "bridge_final_rmse": final_br["pairwise_bf_rmse_mean"],
        "inc_final_tvd": final_inc["posterior_tvd_mean"],
        "full_final_tvd": final_full["posterior_tvd_mean"],
        "bridge_final_tvd": final_br["posterior_tvd_mean"],
    }
    return rows, summary


# =============================================================================
# 8. Main Benchmark Entrypoint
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
            k_pilot, k_exec_draws, k_plan, k_exec, k_st_plan, k_st_exec = jax.random.split(root_key, 6)
            pilot_draws = sample_exact_posteriors(family, max(192, n_draws // 2), k_pilot)
            exec_draws = sample_exact_posteriors(family, n_draws, k_exec_draws)

            # 1) FEP Cycle-Closure Graph: Full-Covariance Generalized GLS vs. Diagonal-GLS (paired)
            t0 = time.perf_counter()
            plan = plan_and_refine_fep_graph(
                models,
                pilot_draws,
                k_plan,
                holonomy_thresh=3.0,
                max_refine_rounds=3,
                extra_chords_ratio=0.6,
                use_full_covariance=True,
                use_bidirectional_tier_c=True,
            )
            sol_gen, ests = execute_frozen_fep_graph(
                models,
                exec_draws,
                plan,
                k_exec,
                use_full_covariance=True,
                use_bidirectional_tier_c=True,
            )
            dt_fep = time.perf_counter() - t0
            fep_exec_evals = sum(e.n_evals for e in ests)
            fep_total_evals = plan.plan_evals + fep_exec_evals
            gen_metrics = evaluate_log_evidences(np.asarray(sol_gen.log_z_hat), true_log_z)

            # Paired Diagonal-GLS solve on the exact same edge estimates
            sol_diag = solve_cycle_closure_laplacian(
                n_models,
                plan.edges,
                ests,
                plan.cycles,
                use_full_covariance=False,
                use_bidirectional_blame=False,
            )
            diag_metrics = evaluate_log_evidences(np.asarray(sol_diag.log_z_hat), true_log_z)

            t_a = sum(1 for e in ests if e.tier_used == "tier_a_is")
            t_b = sum(1 for e in ests if e.tier_used == "tier_b_bridge")
            t_c = sum(1 for e in ests if e.tier_used.startswith("tier_c_smc"))
            tier_counts_agg["tier_a_is"] += t_a
            tier_counts_agg["tier_b_bridge"] += t_b
            tier_counts_agg["tier_c_smc"] += t_c

            bench_rows.append(
                {
                    "method": "FEP Graph (Gen. GLS)",
                    "method_key": "fep_gen_gls",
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
                    "max_holonomy_z": float(jnp.max(sol_gen.cycle_holonomy_z)) if plan.cycles else 0.0,
                    "global_chi2": sol_gen.global_chi2,
                    "cycle_df": sol_gen.cycle_df,
                    "chi2_per_df": sol_gen.global_chi2 / max(sol_gen.cycle_df, 1),
                    "max_abs_edge_corr": sol_gen.max_abs_edge_corr,
                    **gen_metrics,
                }
            )
            bench_rows.append(
                {
                    "method": "FEP Graph (Diag. GLS)",
                    "method_key": "fep_diag_gls",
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
                    "max_holonomy_z": float(jnp.max(sol_diag.cycle_holonomy_z)) if plan.cycles else 0.0,
                    "global_chi2": sol_diag.global_chi2,
                    "cycle_df": sol_diag.cycle_df,
                    "chi2_per_df": sol_diag.global_chi2 / max(sol_diag.cycle_df, 1),
                    "max_abs_edge_corr": 0.0,
                    **diag_metrics,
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
                    "tier_c_edges": sum(1 for e in ests_st if e.tier_used.startswith("tier_c_smc")),
                    "max_holonomy_z": 0.0,
                    "global_chi2": 0.0,
                    "cycle_df": 0,
                    "chi2_per_df": float("nan"),
                    "max_abs_edge_corr": 0.0,
                    **st_metrics,
                }
            )

            # 3) Independent Bridge Sampling per model (matched total eval budget)
            evals_per_model_target = max(n_draws, fep_total_evals // n_models)
            n_prop_draws = max(n_draws, evals_per_model_target - n_draws)
            t0 = time.perf_counter()
            lz_br, evals_br = run_independent_bridge_sampling(
                family, pilot_draws, exec_draws, seed=50000 + 100 * n_draws + seed, n_prop_draws=n_prop_draws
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
                    "global_chi2": 0.0,
                    "cycle_df": 0,
                    "chi2_per_df": float("nan"),
                    "max_abs_edge_corr": 0.0,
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
                family,
                seed=70000 + 100 * n_draws + seed,
                n_particles=n_particles_smc,
                n_betas=n_betas_smc,
                n_rejuv=n_rejuv_smc,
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
                    "global_chi2": 0.0,
                    "cycle_df": 0,
                    "chi2_per_df": float("nan"),
                    "max_abs_edge_corr": 0.0,
                    **smc_metrics,
                }
            )
        print(f"Completed budget N={n_draws} ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    tier_c_rows, tier_c_summary = run_bidirectional_tier_c_benchmark(family, n_draws=512, n_seeds=6)
    print(f"Completed Bidirectional Tier C benchmark ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    fault_rows, fault_summary = run_fault_localization_stress_test(family, n_draws=512)
    print(f"Completed Fault Localization stress test ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    bimodal_rows, bimodal_summary = run_bimodal_pseudo_prior_ablation(family, n_draws=512, n_seeds=8)
    print(f"Completed Bimodal Pseudo-Prior ablation ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    inc_rows, inc_summary = run_incremental_attachment_benchmark(family, n_draws=512, n_seeds=3, k_neighbors=3)
    print(f"Completed Incremental Attachment benchmark ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    write_results_csv(bench_rows, results_dir / "bench_results.csv")
    write_results_csv(tier_c_rows, results_dir / "tier_c_bidirectional.csv")
    write_results_csv(fault_rows, results_dir / "fault_localization.csv")
    write_results_csv(bimodal_rows, results_dir / "bimodal_ablation.csv")
    write_results_csv(inc_rows, results_dir / "incremental_attachment.csv")

    summary_by_method: dict[str, Any] = {}
    for m_key in ("fep_gen_gls", "fep_diag_gls", "spanning_tree", "indep_bridge", "indep_smc"):
        summary_by_method[m_key] = {}
        for nd in budgets:
            sub = [r for r in bench_rows if r["method_key"] == m_key and r["n_draws"] == nd]
            chi2_vals = [r["chi2_per_df"] for r in sub if np.isfinite(r["chi2_per_df"])]
            summary_by_method[m_key][str(nd)] = {
                "pairwise_bf_rmse_mean": float(np.mean([r["pairwise_bf_rmse"] for r in sub])),
                "pairwise_bf_rmse_sd": float(np.std([r["pairwise_bf_rmse"] for r in sub], ddof=1)),
                "posterior_tvd_mean": float(np.mean([r["posterior_tvd"] for r in sub])),
                "posterior_tvd_sd": float(np.std([r["posterior_tvd"] for r in sub], ddof=1)),
                "total_evals_mean": float(np.mean([r["total_evals"] for r in sub])),
                "wall_time_s_mean": float(np.mean([r["wall_time_s"] for r in sub])),
                "chi2_per_df_mean": float(np.mean(chi2_vals)) if chi2_vals else None,
                "max_abs_edge_corr_mean": float(np.mean([r["max_abs_edge_corr"] for r in sub])),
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
        "tier_c_bidirectional": tier_c_summary,
        "fault_localization": fault_summary,
        "bimodal_pseudo_prior": bimodal_summary,
        "incremental_attachment": inc_summary,
        "total_benchmark_wall_time_s": total_runtime,
    }
    write_results_json(payload, results_dir / "bench_summary.json")

    print(f"\nBenchmark completed in {total_runtime:.2f}s.")
    print("Tier counts (across all FEP runs):", tier_counts_agg)
    for nd in budgets:
        print(f"\n--- Budget N={nd} ---")
        for mk in ("fep_gen_gls", "fep_diag_gls", "spanning_tree", "indep_bridge", "indep_smc"):
            s = summary_by_method[mk][str(nd)]
            chi_str = f", chi2/df={s['chi2_per_df_mean']:.2f}" if s["chi2_per_df_mean"] is not None else ""
            print(
                f"  {mk:15s}: RMSE={s['pairwise_bf_rmse_mean']:.4f} +/- {s['pairwise_bf_rmse_sd']:.4f}, "
                f"TVD={s['posterior_tvd_mean']:.4f}, evals={s['total_evals_mean']:.0f}, "
                f"time={s['wall_time_s_mean']:.3f}s{chi_str}"
            )
    print("\nBidirectional Tier C summary:", json.dumps(tier_c_summary, indent=2))
    print("\nFault localization summary:", json.dumps(fault_summary, indent=2))
    print("\nBimodal pseudo-prior summary:", json.dumps(bimodal_summary, indent=2))
    print("\nIncremental attachment summary:", json.dumps(inc_summary["cumulative_m12_to_m16"], indent=2))


if __name__ == "__main__":
    main()
