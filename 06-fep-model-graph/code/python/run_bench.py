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

import blackjax
import blackjax.smc.resampling as bj_resampling
from blackjax.smc import extend_params as bj_extend_params
from blackjax.smc.tuning.from_particles import particles_covariance_matrix as bj_particles_cov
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
    EdgeEstimate,
    FEPGraphState,
    FrozenFEPGraphPlan,
    ModelSpec,
    _fit_smc_step_std,
    _run_edge_with_plan,
    attach_model_to_fep_graph,
    build_edge_schema,
    compute_edge_equivalence_classes,
    estimate_edge_direct_is,
    estimate_edge_meng_wong,
    estimate_edge_smc_bridge,
    estimate_edge_smc_bridge_bidirectional,
    estimate_independent_warp3_single,
    execute_frozen_fep_graph,
    fit_conditional_mix_pseudo_prior,
    fit_conditional_pseudo_prior,
    lift_node_draws,
    make_lifted_pair,
    plan_and_refine_fep_graph,
    rank_edges_with_ties,
    solve_cycle_closure_laplacian,
    solve_meng_wong_np,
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

        r, _, _, _, _, _, _, _, conv = solve_meng_wong_np(l_prop, l_post, max_iters=200, tol=1e-10)
        assert conv, f"Independent bridge BAR failed to converge for {m.spec.name}"
        log_zs[idx] = r
        total_evals += e_d.shape[0] + n_prop_draws

    return log_zs, total_evals


def run_independent_warp3_bridge_sampling(
    family: list[ExactHybridModel],
    pilot_draws: list[jax.Array],
    exec_draws: list[jax.Array],
    seed: int,
    n_prop_draws: int,
) -> tuple[np.ndarray, int]:
    """Independent per-model Warp-III Bridge Sampling (strict pilot/exec split)."""
    rng = np.random.default_rng(seed)
    log_zs = np.zeros(len(family), dtype=np.float64)
    total_evals = 0

    for idx, (m, p_d_j, e_d_j) in enumerate(zip(family, pilot_draws, exec_draws)):
        res = estimate_independent_warp3_single(
            lambda xs, m_ref=m: _model_log_prob_batch_np(m_ref, xs),
            np.asarray(p_d_j, dtype=np.float64),
            np.asarray(e_d_j, dtype=np.float64),
            rng,
            n_prop_draws=n_prop_draws,
            cov_inflate=1.0,
            max_iters=200,
            tol=1e-10,
        )
        assert res["bar_converged"], f"Independent Warp-III BAR failed to converge for {m.spec.name}"
        log_zs[idx] = float(res["log_z"])
        total_evals += int(res["n_evals"])

    return log_zs, total_evals


def _make_blackjax_adaptive_smc_runner(
    log_prob_fn,
    mu0: jax.Array,
    std0: jax.Array,
    n_particles: int = 512,
    n_mcmc_steps: int = 8,
    target_ess: float = 0.75,
):
    """Build a covariance-tuned BlackJAX Adaptive Tempered SMC runner for a hybrid model."""
    d = int(mu0.shape[0])
    var0 = std0**2
    log_norm0 = float(-0.5 * np.sum(np.log(2.0 * np.pi * np.asarray(var0))))

    def logprior_fn(x: jax.Array) -> jax.Array:
        return log_norm0 - 0.5 * jnp.sum(((x - mu0) ** 2) / var0)

    def loglikelihood_fn(x: jax.Array) -> jax.Array:
        return log_prob_fn(x) - logprior_fn(x)

    rmh_step = blackjax.rmh.build_kernel()

    def mcmc_step(rng, state, lpdf, cov_chol):
        def proposal(k, pos):
            return pos + (jax.random.normal(k, pos.shape) @ cov_chol.T)

        return rmh_step(rng, state, lpdf, proposal)

    def param_update(rng, smc_state, smc_info):
        del rng, smc_info
        cov = bj_particles_cov(smc_state.particles)
        scale = (2.38**2) / max(d, 1)
        cov_reg = scale * cov + 1e-6 * jnp.eye(d, dtype=jnp.float64)
        chol = jnp.linalg.cholesky(cov_reg)
        return bj_extend_params({"cov_chol": chol})

    init_param = bj_extend_params(
        {"cov_chol": jnp.diag(std0 * (2.38 / np.sqrt(max(d, 1))))}
    )

    smc = blackjax.smc.inner_kernel_tuning.as_top_level_api(
        smc_algorithm=blackjax.adaptive_tempered_smc,
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
        mcmc_step_fn=mcmc_step,
        mcmc_init_fn=blackjax.rmh.init,
        resampling_fn=bj_resampling.systematic,
        mcmc_parameter_update_fn=param_update,
        initial_parameter_value=init_param,
        num_mcmc_steps=n_mcmc_steps,
        target_ess=target_ess,
    )
    step_jit = jax.jit(smc.step)

    def run(key: jax.Array) -> dict[str, Any]:
        t0 = time.perf_counter()
        k_init, k_run = jax.random.split(key)
        init_particles = (
            mu0[None, :]
            + jax.random.normal(k_init, (n_particles, d), dtype=jnp.float64) * std0[None, :]
        )
        state = smc.init(init_particles)
        log_z_acc = 0.0
        n_steps = 0
        k_cur = k_run
        while float(state.sampler_state.tempering_param) < 1.0 and n_steps < 120:
            k_cur, k_step = jax.random.split(k_cur)
            state, info = step_jit(k_step, state)
            log_z_acc += float(info.log_likelihood_increment)
            n_steps += 1
        state.sampler_state.particles.block_until_ready()
        wall = time.perf_counter() - t0
        beta_end = float(state.sampler_state.tempering_param)
        n_evals = int(n_steps * n_particles * (n_mcmc_steps + 3))
        return {
            "log_z_hat": float(log_z_acc),
            "n_steps": n_steps,
            "beta_end": beta_end,
            "n_evals": n_evals,
            "wall_s": wall,
        }

    return run


def run_blackjax_adaptive_smc_16model(
    family: list[ExactHybridModel],
    n_particles: int = 512,
    n_seeds: int = 5,
) -> dict[str, Any]:
    """Run covariance-tuned BlackJAX Adaptive Tempered SMC on the 16-model synthetic suite."""
    true_log_z = np.array([m.true_log_z for m in family], dtype=np.float64)
    ref_u_mu = jnp.asarray([1.0, 2.0] * (SHARED_DIM // 2), dtype=jnp.float64)
    ref_u_std = jnp.asarray([1.5, 2.5] * (SHARED_DIM // 2), dtype=jnp.float64)
    runners = [
        _make_blackjax_adaptive_smc_runner(
            m.spec.log_prob,
            jnp.concatenate([ref_u_mu, jnp.asarray(m.beta_prior_mean, dtype=jnp.float64)]),
            jnp.concatenate([ref_u_std, jnp.asarray(m.beta_prior_std, dtype=jnp.float64)]),
            n_particles=n_particles,
        )
        for m in family
    ]
    rows = []
    for seed in range(n_seeds):
        lz_smc = np.zeros(len(family), dtype=np.float64)
        ev_smc = 0
        wall_smc = 0.0
        beta_ends = []
        for idx, runner in enumerate(runners):
            out = runner(jax.random.PRNGKey(90000 + 100 * seed + idx))
            lz_smc[idx] = out["log_z_hat"]
            ev_smc += out["n_evals"]
            wall_smc += out["wall_s"]
            beta_ends.append(out["beta_end"])
        m_smc = evaluate_log_evidences(lz_smc, true_log_z)
        rows.append({
            "seed": seed,
            "total_evals": ev_smc,
            "wall_s": wall_smc,
            "min_beta_end": float(np.min(beta_ends)),
            **m_smc,
        })
    return {
        "n_particles": n_particles,
        "n_seeds": n_seeds,
        "pairwise_bf_rmse_mean": float(np.mean([r["pairwise_bf_rmse"] for r in rows])),
        "pairwise_bf_rmse_sd": float(np.std([r["pairwise_bf_rmse"] for r in rows], ddof=1)),
        "posterior_tvd_mean": float(np.mean([r["posterior_tvd"] for r in rows])),
        "posterior_tvd_sd": float(np.std([r["posterior_tvd"] for r in rows], ddof=1)),
        "total_evals_mean": float(np.mean([r["total_evals"] for r in rows])),
        "wall_time_s_mean": float(np.mean([r["wall_s"] for r in rows])),
        "min_beta_end": float(np.min([r["min_beta_end"] for r in rows])),
    }


def run_factored_independent_bridge_sampling(
    family: list[ExactHybridModel],
    pilot_draws: list[jax.Array],
    exec_draws: list[jax.Array],
    seed: int,
    n_prop_draws: int,
) -> tuple[np.ndarray, int]:
    """Independent per-model Meng-Wong bridge sampling after analytically factoring out
    the known normalized 10D Rosenbrock block u (integrating only beta)."""
    rng = np.random.default_rng(seed)
    log_zs = np.zeros(len(family), dtype=np.float64)
    total_evals = 0

    for idx, (m, p_d_j, e_d_j) in enumerate(zip(family, pilot_draws, exec_draws)):
        p_b = np.asarray(p_d_j, dtype=np.float64)[:, SHARED_DIM:]
        e_b = np.asarray(e_d_j, dtype=np.float64)[:, SHARED_DIM:]
        d = p_b.shape[1]
        mu = np.mean(p_b, axis=0)
        centered = p_b - mu[None, :]
        cov = (centered.T @ centered) / max(p_b.shape[0] - 1, 1)
        cov = 0.5 * (cov + cov.T) * 1.15 + 1e-4 * np.eye(d, dtype=np.float64)
        L = np.linalg.cholesky(cov)
        L_inv = np.linalg.inv(L)
        log_det_L = float(np.sum(np.log(np.diag(L))))
        prop_const = -0.5 * d * np.log(2.0 * np.pi) - log_det_L

        prop_samples = mu[None, :] + rng.normal(0.0, 1.0, size=(n_prop_draws, d)) @ L.T

        def _log_q(bs: np.ndarray) -> np.ndarray:
            z = (bs - mu[None, :]) @ L_inv.T
            return prop_const - 0.5 * np.sum(z**2, axis=-1)

        def _log_p_beta(bs: np.ndarray) -> np.ndarray:
            lp_b = m.beta_prior_const - 0.5 * np.sum(
                ((bs - m.beta_prior_mean[None, :]) ** 2) / m.beta_prior_var_np[None, :], axis=-1
            )
            resid = m.y_np[None, :] - bs @ m.X_np.T
            ll = m.lik_const - 0.5 * m.inv_sig2 * np.sum(resid**2, axis=-1)
            return lp_b + ll

        l_prop = _log_p_beta(prop_samples) - _log_q(prop_samples)
        l_post = _log_p_beta(e_b) - _log_q(e_b)
        r, _, _, _, _, _, _, _, conv = solve_meng_wong_np(l_prop, l_post, max_iters=200, tol=1e-10)
        assert conv, f"Factored bridge BAR failed to converge for {m.spec.name}"
        log_zs[idx] = r
        total_evals += e_b.shape[0] + n_prop_draws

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
    n_seeds: int = 12,
    n_betas: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Head-to-head matched-budget comparison of Unidirectional vs. Bidirectional Tier C SMC.

    Fits proposal scales (`step_std_fwd`, `step_std_rev`) strictly from Phase 1 pilot
    draws (never execution particles) and benchmarks both prespecified equal weighting
    `(delta_fwd - delta_rev)/2` and inverse-variance weighting (`ivw`).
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
        k_p, k_pli, k_plj = jax.random.split(jax.random.fold_in(base_key, 100 * i + j), 3)
        pilot_draws = sample_exact_posteriors(family, 256, k_p)
        q_pj = fit_conditional_pseudo_prior(pilot_draws[j], sch.shared_dst_idx, sch.priv_dst_idx)
        q_pi = fit_conditional_pseudo_prior(pilot_draws[i], sch.shared_src_idx, sch.priv_src_idx)
        log_P_i, log_P_j = make_lifted_pair(models[i], models[j], sch, q_pj, q_pi)

        # Fit frozen SMC proposal scales strictly from Phase 1 pilot draws
        pilot_li = lift_node_draws(k_pli, pilot_draws[i], sch, q_pj, is_src=True)
        pilot_lj = lift_node_draws(k_plj, pilot_draws[j], sch, q_pi, is_src=False)
        step_std_fwd = _fit_smc_step_std(pilot_li)
        step_std_rev = _fit_smc_step_std(pilot_lj)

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
                log_P_i,
                log_P_j,
                init_uni,
                k_smc,
                n_betas=n_betas,
                step_std=step_std_fwd,
            )
            est_bi_eq = estimate_edge_smc_bridge_bidirectional(
                log_P_i,
                log_P_j,
                li,
                lj,
                k_smc,
                n_reps=n_reps,
                n_betas=n_betas,
                step_std_fwd=step_std_fwd,
                step_std_rev=step_std_rev,
                pooling="equal",
            )
            # Compute IVW pooling from the exact same forward/reverse estimates
            w_f = 1.0 / est_bi_eq.var_fwd
            w_r = 1.0 / est_bi_eq.var_rev
            bi_ivw_delta = float((w_f * est_bi_eq.delta_fwd + w_r * (-est_bi_eq.delta_rev)) / (w_f + w_r))

            rows.append(
                {
                    "regime": regime,
                    "edge": f"{models[i].name}->{models[j].name}",
                    "seed": s,
                    "true_delta": true_delta,
                    "uni_delta": est_uni.delta,
                    "uni_err": est_uni.delta - true_delta,
                    "uni_abs_err": abs(est_uni.delta - true_delta),
                    "uni_var": est_uni.var,
                    "uni_evals": est_uni.n_evals,
                    "bi_eq_delta": est_bi_eq.delta,
                    "bi_eq_err": est_bi_eq.delta - true_delta,
                    "bi_eq_abs_err": abs(est_bi_eq.delta - true_delta),
                    "bi_ivw_delta": bi_ivw_delta,
                    "bi_ivw_err": bi_ivw_delta - true_delta,
                    "bi_ivw_abs_err": abs(bi_ivw_delta - true_delta),
                    "bi_delta": est_bi_eq.delta,
                    "bi_abs_err": abs(est_bi_eq.delta - true_delta),
                    "bi_var": est_bi_eq.var,
                    "bi_evals": est_bi_eq.n_evals,
                    "bi_discrepancy_z": est_bi_eq.bi_discrepancy_z,
                    "delta_fwd": est_bi_eq.delta_fwd,
                    "delta_rev": est_bi_eq.delta_rev,
                }
            )

    def _agg_regime(sub: list[dict[str, Any]]) -> dict[str, Any]:
        uni_e = np.array([r["uni_err"] for r in sub], dtype=np.float64)
        eq_e = np.array([r["bi_eq_err"] for r in sub], dtype=np.float64)
        ivw_e = np.array([r["bi_ivw_err"] for r in sub], dtype=np.float64)
        z_bi = np.array([r["bi_discrepancy_z"] for r in sub], dtype=np.float64)
        return {
            "n_seeds": len(sub),
            "matched_evals": int(sub[0]["bi_evals"]),
            "uni_bias": float(np.mean(uni_e)),
            "uni_sd": float(np.std(uni_e, ddof=1)),
            "uni_rmse": float(np.sqrt(np.mean(uni_e**2))),
            "uni_mae": float(np.mean(np.abs(uni_e))),
            "bi_eq_bias": float(np.mean(eq_e)),
            "bi_eq_sd": float(np.std(eq_e, ddof=1)),
            "bi_eq_rmse": float(np.sqrt(np.mean(eq_e**2))),
            "bi_eq_mae": float(np.mean(np.abs(eq_e))),
            "bi_ivw_bias": float(np.mean(ivw_e)),
            "bi_ivw_sd": float(np.std(ivw_e, ddof=1)),
            "bi_ivw_rmse": float(np.sqrt(np.mean(ivw_e**2))),
            "bi_ivw_mae": float(np.mean(np.abs(ivw_e))),
            "bi_discrepancy_z_median": float(np.median(z_bi)),
            "bi_alarm_rate_gt3": float(np.mean(z_bi > 3.0)),
        }

    hard = [r for r in rows if r["regime"] == "hard_shifted"]
    clean = [r for r in rows if r["regime"] == "clean_overlap"]
    summary = {
        "hard_shifted": _agg_regime(hard),
        "clean_overlap": _agg_regime(clean),
    }
    return rows, summary


# =============================================================================
# 5. Synthetic Silent Mode-Drop Corruption & Blame Localization Stress Test
# =============================================================================


def _audit_single_edge_directional_is(
    models: list[ModelSpec],
    ep: Any,
    exec_draws: list[jax.Array],
    key: jax.Array,
) -> tuple[float, float, float, float, int]:
    """On-demand forward (i->j) and reverse (j->i) Direct IS audit for a single edge."""
    m_i, m_j = models[ep.schema.src], models[ep.schema.dst]
    log_P_i, log_P_j = make_lifted_pair(m_i, m_j, ep.schema, ep.q_priv_j, ep.q_priv_i)
    k_i, k_j = jax.random.split(key)
    li = lift_node_draws(k_i, exec_draws[ep.schema.src], ep.schema, ep.q_priv_j, is_src=True)
    lj = lift_node_draws(k_j, exec_draws[ep.schema.dst], ep.schema, ep.q_priv_i, is_src=False)
    ef = estimate_edge_direct_is(log_P_i, log_P_j, li)
    er = estimate_edge_direct_is(log_P_j, log_P_i, lj)
    return ef.delta, max(ef.var, 1e-6), er.delta, max(er.var, 1e-6), ef.n_evals + er.n_evals


def run_blinded_single_edge_control(
    family: list[ExactHybridModel],
    plan_2c: FrozenFEPGraphPlan,
    k_blind_base: jax.Array,
    n_draws: int = 512,
    holonomy_thresh: float = 3.0,
    tie_tol: float = 1e-8,
    n_blind_edge_trials: int = 12,
) -> dict[str, Any]:
    """Blinded upstream single-edge draw corruption strictly through the frozen edge executor."""
    models = [m.spec for m in family]
    n_edges = len(plan_2c.edges)
    blind_edge_alarms = 0
    blind_edge_detected_bi_unique = 0
    blind_edge_uncond_bi_unique = 0
    rng_blind = np.random.default_rng(9999)
    for t in range(n_blind_edge_trials):
        kd, ke, ka_base = jax.random.split(jax.random.fold_in(k_blind_base, 3000 + t), 3)
        ed = sample_exact_posteriors(family, n_draws, kd)
        c_edge = int(rng_blind.integers(0, n_edges))
        edge_keys = jax.random.split(ke, n_edges)
        ests_b = []
        for idx_e, (ep_e, ek_e) in enumerate(zip(plan_2c.edge_plans, edge_keys)):
            d_src = ed[ep_e.schema.src]
            if idx_e == c_edge:
                arr_s = np.asarray(d_src, dtype=np.float64).copy()
                arr_s[:, SHARED_DIM] += 1.25  # shift intercept b0 by +1.25 on this edge's forward draw
                d_src = jnp.asarray(arr_s, dtype=jnp.float64)
            est_e = _run_edge_with_plan(
                models,
                ep_e,
                d_src,
                ed[ep_e.schema.dst],
                ek_e,
                use_bidirectional_tier_c=plan_2c.use_bidirectional_tier_c,
                require_bar_convergence=True,
            )
            ests_b.append(est_e)

        sol_bg = solve_cycle_closure_laplacian(
            len(models), plan_2c.edges, ests_b, plan_2c.cycles,
            use_full_covariance=True, use_bidirectional_blame=False,
        )
        alarm_b = float(jnp.max(sol_bg.cycle_holonomy_z)) > holonomy_thresh
        if alarm_b:
            blind_edge_alarms += 1
            bg_scores = np.asarray(sol_bg.edge_loeo_blame_z, dtype=np.float64)
            rk_bg = rank_edges_with_ties(bg_scores, c_edge, tie_tol=tie_tol, shortlist_k=3)
            shortlist_b = rk_bg["shortlist_edges"]
            aud_ks = jax.random.split(ka_base, max(len(shortlist_b), 1))
            ests_b_aud = list(ests_b)
            for e_idx, ka in zip(shortlist_b, aud_ks):
                ep_e = plan_2c.edge_plans[e_idx]
                m_i, m_j = models[ep_e.schema.src], models[ep_e.schema.dst]
                lp_i, lp_j = make_lifted_pair(m_i, m_j, ep_e.schema, ep_e.q_priv_j, ep_e.q_priv_i)
                k1, k2 = jax.random.split(ka)
                d_src_use = ed[ep_e.schema.src]
                if e_idx == c_edge:
                    arr_s = np.asarray(d_src_use, dtype=np.float64).copy()
                    arr_s[:, SHARED_DIM] += 1.25
                    d_src_use = jnp.asarray(arr_s, dtype=jnp.float64)
                li = lift_node_draws(k1, d_src_use, ep_e.schema, ep_e.q_priv_j, is_src=True)
                lj = lift_node_draws(k2, ed[ep_e.schema.dst], ep_e.schema, ep_e.q_priv_i, is_src=False)
                ef = estimate_edge_direct_is(lp_i, lp_j, li)
                er = estimate_edge_direct_is(lp_j, lp_i, lj)
                bi_z = float(abs(ef.delta + er.delta) / np.sqrt(max(ef.var, 1e-6) + max(er.var, 1e-6)))
                ests_b_aud[e_idx] = replace(ests_b_aud[e_idx], bi_discrepancy_z=bi_z)
            sol_ba = solve_cycle_closure_laplacian(
                len(models), plan_2c.edges, ests_b_aud, plan_2c.cycles,
                use_full_covariance=True, use_bidirectional_blame=True,
            )
            rk_ba = rank_edges_with_ties(
                np.asarray(sol_ba.edge_blame_z, dtype=np.float64), c_edge, tie_tol=tie_tol, shortlist_k=3
            )
            if rk_ba["unique_top1"]:
                blind_edge_detected_bi_unique += 1
                blind_edge_uncond_bi_unique += 1

    return {
        "blind_edge_n": n_blind_edge_trials,
        "blind_edge_alarms": blind_edge_alarms,
        "blind_edge_alarm_rate": float(blind_edge_alarms / n_blind_edge_trials),
        "blind_edge_detected_unique_top1": float(blind_edge_detected_bi_unique / max(blind_edge_alarms, 1)),
        "blind_edge_uncond_unique_top1": float(blind_edge_uncond_bi_unique / n_blind_edge_trials),
    }


def run_fault_localization_stress_test(
    family: list[ExactHybridModel],
    n_draws: int = 512,
    holonomy_thresh: float = 3.0,
    tie_tol: float = 1e-8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Controlled single-edge injected-bias localization with explicit structural-tie accounting,
    genuinely on-demand directional auditing, plus blinded upstream corruption and independent
    clean-graph calibration controls.
    """
    models = [m.spec for m in family]
    base_key = jax.random.PRNGKey(9001)
    k_pilot, k_plan, k_exec_base, k_blind_base = jax.random.split(base_key, 4)

    pilot_draws = sample_exact_posteriors(family, n_draws // 2, k_pilot)
    plan_2c = plan_and_refine_fep_graph(
        models, pilot_draws, k_plan, extra_chords_ratio=0.85, spanning_tree_only=False
    )
    plan_st = plan_and_refine_fep_graph(
        models, pilot_draws, k_plan, spanning_tree_only=True
    )

    n_edges = len(plan_2c.edges)
    equiv_classes, edge_class_ids = compute_edge_equivalence_classes(n_edges, plan_2c.cycles)
    tied_classes = [cls for cls in equiv_classes if len(cls) > 1]
    n_structurally_tied_edges = sum(len(cls) for cls in tied_classes)

    magnitudes = [0.0, 0.5, 1.0, 2.0, 4.0]
    trials_per_mag = 12
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(777)

    clean_runs = []
    clean_exec_draws = []
    for t in range(trials_per_mag):
        k_draw, k_exec = jax.random.split(jax.random.fold_in(k_exec_base, 100 + t), 2)
        exec_draws = sample_exact_posteriors(family, n_draws, k_draw)
        _, base_ests = execute_frozen_fep_graph(models, exec_draws, plan_2c, k_exec)
        clean_runs.append(base_ests)
        clean_exec_draws.append(exec_draws)

    for mag_idx, mag in enumerate(magnitudes):
        for t in range(trials_per_mag):
            base_ests = clean_runs[t]
            exec_draws = clean_exec_draws[t]
            corrupted_edge = int(rng.integers(0, n_edges))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            mod_ests = list(base_ests)
            if mag > 0.0:
                orig = mod_ests[corrupted_edge]
                mod_ests[corrupted_edge] = replace(orig, delta=orig.delta + sign * mag)

            # 1. Diagonal-GLS LOEO
            sol_diag = solve_cycle_closure_laplacian(
                len(models),
                plan_2c.edges,
                mod_ests,
                plan_2c.cycles,
                use_full_covariance=False,
                use_bidirectional_blame=False,
            )
            blames_diag = np.asarray(sol_diag.edge_loeo_blame_z, dtype=np.float64)
            rk_diag = rank_edges_with_ties(blames_diag, corrupted_edge, tie_tol=tie_tol, shortlist_k=3)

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
            rk_gen = rank_edges_with_ties(blames_gen, corrupted_edge, tie_tol=tie_tol, shortlist_k=3)

            # 3. Genuinely On-Demand Directional Audit on the tie-expanded Top-3 LOEO shortlist
            mod_ests_bi = list(mod_ests)
            audit_evals = 0
            audit_edges_count = 0
            if alarm_hol:
                shortlist = rk_gen["shortlist_edges"]
                audit_edges_count = len(shortlist)
                k_aud_base = jax.random.fold_in(k_exec_base, 10000 + 100 * mag_idx + t)
                aud_keys = jax.random.split(k_aud_base, max(len(shortlist), 1))
                for e_idx, ka in zip(shortlist, aud_keys):
                    dfwd, vfwd, drev, vrev, ev_cnt = _audit_single_edge_directional_is(
                        models, plan_2c.edge_plans[e_idx], exec_draws, ka
                    )
                    audit_evals += ev_cnt
                    # Controlled one-way injection model: same shift enters forward measurement
                    if mag > 0.0 and e_idx == corrupted_edge:
                        dfwd_eff = dfwd + sign * mag
                    else:
                        dfwd_eff = dfwd
                    bi_z = float(abs(dfwd_eff + drev) / np.sqrt(vfwd + vrev))
                    mod_ests_bi[e_idx] = replace(mod_ests_bi[e_idx], bi_discrepancy_z=bi_z)

            sol_bi = solve_cycle_closure_laplacian(
                len(models),
                plan_2c.edges,
                mod_ests_bi,
                plan_2c.cycles,
                use_full_covariance=True,
                use_bidirectional_blame=True,
            )
            blames_bi = np.asarray(sol_bi.edge_blame_z, dtype=np.float64)
            rk_bi = rank_edges_with_ties(blames_bi, corrupted_edge, tie_tol=tie_tol, shortlist_k=3)

            clean_mask = np.ones(n_edges, dtype=bool)
            if mag > 0.0:
                clean_mask[corrupted_edge] = False

            in_struct_tie_class = int(
                len(equiv_classes[edge_class_ids[corrupted_edge]]) > 1
            ) if mag > 0.0 else 0

            rows.append(
                {
                    "magnitude_nats": mag,
                    "trial": t,
                    "corrupted_edge": corrupted_edge if mag > 0.0 else -1,
                    "in_structural_tie_class": in_struct_tie_class,
                    "max_holonomy_z": max_hol,
                    "max_holonomy_z_diag": max_hol_diag,
                    "global_chi2": sol_gen.global_chi2,
                    "cycle_df": sol_gen.cycle_df,
                    "chi2_pval": chi2_pval,
                    "alarm_holonomy": int(alarm_hol),
                    "alarm_chi2": int(alarm_chi2),
                    "diag_unique_top1": int(rk_diag["unique_top1"]) if mag > 0.0 else 0,
                    "diag_tied_top1": int(rk_diag["tied_top1"]) if mag > 0.0 else 0,
                    "diag_shortlist_hit": int(rk_diag["in_shortlist"]) if mag > 0.0 else 0,
                    "gen_unique_top1": int(rk_gen["unique_top1"]) if mag > 0.0 else 0,
                    "gen_tied_top1": int(rk_gen["tied_top1"]) if mag > 0.0 else 0,
                    "gen_shortlist_hit": int(rk_gen["in_shortlist"]) if mag > 0.0 else 0,
                    "bi_unique_top1": int(rk_bi["unique_top1"]) if mag > 0.0 else 0,
                    "bi_tied_top1": int(rk_bi["tied_top1"]) if mag > 0.0 else 0,
                    "bi_shortlist_hit": int(rk_bi["in_shortlist"]) if mag > 0.0 else 0,
                    "audit_edges_count": audit_edges_count,
                    "audit_evals": audit_evals,
                    "corrupted_edge_blame_z": float(blames_bi[corrupted_edge]) if mag > 0.0 else float("nan"),
                    "max_clean_edge_blame_z": float(np.max(blames_bi[clean_mask])),
                    "corrupted_edge_loeo_z": float(blames_gen[corrupted_edge]) if mag > 0.0 else float("nan"),
                    "max_clean_edge_loeo_z": float(np.max(blames_gen[clean_mask])),
                    "spanning_tree_alarm": 0,
                }
            )

    # 4. Blinded upstream corruption & independent clean-graph controls (fresh runs)
    n_null_indep = 24
    null_indep_alarms = 0
    for t in range(n_null_indep):
        kd, ke = jax.random.split(jax.random.fold_in(k_blind_base, 1000 + t), 2)
        ed = sample_exact_posteriors(family, n_draws, kd)
        sol_c, _ = execute_frozen_fep_graph(models, ed, plan_2c, ke)
        if float(jnp.max(sol_c.cycle_holonomy_z)) > holonomy_thresh:
            null_indep_alarms += 1

    # Blinded upstream vertex corruption: shift posterior draws of a shared vertex (node 4, M05)
    # on a subset of coordinates so incident edges respond coherently (near B*b) vs asymmetrically
    n_vertex_trials = 12
    vertex_alarms = 0
    vertex_target = 4  # M05_all_lin
    for t in range(n_vertex_trials):
        kd, ke = jax.random.split(jax.random.fold_in(k_blind_base, 2000 + t), 2)
        ed = sample_exact_posteriors(family, n_draws, kd)
        # Simulate a severe missed-mode / truncated posterior at vertex 4 (shift b_x4 and b_x1)
        ed_corrupt = list(ed)
        arr = np.asarray(ed_corrupt[vertex_target], dtype=np.float64).copy()
        arr[:, SHARED_DIM + 1] += 0.65  # shift shared slope b_x1 by ~8 posterior SDs
        ed_corrupt[vertex_target] = jnp.asarray(arr, dtype=jnp.float64)
        sol_v, _ = execute_frozen_fep_graph(models, ed_corrupt, plan_2c, ke)
        if float(jnp.max(sol_v.cycle_holonomy_z)) > holonomy_thresh:
            vertex_alarms += 1

    # Blinded upstream single-edge draw corruption strictly through the frozen edge executor
    blind_edge_res = run_blinded_single_edge_control(
        family,
        plan_2c,
        k_blind_base,
        n_draws=n_draws,
        holonomy_thresh=holonomy_thresh,
        tie_tol=tie_tol,
        n_blind_edge_trials=12,
    )

    corrupt_rows = [r for r in rows if r["magnitude_nats"] > 0.0]
    strong_rows = [r for r in rows if r["magnitude_nats"] >= 1.0]
    null_rows = [r for r in rows if r["magnitude_nats"] == 0.0]

    fault_summary = {
        "n_edges_2connected": n_edges,
        "n_cycles_2connected": len(plan_2c.cycles),
        "n_edges_spanning_tree": len(plan_st.edges),
        "tie_tol": tie_tol,
        "n_structural_equiv_classes": len(equiv_classes),
        "structural_tie_classes": tied_classes,
        "n_structurally_tied_edges": n_structurally_tied_edges,
        "null_false_positive_rate_holonomy": float(np.mean([r["alarm_holonomy"] for r in null_rows])),
        "overall_alarm_recall_holonomy": float(np.mean([r["alarm_holonomy"] for r in corrupt_rows])),
        "strong_ge1nat_alarm_recall_holonomy": float(np.mean([r["alarm_holonomy"] for r in strong_rows])),
        "diag_strong_ge1nat_unique_top1": float(np.mean([r["diag_unique_top1"] for r in strong_rows])),
        "diag_strong_ge1nat_tied_top1": float(np.mean([r["diag_tied_top1"] for r in strong_rows])),
        "diag_strong_ge1nat_shortlist": float(np.mean([r["diag_shortlist_hit"] for r in strong_rows])),
        "gen_strong_ge1nat_unique_top1": float(np.mean([r["gen_unique_top1"] for r in strong_rows])),
        "gen_strong_ge1nat_tied_top1": float(np.mean([r["gen_tied_top1"] for r in strong_rows])),
        "gen_strong_ge1nat_shortlist": float(np.mean([r["gen_shortlist_hit"] for r in strong_rows])),
        "bi_overall_unique_top1": float(np.mean([r["bi_unique_top1"] for r in corrupt_rows])),
        "bi_strong_ge1nat_unique_top1": float(np.mean([r["bi_unique_top1"] for r in strong_rows])),
        "bi_strong_ge1nat_shortlist": float(np.mean([r["bi_shortlist_hit"] for r in strong_rows])),
        "mean_audit_edges_on_alarm": float(np.mean([r["audit_edges_count"] for r in corrupt_rows if r["alarm_holonomy"]])),
        "mean_audit_evals_on_alarm": float(np.mean([r["audit_evals"] for r in corrupt_rows if r["alarm_holonomy"]])),
        "spanning_tree_alarm_recall": 0.0,
        "blinded_controls": {
            "indep_clean_n": n_null_indep,
            "indep_clean_alarm_rate": float(null_indep_alarms / n_null_indep),
            "vertex_corruption_n": n_vertex_trials,
            "vertex_corruption_alarm_rate": float(vertex_alarms / n_vertex_trials),
            "blind_edge_n": blind_edge_res["blind_edge_n"],
            "blind_edge_alarm_rate": blind_edge_res["blind_edge_alarm_rate"],
            "blind_edge_detected_unique_top1": blind_edge_res["blind_edge_detected_unique_top1"],
            "blind_edge_uncond_unique_top1": blind_edge_res["blind_edge_uncond_unique_top1"],
        },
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

    # Failure-mode control: single-mode pilot at s=3.0 (30.3 sigma) with complete bimodal execution draws
    sep_fail = 3.0
    shift_fail = np.array([sep_fail, sep_fail], dtype=np.float64)
    shift_fail_j = jnp.asarray(shift_fail, dtype=jnp.float64)

    def _lp_fail(theta: jax.Array) -> jax.Array:
        th_a, eta = theta[:-2], theta[-2:]
        lin = th_a[-2:] @ coupling_j.T
        lp1 = log_norm_eta - 0.5 * inv_var_eta * jnp.sum((eta - (lin + shift_fail_j)) ** 2)
        lp2 = log_norm_eta - 0.5 * inv_var_eta * jnp.sum((eta - (lin - shift_fail_j)) ** 2)
        return base_model.spec.log_prob(th_a) + true_delta + jnp.logaddexp(lp1, lp2) - jnp.log(2.0)

    def _lp_fail_batch(thetas: jax.Array) -> jax.Array:
        xs = np.asarray(thetas, dtype=np.float64)
        th_a, eta = xs[:, :-2], xs[:, -2:]
        lin = th_a[:, -2:] @ coupling.T
        lp1 = log_norm_eta - 0.5 * inv_var_eta * np.sum((eta - (lin + shift_fail[None, :])) ** 2, axis=-1)
        lp2 = log_norm_eta - 0.5 * inv_var_eta * np.sum((eta - (lin - shift_fail[None, :])) ** 2, axis=-1)
        return jnp.asarray(
            _model_log_prob_batch_np(base_model, th_a) + true_delta + np.logaddexp(lp1, lp2) - np.log(2.0),
            dtype=jnp.float64,
        )

    spec_fail = ModelSpec(
        name="M_bimodal_single_mode_pilot",
        param_names=base_model.spec.param_names + ("eta_1", "eta_2"),
        log_prob=_lp_fail,
        log_prob_batch=_lp_fail_batch,
    )
    sch_fail = build_edge_schema(base_model.spec, spec_fail, 0, 1)

    def _sample_fail_pair(n_s: int, key_s: jax.Array, single_mode: bool) -> tuple[jax.Array, jax.Array]:
        k_a, k_b_base, k_sign, k_noise = jax.random.split(key_s, 4)
        draws_a = sample_exact_posteriors([base_model], n_s, k_a)[0]
        draws_b_base = sample_exact_posteriors([base_model], n_s, k_b_base)[0]
        b12_np = np.asarray(draws_b_base[:, -2:], dtype=np.float64)
        if single_mode:
            signs = np.ones((n_s,), dtype=np.float64)
        else:
            signs = np.where(np.asarray(jax.random.bernoulli(k_sign, 0.5, shape=(n_s,))), 1.0, -1.0)
        eps = np.asarray(jax.random.normal(k_noise, (n_s, 2), dtype=np.float64)) * sigma_eta
        eta = b12_np @ coupling.T + signs[:, None] * shift_fail[None, :] + eps
        draws_b = jnp.concatenate([draws_b_base, jnp.asarray(eta, dtype=jnp.float64)], axis=-1)
        return draws_a, draws_b

    sm_errs_mix, sm_ovs_mix, sm_esc_mix = [], [], []
    sm_errs_uni, sm_ovs_uni, sm_esc_uni = [], [], []
    for s in range(n_seeds):
        ks = jax.random.fold_in(base_key, 99000 + 31 * s)
        k_p, k_e, k_u1, k_u2, k_m1, k_m2 = jax.random.split(ks, 6)
        _, pilot_sm = _sample_fail_pair(max(256, n_draws // 2), k_p, single_mode=True)
        exec_a, exec_b = _sample_fail_pair(n_draws, k_e, single_mode=False)
        q_i_empty = fit_conditional_pseudo_prior(exec_a, sch_fail.shared_src_idx, sch_fail.priv_src_idx)

        q_u_sm = fit_conditional_pseudo_prior(pilot_sm, sch_fail.shared_dst_idx, sch_fail.priv_dst_idx)
        lp_i_u, lp_j_u = make_lifted_pair(base_model.spec, spec_fail, sch_fail, q_u_sm, q_i_empty)
        est_u_sm = estimate_edge_meng_wong(
            lp_i_u,
            lp_j_u,
            lift_node_draws(k_u1, exec_a, sch_fail, q_u_sm, is_src=True),
            lift_node_draws(k_u2, exec_b, sch_fail, q_i_empty, is_src=False),
        )
        sm_errs_uni.append(est_u_sm.delta - true_delta)
        sm_ovs_uni.append(est_u_sm.overlap)
        sm_esc_uni.append(int(est_u_sm.overlap < 0.05))

        q_m_sm = fit_conditional_mix_pseudo_prior(
            pilot_sm, sch_fail.shared_dst_idx, sch_fail.priv_dst_idx, n_components=2
        )
        lp_i_m, lp_j_m = make_lifted_pair(base_model.spec, spec_fail, sch_fail, q_m_sm, q_i_empty)
        est_m_sm = estimate_edge_meng_wong(
            lp_i_m,
            lp_j_m,
            lift_node_draws(k_m1, exec_a, sch_fail, q_m_sm, is_src=True),
            lift_node_draws(k_m2, exec_b, sch_fail, q_i_empty, is_src=False),
        )
        sm_errs_mix.append(est_m_sm.delta - true_delta)
        sm_ovs_mix.append(est_m_sm.overlap)
        sm_esc_mix.append(int(est_m_sm.overlap < 0.05))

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
    summary["single_mode_pilot_sep_3.0"] = {
        "n_seeds": n_seeds,
        "unimodal_overlap_mean": float(np.mean(sm_ovs_uni)),
        "unimodal_rmse": float(np.sqrt(np.mean(np.square(sm_errs_uni)))),
        "unimodal_bias": float(np.mean(sm_errs_uni)),
        "unimodal_smc_trigger_rate": float(np.mean(sm_esc_uni)),
        "mixture_overlap_mean": float(np.mean(sm_ovs_mix)),
        "mixture_rmse": float(np.sqrt(np.mean(np.square(sm_errs_mix)))),
        "mixture_bias": float(np.mean(sm_errs_mix)),
        "mixture_smc_trigger_rate": float(np.mean(sm_esc_mix)),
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
                        "bridge_time_s": info.bridge_time_s if mkey == "incremental_attach" else float("nan"),
                        "reconcile_time_s": info.reconcile_time_s if mkey == "incremental_attach" else float("nan"),
                        "n_edges": n_e,
                        "n_cycles": n_c,
                        "new_cycles_added": info.new_cycles_added if mkey == "incremental_attach" else 0,
                        "max_new_cycle_holonomy": info.max_new_cycle_holonomy if mkey == "incremental_attach" else float("nan"),
                        **met,
                    }
                )

        # Matched-topology fresh execution at M=16 (same 31-edge plan & draws, freshly executed)
        t_mt = time.perf_counter()
        k_mt_exec = jax.random.fold_in(k_seq, 9999)
        sol_mt, ests_mt = execute_frozen_fep_graph(
            models[:m_total],
            exec_draws[:m_total],
            state.plan,
            k_mt_exec,
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
        )
        dt_mt = time.perf_counter() - t_mt
        mt_evals = sum(e.n_evals for e in ests_mt)
        mt_metrics = evaluate_log_evidences(np.asarray(sol_mt.log_z_hat), true_lz[:m_total])
        rows.append(
            {
                "seed": seed,
                "m_models": m_total,
                "attached_model": "MATCHED_TOPO_M16",
                "method": "Matched-Topology Fresh Replay",
                "method_key": "matched_topo_fresh",
                "step_evals": mt_evals,
                "cum_evals": mt_evals,
                "step_wall_time_s": dt_mt,
                "bridge_time_s": float("nan"),
                "reconcile_time_s": float("nan"),
                "n_edges": len(state.plan.edges),
                "n_cycles": len(state.plan.cycles),
                "new_cycles_added": 0,
                "max_new_cycle_holonomy": float("nan"),
                **mt_metrics,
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
                "bridge_time_s_mean": float(np.nanmean([r["bridge_time_s"] for r in sub])) if mkey == "incremental_attach" else None,
                "reconcile_time_s_mean": float(np.nanmean([r["reconcile_time_s"] for r in sub])) if mkey == "incremental_attach" else None,
                "pairwise_bf_rmse_mean": float(np.mean([r["pairwise_bf_rmse"] for r in sub])),
                "pairwise_bf_rmse_sd": float(np.std([r["pairwise_bf_rmse"] for r in sub], ddof=1)),
                "posterior_tvd_mean": float(np.mean([r["posterior_tvd"] for r in sub])),
                "n_edges_mean": float(np.mean([r["n_edges"] for r in sub])),
                "n_cycles_mean": float(np.mean([r["n_cycles"] for r in sub])),
            }

    mt_sub = [r for r in rows if r["method_key"] == "matched_topo_fresh"]
    final_inc = summary["by_step"][str(m_total)]["incremental_attach"]
    final_full = summary["by_step"][str(m_total)]["full_rebuild"]
    final_br = summary["by_step"][str(m_total)]["indep_bridge_inc"]
    summary["cumulative_m12_to_m16"] = {
        "inc_cum_evals": final_inc["cum_evals_mean"],
        "full_cum_evals": final_full["cum_evals_mean"],
        "eval_savings_factor": float(final_full["cum_evals_mean"] / max(final_inc["cum_evals_mean"], 1.0)),
        "inc_final_rmse": final_inc["pairwise_bf_rmse_mean"],
        "full_final_rmse": final_full["pairwise_bf_rmse_mean"],
        "matched_topo_fresh_rmse": float(np.mean([r["pairwise_bf_rmse"] for r in mt_sub])),
        "matched_topo_fresh_tvd": float(np.mean([r["posterior_tvd"] for r in mt_sub])),
        "matched_topo_fresh_evals": float(np.mean([r["step_evals"] for r in mt_sub])),
        "bridge_final_rmse": final_br["pairwise_bf_rmse_mean"],
        "inc_final_tvd": final_inc["posterior_tvd_mean"],
        "full_final_tvd": final_full["posterior_tvd_mean"],
        "bridge_final_tvd": final_br["posterior_tvd_mean"],
        "inc_final_edges": final_inc["n_edges_mean"],
        "full_final_edges": final_full["n_edges_mean"],
    }
    return rows, summary


# =============================================================================
# 7b. Coupled-Nuisance Control Family (Non-Factorizable Rosenbrock Coupling)
# =============================================================================


def run_coupled_nuisance_control(
    base_family: list[ExactHybridModel],
    n_draws: int = 512,
    n_seeds: int = 12,
) -> dict[str, Any]:
    """Control family where the 10D Rosenbrock block u is conditionally coupled to beta.

    Each model has p_tilde(u, beta) = p_Rosen(u | beta) * p_tilde_reg(beta), where
    the even Rosenbrock coordinates have conditional mean 1 + 0.35 * mean(beta).
    Because int p_Rosen(u | beta) du = 1 for every beta, exact log Z_m = log Z_reg,m
    (so the conditional block is analytically removable in evidence integrals), while
    in the original joint coordinates p_Rosen(u | beta) depends on beta and varies across
    models, benchmarking the FEP graph against full-dimensional Gaussian bridge sampling.
    """
    sub_indices = [1, 2, 3, 4, 5, 6]  # 6 models with varying covariates
    sub_base = [base_family[idx] for idx in sub_indices]
    true_lz = np.array([m.true_log_z for m in sub_base], dtype=np.float64)
    coupling_w = 0.35

    specs: list[ModelSpec] = []
    for m in sub_base:
        X_j = jnp.asarray(m.X_np, dtype=jnp.float64)
        y_j = jnp.asarray(m.y_np, dtype=jnp.float64)
        pm_j = jnp.asarray(m.beta_prior_mean, dtype=jnp.float64)
        pv_j = jnp.asarray(m.beta_prior_var_np, dtype=jnp.float64)

        def _make_lp(Xm=X_j, ym=y_j, pm=pm_j, pv=pv_j, pc=m.beta_prior_const, is2=m.inv_sig2, lc=m.lik_const):
            def lp(theta: jax.Array) -> jax.Array:
                u = theta[:SHARED_DIM]
                beta = theta[SHARED_DIM:]
                shift = coupling_w * jnp.mean(beta)
                x_even = u[0::2]
                x_odd = u[1::2]
                lp_u = jnp.sum(
                    -0.5 * (x_even - (1.0 + shift)) ** 2
                    - 0.5 * ROSEN_B * (x_odd - x_even**2) ** 2
                    + ROSEN_PAIR_LOG_NORM
                )
                lp_b = pc - 0.5 * jnp.sum(((beta - pm) ** 2) / pv)
                ll = lc - 0.5 * is2 * jnp.sum((ym - Xm @ beta) ** 2)
                return lp_u + lp_b + ll

            return lp

        def _make_lp_batch(m_ref=m):
            def lp_batch(thetas: jax.Array) -> jax.Array:
                xs = np.asarray(thetas, dtype=np.float64)
                u = xs[:, :SHARED_DIM]
                beta = xs[:, SHARED_DIM:]
                shift = coupling_w * np.mean(beta, axis=-1, keepdims=True)
                x_even = u[:, 0::2]
                x_odd = u[:, 1::2]
                lp_u = np.sum(
                    -0.5 * (x_even - (1.0 + shift)) ** 2
                    - 0.5 * ROSEN_B * (x_odd - x_even**2) ** 2
                    + ROSEN_PAIR_LOG_NORM,
                    axis=-1,
                )
                lp_b = m_ref.beta_prior_const - 0.5 * np.sum(
                    ((beta - m_ref.beta_prior_mean[None, :]) ** 2) / m_ref.beta_prior_var_np[None, :], axis=-1
                )
                ll = m_ref.lik_const - 0.5 * m_ref.inv_sig2 * np.sum(
                    (m_ref.y_np[None, :] - beta @ m_ref.X_np.T) ** 2, axis=-1
                )
                return jnp.asarray(lp_u + lp_b + ll, dtype=jnp.float64)

            return lp_batch

        specs.append(
            ModelSpec(
                name=f"Coupled_{m.spec.name}",
                param_names=m.spec.param_names,
                log_prob=_make_lp(),
                log_prob_batch=_make_lp_batch(),
            )
        )

    def _sample_coupled(n_s: int, key_s: jax.Array) -> list[jax.Array]:
        ks = jax.random.split(key_s, len(sub_base))
        out = []
        pairs = SHARED_DIM // 2
        for m_ref, k in zip(sub_base, ks):
            kb, ku1, ku2 = jax.random.split(k, 3)
            z = jax.random.normal(kb, (n_s, len(m_ref.beta_mean)), dtype=jnp.float64)
            beta = jnp.asarray(m_ref.beta_mean)[None, :] + z @ jnp.asarray(m_ref.beta_chol).T
            shift = coupling_w * jnp.mean(beta, axis=-1, keepdims=True)
            x_even = 1.0 + shift + jax.random.normal(ku1, (n_s, pairs), dtype=jnp.float64)
            x_odd = x_even**2 + (1.0 / ROSEN_SQRT_B) * jax.random.normal(ku2, (n_s, pairs), dtype=jnp.float64)
            u = jnp.empty((n_s, SHARED_DIM), dtype=jnp.float64)
            u = u.at[:, 0::2].set(x_even)
            u = u.at[:, 1::2].set(x_odd)
            out.append(jnp.concatenate([u, beta], axis=-1))
        return out

    fep_rmses, br_rmses, w3_rmses, fep_tvds, br_tvds, w3_tvds = [], [], [], [], [], []
    fep_evals_list, br_evals_list, w3_evals_list = [], [], []
    for s in range(n_seeds):
        rk = jax.random.PRNGKey(33000 + 41 * s)
        kp, ke, kpl, kex = jax.random.split(rk, 4)
        p_draws = _sample_coupled(max(192, n_draws // 2), kp)
        e_draws = _sample_coupled(n_draws, ke)
        plan = plan_and_refine_fep_graph(specs, p_draws, kpl, extra_chords_ratio=0.6)
        sol, ests = execute_frozen_fep_graph(specs, e_draws, plan, kex)
        tot_ev = plan.plan_evals + sum(e.n_evals for e in ests)
        m_fep = evaluate_log_evidences(np.asarray(sol.log_z_hat), true_lz)
        fep_rmses.append(m_fep["pairwise_bf_rmse"])
        fep_tvds.append(m_fep["posterior_tvd"])
        fep_evals_list.append(tot_ev)

        # Matched-budget independent Gaussian & Warp-III bridge sampling on coupled models
        rng = np.random.default_rng(44000 + s)
        rng_w3 = np.random.default_rng(55000 + s)
        evals_per_model = max(2 * n_draws, tot_ev // len(specs))
        n_prop = max(n_draws, evals_per_model - n_draws)
        n_prop_w3 = max(n_draws // 2, evals_per_model // 2 - n_draws)
        lz_br = np.zeros(len(specs), dtype=np.float64)
        lz_w3 = np.zeros(len(specs), dtype=np.float64)
        br_ev = 0
        w3_ev = 0
        for idx_m, (sp, pd, ed) in enumerate(zip(specs, p_draws, e_draws)):
            p_np, e_np = np.asarray(pd, dtype=np.float64), np.asarray(ed, dtype=np.float64)
            d = p_np.shape[1]
            mu = np.mean(p_np, axis=0)
            c = p_np - mu[None, :]
            cov = 0.5 * ((c.T @ c) / max(p_np.shape[0] - 1, 1))
            cov = (cov + cov.T) * 1.15 + 1e-4 * np.eye(d)
            L = np.linalg.cholesky(cov)
            Li = np.linalg.inv(L)
            pc = -0.5 * d * np.log(2.0 * np.pi) - float(np.sum(np.log(np.diag(L))))
            ps = mu[None, :] + rng.normal(size=(n_prop, d)) @ L.T
            lp_p = np.asarray(sp.log_prob_batch(jnp.asarray(ps)), dtype=np.float64) - (
                pc - 0.5 * np.sum(((ps - mu[None, :]) @ Li.T) ** 2, axis=-1)
            )
            lp_e = np.asarray(sp.log_prob_batch(jnp.asarray(e_np)), dtype=np.float64) - (
                pc - 0.5 * np.sum(((e_np - mu[None, :]) @ Li.T) ** 2, axis=-1)
            )
            r_hat, _, _, _, _, _, _, bar_res, conv = solve_meng_wong_np(lp_p, lp_e, max_iters=200, tol=1e-10)
            if not conv:
                raise RuntimeError(
                    f"Coupled independent bridge BAR failed to converge for {sp.name} (residual={bar_res:.3e})."
                )
            lz_br[idx_m] = r_hat
            br_ev += n_prop + e_np.shape[0]

            res_w3 = estimate_independent_warp3_single(
                lambda xs, sp_ref=sp: np.asarray(sp_ref.log_prob_batch(jnp.asarray(xs)), dtype=np.float64),
                p_np,
                e_np,
                rng_w3,
                n_prop_draws=n_prop_w3,
                cov_inflate=1.0,
                max_iters=200,
                tol=1e-10,
            )
            assert res_w3["bar_converged"], f"Coupled Warp-III BAR failed for {sp.name}"
            lz_w3[idx_m] = float(res_w3["log_z"])
            w3_ev += int(res_w3["n_evals"])

        m_br = evaluate_log_evidences(lz_br, true_lz)
        br_rmses.append(m_br["pairwise_bf_rmse"])
        br_tvds.append(m_br["posterior_tvd"])
        br_evals_list.append(br_ev)

        m_w3 = evaluate_log_evidences(lz_w3, true_lz)
        w3_rmses.append(m_w3["pairwise_bf_rmse"])
        w3_tvds.append(m_w3["posterior_tvd"])
        w3_evals_list.append(w3_ev)

    # BlackJAX Adaptive Tempered SMC on Coupled-Nuisance Control (5 seeds, n_particles=512)
    ref_u_mu = jnp.asarray([1.0, 2.0] * (SHARED_DIM // 2), dtype=jnp.float64)
    ref_u_std = jnp.asarray([1.5, 2.5] * (SHARED_DIM // 2), dtype=jnp.float64)
    smc_runners = [
        _make_blackjax_adaptive_smc_runner(
            sp.log_prob,
            jnp.concatenate([ref_u_mu, jnp.asarray(m_ref.beta_prior_mean, dtype=jnp.float64)]),
            jnp.concatenate([ref_u_std, jnp.asarray(m_ref.beta_prior_std, dtype=jnp.float64)]),
            n_particles=n_draws,
        )
        for sp, m_ref in zip(specs, sub_base)
    ]
    smc_rmses, smc_tvds, smc_evals_list, smc_betas = [], [], [], []
    for s in range(5):
        lz_smc = np.zeros(len(specs), dtype=np.float64)
        ev_smc = 0
        for idx_m, runner in enumerate(smc_runners):
            out = runner(jax.random.PRNGKey(88000 + 100 * s + idx_m))
            lz_smc[idx_m] = out["log_z_hat"]
            ev_smc += out["n_evals"]
            smc_betas.append(out["beta_end"])
        m_smc = evaluate_log_evidences(lz_smc, true_lz)
        smc_rmses.append(m_smc["pairwise_bf_rmse"])
        smc_tvds.append(m_smc["posterior_tvd"])
        smc_evals_list.append(ev_smc)

    return {
        "n_models": len(specs),
        "n_seeds": n_seeds,
        "n_draws": n_draws,
        "fep_rmse_mean": float(np.mean(fep_rmses)),
        "fep_rmse_sd": float(np.std(fep_rmses, ddof=1)),
        "fep_tvd_mean": float(np.mean(fep_tvds)),
        "fep_evals_mean": float(np.mean(fep_evals_list)),
        "indep_bridge_rmse_mean": float(np.mean(br_rmses)),
        "indep_bridge_rmse_sd": float(np.std(br_rmses, ddof=1)),
        "indep_bridge_tvd_mean": float(np.mean(br_tvds)),
        "indep_bridge_evals_mean": float(np.mean(br_evals_list)),
        "indep_warp3_rmse_mean": float(np.mean(w3_rmses)),
        "indep_warp3_rmse_sd": float(np.std(w3_rmses, ddof=1)),
        "indep_warp3_tvd_mean": float(np.mean(w3_tvds)),
        "indep_warp3_evals_mean": float(np.mean(w3_evals_list)),
        "blackjax_smc_rmse_mean": float(np.mean(smc_rmses)),
        "blackjax_smc_rmse_sd": float(np.std(smc_rmses, ddof=1)),
        "blackjax_smc_tvd_mean": float(np.mean(smc_tvds)),
        "blackjax_smc_evals_mean": float(np.mean(smc_evals_list)),
        "blackjax_smc_min_beta_end": float(np.min(smc_betas)),
        "rmse_gain_vs_gauss": float(np.mean(br_rmses) / max(np.mean(fep_rmses), 1e-12)),
        "rmse_gain_vs_warp3": float(np.mean(w3_rmses) / max(np.mean(fep_rmses), 1e-12)),
        "rmse_gain_vs_smc": float(np.mean(smc_rmses) / max(np.mean(fep_rmses), 1e-12)),
    }


# =============================================================================
# 7b2. Real Un-Injected Sampler Mode-Drop Localization (SMC Edge + NUTS Vertex)
# =============================================================================


def run_real_mode_drop_localization(
    n_draws: int = 512,
    n_trials: int = 24,
    holonomy_thresh: float = 3.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Test holonomy + LOEO + on-demand audit on genuine, un-injected sampler mode drops.

    Graph: 8-model 2-connected graph in R^4 (4 unimodal, 4 bimodal with >14-sigma barrier).
    Conditions (24 trials each, ZERO synthetic bias injection):
      - Clean Control (auto-planned with bidirectional Tier A safety check)
      - 1A: Real un-injected unidirectional Tier C SMC edge mode drop (UNI -> BI)
      - 1B: Real un-injected BlackJAX window-adapted NUTS vertex mode drop (4 chains x 128)
      - 1C: Diagnostic check of naive unidirectional Tier A Direct IS (verify_tier_a_bidirectional=False)
    """
    dim = 4
    sep = 3.2
    sigma = 0.45
    tie_tol = 1e-8

    def _lgauss(x: jax.Array, mu: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum(((x - mu) / sigma) ** 2, axis=-1) - dim * (
            0.5 * jnp.log(2.0 * jnp.pi) + jnp.log(sigma)
        )

    param_names = tuple(f"t{i}" for i in range(dim))
    configs = [
        ("U0_uni", False, 1.00, 0.00, 0.00, 0.0),
        ("U1_uni", False, 1.00, 0.18, -0.10, 0.8),
        ("U2_uni", False, 1.00, -0.15, 0.12, -0.5),
        ("U3_uni", False, 1.00, 0.10, 0.15, 1.2),
        ("B4_w20", True, 0.20, 0.05, 0.00, 1.5),
        ("B5_w25", True, 0.25, -0.12, 0.08, -0.9),
        ("B6_w30", True, 0.30, 0.14, -0.06, 0.4),
        ("B7_w35", True, 0.35, -0.08, -0.12, 2.1),
    ]
    models: list[ModelSpec] = []
    meta: list[dict[str, Any]] = []
    for name, is_bi, w_pos, sy, sz, log_z in configs:
        mu_p = np.array([sep, sy, sz, 0.0], dtype=np.float64)
        mu_n = np.array([-sep, -sy, -sz, 0.0], dtype=np.float64)
        mp_j = jnp.asarray(mu_p, dtype=jnp.float64)
        mn_j = jnp.asarray(mu_n, dtype=jnp.float64)
        lz_j = jnp.asarray(log_z, dtype=jnp.float64)
        if not is_bi:
            def _make_uni(mp=mp_j, lz=lz_j):
                return lambda x: lz + _lgauss(x, mp)
            lp_fn = _make_uni()
        else:
            lwp, lwn = float(np.log(w_pos)), float(np.log(1.0 - w_pos))
            def _make_bi(mp=mp_j, mn=mn_j, a=lwp, b=lwn, lz=lz_j):
                return lambda x: lz + jnp.logaddexp(a + _lgauss(x, mp), b + _lgauss(x, mn))
            lp_fn = _make_bi()
        models.append(ModelSpec(name=name, param_names=param_names, log_prob=lp_fn))
        meta.append({"name": name, "is_bimodal": is_bi, "w_pos": w_pos, "mu_pos": mu_p, "mu_neg": mu_n, "true_log_z": log_z})

    def _sample_exact(n_s: int, key: jax.Array) -> list[jax.Array]:
        ks = jax.random.split(key, len(meta))
        out = []
        for m, km in zip(meta, ks):
            ku, ke = jax.random.split(km)
            eps = jax.random.normal(ke, (n_s, dim), dtype=jnp.float64) * sigma
            if not m["is_bimodal"]:
                out.append(jnp.asarray(m["mu_pos"])[None, :] + eps)
            else:
                is_pos = jax.random.uniform(ku, (n_s,), dtype=jnp.float64) < m["w_pos"]
                centers = jnp.where(is_pos[:, None], jnp.asarray(m["mu_pos"])[None, :], jnp.asarray(m["mu_neg"])[None, :])
                out.append(centers + eps)
        return out

    def _make_nuts(log_prob, n_chains: int = 4, n_warmup: int = 200, n_samples: int = 128):
        warmup = blackjax.window_adaptation(blackjax.nuts, log_prob)

        def _chain(pos0, kw, kr):
            (st, params), _ = warmup.run(kw, pos0, num_steps=n_warmup)
            kernel = blackjax.nuts(log_prob, **params).step

            def _step(s, k):
                s_next, info = kernel(k, s)
                return s_next, (s_next.position, info.is_divergent)

            _, (pos_seq, div_seq) = jax.lax.scan(_step, st, jax.random.split(kr, n_samples))
            return pos_seq, jnp.sum(div_seq)

        run_jit = jax.jit(jax.vmap(_chain))

        def run(mu_init: np.ndarray, key: jax.Array) -> tuple[jax.Array, dict[str, float]]:
            ki, kw, kr = jax.random.split(key, 3)
            init_pos = jnp.asarray(mu_init, dtype=jnp.float64)[None, :] + jax.random.normal(ki, (n_chains, dim), dtype=jnp.float64) * 0.5
            chains, divs = run_jit(init_pos, jax.random.split(kw, n_chains), jax.random.split(kr, n_chains))
            chains.block_until_ready()
            rhat = float(np.nanmax(np.asarray(blackjax.diagnostics.potential_scale_reduction(chains, chain_axis=0, sample_axis=1))))
            split_rhat = float(np.nanmax(np.asarray(blackjax.diagnostics.rhat(chains, chain_axis=0, sample_axis=1))))
            flat = chains.reshape(-1, dim)
            return flat, {
                "max_rhat": rhat,
                "max_split_rhat": split_rhat,
                "divergences": int(jnp.sum(divs)),
                "neg_mode_frac": float(jnp.mean(flat[:, 0] < 0.0)),
            }

        return run

    base_key = jax.random.PRNGKey(20260402)
    k_pilot, k_plan, k_clean, k_1a, k_1b = jax.random.split(base_key, 5)
    pilot_draws = _sample_exact(n_draws // 2, k_pilot)

    # Safe plan (with bidirectional Tier A safety check enabled by default)
    safe_plan = plan_and_refine_fep_graph(
        models, pilot_draws, k_plan, extra_chords_ratio=0.9, verify_tier_a_bidirectional=True
    )
    # Naive plan (without bidirectional Tier A safety check, reproducing discovery 1C)
    naive_plan = plan_and_refine_fep_graph(
        models, pilot_draws, k_plan, extra_chords_ratio=0.9, verify_tier_a_bidirectional=False
    )
    # Use safe BAR on all edges for clean baseline comparison
    bar_plan = replace(safe_plan, edge_plans=[replace(ep, tier="tier_b_bridge") for ep in safe_plan.edge_plans])
    n_models = len(models)
    n_edges = len(bar_plan.edges)
    equiv_classes, _ = compute_edge_equivalence_classes(n_edges, bar_plan.cycles)
    n_tied = sum(len(c) for c in equiv_classes if len(c) > 1)
    uni_bi_edges = [
        e_idx for e_idx, (u, v) in enumerate(bar_plan.edges)
        if meta[u]["is_bimodal"] != meta[v]["is_bimodal"]
    ]
    safe_uni_bi_tier_a = sum(1 for e_idx in uni_bi_edges if safe_plan.edge_plans[e_idx].tier == "tier_a_is")
    naive_uni_bi_tier_a = sum(1 for e_idx in uni_bi_edges if naive_plan.edge_plans[e_idx].tier == "tier_a_is")

    csv_rows: list[dict[str, Any]] = []

    # 0. Clean Control (24 trials) + 1C naive Tier A check
    clean_hols = []
    clean_alarms = 0
    safe_plan_alarms = 0
    naive_plan_alarms = 0
    for t in range(n_trials):
        kd, ke = jax.random.split(jax.random.fold_in(k_clean, t), 2)
        draws = _sample_exact(n_draws, kd)
        sol_c, _ = execute_frozen_fep_graph(models, draws, bar_plan, ke)
        mh = float(jnp.max(sol_c.cycle_holonomy_z))
        clean_hols.append(mh)
        if mh > holonomy_thresh:
            clean_alarms += 1
        sol_s, _ = execute_frozen_fep_graph(models, draws, safe_plan, ke)
        if float(jnp.max(sol_s.cycle_holonomy_z)) > holonomy_thresh:
            safe_plan_alarms += 1
        sol_n, _ = execute_frozen_fep_graph(models, draws, naive_plan, ke)
        if float(jnp.max(sol_n.cycle_holonomy_z)) > holonomy_thresh:
            naive_plan_alarms += 1
        csv_rows.append({
            "condition": "clean_control",
            "trial": t,
            "max_holonomy_z": mh,
            "alarm": int(mh > holonomy_thresh),
            "loeo_unique_top1": 0,
            "loeo_shortlist_hit": 0,
            "audit_unique_top1": 0,
            "vertex_top1_loeo_mean": 0,
            "organic_bias_or_rhat": 0.0,
            "split_rhat": float("nan"),
            "neg_mode_occ": float("nan"),
        })

    # 1A. Real Un-Injected SMC Edge Mode Drop (24 trials)
    rng_1a = np.random.default_rng(101)
    rows_1a = []
    for t in range(n_trials):
        kd, ke, ka_base = jax.random.split(jax.random.fold_in(k_1a, t), 3)
        draws = _sample_exact(n_draws, kd)
        target_e = int(rng_1a.choice(uni_bi_edges))
        edge_keys = jax.random.split(ke, n_edges)
        ests: list[EdgeEstimate] = []
        real_bias = 0.0
        smc_neg_occ = 0.0
        smc_neg_count = 0
        for e_idx, (ep, ek) in enumerate(zip(bar_plan.edge_plans, edge_keys)):
            if e_idx == target_e:
                u, v = ep.schema.src, ep.schema.dst
                if not meta[u]["is_bimodal"] and meta[v]["is_bimodal"]:
                    src_idx, dst_idx, sign_dir = u, v, 1.0
                else:
                    src_idx, dst_idx, sign_dir = v, u, -1.0
                init_smc = draws[src_idx].reshape(4, n_draws // 4, dim)
                smc_est, smc_particles = estimate_edge_smc_bridge(
                    models[src_idx].log_prob, models[dst_idx].log_prob, init_smc, ek,
                    n_betas=16, n_rejuv=3, rw_scale=0.35, return_particles=True,
                )
                smc_neg_occ = float(jnp.mean(smc_particles[..., 0] < 0.0))
                smc_neg_count = int(jnp.sum(smc_particles[..., 0] < 0.0))
                delta_edge = sign_dir * smc_est.delta
                real_bias = float(delta_edge - (meta[v]["true_log_z"] - meta[u]["true_log_z"]))
                ests.append(replace(smc_est, delta=delta_edge, tier_used="tier_c_smc_unidir_real"))
            else:
                ests.append(
                    _run_edge_with_plan(
                        models, ep, draws[ep.schema.src], draws[ep.schema.dst], ek,
                        use_bidirectional_tier_c=bar_plan.use_bidirectional_tier_c,
                        require_bar_convergence=True,
                    )
                )
        sol_loeo = solve_cycle_closure_laplacian(
            n_models, bar_plan.edges, ests, bar_plan.cycles,
            use_full_covariance=True, use_bidirectional_blame=False,
        )
        max_hol = float(jnp.max(sol_loeo.cycle_holonomy_z))
        alarm = max_hol > holonomy_thresh
        loeo_scores = np.asarray(sol_loeo.edge_loeo_blame_z, dtype=np.float64)
        rk_loeo = rank_edges_with_ties(loeo_scores, target_e, tie_tol=tie_tol, shortlist_k=3)

        ests_aud = list(ests)
        if alarm:
            shortlist = rk_loeo["shortlist_edges"]
            for e_idx, ka in zip(shortlist, jax.random.split(ka_base, max(len(shortlist), 1))):
                ep = bar_plan.edge_plans[e_idx]
                u, v = ep.schema.src, ep.schema.dst
                lp_i, lp_j = make_lifted_pair(models[u], models[v], ep.schema, ep.q_priv_j, ep.q_priv_i)
                k1, k2 = jax.random.split(ka)
                li = lift_node_draws(k1, draws[u], ep.schema, ep.q_priv_j, is_src=True)
                lj = lift_node_draws(k2, draws[v], ep.schema, ep.q_priv_i, is_src=False)
                bar_aud = estimate_edge_meng_wong(lp_i, lp_j, li, lj)
                aud_z = float(abs(ests[e_idx].delta - bar_aud.delta) / np.sqrt(max(ests[e_idx].var, 1e-6) + max(bar_aud.var, 1e-6)))
                ests_aud[e_idx] = replace(ests_aud[e_idx], bi_discrepancy_z=aud_z)
        sol_aud = solve_cycle_closure_laplacian(
            n_models, bar_plan.edges, ests_aud, bar_plan.cycles,
            use_full_covariance=True, use_bidirectional_blame=True,
        )
        rk_aud = rank_edges_with_ties(np.asarray(sol_aud.edge_blame_z, dtype=np.float64), target_e, tie_tol=tie_tol, shortlist_k=3)
        row_1a = {
            "trial": t,
            "real_smc_bias_nats": real_bias,
            "smc_neg_mode_occ": smc_neg_occ,
            "smc_neg_particles": smc_neg_count,
            "max_holonomy_z": max_hol,
            "alarm": int(alarm),
            "loeo_unique_top1": int(rk_loeo["unique_top1"]),
            "loeo_shortlist_hit": int(rk_loeo["in_shortlist"]),
            "audit_unique_top1": int(rk_aud["unique_top1"]) if alarm else 0,
        }
        rows_1a.append(row_1a)
        csv_rows.append({
            "condition": "smc_edge_mode_drop",
            "trial": t,
            "max_holonomy_z": max_hol,
            "alarm": int(alarm),
            "loeo_unique_top1": int(rk_loeo["unique_top1"]),
            "loeo_shortlist_hit": int(rk_loeo["in_shortlist"]),
            "audit_unique_top1": int(rk_aud["unique_top1"]) if alarm else 0,
            "vertex_top1_loeo_mean": 0,
            "organic_bias_or_rhat": abs(real_bias),
            "split_rhat": float("nan"),
            "neg_mode_occ": smc_neg_occ,
        })

    # 1B. Real Un-Injected BlackJAX NUTS Vertex Mode Drop (24 trials)
    bimodal_nodes = [i for i, m in enumerate(meta) if m["is_bimodal"]]
    nuts_runners = {v: _make_nuts(models[v].log_prob, n_chains=4, n_warmup=200, n_samples=n_draws // 4) for v in bimodal_nodes}
    rows_1b = []
    vertex_deg = np.zeros(n_models, dtype=np.float64)
    for u, v in bar_plan.edges:
        vertex_deg[u] += 1.0
        vertex_deg[v] += 1.0
    max_deg = float(np.max(vertex_deg[bimodal_nodes]))

    nuts_chain_ids = np.repeat(np.arange(4, dtype=int), n_draws // 4)
    for t in range(n_trials):
        kd, kn, ke = jax.random.split(jax.random.fold_in(k_1b, t), 3)
        draws = _sample_exact(n_draws, kd)
        target_v = bimodal_nodes[t % len(bimodal_nodes)]
        nuts_draws, nuts_diag = nuts_runners[target_v](meta[target_v]["mu_pos"], kn)
        draws_c = list(draws)
        draws_c[target_v] = nuts_draws
        exec_cids = [nuts_chain_ids if m_idx == target_v else None for m_idx in range(n_models)]
        sol_v, _ = execute_frozen_fep_graph(models, draws_c, bar_plan, ke, exec_chain_ids=exec_cids)
        max_hol = float(jnp.max(sol_v.cycle_holonomy_z))
        alarm = max_hol > holonomy_thresh
        loeo_scores = np.asarray(sol_v.edge_loeo_blame_z, dtype=np.float64)
        inc_edges = {e_idx for e_idx, (u, v) in enumerate(bar_plan.edges) if u == target_v or v == target_v}
        shortlist = [int(i) for i in np.argsort(-loeo_scores)[:3]]
        inc_hit = int(any(e in inc_edges for e in shortlist))

        v_sum = np.zeros(n_models, dtype=np.float64)
        for e_idx, (u, v) in enumerate(bar_plan.edges):
            v_sum[u] += loeo_scores[e_idx]
            v_sum[v] += loeo_scores[e_idx]
        pred_v_mean = int(np.argmax(v_sum / np.maximum(vertex_deg, 1.0)))
        is_hub = bool(vertex_deg[target_v] >= max_deg)
        rows_1b.append({
            "trial": t,
            "target_vertex": target_v,
            "is_hub": is_hub,
            "nuts_neg_mode_occ": nuts_diag["neg_mode_frac"],
            "nuts_max_rhat": nuts_diag["max_rhat"],
            "nuts_max_split_rhat": nuts_diag["max_split_rhat"],
            "nuts_divs": nuts_diag["divergences"],
            "max_holonomy_z": max_hol,
            "alarm": int(alarm),
            "incident_edge_in_top3": inc_hit,
            "vertex_top1_loeo_mean": int(pred_v_mean == target_v),
        })
        csv_rows.append({
            "condition": "nuts_vertex_mode_drop",
            "trial": t,
            "max_holonomy_z": max_hol,
            "alarm": int(alarm),
            "loeo_unique_top1": 0,
            "loeo_shortlist_hit": inc_hit,
            "audit_unique_top1": 0,
            "vertex_top1_loeo_mean": int(pred_v_mean == target_v),
            "organic_bias_or_rhat": nuts_diag["max_rhat"],
            "split_rhat": nuts_diag["max_split_rhat"],
            "neg_mode_occ": nuts_diag["neg_mode_frac"],
        })

    non_hub_1b = [r for r in rows_1b if not r["is_hub"]]
    summary = {
        "n_models": n_models,
        "n_edges": n_edges,
        "n_cycles": len(bar_plan.cycles),
        "n_structurally_tied_edges": n_tied,
        "n_trials": n_trials,
        "tier_a_safety_fix": {
            "uni_bi_tier_a_edges_safe": safe_uni_bi_tier_a,
            "uni_bi_tier_a_edges_naive": naive_uni_bi_tier_a,
            "safe_plan_clean_alarms": safe_plan_alarms,
            "naive_plan_clean_alarms": naive_plan_alarms,
        },
        "clean_control": {
            "alarms": clean_alarms,
            "alarm_rate": float(clean_alarms / n_trials),
            "median_max_hol_z": float(np.median(clean_hols)),
            "max_max_hol_z": float(np.max(clean_hols)),
        },
        "smc_edge_mode_drop": {
            "mean_abs_real_bias_nats": float(np.mean([abs(r["real_smc_bias_nats"]) for r in rows_1a])),
            "mean_smc_neg_mode_occ": float(np.mean([r["smc_neg_mode_occ"] for r in rows_1a])),
            "total_smc_neg_particles": int(sum(r["smc_neg_particles"] for r in rows_1a)),
            "alarms": sum(r["alarm"] for r in rows_1a),
            "loeo_unique_top1": sum(r["loeo_unique_top1"] for r in rows_1a),
            "loeo_shortlist_hit": sum(r["loeo_shortlist_hit"] for r in rows_1a),
            "audit_unique_top1": sum(r["audit_unique_top1"] for r in rows_1a),
        },
        "nuts_vertex_mode_drop": {
            "mean_nuts_neg_mode_occ": float(np.mean([r["nuts_neg_mode_occ"] for r in rows_1b])),
            "mean_nuts_rhat": float(np.mean([r["nuts_max_rhat"] for r in rows_1b])),
            "max_nuts_rhat": float(np.max([r["nuts_max_rhat"] for r in rows_1b])),
            "n_unsplit_rhat_gt_101": int(sum(1 for r in rows_1b if r["nuts_max_rhat"] > 1.01)),
            "mean_nuts_split_rhat": float(np.mean([r["nuts_max_split_rhat"] for r in rows_1b])),
            "min_nuts_split_rhat": float(np.min([r["nuts_max_split_rhat"] for r in rows_1b])),
            "max_nuts_split_rhat": float(np.max([r["nuts_max_split_rhat"] for r in rows_1b])),
            "n_split_rhat_gt_101": int(sum(1 for r in rows_1b if r["nuts_max_split_rhat"] > 1.01)),
            "n_silent_split_rhat_caught_by_holonomy": int(
                sum(1 for r in rows_1b if r["nuts_max_split_rhat"] <= 1.01 and r["alarm"] == 1)
            ),
            "total_nuts_divergences": sum(r["nuts_divs"] for r in rows_1b),
            "alarms": sum(r["alarm"] for r in rows_1b),
            "incident_edge_in_top3": sum(r["incident_edge_in_top3"] for r in rows_1b),
            "vertex_top1_loeo_mean_all": sum(r["vertex_top1_loeo_mean"] for r in rows_1b),
            "vertex_top1_loeo_mean_non_hub": sum(r["vertex_top1_loeo_mean"] for r in non_hub_1b),
            "n_non_hub_trials": len(non_hub_1b),
        },
    }
    return csv_rows, summary


# =============================================================================
# 7c. Uncertainty Calibration Study (i.i.d. vs. Autocorrelated Chains & HAC)
# =============================================================================


def run_calibration_and_hac_study(
    base_family: list[ExactHybridModel],
    n_draws: int = 512,
    n_trials: int = 40,
    ar_rho: float = 0.70,
    n_chains: int = 4,
) -> dict[str, Any]:
    """Evaluate empirical 95% contrast coverage, mean Q/df, and alpha=0.05 cycle test
    size across 40 independent graphs under (a) i.i.d. draws and (b) AR(1) autocorrelated
    MCMC-like chains (comparing lag-0 IF vs. chain-aware Bartlett HAC covariance)."""
    sub_family = base_family[:6]
    models = [m.spec for m in sub_family]
    true_lz = np.array([m.true_log_z for m in sub_family], dtype=np.float64)
    n_m = len(models)

    k_base = jax.random.PRNGKey(55123)
    k_p0, k_pl0 = jax.random.split(k_base)
    p0 = sample_exact_posteriors(sub_family, 256, k_p0)
    plan = plan_and_refine_fep_graph(models, p0, k_pl0, extra_chords_ratio=0.6)
    cycle_df = max(len(plan.edges) - n_m + 1, 1)
    chi2_crit_05 = float(stats.chi2.ppf(0.95, df=cycle_df))

    def _sample_ar1_chains(seed_int: int) -> tuple[list[jax.Array], list[np.ndarray]]:
        rng = np.random.default_rng(seed_int)
        chain_len = n_draws // n_chains
        draws_out = []
        cids_out = []
        innov_sd = float(np.sqrt(1.0 - ar_rho**2))
        pairs = SHARED_DIM // 2
        for m in sub_family:
            d_b = len(m.beta_mean)
            blocks = []
            cids = []
            for c in range(n_chains):
                # Stationary AR(1) in standard normal latent space -> exact marginals, correlated chain
                z_b = np.empty((chain_len, d_b), dtype=np.float64)
                z_u1 = np.empty((chain_len, pairs), dtype=np.float64)
                z_u2 = np.empty((chain_len, pairs), dtype=np.float64)
                z_b[0] = rng.normal(size=d_b)
                z_u1[0] = rng.normal(size=pairs)
                z_u2[0] = rng.normal(size=pairs)
                for t in range(1, chain_len):
                    z_b[t] = ar_rho * z_b[t - 1] + innov_sd * rng.normal(size=d_b)
                    z_u1[t] = ar_rho * z_u1[t - 1] + innov_sd * rng.normal(size=pairs)
                    z_u2[t] = ar_rho * z_u2[t - 1] + innov_sd * rng.normal(size=pairs)
                beta = m.beta_mean[None, :] + z_b @ m.beta_chol.T
                x_even = 1.0 + z_u1
                x_odd = x_even**2 + (1.0 / ROSEN_SQRT_B) * z_u2
                u = np.empty((chain_len, SHARED_DIM), dtype=np.float64)
                u[:, 0::2] = x_even
                u[:, 1::2] = x_odd
                blocks.append(np.concatenate([u, beta], axis=-1))
                cids.append(np.full(chain_len, c, dtype=int))
            draws_out.append(jnp.asarray(np.concatenate(blocks, axis=0), dtype=jnp.float64))
            cids_out.append(np.concatenate(cids, axis=0))
        return draws_out, cids_out

    def _eval_sol(sol) -> tuple[float, float, int]:
        lz = np.asarray(sol.log_z_hat, dtype=np.float64)
        cov = np.asarray(sol.cov_log_z, dtype=np.float64)
        hits = 0
        total = 0
        for i in range(n_m):
            for j in range(i + 1, n_m):
                d_hat = lz[j] - lz[i]
                d_true = true_lz[j] - true_lz[i]
                v_ij = max(float(cov[i, i] + cov[j, j] - 2.0 * cov[i, j]), 1e-12)
                if abs(d_hat - d_true) <= 1.959963984540054 * np.sqrt(v_ij):
                    hits += 1
                total += 1
        return hits / total, float(sol.global_chi2 / cycle_df), int(sol.global_chi2 > chi2_crit_05)

    res_iid = {"cov95": [], "q_df": [], "rej05": []}
    res_ar_lag0 = {"cov95": [], "q_df": [], "rej05": []}
    res_ar_hac = {"cov95": [], "q_df": [], "rej05": []}

    for t in range(n_trials):
        kd, ke1, ke2 = jax.random.split(jax.random.fold_in(k_base, 7000 + t), 3)
        # (a) i.i.d. draws
        ed_iid = sample_exact_posteriors(sub_family, n_draws, kd)
        sol_iid, _ = execute_frozen_fep_graph(models, ed_iid, plan, ke1)
        c95, qdf, r05 = _eval_sol(sol_iid)
        res_iid["cov95"].append(c95)
        res_iid["q_df"].append(qdf)
        res_iid["rej05"].append(r05)

        # (b) AR(1) chains: lag-0 vs. chain-aware Bartlett HAC
        ed_ar, cids_ar = _sample_ar1_chains(88000 + t)
        sol_lag0, ests_ar = execute_frozen_fep_graph(models, ed_ar, plan, ke2, exec_chain_ids=None)
        sol_hac = solve_cycle_closure_laplacian(
            n_m, plan.edges, ests_ar, plan.cycles, use_full_covariance=True, chain_ids=cids_ar
        )
        for sol_x, bucket in [(sol_lag0, res_ar_lag0), (sol_hac, res_ar_hac)]:
            c95, qdf, r05 = _eval_sol(sol_x)
            bucket["cov95"].append(c95)
            bucket["q_df"].append(qdf)
            bucket["rej05"].append(r05)

    def _pack(b: dict[str, list[float]]) -> dict[str, float]:
        return {
            "contrast_95_coverage": float(np.mean(b["cov95"])),
            "mean_q_per_df": float(np.mean(b["q_df"])),
            "sd_q_per_df": float(np.std(b["q_df"], ddof=1)),
            "cycle_test_size_alpha05": float(np.mean(b["rej05"])),
        }

    return {
        "n_models": n_m,
        "cycle_df": cycle_df,
        "n_trials": n_trials,
        "ar_rho": ar_rho,
        "n_chains": n_chains,
        "iid_lag0": _pack(res_iid),
        "ar1_lag0": _pack(res_ar_lag0),
        "ar1_bartlett_hac": _pack(res_ar_hac),
    }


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
    n_seeds = 20
    bench_rows: list[dict[str, Any]] = []
    edge_audit_rows: list[dict[str, Any]] = []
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

            # Assert zero infinite-variance Tier A edges and zero failed BAR solves
            for ep, est in zip(plan.edge_plans, ests):
                if est.tier_used == "tier_a_is":
                    assert ep.schema.d_priv_src == 0 and ep.schema.d_priv_dst == 0, (
                        f"Tier A used on lifted edge {models[ep.schema.src].name}->{models[ep.schema.dst].name}"
                    )
                if est.tier_used == "tier_b_bridge":
                    assert est.bar_converged, "Tier B BAR failed to converge"
                if seed == 0:
                    edge_audit_rows.append(
                        {
                            "n_draws": n_draws,
                            "seed": seed,
                            "src_name": models[ep.schema.src].name,
                            "dst_name": models[ep.schema.dst].name,
                            "d_shared": ep.schema.d_shared,
                            "d_priv_src": ep.schema.d_priv_src,
                            "d_priv_dst": ep.schema.d_priv_dst,
                            "tier_used": est.tier_used,
                            "overlap_or_ess_frac": est.overlap,
                            "khat": est.khat,
                            "bar_residual": est.bar_residual,
                        }
                    )

            # Paired Diagonal-GLS solve on the exact same edge estimates (measure its own solve time)
            t_d0 = time.perf_counter()
            sol_diag = solve_cycle_closure_laplacian(
                n_models,
                plan.edges,
                ests,
                plan.cycles,
                use_full_covariance=False,
                use_bidirectional_blame=False,
            )
            dt_diag_solve = time.perf_counter() - t_d0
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
                    "wall_time_s": dt_diag_solve,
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

            # 3b) Independent Warp-III Bridge Sampling per model (matched total eval budget)
            n_prop_w3 = max(n_draws // 2, evals_per_model_target // 2 - n_draws)
            t0 = time.perf_counter()
            lz_w3, evals_w3 = run_independent_warp3_bridge_sampling(
                family, pilot_draws, exec_draws, seed=55000 + 100 * n_draws + seed, n_prop_draws=n_prop_w3
            )
            dt_w3 = time.perf_counter() - t0
            w3_metrics = evaluate_log_evidences(lz_w3, true_log_z)

            bench_rows.append(
                {
                    "method": "Independent Warp-III Bridge",
                    "method_key": "indep_warp3_bridge",
                    "n_draws": n_draws,
                    "seed": seed,
                    "total_evals": evals_w3,
                    "exec_evals": evals_w3,
                    "wall_time_s": dt_w3,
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
                    **w3_metrics,
                }
            )

            # 3c) Factored Independent Bridge Sampling (analytically removes known normalized 10D block)
            t0 = time.perf_counter()
            lz_brf, evals_brf = run_factored_independent_bridge_sampling(
                family, pilot_draws, exec_draws, seed=60000 + 100 * n_draws + seed, n_prop_draws=n_prop_draws
            )
            dt_brf = time.perf_counter() - t0
            brf_metrics = evaluate_log_evidences(lz_brf, true_log_z)

            bench_rows.append(
                {
                    "method": "Factored Indep. Bridge",
                    "method_key": "indep_bridge_factored",
                    "n_draws": n_draws,
                    "seed": seed,
                    "total_evals": evals_brf,
                    "exec_evals": evals_brf,
                    "wall_time_s": dt_brf,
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
                    **brf_metrics,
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

    blackjax_smc_16model_summary = run_blackjax_adaptive_smc_16model(family, n_particles=512, n_seeds=5)
    print(f"Completed 16-model BlackJAX Adaptive SMC baseline ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    tier_c_rows, tier_c_summary = run_bidirectional_tier_c_benchmark(family, n_draws=512, n_seeds=12)
    print(f"Completed Bidirectional Tier C benchmark ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    fault_rows, fault_summary = run_fault_localization_stress_test(family, n_draws=512)
    print(f"Completed Fault Localization stress test ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    real_md_rows, real_md_summary = run_real_mode_drop_localization(n_draws=512, n_trials=24)
    print(f"Completed Real Un-Injected Mode-Drop Localization ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    bimodal_rows, bimodal_summary = run_bimodal_pseudo_prior_ablation(family, n_draws=512, n_seeds=8)
    print(f"Completed Bimodal Pseudo-Prior ablation ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    inc_rows, inc_summary = run_incremental_attachment_benchmark(family, n_draws=512, n_seeds=3, k_neighbors=3)
    print(f"Completed Incremental Attachment benchmark ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    coupled_summary = run_coupled_nuisance_control(family, n_draws=512, n_seeds=12)
    print(f"Completed Coupled-Nuisance control ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    calib_summary = run_calibration_and_hac_study(family, n_draws=512, n_trials=40)
    print(f"Completed Calibration & HAC study ({time.perf_counter() - t_global_start:.1f}s elapsed)", flush=True)

    write_results_csv(bench_rows, results_dir / "bench_results.csv")
    write_results_csv(edge_audit_rows, results_dir / "edge_audit_log.csv")
    write_results_csv(tier_c_rows, results_dir / "tier_c_bidirectional.csv")
    write_results_csv(fault_rows, results_dir / "fault_localization.csv")
    write_results_csv(real_md_rows, results_dir / "real_mode_drop_localization.csv")
    write_results_csv(bimodal_rows, results_dir / "bimodal_ablation.csv")
    write_results_csv(inc_rows, results_dir / "incremental_attachment.csv")

    all_mkeys = (
        "fep_gen_gls",
        "fep_diag_gls",
        "spanning_tree",
        "indep_bridge",
        "indep_warp3_bridge",
        "indep_bridge_factored",
        "indep_smc",
    )
    summary_by_method: dict[str, Any] = {}
    for m_key in all_mkeys:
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

    # Paired differences: Gen. GLS minus Diag. GLS across all seeds
    paired_gen_vs_diag: dict[str, Any] = {}
    for nd in budgets:
        g_sub = sorted(
            [r for r in bench_rows if r["method_key"] == "fep_gen_gls" and r["n_draws"] == nd],
            key=lambda x: x["seed"],
        )
        d_sub = sorted(
            [r for r in bench_rows if r["method_key"] == "fep_diag_gls" and r["n_draws"] == nd],
            key=lambda x: x["seed"],
        )
        diff_rmse = np.array([g["pairwise_bf_rmse"] - d["pairwise_bf_rmse"] for g, d in zip(g_sub, d_sub)])
        diff_tvd = np.array([g["posterior_tvd"] - d["posterior_tvd"] for g, d in zip(g_sub, d_sub)])
        paired_gen_vs_diag[str(nd)] = {
            "n_seeds": len(diff_rmse),
            "rmse_diff_mean": float(np.mean(diff_rmse)),
            "rmse_diff_se": float(np.std(diff_rmse, ddof=1) / np.sqrt(len(diff_rmse))),
            "gen_wins_rmse": int(np.sum(diff_rmse < 0.0)),
            "tvd_diff_mean": float(np.mean(diff_tvd)),
            "tvd_diff_se": float(np.std(diff_tvd, ddof=1) / np.sqrt(len(diff_tvd))),
            "gen_wins_tvd": int(np.sum(diff_tvd < 0.0)),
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
        "blackjax_smc_16model_512": blackjax_smc_16model_summary,
        "paired_gen_vs_diag": paired_gen_vs_diag,
        "coupled_nuisance_control": coupled_summary,
        "calibration_and_hac": calib_summary,
        "tier_c_bidirectional": tier_c_summary,
        "fault_localization": fault_summary,
        "real_mode_drop_localization": real_md_summary,
        "bimodal_pseudo_prior": bimodal_summary,
        "incremental_attachment": inc_summary,
        "total_benchmark_wall_time_s": total_runtime,
    }
    write_results_json(payload, results_dir / "bench_summary.json")

    print(f"\nBenchmark completed in {total_runtime:.2f}s.")
    print("Tier counts (across all FEP runs):", tier_counts_agg)
    for nd in budgets:
        print(f"\n--- Budget N={nd} (n_seeds={n_seeds}) ---")
        for mk in all_mkeys:
            s = summary_by_method[mk][str(nd)]
            chi_str = f", chi2/df={s['chi2_per_df_mean']:.2f}" if s["chi2_per_df_mean"] is not None else ""
            print(
                f"  {mk:22s}: RMSE={s['pairwise_bf_rmse_mean']:.4f} +/- {s['pairwise_bf_rmse_sd']:.4f}, "
                f"TVD={s['posterior_tvd_mean']:.4f}, evals={s['total_evals_mean']:.0f}, "
                f"time={s['wall_time_s_mean']:.3f}s{chi_str}"
            )
    print("\nPaired Gen vs Diag:", json.dumps(paired_gen_vs_diag, indent=2))
    print("\nCoupled Nuisance Control:", json.dumps(coupled_summary, indent=2))
    print("\nCalibration & HAC:", json.dumps(calib_summary, indent=2))
    print("\nBidirectional Tier C summary:", json.dumps(tier_c_summary, indent=2))
    print("\nFault localization summary:", json.dumps(fault_summary, indent=2))
    print("\nBimodal pseudo-prior summary:", json.dumps(bimodal_summary, indent=2))
    print("\nIncremental attachment summary:", json.dumps(inc_summary["cumulative_m12_to_m16"], indent=2))


if __name__ == "__main__":
    main()
