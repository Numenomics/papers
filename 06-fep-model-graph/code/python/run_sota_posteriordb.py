#!/usr/bin/env python3
"""SOTA Reference-Point (BlackJAX Adaptive Tempered SMC) + Domain-Matched
posteriordb (sblrc-blr) Multi-Model Validation for Paper 6.

Constructs a 6-model nested and non-nested non-conjugate regression family
directly from the shipped posteriordb `sblrc-blr` dataset (`apin/data/sblrc.json`),
varying subsets of the 5 predictors X_{:,1..5} and comparing Gaussian against
non-conjugate Student-t_{nu=4} observation likelihoods with a Half-Normal(0, 10)
scale prior (no model in the family is conjugate).

Evaluates:
  1. Independent high-precision reference log evidences (1D quadrature after
     analytic beta marginalization for Gaussian models; 8x32,768 scrambled
     Sobol multivariate t_7 importance integration for Student-t_4 models).
  2. FEP Cycle-Closure Perturbation Graph (Gen. GLS with chain-aware Bartlett
     HAC influence covariance, plus lag-zero IF and Diagonal GLS ablations).
  3. Independent BlackJAX Adaptive Tempered SMC (covariance-tuned RMH kernel,
     asserting terminal beta = 1.0 and separating logical target calls).

Saves real results to `results/sota_posteriordb.csv` and
`results/sota_posteriordb.json`.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import blackjax
import jax.numpy as jnp
import numpy as np
from blackjax.smc import extend_params
from blackjax.smc.tuning.from_particles import particles_covariance_matrix
from jax.scipy.special import gammaln
from scipy import integrate, optimize, special, stats
from scipy.stats import qmc

PAPER_DIR = Path(__file__).resolve().parents[2]
SHARED_PY_DIR = PAPER_DIR.parent / "shared" / "python"
LOCAL_PY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SHARED_PY_DIR))
sys.path.insert(0, str(LOCAL_PY_DIR))

from model_fep_graph import (  # noqa: E402
    ModelSpec,
    execute_frozen_fep_graph,
    plan_and_refine_fep_graph,
    solve_cycle_closure_laplacian,
)
from sota_and_posteriordb import (  # noqa: E402
    APIN_DATA_DIR,
    _normal_lpdf,
)

RESULTS_DIR = PAPER_DIR / "results"


def _student_t_lpdf(
    x: jax.Array, loc: jax.Array, scale: jax.Array, df: float = 4.0
) -> jax.Array:
    z = (x - loc) / scale
    return (
        gammaln(0.5 * (df + 1.0))
        - gammaln(0.5 * df)
        - 0.5 * jnp.log(df * jnp.pi)
        - jnp.log(scale)
        - 0.5 * (df + 1.0) * jnp.log1p((z**2) / df)
    )


def build_sblrc_model_family() -> tuple[list[ModelSpec], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Build 6 nested & non-nested non-conjugate models on posteriordb sblrc-blr."""
    data = json.loads((APIN_DATA_DIR / "sblrc.json").read_text(encoding="utf-8"))
    X_all_np = np.asarray(data["X"], dtype=np.float64)
    y_np = np.asarray(data["y"], dtype=np.float64)
    X_all = jnp.asarray(X_all_np, dtype=jnp.float64)
    y = jnp.asarray(y_np, dtype=jnp.float64)
    log2 = jnp.log(2.0)

    meta: list[dict[str, Any]] = []

    def _make_spec(name: str, cols: list[int], likelihood: str) -> ModelSpec:
        Xc = X_all[:, jnp.asarray(cols)]
        D = len(cols)
        param_names = tuple(f"beta.{c + 1}" for c in cols) + ("log_sigma",)

        def log_prob(z: jax.Array) -> jax.Array:
            beta = z[:D]
            log_sigma = z[D]
            sigma = jnp.exp(log_sigma)
            # Exact sblrc-blr priors: beta ~ N(0, 10^2), sigma ~ HalfNormal(0, 10)
            lp = jnp.sum(_normal_lpdf(beta, 0.0, 10.0))
            lp = lp + _normal_lpdf(sigma, 0.0, 10.0) + log2 + log_sigma
            mu = Xc @ beta
            if likelihood == "gauss":
                lp = lp + jnp.sum(_normal_lpdf(y, mu, sigma))
            else:
                # Variance-matched Student-t_{nu=4}: scale = sigma * sqrt((nu-2)/nu)
                t_scale = sigma * jnp.sqrt(2.0 / 4.0)
                lp = lp + jnp.sum(_student_t_lpdf(y, mu, t_scale, df=4.0))
            return lp

        meta.append({"name": name, "cols": cols, "likelihood": likelihood, "dim": D + 1})
        return ModelSpec(name=name, param_names=param_names, log_prob=log_prob)

    specs = [
        _make_spec("M1_1234_Gauss", [0, 1, 2, 3], "gauss"),
        _make_spec("M2_1234_StudentT4", [0, 1, 2, 3], "t4"),
        _make_spec("M3_1235_Gauss", [0, 1, 2, 4], "gauss"),
        _make_spec("M4_1235_StudentT4", [0, 1, 2, 4], "t4"),
        _make_spec("M5_123_Gauss", [0, 1, 2], "gauss"),
        _make_spec("M6_123_StudentT4", [0, 1, 2], "t4"),
    ]
    return specs, meta, X_all_np, y_np


def compute_independent_reference_log_evidences(
    specs: list[ModelSpec],
    meta: list[dict[str, Any]],
    X_all: np.ndarray,
    y: np.ndarray,
    n_sobol_scrambles: int = 8,
    sobol_pow2: int = 15,  # 2^15 = 32,768 points per scramble
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Compute reproducible high-precision reference log evidences for all 6 models.

    - Gaussian models: analytically integrate beta ~ N(0, 10^2 I), then 1D adaptive
      quadrature in log_sigma over [-20, 20] including the Half-Normal prior & Jacobian.
    - Student-t_4 models: randomized QMC importance integration with 8 scrambled Sobol
      sequences (seeds 127..134, 32,768 points each) from a multivariate t_7 proposal
      centered at the joint posterior mode with inverse negative Hessian scale.
    """
    n_obs = y.shape[0]
    ref_log_z = np.zeros(len(specs), dtype=np.float64)
    ref_se = np.zeros(len(specs), dtype=np.float64)
    details: list[dict[str, Any]] = []

    for idx, (sp, info) in enumerate(zip(specs, meta)):
        if info["likelihood"] == "gauss":
            Xc = X_all[:, info["cols"]]
            # SVD of Xc: Xc = U diag(s) V^T; cov_y = sigma^2 I + 100 * Xc Xc^T
            U, s_vals, _ = np.linalg.svd(Xc, full_matrices=False)
            uty = U.T @ y
            y_perp_sq = float(np.sum(y**2) - np.sum(uty**2))
            s2 = s_vals**2
            d_x = len(s_vals)

            def _log_integrand(log_sig: float) -> float:
                sig = np.exp(log_sig)
                sig2 = sig**2
                eig_y = sig2 + 100.0 * s2
                logdet = float(np.sum(np.log(eig_y)) + (n_obs - d_x) * np.log(sig2))
                quad = float(np.sum((uty**2) / eig_y) + y_perp_sq / sig2)
                ll_marg = -0.5 * (n_obs * np.log(2.0 * np.pi) + logdet + quad)
                lp_sig = (
                    -0.5 * np.log(2.0 * np.pi * 100.0)
                    - 0.5 * (sig2 / 100.0)
                    + np.log(2.0)
                    + log_sig
                )
                return ll_marg + lp_sig

            # Find peak for stable log-sum quadrature
            res_opt = optimize.minimize_scalar(lambda ls: -_log_integrand(ls), bounds=(-5.0, 5.0), method="bounded")
            peak = float(_log_integrand(float(res_opt.x)))
            val, err = integrate.quad(lambda ls: np.exp(_log_integrand(ls) - peak), -20.0, 20.0, epsabs=1e-12, epsrel=1e-12)
            lz = float(peak + np.log(val))
            se_num = float(err / max(val, 1e-300))
            ref_log_z[idx] = lz
            ref_se[idx] = se_num
            details.append({"model": sp.name, "method": "analytic_beta_plus_1d_quad", "log_z": lz, "num_se": se_num})
        else:
            # Student-t_4 model: BFGS mode + exact JAX Hessian + 8x32,768 scrambled Sobol t_7 IS
            dim = sp.dim
            lp_jit = jax.jit(sp.log_prob)
            val_grad = jax.jit(jax.value_and_grad(lambda x: -sp.log_prob(x)))
            hess_fn = jax.jit(jax.hessian(lambda x: -sp.log_prob(x)))
            lp_batch = jax.jit(jax.vmap(sp.log_prob))

            def _obj(x_np):
                v, g = val_grad(jnp.asarray(x_np, dtype=jnp.float64))
                return float(v), np.asarray(g, dtype=np.float64)

            opt = optimize.minimize(_obj, np.zeros(dim, dtype=np.float64), jac=True, method="BFGS", tol=1e-11)
            mode = np.asarray(opt.x, dtype=np.float64)
            H = np.asarray(hess_fn(jnp.asarray(mode, dtype=jnp.float64)), dtype=np.float64)
            H = 0.5 * (H + H.T)
            cov_scale = np.linalg.inv(H)
            cov_scale = 0.5 * (cov_scale + cov_scale.T)
            L = np.linalg.cholesky(cov_scale)
            L_inv = np.linalg.inv(L)
            log_det_L = float(np.sum(np.log(np.diag(L))))

            nu_prop = 7.0
            t_const = float(
                special.gammaln(0.5 * (nu_prop + dim))
                - special.gammaln(0.5 * nu_prop)
                - 0.5 * dim * np.log(nu_prop * np.pi)
                - log_det_L
            )
            n_pts = 1 << sobol_pow2
            scramble_lzs = []
            for s_idx in range(n_sobol_scrambles):
                sampler = qmc.Sobol(d=dim + 1, scramble=True, seed=127 + s_idx)
                u = sampler.random_base2(m=sobol_pow2)
                u = np.clip(u, 1e-12, 1.0 - 1e-12)
                z_norm = stats.norm.ppf(u[:, :dim])
                chi2_draw = stats.chi2.ppf(u[:, dim], df=nu_prop)
                t_std = z_norm / np.sqrt(chi2_draw[:, None] / nu_prop)
                x_pts = mode[None, :] + t_std @ L.T
                lp_target = np.asarray(lp_batch(jnp.asarray(x_pts, dtype=jnp.float64)), dtype=np.float64)
                quad_q = np.sum(((x_pts - mode[None, :]) @ L_inv.T) ** 2, axis=-1)
                lp_prop = t_const - 0.5 * (nu_prop + dim) * np.log1p(quad_q / nu_prop)
                lw = lp_target - lp_prop
                m_lw = float(np.max(lw))
                lz_s = m_lw + float(np.log(np.mean(np.exp(lw - m_lw))))
                scramble_lzs.append(lz_s)

            lz_mean = float(np.mean(scramble_lzs))
            se_scramble = float(np.std(scramble_lzs, ddof=1) / np.sqrt(n_sobol_scrambles))
            ref_log_z[idx] = lz_mean
            ref_se[idx] = se_scramble
            details.append(
                {
                    "model": sp.name,
                    "method": f"scrambled_sobol_t7_{n_sobol_scrambles}x{n_pts}",
                    "log_z": lz_mean,
                    "num_se": se_scramble,
                }
            )
    return ref_log_z, ref_se, details


def run_blackjax_nuts_detailed(
    log_prob,
    dim: int,
    key: jax.Array,
    n_warmup: int = 300,
    n_samples: int = 256,
    n_chains: int = 12,
    init_scale: float = 0.5,
) -> dict[str, Any]:
    """Run BlackJAX window-adapted NUTS across parallel chains, recording BOTH
    warmup leapfrog steps and post-warmup sampling leapfrog steps separately."""
    t0 = time.perf_counter()
    k_init, k_warm, k_run = jax.random.split(key, 3)
    init_pos = jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64) * init_scale

    warmup = blackjax.window_adaptation(blackjax.nuts, log_prob)

    def _run_chain(pos0, kw, kr):
        (state, params), warm_info = warmup.run(kw, pos0, num_steps=n_warmup)
        warm_steps = jnp.sum(warm_info.info.num_integration_steps)
        kernel = blackjax.nuts(log_prob, **params).step

        def _step(st, k):
            st_next, info = kernel(k, st)
            return st_next, (st_next.position, info.num_integration_steps, info.is_divergent)

        _, (pos_seq, steps_seq, div_seq) = jax.lax.scan(_step, state, jax.random.split(kr, n_samples))
        return pos_seq, warm_steps, jnp.sum(steps_seq), jnp.sum(div_seq)

    warm_keys = jax.random.split(k_warm, n_chains)
    run_keys = jax.random.split(k_run, n_chains)
    chains, warm_steps_all, samp_steps_all, divs_all = jax.vmap(_run_chain)(init_pos, warm_keys, run_keys)
    chains.block_until_ready()
    wall_s = time.perf_counter() - t0

    rhat_vals = np.asarray(blackjax.diagnostics.potential_scale_reduction(chains, chain_axis=0, sample_axis=1))
    ess_vals = np.asarray(blackjax.diagnostics.effective_sample_size(chains, chain_axis=0, sample_axis=1))
    return {
        "chains": np.asarray(chains, dtype=np.float64),
        "max_rhat": float(np.nanmax(rhat_vals)),
        "min_ess": float(np.nanmin(ess_vals)),
        "divergences": int(jnp.sum(divs_all)),
        "warmup_grad_evals": int(jnp.sum(warm_steps_all)),
        "sampling_grad_evals": int(jnp.sum(samp_steps_all)),
        "wall_s": float(wall_s),
    }


def make_tuned_blackjax_smc_runner(
    log_prob,
    dim: int,
    n_particles: int = 512,
    n_mcmc_steps: int = 8,
    prior_scale: float = 3.0,
    target_ess: float = 0.75,
):
    """Build a JIT-compiled BlackJAX Adaptive Tempered SMC runner with covariance-tuned RMH."""

    def log_prior(x: jax.Array) -> jax.Array:
        return jnp.sum(_normal_lpdf(x, 0.0, prior_scale))

    def log_lik(x: jax.Array) -> jax.Array:
        return log_prob(x) - log_prior(x)

    rmh_step = blackjax.rmh.build_kernel()

    def mcmc_step(rng, state, lpdf, cov_chol):
        def proposal(k, pos):
            return pos + (jax.random.normal(k, pos.shape) @ cov_chol.T)

        return rmh_step(rng, state, lpdf, proposal)

    def param_update(rng, smc_state, smc_info):
        del rng, smc_info
        cov = particles_covariance_matrix(smc_state.particles)
        scale = (2.38**2) / dim
        cov_reg = scale * cov + 1e-10 * jnp.eye(dim, dtype=jnp.float64)
        chol = jnp.linalg.cholesky(cov_reg)
        return extend_params({"cov_chol": chol})

    init_param = extend_params(
        {"cov_chol": jnp.eye(dim, dtype=jnp.float64) * (2.38 / np.sqrt(dim)) * prior_scale}
    )

    smc = blackjax.smc.inner_kernel_tuning.as_top_level_api(
        smc_algorithm=blackjax.adaptive_tempered_smc,
        logprior_fn=log_prior,
        loglikelihood_fn=log_lik,
        mcmc_step_fn=mcmc_step,
        mcmc_init_fn=blackjax.rmh.init,
        resampling_fn=blackjax.smc.resampling.systematic,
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
            jax.random.normal(k_init, (n_particles, dim), dtype=jnp.float64) * prior_scale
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
        wall_s = time.perf_counter() - t0
        beta_end = float(state.sampler_state.tempering_param)
        assert np.isfinite(log_z_acc), f"Non-finite SMC log_z: {log_z_acc}"
        assert abs(beta_end - 1.0) < 1e-12, f"SMC did not reach beta=1.0 (ended at {beta_end} after {n_steps} steps)"
        # Logical target calls per step in BlackJAX 1.7.1 adaptive_tempered_smc:
        # adaptive ESS pass (1) + weighting (1) + RMH init (1) + n_mcmc_steps RMH moves
        n_evals = n_steps * n_particles * (n_mcmc_steps + 3)
        return {
            "log_z_hat": float(log_z_acc),
            "n_steps": n_steps,
            "n_evals": int(n_evals),
            "beta_end": beta_end,
            "wall_s": float(wall_s),
        }

    return run


def pairwise_diffs(log_z: np.ndarray) -> np.ndarray:
    """Return all M*(M-1)/2 pairwise log-Bayes factors log(Z_j / Z_i) for i < j."""
    m = len(log_z)
    out = []
    for i in range(m):
        for j in range(i + 1, m):
            out.append(float(log_z[j] - log_z[i]))
    return np.asarray(out, dtype=np.float64)


def main() -> None:
    t_total = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    specs, meta, X_all_np, y_np = build_sblrc_model_family()
    n_models = len(specs)
    n_reps = 3

    print(
        f"Building {n_models}-model non-conjugate family on posteriordb sblrc-blr "
        f"({n_models * (n_models - 1) // 2} pairwise log-BFs, {n_reps} replicates)..."
    )

    # 0. Compute reproducible high-precision independent reference log evidences
    t_ref = time.perf_counter()
    ref_log_z, ref_se, ref_details = compute_independent_reference_log_evidences(
        specs, meta, X_all_np, y_np
    )
    ref_pw = pairwise_diffs(ref_log_z)
    print(f"Computed independent reference log evidences in {time.perf_counter() - t_ref:.2f}s:")
    for d in ref_details:
        print(f"  REF {d['model']:<18s}: log_z = {d['log_z']:.5f} (num_se={d['num_se']:.5f}, {d['method']})")

    # 1. Sample 12 independent BlackJAX NUTS chains per model in one vectorized call
    #    and partition cleanly into 3 independent replicates x (2 pilot, 2 exec chains).
    n_chains_per_rep = 4
    total_chains = n_reps * n_chains_per_rep
    n_warmup = 300
    n_samples = 256

    nuts_key = jax.random.PRNGKey(2026)
    nuts_chains_by_model: list[np.ndarray] = []
    nuts_wall_total = 0.0
    nuts_warm_grad_total = 0
    nuts_samp_grad_total = 0
    nuts_max_rhat = 0.0
    nuts_total_divs = 0

    for sp in specs:
        nuts_key, km = jax.random.split(nuts_key)
        res = run_blackjax_nuts_detailed(
            sp.log_prob,
            sp.dim,
            km,
            n_warmup=n_warmup,
            n_samples=n_samples,
            n_chains=total_chains,
        )
        nuts_chains_by_model.append(res["chains"])
        nuts_wall_total += res["wall_s"]
        nuts_warm_grad_total += res["warmup_grad_evals"]
        nuts_samp_grad_total += res["sampling_grad_evals"]
        nuts_max_rhat = max(nuts_max_rhat, res["max_rhat"])
        nuts_total_divs += res["divergences"]
        print(
            f"  NUTS {sp.name:<18s} (d={sp.dim}): "
            f"rhat={res['max_rhat']:.4f}, divs={res['divergences']}, "
            f"warm_grad={res['warmup_grad_evals']:,}, samp_grad={res['sampling_grad_evals']:,}, "
            f"wall={res['wall_s']:.2f}s"
        )

    nuts_wall_per_rep = nuts_wall_total / n_reps
    nuts_warm_grad_per_rep = int(round(nuts_warm_grad_total / n_reps))
    nuts_samp_grad_per_rep = int(round(nuts_samp_grad_total / n_reps))

    # 2. Run FEP Cycle-Closure Perturbation Graph (Gen. GLS with chain-aware Bartlett HAC,
    #    paired lag-zero Gen. GLS, and paired Diag. GLS) across 3 replicates
    fep_hac_pw: list[np.ndarray] = []
    fep_lag0_pw: list[np.ndarray] = []
    fep_diag_pw: list[np.ndarray] = []
    fep_hac_rows: list[dict[str, Any]] = []
    fep_lag0_rows: list[dict[str, Any]] = []
    fep_diag_rows: list[dict[str, Any]] = []

    chain_ids_2 = np.concatenate([np.zeros(n_samples, dtype=int), np.ones(n_samples, dtype=int)])
    chain_ids_list = [chain_ids_2 for _ in specs]

    for rep in range(n_reps):
        c0 = rep * n_chains_per_rep
        pilots = [
            jnp.asarray(chains[c0 : c0 + 2].reshape(-1, sp.dim), dtype=jnp.float64)
            for chains, sp in zip(nuts_chains_by_model, specs)
        ]
        execs = [
            jnp.asarray(chains[c0 + 2 : c0 + 4].reshape(-1, sp.dim), dtype=jnp.float64)
            for chains, sp in zip(nuts_chains_by_model, specs)
        ]

        t0 = time.perf_counter()
        plan = plan_and_refine_fep_graph(
            specs,
            pilots,
            jax.random.PRNGKey(1000 + rep),
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
            pilot_chain_ids=chain_ids_list,
        )
        sol_hac, ests = execute_frozen_fep_graph(
            specs,
            execs,
            plan,
            jax.random.PRNGKey(2000 + rep),
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
            exec_chain_ids=chain_ids_list,
        )
        fep_wall_s = time.perf_counter() - t0

        t_l0 = time.perf_counter()
        sol_lag0 = solve_cycle_closure_laplacian(
            n_models,
            plan.edges,
            ests,
            plan.cycles,
            use_full_covariance=True,
            use_bidirectional_blame=True,
            chain_ids=None,
        )
        lag0_solve_s = time.perf_counter() - t_l0

        t_diag = time.perf_counter()
        sol_diag = solve_cycle_closure_laplacian(
            n_models,
            plan.edges,
            ests,
            plan.cycles,
            use_full_covariance=False,
            use_bidirectional_blame=True,
        )
        diag_solve_s = time.perf_counter() - t_diag

        bridge_evals = int(plan.plan_evals + sum(e.n_evals for e in ests))
        lz_hac = np.asarray(sol_hac.log_z_hat, dtype=np.float64)
        lz_lag0 = np.asarray(sol_lag0.log_z_hat, dtype=np.float64)
        lz_diag = np.asarray(sol_diag.log_z_hat, dtype=np.float64)
        fep_hac_pw.append(pairwise_diffs(lz_hac))
        fep_lag0_pw.append(pairwise_diffs(lz_lag0))
        fep_diag_pw.append(pairwise_diffs(lz_diag))

        for bucket, m_label, m_key, sol_x, lz_x, g_wall in [
            (fep_hac_rows, "FEP Graph (Gen. GLS, HAC)", "fep_gen_gls_hac", sol_hac, lz_hac, fep_wall_s),
            (fep_lag0_rows, "FEP Graph (Gen. GLS, Lag-0)", "fep_gen_gls_lag0", sol_lag0, lz_lag0, fep_wall_s + lag0_solve_s),
            (fep_diag_rows, "FEP Graph (Diag. GLS)", "fep_diag_gls", sol_diag, lz_diag, fep_wall_s + diag_solve_s),
        ]:
            lz_rel = lz_x - lz_x[0]
            pw = pairwise_diffs(lz_x)
            bucket.append(
                {
                    "rep": rep,
                    "method": m_label,
                    "method_key": m_key,
                    "bridge_scalar_evals": bridge_evals,
                    "nuts_warmup_grad_steps": nuts_warm_grad_per_rep,
                    "nuts_sampling_grad_steps": nuts_samp_grad_per_rep,
                    "smc_logical_target_calls": 0,
                    "chi2_per_df": float(sol_x.global_chi2 / max(sol_x.cycle_df, 1)),
                    "max_holonomy_z": float(jnp.max(sol_x.cycle_holonomy_z)),
                    "max_abs_edge_corr": float(sol_x.max_abs_edge_corr),
                    "n_edges": len(plan.edges),
                    "n_cycles": len(plan.cycles),
                    "graph_wall_s": float(g_wall),
                    "total_wall_s": float(g_wall + nuts_wall_per_rep),
                    "rmse_vs_ref": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
                    "mae_vs_ref": float(np.mean(np.abs(pw - ref_pw))),
                    "log_z_rel": lz_rel.tolist(),
                }
            )

        print(
            f"  FEP rep={rep}: edges={len(plan.edges)}, cycles={len(plan.cycles)}, "
            f"HAC chi2/df={fep_hac_rows[-1]['chi2_per_df']:.2f} (rmse_vs_ref={fep_hac_rows[-1]['rmse_vs_ref']:.4f}), "
            f"Lag0 chi2/df={fep_lag0_rows[-1]['chi2_per_df']:.2f}, "
            f"bridge_evals={bridge_evals:,}, graph_wall={fep_wall_s:.2f}s"
        )

    # 3. Run Independent BlackJAX Adaptive Tempered SMC across 3 replicates
    smc_runners = [
        make_tuned_blackjax_smc_runner(
            sp.log_prob, sp.dim, n_particles=512, n_mcmc_steps=8, prior_scale=3.0, target_ess=0.75
        )
        for sp in specs
    ]

    smc_pw: list[np.ndarray] = []
    smc_rows: list[dict[str, Any]] = []
    smc_per_model_details: list[dict[str, Any]] = []
    for rep in range(n_reps):
        lz_rep = np.zeros(n_models, dtype=np.float64)
        evals_rep = 0
        wall_rep = 0.0
        steps_rep = []
        betas_rep = []
        for m_idx, runner in enumerate(smc_runners):
            out = runner(jax.random.PRNGKey(5000 + rep * 100 + m_idx))
            lz_rep[m_idx] = out["log_z_hat"]
            evals_rep += out["n_evals"]
            wall_rep += out["wall_s"]
            steps_rep.append(out["n_steps"])
            betas_rep.append(out["beta_end"])
            smc_per_model_details.append(
                {
                    "rep": rep,
                    "model": specs[m_idx].name,
                    "log_z_hat": out["log_z_hat"],
                    "n_steps": out["n_steps"],
                    "beta_end": out["beta_end"],
                    "n_evals": out["n_evals"],
                    "wall_s": out["wall_s"],
                }
            )
        pw = pairwise_diffs(lz_rep)
        smc_pw.append(pw)
        smc_rows.append(
            {
                "rep": rep,
                "method": "BlackJAX Adaptive SMC",
                "method_key": "blackjax_adaptive_smc",
                "bridge_scalar_evals": 0,
                "nuts_warmup_grad_steps": 0,
                "nuts_sampling_grad_steps": 0,
                "smc_logical_target_calls": int(evals_rep),
                "chi2_per_df": float("nan"),
                "max_holonomy_z": float("nan"),
                "max_abs_edge_corr": float("nan"),
                "n_edges": 0,
                "n_cycles": 0,
                "graph_wall_s": float(wall_rep),
                "total_wall_s": float(wall_rep),
                "rmse_vs_ref": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
                "mae_vs_ref": float(np.mean(np.abs(pw - ref_pw))),
                "log_z_rel": (lz_rep - lz_rep[0]).tolist(),
                "mean_smc_steps": float(np.mean(steps_rep)),
                "min_beta_end": float(np.min(betas_rep)),
            }
        )
        print(
            f"  SMC rep={rep}: logical_calls={evals_rep:,}, mean_steps={np.mean(steps_rep):.1f}, "
            f"min_beta={np.min(betas_rep):.3f}, rmse_vs_ref={smc_rows[-1]['rmse_vs_ref']:.4f}, wall={wall_rep:.2f}s"
        )

    # 4. Compute pairwise log-BF replicate stability & accuracy vs. independent reference
    fep_hac_mat = np.stack(fep_hac_pw, axis=0)
    fep_lag0_mat = np.stack(fep_lag0_pw, axis=0)
    fep_diag_mat = np.stack(fep_diag_pw, axis=0)
    smc_mat = np.stack(smc_pw, axis=0)

    def _summarize(name: str, key: str, mat: np.ndarray, rows: list[dict[str, Any]]) -> dict[str, Any]:
        rep_sd_per_pair = np.std(mat, axis=0, ddof=1)
        rms_rep_sd = float(np.sqrt(np.mean(rep_sd_per_pair**2)))
        max_rep_sd = float(np.max(rep_sd_per_pair))
        mean_pw = np.mean(mat, axis=0)
        mean_rmse_vs_ref = float(np.sqrt(np.mean((mean_pw - ref_pw) ** 2)))
        rep_rmses = np.array([r["rmse_vs_ref"] for r in rows], dtype=np.float64)
        chi2_vals = [r["chi2_per_df"] for r in rows if np.isfinite(r["chi2_per_df"])]
        hol_vals = [r["max_holonomy_z"] for r in rows if np.isfinite(r["max_holonomy_z"])]
        g_walls = [r["graph_wall_s"] for r in rows]
        t_walls = [r["total_wall_s"] for r in rows]
        return {
            "method": name,
            "method_key": key,
            "rms_rep_sd": rms_rep_sd,
            "max_rep_sd": max_rep_sd,
            "mean_vec_rmse_vs_ref": mean_rmse_vs_ref,
            "rep_rmse_vs_ref_mean": float(np.mean(rep_rmses)),
            "rep_rmse_vs_ref_sd": float(np.std(rep_rmses, ddof=1)),
            "bridge_scalar_evals_mean": float(np.mean([r["bridge_scalar_evals"] for r in rows])),
            "nuts_warmup_grad_steps_mean": float(np.mean([r["nuts_warmup_grad_steps"] for r in rows])),
            "nuts_sampling_grad_steps_mean": float(np.mean([r["nuts_sampling_grad_steps"] for r in rows])),
            "smc_logical_target_calls_mean": float(np.mean([r["smc_logical_target_calls"] for r in rows])),
            "chi2_per_df_mean": float(np.mean(chi2_vals)) if chi2_vals else None,
            "max_holonomy_mean": float(np.mean(hol_vals)) if hol_vals else None,
            "graph_wall_s_cold": float(g_walls[0]),
            "graph_wall_s_steady": float(np.mean(g_walls[1:])) if len(g_walls) > 1 else float(g_walls[0]),
            "graph_wall_s_mean": float(np.mean(g_walls)),
            "total_wall_s_mean": float(np.mean(t_walls)),
        }

    summaries = [
        _summarize("FEP Graph (Gen. GLS, HAC)", "fep_gen_gls_hac", fep_hac_mat, fep_hac_rows),
        _summarize("FEP Graph (Gen. GLS, Lag-0)", "fep_gen_gls_lag0", fep_lag0_mat, fep_lag0_rows),
        _summarize("FEP Graph (Diag. GLS)", "fep_diag_gls", fep_diag_mat, fep_diag_rows),
        _summarize("BlackJAX Adaptive SMC", "blackjax_adaptive_smc", smc_mat, smc_rows),
    ]

    # Save per-replicate CSV including per-replicate relative evidence vectors
    csv_path = RESULTS_DIR / "sota_posteriordb.csv"
    lz_cols = [f"log_z_rel_M{m + 1}" for m in range(n_models)]
    fieldnames = [
        "rep",
        "method",
        "method_key",
        "bridge_scalar_evals",
        "nuts_warmup_grad_steps",
        "nuts_sampling_grad_steps",
        "smc_logical_target_calls",
        "chi2_per_df",
        "max_holonomy_z",
        "max_abs_edge_corr",
        "n_edges",
        "n_cycles",
        "graph_wall_s",
        "total_wall_s",
        "rmse_vs_ref",
        "mae_vs_ref",
    ] + lz_cols
    all_rows = []
    for rows in (fep_hac_rows, fep_lag0_rows, fep_diag_rows, smc_rows):
        for r in rows:
            row_out = {k: r[k] for k in fieldnames if k in r}
            for m_idx, col in enumerate(lz_cols):
                row_out[col] = float(r["log_z_rel"][m_idx])
            all_rows.append(row_out)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Save summary JSON
    summary_payload = {
        "dataset": "posteriordb:sblrc-blr",
        "n_obs": int(y_np.shape[0]),
        "n_models": n_models,
        "n_pairs": n_models * (n_models - 1) // 2,
        "n_replicates": n_reps,
        "model_names": [sp.name for sp in specs],
        "model_dims": [sp.dim for sp in specs],
        "independent_reference": {
            "log_z": ref_log_z.tolist(),
            "log_z_rel": (ref_log_z - ref_log_z[0]).tolist(),
            "num_se": ref_se.tolist(),
            "details": ref_details,
        },
        "nuts_diagnostics": {
            "total_chains_batched": total_chains,
            "chains_per_rep": n_chains_per_rep,
            "max_rhat_pooled_12chains": float(nuts_max_rhat),
            "total_sampling_divergences": int(nuts_total_divs),
            "warmup_grad_steps_per_rep": int(nuts_warm_grad_per_rep),
            "sampling_grad_steps_per_rep": int(nuts_samp_grad_per_rep),
            "amortized_wall_s_per_rep": float(nuts_wall_per_rep),
            "batched_12chain_wall_s_total": float(nuts_wall_total),
        },
        "smc_per_model_runs": smc_per_model_details,
        "mean_log_z_rel": {
            "fep_gen_gls_hac": np.mean([r["log_z_rel"] for r in fep_hac_rows], axis=0).tolist(),
            "fep_gen_gls_lag0": np.mean([r["log_z_rel"] for r in fep_lag0_rows], axis=0).tolist(),
            "fep_diag_gls": np.mean([r["log_z_rel"] for r in fep_diag_rows], axis=0).tolist(),
            "blackjax_adaptive_smc": np.mean([r["log_z_rel"] for r in smc_rows], axis=0).tolist(),
        },
        "summaries": summaries,
        "total_script_wall_s": float(time.perf_counter() - t_total),
    }
    json_path = RESULTS_DIR / "sota_posteriordb.json"
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n=== Summary (posteriordb sblrc-blr 6-model family, 15 pairs, 3 replicates) ===")
    for s in summaries:
        chi2_str = f"{s['chi2_per_df_mean']:.2f}" if s["chi2_per_df_mean"] is not None else "--"
        hol_str = f"{s['max_holonomy_mean']:.2f}" if s["max_holonomy_mean"] is not None else "--"
        print(
            f"  {s['method']:<28s} | Rep SD: {s['rms_rep_sd']:.4f} | "
            f"Rep RMSE vs Ref: {s['rep_rmse_vs_ref_mean']:.4f} +/- {s['rep_rmse_vs_ref_sd']:.4f} | "
            f"Mean-vec RMSE: {s['mean_vec_rmse_vs_ref']:.4f} | "
            f"chi2/df: {chi2_str} | max_hol: {hol_str} | "
            f"Steady wall: {s['graph_wall_s_steady']:.2f}s"
        )
    print(f"Saved {csv_path} and {json_path} in {summary_payload['total_script_wall_s']:.2f}s.")


if __name__ == "__main__":
    main()
