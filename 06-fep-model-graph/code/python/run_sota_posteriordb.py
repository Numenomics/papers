#!/usr/bin/env python3
"""Real-Data SOTA Benchmark on posteriordb `sblrc-blr` (16-Model Non-Conjugate Lattice).

Constructs a 16-model non-conjugate regression lattice on `posteriordb` `sblrc-blr`
(`apin/data/sblrc.json`, N = 100, D = 5):
  - 4 predictor subsets: {1,2}, {1,2,3}, {1,2,3,4}, {1,2,3,5}
  - 2 observation likelihoods: Gaussian vs. variance-matched Student-t_{nu=4}
  - 2 regression-coefficient prior scales: Diffuse N(0, 10^2) vs. Regularized N(0, 2^2)
  - Shared Half-Normal(0, 10) scale prior on sigma (no model is conjugate)
  => 16 models (d in {3, 4, 5}), 120 pairwise log-Bayes factors, 3 replicates.

Note on scope boundary (documented in Paper 6): adding {1,2,3,4,5} jointly with
{1,2,3,4} and {1,2,3,5} induces a ~480-nat (>50-sigma) posterior chasm where sigma
drops ~200x; fixed-16-step linear Tier C SMC fails across that chasm while cycle-closure
diagnostics flag the breakdown (chi2/df = 5.88).

Compares against independent high-precision references (analytic beta + 1D quadrature
for all 8 Gaussian models; 8 x 32,768 scrambled Sobol t_7 IS for all 8 Student-t_4 models):
  1. FEP 2-Connected Graph (Gen. GLS, HAC, Std. BAR)
  2. FEP 2-Connected Graph (Gen. GLS, HAC, Warp-III Adapt.)
  3. FEP 2-Connected Graph (Gen. GLS, Lag-0)
  4. FEP 2-Connected Graph (Diag. GLS)
  5. FEP Spanning-Tree Baseline (15 edges)
  6. Independent Gaussian Bridge Sampling
  7. Independent Warp-III Bridge Sampling
  8. Independent BlackJAX Adaptive Tempered SMC (beta = 1.0)

Outputs:
  - results/sota_posteriordb.json
  - results/sota_posteriordb.csv
"""

from __future__ import annotations

import argparse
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

PAPER_ROOT = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_ROOT.parent / "shared" / "python"
LOCAL_PY = PAPER_ROOT / "code" / "python"
sys.path.insert(0, str(SHARED_PY))
sys.path.insert(0, str(LOCAL_PY))

from bench_bridge import write_results_csv  # noqa: E402
from model_fep_graph import (  # noqa: E402
    ModelSpec,
    estimate_independent_warp3_single,
    execute_frozen_fep_graph,
    plan_and_refine_fep_graph,
    solve_cycle_closure_laplacian,
    solve_meng_wong_np,
)
from sota_and_posteriordb import (  # noqa: E402
    APIN_DATA_DIR,
    _normal_lpdf,
)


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


def build_sblrc_lattice(
    include_12345: bool = False,
) -> tuple[list[ModelSpec], list[dict[str, Any]], np.ndarray, np.ndarray]:
    data = json.loads((APIN_DATA_DIR / "sblrc.json").read_text(encoding="utf-8"))
    X_all_np = np.asarray(data["X"], dtype=np.float64)
    y_np = np.asarray(data["y"], dtype=np.float64)
    X_all = jnp.asarray(X_all_np, dtype=jnp.float64)
    y = jnp.asarray(y_np, dtype=jnp.float64)
    log2 = jnp.log(2.0)

    subsets = [
        ("12", [0, 1]),
        ("123", [0, 1, 2]),
        ("1234", [0, 1, 2, 3]),
        ("1235", [0, 1, 2, 4]),
    ]
    if include_12345:
        subsets.append(("12345", [0, 1, 2, 3, 4]))
    likelihoods = [("Gauss", "gauss"), ("T4", "t4")]
    prior_scales = [("P10", 10.0), ("P2", 2.0)]

    specs: list[ModelSpec] = []
    meta: list[dict[str, Any]] = []

    for sub_tag, cols in subsets:
        Xc = X_all[:, jnp.asarray(cols)]
        D = len(cols)
        param_names = tuple(f"beta.{c + 1}" for c in cols) + ("log_sigma",)
        for lik_tag, lik_code in likelihoods:
            for pr_tag, tau_beta in prior_scales:
                name = f"M_{sub_tag}_{lik_tag}_{pr_tag}"

                def _make_lp(X_mat=Xc, d_c=D, lik=lik_code, tau=tau_beta):
                    def log_prob(z: jax.Array) -> jax.Array:
                        beta = z[:d_c]
                        log_sigma = z[d_c]
                        sigma = jnp.exp(log_sigma)
                        lp = jnp.sum(_normal_lpdf(beta, 0.0, tau))
                        lp = lp + _normal_lpdf(sigma, 0.0, 10.0) + log2 + log_sigma
                        mu = X_mat @ beta
                        if lik == "gauss":
                            lp = lp + jnp.sum(_normal_lpdf(y, mu, sigma))
                        else:
                            t_scale = sigma * jnp.sqrt(2.0 / 4.0)
                            lp = lp + jnp.sum(_student_t_lpdf(y, mu, t_scale, df=4.0))
                        return lp

                    return log_prob

                meta.append(
                    {
                        "name": name,
                        "cols": cols,
                        "likelihood": lik_code,
                        "prior_sd": tau_beta,
                        "dim": D + 1,
                    }
                )
                specs.append(ModelSpec(name=name, param_names=param_names, log_prob=_make_lp()))

    return specs, meta, X_all_np, y_np


def build_16model_sblrc_lattice() -> tuple[list[ModelSpec], list[dict[str, Any]], np.ndarray, np.ndarray]:
    return build_sblrc_lattice(include_12345=False)


def build_20model_sblrc_lattice() -> tuple[list[ModelSpec], list[dict[str, Any]], np.ndarray, np.ndarray]:
    return build_sblrc_lattice(include_12345=True)


def compute_reference_log_evidences(
    specs: list[ModelSpec],
    meta: list[dict[str, Any]],
    X_all: np.ndarray,
    y: np.ndarray,
    n_sobol_scrambles: int = 8,
    sobol_pow2: int = 15,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    n_obs = y.shape[0]
    ref_log_z = np.zeros(len(specs), dtype=np.float64)
    ref_se = np.zeros(len(specs), dtype=np.float64)
    details: list[dict[str, Any]] = []

    for idx, (sp, info) in enumerate(zip(specs, meta)):
        tau2 = float(info["prior_sd"]) ** 2
        if info["likelihood"] == "gauss":
            Xc = X_all[:, info["cols"]]
            U, s_vals, _ = np.linalg.svd(Xc, full_matrices=False)
            uty = U.T @ y
            y_perp_sq = float(np.sum(y**2) - np.sum(uty**2))
            s2 = s_vals**2
            d_x = len(s_vals)

            def _log_integrand(log_sig: float) -> float:
                sig = np.exp(log_sig)
                sig2 = sig**2
                eig_y = sig2 + tau2 * s2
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

            res_opt = optimize.minimize_scalar(
                lambda ls: -_log_integrand(ls), bounds=(-5.0, 5.0), method="bounded"
            )
            peak = float(_log_integrand(float(res_opt.x)))
            val, err = integrate.quad(
                lambda ls: np.exp(_log_integrand(ls) - peak),
                -20.0,
                20.0,
                epsabs=1e-12,
                epsrel=1e-12,
            )
            lz = float(peak + np.log(val))
            se_num = float(err / max(val, 1e-300))
            ref_log_z[idx] = lz
            ref_se[idx] = se_num
            details.append(
                {"model": sp.name, "method": "analytic_beta_plus_1d_quad", "log_z": lz, "num_se": se_num}
            )
        else:
            dim = sp.dim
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
                sampler = qmc.Sobol(d=dim + 1, scramble=True, seed=300 + s_idx)
                u = np.clip(sampler.random_base2(m=sobol_pow2), 1e-12, 1.0 - 1e-12)
                z_norm = stats.norm.ppf(u[:, :dim])
                chi2_draw = stats.chi2.ppf(u[:, dim], df=nu_prop)
                t_std = z_norm / np.sqrt(chi2_draw[:, None] / nu_prop)
                x_pts = mode[None, :] + t_std @ L.T
                lp_target = np.asarray(lp_batch(jnp.asarray(x_pts, dtype=jnp.float64)), dtype=np.float64)
                quad_q = np.sum(((x_pts - mode[None, :]) @ L_inv.T) ** 2, axis=-1)
                lp_prop = t_const - 0.5 * (nu_prop + dim) * np.log1p(quad_q / nu_prop)
                lw = lp_target - lp_prop
                m_lw = float(np.max(lw))
                scramble_lzs.append(m_lw + float(np.log(np.mean(np.exp(lw - m_lw)))))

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

    chains, warm_steps_all, samp_steps_all, divs_all = jax.vmap(_run_chain)(
        init_pos, jax.random.split(k_warm, n_chains), jax.random.split(k_run, n_chains)
    )
    chains.block_until_ready()
    wall_s = time.perf_counter() - t0
    rhat_vals = np.asarray(blackjax.diagnostics.potential_scale_reduction(chains, chain_axis=0, sample_axis=1))
    return {
        "chains": np.asarray(chains, dtype=np.float64),
        "max_rhat": float(np.nanmax(rhat_vals)),
        "divergences": int(jnp.sum(divs_all)),
        "warmup_grad_evals": int(jnp.sum(warm_steps_all)),
        "sampling_grad_evals": int(jnp.sum(samp_steps_all)),
        "wall_s": float(wall_s),
    }


def run_independent_gaussian_bridge(
    specs: list[ModelSpec],
    pilots: list[jax.Array],
    execs: list[jax.Array],
    rng_seed: int,
    n_prop_mult: int = 1,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(rng_seed)
    log_z_hat = np.zeros(len(specs), dtype=np.float64)
    total_evals = 0

    for idx, (sp, p_draws, e_draws) in enumerate(zip(specs, pilots, execs)):
        p_np = np.asarray(p_draws, dtype=np.float64)
        e_np = np.asarray(e_draws, dtype=np.float64)
        n_post, d = e_np.shape
        n_prop = n_post * n_prop_mult
        mu = np.mean(p_np, axis=0)
        cov = np.cov(p_np, rowvar=False) + 1e-6 * np.eye(d)
        L = np.linalg.cholesky(cov)
        L_inv = np.linalg.inv(L)
        log_det_L = float(np.sum(np.log(np.diag(L))))
        const = -0.5 * d * np.log(2.0 * np.pi) - log_det_L

        prop_np = mu[None, :] + rng.standard_normal((n_prop, d)) @ L.T
        lp_batch = jax.jit(jax.vmap(sp.log_prob))
        lp_post = np.asarray(lp_batch(jnp.asarray(e_np, dtype=jnp.float64)), dtype=np.float64)
        lp_prop = np.asarray(lp_batch(jnp.asarray(prop_np, dtype=jnp.float64)), dtype=np.float64)
        total_evals += n_post + n_prop

        def _lq(x_arr: np.ndarray) -> np.ndarray:
            z = (x_arr - mu[None, :]) @ L_inv.T
            return const - 0.5 * np.sum(z**2, axis=-1)

        l_prop = lp_prop - _lq(prop_np)
        l_post = lp_post - _lq(e_np)
        delta, _, _, _, _, _, _, res, converged = solve_meng_wong_np(l_prop, l_post)
        assert converged, f"Independent Gaussian bridge BAR failed on {sp.name} (res={res})"
        log_z_hat[idx] = float(delta)

    return {
        "log_z_hat": log_z_hat,
        "bridge_evals": int(total_evals),
        "wall_s": float(time.perf_counter() - t0),
    }


def run_independent_warp3_bridge(
    specs: list[ModelSpec],
    pilots: list[jax.Array],
    execs: list[jax.Array],
    rng_seed: int,
    n_prop_mult: int = 1,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(rng_seed)
    log_z_hat = np.zeros(len(specs), dtype=np.float64)
    total_evals = 0

    for idx, (sp, p_draws, e_draws) in enumerate(zip(specs, pilots, execs)):
        p_np = np.asarray(p_draws, dtype=np.float64)
        e_np = np.asarray(e_draws, dtype=np.float64)
        n_prop = e_np.shape[0] * n_prop_mult
        lp_batch = jax.jit(jax.vmap(sp.log_prob))
        res = estimate_independent_warp3_single(
            lambda xs, fn=lp_batch: np.asarray(fn(jnp.asarray(xs, dtype=jnp.float64)), dtype=np.float64),
            p_np,
            e_np,
            rng,
            n_prop_draws=n_prop,
            cov_inflate=1.0,
            max_iters=200,
            tol=1e-10,
        )
        assert res["bar_converged"], f"Independent Warp-III BAR failed on {sp.name}"
        log_z_hat[idx] = float(res["log_z"])
        total_evals += int(res["n_evals"])

    return {
        "log_z_hat": log_z_hat,
        "bridge_evals": int(total_evals),
        "wall_s": float(time.perf_counter() - t0),
    }


def make_tuned_blackjax_smc_runner(
    log_prob,
    dim: int,
    n_particles: int = 512,
    n_mcmc_steps: int = 8,
    prior_scale: float = 3.0,
    target_ess: float = 0.75,
):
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
        assert np.isfinite(log_z_acc) and abs(beta_end - 1.0) < 1e-12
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
    m = len(log_z)
    return np.asarray(
        [float(log_z[j] - log_z[i]) for i in range(m) for j in range(i + 1, m)],
        dtype=np.float64,
    )


def posterior_probs(log_z: np.ndarray) -> np.ndarray:
    z = log_z - np.max(log_z)
    p = np.exp(z)
    return p / np.sum(p)


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.sum(np.abs(p - q)))


def run_sblrc_16model_benchmark(results_dir: Path) -> None:
    t_total = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)

    specs, meta, X_all_np, y_np = build_16model_sblrc_lattice()
    n_models = len(specs)
    n_pairs = n_models * (n_models - 1) // 2
    n_reps = 3
    print(f"16-Model posteriordb sblrc-blr Lattice: M={n_models}, pairs={n_pairs}, reps={n_reps}", flush=True)

    t_ref = time.perf_counter()
    ref_log_z, ref_se, ref_details = compute_reference_log_evidences(specs, meta, X_all_np, y_np)
    ref_pw = pairwise_diffs(ref_log_z)
    ref_probs = posterior_probs(ref_log_z)
    print(f"Reference log evidences computed in {time.perf_counter() - t_ref:.2f}s (max SE={np.max(ref_se):.2e})", flush=True)

    # 1. BlackJAX NUTS across 16 models
    n_chains_per_rep = 4
    total_chains = n_reps * n_chains_per_rep
    n_warmup = 300
    n_samples = 256
    nuts_key = jax.random.PRNGKey(202617)
    nuts_chains_by_model: list[np.ndarray] = []
    nuts_wall_total = 0.0
    nuts_warm_grad_total = 0
    nuts_samp_grad_total = 0
    nuts_max_rhat = 0.0
    nuts_total_divs = 0

    for sp in specs:
        nuts_key, km = jax.random.split(nuts_key)
        res = run_blackjax_nuts_detailed(
            sp.log_prob, sp.dim, km, n_warmup=n_warmup, n_samples=n_samples, n_chains=total_chains
        )
        nuts_chains_by_model.append(res["chains"])
        nuts_wall_total += res["wall_s"]
        nuts_warm_grad_total += res["warmup_grad_evals"]
        nuts_samp_grad_total += res["sampling_grad_evals"]
        nuts_max_rhat = max(nuts_max_rhat, res["max_rhat"])
        nuts_total_divs += res["divergences"]
    nuts_wall_per_rep = nuts_wall_total / n_reps
    nuts_warm_grad_per_rep = int(round(nuts_warm_grad_total / n_reps))
    nuts_samp_grad_per_rep = int(round(nuts_samp_grad_total / n_reps))
    print(
        f"NUTS (16 models x 12 chains): max_rhat={nuts_max_rhat:.4f}, divs={nuts_total_divs}, "
        f"wall/rep={nuts_wall_per_rep:.2f}s, warm_grad/rep={nuts_warm_grad_per_rep:,}, "
        f"samp_grad/rep={nuts_samp_grad_per_rep:,}",
        flush=True,
    )

    chain_ids_2 = np.concatenate([np.zeros(n_samples, dtype=int), np.ones(n_samples, dtype=int)])
    chain_ids_list = [chain_ids_2 for _ in specs]

    method_meta = [
        ("fep_2c_hac", "FEP Graph (Gen. GLS, HAC)"),
        ("fep_2c_warp3_adapt", "FEP Graph (Warp-III Adapt., HAC)"),
        ("fep_2c_lag0", "FEP Graph (Gen. GLS, Lag-0)"),
        ("fep_2c_diag", "FEP Graph (Diag. GLS)"),
        ("fep_tree", "Spanning-Tree Graph (15 edges)"),
        ("indep_bridge", "Indep. Gaussian Bridge"),
        ("indep_warp3", "Indep. Warp-III Bridge"),
        ("blackjax_smc", "BlackJAX Adaptive SMC"),
    ]
    methods_data: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in method_meta}
    pw_store: dict[str, list[np.ndarray]] = {k: [] for k, _ in method_meta}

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

        # 2A. FEP 2-Connected Graph (Standard BAR)
        t0 = time.perf_counter()
        plan_2c = plan_and_refine_fep_graph(
            specs, pilots, jax.random.PRNGKey(1000 + rep),
            extra_chords_ratio=0.85,
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
            pilot_chain_ids=chain_ids_list,
            tier_b_mode="standard",
        )
        sol_hac, ests = execute_frozen_fep_graph(
            specs, execs, plan_2c, jax.random.PRNGKey(2000 + rep),
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
            exec_chain_ids=chain_ids_list,
        )
        wall_2c = time.perf_counter() - t0
        evals_2c = int(plan_2c.plan_evals + sum(e.n_evals for e in ests))

        sol_lag0 = solve_cycle_closure_laplacian(
            n_models, plan_2c.edges, ests, plan_2c.cycles,
            use_full_covariance=True, use_bidirectional_blame=True, chain_ids=None,
        )
        sol_diag = solve_cycle_closure_laplacian(
            n_models, plan_2c.edges, ests, plan_2c.cycles,
            use_full_covariance=False, use_bidirectional_blame=True,
        )

        for key_m, sol_x in [("fep_2c_hac", sol_hac), ("fep_2c_lag0", sol_lag0), ("fep_2c_diag", sol_diag)]:
            lz = np.asarray(sol_x.log_z_hat, dtype=np.float64)
            pw = pairwise_diffs(lz)
            pw_store[key_m].append(pw)
            methods_data[key_m].append({
                "rep": rep,
                "rmse": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
                "mae": float(np.mean(np.abs(pw - ref_pw))),
                "tvd": tvd(posterior_probs(lz), ref_probs),
                "evals": evals_2c,
                "wall_s": float(wall_2c),
                "total_wall_s": float(wall_2c + nuts_wall_per_rep),
                "n_edges": len(plan_2c.edges),
                "n_cycles": len(plan_2c.cycles),
                "chi2_per_df": float(sol_x.global_chi2 / max(sol_x.cycle_df, 1)),
                "max_holonomy_z": float(jnp.max(sol_x.cycle_holonomy_z)),
            })

        # 2A-W3. FEP 2-Connected Graph (Phase-1 Adaptive Warp-III Tier B, HAC)
        t0 = time.perf_counter()
        plan_w3 = plan_and_refine_fep_graph(
            specs, pilots, jax.random.PRNGKey(1000 + rep),
            extra_chords_ratio=0.85,
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
            pilot_chain_ids=chain_ids_list,
            tier_b_mode="warp3_adaptive",
        )
        sol_w3, ests_w3 = execute_frozen_fep_graph(
            specs, execs, plan_w3, jax.random.PRNGKey(2000 + rep),
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
            exec_chain_ids=chain_ids_list,
        )
        wall_w3 = time.perf_counter() - t0
        evals_w3 = int(plan_w3.plan_evals + sum(e.n_evals for e in ests_w3))
        lz_w3 = np.asarray(sol_w3.log_z_hat, dtype=np.float64)
        pw_w3 = pairwise_diffs(lz_w3)
        pw_store["fep_2c_warp3_adapt"].append(pw_w3)
        methods_data["fep_2c_warp3_adapt"].append({
            "rep": rep,
            "rmse": float(np.sqrt(np.mean((pw_w3 - ref_pw) ** 2))),
            "mae": float(np.mean(np.abs(pw_w3 - ref_pw))),
            "tvd": tvd(posterior_probs(lz_w3), ref_probs),
            "evals": evals_w3,
            "wall_s": float(wall_w3),
            "total_wall_s": float(wall_w3 + nuts_wall_per_rep),
            "n_edges": len(plan_w3.edges),
            "n_cycles": len(plan_w3.cycles),
            "chi2_per_df": float(sol_w3.global_chi2 / max(sol_w3.cycle_df, 1)),
            "max_holonomy_z": float(jnp.max(sol_w3.cycle_holonomy_z)),
            "warp3_edges": sum(1 for e in ests_w3 if e.tier_used == "tier_b_warp3"),
        })

        # 2B. FEP Spanning-Tree baseline
        t0 = time.perf_counter()
        plan_st = plan_and_refine_fep_graph(
            specs, pilots, jax.random.PRNGKey(3000 + rep),
            spanning_tree_only=True,
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
            pilot_chain_ids=chain_ids_list,
        )
        sol_st, ests_st = execute_frozen_fep_graph(
            specs, execs, plan_st, jax.random.PRNGKey(4000 + rep),
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
            exec_chain_ids=chain_ids_list,
        )
        wall_st = time.perf_counter() - t0
        evals_st = int(plan_st.plan_evals + sum(e.n_evals for e in ests_st))
        lz_st = np.asarray(sol_st.log_z_hat, dtype=np.float64)
        pw_st = pairwise_diffs(lz_st)
        pw_store["fep_tree"].append(pw_st)
        methods_data["fep_tree"].append({
            "rep": rep,
            "rmse": float(np.sqrt(np.mean((pw_st - ref_pw) ** 2))),
            "mae": float(np.mean(np.abs(pw_st - ref_pw))),
            "tvd": tvd(posterior_probs(lz_st), ref_probs),
            "evals": evals_st,
            "wall_s": float(wall_st),
            "total_wall_s": float(wall_st + nuts_wall_per_rep),
            "n_edges": len(plan_st.edges),
        })

        # 2C. Independent Gaussian Bridge Sampling
        br_res = run_independent_gaussian_bridge(specs, pilots, execs, rng_seed=5000 + rep)
        pw_br = pairwise_diffs(br_res["log_z_hat"])
        pw_store["indep_bridge"].append(pw_br)
        methods_data["indep_bridge"].append({
            "rep": rep,
            "rmse": float(np.sqrt(np.mean((pw_br - ref_pw) ** 2))),
            "mae": float(np.mean(np.abs(pw_br - ref_pw))),
            "tvd": tvd(posterior_probs(br_res["log_z_hat"]), ref_probs),
            "evals": br_res["bridge_evals"],
            "wall_s": br_res["wall_s"],
            "total_wall_s": float(br_res["wall_s"] + nuts_wall_per_rep),
        })

        # 2D. Independent Warp-III Bridge Sampling
        w3_res = run_independent_warp3_bridge(specs, pilots, execs, rng_seed=6000 + rep)
        pw_iw3 = pairwise_diffs(w3_res["log_z_hat"])
        pw_store["indep_warp3"].append(pw_iw3)
        methods_data["indep_warp3"].append({
            "rep": rep,
            "rmse": float(np.sqrt(np.mean((pw_iw3 - ref_pw) ** 2))),
            "mae": float(np.mean(np.abs(pw_iw3 - ref_pw))),
            "tvd": tvd(posterior_probs(w3_res["log_z_hat"]), ref_probs),
            "evals": w3_res["bridge_evals"],
            "wall_s": w3_res["wall_s"],
            "total_wall_s": float(w3_res["wall_s"] + nuts_wall_per_rep),
        })

        print(
            f"  Rep {rep}: 2C-HAC={methods_data['fep_2c_hac'][-1]['rmse']:.4f}, "
            f"2C-W3Adapt={methods_data['fep_2c_warp3_adapt'][-1]['rmse']:.4f} "
            f"(w3_edges={methods_data['fep_2c_warp3_adapt'][-1]['warp3_edges']}), "
            f"Tree={methods_data['fep_tree'][-1]['rmse']:.4f}, "
            f"GaussBr={methods_data['indep_bridge'][-1]['rmse']:.4f}, "
            f"Warp3Br={methods_data['indep_warp3'][-1]['rmse']:.4f}",
            flush=True,
        )

    # 3. Independent BlackJAX Adaptive Tempered SMC across 3 replicates
    print("Running Independent BlackJAX Adaptive Tempered SMC (16 models x 3 reps)...", flush=True)
    smc_runners = [
        make_tuned_blackjax_smc_runner(sp.log_prob, sp.dim, n_particles=512, n_mcmc_steps=8, prior_scale=3.0, target_ess=0.75)
        for sp in specs
    ]
    smc_key = jax.random.PRNGKey(202698)
    for rep in range(n_reps):
        lz_smc = np.zeros(n_models, dtype=np.float64)
        evals_smc = 0
        wall_smc = 0.0
        steps_smc = 0
        for idx, runner in enumerate(smc_runners):
            smc_key, ks = jax.random.split(smc_key)
            r = runner(ks)
            lz_smc[idx] = r["log_z_hat"]
            evals_smc += r["n_evals"]
            wall_smc += r["wall_s"]
            steps_smc += r["n_steps"]
        pw_smc = pairwise_diffs(lz_smc)
        pw_store["blackjax_smc"].append(pw_smc)
        methods_data["blackjax_smc"].append({
            "rep": rep,
            "rmse": float(np.sqrt(np.mean((pw_smc - ref_pw) ** 2))),
            "mae": float(np.mean(np.abs(pw_smc - ref_pw))),
            "tvd": tvd(posterior_probs(lz_smc), ref_probs),
            "evals": int(evals_smc),
            "n_steps_total": int(steps_smc),
            "wall_s": float(wall_smc),
            "total_wall_s": float(wall_smc),
        })
        print(
            f"  SMC rep={rep}: rmse={methods_data['blackjax_smc'][-1]['rmse']:.4f}, "
            f"tvd={methods_data['blackjax_smc'][-1]['tvd']:.5f}, evals={evals_smc:,}, wall={wall_smc:.2f}s",
            flush=True,
        )

    summaries: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for key_m, label_m in method_meta:
        rows = methods_data[key_m]
        pw_mat = np.vstack(pw_store[key_m])
        mean_pw = np.mean(pw_mat, axis=0)
        rms_rep_sd = float(np.sqrt(np.mean(np.var(pw_mat, axis=0, ddof=1))))
        mean_vec_rmse = float(np.sqrt(np.mean((mean_pw - ref_pw) ** 2)))
        chi2_vals = [r["chi2_per_df"] for r in rows if "chi2_per_df" in r]
        steady_wall = float(np.mean([r["wall_s"] for r in rows[1:]])) if len(rows) > 1 else float(rows[0]["wall_s"])
        summaries.append({
            "method_key": key_m,
            "method": label_m,
            "scalar_evals_mean": float(np.mean([r["evals"] for r in rows])),
            "rms_rep_sd": rms_rep_sd,
            "rep_rmse_vs_ref_mean": float(np.mean([r["rmse"] for r in rows])),
            "rep_rmse_vs_ref_sd": float(np.std([r["rmse"] for r in rows], ddof=1)),
            "mean_vec_rmse_vs_ref": mean_vec_rmse,
            "posterior_tvd_mean": float(np.mean([r["tvd"] for r in rows])),
            "chi2_per_df_mean": float(np.mean(chi2_vals)) if chi2_vals else None,
            "wall_s_mean": float(np.mean([r["wall_s"] for r in rows])),
            "wall_s_steady": steady_wall,
            "total_wall_s_mean": float(np.mean([r["total_wall_s"] for r in rows])),
        })
        for r in rows:
            csv_rows.append({
                "method_key": key_m,
                "method": label_m,
                "rep": r["rep"],
                "rmse": r["rmse"],
                "mae": r["mae"],
                "tvd": r["tvd"],
                "evals": r["evals"],
                "wall_s": r["wall_s"],
                "total_wall_s": r["total_wall_s"],
                "chi2_per_df": r.get("chi2_per_df", float("nan")),
            })

    summary_map = {s["method_key"]: s for s in summaries}
    fep_rmse = summary_map["fep_2c_hac"]["rep_rmse_vs_ref_mean"]
    fep_w3_rmse = summary_map["fep_2c_warp3_adapt"]["rep_rmse_vs_ref_mean"]
    smc_rmse = summary_map["blackjax_smc"]["rep_rmse_vs_ref_mean"]
    tree_rmse = summary_map["fep_tree"]["rep_rmse_vs_ref_mean"]
    fep_evals = summary_map["fep_2c_hac"]["scalar_evals_mean"]
    smc_evals = summary_map["blackjax_smc"]["scalar_evals_mean"]

    payload = {
        "wall_s": float(time.perf_counter() - t_total),
        "dataset": "posteriordb:sblrc-blr",
        "n_models": n_models,
        "n_pairs": n_pairs,
        "n_reps": n_reps,
        "reference": {
            "log_z": ref_log_z.tolist(),
            "num_se": ref_se.tolist(),
            "details": ref_details,
        },
        "nuts": {
            "max_rhat": nuts_max_rhat,
            "divergences": nuts_total_divs,
            "warmup_grad_steps_per_rep": nuts_warm_grad_per_rep,
            "sampling_grad_steps_per_rep": nuts_samp_grad_per_rep,
            "wall_s_per_rep": nuts_wall_per_rep,
        },
        "summaries": summaries,
        "ratios": {
            "smc_to_fep_std_rmse": float(smc_rmse / fep_rmse),
            "smc_to_fep_w3adapt_rmse": float(smc_rmse / fep_w3_rmse),
            "tree_to_fep_std_rmse": float(tree_rmse / fep_rmse),
            "fep_std_to_fep_w3adapt_rmse": float(fep_rmse / fep_w3_rmse),
            "smc_to_fep_bridge_evals": float(smc_evals / fep_evals),
            "smc_to_fep_plus_nuts_all_evals": float(
                smc_evals / (fep_evals + nuts_warm_grad_per_rep + nuts_samp_grad_per_rep)
            ),
        },
        "chasm_scope_boundary_note": (
            "Including M_12345 jointly with M_123/M_1234/M_1235 creates a ~480-nat (>50-sigma) "
            "posterior chasm where fixed-16-step linear Tier C SMC fails (RMSE ~242.9 nats) "
            "while cycle-closure chi2/df = 5.88 flags the breakdown."
        ),
    }
    write_results_csv(csv_rows, results_dir / "sota_posteriordb.csv")
    (results_dir / "sota_posteriordb.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved sota_posteriordb.json & sota_posteriordb.csv in {payload['wall_s']:.2f}s", flush=True)


def run_sblrc_20model_chasm_benchmark(results_dir: Path) -> None:
    """20-Model sblrc-blr Chasm Benchmark: conquering the 480-nat M_12345 posterior chasm."""
    t_all = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)
    specs, meta, X_all_np, y_np = build_20model_sblrc_lattice()
    n_models = len(specs)
    n_pairs = n_models * (n_models - 1) // 2
    n_reps = 3
    print(f"\n20-Model sblrc-blr Chasm Benchmark: M={n_models}, pairs={n_pairs}, reps={n_reps}", flush=True)

    ref_lz, ref_se, _ = compute_reference_log_evidences(specs, meta, X_all_np, y_np)
    ref_pw = pairwise_diffs(ref_lz)
    ref_probs = posterior_probs(ref_lz)
    chasm_nats = float(ref_lz[16] - ref_lz[8])
    print(
        f"References computed (max SE={np.max(ref_se):.2e}); "
        f"M_1234_Gauss_P10={ref_lz[8]:.2f}, M_12345_Gauss_P10={ref_lz[16]:.2f} (chasm={chasm_nats:.2f} nats)",
        flush=True,
    )

    n_chains_per_rep = 4
    total_chains = n_reps * n_chains_per_rep
    n_warmup = 300
    n_samples = 256
    nuts_key = jax.random.PRNGKey(202620)
    nuts_chains: list[np.ndarray] = []
    nuts_wall = 0.0
    max_rhat = 0.0
    tot_divs = 0
    for sp in specs:
        nuts_key, km = jax.random.split(nuts_key)
        res = run_blackjax_nuts_detailed(
            sp.log_prob, sp.dim, km, n_warmup=n_warmup, n_samples=n_samples, n_chains=total_chains
        )
        nuts_chains.append(res["chains"])
        nuts_wall += res["wall_s"]
        max_rhat = max(max_rhat, res["max_rhat"])
        tot_divs += res["divergences"]
    print(
        f"NUTS (20 models x 12 chains): max_rhat={max_rhat:.4f}, divs={tot_divs}, "
        f"wall/rep={nuts_wall / n_reps:.2f}s",
        flush=True,
    )

    chain_ids_2 = np.concatenate([np.zeros(n_samples, dtype=int), np.ones(n_samples, dtype=int)])
    chain_ids_list = [chain_ids_2 for _ in specs]

    method_meta = [
        ("fep_linear_tier_c", "FEP Graph (Linear Tier C)"),
        ("fep_ess_rmh_tier_c", "FEP Graph (ESS-Adaptive Tier C, RMH)"),
        ("fep_ess_hmc_tier_c", "FEP Graph (ESS-Adaptive Tier C, Precond-HMC)"),
        ("indep_warp3", "Indep. Warp-III Bridge"),
    ]
    results: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in method_meta}

    for rep in range(n_reps):
        c0 = rep * n_chains_per_rep
        pilots = [
            jnp.asarray(ch[c0 : c0 + 2].reshape(-1, sp.dim), dtype=jnp.float64)
            for ch, sp in zip(nuts_chains, specs)
        ]
        execs = [
            jnp.asarray(ch[c0 + 2 : c0 + 4].reshape(-1, sp.dim), dtype=jnp.float64)
            for ch, sp in zip(nuts_chains, specs)
        ]

        # 1. Fixed-16 linear Tier C
        t0 = time.perf_counter()
        plan_lin = plan_and_refine_fep_graph(
            specs, pilots, jax.random.PRNGKey(1000 + rep),
            extra_chords_ratio=0.85, use_full_covariance=True, use_bidirectional_tier_c=True,
            pilot_chain_ids=chain_ids_list, tier_b_mode="warp3_adaptive", tier_c_mode="linear",
        )
        sol_lin, ests_lin = execute_frozen_fep_graph(
            specs, execs, plan_lin, jax.random.PRNGKey(2000 + rep),
            use_full_covariance=True, use_bidirectional_tier_c=True, exec_chain_ids=chain_ids_list,
        )
        w_lin = time.perf_counter() - t0
        lz = np.asarray(sol_lin.log_z_hat, dtype=np.float64)
        pw = pairwise_diffs(lz)
        n_c_lin = sum(1 for ep in plan_lin.edge_plans if ep.tier == "tier_c_smc")
        max_bi_lin = float(np.nanmax([e.bi_discrepancy_z for e in ests_lin if np.isfinite(e.bi_discrepancy_z)])) if any(np.isfinite(e.bi_discrepancy_z) for e in ests_lin) else float("nan")
        results["fep_linear_tier_c"].append({
            "rep": rep, "rmse": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
            "max_err": float(np.max(np.abs(pw - ref_pw))),
            "tvd": tvd(posterior_probs(lz), ref_probs),
            "chi2_df": float(sol_lin.global_chi2 / max(sol_lin.cycle_df, 1)),
            "max_hol_z": float(jnp.max(sol_lin.cycle_holonomy_z)),
            "evals": int(plan_lin.plan_evals + sum(e.n_evals for e in ests_lin)),
            "wall_s": w_lin,
            "n_tier_c": n_c_lin,
            "max_bi_z": max_bi_lin,
        })

        # 2. ESS-Adaptive Bidirectional Tier C (RMH, ESS=0.85, R=16)
        t0 = time.perf_counter()
        plan_rmh = plan_and_refine_fep_graph(
            specs, pilots, jax.random.PRNGKey(1000 + rep),
            extra_chords_ratio=0.85, use_full_covariance=True, use_bidirectional_tier_c=True,
            pilot_chain_ids=chain_ids_list, tier_b_mode="warp3_adaptive",
            tier_c_mode="adaptive_rmh", tier_c_target_ess=0.85, tier_c_rejuv=16,
            max_refine_rounds=0,
        )
        sol_rmh, ests_rmh = execute_frozen_fep_graph(
            specs, execs, plan_rmh, jax.random.PRNGKey(2000 + rep),
            use_full_covariance=True, use_bidirectional_tier_c=True, exec_chain_ids=chain_ids_list,
        )
        w_rmh = time.perf_counter() - t0
        lz = np.asarray(sol_rmh.log_z_hat, dtype=np.float64)
        pw = pairwise_diffs(lz)
        n_c_rmh = sum(1 for ep in plan_rmh.edge_plans if ep.adaptive_ladder is not None)
        max_bi_rmh = float(np.nanmax([e.bi_discrepancy_z for e in ests_rmh if np.isfinite(e.bi_discrepancy_z)])) if any(np.isfinite(e.bi_discrepancy_z) for e in ests_rmh) else 0.0
        results["fep_ess_rmh_tier_c"].append({
            "rep": rep, "rmse": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
            "max_err": float(np.max(np.abs(pw - ref_pw))),
            "tvd": tvd(posterior_probs(lz), ref_probs),
            "chi2_df": float(sol_rmh.global_chi2 / max(sol_rmh.cycle_df, 1)),
            "max_hol_z": float(jnp.max(sol_rmh.cycle_holonomy_z)),
            "evals": int(plan_rmh.plan_evals + sum(e.n_evals for e in ests_rmh)),
            "wall_s": w_rmh,
            "n_tier_c": n_c_rmh,
            "max_bi_z": max_bi_rmh,
        })

        # 3. ESS-Adaptive Bidirectional Tier C (Precond-HMC, ESS=0.92, R=6x4)
        t0 = time.perf_counter()
        plan_hmc = plan_and_refine_fep_graph(
            specs, pilots, jax.random.PRNGKey(1000 + rep),
            extra_chords_ratio=0.85, use_full_covariance=True, use_bidirectional_tier_c=True,
            pilot_chain_ids=chain_ids_list, tier_b_mode="warp3_adaptive",
            tier_c_mode="adaptive_hmc", tier_c_target_ess=0.92, tier_c_rejuv=6, tier_c_leapfrog=4,
            max_refine_rounds=0,
        )
        sol_hmc, ests_hmc = execute_frozen_fep_graph(
            specs, execs, plan_hmc, jax.random.PRNGKey(2000 + rep),
            use_full_covariance=True, use_bidirectional_tier_c=True, exec_chain_ids=chain_ids_list,
        )
        w_hmc = time.perf_counter() - t0
        lz = np.asarray(sol_hmc.log_z_hat, dtype=np.float64)
        pw = pairwise_diffs(lz)
        n_c_hmc = sum(1 for ep in plan_hmc.edge_plans if ep.adaptive_ladder is not None)
        max_bi_hmc = float(np.nanmax([e.bi_discrepancy_z for e in ests_hmc if np.isfinite(e.bi_discrepancy_z)])) if any(np.isfinite(e.bi_discrepancy_z) for e in ests_hmc) else 0.0
        results["fep_ess_hmc_tier_c"].append({
            "rep": rep, "rmse": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
            "max_err": float(np.max(np.abs(pw - ref_pw))),
            "tvd": tvd(posterior_probs(lz), ref_probs),
            "chi2_df": float(sol_hmc.global_chi2 / max(sol_hmc.cycle_df, 1)),
            "max_hol_z": float(jnp.max(sol_hmc.cycle_holonomy_z)),
            "evals": int(plan_hmc.plan_evals + sum(e.n_evals for e in ests_hmc)),
            "wall_s": w_hmc,
            "n_tier_c": n_c_hmc,
            "max_bi_z": max_bi_hmc,
        })

        # 4. Independent Warp-III Bridge
        iw3 = run_independent_warp3_bridge(specs, pilots, execs, rng_seed=6000 + rep)
        lz = iw3["log_z_hat"]
        pw = pairwise_diffs(lz)
        results["indep_warp3"].append({
            "rep": rep, "rmse": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
            "max_err": float(np.max(np.abs(pw - ref_pw))),
            "tvd": tvd(posterior_probs(lz), ref_probs),
            "chi2_df": None,
            "max_hol_z": None,
            "evals": iw3["bridge_evals"],
            "wall_s": iw3["wall_s"],
        })

        print(
            f"  20M Rep {rep}: lin={results['fep_linear_tier_c'][-1]['rmse']:.4f}, "
            f"ess_rmh={results['fep_ess_rmh_tier_c'][-1]['rmse']:.4f} (chi2={results['fep_ess_rmh_tier_c'][-1]['chi2_df']:.2f}), "
            f"ess_hmc={results['fep_ess_hmc_tier_c'][-1]['rmse']:.4f} (chi2={results['fep_ess_hmc_tier_c'][-1]['chi2_df']:.2f}), "
            f"warp3={results['indep_warp3'][-1]['rmse']:.4f}",
            flush=True,
        )

    summaries: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for key_m, label_m in method_meta:
        rows_m = results[key_m]
        chi2s = [r["chi2_df"] for r in rows_m if r["chi2_df"] is not None and np.isfinite(r["chi2_df"])]
        hols = [r["max_hol_z"] for r in rows_m if r["max_hol_z"] is not None and np.isfinite(r["max_hol_z"])]
        bis = [r.get("max_bi_z") for r in rows_m if r.get("max_bi_z") is not None and np.isfinite(r.get("max_bi_z"))]
        summaries.append({
            "method_key": key_m,
            "method": label_m,
            "rmse_mean": float(np.mean([r["rmse"] for r in rows_m])),
            "rmse_sd": float(np.std([r["rmse"] for r in rows_m], ddof=1)),
            "max_err_mean": float(np.mean([r["max_err"] for r in rows_m])),
            "max_err_max": float(np.max([r["max_err"] for r in rows_m])),
            "tvd_mean": float(np.mean([r["tvd"] for r in rows_m])),
            "chi2_df_mean": float(np.mean(chi2s)) if chi2s else None,
            "max_hol_z_min": float(np.min(hols)) if hols else None,
            "max_hol_z_max": float(np.max(hols)) if hols else None,
            "max_bi_z_min": float(np.min(bis)) if bis else None,
            "max_bi_z_max": float(np.max(bis)) if bis else None,
            "evals_mean": float(np.mean([r["evals"] for r in rows_m])),
            "wall_s_mean": float(np.mean([r["wall_s"] for r in rows_m])),
        })
        for r in rows_m:
            csv_rows.append({
                "method_key": key_m,
                "method": label_m,
                "rep": r["rep"],
                "rmse": r["rmse"],
                "max_err": r["max_err"],
                "tvd": r["tvd"],
                "chi2_df": r["chi2_df"],
                "max_hol_z": r["max_hol_z"],
                "evals": r["evals"],
                "wall_s": r["wall_s"],
                "n_tier_c": r.get("n_tier_c", 0),
                "max_bi_z": r.get("max_bi_z", float("nan")),
            })

    smap = {s["method_key"]: s for s in summaries}
    payload = {
        "wall_s": float(time.perf_counter() - t_all),
        "dataset": "posteriordb:sblrc-blr-20model-chasm",
        "n_models": n_models,
        "n_pairs": n_pairs,
        "n_reps": n_reps,
        "chasm_nats_gauss_p10": chasm_nats,
        "nuts": {
            "max_rhat": max_rhat,
            "divergences": tot_divs,
            "wall_s_per_rep": nuts_wall / n_reps,
        },
        "summaries": summaries,
        "ratios": {
            "linear_to_ess_hmc_rmse": float(smap["fep_linear_tier_c"]["rmse_mean"] / smap["fep_ess_hmc_tier_c"]["rmse_mean"]),
            "linear_to_ess_rmh_rmse": float(smap["fep_linear_tier_c"]["rmse_mean"] / smap["fep_ess_rmh_tier_c"]["rmse_mean"]),
            "warp3_to_ess_hmc_tvd": float(smap["indep_warp3"]["tvd_mean"] / smap["fep_ess_hmc_tier_c"]["tvd_mean"]),
        },
        "reps_by_method": results,
    }
    write_results_csv(csv_rows, results_dir / "sblrc_20model_chasm.csv")
    (results_dir / "sblrc_20model_chasm.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved sblrc_20model_chasm.json & .csv in {payload['wall_s']:.2f}s", flush=True)


def load_linespots_data() -> dict[str, np.ndarray]:
    csv_path = LOCAL_PY / "data" / "full_evaluation.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y = np.array([float(r["Runtime"]) for r in rows], dtype=np.float64)
    alg = np.array([1.0 if r["Algorithm"] == "Linespots" else 0.0 for r in rows], dtype=np.float64)
    fut500 = np.array([1.0 if float(r["Future"]) == 500 else 0.0 for r in rows], dtype=np.float64)

    def _z(v: np.ndarray) -> np.ndarray:
        return (v - np.mean(v)) / np.std(v)

    return {
        "y": y,
        "ones": np.ones_like(y),
        "alg": alg,
        "fut500": fut500,
        "alg_fut500": alg * fut500,
        "z_loc": _z(np.log(np.array([float(r["LOC"]) for r in rows], dtype=np.float64))),
        "z_com": _z(np.log(np.array([float(r["commits"]) for r in rows], dtype=np.float64))),
        "z_orig": _z(np.log(np.array([float(r["Origin"]) for r in rows], dtype=np.float64))),
        "z_fix": _z(np.log1p(np.array([float(r["FixCount"]) for r in rows], dtype=np.float64))),
    }


def build_linespots_8model_graph() -> tuple[list[ModelSpec], list[dict[str, Any]], dict[str, np.ndarray]]:
    d = load_linespots_data()
    y_np = d["y"]
    y_min = float(np.min(y_np))
    y_j = jnp.asarray(y_np, dtype=jnp.float64)
    log_y_j = jnp.log(y_j)
    sum_log_y = float(np.sum(np.log(y_np)))
    log2 = jnp.log(2.0)
    log3 = jnp.log(3.0)

    cov_specs = [
        ("M1", ["b0", "b_alg", "b_fut500"], np.column_stack([d["ones"], d["alg"], d["fut500"]])),
        ("M2", ["b0", "b_alg", "b_fut500", "b_int"], np.column_stack([d["ones"], d["alg"], d["fut500"], d["alg_fut500"]])),
        ("M3", ["b0", "b_alg", "b_fut500", "b_int", "b_loc", "b_com"], np.column_stack([d["ones"], d["alg"], d["fut500"], d["alg_fut500"], d["z_loc"], d["z_com"]])),
        ("M4", ["b0", "b_alg", "b_fut500", "b_int", "b_loc", "b_com", "b_orig", "b_fix"], np.column_stack([d["ones"], d["alg"], d["fut500"], d["alg_fut500"], d["z_loc"], d["z_com"], d["z_orig"], d["z_fix"]])),
    ]

    specs: list[ModelSpec] = []
    meta: list[dict[str, Any]] = []
    for m_tag, b_names, X_np in cov_specs:
        X_j = jnp.asarray(X_np, dtype=jnp.float64)
        p = X_np.shape[1]
        prior_sds_np = np.array([5.0] + [2.5] * (p - 1), dtype=np.float64)
        prior_sds_j = jnp.asarray(prior_sds_np, dtype=jnp.float64)

        for fam in ["lognormal", "shifted_lognormal"]:
            name = f"{m_tag}_{fam}"
            if fam == "lognormal":
                param_names = tuple(b_names) + ("log_sigma",)

                def _make_ln(X_mat=X_j, p_dim=p, p_sd=prior_sds_j):
                    def log_prob(z: jax.Array) -> jax.Array:
                        beta = z[:p_dim]
                        log_sig = z[p_dim]
                        sig = jnp.exp(log_sig)
                        lp = jnp.sum(_normal_lpdf(beta, 0.0, p_sd))
                        lp = lp + _normal_lpdf(sig, 0.0, 2.5) + log2 + log_sig
                        mu = X_mat @ beta
                        return lp + jnp.sum(_normal_lpdf(log_y_j, mu, sig)) - sum_log_y

                    return log_prob

                specs.append(ModelSpec(name=name, param_names=param_names, log_prob=_make_ln()))
                meta.append({"name": name, "family": fam, "X": X_np, "prior_sds": prior_sds_np, "dim": p + 1, "y_min": y_min})
            else:
                param_names = tuple(b_names) + ("log_sigma", "logit_shift")

                def _make_sln(X_mat=X_j, p_dim=p, p_sd=prior_sds_j, ym=y_min):
                    def log_prob(z: jax.Array) -> jax.Array:
                        beta = z[:p_dim]
                        log_sig = z[p_dim]
                        eta_s = z[p_dim + 1]
                        sig = jnp.exp(log_sig)
                        log_u = jax.nn.log_sigmoid(eta_s)
                        log_1mu = jax.nn.log_sigmoid(-eta_s)
                        shift = ym * jnp.exp(log_u)
                        y_sh = y_j - shift
                        log_y_sh = jnp.log(y_sh)
                        lp = jnp.sum(_normal_lpdf(beta, 0.0, p_sd))
                        lp = lp + _normal_lpdf(sig, 0.0, 2.5) + log2 + log_sig
                        lp = lp + log3 + log_u + 3.0 * log_1mu
                        mu = X_mat @ beta
                        return lp + jnp.sum(_normal_lpdf(log_y_sh, mu, sig) - log_y_sh)

                    return log_prob

                specs.append(ModelSpec(name=name, param_names=param_names, log_prob=_make_sln()))
                meta.append({"name": name, "family": fam, "X": X_np, "prior_sds": prior_sds_np, "dim": p + 2, "y_min": y_min})

    return specs, meta, d


def compute_linespots_reference_log_evidences(
    meta: list[dict[str, Any]], y_np: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact reference log evidences via analytic beta marginalization + 1D/2D quadrature."""
    n_obs = len(y_np)
    ref_lz = np.zeros(len(meta), dtype=np.float64)
    ref_se = np.zeros(len(meta), dtype=np.float64)

    for idx, info in enumerate(meta):
        Xw = info["X"] * info["prior_sds"][None, :]
        U, s_vals, _ = np.linalg.svd(Xw, full_matrices=False)
        s2 = s_vals**2
        d_x = len(s_vals)

        def _marg_ll_given_ly(ly_vec: np.ndarray, sig: float) -> float:
            sig2 = sig * sig
            uty = U.T @ ly_vec
            y_perp_sq = float(np.sum(ly_vec**2) - np.sum(uty**2))
            eig_y = sig2 + s2
            logdet = float(np.sum(np.log(eig_y)) + (n_obs - d_x) * np.log(sig2))
            quad = float(np.sum((uty**2) / eig_y) + y_perp_sq / sig2)
            return -0.5 * (n_obs * np.log(2.0 * np.pi) + logdet + quad) - float(np.sum(ly_vec))

        if info["family"] == "lognormal":
            ly = np.log(y_np)

            def _log_int_1d(log_sig: float) -> float:
                sig = float(np.exp(log_sig))
                lp_sig = -0.5 * np.log(2.0 * np.pi * 6.25) - 0.5 * (sig * sig / 6.25) + np.log(2.0) + log_sig
                return _marg_ll_given_ly(ly, sig) + lp_sig

            opt = optimize.minimize_scalar(lambda ls: -_log_int_1d(ls), bounds=(-4.0, 4.0), method="bounded")
            peak = float(_log_int_1d(float(opt.x)))
            val, err = integrate.quad(lambda ls: np.exp(_log_int_1d(ls) - peak), -10.0, 10.0, epsabs=1e-11, epsrel=1e-11)
            ref_lz[idx] = float(peak + np.log(val))
            ref_se[idx] = float(err / max(val, 1e-300))
        else:
            ym = info["y_min"]

            def _log_int_2d(log_sig: float, eta_s: float) -> float:
                sig = float(np.exp(log_sig))
                log_u = -float(np.logaddexp(0.0, -eta_s))
                log_1mu = -float(np.logaddexp(0.0, eta_s))
                y_sh = y_np - ym * float(np.exp(log_u))
                if np.any(y_sh <= 0.0):
                    return -1e300
                ly_sh = np.log(y_sh)
                lp_sig = -0.5 * np.log(2.0 * np.pi * 6.25) - 0.5 * (sig * sig / 6.25) + np.log(2.0) + log_sig
                lp_eta = np.log(3.0) + log_u + 3.0 * log_1mu
                return _marg_ll_given_ly(ly_sh, sig) + lp_sig + lp_eta

            opt = optimize.minimize(lambda v: -_log_int_2d(v[0], v[1]), np.array([0.0, -1.0]), method="Nelder-Mead")
            ls0, et0 = float(opt.x[0]), float(opt.x[1])
            peak = float(_log_int_2d(ls0, et0))
            val, err = integrate.dblquad(
                lambda et, ls: np.exp(_log_int_2d(ls, et) - peak),
                ls0 - 1.5, ls0 + 1.5,
                lambda _: max(et0 - 14.0, -25.0),
                lambda _: min(et0 + 10.0, 12.0),
                epsabs=1e-8, epsrel=1e-8,
            )
            ref_lz[idx] = float(peak + np.log(val))
            ref_se[idx] = float(err / max(val, 1e-300))

    return ref_lz, ref_se


def run_linespots_8model_benchmark(results_dir: Path) -> None:
    """Real-world Linespots Runtime 8-Model Graph (M1-M4 x lognormal/shifted_lognormal)."""
    t_all = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)
    specs, meta, d = build_linespots_8model_graph()
    n_models = len(specs)
    n_pairs = n_models * (n_models - 1) // 2
    n_reps = 3
    print(f"\nLinespots Runtime 8-Model Graph: M={n_models}, pairs={n_pairs}, reps={n_reps}", flush=True)

    ref_lz, ref_se = compute_linespots_reference_log_evidences(meta, d["y"])
    ref_pw = pairwise_diffs(ref_lz)
    ref_probs = posterior_probs(ref_lz)
    print(f"Linespots exact references computed (max SE={np.max(ref_se):.2e})", flush=True)

    n_chains_per_rep = 4
    total_chains = n_reps * n_chains_per_rep
    n_warmup = 400
    n_samples = 256
    nuts_key = jax.random.PRNGKey(202699)
    nuts_chains: list[np.ndarray] = []
    nuts_wall = 0.0
    max_rhat = 0.0
    tot_divs = 0
    for sp in specs:
        nuts_key, km = jax.random.split(nuts_key)
        res = run_blackjax_nuts_detailed(
            sp.log_prob, sp.dim, km, n_warmup=n_warmup, n_samples=n_samples, n_chains=total_chains, init_scale=0.3
        )
        nuts_chains.append(res["chains"])
        nuts_wall += res["wall_s"]
        max_rhat = max(max_rhat, res["max_rhat"])
        tot_divs += res["divergences"]
    print(
        f"NUTS (8 models x 12 chains): max_rhat={max_rhat:.4f}, divs={tot_divs}, "
        f"wall/rep={nuts_wall / n_reps:.2f}s",
        flush=True,
    )

    chain_ids_2 = np.concatenate([np.zeros(n_samples, dtype=int), np.ones(n_samples, dtype=int)])
    chain_ids_list = [chain_ids_2 for _ in specs]

    method_meta = [
        ("fep_std", "FEP Graph (Std. BAR + Linear Tier C)"),
        ("fep_w3_adapt", "FEP Graph (Warp-III Adapt. + Linear Tier C)"),
        ("fep_w3_ess_c", "FEP Graph (Warp-III Adapt. + ESS-Adaptive Tier C)"),
        ("indep_warp3", "Indep. Warp-III Bridge"),
        ("blackjax_smc", "BlackJAX Adaptive SMC"),
    ]
    results: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in method_meta}

    for rep in range(n_reps):
        c0 = rep * n_chains_per_rep
        pilots = [
            jnp.asarray(ch[c0 : c0 + 2].reshape(-1, sp.dim), dtype=jnp.float64)
            for ch, sp in zip(nuts_chains, specs)
        ]
        execs = [
            jnp.asarray(ch[c0 + 2 : c0 + 4].reshape(-1, sp.dim), dtype=jnp.float64)
            for ch, sp in zip(nuts_chains, specs)
        ]

        # A. FEP Std
        t0 = time.perf_counter()
        plan_std = plan_and_refine_fep_graph(
            specs, pilots, jax.random.PRNGKey(100 + rep),
            extra_chords_ratio=0.85, use_full_covariance=True, use_bidirectional_tier_c=True,
            pilot_chain_ids=chain_ids_list, tier_b_mode="standard", tier_c_mode="linear",
        )
        sol_std, ests_std = execute_frozen_fep_graph(
            specs, execs, plan_std, jax.random.PRNGKey(200 + rep),
            use_full_covariance=True, use_bidirectional_tier_c=True, exec_chain_ids=chain_ids_list,
        )
        w_std = time.perf_counter() - t0
        lz = np.asarray(sol_std.log_z_hat, dtype=np.float64)
        pw = pairwise_diffs(lz)
        results["fep_std"].append({
            "rep": rep, "rmse": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
            "max_err": float(np.max(np.abs(pw - ref_pw))),
            "tvd": tvd(posterior_probs(lz), ref_probs),
            "chi2_df": float(sol_std.global_chi2 / max(sol_std.cycle_df, 1)),
            "evals": int(plan_std.plan_evals + sum(e.n_evals for e in ests_std)),
            "wall_s": w_std,
        })

        # B. FEP Warp-III Adapt (Linear Tier C)
        t0 = time.perf_counter()
        plan_w3 = plan_and_refine_fep_graph(
            specs, pilots, jax.random.PRNGKey(100 + rep),
            extra_chords_ratio=0.85, use_full_covariance=True, use_bidirectional_tier_c=True,
            pilot_chain_ids=chain_ids_list, tier_b_mode="warp3_adaptive", tier_c_mode="linear",
        )
        sol_w3, ests_w3 = execute_frozen_fep_graph(
            specs, execs, plan_w3, jax.random.PRNGKey(200 + rep),
            use_full_covariance=True, use_bidirectional_tier_c=True, exec_chain_ids=chain_ids_list,
        )
        w_w3 = time.perf_counter() - t0
        lz = np.asarray(sol_w3.log_z_hat, dtype=np.float64)
        pw = pairwise_diffs(lz)
        results["fep_w3_adapt"].append({
            "rep": rep, "rmse": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
            "max_err": float(np.max(np.abs(pw - ref_pw))),
            "tvd": tvd(posterior_probs(lz), ref_probs),
            "chi2_df": float(sol_w3.global_chi2 / max(sol_w3.cycle_df, 1)),
            "evals": int(plan_w3.plan_evals + sum(e.n_evals for e in ests_w3)),
            "wall_s": w_w3,
        })

        # C. FEP Warp-III Adapt + ESS-Adaptive Tier C (RMH)
        t0 = time.perf_counter()
        plan_ac = plan_and_refine_fep_graph(
            specs, pilots, jax.random.PRNGKey(100 + rep),
            extra_chords_ratio=0.85, use_full_covariance=True, use_bidirectional_tier_c=True,
            pilot_chain_ids=chain_ids_list, tier_b_mode="warp3_adaptive",
            tier_c_mode="adaptive_rmh", tier_c_target_ess=0.85, tier_c_rejuv=16,
            max_refine_rounds=0,
        )
        sol_ac, ests_ac = execute_frozen_fep_graph(
            specs, execs, plan_ac, jax.random.PRNGKey(200 + rep),
            use_full_covariance=True, use_bidirectional_tier_c=True, exec_chain_ids=chain_ids_list,
        )
        w_ac = time.perf_counter() - t0
        lz = np.asarray(sol_ac.log_z_hat, dtype=np.float64)
        pw = pairwise_diffs(lz)
        results["fep_w3_ess_c"].append({
            "rep": rep, "rmse": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
            "max_err": float(np.max(np.abs(pw - ref_pw))),
            "tvd": tvd(posterior_probs(lz), ref_probs),
            "chi2_df": float(sol_ac.global_chi2 / max(sol_ac.cycle_df, 1)),
            "evals": int(plan_ac.plan_evals + sum(e.n_evals for e in ests_ac)),
            "wall_s": w_ac,
        })

        # D. Independent Warp-III Bridge Sampling
        iw3 = run_independent_warp3_bridge(specs, pilots, execs, rng_seed=600 + rep)
        lz = iw3["log_z_hat"]
        pw = pairwise_diffs(lz)
        results["indep_warp3"].append({
            "rep": rep, "rmse": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
            "max_err": float(np.max(np.abs(pw - ref_pw))),
            "tvd": tvd(posterior_probs(lz), ref_probs),
            "chi2_df": None,
            "evals": iw3["bridge_evals"],
            "wall_s": iw3["wall_s"],
        })

        # E. BlackJAX Adaptive Tempered SMC
        t0 = time.perf_counter()
        smc_lzs = np.zeros(n_models, dtype=np.float64)
        smc_evals = 0
        for m_i, sp in enumerate(specs):
            runner = make_tuned_blackjax_smc_runner(
                sp.log_prob, sp.dim, n_particles=512, n_mcmc_steps=8, prior_scale=3.0, target_ess=0.75
            )
            r_smc = runner(jax.random.PRNGKey(7000 + rep * 100 + m_i))
            smc_lzs[m_i] = r_smc["log_z_hat"]
            smc_evals += r_smc["n_evals"]
        w_smc = time.perf_counter() - t0
        pw = pairwise_diffs(smc_lzs)
        results["blackjax_smc"].append({
            "rep": rep, "rmse": float(np.sqrt(np.mean((pw - ref_pw) ** 2))),
            "max_err": float(np.max(np.abs(pw - ref_pw))),
            "tvd": tvd(posterior_probs(smc_lzs), ref_probs),
            "chi2_df": None,
            "evals": smc_evals,
            "wall_s": w_smc,
        })

        print(
            f"  Linespots Rep {rep}: "
            + ", ".join(f"{k}={results[k][-1]['rmse']:.4f}" for k, _ in method_meta),
            flush=True,
        )

    summaries: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for key_m, label_m in method_meta:
        rows_m = results[key_m]
        chi2s = [r["chi2_df"] for r in rows_m if r["chi2_df"] is not None and np.isfinite(r["chi2_df"])]
        summaries.append({
            "method_key": key_m,
            "method": label_m,
            "rmse_mean": float(np.mean([r["rmse"] for r in rows_m])),
            "rmse_sd": float(np.std([r["rmse"] for r in rows_m], ddof=1)),
            "max_err_mean": float(np.mean([r["max_err"] for r in rows_m])),
            "max_err_max": float(np.max([r["max_err"] for r in rows_m])),
            "tvd_mean": float(np.mean([r["tvd"] for r in rows_m])),
            "chi2_df_mean": float(np.mean(chi2s)) if chi2s else None,
            "evals_mean": float(np.mean([r["evals"] for r in rows_m])),
            "wall_s_mean": float(np.mean([r["wall_s"] for r in rows_m])),
        })
        for r in rows_m:
            csv_rows.append({
                "method_key": key_m,
                "method": label_m,
                "rep": r["rep"],
                "rmse": r["rmse"],
                "max_err": r["max_err"],
                "tvd": r["tvd"],
                "chi2_df": r["chi2_df"],
                "evals": r["evals"],
                "wall_s": r["wall_s"],
            })

    smap = {s["method_key"]: s for s in summaries}
    payload = {
        "wall_s": float(time.perf_counter() - t_all),
        "dataset": "linespots:full_evaluation.csv",
        "n_obs": int(len(d["y"])),
        "n_models": n_models,
        "n_pairs": n_pairs,
        "n_reps": n_reps,
        "ref_log_z": {sp.name: float(lz) for sp, lz in zip(specs, ref_lz)},
        "ref_probs": {sp.name: float(pr) for sp, pr in zip(specs, ref_probs)},
        "ref_se_max": float(np.max(ref_se)),
        "nuts": {
            "max_rhat": max_rhat,
            "divergences": tot_divs,
            "wall_s_per_rep": nuts_wall / n_reps,
        },
        "summaries": summaries,
        "ratios": {
            "fep_std_to_ess_c_rmse": float(smap["fep_std"]["rmse_mean"] / smap["fep_w3_ess_c"]["rmse_mean"]),
            "smc_to_ess_c_rmse": float(smap["blackjax_smc"]["rmse_mean"] / smap["fep_w3_ess_c"]["rmse_mean"]),
            "smc_to_ess_c_tvd": float(smap["blackjax_smc"]["tvd_mean"] / smap["fep_w3_ess_c"]["tvd_mean"]),
        },
        "reps_by_method": results,
    }
    write_results_csv(csv_rows, results_dir / "linespots_8model.csv")
    (results_dir / "linespots_8model.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved linespots_8model.json & .csv in {payload['wall_s']:.2f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-data SOTA benchmarks for Paper 6.")
    parser.add_argument(
        "--suite",
        choices=["all", "16model", "20model", "linespots"],
        default="all",
        help="Which benchmark suite to execute (default: all).",
    )
    args = parser.parse_args()
    results_dir = PAPER_ROOT / "results"
    if args.suite in {"all", "16model"}:
        run_sblrc_16model_benchmark(results_dir)
    if args.suite in {"all", "20model"}:
        run_sblrc_20model_chasm_benchmark(results_dir)
    if args.suite in {"all", "linespots"}:
        run_linespots_8model_benchmark(results_dir)


if __name__ == "__main__":
    main()
