#!/usr/bin/env python3
"""SOTA Reference-Point (BlackJAX Adaptive Tempered SMC) + Domain-Matched
posteriordb (sblrc-blr) Multi-Model Validation for Paper 6.

Constructs a 6-model nested and non-nested non-conjugate regression family
directly from the shipped posteriordb `sblrc-blr` dataset (`apin/data/sblrc.json`),
varying subsets of the 5 predictors X_{:,1..5} and comparing Gaussian against
non-conjugate Student-t_{nu=4} observation likelihoods with a Half-Normal(0, 10)
scale prior (no model in the family is conjugate).

Evaluates:
  1. FEP Cycle-Closure Perturbation Graph (Generalized GLS, full empirical IF cov)
  2. FEP Cycle-Closure Perturbation Graph (Diagonal GLS ablation, same edges)
  3. Independent BlackJAX Adaptive Tempered SMC (covariance-tuned RMH kernel)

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
    run_blackjax_nuts,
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


def build_sblrc_model_family() -> list[ModelSpec]:
    """Build 6 nested & non-nested non-conjugate models on posteriordb sblrc-blr."""
    data = json.loads((APIN_DATA_DIR / "sblrc.json").read_text(encoding="utf-8"))
    X_all = jnp.asarray(data["X"], dtype=jnp.float64)
    y = jnp.asarray(data["y"], dtype=jnp.float64)
    log2 = jnp.log(2.0)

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
                # so sigma is the residual SD under both Gaussian and Student-t_4 models.
                t_scale = sigma * jnp.sqrt(2.0 / 4.0)
                lp = lp + jnp.sum(_student_t_lpdf(y, mu, t_scale, df=4.0))
            return lp

        return ModelSpec(name=name, param_names=param_names, log_prob=log_prob)

    return [
        _make_spec("M1_1234_Gauss", [0, 1, 2, 3], "gauss"),
        _make_spec("M2_1234_StudentT4", [0, 1, 2, 3], "t4"),
        _make_spec("M3_1235_Gauss", [0, 1, 2, 4], "gauss"),
        _make_spec("M4_1235_StudentT4", [0, 1, 2, 4], "t4"),
        _make_spec("M5_123_Gauss", [0, 1, 2], "gauss"),
        _make_spec("M6_123_StudentT4", [0, 1, 2], "t4"),
    ]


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
        while float(state.sampler_state.tempering_param) < 1.0 and n_steps < 80:
            k_cur, k_step = jax.random.split(k_cur)
            state, info = step_jit(k_step, state)
            log_z_acc += float(info.log_likelihood_increment)
            n_steps += 1
        state.sampler_state.particles.block_until_ready()
        wall_s = time.perf_counter() - t0
        # Exact log-density evaluations: weighting (1) + RMH init (1) + RMH steps (n_mcmc_steps)
        n_evals = n_steps * n_particles * (n_mcmc_steps + 2)
        return {
            "log_z_hat": float(log_z_acc),
            "n_steps": n_steps,
            "n_evals": int(n_evals),
            "beta_end": float(state.sampler_state.tempering_param),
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
    specs = build_sblrc_model_family()
    n_models = len(specs)
    n_reps = 3

    print(
        f"Building {n_models}-model non-conjugate family on posteriordb sblrc-blr "
        f"({n_models * (n_models - 1) // 2} pairwise log-BFs, {n_reps} replicates)..."
    )

    # 1. Sample 12 independent BlackJAX NUTS chains per model in one vectorized call
    #    and partition cleanly into 3 independent replicates x (2 pilot, 2 exec chains).
    n_chains_per_rep = 4
    total_chains = n_reps * n_chains_per_rep
    n_warmup = 300
    n_samples = 256

    nuts_key = jax.random.PRNGKey(2026)
    nuts_chains_by_model: list[np.ndarray] = []
    nuts_wall_total = 0.0
    nuts_grad_total = 0
    nuts_max_rhat = 0.0
    nuts_total_divs = 0

    for sp in specs:
        nuts_key, km = jax.random.split(nuts_key)
        res = run_blackjax_nuts(
            sp.log_prob,
            sp.dim,
            km,
            n_warmup=n_warmup,
            n_samples=n_samples,
            n_chains=total_chains,
        )
        nuts_chains_by_model.append(res["chains"])
        nuts_wall_total += res["wall_s"]
        nuts_grad_total += res["grad_evals"]
        nuts_max_rhat = max(nuts_max_rhat, res["max_rhat"])
        nuts_total_divs += res["divergences"]
        print(
            f"  NUTS {sp.name:<18s} (d={sp.dim}): "
            f"rhat={res['max_rhat']:.4f}, divs={res['divergences']}, wall={res['wall_s']:.2f}s"
        )

    nuts_wall_per_rep = nuts_wall_total / n_reps
    nuts_grad_per_rep = int(round(nuts_grad_total / n_reps))

    # 2. Run FEP Cycle-Closure Perturbation Graph (Gen. GLS and paired Diag. GLS) across 3 replicates
    fep_gen_pw: list[np.ndarray] = []
    fep_diag_pw: list[np.ndarray] = []
    fep_gen_rows: list[dict[str, Any]] = []
    fep_diag_rows: list[dict[str, Any]] = []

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
        )
        sol_gen, ests = execute_frozen_fep_graph(
            specs,
            execs,
            plan,
            jax.random.PRNGKey(2000 + rep),
            use_full_covariance=True,
            use_bidirectional_tier_c=True,
        )
        fep_wall_s = time.perf_counter() - t0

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
        total_evals = bridge_evals + nuts_grad_per_rep
        lz_gen = np.asarray(sol_gen.log_z_hat, dtype=np.float64)
        lz_diag = np.asarray(sol_diag.log_z_hat, dtype=np.float64)
        fep_gen_pw.append(pairwise_diffs(lz_gen))
        fep_diag_pw.append(pairwise_diffs(lz_diag))

        fep_gen_rows.append(
            {
                "rep": rep,
                "method": "FEP Graph (Gen. GLS)",
                "method_key": "fep_gen_gls",
                "bridge_evals": bridge_evals,
                "total_evals": total_evals,
                "chi2_per_df": float(sol_gen.global_chi2 / max(sol_gen.cycle_df, 1)),
                "max_holonomy_z": float(jnp.max(sol_gen.cycle_holonomy_z)),
                "max_abs_edge_corr": float(sol_gen.max_abs_edge_corr),
                "n_edges": len(plan.edges),
                "n_cycles": len(plan.cycles),
                "graph_wall_s": float(fep_wall_s),
                "total_wall_s": float(fep_wall_s + nuts_wall_per_rep),
                "log_z_rel": (lz_gen - lz_gen[0]).tolist(),
            }
        )
        fep_diag_rows.append(
            {
                "rep": rep,
                "method": "FEP Graph (Diag. GLS)",
                "method_key": "fep_diag_gls",
                "bridge_evals": bridge_evals,
                "total_evals": total_evals,
                "chi2_per_df": float(sol_diag.global_chi2 / max(sol_diag.cycle_df, 1)),
                "max_holonomy_z": float(jnp.max(sol_diag.cycle_holonomy_z)),
                "max_abs_edge_corr": float(sol_gen.max_abs_edge_corr),
                "n_edges": len(plan.edges),
                "n_cycles": len(plan.cycles),
                "graph_wall_s": float(fep_wall_s + diag_solve_s),
                "total_wall_s": float(fep_wall_s + diag_solve_s + nuts_wall_per_rep),
                "log_z_rel": (lz_diag - lz_diag[0]).tolist(),
            }
        )
        print(
            f"  FEP rep={rep}: edges={len(plan.edges)}, cycles={len(plan.cycles)}, "
            f"chi2/df={fep_gen_rows[-1]['chi2_per_df']:.2f}, "
            f"max_hol={fep_gen_rows[-1]['max_holonomy_z']:.2f}, "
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
    for rep in range(n_reps):
        lz_rep = np.zeros(n_models, dtype=np.float64)
        evals_rep = 0
        wall_rep = 0.0
        steps_rep = []
        for m_idx, runner in enumerate(smc_runners):
            out = runner(jax.random.PRNGKey(5000 + rep * 100 + m_idx))
            lz_rep[m_idx] = out["log_z_hat"]
            evals_rep += out["n_evals"]
            wall_rep += out["wall_s"]
            steps_rep.append(out["n_steps"])
        smc_pw.append(pairwise_diffs(lz_rep))
        smc_rows.append(
            {
                "rep": rep,
                "method": "BlackJAX Adaptive SMC",
                "method_key": "blackjax_adaptive_smc",
                "bridge_evals": 0,
                "total_evals": int(evals_rep),
                "chi2_per_df": float("nan"),
                "max_holonomy_z": float("nan"),
                "max_abs_edge_corr": float("nan"),
                "n_edges": 0,
                "n_cycles": 0,
                "graph_wall_s": float(wall_rep),
                "total_wall_s": float(wall_rep),
                "log_z_rel": (lz_rep - lz_rep[0]).tolist(),
                "mean_smc_steps": float(np.mean(steps_rep)),
            }
        )
        print(
            f"  SMC rep={rep}: evals={evals_rep:,}, mean_steps={np.mean(steps_rep):.1f}, "
            f"wall={wall_rep:.2f}s"
        )

    # 4. Compute pairwise log-BF replicate stability & cross-method agreement
    fep_gen_mat = np.stack(fep_gen_pw, axis=0)   # (R, P)
    fep_diag_mat = np.stack(fep_diag_pw, axis=0)
    smc_mat = np.stack(smc_pw, axis=0)

    smc_mean_pw = np.mean(smc_mat, axis=0)
    fep_gen_mean_pw = np.mean(fep_gen_mat, axis=0)
    fep_diag_mean_pw = np.mean(fep_diag_mat, axis=0)

    def _summarize(name: str, key: str, mat: np.ndarray, rows: list[dict[str, Any]]) -> dict[str, Any]:
        # RMS replicate SD across all M*(M-1)/2 pairs
        rep_sd_per_pair = np.std(mat, axis=0, ddof=1)
        rms_rep_sd = float(np.sqrt(np.mean(rep_sd_per_pair**2)))
        max_rep_sd = float(np.max(rep_sd_per_pair))
        # Agreement with SOTA reference (mean BlackJAX Adaptive SMC pairwise log-BFs)
        mean_pw = np.mean(mat, axis=0)
        rmse_vs_smc = float(np.sqrt(np.mean((mean_pw - smc_mean_pw) ** 2)))
        mae_vs_smc = float(np.mean(np.abs(mean_pw - smc_mean_pw)))
        # Per-replicate RMSE against mean BlackJAX SMC
        rep_rmse_vs_smc = [
            float(np.sqrt(np.mean((mat[r] - smc_mean_pw) ** 2))) for r in range(n_reps)
        ]
        chi2_vals = [r["chi2_per_df"] for r in rows if np.isfinite(r["chi2_per_df"])]
        hol_vals = [r["max_holonomy_z"] for r in rows if np.isfinite(r["max_holonomy_z"])]
        return {
            "method": name,
            "method_key": key,
            "rms_rep_sd": rms_rep_sd,
            "max_rep_sd": max_rep_sd,
            "rmse_vs_smc_mean": rmse_vs_smc,
            "mae_vs_smc_mean": mae_vs_smc,
            "rep_rmse_vs_smc_mean": float(np.mean(rep_rmse_vs_smc)),
            "bridge_evals_mean": float(np.mean([r["bridge_evals"] for r in rows])),
            "total_evals_mean": float(np.mean([r["total_evals"] for r in rows])),
            "chi2_per_df_mean": float(np.mean(chi2_vals)) if chi2_vals else None,
            "max_holonomy_mean": float(np.mean(hol_vals)) if hol_vals else None,
            "graph_wall_s_mean": float(np.mean([r["graph_wall_s"] for r in rows])),
            "total_wall_s_mean": float(np.mean([r["total_wall_s"] for r in rows])),
        }

    summaries = [
        _summarize("FEP Graph (Gen. GLS)", "fep_gen_gls", fep_gen_mat, fep_gen_rows),
        _summarize("FEP Graph (Diag. GLS)", "fep_diag_gls", fep_diag_mat, fep_diag_rows),
        _summarize("BlackJAX Adaptive SMC", "blackjax_adaptive_smc", smc_mat, smc_rows),
    ]

    # Save per-replicate CSV
    csv_path = RESULTS_DIR / "sota_posteriordb.csv"
    fieldnames = [
        "rep",
        "method",
        "method_key",
        "bridge_evals",
        "total_evals",
        "chi2_per_df",
        "max_holonomy_z",
        "max_abs_edge_corr",
        "n_edges",
        "n_cycles",
        "graph_wall_s",
        "total_wall_s",
        "rmse_vs_smc_mean",
        "mae_vs_smc_mean",
    ]
    all_rows = []
    for rows, mat in [
        (fep_gen_rows, fep_gen_mat),
        (fep_diag_rows, fep_diag_mat),
        (smc_rows, smc_mat),
    ]:
        for r, vec in zip(rows, mat):
            row_out = {k: r[k] for k in fieldnames if k in r}
            row_out["rmse_vs_smc_mean"] = float(np.sqrt(np.mean((vec - smc_mean_pw) ** 2)))
            row_out["mae_vs_smc_mean"] = float(np.mean(np.abs(vec - smc_mean_pw)))
            all_rows.append(row_out)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Save summary JSON
    summary_payload = {
        "dataset": "posteriordb:sblrc-blr",
        "n_obs": 100,
        "n_models": n_models,
        "n_pairs": n_models * (n_models - 1) // 2,
        "n_replicates": n_reps,
        "model_names": [sp.name for sp in specs],
        "model_dims": [sp.dim for sp in specs],
        "nuts_diagnostics": {
            "max_rhat": float(nuts_max_rhat),
            "total_divergences": int(nuts_total_divs),
            "grad_evals_per_rep": int(nuts_grad_per_rep),
            "wall_s_per_rep": float(nuts_wall_per_rep),
        },
        "mean_log_z_rel": {
            "fep_gen_gls": np.mean([r["log_z_rel"] for r in fep_gen_rows], axis=0).tolist(),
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
            f"  {s['method']:<24s} | Rep SD (RMS): {s['rms_rep_sd']:.4f} | "
            f"RMSE vs SMC: {s['rmse_vs_smc_mean']:.4f} | "
            f"Evals: {s['total_evals_mean']:,.0f} (bridge {s['bridge_evals_mean']:,.0f}) | "
            f"chi2/df: {chi2_str} | max_hol: {hol_str} | "
            f"Wall: {s['total_wall_s_mean']:.2f}s"
        )
    print(f"Saved {csv_path} and {json_path} in {summary_payload['total_script_wall_s']:.2f}s.")


if __name__ == "__main__":
    main()
