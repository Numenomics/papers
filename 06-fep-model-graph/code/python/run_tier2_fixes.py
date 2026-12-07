"""Tier-2 verification experiments for Paper 06:
1. Decaying O(N^{-1/2}) shrinkage + sandwich covariance A Sigma_IF A^T + Andrews AR(1)
   plug-in Bartlett HAC bandwidth calibration (i.i.d. and AR(1) chains, 80 trials).
2. 8-model coupled non-Gaussian hierarchical benchmark sharing a 16D coupled funnel +
   curved nuisance block, comparing FEP Graph against Independent Gaussian Bridge and
   Independent Warp-III Bridge at matched evaluation budgets.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
PAPER_ROOT = THIS_DIR.parent.parent
sys.path.insert(0, str(THIS_DIR))

from model_fep_graph import (  # noqa: E402
    ModelSpec,
    estimate_independent_warp3_single,
    execute_frozen_fep_graph,
    plan_and_refine_fep_graph,
    solve_cycle_closure_laplacian,
    solve_meng_wong_np,
)
from run_bench import (  # noqa: E402
    ROSEN_B,
    ROSEN_PAIR_LOG_NORM,
    ROSEN_SQRT_B,
    SHARED_DIM,
    ExactHybridModel,
    build_16_model_family,
    evaluate_log_evidences,
    sample_exact_posteriors,
)


def run_sandwich_calibration_study(
    base_family: list[ExactHybridModel],
    n_draws: int = 512,
    n_trials: int = 80,
    ar_rho: float = 0.70,
    n_chains: int = 4,
) -> dict[str, Any]:
    """Compare legacy fixed alpha=0.08 working covariance vs decaying O(N^{-1/2})
    shrinkage + sandwich covariance A Sigma_IF A^T + Andrews HAC bandwidth."""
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
        draws_out, cids_out = [], []
        innov_sd = float(np.sqrt(1.0 - ar_rho**2))
        pairs = SHARED_DIM // 2
        for m in sub_family:
            d_b = len(m.beta_mean)
            blocks, cids = [], []
            for c in range(n_chains):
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
        hits, total = 0, 0
        for i in range(n_m):
            for j in range(i + 1, n_m):
                d_hat = lz[j] - lz[i]
                d_true = true_lz[j] - true_lz[i]
                v_ij = max(float(cov[i, i] + cov[j, j] - 2.0 * cov[i, j]), 1e-12)
                if abs(d_hat - d_true) <= 1.959963984540054 * np.sqrt(v_ij):
                    hits += 1
                total += 1
        return hits / total, float(sol.global_chi2 / cycle_df), int(sol.global_chi2 > chi2_crit_05)

    buckets = {
        "iid_legacy_fixed08": {"cov95": [], "q_df": [], "rej05": []},
        "iid_decay_sandwich": {"cov95": [], "q_df": [], "rej05": []},
        "ar1_lag0_sandwich": {"cov95": [], "q_df": [], "rej05": []},
        "ar1_andrews_hac_sandwich": {"cov95": [], "q_df": [], "rej05": []},
    }

    for t in range(n_trials):
        kd, ke1, ke2 = jax.random.split(jax.random.fold_in(k_base, 7000 + t), 3)
        ed_iid = sample_exact_posteriors(sub_family, n_draws, kd)
        sol_iid_new, ests_iid = execute_frozen_fep_graph(models, ed_iid, plan, ke1)
        sol_iid_old = solve_cycle_closure_laplacian(
            n_m,
            plan.edges,
            ests_iid,
            plan.cycles,
            use_full_covariance=True,
            cov_shrinkage=0.08,
            use_sandwich_covariance=False,
        )
        for sol_x, key_b in [
            (sol_iid_old, "iid_legacy_fixed08"),
            (sol_iid_new, "iid_decay_sandwich"),
        ]:
            c95, qdf, r05 = _eval_sol(sol_x)
            buckets[key_b]["cov95"].append(c95)
            buckets[key_b]["q_df"].append(qdf)
            buckets[key_b]["rej05"].append(r05)

        ed_ar, cids_ar = _sample_ar1_chains(88000 + t)
        sol_lag0, ests_ar = execute_frozen_fep_graph(models, ed_ar, plan, ke2, exec_chain_ids=None)
        sol_hac = solve_cycle_closure_laplacian(
            n_m,
            plan.edges,
            ests_ar,
            plan.cycles,
            use_full_covariance=True,
            cov_shrinkage=None,
            chain_ids=cids_ar,
            use_sandwich_covariance=True,
        )
        for sol_x, key_b in [
            (sol_lag0, "ar1_lag0_sandwich"),
            (sol_hac, "ar1_andrews_hac_sandwich"),
        ]:
            c95, qdf, r05 = _eval_sol(sol_x)
            buckets[key_b]["cov95"].append(c95)
            buckets[key_b]["q_df"].append(qdf)
            buckets[key_b]["rej05"].append(r05)

    def _pack(b: dict[str, list[float]]) -> dict[str, float]:
        return {
            "contrast_95_coverage": float(np.mean(b["cov95"])),
            "mean_q_per_df": float(np.mean(b["q_df"])),
            "sd_q_per_df": float(np.std(b["q_df"], ddof=1)),
            "cycle_test_size_alpha05": float(np.mean(b["rej05"])),
        }

    return {
        "n_models": n_m,
        "n_draws": n_draws,
        "cycle_df": cycle_df,
        "n_trials": n_trials,
        "ar_rho": ar_rho,
        "n_chains": n_chains,
        "alpha_n_at_512": float(min(0.08, 1.0 / np.sqrt(n_draws))),
        **{k: _pack(v) for k, v in buckets.items()},
    }


def run_coupled_funnel_hierarchical_benchmark(
    base_family: list[ExactHybridModel],
    n_draws: int = 512,
    n_seeds: int = 12,
) -> dict[str, Any]:
    """8-model hierarchical benchmark sharing a 16D coupled non-Gaussian latent block:
      - 1 hierarchical log-scale parameter v | beta ~ N(0.25 * mean(beta), 0.75^2)
      - 9 funnel latent effects z_k | v ~ N(0, exp(v))  (Neal's funnel geometry)
      - 3 curved Rosenbrock pairs (6D) shifted by 0.25 * mean(beta)
    Total shared non-Gaussian block dimension = 16D, conditionally coupled to each
    model's regression parameters beta (with p(u | beta) integrating to 1 for every beta
    so exact log Z_m = log Z_{reg,m} is known analytically).
    Independent Gaussian and Independent Warp-III bridges must integrate the 16D
    funnel + curved block separately for each model, whereas FEP Graph cancels the
    shared geometry along edges.
    """
    sub_indices = [1, 2, 3, 4, 5, 6, 7, 8]  # 8 hierarchical models
    sub_base = [base_family[idx] for idx in sub_indices]
    true_lz = np.array([m.true_log_z for m in sub_base], dtype=np.float64)

    n_funnel_z = 9
    n_rosen_pairs = 3
    d_shared_u = 1 + n_funnel_z + 2 * n_rosen_pairs  # 16D
    sigma_v = 0.75
    coupling_w = 0.25
    log_norm_v = -0.5 * np.log(2.0 * np.pi * sigma_v**2)
    log_norm_z_const = -0.5 * n_funnel_z * np.log(2.0 * np.pi)

    u_names = tuple(
        ["funnel_v"]
        + [f"funnel_z{k}" for k in range(n_funnel_z)]
        + [f"curve_u{k}" for k in range(2 * n_rosen_pairs)]
    )

    specs: list[ModelSpec] = []
    for m in sub_base:
        beta_names = m.spec.param_names[SHARED_DIM:]
        param_names = u_names + beta_names
        X_j = jnp.asarray(m.X_np, dtype=jnp.float64)
        y_j = jnp.asarray(m.y_np, dtype=jnp.float64)
        pm_j = jnp.asarray(m.beta_prior_mean, dtype=jnp.float64)
        pv_j = jnp.asarray(m.beta_prior_var_np, dtype=jnp.float64)

        def _make_lp(Xm=X_j, ym=y_j, pm=pm_j, pv=pv_j, pc=m.beta_prior_const, is2=m.inv_sig2, lc=m.lik_const):
            def lp(theta: jax.Array) -> jax.Array:
                v = theta[0]
                z = theta[1 : 1 + n_funnel_z]
                r = theta[1 + n_funnel_z : d_shared_u]
                beta = theta[d_shared_u:]
                shift = coupling_w * jnp.mean(beta)
                lp_v = log_norm_v - 0.5 * ((v - shift) / sigma_v) ** 2
                lp_z = log_norm_z_const - 0.5 * n_funnel_z * v - 0.5 * jnp.exp(-v) * jnp.sum(z**2)
                x_even = r[0::2]
                x_odd = r[1::2]
                lp_r = jnp.sum(
                    -0.5 * (x_even - (1.0 + shift)) ** 2
                    - 0.5 * ROSEN_B * (x_odd - x_even**2) ** 2
                    + ROSEN_PAIR_LOG_NORM
                )
                lp_b = pc - 0.5 * jnp.sum(((beta - pm) ** 2) / pv)
                ll = lc - 0.5 * is2 * jnp.sum((ym - Xm @ beta) ** 2)
                return lp_v + lp_z + lp_r + lp_b + ll

            return lp

        def _make_lp_batch(m_ref=m):
            def lp_batch(thetas: jax.Array) -> jax.Array:
                xs = np.asarray(thetas, dtype=np.float64)
                v = xs[:, 0]
                z = xs[:, 1 : 1 + n_funnel_z]
                r = xs[:, 1 + n_funnel_z : d_shared_u]
                beta = xs[:, d_shared_u:]
                shift = coupling_w * np.mean(beta, axis=-1)
                lp_v = log_norm_v - 0.5 * ((v - shift) / sigma_v) ** 2
                lp_z = log_norm_z_const - 0.5 * n_funnel_z * v - 0.5 * np.exp(-v) * np.sum(z**2, axis=-1)
                x_even = r[:, 0::2]
                x_odd = r[:, 1::2]
                lp_r = np.sum(
                    -0.5 * (x_even - (1.0 + shift[:, None])) ** 2
                    - 0.5 * ROSEN_B * (x_odd - x_even**2) ** 2
                    + ROSEN_PAIR_LOG_NORM,
                    axis=-1,
                )
                lp_b = m_ref.beta_prior_const - 0.5 * np.sum(
                    ((beta - m_ref.beta_prior_mean[None, :]) ** 2) / m_ref.beta_prior_var_np[None, :],
                    axis=-1,
                )
                ll = m_ref.lik_const - 0.5 * m_ref.inv_sig2 * np.sum(
                    (m_ref.y_np[None, :] - beta @ m_ref.X_np.T) ** 2, axis=-1
                )
                return jnp.asarray(lp_v + lp_z + lp_r + lp_b + ll, dtype=jnp.float64)

            return lp_batch

        specs.append(
            ModelSpec(
                name=f"FunnelHier_{m.spec.name}",
                param_names=param_names,
                log_prob=_make_lp(),
                log_prob_batch=_make_lp_batch(),
            )
        )

    def _sample_coupled_funnel(n_s: int, key_s: jax.Array) -> list[jax.Array]:
        ks = jax.random.split(key_s, len(sub_base))
        out = []
        for m_ref, k in zip(sub_base, ks):
            kb, kv, kz, kr1, kr2 = jax.random.split(k, 5)
            z_b = jax.random.normal(kb, (n_s, len(m_ref.beta_mean)), dtype=jnp.float64)
            beta = jnp.asarray(m_ref.beta_mean)[None, :] + z_b @ jnp.asarray(m_ref.beta_chol).T
            shift = coupling_w * jnp.mean(beta, axis=-1)
            v = shift + sigma_v * jax.random.normal(kv, (n_s,), dtype=jnp.float64)
            z = jnp.exp(0.5 * v)[:, None] * jax.random.normal(kz, (n_s, n_funnel_z), dtype=jnp.float64)
            x_even = 1.0 + shift[:, None] + jax.random.normal(kr1, (n_s, n_rosen_pairs), dtype=jnp.float64)
            x_odd = x_even**2 + (1.0 / ROSEN_SQRT_B) * jax.random.normal(kr2, (n_s, n_rosen_pairs), dtype=jnp.float64)
            r = jnp.empty((n_s, 2 * n_rosen_pairs), dtype=jnp.float64)
            r = r.at[:, 0::2].set(x_even)
            r = r.at[:, 1::2].set(x_odd)
            out.append(jnp.concatenate([v[:, None], z, r, beta], axis=-1))
        return out

    fep_rmses, br_rmses, w3_rmses = [], [], []
    fep_tvds, br_tvds, w3_tvds = [], [], []
    fep_evals, br_evals, w3_evals = [], [], []
    fep_qdf = []

    for s in range(n_seeds):
        rk = jax.random.PRNGKey(61000 + 53 * s)
        kp, ke, kpl, kex = jax.random.split(rk, 4)
        p_draws = _sample_coupled_funnel(max(256, n_draws // 2), kp)
        e_draws = _sample_coupled_funnel(n_draws, ke)
        plan = plan_and_refine_fep_graph(specs, p_draws, kpl, extra_chords_ratio=0.6)
        sol, ests = execute_frozen_fep_graph(specs, e_draws, plan, kex)
        tot_ev = plan.plan_evals + sum(e.n_evals for e in ests)
        m_fep = evaluate_log_evidences(np.asarray(sol.log_z_hat), true_lz)
        fep_rmses.append(m_fep["pairwise_bf_rmse"])
        fep_tvds.append(m_fep["posterior_tvd"])
        fep_evals.append(tot_ev)
        fep_qdf.append(float(sol.global_chi2 / max(sol.cycle_df, 1)))

        rng_br = np.random.default_rng(71000 + s)
        rng_w3 = np.random.default_rng(81000 + s)
        evals_per_model = max(2 * n_draws, tot_ev // len(specs))
        n_prop = max(n_draws, evals_per_model - n_draws)
        n_prop_w3 = max(n_draws // 2, evals_per_model // 2 - n_draws)

        lz_br = np.zeros(len(specs), dtype=np.float64)
        lz_w3 = np.zeros(len(specs), dtype=np.float64)
        ev_br = 0
        ev_w3 = 0
        for idx_m, (sp, pd, ed) in enumerate(zip(specs, p_draws, e_draws)):
            p_np = np.asarray(pd, dtype=np.float64)
            e_np = np.asarray(ed, dtype=np.float64)
            d = p_np.shape[1]
            mu = np.mean(p_np, axis=0)
            c = p_np - mu[None, :]
            cov = 0.5 * ((c.T @ c) / max(p_np.shape[0] - 1, 1))
            cov = (cov + cov.T) * 1.15 + 1e-4 * np.eye(d)
            L = np.linalg.cholesky(cov)
            Li = np.linalg.inv(L)
            pc = -0.5 * d * np.log(2.0 * np.pi) - float(np.sum(np.log(np.diag(L))))
            ps = mu[None, :] + rng_br.normal(size=(n_prop, d)) @ L.T
            lp_p = np.asarray(sp.log_prob_batch(jnp.asarray(ps)), dtype=np.float64) - (
                pc - 0.5 * np.sum(((ps - mu[None, :]) @ Li.T) ** 2, axis=-1)
            )
            lp_e = np.asarray(sp.log_prob_batch(jnp.asarray(e_np)), dtype=np.float64) - (
                pc - 0.5 * np.sum(((e_np - mu[None, :]) @ Li.T) ** 2, axis=-1)
            )
            r_hat, _, _, _, _, _, _, _, conv = solve_meng_wong_np(lp_p, lp_e, max_iters=200, tol=1e-10)
            assert conv, f"Gaussian bridge failed on {sp.name}"
            lz_br[idx_m] = r_hat
            ev_br += n_prop + e_np.shape[0]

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
            assert res_w3["bar_converged"], f"Warp-III failed on {sp.name}"
            lz_w3[idx_m] = float(res_w3["log_z"])
            ev_w3 += int(res_w3["n_evals"])

        m_br = evaluate_log_evidences(lz_br, true_lz)
        br_rmses.append(m_br["pairwise_bf_rmse"])
        br_tvds.append(m_br["posterior_tvd"])
        br_evals.append(ev_br)

        m_w3 = evaluate_log_evidences(lz_w3, true_lz)
        w3_rmses.append(m_w3["pairwise_bf_rmse"])
        w3_tvds.append(m_w3["posterior_tvd"])
        w3_evals.append(ev_w3)

    return {
        "n_models": len(specs),
        "n_pairs": len(specs) * (len(specs) - 1) // 2,
        "shared_block_dim": d_shared_u,
        "n_funnel_z": n_funnel_z,
        "n_rosen_pairs": n_rosen_pairs,
        "sigma_v": sigma_v,
        "coupling_w": coupling_w,
        "n_draws": n_draws,
        "n_seeds": n_seeds,
        "fep_graph": {
            "rmse_mean": float(np.mean(fep_rmses)),
            "rmse_sd": float(np.std(fep_rmses, ddof=1)),
            "tvd_mean": float(np.mean(fep_tvds)),
            "tvd_sd": float(np.std(fep_tvds, ddof=1)),
            "mean_evals": float(np.mean(fep_evals)),
            "mean_q_per_df": float(np.mean(fep_qdf)),
        },
        "indep_gaussian_bridge": {
            "rmse_mean": float(np.mean(br_rmses)),
            "rmse_sd": float(np.std(br_rmses, ddof=1)),
            "tvd_mean": float(np.mean(br_tvds)),
            "tvd_sd": float(np.std(br_tvds, ddof=1)),
            "mean_evals": float(np.mean(br_evals)),
            "rmse_ratio_vs_fep": float(np.mean(br_rmses) / np.mean(fep_rmses)),
        },
        "indep_warp3_bridge": {
            "rmse_mean": float(np.mean(w3_rmses)),
            "rmse_sd": float(np.std(w3_rmses, ddof=1)),
            "tvd_mean": float(np.mean(w3_tvds)),
            "tvd_sd": float(np.std(w3_tvds, ddof=1)),
            "mean_evals": float(np.mean(w3_evals)),
            "rmse_ratio_vs_fep": float(np.mean(w3_rmses) / np.mean(fep_rmses)),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    family = build_16_model_family(data_seed=2026)

    print("Running sandwich + decaying shrinkage calibration study (80 trials)...", flush=True)
    calib = run_sandwich_calibration_study(family, n_draws=512, n_trials=80, ar_rho=0.70, n_chains=4)
    print(json.dumps(calib, indent=2), flush=True)

    print("\nRunning 8-model 16D coupled funnel+curved hierarchical benchmark (12 seeds)...", flush=True)
    funnel = run_coupled_funnel_hierarchical_benchmark(family, n_draws=512, n_seeds=12)
    print(json.dumps(funnel, indent=2), flush=True)

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sandwich_calibration": calib,
        "coupled_funnel_16d_8model": funnel,
    }
    out_path = PAPER_ROOT / "results" / "tier2_fixes_summary.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved to {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
