"""Tier-2 unconfounded verification benchmark for Paper 10.

Eliminates two major confounds on fast CPU runs:
  (a) Fair preconditioned HJ19 baseline (identical frozen Phase-1 mass matrix & matched
      (k, m)) with overdispersed s_0 = 1.0 initialization (instead of s_0 = 0.20) across
      4 representative targets: 20D Gaussian (k=1e4), 50D Gaussian (k=1e4),
      Eight Schools NC (d=10), and 10D Student-t (nu=5, k=50).
  (b) Fast L-BFGS / Laplace (#04-style) Phase-1 pilot vs. sequential 4-chain NUTS pilot
      on 20D and 50D ill-conditioned Gaussians (k=1e4), measuring elimination of the
      84% sequential Phase-1 bottleneck.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PAPER_ROOT = THIS_DIR.parent.parent
sys.path.insert(0, str(THIS_DIR))

from run_bench import (  # noqa: E402
    _make_posteriordb_target,
    _make_rotated_gaussian,
    _make_student_t_10d,
    _std_rmse,
)
from unbiased_hmc import (  # noqa: E402
    KernelConfig,
    build_pilot_from_samples,
    run_laplace_pilot,
    run_pilot_samples,
    run_unbiased_hmc_batch,
)


def _eval_batch(target, pilot, cfg: KernelConfig, key: jax.Array, n_replicates: int, lag: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = run_unbiased_hmc_batch(
        target.log_prob,
        pilot,
        cfg,
        key,
        n_replicates=n_replicates,
        k=target.k,
        m=target.m,
        lag=lag,
        safety_cap=target.safety_cap,
    )
    res.est_mean.block_until_ready()
    wall_s = time.perf_counter() - t0

    taus = np.asarray(res.tau, dtype=np.float64)
    grads = np.asarray(res.grad_evals, dtype=np.float64)
    met = np.asarray(res.met, dtype=bool)
    est_m = np.asarray(res.est_mean, dtype=np.float64)
    mean_est = np.mean(est_m, axis=0)
    std_rmse = float(_std_rmse(mean_est, target.true_mean, target.true_sd))
    rep_var_std = float(np.mean(np.var(est_m / target.true_sd[None, :], axis=0, ddof=1)))
    mean_grads = float(np.mean(grads))
    max_grads = float(np.max(grads))
    return {
        "met_rate": float(np.mean(met)),
        "tau_50": float(np.median(taus)),
        "tau_90": float(np.percentile(taus, 90)),
        "tau_max": float(np.max(taus)),
        "mean_rollout_grads": mean_grads,
        "max_rollout_grads": max_grads,
        "pilot_grads": int(pilot.pilot_grad_evals),
        "amortized_grads_per_rep": float(mean_grads + pilot.pilot_grad_evals / n_replicates),
        "pilot_share_of_total": float(
            pilot.pilot_grad_evals / (pilot.pilot_grad_evals + float(np.sum(grads)))
        ),
        "rep_var_std": rep_var_std,
        "var_cost_product": float(rep_var_std * mean_grads),
        "std_rmse": std_rmse,
        "rollout_wall_s": float(wall_s),
    }


def main() -> None:
    t_global = time.perf_counter()
    n_replicates = 64

    t_g20 = _make_rotated_gaussian("gauss_20d", "20D Gaussian (k=1e4)", 20, 1e4, seed=101)
    t_g50 = _make_rotated_gaussian("gauss_50d", "50D Gaussian (k=1e4)", 50, 1e4, seed=102)
    t_es = _make_posteriordb_target("eight_schools_noncentered", "Eight Schools NC (d=10)")
    t_st = _make_student_t_10d()
    targets = [t_g20, t_g50, t_es, t_st]

    unconfounded_rows: list[dict[str, Any]] = []
    laplace_vs_nuts_rows: list[dict[str, Any]] = []

    print("=== Part A: Fair Preconditioned HJ19 vs CE-HMC at s_0 = 1.0 ===", flush=True)
    for t_idx, tgt in enumerate(targets):
        print(f"\nTarget: {tgt.label} (d={tgt.dim}, k={tgt.k}, m={tgt.m}, L={tgt.lag})", flush=True)
        k_p1, k_p2 = jax.random.split(jax.random.PRNGKey(9100 + t_idx))
        n_warm = max(60, tgt.pilot_steps)
        n_post = max(50, tgt.pilot_steps - tgt.pilot_burn)

        t_p0 = time.perf_counter()
        samples_np, base_grads = run_pilot_samples(
            tgt.log_prob, tgt.dim, k_p1, n_chains=4, n_warm=n_warm, n_post=n_post
        )
        pilot_nuts_s1 = build_pilot_from_samples(
            tgt.log_prob,
            samples_np,
            k_p2,
            base_pilot_grads=base_grads,
            dim=tgt.dim,
            precondition=True,
            init_scale_factor=1.0,
        )
        nuts_pilot_wall_s = time.perf_counter() - t_p0

        for m_idx, (m_name, use_mala, lag_val) in enumerate(
            [
                ("Precond-HJ19 (L=1)", False, 1),
                ("Precond-HJ19 (L-lag)", False, tgt.lag),
                ("CE-HMC (L=1)", True, 1),
                ("CE-HMC (L-lag)", True, tgt.lag),
            ]
        ):
            cfg = KernelConfig(
                hmc_steps=5,
                randomize_steps=True,
                p_hmc=0.50,
                p_big_mala=0.35,
                use_mala_drift=use_mala,
            )
            stats_d = _eval_batch(
                tgt,
                pilot_nuts_s1,
                cfg,
                jax.random.PRNGKey(9500 + 100 * t_idx + m_idx),
                n_replicates=n_replicates,
                lag=lag_val,
            )
            row = {
                "target": tgt.name,
                "label": tgt.label,
                "dim": tgt.dim,
                "init_scale_s0": 1.0,
                "method": m_name,
                "lag": lag_val,
                "k": tgt.k,
                "m": tgt.m,
                "pilot_wall_s": float(nuts_pilot_wall_s),
                **stats_d,
            }
            unconfounded_rows.append(row)
            print(
                f"  {m_name:22s}: met={row['met_rate']*100:5.1f}%, "
                f"tau50={row['tau_50']:5.1f}, tau90={row['tau_90']:5.1f}, "
                f"grads={row['mean_rollout_grads']:6.1f}, "
                f"var_cost={row['var_cost_product']:7.1f}, rmse={row['std_rmse']:.4f}",
                flush=True,
            )

        # Part B: Fast L-BFGS / Laplace (#04-style) pilot vs sequential 4-chain NUTS pilot
        if tgt.name in ("gauss_20d", "gauss_50d"):
            t_l0 = time.perf_counter()
            pilot_lap_s1 = run_laplace_pilot(
                tgt.log_prob,
                tgt.dim,
                jax.random.PRNGKey(9800 + t_idx),
                init_scale_factor=1.0,
            )
            lap_pilot_wall_s = time.perf_counter() - t_l0

            cfg_ce = KernelConfig(
                hmc_steps=5,
                randomize_steps=True,
                p_hmc=0.50,
                p_big_mala=0.35,
                use_mala_drift=True,
            )
            for p_name, pil, p_wall in [
                ("NUTS-4chain-pilot", pilot_nuts_s1, nuts_pilot_wall_s),
                ("LBFGS-Laplace-pilot", pilot_lap_s1, lap_pilot_wall_s),
            ]:
                st_b = _eval_batch(
                    tgt,
                    pil,
                    cfg_ce,
                    jax.random.PRNGKey(9900 + 10 * t_idx + (0 if p_name.startswith("NUTS") else 1)),
                    n_replicates=n_replicates,
                    lag=tgt.lag,
                )
                row_b = {
                    "target": tgt.name,
                    "label": tgt.label,
                    "dim": tgt.dim,
                    "init_scale_s0": 1.0,
                    "pilot_type": p_name,
                    "pilot_wall_s": float(p_wall),
                    **st_b,
                }
                laplace_vs_nuts_rows.append(row_b)
                print(
                    f"  [Pilot {p_name:20s}] pilot_grads={row_b['pilot_grads']:7d} "
                    f"({row_b['pilot_share_of_total']*100:4.1f}% of total), "
                    f"pilot_wall={p_wall:5.2f}s, tau50={row_b['tau_50']:5.1f}, "
                    f"tau90={row_b['tau_90']:5.1f}, var_cost={row_b['var_cost_product']:6.1f}, "
                    f"rmse={row_b['std_rmse']:.4f}",
                    flush=True,
                )

    out = {
        "elapsed_s": round(time.perf_counter() - t_global, 2),
        "n_replicates": n_replicates,
        "init_scale_s0": 1.0,
        "unconfounded_precond_hj19_vs_cehmc": unconfounded_rows,
        "laplace_vs_nuts_pilot": laplace_vs_nuts_rows,
    }
    out_path = PAPER_ROOT / "results" / "tier2_unconfounded_verification.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved to {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
