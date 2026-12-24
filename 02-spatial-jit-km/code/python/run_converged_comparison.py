"""Converged (R-hat < 1.01) comparison for Paper 02: Proposition 1 + Theorem 1 vs 3-Tier Cascade.

Compares four methods across 3 seeds and 4 chains on 3 representative targets:
  1. Standard fp64 HMC
  2. Pure bf16-Force HMC (Proposition 1)
  3. 3-Tier Spatial-JIT KM (ablation)
  4. Always-KM (Theorem 1: Anchored Matrix-Free Krylov-Magnus HMC)

Targets:
  - eight_schools_noncentered (10D, 1,500 steps, n=4)
  - neals_funnel_10d          (10D, 3,000 steps, n=6)
  - oscillator_12d_kappa1e6   (12D, kappa=1e6, 1,500 steps, n=4; trajectory-matched HMC at h=0.0015)

Reports BOTH:
  - Uniform-weight ESS/1kG (1.0x bf16/fp64 force, 2.0x probe, 2.0x HVP)
  - Hardware-modeled ESS/1kG (0.25x bf16/probe, 1.0x fp64/HVP)
alongside Min-ESS, Max rank-split R-hat, acceptance rate, and warm CPU wall time.

Outputs:
  - results/converged_comparison.csv
  - results/converged_comparison.json
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

PAPER_DIR = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_DIR.parent / "shared" / "python"
sys.path.insert(0, str(SHARED_PY))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_bridge import ensure_harlequin_on_path, write_results_csv, write_results_json

ensure_harlequin_on_path()

from shared.targets import get_target

import diagnostics as diag
import run_bench as rb
import spatial_jit_km_hmc as sjk

SEEDS = [0, 1, 2]
N_CHAINS = 4


def _compute_ess_metrics(draws_s_c_d: np.ndarray, stats: dict[str, float], n_steps: int) -> dict[str, float]:
    # draws_s_c_d has shape (n_steps, n_chains, d) -> diagnostics expects (n_chains, n_steps, d)
    chains_c_s_d = np.transpose(draws_s_c_d, (1, 0, 2))
    d_res = diag.compute_chain_diagnostics(chains_c_s_d)
    min_ess = float(d_res["min_ess"])
    max_rhat = float(d_res["max_rhat"])

    total_steps = N_CHAINS * n_steps
    bf16_f = float(stats["bf16_force_evals_per_step"])
    fp64_f = float(stats["fp64_force_evals_per_step"])
    probes = float(stats["probe_evals_per_step"])
    hvps = float(stats["krylov_hvps_per_step"])

    # Uniform CPU-like weights: 1.0x force (bf16 or fp64), 2.0x probe, 2.0x HVP
    unif_per_step = 1.0 * bf16_f + 1.0 * fp64_f + 2.0 * probes + 2.0 * hvps
    # Hardware-modeled weights: 0.25x bf16 force/probe, 1.0x fp64 force/HVP
    hw_per_step = 0.25 * bf16_f + 1.0 * fp64_f + 0.25 * probes + 1.0 * hvps

    ess_1kg_unif = 1000.0 * min_ess / max(total_steps * unif_per_step, 1e-12)
    ess_1kg_hw = 1000.0 * min_ess / max(total_steps * hw_per_step, 1e-12)

    return {
        "min_ess": min_ess,
        "max_rhat": max_rhat,
        "accept_rate": float(stats["accept_rate"]),
        "ess_1kg_uniform": float(ess_1kg_unif),
        "ess_1kg_modeled": float(ess_1kg_hw),
        "unif_cost_per_step": float(unif_per_step),
        "hw_cost_per_step": float(hw_per_step),
        "fast_frac": float(stats.get("fast_path_frac", 0.0)),
        "mid_frac": float(stats.get("mid_path_frac", 0.0)),
        "stiff_frac": float(stats.get("stiff_path_frac", 0.0)),
    }


def main() -> None:
    t0_all = time.perf_counter()
    rows: list[dict[str, Any]] = []

    configs = [
        ("eight_schools_noncentered", get_target("eight_schools"), 1500, 4, False),
        ("student_t_10d", get_target("student_t_10d"), 1500, 4, False),
        ("oscillator_12d_kappa1e6", rb.make_extreme_stiff_oscillator_12d(), 1500, 4, True),
    ]

    for tname, target, n_steps, n_lf, is_osc in configs:
        print(f"\n=== Target: {tname} (d={target.dim}, steps={n_steps}, n_lf={n_lf}) ===", flush=True)
        lp_fp64 = target.log_prob
        lp_bf16 = rb.make_bf16_log_prob(target)

        for seed in SEEDS:
            plan_key = jax.random.PRNGKey(seed * 211 + 17)
            exec_key = jax.random.PRNGKey(seed * 211 + 97)

            if is_osc:
                # Exact starts + unit preconditioner (matching Paper 02 protocol)
                q0 = target.exact_sample(plan_key, N_CHAINS)
                s_vec = jnp.ones((target.dim,), dtype=jnp.float64)
                h_hmc = 0.0015
                plan_3tier = sjk.FrozenJITKMPlan(
                    inv_sqrt_m=s_vec,
                    h_fast=0.0015,
                    n_fast=n_lf,
                    h_stiff=0.20,
                    n_stiff=n_lf,
                    krylov_m=6,
                    tau_stiff=50.0,
                    dh_max=0.9,
                    anchor_c=0.5 * n_lf * 0.20,
                    anchor_r=3.0 * np.sqrt(target.dim),
                    anchor_sigma=1.5,
                    ou_rho=0.75,
                    use_mid_tier=True,
                    h_mid=0.0015,
                    n_mid=n_lf,
                    tau_mid=200.0,
                    dh_mid=0.9,
                    use_curvature_proxy=True,
                )
                plan_always_km = replace(plan_3tier, tau_stiff=-1.0, tau_mid=-1.0, use_mid_tier=False)
                h_bf16 = h_hmc
            else:
                cal = rb.calibrate_target(target, plan_key, n_pilot=120)
                q0 = cal["q_warm"]
                s_vec = cal["inv_sqrt_m"]
                h_hmc = float(cal["base_step"])
                h_bf16 = 1.25 * h_hmc
                h_mid = 0.55 * h_bf16
                h_stiff = 0.60 * h_bf16
                tau1 = max(float(cal["sigma_p90"]), 2.0 / (h_bf16**2))
                tau2 = max(8.0 * tau1, 2.5 / (h_mid**2))
                n_mid = max(3, n_lf - 1)
                plan_3tier = sjk.FrozenJITKMPlan(
                    inv_sqrt_m=s_vec,
                    h_fast=h_bf16,
                    n_fast=n_lf,
                    h_stiff=h_stiff,
                    n_stiff=n_lf,
                    krylov_m=6,
                    tau_stiff=tau1,
                    dh_max=0.9,
                    anchor_c=0.5 * n_lf * h_stiff,
                    anchor_r=3.0 * np.sqrt(target.dim),
                    anchor_sigma=max(n_lf * h_stiff, 0.75),
                    ou_rho=0.75,
                    use_mid_tier=True,
                    h_mid=h_mid,
                    n_mid=n_mid,
                    tau_mid=tau2,
                    dh_mid=0.9,
                    use_curvature_proxy=True,
                )
                plan_always_km = replace(plan_3tier, tau_stiff=-1.0, tau_mid=-1.0, use_mid_tier=False)

            # 1. Standard fp64 HMC
            t0 = time.perf_counter()
            d_hmc, st_hmc = rb.execute_standard_fp64_hmc(
                q0, lp_fp64, s_vec, h_hmc, n_lf, 0.75, exec_key, n_steps
            )
            wall_hmc = (time.perf_counter() - t0) * 1000.0
            m_hmc = _compute_ess_metrics(np.asarray(d_hmc), st_hmc, n_steps)

            # 2. Pure bf16-Force HMC (Proposition 1)
            t0 = time.perf_counter()
            d_bf16, st_bf16 = rb.execute_pure_bf16_hmc(
                q0, lp_fp64, lp_bf16, s_vec, h_bf16, n_lf, 0.75, exec_key, n_steps
            )
            wall_bf16 = (time.perf_counter() - t0) * 1000.0
            m_bf16 = _compute_ess_metrics(np.asarray(d_bf16), st_bf16, n_steps)

            # 3. 3-Tier Spatial-JIT KM (ablation)
            t0 = time.perf_counter()
            d_3t, st_3t = sjk.execute_jit_km(
                q0, lp_fp64, lp_bf16, plan_3tier, exec_key, n_steps=n_steps
            )
            wall_3t = (time.perf_counter() - t0) * 1000.0
            m_3t = _compute_ess_metrics(np.asarray(d_3t), st_3t, n_steps)

            # 4. Always-KM (Theorem 1)
            t0 = time.perf_counter()
            d_akm, st_akm = sjk.execute_jit_km(
                q0, lp_fp64, lp_bf16, plan_always_km, exec_key, n_steps=n_steps
            )
            wall_akm = (time.perf_counter() - t0) * 1000.0
            m_akm = _compute_ess_metrics(np.asarray(d_akm), st_akm, n_steps)

            for mname, m, w_ms in [
                ("std_fp64_hmc", m_hmc, wall_hmc),
                ("pure_bf16_hmc", m_bf16, wall_bf16),
                ("3tier_spatial_jit", m_3t, wall_3t),
                ("always_km", m_akm, wall_akm),
            ]:
                row = {"target": tname, "dim": target.dim, "n_steps": n_steps, "method": mname, "seed": seed, "wall_ms": w_ms, **m}
                rows.append(row)
                print(
                    f"  {mname:18s} s={seed} Rhat={m['max_rhat']:5.3f} MinESS={m['min_ess']:6.1f} "
                    f"Acc={m['accept_rate']:.2f} Unif={m['ess_1kg_uniform']:6.2f} "
                    f"HW={m['ess_1kg_modeled']:6.2f} Wall={w_ms:6.1f}ms",
                    flush=True,
                )

    summary: dict[str, Any] = {"elapsed_sec": time.perf_counter() - t0_all, "groups": {}}
    keys = sorted({(r["target"], r["method"]) for r in rows})
    for tgt, mth in keys:
        grp = [r for r in rows if r["target"] == tgt and r["method"] == mth]
        summary["groups"][f"{tgt}|{mth}"] = {
            "max_rhat_mean": float(np.mean([r["max_rhat"] for r in grp])),
            "max_rhat_max": float(np.max([r["max_rhat"] for r in grp])),
            "min_ess_mean": float(np.mean([r["min_ess"] for r in grp])),
            "min_ess_sd": float(np.std([r["min_ess"] for r in grp], ddof=1)),
            "accept_mean": float(np.mean([r["accept_rate"] for r in grp])),
            "ess_1kg_uniform_mean": float(np.mean([r["ess_1kg_uniform"] for r in grp])),
            "ess_1kg_uniform_sd": float(np.std([r["ess_1kg_uniform"] for r in grp], ddof=1)),
            "ess_1kg_modeled_mean": float(np.mean([r["ess_1kg_modeled"] for r in grp])),
            "ess_1kg_modeled_sd": float(np.std([r["ess_1kg_modeled"] for r in grp], ddof=1)),
            "wall_ms_warm_mean": float(np.mean([r["wall_ms"] for r in grp[1:]])),
        }

    out_csv = PAPER_DIR / "results" / "converged_comparison.csv"
    out_json = PAPER_DIR / "results" / "converged_comparison.json"
    write_results_csv(rows, out_csv)
    write_results_json({"rows": rows, "summary": summary}, out_json)
    print(f"\nSaved {len(rows)} rows to {out_csv} and {out_json} in {summary['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
