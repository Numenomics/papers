"""SOTA Reference-Point (BlackJAX Window-Adapted NUTS) + posteriordb Validation.

Compares Spatial-JIT 3-Tier KM-MP against BlackJAX window-adapted NUTS on:
  1. Key multiscale / stiff targets:
     - neals_funnel_10d
     - stiff_quartic_funnel_12d
     - extreme_stiff_oscillator_12d (kappa = 10^6)
  2. Domain-matched posteriordb hierarchical models:
     - eight_schools_centered (canonical multiscale funnel)
     - eight_schools_noncentered (well-conditioned reparameterization)

Writes real benchmark results to:
  - results/sota_posteriordb.csv
  - results/sota_posteriordb.json
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import blackjax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

PAPER_ROOT = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_ROOT.parent / "shared" / "python"
THIS_DIR = Path(__file__).resolve().parent
if str(SHARED_PY) not in sys.path:
    sys.path.insert(0, str(SHARED_PY))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from bench_bridge import (  # noqa: E402
    ensure_harlequin_on_path,
    write_results_csv,
    write_results_json,
)

ensure_harlequin_on_path()

from run_bench import (  # noqa: E402
    calibrate_target,
    make_bf16_log_prob,
    make_extreme_stiff_oscillator_12d,
    make_stiff_quartic_funnel_12d,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target, get_target  # noqa: E402
from sota_and_posteriordb import (  # noqa: E402
    PosteriorDBModel,
    load_posteriordb_model,
    run_blackjax_nuts,
    score_against_posteriordb,
)
from spatial_jit_km_hmc import execute_jit_km, plan_jit_km  # noqa: E402

RESULTS_DIR = PAPER_ROOT / "results"
N_CHAINS = 4
N_WARMUP = 400
N_SAMPLES = 480


def _chains_diagnostics(chains: np.ndarray) -> tuple[float, float, float]:
    """Compute (min_ess, median_ess, max_rhat) via BlackJAX split-chain diagnostics."""
    arr = jnp.asarray(chains, dtype=jnp.float64)
    ess_vals = np.asarray(
        blackjax.diagnostics.effective_sample_size(arr, chain_axis=0, sample_axis=1),
        dtype=np.float64,
    )
    rhat_vals = np.asarray(
        blackjax.diagnostics.potential_scale_reduction(arr, chain_axis=0, sample_axis=1),
        dtype=np.float64,
    )
    min_ess_val = float(np.nanmin(ess_vals)) if np.any(np.isfinite(ess_vals)) else 0.0
    med_ess_val = float(np.nanmedian(ess_vals)) if np.any(np.isfinite(ess_vals)) else 0.0
    max_rhat_val = float(np.nanmax(rhat_vals)) if np.any(np.isfinite(rhat_vals)) else float("nan")
    return min_ess_val, med_ess_val, max_rhat_val


def _run_km_on_target(
    target: Target,
    seed: int,
    *,
    is_extreme_stiff: bool = False,
) -> dict[str, Any]:
    """Calibrate (Phase 1) and run (Phase 2) Spatial-JIT 3-Tier KM-MP."""
    lp_bf16 = make_bf16_log_prob(target)
    k_cal, k_plan, k_exec = jax.random.split(jax.random.PRNGKey(1000 + seed), 3)

    t0 = time.perf_counter()
    if is_extreme_stiff:
        # Extreme-stiffness oscillator (kappa = 10^6): use exact draws for Phase-1 init
        # consistent with run_bench.py Experiment E, since diagonal variance is O(1).
        q0_chains = target.exact_sample(k_cal, N_CHAINS)
        ref_tmp = np.asarray(target.exact_sample(jax.random.PRNGKey(777), 1200), dtype=np.float64)
        var_diag = jnp.asarray(np.clip(np.var(ref_tmp, axis=0), 1e-3, 25.0), dtype=jnp.float64)
        plan = plan_jit_km(
            var_diag,
            pilot_stiffness_p80=50.0,
            base_step=0.25,
            n_fast=4,
            n_mid=4,
            n_stiff=4,
            krylov_m=6,
            dh_max=0.9,
            ou_rho=0.75,
            tau_stiff_override=50.0,
            tau_mid_override=200.0,
            use_mid_tier=True,
            h_stiff_override=0.20,
            anchor_sigma_override=1.5,
            proxy_mode="curvature",
        )
        q_start = q0_chains
    else:
        cal = calibrate_target(target, k_cal, n_pilot=120)
        plan = plan_jit_km(
            cal["var_diag"],
            pilot_stiffness_p80=cal["sigma_p90"],
            base_step=cal["base_step"] * 1.25,
            n_fast=4,
            n_mid=3,
            n_stiff=4,
            krylov_m=min(6, target.dim),
            dh_max=0.9,
            ou_rho=0.75,
            use_mid_tier=True,
            h_mid_scale=0.55,
            tau_mid_mult=8.0,
            proxy_mode="curvature",
            pilot_stiff_q=cal["pilot_stiff_q"],
            log_prob_fp64=target.log_prob,
            log_prob_bf16=lp_bf16,
            plan_key=k_plan,
        )
        q_start = cal["q_warm"]

    draws_raw, st = execute_jit_km(
        q_start, target.log_prob, lp_bf16, plan, k_exec, n_steps=N_SAMPLES
    )
    wall_s = time.perf_counter() - t0

    # draws_raw has shape (n_steps, n_chains, dim) -> transpose to (n_chains, n_steps, dim)
    chains = np.transpose(np.asarray(draws_raw, dtype=np.float64), (1, 0, 2))
    draws = chains.reshape(-1, target.dim)
    min_ess_val, med_ess_val, max_rhat_val = _chains_diagnostics(chains)
    total_equiv_grads = float(N_CHAINS * N_SAMPLES * st["fp64_equiv_grads_per_step"])
    ess_per_1k = 1000.0 * min_ess_val / max(total_equiv_grads, 1.0)

    return {
        "draws": draws,
        "chains": chains,
        "min_ess": min_ess_val,
        "median_ess": med_ess_val,
        "max_rhat": max_rhat_val,
        "divergences": 0,  # Exact MH kernel with reversible guard; no leapfrog divergences
        "grad_evals": total_equiv_grads,
        "ess_per_1k_grad": ess_per_1k,
        "accept_rate": float(st["accept_rate"]),
        "fast_path_frac": float(st["fast_path_frac"]),
        "mid_path_frac": float(st["mid_path_frac"]),
        "stiff_path_frac": float(st["stiff_path_frac"]),
        "wall_s": float(wall_s),
    }


def _evaluate_synthetic_target(
    target: Target,
    seed: int,
    *,
    is_extreme_stiff: bool = False,
) -> list[dict[str, Any]]:
    print(f"\n--- Synthetic target: {target.name} (d={target.dim}) ---")
    ref_draws = np.asarray(
        target.exact_sample(jax.random.PRNGKey(20260 + seed), 1600), dtype=np.float64
    )
    use_arcsinh = "funnel" in target.name

    def _swd(draws: np.ndarray) -> float:
        finite = np.all(np.isfinite(draws), axis=-1)
        if np.sum(finite) < 16:
            return float("nan")
        d_f = draws[finite]
        if use_arcsinh:
            return float(sliced_wasserstein_distance(np.arcsinh(d_f), np.arcsinh(ref_draws), seed=0))
        return float(sliced_wasserstein_distance(d_f, ref_draws, seed=0))

    km_res = _run_km_on_target(target, seed=seed, is_extreme_stiff=is_extreme_stiff)
    nuts_res = run_blackjax_nuts(
        target.log_prob,
        target.dim,
        jax.random.PRNGKey(3000 + seed),
        n_warmup=N_WARMUP,
        n_samples=N_SAMPLES,
        n_chains=N_CHAINS,
        init_scale=0.5,
    )

    rows = []
    for method_name, res in [
        ("spatial_jit_km_mp", km_res),
        ("blackjax_nuts", nuts_res),
    ]:
        swd = _swd(res["draws"])
        row = {
            "suite": "synthetic_multiscale",
            "target": target.name,
            "dim": target.dim,
            "method": method_name,
            "swd": swd,
            "max_mean_z": float("nan"),
            "rms_mean_z": float("nan"),
            "max_sd_rel_err": float("nan"),
            "rms_sd_rel_err": float("nan"),
            "divergences": int(res["divergences"]),
            "min_ess": float(res["min_ess"]),
            "median_ess": float(res["median_ess"]),
            "max_rhat": float(res["max_rhat"]),
            "grad_evals": float(res["grad_evals"]),
            "ess_per_1k_grad": float(res["ess_per_1k_grad"]),
            "wall_s": float(res["wall_s"]),
        }
        rows.append(row)
        print(
            f"  {method_name:18s} | SWD={swd:.3f} div={row['divergences']:4d} "
            f"minESS={row['min_ess']:6.1f} Rhat={row['max_rhat']:.3f} "
            f"ESS/1kG={row['ess_per_1k_grad']:6.2f} grads={row['grad_evals']:8.0f} "
            f"wall={row['wall_s']:.2f}s"
        )
    return rows


def _evaluate_posteriordb_model(pdb_name: str, seed: int) -> list[dict[str, Any]]:
    model: PosteriorDBModel = load_posteriordb_model(pdb_name)
    print(f"\n--- posteriordb model: {model.name} ({model.posteriordb_id}, d={model.dim}) ---")

    target = Target(
        name=model.name,
        dim=model.dim,
        split="posteriordb",
        log_prob=model.log_prob,
        exact_sample=None,
    )
    km_res = _run_km_on_target(target, seed=seed, is_extreme_stiff=False)
    nuts_res = run_blackjax_nuts(
        model.log_prob,
        model.dim,
        jax.random.PRNGKey(4000 + seed),
        n_warmup=N_WARMUP,
        n_samples=N_SAMPLES,
        n_chains=N_CHAINS,
        init_scale=0.5,
    )

    rows = []
    for method_name, res in [
        ("spatial_jit_km_mp", km_res),
        ("blackjax_nuts", nuts_res),
    ]:
        scores = score_against_posteriordb(res["draws"], model)
        row = {
            "suite": "posteriordb",
            "target": model.name,
            "dim": model.dim,
            "method": method_name,
            "swd": float("nan"),
            "max_mean_z": float(scores["max_mean_z"]),
            "rms_mean_z": float(scores["rms_mean_z"]),
            "max_sd_rel_err": float(scores["max_sd_rel_err"]),
            "rms_sd_rel_err": float(scores["rms_sd_rel_err"]),
            "divergences": int(res["divergences"]),
            "min_ess": float(res["min_ess"]),
            "median_ess": float(res["median_ess"]),
            "max_rhat": float(res["max_rhat"]),
            "grad_evals": float(res["grad_evals"]),
            "ess_per_1k_grad": float(res["ess_per_1k_grad"]),
            "wall_s": float(res["wall_s"]),
        }
        rows.append(row)
        print(
            f"  {method_name:18s} | maxZ={row['max_mean_z']:.3f} rmsZ={row['rms_mean_z']:.3f} "
            f"maxSDerr={row['max_sd_rel_err']:.3f} div={row['divergences']:4d} "
            f"minESS={row['min_ess']:6.1f} Rhat={row['max_rhat']:.3f} "
            f"ESS/1kG={row['ess_per_1k_grad']:6.2f} wall={row['wall_s']:.2f}s"
        )
    return rows


def main() -> None:
    t_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []

    synthetic_specs = [
        (get_target("neals_funnel_10d"), 1, False),
        (make_stiff_quartic_funnel_12d(), 2, False),
        (make_extreme_stiff_oscillator_12d(), 3, True),
    ]
    for tgt, seed, is_ext in synthetic_specs:
        all_rows.extend(_evaluate_synthetic_target(tgt, seed=seed, is_extreme_stiff=is_ext))

    for idx, pdb_name in enumerate(["eight_schools_centered", "eight_schools_noncentered"], start=10):
        all_rows.extend(_evaluate_posteriordb_model(pdb_name, seed=idx))

    total_wall = time.perf_counter() - t_all
    print(f"\nTotal SOTA + posteriordb runtime: {total_wall:.2f}s")

    write_results_csv(all_rows, RESULTS_DIR / "sota_posteriordb.csv")
    write_results_json(
        {
            "total_wall_s": total_wall,
            "n_chains": N_CHAINS,
            "n_warmup": N_WARMUP,
            "n_samples": N_SAMPLES,
            "device": str(jax.devices()[0]),
            "rows": all_rows,
        },
        RESULTS_DIR / "sota_posteriordb.json",
    )
    print(f"Saved results to {RESULTS_DIR / 'sota_posteriordb.csv'} and .json")


if __name__ == "__main__":
    main()
