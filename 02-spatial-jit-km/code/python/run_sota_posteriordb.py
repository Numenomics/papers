"""SOTA Reference-Point (BlackJAX Window-Adapted NUTS) + posteriordb Validation.

Compares Spatial-JIT 3-Tier KM-MP against BlackJAX window-adapted NUTS (diagonal
mass matrix on all targets, plus dense mass matrix control on the extreme-stiffness
oscillator) using matched cold Gaussian initializations, multiple seeds,
phase-specific timers (warmup vs. sampling), and unified rank-normalized
split-chain diagnostics (Vehtari et al. 2021).

Targets:
  1. Synthetic multiscale / stiff targets:
     - neals_funnel_10d
     - stiff_quartic_funnel_12d
     - extreme_stiff_oscillator_12d (kappa = 10^6)
  2. Domain-matched posteriordb hierarchical models:
     - eight_schools_centered (canonical multiscale funnel)
     - eight_schools_noncentered (well-conditioned reparameterization)

Writes:
  - results/sota_posteriordb.csv
  - results/sota_posteriordb.json
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Callable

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
)

ensure_harlequin_on_path()

from diagnostics import (  # noqa: E402
    compute_chain_diagnostics,
    write_strict_json,
)
from run_bench import (  # noqa: E402
    calibrate_target,
    exact_1d_wall_moments,
    make_bf16_log_prob,
    make_extreme_stiff_oscillator_12d,
    make_high_d_rotated_oscillator_256d,
    make_rotated_stiff_wall_300d,
    make_stiff_quartic_funnel_12d,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target, get_target  # noqa: E402
from sota_and_posteriordb import (  # noqa: E402
    PosteriorDBModel,
    load_posteriordb_model,
    score_against_posteriordb,
)
from spatial_jit_km_hmc import (  # noqa: E402
    DynamicTrajectoryPlan,
    FrozenJITKMPlan,
    execute_dynamic_jit_km,
    execute_jit_km,
    fast_bf16_integrate,
    hamiltonian_fp64,
    make_bf16_grad_u_oracle,
    plan_jit_km,
    warmup_chees_jit_km,
)

RESULTS_DIR = PAPER_ROOT / "results"
N_CHAINS = 4
N_WARMUP = 400
N_SAMPLES = 480
SEEDS = [0, 1, 2]
INIT_SCALE = 0.5


def _run_blackjax_nuts_timed(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    init_pos: jax.Array,
    key: jax.Array,
    *,
    n_warmup: int = N_WARMUP,
    n_samples: int = N_SAMPLES,
    is_mass_matrix_diagonal: bool = True,
) -> dict[str, Any]:
    """Run BlackJAX window-adapted NUTS with separate warmup and sampling timers."""
    k_warm, k_run = jax.random.split(key)
    warmup = blackjax.window_adaptation(
        blackjax.nuts,
        log_prob,
        is_mass_matrix_diagonal=is_mass_matrix_diagonal,
    )

    t_w0 = time.perf_counter()
    warm_keys = jax.random.split(k_warm, init_pos.shape[0])

    def _run_warm(pos0, kw):
        (state, params), _ = warmup.run(kw, pos0, num_steps=n_warmup)
        return state, params

    states, params = jax.vmap(_run_warm)(init_pos, warm_keys)
    jax.block_until_ready(states.position)
    warmup_wall_s = time.perf_counter() - t_w0

    t_c0 = time.perf_counter()
    run_keys = jax.random.split(k_run, init_pos.shape[0])

    def _run_sample(state, param, kr):
        kernel = blackjax.nuts(log_prob, **param).step

        def _step(st, k):
            st_next, info = kernel(k, st)
            return st_next, (st_next.position, info.num_integration_steps, info.is_divergent)

        _, (pos_seq, steps_seq, div_seq) = jax.lax.scan(
            _step, state, jax.random.split(kr, n_samples)
        )
        return pos_seq, steps_seq, div_seq

    compiled_sample = jax.jit(jax.vmap(_run_sample)).lower(states, params, run_keys).compile()
    sample_compile_s = time.perf_counter() - t_c0

    t_s0 = time.perf_counter()
    chains_j, int_steps, divs = compiled_sample(states, params, run_keys)
    chains_j.block_until_ready()
    sample_wall_s = time.perf_counter() - t_s0
    total_wall_s = warmup_wall_s + sample_compile_s + sample_wall_s

    chains = np.asarray(chains_j, dtype=np.float64)
    draws = chains.reshape(-1, dim)
    diag = compute_chain_diagnostics(chains)
    total_grad_evals = int(jnp.sum(int_steps))
    ess_per_1k = 1000.0 * diag["min_ess"] / max(float(total_grad_evals), 1.0)
    return {
        "draws": draws,
        "chains": chains,
        "min_ess": diag["min_ess"],
        "median_ess": diag["median_ess"],
        "min_tail_ess": diag["min_tail_ess"],
        "max_rhat": diag["max_rhat"],
        "n_stuck_chains": diag["n_stuck_chains"],
        "has_failure": diag["has_failure"],
        "divergences": int(jnp.sum(divs)),
        "nonfinite_reject_rate": None,
        "grad_evals": float(total_grad_evals),
        "ess_per_1k_grad": float(ess_per_1k),
        "warmup_wall_s": float(warmup_wall_s),
        "sample_compile_s": float(sample_compile_s),
        "sample_wall_s": float(sample_wall_s),
        "wall_s": float(total_wall_s),
        "ess_per_sec_sample": float(diag["min_ess"] / max(sample_wall_s, 1e-6)),
        "ess_per_sec_total": float(diag["min_ess"] / max(total_wall_s, 1e-6)),
        "adapted_k_max": None,
        "mean_k_seg": None,
    }


def _run_km_chees_multiseg_on_target(
    target: Target,
    init_pos: jax.Array,
    seed: int,
    *,
    is_extreme_stiff: bool = False,
) -> dict[str, Any]:
    """Two-stage ChEES warmup (Phase 1) + Halton-jittered multi-segment Phase 2."""
    lp_bf16 = make_bf16_log_prob(target)
    k_plan, k_exec = jax.random.split(jax.random.PRNGKey(2000 + seed), 2)

    t_w0 = time.perf_counter()
    dyn_plan, q_start, info = warmup_chees_jit_km(
        init_pos,
        target.log_prob,
        lp_bf16,
        k_plan,
        n_stage1=100,
        n_stage2=120,
        target_seg_acc=0.90,
        n_fast_seg=4,
        n_mid_seg=4 if is_extreme_stiff else 3,
        n_stiff_seg=4,
        krylov_m=min(6, target.dim),
        k_cap=8,
        u_min=0.25,
        jitter_mode="halton",
        ou_rho_outer=0.0,
        is_extreme_stiff=is_extreme_stiff,
    )
    jax.block_until_ready(q_start)
    warmup_wall_s = time.perf_counter() - t_w0

    # Dry-compile the fused single-JIT lax.map kernel on all N_CHAINS chains
    t_c0 = time.perf_counter()
    _dry, _ = execute_dynamic_jit_km(
        q_start,
        target.log_prob,
        lp_bf16,
        dyn_plan,
        jax.random.PRNGKey(95000 + seed),
        n_steps=N_SAMPLES,
    )
    _dry.block_until_ready()
    sample_compile_s = time.perf_counter() - t_c0

    t_s0 = time.perf_counter()
    draws_raw, st = execute_dynamic_jit_km(
        q_start, target.log_prob, lp_bf16, dyn_plan, k_exec, n_steps=N_SAMPLES
    )
    draws_raw.block_until_ready()
    sample_wall_s = time.perf_counter() - t_s0
    total_wall_s = warmup_wall_s + sample_compile_s + sample_wall_s

    chains = np.transpose(np.asarray(draws_raw, dtype=np.float64), (1, 0, 2))
    draws = chains.reshape(-1, target.dim)
    diag = compute_chain_diagnostics(chains)
    total_equiv_grads = float(N_CHAINS * N_SAMPLES * st["fp64_equiv_grads_per_step"])
    ess_per_1k = 1000.0 * diag["min_ess"] / max(total_equiv_grads, 1.0)

    return {
        "draws": draws,
        "chains": chains,
        "min_ess": diag["min_ess"],
        "median_ess": diag["median_ess"],
        "min_tail_ess": diag["min_tail_ess"],
        "max_rhat": diag["max_rhat"],
        "n_stuck_chains": diag["n_stuck_chains"],
        "has_failure": diag["has_failure"],
        "divergences": None,
        "nonfinite_reject_rate": float(st["nonfinite_reject_rate"]),
        "grad_evals": total_equiv_grads,
        "ess_per_1k_grad": float(ess_per_1k),
        "accept_rate": float(st["accept_rate"]),
        "fast_path_frac": float(st["fast_path_frac"]),
        "mid_path_frac": float(st["mid_path_frac"]),
        "stiff_path_frac": float(st["stiff_path_frac"]),
        "warmup_wall_s": float(warmup_wall_s),
        "sample_compile_s": float(sample_compile_s),
        "sample_wall_s": float(sample_wall_s),
        "wall_s": float(total_wall_s),
        "ess_per_sec_sample": float(diag["min_ess"] / max(sample_wall_s, 1e-6)),
        "ess_per_sec_total": float(diag["min_ess"] / max(total_wall_s, 1e-6)),
        "adapted_k_max": int(info["k_max"]),
        "mean_k_seg": float(st["mean_k_seg"]),
    }


def _run_km_on_target(
    target: Target,
    init_pos: jax.Array,
    seed: int,
    *,
    is_extreme_stiff: bool = False,
) -> dict[str, Any]:
    """Calibrate (Phase 1) and run (Phase 2) Spatial-JIT 3-Tier KM-MP from matched cold start."""
    lp_bf16 = make_bf16_log_prob(target)
    k_cal, k_plan, k_burn, k_exec = jax.random.split(jax.random.PRNGKey(1000 + seed), 4)

    t_w0 = time.perf_counter()
    if is_extreme_stiff:
        # Matched cold start: no exact draws or exact variances; start from init_pos
        # with unit diagonal scale and run a 120-step Phase-1 KM warmup to burn in
        # and estimate diagonal variances empirically before freezing the Phase-2 plan.
        unit_var = jnp.ones((target.dim,), dtype=jnp.float64)
        warm_plan = plan_jit_km(
            unit_var,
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
        burn_draws, _ = execute_jit_km(
            init_pos, target.log_prob, lp_bf16, warm_plan, k_burn, n_steps=120
        )
        tail_burn = np.asarray(burn_draws[60:], dtype=np.float64).reshape(-1, target.dim)
        var_diag = jnp.asarray(np.clip(np.var(tail_burn, axis=0), 1e-3, 25.0), dtype=jnp.float64)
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
        q_start = burn_draws[-1]
    else:
        cal = calibrate_target(target, k_cal, n_pilot=120, init_pos=init_pos)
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
    warmup_wall_s = time.perf_counter() - t_w0

    # Ensure KM's fused single-JIT lax.map sampling kernel is compiled before timing
    # post-JIT sampling execution (on equal compilation terms with NUTS).
    t_c0 = time.perf_counter()
    _dry, _ = execute_jit_km(
        q_start, target.log_prob, lp_bf16, plan, jax.random.PRNGKey(90000 + seed), n_steps=N_SAMPLES
    )
    _dry.block_until_ready()
    sample_compile_s = time.perf_counter() - t_c0

    t_s0 = time.perf_counter()
    draws_raw, st = execute_jit_km(
        q_start, target.log_prob, lp_bf16, plan, k_exec, n_steps=N_SAMPLES
    )
    draws_raw.block_until_ready()
    sample_wall_s = time.perf_counter() - t_s0
    total_wall_s = warmup_wall_s + sample_compile_s + sample_wall_s

    chains = np.transpose(np.asarray(draws_raw, dtype=np.float64), (1, 0, 2))
    draws = chains.reshape(-1, target.dim)
    diag = compute_chain_diagnostics(chains)
    total_equiv_grads = float(N_CHAINS * N_SAMPLES * st["fp64_equiv_grads_per_step"])
    ess_per_1k = 1000.0 * diag["min_ess"] / max(total_equiv_grads, 1.0)

    return {
        "draws": draws,
        "chains": chains,
        "min_ess": diag["min_ess"],
        "median_ess": diag["median_ess"],
        "min_tail_ess": diag["min_tail_ess"],
        "max_rhat": diag["max_rhat"],
        "n_stuck_chains": diag["n_stuck_chains"],
        "has_failure": diag["has_failure"],
        "divergences": None,  # Unavailable: KM-MP does not instrument NUTS leapfrog divergences
        "nonfinite_reject_rate": float(st["nonfinite_reject_rate"]),
        "grad_evals": total_equiv_grads,
        "ess_per_1k_grad": float(ess_per_1k),
        "accept_rate": float(st["accept_rate"]),
        "fast_path_frac": float(st["fast_path_frac"]),
        "mid_path_frac": float(st["mid_path_frac"]),
        "stiff_path_frac": float(st["stiff_path_frac"]),
        "warmup_wall_s": float(warmup_wall_s),
        "sample_compile_s": float(sample_compile_s),
        "sample_wall_s": float(sample_wall_s),
        "wall_s": float(total_wall_s),
        "ess_per_sec_sample": float(diag["min_ess"] / max(sample_wall_s, 1e-6)),
        "ess_per_sec_total": float(diag["min_ess"] / max(total_wall_s, 1e-6)),
        "adapted_k_max": None,
        "mean_k_seg": None,
    }


def _evaluate_synthetic_target(
    target: Target,
    seed: int,
    *,
    is_extreme_stiff: bool = False,
) -> list[dict[str, Any]]:
    print(f"\n--- Synthetic target: {target.name} (d={target.dim}, seed={seed}) ---")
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

    # Shared cold Gaussian starting positions across all samplers for this seed
    init_pos = jax.random.normal(
        jax.random.PRNGKey(6000 + seed), (N_CHAINS, target.dim), dtype=jnp.float64
    ) * INIT_SCALE

    results_list: list[tuple[str, dict[str, Any]]] = [
        ("spatial_jit_km_mp", _run_km_on_target(target, init_pos, seed=seed, is_extreme_stiff=is_extreme_stiff)),
        (
            "km_chees_multiseg",
            _run_km_chees_multiseg_on_target(target, init_pos, seed=seed, is_extreme_stiff=is_extreme_stiff),
        ),
        (
            "blackjax_nuts",
            _run_blackjax_nuts_timed(
                target.log_prob,
                target.dim,
                init_pos,
                jax.random.PRNGKey(3000 + seed),
                is_mass_matrix_diagonal=True,
            ),
        ),
    ]
    if is_extreme_stiff:
        results_list.append(
            (
                "blackjax_nuts_dense",
                _run_blackjax_nuts_timed(
                    target.log_prob,
                    target.dim,
                    init_pos,
                    jax.random.PRNGKey(3500 + seed),
                    is_mass_matrix_diagonal=False,
                ),
            )
        )

    rows = []
    for method_name, res in results_list:
        swd = _swd(res["draws"])
        div_val = res["divergences"]
        div_str = f"{div_val:4d}" if div_val is not None else "  NA"
        row = {
            "suite": "synthetic_multiscale",
            "target": target.name,
            "dim": target.dim,
            "seed": seed,
            "method": method_name,
            "swd": swd,
            "max_mean_z": None,
            "rms_mean_z": None,
            "max_sd_rel_err": None,
            "rms_sd_rel_err": None,
            "divergences": div_val,
            "nonfinite_reject_rate": res["nonfinite_reject_rate"],
            "min_ess": float(res["min_ess"]),
            "median_ess": float(res["median_ess"]),
            "min_tail_ess": float(res["min_tail_ess"]),
            "max_rhat": float(res["max_rhat"]),
            "n_stuck_chains": int(res["n_stuck_chains"]),
            "has_failure": bool(res["has_failure"]),
            "grad_evals": float(res["grad_evals"]),
            "ess_per_1k_grad": float(res["ess_per_1k_grad"]),
            "warmup_wall_s": float(res["warmup_wall_s"]),
            "sample_compile_s": float(res["sample_compile_s"]),
            "sample_wall_s": float(res["sample_wall_s"]),
            "wall_s": float(res["wall_s"]),
            "ess_per_sec_sample": float(res["ess_per_sec_sample"]),
            "ess_per_sec_total": float(res["ess_per_sec_total"]),
            "adapted_k_max": res.get("adapted_k_max"),
            "mean_k_seg": res.get("mean_k_seg"),
        }
        rows.append(row)
        print(
            f"  {method_name:20s} | SWD={swd:.3f} div={div_str} "
            f"minESS={row['min_ess']:6.1f} Rhat={row['max_rhat']:.3f} "
            f"ESS/1kG={row['ess_per_1k_grad']:6.2f} grads={row['grad_evals']:8.0f} "
            f"warm={row['warmup_wall_s']:.2f}s samp={row['sample_wall_s']:.2f}s"
        )
    return rows


def _evaluate_posteriordb_model(pdb_name: str, seed: int) -> list[dict[str, Any]]:
    model: PosteriorDBModel = load_posteriordb_model(pdb_name)
    print(f"\n--- posteriordb model: {model.name} ({model.posteriordb_id}, d={model.dim}, seed={seed}) ---")

    target = Target(
        name=model.name,
        dim=model.dim,
        split="posteriordb",
        log_prob=model.log_prob,
        exact_sample=None,
    )
    init_pos = jax.random.normal(
        jax.random.PRNGKey(7000 + seed), (N_CHAINS, model.dim), dtype=jnp.float64
    ) * INIT_SCALE

    km_res = _run_km_on_target(target, init_pos, seed=seed, is_extreme_stiff=False)
    chees_res = _run_km_chees_multiseg_on_target(target, init_pos, seed=seed, is_extreme_stiff=False)
    nuts_res = _run_blackjax_nuts_timed(
        model.log_prob,
        model.dim,
        init_pos,
        jax.random.PRNGKey(4000 + seed),
        is_mass_matrix_diagonal=True,
    )

    rows = []
    for method_name, res in [
        ("spatial_jit_km_mp", km_res),
        ("km_chees_multiseg", chees_res),
        ("blackjax_nuts", nuts_res),
    ]:
        scores = score_against_posteriordb(res["draws"], model)
        div_val = res["divergences"]
        div_str = f"{div_val:4d}" if div_val is not None else "  NA"
        row = {
            "suite": "posteriordb",
            "target": model.name,
            "dim": model.dim,
            "seed": seed,
            "method": method_name,
            "swd": None,
            "max_mean_z": float(scores["max_mean_z"]),
            "rms_mean_z": float(scores["rms_mean_z"]),
            "max_sd_rel_err": float(scores["max_sd_rel_err"]),
            "rms_sd_rel_err": float(scores["rms_sd_rel_err"]),
            "divergences": div_val,
            "nonfinite_reject_rate": res["nonfinite_reject_rate"],
            "min_ess": float(res["min_ess"]),
            "median_ess": float(res["median_ess"]),
            "min_tail_ess": float(res["min_tail_ess"]),
            "max_rhat": float(res["max_rhat"]),
            "n_stuck_chains": int(res["n_stuck_chains"]),
            "has_failure": bool(res["has_failure"]),
            "grad_evals": float(res["grad_evals"]),
            "ess_per_1k_grad": float(res["ess_per_1k_grad"]),
            "warmup_wall_s": float(res["warmup_wall_s"]),
            "sample_compile_s": float(res["sample_compile_s"]),
            "sample_wall_s": float(res["sample_wall_s"]),
            "wall_s": float(res["wall_s"]),
            "ess_per_sec_sample": float(res["ess_per_sec_sample"]),
            "ess_per_sec_total": float(res["ess_per_sec_total"]),
            "adapted_k_max": res.get("adapted_k_max"),
            "mean_k_seg": res.get("mean_k_seg"),
        }
        rows.append(row)
        print(
            f"  {method_name:20s} | maxZ={row['max_mean_z']:.3f} rmsZ={row['rms_mean_z']:.3f} "
            f"maxSDerr={row['max_sd_rel_err']:.3f} div={div_str} "
            f"minESS={row['min_ess']:6.1f} Rhat={row['max_rhat']:.3f} "
            f"ESS/1kG={row['ess_per_1k_grad']:6.2f} warm={row['warmup_wall_s']:.2f}s samp={row['sample_wall_s']:.2f}s"
        )
    return rows


# =============================================================================
# High-Dimensional Locally Stiff Scale-Up Benchmark (d = 256, 300)
# =============================================================================


def _lbfgs_relax(
    lp64: Callable[[jax.Array], jax.Array], q_batch: jax.Array, maxiter: int = 40
) -> jax.Array:
    """Fast L-BFGS-B relaxation in Phase-1 warmup to escape extreme-stiffness cold starts."""
    from scipy.optimize import minimize

    val_and_grad = jax.jit(jax.value_and_grad(lambda q: -lp64(q)))

    def _fg(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = val_and_grad(jnp.asarray(x_np, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    qs = []
    q_np = np.asarray(q_batch, dtype=np.float64)
    for i in range(q_np.shape[0]):
        res = minimize(_fg, q_np[i], method="L-BFGS-B", jac=True, options={"maxiter": maxiter})
        qs.append(res.x)
    out = jnp.asarray(np.stack(qs, axis=0), dtype=jnp.float64)
    out.block_until_ready()
    return out


def _gd_relax(lp64: Callable[[jax.Array], jax.Array], q_batch: jax.Array, steps: int = 40) -> jax.Array:
    """Norm-clipped fp64 gradient descent in Phase-1 warmup to escape extreme-energy cold starts."""
    grad_u = jax.jit(jax.grad(lambda q: -lp64(q)))
    qs = []
    for i in range(q_batch.shape[0]):
        q = q_batch[i]
        for _ in range(steps):
            g = grad_u(q)
            gn = jnp.linalg.norm(g)
            step = jnp.where(gn > 10.0, 0.1 * g / gn, 0.05 * g)
            q = q - step
        qs.append(q)
    out = jnp.stack(qs, axis=0)
    out.block_until_ready()
    return out


def _run_pure_bf16_hmc_hd(
    q0: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    log_prob_bf16: Callable[[jax.Array], jax.Array],
    h: float,
    n_leapfrog: int,
    n_steps: int,
    key: jax.Array,
) -> tuple[np.ndarray, dict[str, float]]:
    """Per-chain Pure bf16-Force HMC control for High-D targets."""
    q0 = jnp.asarray(q0, dtype=jnp.float64)
    n_chains, d = q0.shape
    grad_u_bf16 = make_bf16_grad_u_oracle(log_prob_bf16)
    inv_sqrt_m = jnp.ones((d,), dtype=jnp.float64)

    @jax.jit
    def _run_chain(q_init, keys):
        def _step(q_c, k):
            k_p, k_u = jax.random.split(k)
            p_c = jax.random.normal(k_p, (d,), dtype=jnp.float64)
            h0 = hamiltonian_fp64(q_c, p_c, log_prob_fp64, inv_sqrt_m)
            q_p, p_p = fast_bf16_integrate(q_c, p_c, grad_u_bf16, inv_sqrt_m, h, n_leapfrog)
            h1 = hamiltonian_fp64(q_p, p_p, log_prob_fp64, inv_sqrt_m)
            log_acc = jnp.where(jnp.isfinite(h1), jnp.minimum(0.0, h0 - h1), -jnp.inf)
            acc = jnp.log(jax.random.uniform(k_u, (), dtype=jnp.float64)) < log_acc
            q_n = jnp.where(acc, q_p, q_c)
            return q_n, (q_n, acc.astype(jnp.float64))

        _, (qs, accs) = jax.lax.scan(_step, q_init, keys)
        return qs, accs

    c_keys = jax.random.split(key, n_chains)
    t_c0 = time.perf_counter()
    compiled = _run_chain.lower(q0[0], jax.random.split(c_keys[0], n_steps)).compile()
    compile_s = time.perf_counter() - t_c0

    t_s0 = time.perf_counter()
    draws_list, acc_list = [], []
    for ci in range(n_chains):
        qs, accs = compiled(q0[ci], jax.random.split(c_keys[ci], n_steps))
        draws_list.append(qs)
        acc_list.append(accs)
    draws = jnp.stack(draws_list, axis=0)
    draws.block_until_ready()
    sample_s = time.perf_counter() - t_s0
    return np.asarray(draws, dtype=np.float64), {
        "compile_s": float(compile_s),
        "sample_s": float(sample_s),
        "accept_rate": float(jnp.mean(jnp.stack(acc_list))),
    }


def _dense_nuts_hd_worker(
    target_name: str, dim: int, seed: int, n_warmup: int, n_samples: int, q_out
) -> None:
    import jax as _jax

    _jax.config.update("jax_enable_x64", True)
    import jax.numpy as _jnp
    import numpy as _np

    if target_name == "high_d_rotated_oscillator_256d":
        lp64, _, _ = make_high_d_rotated_oscillator_256d(dim=dim)
    else:
        lp64, _, _ = make_rotated_stiff_wall_300d(dim=dim, kappas=(1e6, 3e5, 1e5), wall_r=0.8, beta=100.0)
    rng = _np.random.default_rng(seed)
    q0 = _jnp.asarray(rng.standard_normal((N_CHAINS, dim)) * INIT_SCALE, dtype=_jnp.float64)
    res = _run_blackjax_nuts_timed(
        lp64,
        dim,
        q0,
        _jax.random.PRNGKey(seed),
        n_warmup=n_warmup,
        n_samples=n_samples,
        is_mass_matrix_diagonal=False,
    )
    q_out.put({k: v for k, v in res.items() if k not in ("draws", "chains")})


def _run_dense_nuts_hd_with_timeout(
    target_name: str, dim: int, seed: int, n_warmup: int, n_samples: int, timeout_s: float = 120.0
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    q_out = ctx.Queue()
    p = ctx.Process(
        target=_dense_nuts_hd_worker, args=(target_name, dim, seed, n_warmup, n_samples, q_out)
    )
    t0 = time.perf_counter()
    p.start()
    p.join(timeout=timeout_s)
    elapsed = time.perf_counter() - t0
    if p.is_alive():
        p.terminate()
        p.join()
        return {"timed_out": True, "timeout_s": round(elapsed, 2)}
    if not q_out.empty():
        res = q_out.get()
        res["timed_out"] = False
        return res
    return {"timed_out": True, "timeout_s": round(elapsed, 2)}


def run_high_d_scaleup_benchmark() -> list[dict[str, Any]]:
    """Run 3-seed High-D (d=256, 300) rotated oscillator and locally stiff wall benchmarks."""
    rows: list[dict[str, Any]] = []

    # --- Target 1: high_d_rotated_oscillator_256d ---
    dim1, n_samp1 = 256, 400
    lp64_1, lp16_1, _ = make_high_d_rotated_oscillator_256d(dim=dim1)
    plan1 = plan_jit_km(
        jnp.ones(dim1),
        50.0,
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
    print(f"\n=== High-D Target 1: high_d_rotated_oscillator_256d (d={dim1}, kappa=1e6) ===")
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        q0 = jnp.asarray(rng.standard_normal((N_CHAINS, dim1)) * INIT_SCALE, dtype=jnp.float64)

        # 1a. 3-Tier KM-MP (true-branching per-chain scan)
        t_w0 = time.perf_counter()
        q_rel = _lbfgs_relax(lp64_1, q0, maxiter=40)
        burn, _ = execute_jit_km(
            q_rel, lp64_1, lp16_1, plan1, jax.random.PRNGKey(10 + seed), n_steps=120, use_vmap=False
        )
        q_warm = burn[-1]
        if seed == 0:
            _dry, _ = execute_jit_km(
                q_warm, lp64_1, lp16_1, plan1, jax.random.PRNGKey(998), n_steps=n_samp1, use_vmap=False
            )
            _dry.block_until_ready()
        warm_s = time.perf_counter() - t_w0

        t_s0 = time.perf_counter()
        draws_raw, st_km = execute_jit_km(
            q_warm, lp64_1, lp16_1, plan1, jax.random.PRNGKey(20 + seed), n_steps=n_samp1, use_vmap=False
        )
        samp_s = time.perf_counter() - t_s0
        chains_km = np.transpose(np.asarray(draws_raw, dtype=np.float64), (1, 0, 2))
        diag_km = compute_chain_diagnostics(chains_km)
        tot_s = warm_s + samp_s
        row_km = {
            "target": "high_d_rotated_oscillator_256d",
            "dim": dim1,
            "seed": seed,
            "method": "3tier_km_mp",
            "min_ess": float(diag_km["min_ess"]),
            "median_ess": float(diag_km["median_ess"]),
            "max_rhat": float(diag_km["max_rhat"]),
            "accept_rate": float(st_km["accept_rate"]),
            "t1_pct": float(st_km["fast_path_frac"] * 100.0),
            "t2_pct": float(st_km["mid_path_frac"] * 100.0),
            "t3_pct": float(st_km["stiff_path_frac"] * 100.0),
            "bounce_rate": float(st_km["boundary_bounce_rate"]),
            "divergences": None,
            "stuck_chains": int(diag_km["n_stuck_chains"]),
            "max_u_mean_err": None,
            "timed_out": False,
            "warmup_wall_s": float(warm_s),
            "sample_wall_s": float(samp_s),
            "wall_s": float(tot_s),
            "ess_per_sec_sample": float(diag_km["min_ess"] / max(samp_s, 1e-6)),
            "ess_per_sec_total": float(diag_km["min_ess"] / max(tot_s, 1e-6)),
        }
        rows.append(row_km)
        print(
            f"  [s={seed}] KM-MP(branch): ess={row_km['min_ess']:.1f} rhat={row_km['max_rhat']:.3f} "
            f"T1/2/3={row_km['t1_pct']:.1f}/{row_km['t2_pct']:.1f}/{row_km['t3_pct']:.1f}% "
            f"samp={samp_s:.3f}s ESS/s(s)={row_km['ess_per_sec_sample']:.1f} ESS/s(t)={row_km['ess_per_sec_total']:.1f}"
        )

        # 1b. 3-Tier KM-MP (vmapped lockstep control, seed 0)
        if seed == 0:
            _d, _ = execute_jit_km(
                q_warm, lp64_1, lp16_1, plan1, jax.random.PRNGKey(999), n_steps=40, use_vmap=True
            )
            _d.block_until_ready()
            t_v0 = time.perf_counter()
            draws_v, st_v = execute_jit_km(
                q_warm, lp64_1, lp16_1, plan1, jax.random.PRNGKey(20 + seed), n_steps=n_samp1, use_vmap=True
            )
            samp_v = time.perf_counter() - t_v0
            diag_v = compute_chain_diagnostics(np.transpose(np.asarray(draws_v, dtype=np.float64), (1, 0, 2)))
            row_v = {
                "target": "high_d_rotated_oscillator_256d",
                "dim": dim1,
                "seed": seed,
                "method": "3tier_km_mp_vmap",
                "min_ess": float(diag_v["min_ess"]),
                "median_ess": float(diag_v["median_ess"]),
                "max_rhat": float(diag_v["max_rhat"]),
                "accept_rate": float(st_v["accept_rate"]),
                "t1_pct": float(st_v["fast_path_frac"] * 100.0),
                "t2_pct": float(st_v["mid_path_frac"] * 100.0),
                "t3_pct": float(st_v["stiff_path_frac"] * 100.0),
                "bounce_rate": float(st_v["boundary_bounce_rate"]),
                "divergences": None,
                "stuck_chains": int(diag_v["n_stuck_chains"]),
                "max_u_mean_err": None,
                "timed_out": False,
                "warmup_wall_s": None,
                "sample_wall_s": float(samp_v),
                "wall_s": None,
                "ess_per_sec_sample": float(diag_v["min_ess"] / max(samp_v, 1e-6)),
                "ess_per_sec_total": None,
            }
            rows.append(row_v)
            print(f"  [s={seed}] KM-MP(vmap):   ess={row_v['min_ess']:.1f} samp={samp_v:.3f}s speedup={samp_v/samp_s:.2f}x")

        # 2. Pure bf16 HMC (even from q_warm)
        draws_bf, st_bf = _run_pure_bf16_hmc_hd(
            q_warm, lp64_1, lp16_1, h=0.20, n_leapfrog=4, n_steps=n_samp1, key=jax.random.PRNGKey(30 + seed)
        )
        diag_bf = compute_chain_diagnostics(draws_bf)
        rows.append(
            {
                "target": "high_d_rotated_oscillator_256d",
                "dim": dim1,
                "seed": seed,
                "method": "pure_bf16_hmc",
                "min_ess": float(diag_bf["min_ess"]),
                "median_ess": float(diag_bf["median_ess"]),
                "max_rhat": float(diag_bf["max_rhat"]),
                "accept_rate": float(st_bf["accept_rate"]),
                "t1_pct": 100.0,
                "t2_pct": 0.0,
                "t3_pct": 0.0,
                "bounce_rate": None,
                "divergences": None,
                "stuck_chains": int(diag_bf["n_stuck_chains"]),
                "max_u_mean_err": None,
                "timed_out": False,
                "warmup_wall_s": None,
                "sample_wall_s": float(st_bf["sample_s"]),
                "wall_s": None,
                "ess_per_sec_sample": float(diag_bf["min_ess"] / max(st_bf["sample_s"], 1e-6)),
                "ess_per_sec_total": None,
            }
        )
        print(f"  [s={seed}] Pure bf16:     ess={diag_bf['min_ess']:.1f} rhat={diag_bf['max_rhat']} acc={st_bf['accept_rate']:.3f} stuck={diag_bf['n_stuck_chains']}")

        # 3. BlackJAX Diagonal NUTS
        res_d = _run_blackjax_nuts_timed(
            lp64_1, dim1, q0, jax.random.PRNGKey(seed), n_warmup=300, n_samples=n_samp1, is_mass_matrix_diagonal=True
        )
        rows.append(
            {
                "target": "high_d_rotated_oscillator_256d",
                "dim": dim1,
                "seed": seed,
                "method": "blackjax_diag_nuts",
                "min_ess": float(res_d["min_ess"]),
                "median_ess": float(res_d["median_ess"]),
                "max_rhat": float(res_d["max_rhat"]),
                "accept_rate": None,
                "t1_pct": None,
                "t2_pct": None,
                "t3_pct": None,
                "bounce_rate": None,
                "divergences": int(res_d["divergences"]),
                "stuck_chains": int(res_d["n_stuck_chains"]),
                "max_u_mean_err": None,
                "timed_out": False,
                "warmup_wall_s": float(res_d["warmup_wall_s"]),
                "sample_wall_s": float(res_d["sample_wall_s"]),
                "wall_s": float(res_d["wall_s"]),
                "ess_per_sec_sample": float(res_d["ess_per_sec_sample"]),
                "ess_per_sec_total": float(res_d["ess_per_sec_total"]),
            }
        )
        print(
            f"  [s={seed}] Diag NUTS:     ess={res_d['min_ess']:.1f} rhat={res_d['max_rhat']:.3f} "
            f"divs={res_d['divergences']} samp={res_d['sample_wall_s']:.2f}s ESS/s(s)={res_d['ess_per_sec_sample']:.2f}"
        )

    # 4. BlackJAX Dense NUTS (seed 0, 120s timeout)
    res_dense1 = _run_dense_nuts_hd_with_timeout(
        "high_d_rotated_oscillator_256d", dim1, 0, n_warmup=300, n_samples=n_samp1, timeout_s=120.0
    )
    rows.append(
        {
            "target": "high_d_rotated_oscillator_256d",
            "dim": dim1,
            "seed": 0,
            "method": "blackjax_dense_nuts",
            "min_ess": 0.0 if res_dense1["timed_out"] else float(res_dense1["min_ess"]),
            "median_ess": None if res_dense1["timed_out"] else float(res_dense1["median_ess"]),
            "max_rhat": float("inf") if res_dense1["timed_out"] else float(res_dense1["max_rhat"]),
            "accept_rate": None,
            "t1_pct": None,
            "t2_pct": None,
            "t3_pct": None,
            "bounce_rate": None,
            "divergences": None if res_dense1["timed_out"] else int(res_dense1["divergences"]),
            "stuck_chains": None,
            "max_u_mean_err": None,
            "timed_out": bool(res_dense1["timed_out"]),
            "warmup_wall_s": float(res_dense1["timeout_s"]) if res_dense1["timed_out"] else float(res_dense1["warmup_wall_s"]),
            "sample_wall_s": None if res_dense1["timed_out"] else float(res_dense1["sample_wall_s"]),
            "wall_s": float(res_dense1["timeout_s"]) if res_dense1["timed_out"] else float(res_dense1["wall_s"]),
            "ess_per_sec_sample": 0.0 if res_dense1["timed_out"] else float(res_dense1["ess_per_sec_sample"]),
            "ess_per_sec_total": 0.0 if res_dense1["timed_out"] else float(res_dense1["ess_per_sec_total"]),
        }
    )
    print(f"  [s=0] Dense NUTS:    timed_out={res_dense1['timed_out']}")

    # --- Target 2: rotated_stiff_wall_300d ---
    dim2, n_samp2 = 300, 600
    kappas2 = (1e6, 3e5, 1e5)
    wall_r, beta = 0.8, 100.0
    lp64_2, lp16_2, V2 = make_rotated_stiff_wall_300d(dim=dim2, kappas=kappas2, wall_r=wall_r, beta=beta)
    exact_moms = [exact_1d_wall_moments(k, wall_r, beta) for k in kappas2]
    plan2 = plan_jit_km(
        jnp.ones(dim2),
        20.0,
        base_step=0.22,
        n_fast=4,
        n_mid=4,
        n_stiff=4,
        krylov_m=6,
        dh_max=0.9,
        ou_rho=0.75,
        tau_stiff_override=20.0,
        tau_mid_override=250.0,
        use_mid_tier=True,
        h_mid_scale=0.5,
        h_stiff_override=0.12,
        anchor_sigma_override=1.5,
        proxy_mode="curvature",
    )
    print(f"\n=== High-D Target 2: rotated_stiff_wall_300d (d={dim2}, kappas={kappas2}, R={wall_r}, beta={beta}) ===")
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        q0 = jnp.asarray(rng.standard_normal((N_CHAINS, dim2)) * INIT_SCALE, dtype=jnp.float64)

        # 1a. 3-Tier KM-MP (true-branching per-chain scan)
        t_w0 = time.perf_counter()
        q_rel = _gd_relax(lp64_2, q0, steps=30)
        burn, _ = execute_jit_km(
            q_rel, lp64_2, lp16_2, plan2, jax.random.PRNGKey(100 + seed), n_steps=160, use_vmap=False
        )
        q_warm = burn[-1]
        if seed == 0:
            _dry, _ = execute_jit_km(
                q_warm, lp64_2, lp16_2, plan2, jax.random.PRNGKey(997), n_steps=n_samp2, use_vmap=False
            )
            _dry.block_until_ready()
        warm_s = time.perf_counter() - t_w0

        t_s0 = time.perf_counter()
        draws_raw, st_km = execute_jit_km(
            q_warm, lp64_2, lp16_2, plan2, jax.random.PRNGKey(200 + seed), n_steps=n_samp2, use_vmap=False
        )
        samp_s = time.perf_counter() - t_s0
        chains_km = np.transpose(np.asarray(draws_raw, dtype=np.float64), (1, 0, 2))
        diag_km = compute_chain_diagnostics(chains_km)
        u_km = chains_km @ V2.T
        u_err = max(abs(float(u_km[:, :, j].mean()) - exact_moms[j][0]) for j in range(3))
        tot_s = warm_s + samp_s
        row_km = {
            "target": "rotated_stiff_wall_300d",
            "dim": dim2,
            "seed": seed,
            "method": "3tier_km_mp",
            "min_ess": float(diag_km["min_ess"]),
            "median_ess": float(diag_km["median_ess"]),
            "max_rhat": float(diag_km["max_rhat"]),
            "accept_rate": float(st_km["accept_rate"]),
            "t1_pct": float(st_km["fast_path_frac"] * 100.0),
            "t2_pct": float(st_km["mid_path_frac"] * 100.0),
            "t3_pct": float(st_km["stiff_path_frac"] * 100.0),
            "bounce_rate": float(st_km["boundary_bounce_rate"]),
            "divergences": None,
            "stuck_chains": int(diag_km["n_stuck_chains"]),
            "max_u_mean_err": float(u_err),
            "timed_out": False,
            "warmup_wall_s": float(warm_s),
            "sample_wall_s": float(samp_s),
            "wall_s": float(tot_s),
            "ess_per_sec_sample": float(diag_km["min_ess"] / max(samp_s, 1e-6)),
            "ess_per_sec_total": float(diag_km["min_ess"] / max(tot_s, 1e-6)),
        }
        rows.append(row_km)
        print(
            f"  [s={seed}] KM-MP(branch): ess={row_km['min_ess']:.1f} rhat={row_km['max_rhat']:.3f} "
            f"T1/2/3={row_km['t1_pct']:.1f}/{row_km['t2_pct']:.1f}/{row_km['t3_pct']:.1f}% "
            f"u_err={u_err:.4f} samp={samp_s:.3f}s ESS/s(s)={row_km['ess_per_sec_sample']:.1f} ESS/s(t)={row_km['ess_per_sec_total']:.1f}"
        )

        # 1b. 3-Tier KM-MP (vmapped lockstep control, seed 0)
        if seed == 0:
            _d, _ = execute_jit_km(
                q_warm, lp64_2, lp16_2, plan2, jax.random.PRNGKey(999), n_steps=40, use_vmap=True
            )
            _d.block_until_ready()
            t_v0 = time.perf_counter()
            draws_v, st_v = execute_jit_km(
                q_warm, lp64_2, lp16_2, plan2, jax.random.PRNGKey(200 + seed), n_steps=n_samp2, use_vmap=True
            )
            samp_v = time.perf_counter() - t_v0
            diag_v = compute_chain_diagnostics(np.transpose(np.asarray(draws_v, dtype=np.float64), (1, 0, 2)))
            rows.append(
                {
                    "target": "rotated_stiff_wall_300d",
                    "dim": dim2,
                    "seed": seed,
                    "method": "3tier_km_mp_vmap",
                    "min_ess": float(diag_v["min_ess"]),
                    "median_ess": float(diag_v["median_ess"]),
                    "max_rhat": float(diag_v["max_rhat"]),
                    "accept_rate": float(st_v["accept_rate"]),
                    "t1_pct": float(st_v["fast_path_frac"] * 100.0),
                    "t2_pct": float(st_v["mid_path_frac"] * 100.0),
                    "t3_pct": float(st_v["stiff_path_frac"] * 100.0),
                    "bounce_rate": float(st_v["boundary_bounce_rate"]),
                    "divergences": None,
                    "stuck_chains": int(diag_v["n_stuck_chains"]),
                    "max_u_mean_err": None,
                    "timed_out": False,
                    "warmup_wall_s": None,
                    "sample_wall_s": float(samp_v),
                    "wall_s": None,
                    "ess_per_sec_sample": float(diag_v["min_ess"] / max(samp_v, 1e-6)),
                    "ess_per_sec_total": None,
                }
            )
            print(f"  [s={seed}] KM-MP(vmap):   ess={diag_v['min_ess']:.1f} samp={samp_v:.3f}s speedup={samp_v/samp_s:.2f}x")

        # 2a. Pure bf16 HMC from matched cold start q0
        burn_bf0, _ = _run_pure_bf16_hmc_hd(
            q0, lp64_2, lp16_2, h=0.22, n_leapfrog=4, n_steps=160, key=jax.random.PRNGKey(300 + seed)
        )
        draws_bf0, st_bf0 = _run_pure_bf16_hmc_hd(
            jnp.asarray(burn_bf0[:, -1, :]), lp64_2, lp16_2, h=0.22, n_leapfrog=4, n_steps=n_samp2, key=jax.random.PRNGKey(310 + seed)
        )
        diag_bf0 = compute_chain_diagnostics(draws_bf0)
        u_bf0 = draws_bf0 @ V2.T
        u_err_bf0 = max(abs(float(u_bf0[:, :, j].mean()) - exact_moms[j][0]) for j in range(3))
        rows.append(
            {
                "target": "rotated_stiff_wall_300d",
                "dim": dim2,
                "seed": seed,
                "method": "pure_bf16_hmc",
                "min_ess": float(diag_bf0["min_ess"]),
                "median_ess": float(diag_bf0["median_ess"]),
                "max_rhat": float(diag_bf0["max_rhat"]),
                "accept_rate": float(st_bf0["accept_rate"]),
                "t1_pct": 100.0,
                "t2_pct": 0.0,
                "t3_pct": 0.0,
                "bounce_rate": None,
                "divergences": None,
                "stuck_chains": int(diag_bf0["n_stuck_chains"]),
                "max_u_mean_err": float(u_err_bf0),
                "timed_out": False,
                "warmup_wall_s": None,
                "sample_wall_s": float(st_bf0["sample_s"]),
                "wall_s": None,
                "ess_per_sec_sample": float(diag_bf0["min_ess"] / max(st_bf0["sample_s"], 1e-6)),
                "ess_per_sec_total": None,
            }
        )
        print(f"  [s={seed}] bf16(cold):    ess={diag_bf0['min_ess']:.1f} rhat={diag_bf0['max_rhat']} stuck={diag_bf0['n_stuck_chains']}")

        # 2b. Pure bf16 HMC from fp64-GD-relaxed start (honesty control)
        draws_bfr, st_bfr = _run_pure_bf16_hmc_hd(
            q_rel, lp64_2, lp16_2, h=0.22, n_leapfrog=4, n_steps=n_samp2, key=jax.random.PRNGKey(320 + seed)
        )
        diag_bfr = compute_chain_diagnostics(draws_bfr)
        u_bfr = draws_bfr @ V2.T
        u_err_bfr = max(abs(float(u_bfr[:, :, j].mean()) - exact_moms[j][0]) for j in range(3))
        rows.append(
            {
                "target": "rotated_stiff_wall_300d",
                "dim": dim2,
                "seed": seed,
                "method": "pure_bf16_hmc_gd_relaxed",
                "min_ess": float(diag_bfr["min_ess"]),
                "median_ess": float(diag_bfr["median_ess"]),
                "max_rhat": float(diag_bfr["max_rhat"]),
                "accept_rate": float(st_bfr["accept_rate"]),
                "t1_pct": 100.0,
                "t2_pct": 0.0,
                "t3_pct": 0.0,
                "bounce_rate": None,
                "divergences": None,
                "stuck_chains": int(diag_bfr["n_stuck_chains"]),
                "max_u_mean_err": float(u_err_bfr),
                "timed_out": False,
                "warmup_wall_s": None,
                "sample_wall_s": float(st_bfr["sample_s"]),
                "wall_s": None,
                "ess_per_sec_sample": float(diag_bfr["min_ess"] / max(st_bfr["sample_s"], 1e-6)),
                "ess_per_sec_total": None,
            }
        )
        print(
            f"  [s={seed}] bf16(gd_rel):  ess={diag_bfr['min_ess']:.1f} rhat={diag_bfr['max_rhat']:.3f} "
            f"samp={st_bfr['sample_s']:.3f}s ESS/s(s)={diag_bfr['min_ess']/st_bfr['sample_s']:.1f}"
        )

        # 3. BlackJAX Diagonal NUTS
        res_d = _run_blackjax_nuts_timed(
            lp64_2, dim2, q0, jax.random.PRNGKey(seed), n_warmup=300, n_samples=n_samp2, is_mass_matrix_diagonal=True
        )
        rows.append(
            {
                "target": "rotated_stiff_wall_300d",
                "dim": dim2,
                "seed": seed,
                "method": "blackjax_diag_nuts",
                "min_ess": float(res_d["min_ess"]),
                "median_ess": float(res_d["median_ess"]),
                "max_rhat": float(res_d["max_rhat"]),
                "accept_rate": None,
                "t1_pct": None,
                "t2_pct": None,
                "t3_pct": None,
                "bounce_rate": None,
                "divergences": int(res_d["divergences"]),
                "stuck_chains": int(res_d["n_stuck_chains"]),
                "max_u_mean_err": None,
                "timed_out": False,
                "warmup_wall_s": float(res_d["warmup_wall_s"]),
                "sample_wall_s": float(res_d["sample_wall_s"]),
                "wall_s": float(res_d["wall_s"]),
                "ess_per_sec_sample": float(res_d["ess_per_sec_sample"]),
                "ess_per_sec_total": float(res_d["ess_per_sec_total"]),
            }
        )
        print(
            f"  [s={seed}] Diag NUTS:     ess={res_d['min_ess']:.1f} rhat={res_d['max_rhat']:.3f} "
            f"divs={res_d['divergences']}/{N_CHAINS * n_samp2} samp={res_d['sample_wall_s']:.2f}s ESS/s(s)={res_d['ess_per_sec_sample']:.1f}"
        )

    # 4. BlackJAX Dense NUTS (seed 0, 120s timeout)
    res_dense2 = _run_dense_nuts_hd_with_timeout(
        "rotated_stiff_wall_300d", dim2, 0, n_warmup=300, n_samples=n_samp2, timeout_s=120.0
    )
    rows.append(
        {
            "target": "rotated_stiff_wall_300d",
            "dim": dim2,
            "seed": 0,
            "method": "blackjax_dense_nuts",
            "min_ess": 0.0 if res_dense2["timed_out"] else float(res_dense2["min_ess"]),
            "median_ess": None if res_dense2["timed_out"] else float(res_dense2["median_ess"]),
            "max_rhat": float("inf") if res_dense2["timed_out"] else float(res_dense2["max_rhat"]),
            "accept_rate": None,
            "t1_pct": None,
            "t2_pct": None,
            "t3_pct": None,
            "bounce_rate": None,
            "divergences": None if res_dense2["timed_out"] else int(res_dense2["divergences"]),
            "stuck_chains": None,
            "max_u_mean_err": None,
            "timed_out": bool(res_dense2["timed_out"]),
            "warmup_wall_s": float(res_dense2["timeout_s"]) if res_dense2["timed_out"] else float(res_dense2["warmup_wall_s"]),
            "sample_wall_s": None if res_dense2["timed_out"] else float(res_dense2["sample_wall_s"]),
            "wall_s": float(res_dense2["timeout_s"]) if res_dense2["timed_out"] else float(res_dense2["wall_s"]),
            "ess_per_sec_sample": 0.0 if res_dense2["timed_out"] else float(res_dense2["ess_per_sec_sample"]),
            "ess_per_sec_total": 0.0 if res_dense2["timed_out"] else float(res_dense2["ess_per_sec_total"]),
        }
    )
    print(f"  [s=0] Dense NUTS:    timed_out={res_dense2['timed_out']}")
    return rows


def make_mult_rotated_funnel_128d(
    dim: int = 128,
    kappas: tuple[float, ...] = (1e5, 3e4, 1e4),
    beta: float = 4.0,
    z0: float = 0.5,
    sigma_z: float = 1.0,
    seed: int = 42,
):
    """Gated multiplicative rotated funnel with exact analytical marginals (z ~ N(0, sigma_z^2))."""
    rank = len(kappas)
    rng = np.random.default_rng(seed)
    q_mat, _ = np.linalg.qr(rng.standard_normal((dim - 1, rank)))
    V_np = q_mat.T.copy()
    V64 = jnp.asarray(V_np, dtype=jnp.float64)
    k64 = jnp.asarray(kappas, dtype=jnp.float64)

    def tau_vec_fn(z):
        return k64 * jax.nn.sigmoid(beta * (z - z0))

    def lp64(q: jax.Array) -> jax.Array:
        z, x = q[0], q[1:]
        taus = tau_vec_fn(z)
        u = V64 @ x
        return (
            -0.5 * (z / sigma_z) ** 2
            - 0.5 * jnp.sum(x * x)
            - 0.5 * jnp.sum(taus * (u * u))
            + 0.5 * jnp.sum(jnp.log1p(taus))
        )

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k1, k2 = jax.random.split(key)
        z = sigma_z * jax.random.normal(k1, (n,), dtype=jnp.float64)
        eps = jax.random.normal(k2, (n, dim - 1), dtype=jnp.float64)
        taus = jax.vmap(tau_vec_fn)(z)
        u_eps = eps @ V64.T
        x = (eps - u_eps @ V64) + (u_eps / jnp.sqrt(1.0 + taus)) @ V64
        return jnp.concatenate([z[:, None], x], axis=1)

    return lp64, exact_sample, V_np


def run_mult_rotated_funnel_128d_benchmark() -> list[dict[str, Any]]:
    """Run 128D Multiplicative Rotated Funnel benchmark (smooth-gate & sharp-gate)
    comparing BlackJAX Diagonal NUTS, isotropic 3-Tier KM-MP, HANRA-v2 KM, and HANRA-v2 FG-KM.
    """
    dim = 128
    kappas = (1e5, 3e4, 1e4)
    n_steps = 600
    ism = jnp.ones((dim,), dtype=jnp.float64)
    rows: list[dict[str, Any]] = []

    regimes = [
        ("smooth_gate", 4.0, 0.5, 0.06, 2, 0.50, 0.25),
        ("sharp_gate", 20.0, 0.8, 0.12, 3, 0.50, 0.30),
    ]

    for regime_name, beta, z0, hs, ns, sig_iso, sig_hanra in regimes:
        lp64, exact_sample, _ = make_mult_rotated_funnel_128d(
            dim=dim, kappas=kappas, beta=beta, z0=z0, sigma_z=1.0, seed=42
        )
        q0 = exact_sample(jax.random.PRNGKey(123), N_CHAINS)
        print(f"\n=== 128D Multiplicative Rotated Funnel ({regime_name}, beta={beta}, z0={z0}) ===")

        # 1. BlackJAX Diagonal NUTS
        res_n = _run_blackjax_nuts_timed(
            lp64, dim, q0, jax.random.PRNGKey(0), n_warmup=300, n_samples=n_steps, is_mass_matrix_diagonal=True
        )
        z_n = res_n["chains"][:, :, 0]
        cross_n = [int(np.sum((z_n[c, 1:] > z0) != (z_n[c, :-1] > z0))) for c in range(N_CHAINS)]
        occ_n = [float(np.mean(z_n[c] > z0)) for c in range(N_CHAINS)]
        rows.append(
            {
                "regime": regime_name,
                "dim": dim,
                "beta": beta,
                "z0": z0,
                "method": "blackjax_diag_nuts",
                "sample_wall_s": float(res_n["sample_wall_s"]),
                "min_ess": float(res_n["min_ess"]),
                "ess_per_sec_sample": float(res_n["ess_per_sec_sample"]),
                "max_rhat": float(res_n["max_rhat"]),
                "divergences": int(res_n["divergences"]),
                "accept_rate": None,
                "t1_pct": None,
                "t2_pct": None,
                "t3_pct": None,
                "z_mean": float(np.mean(z_n)),
                "z_sd": float(np.std(z_n)),
                "p_gt_z0": float(np.mean(z_n > z0)),
                "gate_crossings_total": int(sum(cross_n)),
                "gate_crossings_per_chain": ",".join(str(x) for x in cross_n),
                "p_gt_z0_per_chain": ",".join(f"{x:.3f}" for x in occ_n),
            }
        )
        print(
            f"  {'blackjax_diag_nuts':18s} | wall={res_n['sample_wall_s']:.3f}s "
            f"| minESS={res_n['min_ess']:5.1f} ESS/s={res_n['ess_per_sec_sample']:5.1f} "
            f"| rhat={res_n['max_rhat']:.3f} | div={res_n['divergences']}"
        )

        # 2. 3-Tier KM-MP variants (Isotropic, HANRA-v2 KM, HANRA-v2 FG-KM)
        variants = [
            ("km_isotropic", "isotropic", False, sig_iso),
            ("hanra2_km", "hessian_aligned", False, sig_hanra),
            ("hanra2_fg_km", "hessian_aligned", True, sig_hanra),
        ]
        for vname, amode, use_fg, asig in variants:
            plan = FrozenJITKMPlan(
                inv_sqrt_m=ism,
                h_fast=0.25,
                n_fast=4,
                h_stiff=hs,
                n_stiff=ns,
                krylov_m=8,
                tau_stiff=30.0,
                dh_max=0.9,
                anchor_c=0.5 * hs * ns,
                anchor_r=3.0 * float(np.sqrt(dim)),
                anchor_sigma=asig,
                ou_rho=0.5,
                use_mid_tier=True,
                h_mid=0.10,
                n_mid=3,
                tau_mid=250.0,
                dh_mid=0.9,
                use_curvature_proxy=True,
                anchor_mode=amode,
                hanra_c_h=0.25,
                use_fg_km=use_fg,
            )
            dplan = DynamicTrajectoryPlan(
                base_plan=plan, k_max=4, k_min=4, u_min=1.0, jitter_mode="uniform", ou_rho_outer=0.5
            )
            # Dry-compile
            _dry, _ = execute_dynamic_jit_km(q0, lp64, lp64, dplan, jax.random.PRNGKey(0), n_steps=n_steps)
            _dry.block_until_ready()

            t0 = time.perf_counter()
            draws_raw, st = execute_dynamic_jit_km(
                q0, lp64, lp64, dplan, jax.random.PRNGKey(77), n_steps=n_steps
            )
            draws_raw.block_until_ready()
            samp_s = time.perf_counter() - t0

            chains = np.transpose(np.asarray(draws_raw, dtype=np.float64), (1, 0, 2))
            diag = compute_chain_diagnostics(chains)
            z_arr = chains[:, :, 0]
            z0_init = np.asarray(q0, dtype=np.float64)[:, 0:1]
            z_with_init = np.concatenate([z0_init, z_arr], axis=1)
            cross_km = [
                int(np.sum((z_with_init[c, 1:] > z0) != (z_with_init[c, :-1] > z0)))
                for c in range(N_CHAINS)
            ]
            occ_km = [float(np.mean(z_arr[c] > z0)) for c in range(N_CHAINS)]
            rows.append(
                {
                    "regime": regime_name,
                    "dim": dim,
                    "beta": beta,
                    "z0": z0,
                    "method": vname,
                    "sample_wall_s": float(samp_s),
                    "min_ess": float(diag["min_ess"]),
                    "ess_per_sec_sample": float(diag["min_ess"] / max(samp_s, 1e-6)),
                    "max_rhat": float(diag["max_rhat"]),
                    "divergences": None,
                    "accept_rate": float(st["accept_rate"]),
                    "t1_pct": float(st["fast_path_frac"] * 100.0),
                    "t2_pct": float(st["mid_path_frac"] * 100.0),
                    "t3_pct": float(st["stiff_path_frac"] * 100.0),
                    "z_mean": float(np.mean(z_arr)),
                    "z_sd": float(np.std(z_arr)),
                    "p_gt_z0": float(np.mean(z_arr > z0)),
                    "gate_crossings_total": int(sum(cross_km)),
                    "gate_crossings_per_chain": ",".join(str(x) for x in cross_km),
                    "p_gt_z0_per_chain": ",".join(f"{x:.3f}" for x in occ_km),
                }
            )
            print(
                f"  {vname:18s} | wall={samp_s:.3f}s | minESS={diag['min_ess']:5.1f} "
                f"ESS/s={diag['min_ess']/samp_s:5.1f} | rhat={diag['max_rhat']:.3f} "
                f"| acc={st['accept_rate']:.3f} | T1/2/3={st['fast_path_frac']*100:.0f}/{st['mid_path_frac']*100:.0f}/{st['stiff_path_frac']*100:.0f}%"
            )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-sota", action="store_true", help="Skip 5-target SOTA+posteriordb suite")
    parser.add_argument("--skip-high-d", action="store_true", help="Skip High-D (256D/300D) scale-up suite")
    parser.add_argument("--skip-mult-funnel", action="store_true", help="Skip 128D multiplicative rotated funnel suite")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_sota:
        t_all = time.perf_counter()
        all_rows: list[dict[str, Any]] = []

        synthetic_specs = [
            (get_target("neals_funnel_10d"), False),
            (make_stiff_quartic_funnel_12d(), False),
            (make_extreme_stiff_oscillator_12d(), True),
        ]
        for tgt, is_ext in synthetic_specs:
            for seed in SEEDS:
                all_rows.extend(_evaluate_synthetic_target(tgt, seed=seed, is_extreme_stiff=is_ext))

        for pdb_name in ["eight_schools_centered", "eight_schools_noncentered"]:
            for seed in SEEDS:
                all_rows.extend(_evaluate_posteriordb_model(pdb_name, seed=seed))

        total_wall = time.perf_counter() - t_all
        print(f"\nTotal SOTA + posteriordb runtime: {total_wall:.2f}s")

        write_results_csv(all_rows, RESULTS_DIR / "sota_posteriordb.csv")
        write_strict_json(
            {
                "total_wall_s": total_wall,
                "n_chains": N_CHAINS,
                "n_warmup_nuts": N_WARMUP,
                "n_pilot_km": 120,
                "n_samples": N_SAMPLES,
                "seeds": SEEDS,
                "init_scale": INIT_SCALE,
                "device": str(jax.devices()[0]),
                "jax_version": jax.__version__,
                "blackjax_version": blackjax.__version__,
                "rows": all_rows,
            },
            RESULTS_DIR / "sota_posteriordb.json",
        )
        print(f"Saved results to {RESULTS_DIR / 'sota_posteriordb.csv'} and .json")

    if not args.skip_high_d:
        t_hd = time.perf_counter()
        hd_rows = run_high_d_scaleup_benchmark()
        hd_wall = time.perf_counter() - t_hd
        print(f"\nTotal High-D scale-up runtime: {hd_wall:.2f}s")
        write_results_csv(hd_rows, RESULTS_DIR / "high_d_stiff.csv")
        write_strict_json(
            {
                "total_wall_s": hd_wall,
                "n_chains": N_CHAINS,
                "seeds": SEEDS,
                "init_scale": INIT_SCALE,
                "device": str(jax.devices()[0]),
                "jax_version": jax.__version__,
                "blackjax_version": blackjax.__version__,
                "rows": hd_rows,
            },
            RESULTS_DIR / "high_d_stiff.json",
        )
        print(f"Saved results to {RESULTS_DIR / 'high_d_stiff.csv'} and .json")

    if not args.skip_mult_funnel:
        t_mf = time.perf_counter()
        mf_rows = run_mult_rotated_funnel_128d_benchmark()
        mf_wall = time.perf_counter() - t_mf
        print(f"\nTotal 128D multiplicative rotated funnel runtime: {mf_wall:.2f}s")
        write_results_csv(mf_rows, RESULTS_DIR / "mult_rotated_funnel_128d.csv")
        write_strict_json(
            {
                "total_wall_s": mf_wall,
                "n_chains": N_CHAINS,
                "device": str(jax.devices()[0]),
                "jax_version": jax.__version__,
                "blackjax_version": blackjax.__version__,
                "rows": mf_rows,
            },
            RESULTS_DIR / "mult_rotated_funnel_128d.json",
        )
        print(f"Saved results to {RESULTS_DIR / 'mult_rotated_funnel_128d.csv'} and .json")


if __name__ == "__main__":
    main()
