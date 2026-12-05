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
    make_bf16_log_prob,
    make_extreme_stiff_oscillator_12d,
    make_stiff_quartic_funnel_12d,
)
from shared.metrics import sliced_wasserstein_distance  # noqa: E402
from shared.targets import Target, get_target  # noqa: E402
from sota_and_posteriordb import (  # noqa: E402
    PosteriorDBModel,
    load_posteriordb_model,
    score_against_posteriordb,
)
from spatial_jit_km_hmc import execute_jit_km, plan_jit_km  # noqa: E402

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

    # Ensure KM's 40-step sampling chunk is JIT-compiled before timing post-JIT
    # sampling execution (on equal compilation terms with NUTS). On the oscillator,
    # burn_draws above already compiled the chunk so sample_compile_s is ~0.
    t_c0 = time.perf_counter()
    if not is_extreme_stiff:
        _dry, _ = execute_jit_km(
            q_start, target.log_prob, lp_bf16, plan, jax.random.PRNGKey(90000 + seed), n_steps=40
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
        }
        rows.append(row)
        print(
            f"  {method_name:20s} | maxZ={row['max_mean_z']:.3f} rmsZ={row['rms_mean_z']:.3f} "
            f"maxSDerr={row['max_sd_rel_err']:.3f} div={div_str} "
            f"minESS={row['min_ess']:6.1f} Rhat={row['max_rhat']:.3f} "
            f"ESS/1kG={row['ess_per_1k_grad']:6.2f} warm={row['warmup_wall_s']:.2f}s samp={row['sample_wall_s']:.2f}s"
        )
    return rows


def main() -> None:
    t_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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


if __name__ == "__main__":
    main()
