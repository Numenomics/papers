"""Factorial ablation benchmark for Paper 4: Lévy-Curl Transport.

Evaluates 5 methods across 5 10D targets (4 standard analytical benchmarks + 1
heavy-tailed Student-t mixture stress test with nu=1.5) over multiple seeds,
comparing Fixed-Schedule Lévy-Curl against Adaptive-Schedule Dynamic-alpha
Lévy-Curl (Fisher-Rao beta_k + pilot-adapted dynamic alpha_k). Records real ESS
ratio, log-Z error (RMSE and bias), SWD, mode-weight TVD, Pareto k-hat,
adapted schedules, and wall-clock time into `results/bench_results.csv` and
`results/bench_summary.json`.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# Enable fp64 before importing targets
jax.config.update("jax_enable_x64", True)

PAPER_DIR = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_DIR.parent / "shared" / "python"
if str(SHARED_PY) not in sys.path:
    sys.path.insert(0, str(SHARED_PY))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_bridge import ensure_harlequin_on_path, write_results_csv, write_results_json

ensure_harlequin_on_path()

from shared.metrics import is_ess, mode_weight_tvd, pareto_khat, sliced_wasserstein_distance
from shared.targets import Target, get_target

from levy_curl_transport import execute_hypertransport, plan_hypertransport


def make_student_t_mixture_10d(nu: float = 1.5) -> Target:
    """Heavy-tailed 4-mode Multivariate Student-t mixture stress test (nu=1.5, true log Z = 0)."""
    dim = 10
    centers_np = np.zeros((4, dim), dtype=np.float64)
    centers_np[:, :2] = np.array(
        [[-4.0, -4.0], [-4.0, 4.0], [4.0, -4.0], [4.0, 4.0]], dtype=np.float64
    )
    weights_np = np.array([0.15, 0.25, 0.35, 0.25], dtype=np.float64)
    scale = 0.8

    centers = jnp.asarray(centers_np, dtype=jnp.float64)
    log_weights = jnp.log(jnp.asarray(weights_np, dtype=jnp.float64))
    log_c = (
        jax.scipy.special.gammaln(0.5 * (nu + dim))
        - jax.scipy.special.gammaln(0.5 * nu)
        - 0.5 * dim * jnp.log(nu * jnp.pi)
        - dim * jnp.log(scale)
    )

    def log_prob(theta: jax.Array) -> jax.Array:
        diff = (theta[None, :] - centers) / scale  # (4, d)
        quad = jnp.sum(diff**2, axis=-1)
        comp_lp = log_c - 0.5 * (nu + dim) * jnp.log1p(quad / nu)
        return jax.scipy.special.logsumexp(log_weights + comp_lp)

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k1, k2, k3 = jax.random.split(key, 3)
        idx = jax.random.categorical(k1, log_weights, shape=(n,))
        z = jax.random.normal(k2, (n, dim), dtype=jnp.float64)
        u = 2.0 * jax.random.gamma(k3, 0.5 * nu, shape=(n, 1), dtype=jnp.float64)
        return centers[idx] + scale * z / jnp.sqrt(u / nu)

    return Target(
        name="student_t_mix_10d",
        dim=dim,
        split="held_out",
        log_prob=log_prob,
        exact_sample=exact_sample,
        mode_centers=centers_np,
        true_weights=weights_np,
    )


def _systematic_resample_np(
    draws: np.ndarray, log_w_norm: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Systematic resampling from normalized log-weights for unweighted metric evaluation."""
    n = draws.shape[0]
    w = np.exp(log_w_norm - np.max(log_w_norm))
    w /= np.sum(w)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    positions = (rng.uniform() + np.arange(n)) / n
    idx = np.clip(np.searchsorted(cdf, positions), 0, n - 1)
    return draws[idx]


METHODS: list[tuple[str, str, dict[str, Any]]] = [
    (
        "gaussian_bridge",
        "Gaussian Bridge (CMCD baseline)",
        dict(
            use_gaussian_base=True,
            levy_alpha=2.0,
            use_dynamic_alpha=False,
            use_adaptive_beta=False,
            use_curl=False,
            use_wfr=False,
            use_matrix_sl=True,
        ),
    ),
    (
        "levy_only",
        "Subordinated Lévy Bridge",
        dict(
            use_gaussian_base=False,
            base_df=2.5,
            levy_alpha=1.75,
            use_dynamic_alpha=False,
            use_adaptive_beta=False,
            use_curl=False,
            use_wfr=False,
            use_matrix_sl=True,
        ),
    ),
    (
        "levy_curl",
        "Lévy + Curl Gauge",
        dict(
            use_gaussian_base=False,
            base_df=2.5,
            levy_alpha=1.75,
            use_dynamic_alpha=False,
            use_adaptive_beta=False,
            use_curl=True,
            use_wfr=False,
            use_matrix_sl=True,
        ),
    ),
    (
        "full_levy_curl_wfr",
        "Fixed Lévy-Curl + WFR",
        dict(
            use_gaussian_base=False,
            base_df=2.5,
            levy_alpha=1.75,
            use_dynamic_alpha=False,
            use_adaptive_beta=False,
            use_curl=True,
            use_wfr=True,
            wfr_ess_thresh=0.50,
            wfr_strength=0.50,
            use_matrix_sl=True,
        ),
    ),
    (
        "adaptive_levy_curl_wfr",
        "Adaptive Lévy-Curl + WFR",
        dict(
            use_gaussian_base=False,
            base_df=2.5,
            use_adaptive_base=True,
            base_inflate=1.25,
            use_dynamic_alpha=True,
            alpha_start=1.45,
            alpha_end_light=2.0,
            alpha_end_heavy=1.65,
            use_adaptive_beta=True,
            use_antithetic=True,
            use_proportional_wfr=True,
            wfr_ess_thresh=0.65,
            wfr_max_strength=0.75,
            use_curl=True,
            use_wfr=True,
            use_matrix_sl=True,
        ),
    ),
]


def main() -> None:
    t_start_all = time.perf_counter()

    targets: list[Target] = [
        get_target("student_t_10d"),
        make_student_t_mixture_10d(nu=1.5),
        get_target("gmm_4mode_10d"),
        get_target("rosenbrock_10d"),
        get_target("neals_funnel_10d"),
    ]

    seeds = [0, 1, 2, 3]
    k_steps = 24
    n_plan_particles = 128
    n_plan_iters = 8
    n_exec_particles = 1024

    # Pre-draw exact reference samples per target (1024 draws each)
    ref_samples: dict[str, np.ndarray] = {}
    for tgt in targets:
        assert tgt.exact_sample is not None
        ref_samples[tgt.name] = np.asarray(
            tgt.exact_sample(jax.random.PRNGKey(999), 1024), dtype=np.float64
        )

    rows: list[dict[str, Any]] = []

    for tgt in targets:
        print(f"\n=== Target: {tgt.name} (d={tgt.dim}) ===", flush=True)
        for method_id, method_label, cfg in METHODS:
            for seed in seeds:
                plan_key = jax.random.PRNGKey(1000 * seed + 17)
                exec_key = jax.random.PRNGKey(2000 * seed + 53)

                t0 = time.perf_counter()
                plan = plan_hypertransport(
                    target_log_prob=tgt.log_prob,
                    dim=tgt.dim,
                    plan_key=plan_key,
                    k_steps=k_steps,
                    n_plan_particles=n_plan_particles,
                    n_plan_iters=n_plan_iters,
                    base_scale=1.6,
                    tau_cap=8.0,
                    tame_kappa=0.35,
                    curl_rank=6,
                    hidden=24,
                    lr=2e-2,
                    lambda_curv=1e-2,
                    **cfg,
                )
                draws_j, log_w_norm_j, log_z_hat, diag = execute_hypertransport(
                    target_log_prob=tgt.log_prob,
                    plan=plan,
                    exec_key=exec_key,
                    n_particles=n_exec_particles,
                )
                jax.block_until_ready(draws_j)
                wall_s = time.perf_counter() - t0

                draws = np.asarray(draws_j, dtype=np.float64)
                log_w_norm = np.asarray(log_w_norm_j, dtype=np.float64)

                ess = is_ess(log_w_norm)
                ess_ratio = ess / float(n_exec_particles)
                khat = pareto_khat(log_w_norm)
                if not math.isfinite(khat):
                    khat = 10.0

                eval_rng = np.random.default_rng(7000 + seed)
                resampled = _systematic_resample_np(draws, log_w_norm, eval_rng)
                swd = sliced_wasserstein_distance(
                    resampled, ref_samples[tgt.name], n_projections=64, seed=42 + seed
                )
                if tgt.mode_centers is not None and tgt.true_weights is not None:
                    tvd = mode_weight_tvd(resampled, tgt.mode_centers, tgt.true_weights)
                else:
                    tvd = float("nan")

                # All 5 benchmark targets are analytically normalized (true log Z = 0.0)
                log_z_err = float(log_z_hat - 0.0)

                rows.append(
                    {
                        "target": tgt.name,
                        "dim": tgt.dim,
                        "method": method_id,
                        "method_label": method_label,
                        "seed": seed,
                        "ess": round(ess, 2),
                        "ess_ratio": round(ess_ratio, 5),
                        "min_step_ess_ratio": round(diag["min_step_ess_ratio"], 5),
                        "n_wfr_clones": int(round(diag["n_wfr_clones"])),
                        "alpha_end": round(diag["alpha_end"], 4),
                        "beta_mid": round(diag["beta_mid"], 4),
                        "base_df": round(diag["base_df"], 4),
                        "tau_cap": round(diag["tau_cap"], 4),
                        "log_z_hat": round(float(log_z_hat), 5),
                        "log_z_err": round(log_z_err, 5),
                        "swd": round(swd, 5),
                        "mode_tvd": "" if math.isnan(tvd) else round(tvd, 5),
                        "pareto_khat": round(khat, 4),
                        "wall_time_s": round(wall_s, 4),
                    }
                )

            # Print concise per-(target, method) summary
            sub = [r for r in rows if r["target"] == tgt.name and r["method"] == method_id]
            ess_m = float(np.mean([r["ess_ratio"] for r in sub]))
            lz_errs = np.array([r["log_z_err"] for r in sub], dtype=np.float64)
            lz_rmse = float(np.sqrt(np.mean(lz_errs**2)))
            lz_bias = float(np.mean(lz_errs))
            swd_m = float(np.mean([r["swd"] for r in sub]))
            khat_m = float(np.mean([r["pareto_khat"] for r in sub]))
            tvd_vals = [float(r["mode_tvd"]) for r in sub if r["mode_tvd"] != ""]
            tvd_str = f", TVD={np.mean(tvd_vals):.3f}" if tvd_vals else ""
            wt_m = float(np.mean([r["wall_time_s"] for r in sub]))
            a_end_m = float(np.mean([r["alpha_end"] for r in sub]))
            b_mid_m = float(np.mean([r["beta_mid"] for r in sub]))
            print(
                f"  {method_id:22s} | ESS%={100*ess_m:5.1f}% | "
                f"logZ RMSE={lz_rmse:6.3f} (bias={lz_bias:+6.3f}) | "
                f"SWD={swd_m:6.3f}{tvd_str} | k_hat={khat_m:5.2f} | "
                f"aK={a_end_m:.2f}, b50={b_mid_m:.2f} | {wt_m:.2f}s",
                flush=True,
            )

    # Aggregate summary JSON
    summary: dict[str, Any] = {
        "config": {
            "k_steps": k_steps,
            "n_plan_particles": n_plan_particles,
            "n_plan_iters": n_plan_iters,
            "n_exec_particles": n_exec_particles,
            "seeds": seeds,
            "total_wall_time_s": round(time.perf_counter() - t_start_all, 3),
        },
        "aggregates": [],
    }
    for tgt in targets:
        for method_id, method_label, _ in METHODS:
            sub = [r for r in rows if r["target"] == tgt.name and r["method"] == method_id]
            lz_errs = np.array([r["log_z_err"] for r in sub], dtype=np.float64)
            tvd_vals = [float(r["mode_tvd"]) for r in sub if r["mode_tvd"] != ""]
            summary["aggregates"].append(
                {
                    "target": tgt.name,
                    "method": method_id,
                    "method_label": method_label,
                    "ess_ratio_mean": round(float(np.mean([r["ess_ratio"] for r in sub])), 5),
                    "ess_ratio_sd": round(float(np.std([r["ess_ratio"] for r in sub], ddof=1)), 5),
                    "log_z_rmse": round(float(np.sqrt(np.mean(lz_errs**2))), 5),
                    "log_z_bias": round(float(np.mean(lz_errs)), 5),
                    "log_z_sd": round(float(np.std(lz_errs, ddof=1)), 5),
                    "swd_mean": round(float(np.mean([r["swd"] for r in sub])), 5),
                    "swd_sd": round(float(np.std([r["swd"] for r in sub], ddof=1)), 5),
                    "mode_tvd_mean": round(float(np.mean(tvd_vals)), 5) if tvd_vals else None,
                    "mode_tvd_sd": round(float(np.std(tvd_vals, ddof=1)), 5) if len(tvd_vals) > 1 else None,
                    "pareto_khat_mean": round(float(np.mean([r["pareto_khat"] for r in sub])), 4),
                    "pareto_khat_sd": round(float(np.std([r["pareto_khat"] for r in sub], ddof=1)), 4),
                    "alpha_end_mean": round(float(np.mean([r["alpha_end"] for r in sub])), 4),
                    "beta_mid_mean": round(float(np.mean([r["beta_mid"] for r in sub])), 4),
                    "min_step_ess_mean": round(float(np.mean([r["min_step_ess_ratio"] for r in sub])), 5),
                    "wall_time_mean_s": round(float(np.mean([r["wall_time_s"] for r in sub])), 4),
                }
            )

    csv_path = PAPER_DIR / "results" / "bench_results.csv"
    json_path = PAPER_DIR / "results" / "bench_summary.json"
    write_results_csv(rows, csv_path)
    write_results_json(summary, json_path)
    print(f"\nWrote {csv_path} and {json_path} in {summary['config']['total_wall_time_s']:.2f}s.")


if __name__ == "__main__":
    main()
