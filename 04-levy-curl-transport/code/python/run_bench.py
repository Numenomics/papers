"""Ablation and matched adaptive control benchmark for Paper 4: Lévy-Curl Transport.

Evaluates 8 configurations across 5 10D analytical targets (4 standard benchmarks
+ 1 heavy-tailed Student-t mixture stress test with nu=1.5) over 4 seeds:
  - 4 base-to-fixed variants (Gaussian Bridge, Lévy Only, Lévy + Curl, Fixed Lévy-Curl + WFR)
  - 4 matched adaptive controls crossing {Gaussian alpha=2, Dynamic Lévy alpha_k} x {Curl OFF, Curl ON}

Records terminal and pre-clone ESS, initial-ancestor survival, log-Z RMSE/bias,
exact weighted 1-Sliced Wasserstein Distance (sliced W1), exact posterior-responsibility
mode-weight TVD, validated PSIS Pareto k-hat (with fit status), nonfinite/grad-clip
counts, adapted schedules, and wall-clock time into `results/bench_results.csv`
and `results/bench_summary.json`.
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

from levy_curl_transport import execute_hypertransport, plan_hypertransport
from local_metrics import psis_pareto_khat, responsibility_mode_tvd, sliced_w1_distance
from shared.metrics import is_ess
from shared.targets import Target, get_target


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


def _fmt_opt(val: float | int | None, digits: int = 4) -> Any:
    if val is None:
        return ""
    if isinstance(val, int):
        return val
    if not math.isfinite(val):
        return ""
    return round(float(val), digits)


ADAPTIVE_BASE_COMMON: dict[str, Any] = dict(
    use_gaussian_base=False,
    base_df=2.5,
    use_adaptive_base=True,
    base_inflate=1.25,
    use_adaptive_beta=True,
    use_antithetic=True,
    use_proportional_wfr=True,
    wfr_ess_thresh=0.65,
    wfr_max_strength=0.75,
    use_wfr=True,
    use_matrix_sl=True,
)

METHODS: list[tuple[str, str, dict[str, Any]]] = [
    (
        "gaussian_bridge",
        "Gaussian Bridge",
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
        "Lévy Only",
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
        "Lévy + Curl",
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
        "adaptive_gauss_nocurl_wfr",
        "Adaptive Gaussian (No Curl)",
        dict(
            **ADAPTIVE_BASE_COMMON,
            levy_alpha=2.0,
            use_dynamic_alpha=False,
            use_curl=False,
        ),
    ),
    (
        "adaptive_gauss_curl_wfr",
        "Adaptive Gaussian + Curl",
        dict(
            **ADAPTIVE_BASE_COMMON,
            levy_alpha=2.0,
            use_dynamic_alpha=False,
            use_curl=True,
        ),
    ),
    (
        "adaptive_levy_nocurl_wfr",
        "Adaptive Lévy (No Curl)",
        dict(
            **ADAPTIVE_BASE_COMMON,
            use_dynamic_alpha=True,
            alpha_start=1.45,
            alpha_end_light=2.0,
            alpha_end_heavy=1.65,
            use_curl=False,
        ),
    ),
    (
        "adaptive_levy_curl_wfr",
        "Adaptive Lévy-Curl + WFR",
        dict(
            **ADAPTIVE_BASE_COMMON,
            use_dynamic_alpha=True,
            alpha_start=1.45,
            alpha_end_light=2.0,
            alpha_end_heavy=1.65,
            use_curl=True,
        ),
    ),
]


def _max_step_khat(log_w_steps: np.ndarray) -> tuple[float, int]:
    """Maximum finite PSIS k-hat across K steps, plus count of failed step fits."""
    vals: list[float] = []
    n_fail = 0
    for k in range(log_w_steps.shape[0]):
        kh, status = psis_pareto_khat(log_w_steps[k])
        if status.startswith("ok") and math.isfinite(kh):
            vals.append(kh)
        else:
            n_fail += 1
    return (max(vals) if vals else float("nan")), n_fail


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
    # and compute independent exact-vs-exact sliced W1 baselines
    ref_samples: dict[str, np.ndarray] = {}
    exact_w1_baseline: dict[str, dict[str, float]] = {}
    for tgt in targets:
        assert tgt.exact_sample is not None
        ref = np.asarray(tgt.exact_sample(jax.random.PRNGKey(999), 1024), dtype=np.float64)
        ref_samples[tgt.name] = ref
        base_vals = []
        for s in seeds:
            indep = np.asarray(
                tgt.exact_sample(jax.random.PRNGKey(50000 + s), 1024), dtype=np.float64
            )
            base_vals.append(
                sliced_w1_distance(indep, ref, n_projections=64, seed=42 + s)
            )
        exact_w1_baseline[tgt.name] = {
            "w1_mean": round(float(np.mean(base_vals)), 5),
            "w1_sd": round(float(np.std(base_vals, ddof=1)), 5),
        }

    rows: list[dict[str, Any]] = []

    for tgt in targets:
        print(
            f"\n=== Target: {tgt.name} (d={tgt.dim}) | exact-vs-exact W1 = "
            f"{exact_w1_baseline[tgt.name]['w1_mean']:.3f} ± {exact_w1_baseline[tgt.name]['w1_sd']:.3f} ===",
            flush=True,
        )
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
                w = np.exp(log_w_norm - np.max(log_w_norm))
                w /= np.sum(w)

                ess = is_ess(log_w_norm)
                ess_ratio = ess / float(n_exec_particles)
                khat, khat_status = psis_pareto_khat(log_w_norm)

                log_w_pres = np.asarray(diag["log_w_pres"], dtype=np.float64)
                log_gs = np.asarray(diag["log_gs"], dtype=np.float64)
                max_pre_khat, pre_khat_fails = _max_step_khat(log_w_pres)
                max_inc_khat, inc_khat_fails = _max_step_khat(log_gs)

                sw1 = sliced_w1_distance(
                    draws, ref_samples[tgt.name], wx=w, n_projections=64, seed=42 + seed
                )
                if tgt.name in ("gmm_4mode_10d", "student_t_mix_10d"):
                    tvd = responsibility_mode_tvd(draws, tgt.name, weights=w)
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
                        "n_unique_ancestors": int(diag["n_unique_ancestors"]),
                        "ancestor_survival_frac": round(diag["ancestor_survival_frac"], 5),
                        "n_nonfinite_lp": int(diag["n_nonfinite_lp"]),
                        "n_grad_clipped": int(diag["n_grad_clipped"]),
                        "alpha_end": round(diag["alpha_end"], 4),
                        "beta_mid": round(diag["beta_mid"], 4),
                        "base_df": round(diag["base_df"], 4),
                        "tau_cap": round(diag["tau_cap"], 4),
                        "log_z_hat": round(float(log_z_hat), 5),
                        "log_z_err": round(log_z_err, 5),
                        "sw1": round(sw1, 5),
                        "mode_tvd": _fmt_opt(tvd, 5),
                        "pareto_khat": _fmt_opt(khat, 4),
                        "pareto_khat_status": khat_status,
                        "max_pre_khat": _fmt_opt(max_pre_khat, 4),
                        "pre_khat_fails": pre_khat_fails,
                        "max_inc_khat": _fmt_opt(max_inc_khat, 4),
                        "inc_khat_fails": inc_khat_fails,
                        "wall_time_s": round(wall_s, 4),
                    }
                )

            # Print concise per-(target, method) summary
            sub = [r for r in rows if r["target"] == tgt.name and r["method"] == method_id]
            ess_m = float(np.mean([r["ess_ratio"] for r in sub]))
            anc_m = float(np.mean([r["ancestor_survival_frac"] for r in sub]))
            lz_errs = np.array([r["log_z_err"] for r in sub], dtype=np.float64)
            lz_rmse = float(np.sqrt(np.mean(lz_errs**2)))
            lz_bias = float(np.mean(lz_errs))
            sw1_m = float(np.mean([r["sw1"] for r in sub]))
            khat_vals = [float(r["pareto_khat"]) for r in sub if r["pareto_khat"] != ""]
            khat_str = f"{np.mean(khat_vals):5.2f} ({len(khat_vals)}/4)" if khat_vals else " FAIL"
            tvd_vals = [float(r["mode_tvd"]) for r in sub if r["mode_tvd"] != ""]
            tvd_str = f", TVD={np.mean(tvd_vals):.3f}" if tvd_vals else ""
            wt_post = float(np.mean([r["wall_time_s"] for r in sub if r["seed"] > 0]))
            print(
                f"  {method_id:26s} | ESS%={100*ess_m:5.1f}% (anc={100*anc_m:4.1f}%) | "
                f"logZ RMSE={lz_rmse:6.3f} (bias={lz_bias:+6.3f}) | "
                f"SW1={sw1_m:5.2f}{tvd_str} | k_hat={khat_str} | {wt_post:.2f}s",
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
            "jax_version": jax.__version__,
            "device": str(jax.devices()[0]),
            "x64_enabled": bool(jax.config.jax_enable_x64),
            "total_wall_time_s": round(time.perf_counter() - t_start_all, 3),
        },
        "exact_w1_baseline": exact_w1_baseline,
        "aggregates": [],
        "paired_comparisons": [],
    }
    for tgt in targets:
        for method_id, method_label, _ in METHODS:
            sub = [r for r in rows if r["target"] == tgt.name and r["method"] == method_id]
            lz_errs = np.array([r["log_z_err"] for r in sub], dtype=np.float64)
            tvd_vals = [float(r["mode_tvd"]) for r in sub if r["mode_tvd"] != ""]
            khat_vals = [float(r["pareto_khat"]) for r in sub if r["pareto_khat"] != ""]
            pre_khat_vals = [float(r["max_pre_khat"]) for r in sub if r["max_pre_khat"] != ""]
            inc_khat_vals = [float(r["max_inc_khat"]) for r in sub if r["max_inc_khat"] != ""]
            post_jit_times = [r["wall_time_s"] for r in sub if r["seed"] > 0]
            seed0_time = [r["wall_time_s"] for r in sub if r["seed"] == 0][0]
            summary["aggregates"].append(
                {
                    "target": tgt.name,
                    "method": method_id,
                    "method_label": method_label,
                    "ess_ratio_mean": round(float(np.mean([r["ess_ratio"] for r in sub])), 5),
                    "ess_ratio_sd": round(float(np.std([r["ess_ratio"] for r in sub], ddof=1)), 5),
                    "min_step_ess_mean": round(
                        float(np.mean([r["min_step_ess_ratio"] for r in sub])), 5
                    ),
                    "ancestor_survival_mean": round(
                        float(np.mean([r["ancestor_survival_frac"] for r in sub])), 5
                    ),
                    "n_wfr_clones_mean": round(
                        float(np.mean([r["n_wfr_clones"] for r in sub])), 2
                    ),
                    "n_nonfinite_lp_total": int(sum(r["n_nonfinite_lp"] for r in sub)),
                    "n_grad_clipped_total": int(sum(r["n_grad_clipped"] for r in sub)),
                    "log_z_rmse": round(float(np.sqrt(np.mean(lz_errs**2))), 5),
                    "log_z_bias": round(float(np.mean(lz_errs)), 5),
                    "log_z_sd": round(float(np.std(lz_errs, ddof=1)), 5),
                    "sw1_mean": round(float(np.mean([r["sw1"] for r in sub])), 5),
                    "sw1_sd": round(float(np.std([r["sw1"] for r in sub], ddof=1)), 5),
                    "mode_tvd_mean": round(float(np.mean(tvd_vals)), 5) if tvd_vals else None,
                    "mode_tvd_sd": round(float(np.std(tvd_vals, ddof=1)), 5)
                    if len(tvd_vals) > 1
                    else None,
                    "pareto_khat_mean": round(float(np.mean(khat_vals)), 4)
                    if khat_vals
                    else None,
                    "pareto_khat_sd": round(float(np.std(khat_vals, ddof=1)), 4)
                    if len(khat_vals) > 1
                    else None,
                    "pareto_khat_n_ok": len(khat_vals),
                    "pareto_khat_n_failed": len(sub) - len(khat_vals),
                    "max_pre_khat_mean": round(float(np.mean(pre_khat_vals)), 4)
                    if pre_khat_vals
                    else None,
                    "max_inc_khat_mean": round(float(np.mean(inc_khat_vals)), 4)
                    if inc_khat_vals
                    else None,
                    "alpha_end_mean": round(float(np.mean([r["alpha_end"] for r in sub])), 4),
                    "beta_mid_mean": round(float(np.mean([r["beta_mid"] for r in sub])), 4),
                    "base_df_mean": round(float(np.mean([r["base_df"] for r in sub])), 4),
                    "tau_cap_mean": round(float(np.mean([r["tau_cap"] for r in sub])), 4),
                    "wall_time_seed0_s": round(float(seed0_time), 4),
                    "wall_time_post_jit_mean_s": round(float(np.mean(post_jit_times)), 4),
                    "wall_time_mean_s": round(float(np.mean([r["wall_time_s"] for r in sub])), 4),
                }
            )

        # Paired per-seed comparisons of Adaptive Lévy-Curl + WFR vs key controls
        ref_sub = {
            r["seed"]: r
            for r in rows
            if r["target"] == tgt.name and r["method"] == "adaptive_levy_curl_wfr"
        }
        for ctrl in (
            "gaussian_bridge",
            "full_levy_curl_wfr",
            "adaptive_gauss_curl_wfr",
            "adaptive_levy_nocurl_wfr",
        ):
            ctrl_sub = {
                r["seed"]: r
                for r in rows
                if r["target"] == tgt.name and r["method"] == ctrl
            }
            sq_diffs = np.array(
                [ref_sub[s]["log_z_err"] ** 2 - ctrl_sub[s]["log_z_err"] ** 2 for s in seeds],
                dtype=np.float64,
            )
            abs_diffs = np.array(
                [abs(ref_sub[s]["log_z_err"]) - abs(ctrl_sub[s]["log_z_err"]) for s in seeds],
                dtype=np.float64,
            )
            wins = int(np.sum(abs_diffs < 0.0))
            summary["paired_comparisons"].append(
                {
                    "target": tgt.name,
                    "reference": "adaptive_levy_curl_wfr",
                    "control": ctrl,
                    "wins_abs_log_z_err": wins,
                    "n_seeds": len(seeds),
                    "mean_sq_err_diff": round(float(np.mean(sq_diffs)), 5),
                    "sd_sq_err_diff": round(float(np.std(sq_diffs, ddof=1)), 5),
                    "mean_abs_err_diff": round(float(np.mean(abs_diffs)), 5),
                    "sd_abs_err_diff": round(float(np.std(abs_diffs, ddof=1)), 5),
                }
            )

    csv_path = PAPER_DIR / "results" / "bench_results.csv"
    json_path = PAPER_DIR / "results" / "bench_summary.json"
    write_results_csv(rows, csv_path)
    write_results_json(summary, json_path)
    print(f"\nWrote {csv_path} and {json_path} in {summary['config']['total_wall_time_s']:.2f}s.")


if __name__ == "__main__":
    main()
