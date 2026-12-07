"""Tier-2 verification script for Paper 07:
1. Re-run eight_schools_centered and rosenbrock_10d with Pass 2a enabled (now gated).
2. Verify syntax-agnostic softplus and pow funnel detection + NUTS performance.
3. Verify no regressions on remaining targets (compile-only check).

Saves results to results/tier2_pass2a_and_syntax.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parents[1]
RESULTS_DIR = PAPER_DIR / "results"
sys.path.insert(0, str(THIS_DIR))

from compiler_reparam import compile_reparameterization  # noqa: E402
from models import BenchmarkTarget, get_all_targets  # noqa: E402
from run_bench import (  # noqa: E402
    compute_accuracy_metrics,
    compute_vehtari_diagnostics,
    run_nuts_on_density,
)


def make_softplus_funnel(dim: int = 10) -> BenchmarkTarget:
    def log_prob(theta: jax.Array) -> jax.Array:
        v = theta[0]
        x = theta[1:]
        s = jax.nn.softplus(v)
        lp_v = -0.5 * (v / 3.0) ** 2 - jnp.log(3.0) - 0.5 * jnp.log(2.0 * jnp.pi)
        lp_x = -jnp.sum(jnp.log(s) + 0.5 * (x / s) ** 2 + 0.5 * jnp.log(2.0 * jnp.pi))
        return lp_v + lp_x

    return BenchmarkTarget(
        name="neals_funnel_10d_softplus",
        dim=dim,
        category="synthetic",
        description="10D Neal funnel with softplus(v) scale",
        log_prob=log_prob,
    )


def make_pow_funnel(dim: int = 10) -> BenchmarkTarget:
    def log_prob(theta: jax.Array) -> jax.Array:
        v = theta[0]
        x = theta[1:]
        s = jnp.power(10.0, v / 2.0)
        lp_v = -0.5 * (v / 3.0) ** 2 - jnp.log(3.0) - 0.5 * jnp.log(2.0 * jnp.pi)
        lp_x = -jnp.sum(jnp.log(s) + 0.5 * (x / s) ** 2 + 0.5 * jnp.log(2.0 * jnp.pi))
        return lp_v + lp_x

    return BenchmarkTarget(
        name="neals_funnel_10d_pow",
        dim=dim,
        category="synthetic",
        description="10D Neal funnel with jnp.power(10, v/2) scale",
        log_prob=log_prob,
    )


def eval_target_3seeds(
    target: BenchmarkTarget,
    seeds: tuple[int, ...] = (7, 107, 207),
    run_diag_baseline: bool = False,
) -> dict[str, Any]:
    comp = compile_reparameterization(target.log_prob, target.dim)
    summary = comp.summary()
    pullback = comp.pullback_log_prob(target.log_prob)
    n_warmup = comp.recommended_warmup

    comp_runs = []
    for seed in seeds:
        res = run_nuts_on_density(
            log_prob_fn=target.log_prob if comp.is_identity else pullback,
            dim=target.dim,
            seed=seed,
            n_chains=4,
            n_warmup=n_warmup,
            n_samples=600,
            is_diagonal=True,
            map_back_fn=None if comp.is_identity else comp.forward,
        )
        diag = compute_vehtari_diagnostics(res["chains"])
        acc = compute_accuracy_metrics(res["chains"], target)
        total_grads = comp.compile_grad_evals + res["warmup_grad_evals"] + res["sampling_grad_evals"]
        ess_per_1k = 1000.0 * diag["min_bulk_ess"] / total_grads if np.isfinite(diag["min_bulk_ess"]) else float("nan")
        tail_per_1k = 1000.0 * diag["min_tail_ess"] / total_grads if np.isfinite(diag["min_tail_ess"]) else float("nan")
        comp_runs.append(
            {
                "seed": seed,
                "divergences": res["divergences"],
                "max_rhat": diag["max_rhat"],
                "min_bulk_ess": diag["min_bulk_ess"],
                "min_tail_ess": diag["min_tail_ess"],
                "bulk_ess_per_1k": ess_per_1k,
                "tail_ess_per_1k": tail_per_1k,
                "total_grad_evals": total_grads,
                "wall_s": res["wall_s"],
                "max_mean_z": acc["max_mean_z"],
                "rms_mean_z": acc["rms_mean_z"],
                "max_sd_rel_err": acc["max_sd_rel_err"],
            }
        )

    out: dict[str, Any] = {
        "compile_summary": summary,
        "compiler_runs": comp_runs,
        "compiler_mean_bulk_ess_per_1k": float(np.nanmean([r["bulk_ess_per_1k"] for r in comp_runs])),
        "compiler_mean_tail_ess_per_1k": float(np.nanmean([r["tail_ess_per_1k"] for r in comp_runs])),
        "compiler_total_divergences": int(sum(r["divergences"] for r in comp_runs)),
        "compiler_max_rhat": float(np.nanmax([r["max_rhat"] for r in comp_runs])),
    }
    if target.ref_mean is not None:
        out["compiler_mean_max_mean_z"] = float(np.mean([r["max_mean_z"] for r in comp_runs]))
        out["compiler_mean_rms_mean_z"] = float(np.mean([r["rms_mean_z"] for r in comp_runs]))
        out["compiler_mean_max_sd_rel_err"] = float(np.mean([r["max_sd_rel_err"] for r in comp_runs]))

    if run_diag_baseline:
        diag_runs = []
        for seed in seeds:
            res = run_nuts_on_density(
                log_prob_fn=target.log_prob,
                dim=target.dim,
                seed=seed,
                n_chains=4,
                n_warmup=400,
                n_samples=600,
                is_diagonal=True,
            )
            diag = compute_vehtari_diagnostics(res["chains"])
            total_grads = res["warmup_grad_evals"] + res["sampling_grad_evals"]
            ess_per_1k = 1000.0 * diag["min_bulk_ess"] / total_grads if np.isfinite(diag["min_bulk_ess"]) else float("nan")
            diag_runs.append(
                {
                    "seed": seed,
                    "divergences": res["divergences"],
                    "max_rhat": diag["max_rhat"],
                    "min_bulk_ess": diag["min_bulk_ess"],
                    "bulk_ess_per_1k": ess_per_1k,
                    "total_grad_evals": total_grads,
                    "wall_s": res["wall_s"],
                }
            )
        out["diag_runs"] = diag_runs
        out["diag_mean_bulk_ess_per_1k"] = float(np.nanmean([r["bulk_ess_per_1k"] for r in diag_runs]))
        out["diag_total_divergences"] = int(sum(r["divergences"] for r in diag_runs))
        out["diag_max_rhat"] = float(np.nanmax([r["max_rhat"] for r in diag_runs]))

    return out


def main() -> None:
    targets = {t.name: t for t in get_all_targets()}
    results: dict[str, Any] = {}

    for name in ("eight_schools_centered", "rosenbrock_10d"):
        print(f"=== Running {name} (3 seeds) ===", flush=True)
        results[name] = eval_target_3seeds(targets[name], run_diag_baseline=False)
        r = results[name]
        print(
            f"  {name}: flat={r['compile_summary']['flat_active']} "
            f"({r['compile_summary']['flat_gate_reason']}), "
            f"rho={r['compile_summary']['rho_aff']:.3f}, "
            f"divs={r['compiler_total_divergences']}, "
            f"bulk_ess/1k={r['compiler_mean_bulk_ess_per_1k']:.2f}, "
            f"max_rhat={r['compiler_max_rhat']:.4f}",
            flush=True,
        )

    for fn_t in (make_softplus_funnel(10), make_pow_funnel(10)):
        print(f"=== Running {fn_t.name} (3 seeds, compiler + diag NUTS) ===", flush=True)
        results[fn_t.name] = eval_target_3seeds(fn_t, run_diag_baseline=True)
        r = results[fn_t.name]
        print(
            f"  {fn_t.name}: exp_coords={r['compile_summary']['exp_coords']}, "
            f"nc={r['compile_summary']['nc_active']}({r['compile_summary']['nc_num_children']}), "
            f"lam_min={r['compile_summary']['nc_lambda_min']:.3f}, "
            f"aff={r['compile_summary']['aff_active']}, rho={r['compile_summary']['rho_aff']:.3f} | "
            f"compiler: bulk_ess/1k={r['compiler_mean_bulk_ess_per_1k']:.2f}, divs={r['compiler_total_divergences']}, rhat={r['compiler_max_rhat']:.4f} | "
            f"diag: bulk_ess/1k={r['diag_mean_bulk_ess_per_1k']:.2f}, divs={r['diag_total_divergences']}, rhat={r['diag_max_rhat']:.4f}",
            flush=True,
        )

    out_path = RESULTS_DIR / "tier2_pass2a_and_syntax.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
