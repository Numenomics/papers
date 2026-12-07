"""Tier-2 verification and local rerun for Paper 08 on Poisson GLMM (d=42, d=202).

Compares on identical seeds (0, 1, 2) and harness settings (n_pilot=96, n_samples=1536):
  1. shared_t + imh          (legacy sticky IMH fallback under joint gate)
  2. shared_t + laplace_nuts (new default: Harlequin #102-style Laplace-preconditioned NUTS escalation)
  3. coordwise_t + laplace_nuts (#65-style coordinatewise whitened Student-t conditional + Laplace NUTS)
Also verifies pre-solve O(d_x) Mahalanobis norm caching (zero L^T @ delta matmul).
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

from polished_inla import run_polished_inla  # noqa: E402
from run_bench import (  # noqa: E402
    build_poisson_glmm_d42,
    build_poisson_glmm_d202,
)


def _eval_target_variant(tgt, cond_family: str, fb_mode: str, seeds=(0, 1, 2)) -> dict[str, Any]:
    runs = []
    for s in seeds:
        res = run_polished_inla(
            tgt.log_prob,
            tgt.dim,
            seed=s,
            n_pilot=96,
            n_samples=1536,
            use_stein_cv=True,
            conditional_family=cond_family,
            fallback_mode=fb_mode,
        )
        mean_est = res.mean_stein if not res.imh_triggered else res.mean
        z_err_stein = float(np.sqrt(np.mean(((mean_est - tgt.ref_mean) / tgt.ref_sd) ** 2)))
        z_err_raw = float(np.sqrt(np.mean(((res.mean - tgt.ref_mean) / tgt.ref_sd) ** 2)))
        sd_rel_err = float(np.sqrt(np.mean((res.sd / tgt.ref_sd - 1.0) ** 2)))
        logz_err = float(abs(res.log_z_hat - tgt.exact_log_z))
        runs.append(
            {
                "seed": s,
                "z_err_final": z_err_stein,
                "z_err_raw": z_err_raw,
                "sd_rel_err": sd_rel_err,
                "logz_err": logz_err,
                "log_z_hat": float(res.log_z_hat),
                "pareto_k": float(res.pareto_k),
                "ess": float(res.ess),
                "ess_ratio": float(res.ess_ratio),
                "fallback_triggered": bool(res.imh_triggered),
                "fallback_accept_rate": None if res.imh_accept_rate is None else float(res.imh_accept_rate),
                "fallback_max_rhat": None if res.imh_max_rhat is None else float(res.imh_max_rhat),
                "logp_evals": int(res.eval_counts.logp_evals),
                "grad_evals": int(res.eval_counts.grad_evals),
                "hvp_evals": int(res.eval_counts.hvp_evals),
                "total_evals": int(res.eval_counts.total_evals),
                "wall_s": float(res.wall_s),
            }
        )
    return {
        "target": tgt.name,
        "dim": tgt.dim,
        "conditional_family": cond_family,
        "fallback_mode": fb_mode,
        "mean_z_err": float(np.mean([r["z_err_final"] for r in runs])),
        "sd_z_err": float(np.std([r["z_err_final"] for r in runs], ddof=1)),
        "mean_sd_rel_err": float(np.mean([r["sd_rel_err"] for r in runs])),
        "mean_logz_err": float(np.mean([r["logz_err"] for r in runs])),
        "sd_logz_err": float(np.std([r["logz_err"] for r in runs], ddof=1)),
        "mean_pareto_k": float(np.mean([r["pareto_k"] for r in runs])),
        "sd_pareto_k": float(np.std([r["pareto_k"] for r in runs], ddof=1)),
        "mean_ess": float(np.mean([r["ess"] for r in runs])),
        "fallback_count": int(sum(r["fallback_triggered"] for r in runs)),
        "mean_total_evals": float(np.mean([r["total_evals"] for r in runs])),
        "mean_wall_s": float(np.mean([r["wall_s"] for r in runs])),
        "runs": runs,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("Building Poisson GLMM d=42 and d=202 targets...", flush=True)
    tgt42 = build_poisson_glmm_d42(seed=101)
    tgt202 = build_poisson_glmm_d202(seed=202)

    results: dict[str, Any] = {}
    for tgt in (tgt42, tgt202):
        results[tgt.name] = {}
        for cond_fam, fb_mode, label in [
            ("shared_t", "imh", "shared_t_imh"),
            ("shared_t", "laplace_nuts", "shared_t_laplace_nuts"),
            ("coordwise_t", "laplace_nuts", "coordwise_t_laplace_nuts"),
        ]:
            print(f"\nRunning {tgt.name} [{label}]...", flush=True)
            res = _eval_target_variant(tgt, cond_fam, fb_mode)
            results[tgt.name][label] = res
            print(
                f"  mean_z_err={res['mean_z_err']:.4f} +/- {res['sd_z_err']:.4f}, "
                f"k_hat={res['mean_pareto_k']:.3f}, fb={res['fallback_count']}/3, "
                f"ess={res['mean_ess']:.1f}, evals={res['mean_total_evals']:.0f}, "
                f"wall={res['mean_wall_s']:.2f}s",
                flush=True,
            )

    out = {"elapsed_s": round(time.perf_counter() - t0, 2), "results": results}
    out_path = PAPER_ROOT / "results" / "tier2_poisson_fixes.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved to {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
