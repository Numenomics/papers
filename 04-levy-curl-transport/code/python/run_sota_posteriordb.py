"""SOTA reference-point (BlackJAX Adaptive SMC & Window-Adapted NUTS) and
domain-matched posteriordb validation for Paper 4: Lévy-Curl Transport.

Compares Adaptive Lévy-Curl + WFR against BlackJAX Adaptive Tempered SMC and
BlackJAX Window-Adapted NUTS on:
  1. Key heavy-tailed and multimodal 10D analytical targets:
     student_t_10d, student_t_mix_10d, gmm_4mode_10d, neals_funnel_10d
  2. Domain-matched posteriordb models:
     low_dim_gauss_mix, eight_schools_noncentered, blr

Saves real results to `results/sota_posteriordb.csv` and
`results/sota_posteriordb.json`.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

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
from run_bench import _systematic_resample_np, make_student_t_mixture_10d
from shared.metrics import is_ess, mode_weight_tvd, pareto_khat, sliced_wasserstein_distance
from shared.targets import Target, get_target
from sota_and_posteriordb import (
    load_posteriordb_model,
    run_blackjax_adaptive_smc,
    run_blackjax_nuts,
    score_against_posteriordb,
)

ADAPTIVE_LC_CFG: dict[str, Any] = dict(
    k_steps=24,
    n_plan_particles=128,
    n_plan_iters=8,
    base_scale=1.6,
    tau_cap=8.0,
    tame_kappa=0.35,
    curl_rank=6,
    hidden=24,
    lr=2e-2,
    lambda_curv=1e-2,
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
)


def _fmt_opt(val: float | int | None, digits: int = 4) -> Any:
    if val is None:
        return ""
    if isinstance(val, int):
        return val
    if not math.isfinite(val):
        return ""
    return round(float(val), digits)


def _run_adaptive_lc(log_prob, dim: int, seed: int, n_exec: int = 1024) -> dict[str, Any]:
    plan_key = jax.random.PRNGKey(1000 * seed + 17)
    exec_key = jax.random.PRNGKey(2000 * seed + 53)
    t0 = time.perf_counter()
    plan = plan_hypertransport(
        target_log_prob=log_prob,
        dim=dim,
        plan_key=plan_key,
        **ADAPTIVE_LC_CFG,
    )
    draws_j, log_w_norm_j, log_z_hat, diag = execute_hypertransport(
        target_log_prob=log_prob,
        plan=plan,
        exec_key=exec_key,
        n_particles=n_exec,
    )
    jax.block_until_ready(draws_j)
    wall_s = time.perf_counter() - t0

    draws = np.asarray(draws_j, dtype=np.float64)
    log_w_norm = np.asarray(log_w_norm_j, dtype=np.float64)
    w = np.exp(log_w_norm - np.max(log_w_norm))
    w /= np.sum(w)
    ess = float(is_ess(log_w_norm))
    ess_ratio = ess / float(n_exec)
    khat = float(pareto_khat(log_w_norm))
    if not math.isfinite(khat):
        khat = 10.0

    return {
        "draws": draws,
        "log_w_norm": log_w_norm,
        "weights": w,
        "log_z_hat": float(log_z_hat),
        "ess_ratio": ess_ratio,
        "pareto_khat": khat,
        "alpha_end": float(diag["alpha_end"]),
        "wall_s": float(wall_s),
    }


def main() -> None:
    t_start = time.perf_counter()
    seeds = [0]
    n_exec = 1024

    analytical_targets: list[Target] = [
        get_target("student_t_10d"),
        make_student_t_mixture_10d(nu=1.5),
        get_target("gmm_4mode_10d"),
        get_target("neals_funnel_10d"),
    ]
    pdb_names = ["low_dim_gauss_mix", "eight_schools_noncentered", "blr"]

    ref_samples: dict[str, np.ndarray] = {}
    for tgt in analytical_targets:
        assert tgt.exact_sample is not None
        ref_samples[tgt.name] = np.asarray(
            tgt.exact_sample(jax.random.PRNGKey(999), 1024), dtype=np.float64
        )

    rows: list[dict[str, Any]] = []

    print("=== Suite A: Heavy-Tailed & Multimodal Analytical Targets ===", flush=True)
    for tgt in analytical_targets:
        print(f"\nTarget: {tgt.name} (d={tgt.dim})", flush=True)
        for seed in seeds:
            # 1. Adaptive Lévy-Curl + WFR
            lc = _run_adaptive_lc(tgt.log_prob, tgt.dim, seed=seed, n_exec=n_exec)
            eval_rng = np.random.default_rng(7000 + seed)
            lc_resamp = _systematic_resample_np(lc["draws"], lc["log_w_norm"], eval_rng)
            lc_swd = float(
                sliced_wasserstein_distance(
                    lc_resamp, ref_samples[tgt.name], n_projections=64, seed=42 + seed
                )
            )
            lc_tvd = (
                float(mode_weight_tvd(lc_resamp, tgt.mode_centers, tgt.true_weights))
                if tgt.mode_centers is not None and tgt.true_weights is not None
                else float("nan")
            )
            rows.append(
                {
                    "suite": "analytical",
                    "target": tgt.name,
                    "dim": tgt.dim,
                    "method": "adaptive_levy_curl",
                    "method_label": "Adaptive Lévy-Curl",
                    "seed": seed,
                    "log_z_hat": _fmt_opt(lc["log_z_hat"], 5),
                    "abs_log_z_err": _fmt_opt(abs(lc["log_z_hat"] - 0.0), 5),
                    "swd": _fmt_opt(lc_swd, 5),
                    "mode_tvd": _fmt_opt(lc_tvd, 5),
                    "ess_ratio": _fmt_opt(lc["ess_ratio"], 5),
                    "pareto_khat": _fmt_opt(lc["pareto_khat"], 4),
                    "rms_mean_z": "",
                    "max_mean_z": "",
                    "rms_sd_rel_err": "",
                    "max_sd_rel_err": "",
                    "min_ess": "",
                    "max_rhat": "",
                    "divergences": "",
                    "smc_steps": "",
                    "wall_time_s": _fmt_opt(lc["wall_s"], 4),
                }
            )

            # 2. BlackJAX Adaptive Tempered SMC
            smc = run_blackjax_adaptive_smc(
                tgt.log_prob,
                tgt.dim,
                jax.random.PRNGKey(3000 + seed),
                n_particles=512,
                n_mcmc_steps=5,
                prior_scale=2.5,
            )
            smc_swd = float(
                sliced_wasserstein_distance(
                    smc["draws"], ref_samples[tgt.name], n_projections=64, seed=42 + seed
                )
            )
            smc_tvd = (
                float(mode_weight_tvd(smc["draws"], tgt.mode_centers, tgt.true_weights))
                if tgt.mode_centers is not None and tgt.true_weights is not None
                else float("nan")
            )
            rows.append(
                {
                    "suite": "analytical",
                    "target": tgt.name,
                    "dim": tgt.dim,
                    "method": "blackjax_smc",
                    "method_label": "BlackJAX Adaptive SMC",
                    "seed": seed,
                    "log_z_hat": _fmt_opt(smc["log_z_hat"], 5),
                    "abs_log_z_err": _fmt_opt(abs(smc["log_z_hat"] - 0.0), 5),
                    "swd": _fmt_opt(smc_swd, 5),
                    "mode_tvd": _fmt_opt(smc_tvd, 5),
                    "ess_ratio": "",
                    "pareto_khat": "",
                    "rms_mean_z": "",
                    "max_mean_z": "",
                    "rms_sd_rel_err": "",
                    "max_sd_rel_err": "",
                    "min_ess": "",
                    "max_rhat": "",
                    "divergences": "",
                    "smc_steps": int(smc["n_steps"]),
                    "wall_time_s": _fmt_opt(smc["wall_s"], 4),
                }
            )

            # 3. BlackJAX Window-Adapted NUTS
            nuts = run_blackjax_nuts(
                tgt.log_prob,
                tgt.dim,
                jax.random.PRNGKey(4000 + seed),
                n_warmup=300,
                n_samples=400,
                n_chains=4,
                init_scale=0.5,
            )
            nuts_rng = np.random.default_rng(8000 + seed)
            idx = nuts_rng.choice(nuts["draws"].shape[0], size=1024, replace=False)
            nuts_sub = nuts["draws"][idx]
            nuts_swd = float(
                sliced_wasserstein_distance(
                    nuts_sub, ref_samples[tgt.name], n_projections=64, seed=42 + seed
                )
            )
            nuts_tvd = (
                float(mode_weight_tvd(nuts_sub, tgt.mode_centers, tgt.true_weights))
                if tgt.mode_centers is not None and tgt.true_weights is not None
                else float("nan")
            )
            rows.append(
                {
                    "suite": "analytical",
                    "target": tgt.name,
                    "dim": tgt.dim,
                    "method": "blackjax_nuts",
                    "method_label": "BlackJAX NUTS",
                    "seed": seed,
                    "log_z_hat": "",
                    "abs_log_z_err": "",
                    "swd": _fmt_opt(nuts_swd, 5),
                    "mode_tvd": _fmt_opt(nuts_tvd, 5),
                    "ess_ratio": "",
                    "pareto_khat": "",
                    "rms_mean_z": "",
                    "max_mean_z": "",
                    "rms_sd_rel_err": "",
                    "max_sd_rel_err": "",
                    "min_ess": _fmt_opt(nuts["min_ess"], 1),
                    "max_rhat": _fmt_opt(nuts["max_rhat"], 3),
                    "divergences": int(nuts["divergences"]),
                    "smc_steps": "",
                    "wall_time_s": _fmt_opt(nuts["wall_s"], 4),
                }
            )

        for m in ("adaptive_levy_curl", "blackjax_smc", "blackjax_nuts"):
            sub = [r for r in rows if r["target"] == tgt.name and r["method"] == m]
            swd_m = float(np.mean([r["swd"] for r in sub]))
            lz_vals = [r["abs_log_z_err"] for r in sub if r["abs_log_z_err"] != ""]
            lz_str = f"|logZ err|={np.mean(lz_vals):.3f}" if lz_vals else "|logZ err|=N/A  "
            tvd_vals = [r["mode_tvd"] for r in sub if r["mode_tvd"] != ""]
            tvd_str = f", TVD={np.mean(tvd_vals):.3f}" if tvd_vals else ""
            kh_vals = [r["pareto_khat"] for r in sub if r["pareto_khat"] != ""]
            kh_str = f", k_hat={np.mean(kh_vals):.2f}" if kh_vals else ""
            wt_m = float(np.mean([r["wall_time_s"] for r in sub]))
            print(f"  {m:20s} | SWD={swd_m:6.2f} | {lz_str}{tvd_str}{kh_str} | {wt_m:.2f}s", flush=True)

    print("\n=== Suite B: Domain-Matched posteriordb Validation ===", flush=True)
    for name in pdb_names:
        model = load_posteriordb_model(name)
        print(f"\nModel: {model.name} ({model.posteriordb_id}, d={model.dim})", flush=True)
        for seed in seeds:
            # 1. Adaptive Lévy-Curl + WFR
            lc = _run_adaptive_lc(model.log_prob, model.dim, seed=seed, n_exec=n_exec)
            lc_score = score_against_posteriordb(lc["draws"], model, weights=lc["weights"])
            rows.append(
                {
                    "suite": "posteriordb",
                    "target": model.name,
                    "dim": model.dim,
                    "method": "adaptive_levy_curl",
                    "method_label": "Adaptive Lévy-Curl",
                    "seed": seed,
                    "log_z_hat": _fmt_opt(lc["log_z_hat"], 5),
                    "abs_log_z_err": "",
                    "swd": "",
                    "mode_tvd": "",
                    "ess_ratio": _fmt_opt(lc["ess_ratio"], 5),
                    "pareto_khat": _fmt_opt(lc["pareto_khat"], 4),
                    "rms_mean_z": _fmt_opt(lc_score["rms_mean_z"], 4),
                    "max_mean_z": _fmt_opt(lc_score["max_mean_z"], 4),
                    "rms_sd_rel_err": _fmt_opt(lc_score["rms_sd_rel_err"], 4),
                    "max_sd_rel_err": _fmt_opt(lc_score["max_sd_rel_err"], 4),
                    "min_ess": "",
                    "max_rhat": "",
                    "divergences": "",
                    "smc_steps": "",
                    "wall_time_s": _fmt_opt(lc["wall_s"], 4),
                }
            )

            # 2. BlackJAX Adaptive Tempered SMC
            smc = run_blackjax_adaptive_smc(
                model.log_prob,
                model.dim,
                jax.random.PRNGKey(3000 + seed),
                n_particles=512,
                n_mcmc_steps=5,
                prior_scale=2.5,
            )
            smc_score = score_against_posteriordb(smc["draws"], model)
            rows.append(
                {
                    "suite": "posteriordb",
                    "target": model.name,
                    "dim": model.dim,
                    "method": "blackjax_smc",
                    "method_label": "BlackJAX Adaptive SMC",
                    "seed": seed,
                    "log_z_hat": _fmt_opt(smc["log_z_hat"], 5),
                    "abs_log_z_err": "",
                    "swd": "",
                    "mode_tvd": "",
                    "ess_ratio": "",
                    "pareto_khat": "",
                    "rms_mean_z": _fmt_opt(smc_score["rms_mean_z"], 4),
                    "max_mean_z": _fmt_opt(smc_score["max_mean_z"], 4),
                    "rms_sd_rel_err": _fmt_opt(smc_score["rms_sd_rel_err"], 4),
                    "max_sd_rel_err": _fmt_opt(smc_score["max_sd_rel_err"], 4),
                    "min_ess": "",
                    "max_rhat": "",
                    "divergences": "",
                    "smc_steps": int(smc["n_steps"]),
                    "wall_time_s": _fmt_opt(smc["wall_s"], 4),
                }
            )

            # 3. BlackJAX Window-Adapted NUTS
            nuts = run_blackjax_nuts(
                model.log_prob,
                model.dim,
                jax.random.PRNGKey(4000 + seed),
                n_warmup=300,
                n_samples=400,
                n_chains=4,
                init_scale=0.5,
            )
            nuts_score = score_against_posteriordb(nuts["draws"], model)
            rows.append(
                {
                    "suite": "posteriordb",
                    "target": model.name,
                    "dim": model.dim,
                    "method": "blackjax_nuts",
                    "method_label": "BlackJAX NUTS",
                    "seed": seed,
                    "log_z_hat": "",
                    "abs_log_z_err": "",
                    "swd": "",
                    "mode_tvd": "",
                    "ess_ratio": "",
                    "pareto_khat": "",
                    "rms_mean_z": _fmt_opt(nuts_score["rms_mean_z"], 4),
                    "max_mean_z": _fmt_opt(nuts_score["max_mean_z"], 4),
                    "rms_sd_rel_err": _fmt_opt(nuts_score["rms_sd_rel_err"], 4),
                    "max_sd_rel_err": _fmt_opt(nuts_score["max_sd_rel_err"], 4),
                    "min_ess": _fmt_opt(nuts["min_ess"], 1),
                    "max_rhat": _fmt_opt(nuts["max_rhat"], 3),
                    "divergences": int(nuts["divergences"]),
                    "smc_steps": "",
                    "wall_time_s": _fmt_opt(nuts["wall_s"], 4),
                }
            )

        for m in ("adaptive_levy_curl", "blackjax_smc", "blackjax_nuts"):
            sub = [r for r in rows if r["target"] == model.name and r["method"] == m]
            mz = float(np.mean([r["rms_mean_z"] for r in sub]))
            sr = float(np.mean([r["rms_sd_rel_err"] for r in sub]))
            lz_vals = [r["log_z_hat"] for r in sub if r["log_z_hat"] != ""]
            lz_str = f"logZ={np.mean(lz_vals):.2f}" if lz_vals else "logZ=N/A"
            kh_vals = [r["pareto_khat"] for r in sub if r["pareto_khat"] != ""]
            kh_str = f", k_hat={np.mean(kh_vals):.2f}" if kh_vals else ""
            wt_m = float(np.mean([r["wall_time_s"] for r in sub]))
            print(
                f"  {m:20s} | RMS mean-z={mz:.3f} | RMS sd-err={sr:.3f} | {lz_str}{kh_str} | {wt_m:.2f}s",
                flush=True,
            )

    total_wall = time.perf_counter() - t_start
    summary: dict[str, Any] = {
        "config": {
            "seeds": seeds,
            "n_exec_particles": n_exec,
            "smc_particles": 512,
            "smc_mcmc_steps": 5,
            "nuts_warmup": 300,
            "nuts_samples": 400,
            "nuts_chains": 4,
            "total_wall_time_s": round(total_wall, 3),
        },
        "rows": rows,
    }

    csv_path = PAPER_DIR / "results" / "sota_posteriordb.csv"
    json_path = PAPER_DIR / "results" / "sota_posteriordb.json"
    write_results_csv(rows, csv_path)
    write_results_json(summary, json_path)
    print(f"\nWrote {csv_path} and {json_path} in {total_wall:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
