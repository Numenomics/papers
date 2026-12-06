"""Multi-seed (4 seeds) external comparison (BlackJAX Adaptive Tempered SMC & Window-Adapted NUTS)
and domain-matched posteriordb validation for Paper 4: Lévy-Curl Transport.

Uses:
  - Raw unclipped target log-densities for Adaptive Lévy-Curl + WFR
  - Weighted terminal empirical measure for BlackJAX Adaptive Tempered SMC
  - Exact weighted 1-Sliced Wasserstein Distance (sliced W1)
  - Exact posterior-responsibility mode-mass TVD on overlapping mixtures
  - Validated PSIS Pareto k-hat with fit status
  - Exact 1D numerical quadrature reference log Z for eight_schools_noncentered and blr

Saves results to `results/sota_posteriordb.csv` and `results/sota_posteriordb.json`.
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

jax.config.update("jax_enable_x64", True)

PAPER_DIR = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PAPER_DIR.parents[1]
APIN_DATA_DIR = WORKSPACE_ROOT / "apin" / "data"
SHARED_PY = PAPER_DIR.parent / "shared" / "python"
if str(SHARED_PY) not in sys.path:
    sys.path.insert(0, str(SHARED_PY))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_bridge import ensure_harlequin_on_path, write_results_csv, write_results_json

ensure_harlequin_on_path()

from levy_curl_transport import (
    execute_hypertransport,
    fit_laplace_preconditioner,
    make_whitened_log_prob,
    plan_hypertransport,
    sample_student_t,
    student_t_log_prob,
)
from local_metrics import (
    exact_quadrature_log_z_blr,
    exact_quadrature_log_z_eight_schools,
    psis_pareto_khat,
    responsibility_mode_tvd,
    run_blackjax_adaptive_smc_weighted,
    sliced_w1_distance,
)
from run_bench import make_student_t_mixture_10d
from shared.metrics import is_ess
from shared.targets import Target, get_target
from sota_and_posteriordb import (
    load_posteriordb_model,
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

LAPLACE_BRIDGE_COMMON: dict[str, Any] = dict(
    k_steps=24,
    n_plan_particles=128,
    n_plan_iters=8,
    base_scale=1.25,
    tau_cap=8.0,
    tame_kappa=0.35,
    curl_rank=6,
    hidden=24,
    lr=2e-2,
    lambda_curv=1e-2,
    use_gaussian_base=False,
    base_df=3.0,
    use_adaptive_base=True,
    base_inflate=1.25,
    use_adaptive_beta=True,
    use_antithetic=True,
    use_proportional_wfr=True,
    wfr_ess_thresh=0.65,
    wfr_max_strength=0.75,
    use_wfr=True,
    use_matrix_sl=True,
    use_laplace_precond=True,
)


def _fmt_opt(val: float | int | None, digits: int = 4) -> Any:
    if val is None:
        return ""
    if isinstance(val, int):
        return val
    if not math.isfinite(val):
        return ""
    return round(float(val), digits)


def _run_adaptive_lc(
    log_prob,
    dim: int,
    seed: int,
    n_exec: int = 1024,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    plan_key = jax.random.PRNGKey(1000 * seed + 17)
    exec_key = jax.random.PRNGKey(2000 * seed + 53)
    run_cfg = ADAPTIVE_LC_CFG if cfg is None else cfg
    t0 = time.perf_counter()
    plan = plan_hypertransport(
        target_log_prob=log_prob,
        dim=dim,
        plan_key=plan_key,
        **run_cfg,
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
    khat, khat_status = psis_pareto_khat(log_w_norm)

    return {
        "draws": draws,
        "log_w_norm": log_w_norm,
        "weights": w,
        "log_z_hat": float(log_z_hat),
        "ess_ratio": ess_ratio,
        "ancestor_survival_frac": float(diag["ancestor_survival_frac"]),
        "pareto_khat": khat,
        "pareto_khat_status": khat_status,
        "alpha_end": float(diag["alpha_end"]),
        "wall_s": float(wall_s),
    }


def _run_laplace_t_is(
    log_prob,
    dim: int,
    seed: int,
    df: float = 5.0,
    n_exec: int = 1024,
) -> dict[str, Any]:
    """Direct K=0 Student-t Laplace Importance Sampling control."""
    plan_key = jax.random.PRNGKey(1000 * seed + 17)
    exec_key = jax.random.PRNGKey(2000 * seed + 53)
    k_lap, _ = jax.random.split(plan_key)
    t0 = time.perf_counter()
    mu_pre, L_pre, log_det, _ = fit_laplace_preconditioner(log_prob, dim, k_lap)
    lp_z = make_whitened_log_prob(log_prob, mu_pre, L_pre, log_det)
    eye = jnp.eye(dim, dtype=jnp.float64)
    zero = jnp.zeros((dim,), dtype=jnp.float64)
    z = sample_student_t(exec_key, n_exec, zero, eye, df, use_antithetic=True)
    lp_tgt = jax.vmap(lp_z)(z)
    lp_prop = jax.vmap(
        lambda u: student_t_log_prob(u, zero, eye, jnp.asarray(0.0, dtype=jnp.float64), df)
    )(z)
    log_w = lp_tgt - lp_prop
    log_z_hat = float(jax.scipy.special.logsumexp(log_w) - np.log(n_exec))
    log_w_norm_j = log_w - jax.scipy.special.logsumexp(log_w)
    draws_j = mu_pre[None, :] + z @ L_pre.T
    jax.block_until_ready(draws_j)
    wall_s = time.perf_counter() - t0

    draws = np.asarray(draws_j, dtype=np.float64)
    log_w_norm = np.asarray(log_w_norm_j, dtype=np.float64)
    w = np.exp(log_w_norm - np.max(log_w_norm))
    w /= np.sum(w)
    ess_ratio = float(is_ess(log_w_norm) / n_exec)
    khat, khat_status = psis_pareto_khat(log_w_norm)
    return {
        "draws": draws,
        "log_w_norm": log_w_norm,
        "weights": w,
        "log_z_hat": log_z_hat,
        "ess_ratio": ess_ratio,
        "ancestor_survival_frac": 1.0,
        "pareto_khat": khat,
        "pareto_khat_status": khat_status,
        "alpha_end": float("nan"),
        "wall_s": float(wall_s),
    }


def _verify_finite_k_unbiasedness_blr(
    model,
    true_log_z: float,
    n_reps: int = 64,
    n_particles: int = 64,
) -> dict[str, Any]:
    """Verify exact finite-K, finite-N unbiasedness E[Z_hat] == Z on blr with frozen Laplace Phase 1."""
    cfg = dict(
        LAPLACE_BRIDGE_COMMON,
        use_dynamic_alpha=True,
        alpha_start=1.45,
        alpha_end_light=2.0,
        alpha_end_heavy=1.65,
        use_curl=True,
    )
    plan = plan_hypertransport(
        target_log_prob=model.log_prob,
        dim=model.dim,
        plan_key=jax.random.PRNGKey(777),
        **cfg,
    )
    log_zs = []
    for r in range(n_reps):
        _, _, lz, _ = execute_hypertransport(
            target_log_prob=model.log_prob,
            plan=plan,
            exec_key=jax.random.PRNGKey(90000 + r),
            n_particles=n_particles,
        )
        log_zs.append(float(lz))

    log_zs_arr = np.asarray(log_zs, dtype=np.float64)
    ratios = np.exp(log_zs_arr - true_log_z)
    mean_ratio = float(np.mean(ratios))
    se_ratio = float(np.std(ratios, ddof=1) / np.sqrt(n_reps))
    z_stat = float((mean_ratio - 1.0) / max(se_ratio, 1e-12))
    log_mean_z = float(true_log_z + np.log(mean_ratio))
    return {
        "n_reps": n_reps,
        "n_particles": n_particles,
        "true_log_z": round(true_log_z, 6),
        "mean_Z_hat_over_Z": round(mean_ratio, 6),
        "se_Z_hat_over_Z": round(se_ratio, 6),
        "z_stat_unbiased": round(z_stat, 3),
        "log_of_mean_Z_hat": round(log_mean_z, 6),
        "abs_err_log_mean_Z_hat": round(abs(log_mean_z - true_log_z), 6),
        "single_run_log_z_rmse": round(
            float(np.sqrt(np.mean((log_zs_arr - true_log_z) ** 2))), 6
        ),
    }


def _nuts_chain_mode_counts(chains: np.ndarray, centers: np.ndarray) -> list[list[int]]:
    """Per-chain nearest-center counts to verify whether NUTS chains stay trapped."""
    out = []
    for c in range(chains.shape[0]):
        dists = np.linalg.norm(chains[c, :, None, :] - centers[None, :, :], axis=-1)
        labels = np.argmin(dists, axis=1)
        counts = np.bincount(labels, minlength=len(centers)).tolist()
        out.append([int(v) for v in counts])
    return out


def main() -> None:
    t_start = time.perf_counter()
    seeds = [0, 1, 2, 3]
    n_exec = 1024

    analytical_targets: list[Target] = [
        get_target("student_t_10d"),
        make_student_t_mixture_10d(nu=1.5),
        get_target("gmm_4mode_10d"),
        get_target("neals_funnel_10d"),
    ]
    pdb_names = ["low_dim_gauss_mix", "eight_schools_noncentered", "blr"]

    # Exact 1D quadrature log Z references for applied targets
    quad_log_z: dict[str, float] = {
        "eight_schools_noncentered": exact_quadrature_log_z_eight_schools(APIN_DATA_DIR),
        "blr": exact_quadrature_log_z_blr(APIN_DATA_DIR),
    }
    print(
        f"Exact quadrature log Z: eight_schools_noncentered={quad_log_z['eight_schools_noncentered']:.6f}, "
        f"blr={quad_log_z['blr']:.6f}",
        flush=True,
    )

    ref_samples: dict[str, np.ndarray] = {}
    for tgt in analytical_targets:
        assert tgt.exact_sample is not None
        ref_samples[tgt.name] = np.asarray(
            tgt.exact_sample(jax.random.PRNGKey(999), 1024), dtype=np.float64
        )

    rows: list[dict[str, Any]] = []
    nuts_chain_modes: dict[str, Any] = {}

    print("\n=== Suite A: Heavy-Tailed & Multimodal Analytical Targets ===", flush=True)
    for tgt in analytical_targets:
        print(f"\nTarget: {tgt.name} (d={tgt.dim})", flush=True)
        for seed in seeds:
            # 1. Adaptive Lévy-Curl + WFR (weighted)
            lc = _run_adaptive_lc(tgt.log_prob, tgt.dim, seed=seed, n_exec=n_exec)
            lc_sw1 = float(
                sliced_w1_distance(
                    lc["draws"], ref_samples[tgt.name], wx=lc["weights"], n_projections=64, seed=42 + seed
                )
            )
            lc_tvd = (
                float(responsibility_mode_tvd(lc["draws"], tgt.name, weights=lc["weights"]))
                if tgt.name in ("gmm_4mode_10d", "student_t_mix_10d")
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
                    "log_z_ref": 0.0,
                    "abs_log_z_err": _fmt_opt(abs(lc["log_z_hat"] - 0.0), 5),
                    "sw1": _fmt_opt(lc_sw1, 5),
                    "mode_tvd": _fmt_opt(lc_tvd, 5),
                    "ess_ratio": _fmt_opt(lc["ess_ratio"], 5),
                    "pareto_khat": _fmt_opt(lc["pareto_khat"], 4),
                    "pareto_khat_status": lc["pareto_khat_status"],
                    "rms_mean_z": "",
                    "max_mean_z": "",
                    "rms_sd_rel_err": "",
                    "max_sd_rel_err": "",
                    "min_ess": "",
                    "max_rhat": "",
                    "divergences": "",
                    "smc_steps": "",
                    "smc_completed": "",
                    "wall_time_s": _fmt_opt(lc["wall_s"], 4),
                }
            )

            # 2. BlackJAX Adaptive Tempered SMC (WEIGHTED terminal empirical measure)
            smc = run_blackjax_adaptive_smc_weighted(
                tgt.log_prob,
                tgt.dim,
                jax.random.PRNGKey(3000 + seed),
                n_particles=512,
                n_mcmc_steps=5,
                prior_scale=2.5,
            )
            assert smc["completed"], f"SMC did not reach beta=1 on {tgt.name}: {smc['tempering_param']}"
            smc_sw1 = float(
                sliced_w1_distance(
                    smc["draws"], ref_samples[tgt.name], wx=smc["weights"], n_projections=64, seed=42 + seed
                )
            )
            smc_tvd = (
                float(responsibility_mode_tvd(smc["draws"], tgt.name, weights=smc["weights"]))
                if tgt.name in ("gmm_4mode_10d", "student_t_mix_10d")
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
                    "log_z_ref": 0.0,
                    "abs_log_z_err": _fmt_opt(abs(smc["log_z_hat"] - 0.0), 5),
                    "sw1": _fmt_opt(smc_sw1, 5),
                    "mode_tvd": _fmt_opt(smc_tvd, 5),
                    "ess_ratio": _fmt_opt(smc["ess_ratio"], 5),
                    "pareto_khat": "",
                    "pareto_khat_status": "",
                    "rms_mean_z": "",
                    "max_mean_z": "",
                    "rms_sd_rel_err": "",
                    "max_sd_rel_err": "",
                    "min_ess": "",
                    "max_rhat": "",
                    "divergences": "",
                    "smc_steps": int(smc["n_steps"]),
                    "smc_completed": bool(smc["completed"]),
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
            nuts_sw1 = float(
                sliced_w1_distance(
                    nuts_sub, ref_samples[tgt.name], n_projections=64, seed=42 + seed
                )
            )
            if tgt.name in ("gmm_4mode_10d", "student_t_mix_10d"):
                nuts_tvd = float(responsibility_mode_tvd(nuts_sub, tgt.name))
                assert tgt.mode_centers is not None
                nuts_chain_modes.setdefault(tgt.name, {})[f"seed_{seed}"] = _nuts_chain_mode_counts(
                    nuts["chains"], tgt.mode_centers
                )
            else:
                nuts_tvd = float("nan")
            rows.append(
                {
                    "suite": "analytical",
                    "target": tgt.name,
                    "dim": tgt.dim,
                    "method": "blackjax_nuts",
                    "method_label": "BlackJAX NUTS",
                    "seed": seed,
                    "log_z_hat": "",
                    "log_z_ref": 0.0,
                    "abs_log_z_err": "",
                    "sw1": _fmt_opt(nuts_sw1, 5),
                    "mode_tvd": _fmt_opt(nuts_tvd, 5),
                    "ess_ratio": "",
                    "pareto_khat": "",
                    "pareto_khat_status": "",
                    "rms_mean_z": "",
                    "max_mean_z": "",
                    "rms_sd_rel_err": "",
                    "max_sd_rel_err": "",
                    "min_ess": _fmt_opt(nuts["min_ess"], 1),
                    "max_rhat": _fmt_opt(nuts["max_rhat"], 3),
                    "divergences": int(nuts["divergences"]),
                    "smc_steps": "",
                    "smc_completed": "",
                    "wall_time_s": _fmt_opt(nuts["wall_s"], 4),
                }
            )

        for m in ("adaptive_levy_curl", "blackjax_smc", "blackjax_nuts"):
            sub = [r for r in rows if r["target"] == tgt.name and r["method"] == m]
            sw1_m = float(np.mean([r["sw1"] for r in sub]))
            lz_vals = [r["abs_log_z_err"] for r in sub if r["abs_log_z_err"] != ""]
            lz_str = f"|logZ err|={np.mean(lz_vals):.3f}" if lz_vals else "|logZ err|=N/A  "
            tvd_vals = [r["mode_tvd"] for r in sub if r["mode_tvd"] != ""]
            tvd_str = f", TVD={np.mean(tvd_vals):.3f}" if tvd_vals else ""
            kh_vals = [r["pareto_khat"] for r in sub if r["pareto_khat"] != ""]
            kh_str = f", k_hat={np.mean(kh_vals):.2f}" if kh_vals else ""
            wt_m = float(np.mean([r["wall_time_s"] for r in sub]))
            print(f"  {m:20s} | SW1={sw1_m:6.2f} | {lz_str}{tvd_str}{kh_str} | {wt_m:.2f}s", flush=True)

    print("\n=== Suite B: Domain-Matched posteriordb Validation ===", flush=True)
    laplace_gauss_cfg = dict(
        LAPLACE_BRIDGE_COMMON,
        levy_alpha=2.0,
        use_dynamic_alpha=False,
        use_curl=False,
    )
    laplace_lc_cfg = dict(
        LAPLACE_BRIDGE_COMMON,
        use_dynamic_alpha=True,
        alpha_start=1.45,
        alpha_end_light=2.0,
        alpha_end_heavy=1.65,
        use_curl=True,
    )
    laplace_seeds = [0, 1, 2, 3]
    laplace_rows: list[dict[str, Any]] = []

    for name in pdb_names:
        model = load_posteriordb_model(name)
        lz_ref = quad_log_z.get(name, None)
        print(f"\nModel: {model.name} ({model.posteriordb_id}, d={model.dim})", flush=True)
        for seed in seeds:
            # 1. Adaptive Lévy-Curl + WFR (unpreconditioned origin-centered)
            lc = _run_adaptive_lc(model.log_prob, model.dim, seed=seed, n_exec=n_exec)
            lc_score = score_against_posteriordb(lc["draws"], model, weights=lc["weights"])
            lc_abs_err = abs(lc["log_z_hat"] - lz_ref) if lz_ref is not None else None
            rows.append(
                {
                    "suite": "posteriordb",
                    "target": model.name,
                    "dim": model.dim,
                    "method": "adaptive_levy_curl",
                    "method_label": "Adaptive Lévy-Curl",
                    "seed": seed,
                    "log_z_hat": _fmt_opt(lc["log_z_hat"], 5),
                    "log_z_ref": _fmt_opt(lz_ref, 6),
                    "abs_log_z_err": _fmt_opt(lc_abs_err, 5),
                    "sw1": "",
                    "mode_tvd": "",
                    "ess_ratio": _fmt_opt(lc["ess_ratio"], 5),
                    "pareto_khat": _fmt_opt(lc["pareto_khat"], 4),
                    "pareto_khat_status": lc["pareto_khat_status"],
                    "rms_mean_z": _fmt_opt(lc_score["rms_mean_z"], 4),
                    "max_mean_z": _fmt_opt(lc_score["max_mean_z"], 4),
                    "rms_sd_rel_err": _fmt_opt(lc_score["rms_sd_rel_err"], 4),
                    "max_sd_rel_err": _fmt_opt(lc_score["max_sd_rel_err"], 4),
                    "min_ess": "",
                    "max_rhat": "",
                    "divergences": "",
                    "smc_steps": "",
                    "smc_completed": "",
                    "wall_time_s": _fmt_opt(lc["wall_s"], 4),
                }
            )

            # 2. BlackJAX Adaptive Tempered SMC (WEIGHTED terminal empirical measure!)
            smc = run_blackjax_adaptive_smc_weighted(
                model.log_prob,
                model.dim,
                jax.random.PRNGKey(3000 + seed),
                n_particles=512,
                n_mcmc_steps=5,
                prior_scale=2.5,
            )
            assert smc["completed"], f"SMC did not reach beta=1 on {model.name}: {smc['tempering_param']}"
            smc_score = score_against_posteriordb(smc["draws"], model, weights=smc["weights"])
            smc_abs_err = abs(smc["log_z_hat"] - lz_ref) if lz_ref is not None else None
            rows.append(
                {
                    "suite": "posteriordb",
                    "target": model.name,
                    "dim": model.dim,
                    "method": "blackjax_smc",
                    "method_label": "BlackJAX Adaptive SMC",
                    "seed": seed,
                    "log_z_hat": _fmt_opt(smc["log_z_hat"], 5),
                    "log_z_ref": _fmt_opt(lz_ref, 6),
                    "abs_log_z_err": _fmt_opt(smc_abs_err, 5),
                    "sw1": "",
                    "mode_tvd": "",
                    "ess_ratio": _fmt_opt(smc["ess_ratio"], 5),
                    "pareto_khat": "",
                    "pareto_khat_status": "",
                    "rms_mean_z": _fmt_opt(smc_score["rms_mean_z"], 4),
                    "max_mean_z": _fmt_opt(smc_score["max_mean_z"], 4),
                    "rms_sd_rel_err": _fmt_opt(smc_score["rms_sd_rel_err"], 4),
                    "max_sd_rel_err": _fmt_opt(smc_score["max_sd_rel_err"], 4),
                    "min_ess": "",
                    "max_rhat": "",
                    "divergences": "",
                    "smc_steps": int(smc["n_steps"]),
                    "smc_completed": bool(smc["completed"]),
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
                    "log_z_ref": _fmt_opt(lz_ref, 6),
                    "abs_log_z_err": "",
                    "sw1": "",
                    "mode_tvd": "",
                    "ess_ratio": "",
                    "pareto_khat": "",
                    "pareto_khat_status": "",
                    "rms_mean_z": _fmt_opt(nuts_score["rms_mean_z"], 4),
                    "max_mean_z": _fmt_opt(nuts_score["max_mean_z"], 4),
                    "rms_sd_rel_err": _fmt_opt(nuts_score["rms_sd_rel_err"], 4),
                    "max_sd_rel_err": _fmt_opt(nuts_score["max_sd_rel_err"], 4),
                    "min_ess": _fmt_opt(nuts["min_ess"], 1),
                    "max_rhat": _fmt_opt(nuts["max_rhat"], 3),
                    "divergences": int(nuts["divergences"]),
                    "smc_steps": "",
                    "smc_completed": "",
                    "wall_time_s": _fmt_opt(nuts["wall_s"], 4),
                }
            )

        # 4. Frozen Phase-1 Laplace Affine Preconditioning controls (4 seeds; seed 0 also in Suite B)
        for seed in laplace_seeds:
            for m_key, m_label, run_res in [
                (
                    "laplace_t5_is",
                    "Laplace t5 IS (K=0)",
                    _run_laplace_t_is(model.log_prob, model.dim, seed=seed, df=5.0, n_exec=n_exec),
                ),
                (
                    "laplace_adaptive_gauss",
                    "Laplace + Adapt. Gauss",
                    _run_adaptive_lc(
                        model.log_prob, model.dim, seed=seed, n_exec=n_exec, cfg=laplace_gauss_cfg
                    ),
                ),
                (
                    "laplace_adaptive_levy_curl",
                    "Laplace + Lévy-Curl",
                    _run_adaptive_lc(
                        model.log_prob, model.dim, seed=seed, n_exec=n_exec, cfg=laplace_lc_cfg
                    ),
                ),
            ]:
                sc = score_against_posteriordb(run_res["draws"], model, weights=run_res["weights"])
                abs_err = abs(run_res["log_z_hat"] - lz_ref) if lz_ref is not None else None
                row_entry = {
                    "suite": "posteriordb",
                    "target": model.name,
                    "dim": model.dim,
                    "method": m_key,
                    "method_label": m_label,
                    "seed": seed,
                    "log_z_hat": _fmt_opt(run_res["log_z_hat"], 5),
                    "log_z_ref": _fmt_opt(lz_ref, 6),
                    "abs_log_z_err": _fmt_opt(abs_err, 5),
                    "sw1": "",
                    "mode_tvd": "",
                    "ess_ratio": _fmt_opt(run_res["ess_ratio"], 5),
                    "pareto_khat": _fmt_opt(run_res["pareto_khat"], 4),
                    "pareto_khat_status": run_res["pareto_khat_status"],
                    "rms_mean_z": _fmt_opt(sc["rms_mean_z"], 4),
                    "max_mean_z": _fmt_opt(sc["max_mean_z"], 4),
                    "rms_sd_rel_err": _fmt_opt(sc["rms_sd_rel_err"], 4),
                    "max_sd_rel_err": _fmt_opt(sc["max_sd_rel_err"], 4),
                    "min_ess": "",
                    "max_rhat": "",
                    "divergences": "",
                    "smc_steps": "",
                    "smc_completed": "",
                    "wall_time_s": _fmt_opt(run_res["wall_s"], 4),
                }
                laplace_rows.append(row_entry)
                if seed in seeds:
                    rows.append(row_entry)

        for m in (
            "adaptive_levy_curl",
            "laplace_t5_is",
            "laplace_adaptive_gauss",
            "laplace_adaptive_levy_curl",
            "blackjax_smc",
            "blackjax_nuts",
        ):
            sub = [r for r in rows if r["target"] == model.name and r["method"] == m]
            mz = float(np.mean([r["rms_mean_z"] for r in sub]))
            sr = float(np.mean([r["rms_sd_rel_err"] for r in sub]))
            lz_vals = [r["log_z_hat"] for r in sub if r["log_z_hat"] != ""]
            lz_str = f"logZ={np.mean(lz_vals):.2f}" if lz_vals else "logZ=N/A"
            kh_vals = [r["pareto_khat"] for r in sub if r["pareto_khat"] != ""]
            kh_str = f", k_hat={np.mean(kh_vals):.2f}" if kh_vals else ""
            wt_m = float(np.mean([r["wall_time_s"] for r in sub]))
            print(
                f"  {m:26s} | RMS mean-z={mz:.3f} | RMS sd-err={sr:.3f} | {lz_str}{kh_str} | {wt_m:.2f}s",
                flush=True,
            )

    print("\n=== Suite C: Exact Finite-K Unbiasedness Check on blr (64 reps x N=64) ===", flush=True)
    blr_model = load_posteriordb_model("blr")
    blr_unbiasedness = _verify_finite_k_unbiasedness_blr(
        blr_model, quad_log_z["blr"], n_reps=64, n_particles=64
    )
    print(f"  blr unbiasedness: {blr_unbiasedness}", flush=True)

    total_wall = time.perf_counter() - t_start
    summary: dict[str, Any] = {
        "config": {
            "seeds": seeds,
            "laplace_seeds": laplace_seeds,
            "n_exec_particles": n_exec,
            "smc_particles": 512,
            "smc_mcmc_steps": 5,
            "nuts_warmup": 300,
            "nuts_samples": 400,
            "nuts_chains": 4,
            "jax_version": jax.__version__,
            "device": str(jax.devices()[0]),
            "x64_enabled": bool(jax.config.jax_enable_x64),
            "total_wall_time_s": round(total_wall, 3),
        },
        "exact_quadrature_log_z": {k: round(v, 6) for k, v in quad_log_z.items()},
        "nuts_chain_modes": nuts_chain_modes,
        "blr_unbiasedness": blr_unbiasedness,
        "rows": rows,
        "laplace_posteriordb_rows": laplace_rows,
    }

    csv_path = PAPER_DIR / "results" / "sota_posteriordb.csv"
    laplace_csv_path = PAPER_DIR / "results" / "laplace_posteriordb.csv"
    json_path = PAPER_DIR / "results" / "sota_posteriordb.json"
    write_results_csv(rows, csv_path)
    write_results_csv(laplace_rows, laplace_csv_path)
    write_results_json(summary, json_path)
    print(f"\nWrote {csv_path}, {laplace_csv_path}, and {json_path} in {total_wall:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
