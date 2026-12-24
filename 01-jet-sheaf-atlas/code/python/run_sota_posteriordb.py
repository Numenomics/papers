"""SOTA reference-point (BlackJAX NUTS & Multi-Path Pathfinder) and posteriordb validation.

Evaluates Jet-Sheaf Atlas (PoU & MIS) alongside BlackJAX window-adapted NUTS and
BlackJAX Multi-Path Pathfinder on:
  1. Key analytical benchmarks (exact log Z = 0, exact reference draws):
     - student_t_10d
     - gmm_4mode_10d
     - neals_funnel_10d
  2. Domain-matched posteriordb models (scored against posteriordb reference loc/scale):
     - blr
     - low_dim_gauss_mix
     - eight_schools_noncentered
     - eight_schools_centered

Outputs:
  - results/sota_posteriordb.csv
  - results/sota_posteriordb.json
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy

jax.config.update("jax_enable_x64", True)

PAPER_DIR = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_DIR.parent / "shared" / "python"
sys.path.insert(0, str(SHARED_PY))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_bridge import ensure_harlequin_on_path, write_results_csv, write_results_json
from sota_and_posteriordb import (
    load_posteriordb_model,
    run_blackjax_multipathfinder,
    run_blackjax_nuts,
    score_against_posteriordb,
)

ensure_harlequin_on_path()

from shared.metrics import is_ess, mode_weight_tvd, pareto_khat, sliced_wasserstein_distance
from shared.targets import get_target

import jet_sheaf_atlas as jsa

ANALYTICAL_TARGETS = [
    "student_t_10d",
    "gmm_4mode_10d",
    "neals_funnel_10d",
]

POSTERIORDB_MODELS = [
    "blr",
    "low_dim_gauss_mix",
    "eight_schools_noncentered",
    "eight_schools_centered",
]

SEEDS = [0, 1, 2]
N_PILOT_RAYS = 32
TOTAL_RAYS = 256
N_RADIAL_PAIRS = 2          # 256 * 4 = 1,024 exact draws
N_REF_SAMPLES = 4000
PF_NUM_PATHS = 8
PF_NUM_SAMPLES = 1024
NUTS_WARMUP = 250
NUTS_SAMPLES = 300
NUTS_CHAINS = 4             # 4 * 300 = 1,200 posterior draws


def _systematic_resample(
    draws: np.ndarray,
    log_w_norm: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(draws)
    w = np.exp(log_w_norm - np.max(log_w_norm))
    w /= np.sum(w)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u = (rng.random() + np.arange(n)) / n
    idx = np.clip(np.searchsorted(cdf, u), 0, n - 1)
    return draws[idx]


def _weights_from_log_w(log_w_norm: np.ndarray) -> np.ndarray:
    w = np.exp(log_w_norm - np.max(log_w_norm))
    return w / np.sum(w)


def _git_rev_parse(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _safe_khat(log_w_norm: np.ndarray) -> tuple[float, int]:
    k = pareto_khat(log_w_norm)
    if np.isfinite(k):
        return float(k), 0
    return float("nan"), 1


def _run_jet_sheaf_pair(
    log_prob_fn,
    dim: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Stage 0 + Stage 1 once, then Phase 2 PoU and MIS with matched keys."""
    root_key = jax.random.PRNGKey(seed * 101 + 7)
    k_disc, k_plan, k_exec = jax.random.split(root_key, 3)

    t0 = time.perf_counter()
    mus, Ls = jsa.discover_charts(log_prob_fn, dim, k_disc, n_starts=32)
    atlas = jsa.plan_atlas(
        log_prob_fn,
        mus,
        Ls,
        k_plan,
        n_pilot_rays=N_PILOT_RAYS,
        n_radial_pairs=N_RADIAL_PAIRS,
        use_acg=True,
        holonomy_split=True,
        ridge_spawn=True,
        use_rqmc=True,
        enable_curved=True,
    )
    t_plan = time.perf_counter() - t0

    t_p0 = time.perf_counter()
    draws_pou, lw_pou, lz_pou, diag_pou = jsa.execute_frozen_atlas(
        log_prob_fn,
        atlas,
        k_exec,
        total_rays=TOTAL_RAYS,
        n_radial_pairs=N_RADIAL_PAIRS,
        use_balance_heuristic=False,
        use_rqmc=True,
    )
    jax.block_until_ready(draws_pou)
    t_pou = time.perf_counter() - t_p0

    pou_out = {
        "draws": np.asarray(draws_pou, dtype=np.float64),
        "log_w_norm": np.asarray(lw_pou, dtype=np.float64),
        "log_z_hat": float(lz_pou),
        "n_charts": int(diag_pou["n_charts"]),
        "wall_time_sec": float(t_plan + t_pou),
        "exec_time_sec": float(t_pou),
    }

    if int(atlas.mus.shape[0]) == 1:
        # For M=1, rho_1 == 1 and pi_1 == 1, so w_MIS == w_PoU identically.
        mis_out = dict(pou_out)
        return pou_out, mis_out

    t_m0 = time.perf_counter()
    draws_mis, lw_mis, lz_mis, diag_mis = jsa.execute_frozen_atlas(
        log_prob_fn,
        atlas,
        k_exec,
        total_rays=TOTAL_RAYS,
        n_radial_pairs=N_RADIAL_PAIRS,
        use_balance_heuristic=True,
        use_rqmc=True,
    )
    jax.block_until_ready(draws_mis)
    t_mis = time.perf_counter() - t_m0

    mis_out = {
        "draws": np.asarray(draws_mis, dtype=np.float64),
        "log_w_norm": np.asarray(lw_mis, dtype=np.float64),
        "log_z_hat": float(lz_mis),
        "n_charts": int(diag_mis["n_charts"]),
        "wall_time_sec": float(t_plan + t_mis),
        "exec_time_sec": float(t_mis),
    }
    return pou_out, mis_out


def main() -> None:
    t_global = time.perf_counter()
    rows: list[dict[str, Any]] = []

    print(
        f"{'Suite':11s} {'Target':26s} {'Method':24s} {'Seed':>4s} "
        f"{'ESS%':>6s} {'|dlogZ|':>8s} {'SWD/RMSz':>8s} {'TVD/SDer':>8s} "
        f"{'khat/Rh':>7s} {'Wall':>6s}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Part 1: Analytical benchmarks (exact log Z = 0, exact reference draws)
    # -------------------------------------------------------------------------
    for tname in ANALYTICAL_TARGETS:
        target = get_target(tname)
        assert target.exact_sample is not None
        ref_samples = np.asarray(
            target.exact_sample(jax.random.PRNGKey(7777), N_REF_SAMPLES),
            dtype=np.float64,
        )

        for seed in SEEDS:
            # 1 & 2. Jet-Sheaf (PoU) and Jet-Sheaf (MIS)
            pou_out, mis_out = _run_jet_sheaf_pair(target.log_prob, target.dim, seed)
            for method, out in [("jet_sheaf_pou", pou_out), ("jet_sheaf_mis", mis_out)]:
                # Use independent per-method RNG matching run_bench.py (10_000 + seed)
                rng_method = np.random.default_rng(10_000 + seed)
                draws = out["draws"]
                lw = out["log_w_norm"]
                ess_val = is_ess(lw)
                khat, khat_failed = _safe_khat(lw)
                resampled = _systematic_resample(draws, lw, rng_method)
                swd = sliced_wasserstein_distance(resampled, ref_samples, n_projections=128, seed=seed)
                tvd = (
                    mode_weight_tvd(resampled, target.mode_centers, target.true_weights)
                    if target.mode_centers is not None and target.true_weights is not None
                    else float("nan")
                )
                rows.append({
                    "suite": "analytical",
                    "target": tname,
                    "dim": target.dim,
                    "method": method,
                    "seed": seed,
                    "n_draws": len(draws),
                    "n_charts": out["n_charts"],
                    "ess": float(ess_val),
                    "ess_ratio": float(ess_val / len(draws)),
                    "log_z_hat": float(out["log_z_hat"]),
                    "log_z_abs_err": float(abs(out["log_z_hat"])),
                    "swd": float(swd),
                    "mode_tvd": float(tvd),
                    "pareto_khat": float(khat),
                    "khat_failed": int(khat_failed),
                    "rms_mean_z": float("nan"),
                    "max_mean_z": float("nan"),
                    "rms_sd_rel_err": float("nan"),
                    "max_sd_rel_err": float("nan"),
                    "max_rhat": float("nan"),
                    "divergences": float("nan"),
                    "wall_time_sec": out["wall_time_sec"],
                })

            # 3. BlackJAX Multi-Path Pathfinder
            pf_key = jax.random.PRNGKey(seed * 313 + 19)
            pf_out = run_blackjax_multipathfinder(
                target.log_prob,
                target.dim,
                pf_key,
                num_paths=PF_NUM_PATHS,
                num_samples=PF_NUM_SAMPLES,
                init_scale=1.5 if tname == "gmm_4mode_10d" else 1.0,
            )
            pf_draws = pf_out["draws"]
            pf_lw = pf_out["log_w_norm"]
            pf_ess = is_ess(pf_lw) if np.isfinite(pf_out["log_z_hat"]) else 0.0
            pf_khat, pf_khat_failed = _safe_khat(pf_lw) if np.isfinite(pf_out["log_z_hat"]) else (float("nan"), 1)
            if np.isfinite(pf_out["log_z_hat"]) and len(pf_draws) >= 8:
                rng_pf = np.random.default_rng(10_000 + seed)
                pf_res = _systematic_resample(pf_draws, pf_lw, rng_pf)
                pf_swd = sliced_wasserstein_distance(pf_res, ref_samples, n_projections=128, seed=seed)
                pf_tvd = (
                    mode_weight_tvd(pf_res, target.mode_centers, target.true_weights)
                    if target.mode_centers is not None and target.true_weights is not None
                    else float("nan")
                )
            else:
                pf_swd = float("nan")
                pf_tvd = float("nan")
            rows.append({
                "suite": "analytical",
                "target": tname,
                "dim": target.dim,
                "method": "blackjax_multipathfinder",
                "seed": seed,
                "n_draws": len(pf_draws),
                "n_charts": PF_NUM_PATHS,
                "ess": float(pf_ess),
                "ess_ratio": float(pf_ess / max(len(pf_draws), 1)),
                "log_z_hat": float(pf_out["log_z_hat"]),
                "log_z_abs_err": float(abs(pf_out["log_z_hat"])) if np.isfinite(pf_out["log_z_hat"]) else float("nan"),
                "swd": float(pf_swd),
                "mode_tvd": float(pf_tvd),
                "pareto_khat": float(pf_khat),
                "khat_failed": int(pf_khat_failed),
                "rms_mean_z": float("nan"),
                "max_mean_z": float("nan"),
                "rms_sd_rel_err": float("nan"),
                "max_sd_rel_err": float("nan"),
                "max_rhat": float("nan"),
                "divergences": float("nan"),
                "wall_time_sec": float(pf_out["wall_s"]),
            })

            # 4. BlackJAX Window-Adapted NUTS
            nuts_key = jax.random.PRNGKey(seed * 509 + 29)
            nuts_out = run_blackjax_nuts(
                target.log_prob,
                target.dim,
                nuts_key,
                n_warmup=NUTS_WARMUP,
                n_samples=NUTS_SAMPLES,
                n_chains=NUTS_CHAINS,
                init_scale=1.5 if tname == "gmm_4mode_10d" else 0.5,
            )
            nuts_draws = nuts_out["draws"]
            nuts_swd = sliced_wasserstein_distance(nuts_draws, ref_samples, n_projections=128, seed=seed)
            nuts_tvd = (
                mode_weight_tvd(nuts_draws, target.mode_centers, target.true_weights)
                if target.mode_centers is not None and target.true_weights is not None
                else float("nan")
            )
            rows.append({
                "suite": "analytical",
                "target": tname,
                "dim": target.dim,
                "method": "blackjax_nuts",
                "seed": seed,
                "n_draws": len(nuts_draws),
                "n_charts": NUTS_CHAINS,
                "ess": float(nuts_out["min_ess"]),
                "ess_ratio": float(nuts_out["min_ess"] / len(nuts_draws)),
                "log_z_hat": float("nan"),
                "log_z_abs_err": float("nan"),
                "swd": float(nuts_swd),
                "mode_tvd": float(nuts_tvd),
                "pareto_khat": float("nan"),
                "khat_failed": 0,
                "rms_mean_z": float("nan"),
                "max_mean_z": float("nan"),
                "rms_sd_rel_err": float("nan"),
                "max_sd_rel_err": float("nan"),
                "max_rhat": float(nuts_out["max_rhat"]),
                "divergences": float(nuts_out["divergences"]),
                "wall_time_sec": float(nuts_out["wall_s"]),
            })

            for r in rows[-4:]:
                lz_s = f"{r['log_z_abs_err']:8.4f}" if np.isfinite(r["log_z_abs_err"]) else "      --"
                tvd_s = f"{r['mode_tvd']:8.3f}" if np.isfinite(r["mode_tvd"]) else "      --"
                diag_s = (
                    f"{r['pareto_khat']:7.2f}"
                    if np.isfinite(r["pareto_khat"])
                    else f"{r['max_rhat']:7.2f}"
                )
                print(
                    f"{r['suite']:11s} {r['target']:26s} {r['method']:24s} {r['seed']:4d} "
                    f"{100.0 * r['ess_ratio']:5.1f}% {lz_s} {r['swd']:8.3f} {tvd_s} "
                    f"{diag_s} {r['wall_time_sec']:5.2f}s",
                    flush=True,
                )

    # -------------------------------------------------------------------------
    # Part 2: Domain-matched posteriordb validation
    # -------------------------------------------------------------------------
    for mname in POSTERIORDB_MODELS:
        model = load_posteriordb_model(mname)

        for seed in SEEDS:
            # 1 & 2. Jet-Sheaf (PoU) and Jet-Sheaf (MIS)
            pou_out, mis_out = _run_jet_sheaf_pair(model.log_prob, model.dim, seed)
            for method, out in [("jet_sheaf_pou", pou_out), ("jet_sheaf_mis", mis_out)]:
                draws = out["draws"]
                lw = out["log_w_norm"]
                w = _weights_from_log_w(lw)
                ess_val = is_ess(lw)
                khat, khat_failed = _safe_khat(lw)
                scores = score_against_posteriordb(draws, model, weights=w)
                rows.append({
                    "suite": "posteriordb",
                    "target": mname,
                    "dim": model.dim,
                    "method": method,
                    "seed": seed,
                    "n_draws": len(draws),
                    "n_charts": out["n_charts"],
                    "ess": float(ess_val),
                    "ess_ratio": float(ess_val / len(draws)),
                    "log_z_hat": float(out["log_z_hat"]),
                    "log_z_abs_err": float("nan"),
                    "swd": float("nan"),
                    "mode_tvd": float("nan"),
                    "pareto_khat": float(khat),
                    "khat_failed": int(khat_failed),
                    "rms_mean_z": float(scores["rms_mean_z"]),
                    "max_mean_z": float(scores["max_mean_z"]),
                    "rms_sd_rel_err": float(scores["rms_sd_rel_err"]),
                    "max_sd_rel_err": float(scores["max_sd_rel_err"]),
                    "max_rhat": float("nan"),
                    "divergences": float("nan"),
                    "wall_time_sec": out["wall_time_sec"],
                })

            # 3. BlackJAX Multi-Path Pathfinder
            pf_key = jax.random.PRNGKey(seed * 313 + 19)
            pf_out = run_blackjax_multipathfinder(
                model.log_prob,
                model.dim,
                pf_key,
                num_paths=PF_NUM_PATHS,
                num_samples=PF_NUM_SAMPLES,
                init_scale=1.0,
            )
            pf_draws = pf_out["draws"]
            pf_lw = pf_out["log_w_norm"]
            if np.isfinite(pf_out["log_z_hat"]) and len(pf_draws) >= 8:
                pf_w = _weights_from_log_w(pf_lw)
                pf_ess = is_ess(pf_lw)
                pf_khat, pf_khat_failed = _safe_khat(pf_lw)
                pf_scores = score_against_posteriordb(pf_draws, model, weights=pf_w)
            else:
                pf_ess = 0.0
                pf_khat, pf_khat_failed = float("nan"), 1
                pf_scores = {
                    "rms_mean_z": float("nan"),
                    "max_mean_z": float("nan"),
                    "rms_sd_rel_err": float("nan"),
                    "max_sd_rel_err": float("nan"),
                }
            rows.append({
                "suite": "posteriordb",
                "target": mname,
                "dim": model.dim,
                "method": "blackjax_multipathfinder",
                "seed": seed,
                "n_draws": len(pf_draws),
                "n_charts": PF_NUM_PATHS,
                "ess": float(pf_ess),
                "ess_ratio": float(pf_ess / max(len(pf_draws), 1)),
                "log_z_hat": float(pf_out["log_z_hat"]),
                "log_z_abs_err": float("nan"),
                "swd": float("nan"),
                "mode_tvd": float("nan"),
                "pareto_khat": float(pf_khat),
                "khat_failed": int(pf_khat_failed),
                "rms_mean_z": float(pf_scores["rms_mean_z"]),
                "max_mean_z": float(pf_scores["max_mean_z"]),
                "rms_sd_rel_err": float(pf_scores["rms_sd_rel_err"]),
                "max_sd_rel_err": float(pf_scores["max_sd_rel_err"]),
                "max_rhat": float("nan"),
                "divergences": float("nan"),
                "wall_time_sec": float(pf_out["wall_s"]),
            })

            # 4. BlackJAX Window-Adapted NUTS
            nuts_key = jax.random.PRNGKey(seed * 509 + 29)
            nuts_out = run_blackjax_nuts(
                model.log_prob,
                model.dim,
                nuts_key,
                n_warmup=NUTS_WARMUP,
                n_samples=NUTS_SAMPLES,
                n_chains=NUTS_CHAINS,
                init_scale=0.5,
            )
            nuts_scores = score_against_posteriordb(nuts_out["draws"], model, weights=None)
            rows.append({
                "suite": "posteriordb",
                "target": mname,
                "dim": model.dim,
                "method": "blackjax_nuts",
                "seed": seed,
                "n_draws": len(nuts_out["draws"]),
                "n_charts": NUTS_CHAINS,
                "ess": float(nuts_out["min_ess"]),
                "ess_ratio": float(nuts_out["min_ess"] / len(nuts_out["draws"])),
                "log_z_hat": float("nan"),
                "log_z_abs_err": float("nan"),
                "swd": float("nan"),
                "mode_tvd": float("nan"),
                "pareto_khat": float("nan"),
                "khat_failed": 0,
                "rms_mean_z": float(nuts_scores["rms_mean_z"]),
                "max_mean_z": float(nuts_scores["max_mean_z"]),
                "rms_sd_rel_err": float(nuts_scores["rms_sd_rel_err"]),
                "max_sd_rel_err": float(nuts_scores["max_sd_rel_err"]),
                "max_rhat": float(nuts_out["max_rhat"]),
                "divergences": float(nuts_out["divergences"]),
                "wall_time_sec": float(nuts_out["wall_s"]),
            })

            for r in rows[-4:]:
                diag_s = (
                    f"{r['pareto_khat']:7.2f}"
                    if np.isfinite(r["pareto_khat"])
                    else f"{r['max_rhat']:7.2f}"
                )
                print(
                    f"{r['suite']:11s} {r['target']:26s} {r['method']:24s} {r['seed']:4d} "
                    f"{100.0 * r['ess_ratio']:5.1f}% {'--':>8s} {r['rms_mean_z']:8.3f} "
                    f"{r['rms_sd_rel_err']:8.3f} {diag_s} {r['wall_time_sec']:5.2f}s",
                    flush=True,
                )

    results_dir = PAPER_DIR / "results"
    csv_path = write_results_csv(rows, results_dir / "sota_posteriordb.csv")

    methods_list = [
        "jet_sheaf_pou",
        "jet_sheaf_mis",
        "blackjax_multipathfinder",
        "blackjax_nuts",
    ]
    all_targets = [( "analytical", t) for t in ANALYTICAL_TARGETS] + [
        ("posteriordb", m) for m in POSTERIORDB_MODELS
    ]

    summary: dict[str, Any] = {
        "config": {
            "analytical_targets": ANALYTICAL_TARGETS,
            "posteriordb_models": POSTERIORDB_MODELS,
            "seeds": SEEDS,
            "n_pilot_rays": N_PILOT_RAYS,
            "total_rays": TOTAL_RAYS,
            "n_radial_pairs": N_RADIAL_PAIRS,
            "pf_num_paths": PF_NUM_PATHS,
            "pf_num_samples": PF_NUM_SAMPLES,
            "nuts_warmup": NUTS_WARMUP,
            "nuts_samples": NUTS_SAMPLES,
            "nuts_chains": NUTS_CHAINS,
            "hess_min_eig": jsa.DEFAULT_HESS_MIN_EIG,
            "hess_max_eig": jsa.DEFAULT_HESS_MAX_EIG,
            "cov_jitter": jsa.DEFAULT_COV_JITTER,
            "git_commit": _git_rev_parse(PAPER_DIR.parent),
            "jax_version": jax.__version__,
            "scipy_version": scipy.__version__,
            "numpy_version": np.__version__,
            "total_wall_time_sec": round(time.perf_counter() - t_global, 2),
        },
        "aggregates": {},
    }

    metrics_keys = [
        "ess",
        "ess_ratio",
        "log_z_hat",
        "log_z_abs_err",
        "swd",
        "mode_tvd",
        "pareto_khat",
        "rms_mean_z",
        "max_mean_z",
        "rms_sd_rel_err",
        "max_sd_rel_err",
        "max_rhat",
        "divergences",
        "wall_time_sec",
    ]

    for suite, tname in all_targets:
        summary["aggregates"][tname] = {"suite": suite}
        for method in methods_list:
            sub = [r for r in rows if r["target"] == tname and r["method"] == method]
            agg_m: dict[str, Any] = {}
            for k in metrics_keys:
                vals = [r[k] for r in sub if np.isfinite(r[k])]
                if not vals:
                    agg_m[k] = {"mean": None, "sd": None}
                else:
                    agg_m[k] = {
                        "mean": float(np.mean(vals)),
                        "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    }
            summary["aggregates"][tname][method] = agg_m

    json_path = write_results_json(summary, results_dir / "sota_posteriordb.json")
    print(f"\nWrote {csv_path} ({len(rows)} rows) and {json_path} in {time.perf_counter() - t_global:.1f}s.")


if __name__ == "__main__":
    main()
