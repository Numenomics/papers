"""Benchmark suite for Paper 1: Jet-Sheaf Atlas.

Compares five exact-IS methods across six analytical benchmark targets
(all with exact log Z = 0 and analytical reference samplers) over 5 seeds:
  1. jet_sheaf_pou:          Jet-Sheaf Atlas (ACG + holonomy splitting + O(N) PoU)
  2. jet_sheaf_mis:          Jet-Sheaf Atlas (ACG + holonomy splitting + O(NM) MIS)
  3. jet_sheaf_iso_pou:      Ablation: Isotropic PoU (no ACG tilting, no holonomy split)
  4. flat_multipath_laplace: Multi-Path Pathfinder-style 1/M Laplace Gaussian IS
  5. single_origin_jet:      Single-Origin Radial Jet IS (M=1 ablation)

Outputs:
  - results/bench_results.csv
  - results/bench_summary.json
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
from jax.scipy.special import logsumexp

jax.config.update("jax_enable_x64", True)

# Wire shared bridges and local algorithm module
PAPER_DIR = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_DIR.parent / "shared" / "python"
sys.path.insert(0, str(SHARED_PY))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_bridge import ensure_harlequin_on_path, write_results_csv, write_results_json

ensure_harlequin_on_path()

from shared.metrics import is_ess, mode_weight_tvd, pareto_khat, sliced_wasserstein_distance
from shared.targets import Target, get_target

import jet_sheaf_atlas as jsa

TARGET_NAMES = [
    "student_t_10d",
    "gmm_4mode_10d",
    "gmm_8mode_20d",
    "ill_cond_gaussian_100d",
    "rosenbrock_10d",
    "neals_funnel_10d",
]

SEEDS = [0, 1, 2, 3, 4]
N_PILOT_RAYS = 32
TOTAL_RAYS = 256
N_RADIAL_PAIRS = 2          # 256 * 4 = 1,024 exact draws
N_REF_SAMPLES = 4000


def _systematic_resample(draws: np.ndarray, log_w_norm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling from normalized log-weights for distributional metrics."""
    n = len(draws)
    w = np.exp(log_w_norm - np.max(log_w_norm))
    w /= np.sum(w)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u = (rng.random() + np.arange(n)) / n
    idx = np.clip(np.searchsorted(cdf, u), 0, n - 1)
    return draws[idx]


def _run_flat_multipath_laplace(
    target: Target,
    mus: jax.Array,
    Ls: jax.Array,
    exec_key: jax.Array,
    n_draws: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Multi-Path Pathfinder-style 1/M extended-space Gaussian Laplace IS.

    Draws uniformly across the M discovered charts (1/M allocation) from
    q_k(theta) = N(mu_k, L_k L_k^T) and applies the extended-space weight
    w(k, theta) = p_tilde(theta) / q_k(theta), targeting p_tilde(theta, k) = (1/M) p_tilde(theta).
    """
    M, d = mus.shape
    L_invs = jax.vmap(jnp.linalg.inv)(Ls)
    log_det_Ls = jnp.sum(jnp.log(jnp.diagonal(Ls, axis1=-2, axis2=-1)), axis=-1)
    log_2pi = math.log(2.0 * math.pi)

    k_cat, k_z = jax.random.split(exec_key)
    # Stratified uniform 1/M allocation across charts
    base = n_draws // M
    rem = n_draws - base * M
    counts = [base + (1 if k < rem else 0) for k in range(M)]
    k_idx = jnp.asarray(
        np.concatenate([np.full(c, k, dtype=np.int32) for k, c in enumerate(counts)]),
        dtype=jnp.int32,
    )
    z = jax.random.normal(k_z, (n_draws, d), dtype=jnp.float64)
    draws = mus[k_idx] + jnp.einsum("nij,nj->ni", Ls[k_idx], z)
    # Exact Gaussian log q_k(theta) for the generating chart k
    log_q_k = -0.5 * jnp.sum(z**2, axis=-1) - log_det_Ls[k_idx] - 0.5 * d * log_2pi

    lp = jax.vmap(target.log_prob)(draws)
    # Extended-space 1/M weight: log( (1/M) p_tilde / ( (1/M) q_k ) ) = log_p - log_q_k
    log_w_raw = lp - log_q_k
    log_z_hat = float(logsumexp(log_w_raw) - jnp.log(n_draws))
    log_w_norm = log_w_raw - logsumexp(log_w_raw)
    return np.asarray(draws, dtype=np.float64), np.asarray(log_w_norm, dtype=np.float64), log_z_hat


def _evaluate_metrics(
    target: Target,
    draws: np.ndarray,
    log_w_norm: np.ndarray,
    log_z_hat: float,
    ref_samples: np.ndarray,
    seed: int,
) -> dict[str, float]:
    """Compute standardized IS and distributional metrics."""
    rng = np.random.default_rng(10_000 + seed)
    ess_val = is_ess(log_w_norm)
    ess_ratio = ess_val / len(draws)
    khat = pareto_khat(log_w_norm)
    resampled = _systematic_resample(draws, log_w_norm, rng)
    swd = sliced_wasserstein_distance(resampled, ref_samples, n_projections=128, seed=seed)

    if target.mode_centers is not None and target.true_weights is not None:
        tvd = mode_weight_tvd(resampled, target.mode_centers, target.true_weights)
    else:
        tvd = float("nan")

    return {
        "ess": float(ess_val),
        "ess_ratio": float(ess_ratio),
        "log_z_hat": float(log_z_hat),
        "log_z_abs_err": float(abs(log_z_hat)),  # exact log Z == 0 for all 6 targets
        "swd": float(swd),
        "mode_tvd": float(tvd),
        "pareto_khat": float(khat) if np.isfinite(khat) else 9.99,
    }


def _warmup_target(target: Target) -> None:
    """Trigger one-time XLA compilation for a target at exact benchmark shapes."""
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(999), 3)
    mus = jnp.zeros((2, target.dim), dtype=jnp.float64)
    Ls = jnp.broadcast_to(jnp.eye(target.dim, dtype=jnp.float64), (2, target.dim, target.dim))
    atlas = jsa.plan_atlas(
        target.log_prob,
        mus,
        Ls,
        k1,
        n_pilot_rays=N_PILOT_RAYS,
        n_radial_pairs=N_RADIAL_PAIRS,
        use_acg=False,
        holonomy_split=False,
        ridge_spawn=False,
        use_rqmc=False,
    )
    _ = jsa.execute_frozen_atlas(
        target.log_prob,
        atlas,
        k2,
        total_rays=TOTAL_RAYS,
        n_radial_pairs=N_RADIAL_PAIRS,
        use_balance_heuristic=False,
        use_rqmc=False,
    )


def main() -> None:
    t_global = time.perf_counter()
    rows: list[dict[str, Any]] = []

    print(
        f"{'Target':24s} {'Method':22s} {'Seed':>4s} {'M':>2s} "
        f"{'ESS%':>6s} {'|dlogZ|':>8s} {'SWD':>7s} {'TVD':>6s} {'khat':>6s} {'Hol':>6s} {'Time':>6s}",
        flush=True,
    )

    for tname in TARGET_NAMES:
        target = get_target(tname)
        assert target.exact_sample is not None
        ref_samples = np.asarray(target.exact_sample(jax.random.PRNGKey(7777), N_REF_SAMPLES), dtype=np.float64)

        _warmup_target(target)

        for seed in SEEDS:
            root_key = jax.random.PRNGKey(seed * 101 + 7)
            k_disc, k_plan, k_exec = jax.random.split(root_key, 3)

            # Stage 0: shared chart discovery (plan_key only)
            t_disc0 = time.perf_counter()
            mus, Ls = jsa.discover_charts(target.log_prob, target.dim, k_disc, n_starts=32)
            t_disc = time.perf_counter() - t_disc0

            # Stage 1 (Full): Ridge-chain spawning + Holonomy splitting + ACG tilting + RQMC + Cech sync
            t_plan0 = time.perf_counter()
            atlas = jsa.plan_atlas(
                target.log_prob,
                mus,
                Ls,
                k_plan,
                n_pilot_rays=N_PILOT_RAYS,
                n_radial_pairs=N_RADIAL_PAIRS,
                use_acg=True,
                holonomy_split=True,
                ridge_spawn=True,
                use_rqmc=True,
            )
            t_plan = time.perf_counter() - t_plan0

            # 1. Jet-Sheaf Atlas (Full: Ridge-Chain + ACG + holonomy split + RQMC + O(N) PoU)
            t_e0 = time.perf_counter()
            draws_pou, lw_pou, lz_pou, diag_pou = jsa.execute_frozen_atlas(
                target.log_prob,
                atlas,
                k_exec,
                total_rays=TOTAL_RAYS,
                n_radial_pairs=N_RADIAL_PAIRS,
                use_balance_heuristic=False,
                use_rqmc=True,
            )
            jax.block_until_ready(draws_pou)
            t_exec_pou = time.perf_counter() - t_e0
            m_pou = _evaluate_metrics(
                target, np.asarray(draws_pou), np.asarray(lw_pou), lz_pou, ref_samples, seed
            )
            rows.append({
                "target": tname,
                "dim": target.dim,
                "method": "jet_sheaf_pou",
                "seed": seed,
                "n_charts": int(diag_pou["n_charts"]),
                "n_holonomy_splits": int(diag_pou["n_holonomy_splits"]),
                "n_ridge_spawns": int(diag_pou["n_ridge_spawns"]),
                "n_nerve_edges": int(diag_pou["n_nerve_edges"]),
                "n_nerve_triangles": int(diag_pou["n_nerve_triangles"]),
                "nerve_holonomy": float(diag_pou["nerve_holonomy"]),
                "n_draws": int(diag_pou["n_draws"]),
                "wall_time_sec": float(t_disc + t_plan + t_exec_pou),
                "exec_time_sec": float(t_exec_pou),
                **m_pou,
            })

            # 2. Jet-Sheaf Atlas (Full: Ridge-Chain + ACG + holonomy split + RQMC + O(NM) Rao-Blackwell MIS)
            t_e0 = time.perf_counter()
            draws_mis, lw_mis, lz_mis, diag_mis = jsa.execute_frozen_atlas(
                target.log_prob,
                atlas,
                k_exec,
                total_rays=TOTAL_RAYS,
                n_radial_pairs=N_RADIAL_PAIRS,
                use_balance_heuristic=True,
                use_rqmc=True,
            )
            jax.block_until_ready(draws_mis)
            t_exec_mis = time.perf_counter() - t_e0
            m_mis = _evaluate_metrics(
                target, np.asarray(draws_mis), np.asarray(lw_mis), lz_mis, ref_samples, seed
            )
            rows.append({
                "target": tname,
                "dim": target.dim,
                "method": "jet_sheaf_mis",
                "seed": seed,
                "n_charts": int(diag_mis["n_charts"]),
                "n_holonomy_splits": int(diag_mis["n_holonomy_splits"]),
                "n_ridge_spawns": int(diag_mis["n_ridge_spawns"]),
                "n_nerve_edges": int(diag_mis["n_nerve_edges"]),
                "n_nerve_triangles": int(diag_mis["n_nerve_triangles"]),
                "nerve_holonomy": float(diag_mis["nerve_holonomy"]),
                "n_draws": int(diag_mis["n_draws"]),
                "wall_time_sec": float(t_disc + t_plan + t_exec_mis),
                "exec_time_sec": float(t_exec_mis),
                **m_mis,
            })

            # 3. Ablation: Isotropic PoU (no ridge spawn, no ACG, no holonomy split, no RQMC)
            t_iso0 = time.perf_counter()
            atlas_iso = jsa.plan_atlas(
                target.log_prob,
                mus,
                Ls,
                k_plan,
                n_pilot_rays=N_PILOT_RAYS,
                n_radial_pairs=N_RADIAL_PAIRS,
                use_acg=False,
                holonomy_split=False,
                ridge_spawn=False,
                use_rqmc=False,
            )
            t_plan_iso = time.perf_counter() - t_iso0
            t_e0 = time.perf_counter()
            draws_iso, lw_iso, lz_iso, diag_iso = jsa.execute_frozen_atlas(
                target.log_prob,
                atlas_iso,
                k_exec,
                total_rays=TOTAL_RAYS,
                n_radial_pairs=N_RADIAL_PAIRS,
                use_balance_heuristic=False,
                use_rqmc=False,
            )
            jax.block_until_ready(draws_iso)
            t_exec_iso = time.perf_counter() - t_e0
            m_iso = _evaluate_metrics(
                target, np.asarray(draws_iso), np.asarray(lw_iso), lz_iso, ref_samples, seed
            )
            rows.append({
                "target": tname,
                "dim": target.dim,
                "method": "jet_sheaf_iso_pou",
                "seed": seed,
                "n_charts": int(diag_iso["n_charts"]),
                "n_holonomy_splits": 0,
                "n_ridge_spawns": 0,
                "n_nerve_edges": int(diag_iso["n_nerve_edges"]),
                "n_nerve_triangles": int(diag_iso["n_nerve_triangles"]),
                "nerve_holonomy": float(diag_iso["nerve_holonomy"]),
                "n_draws": int(diag_iso["n_draws"]),
                "wall_time_sec": float(t_disc + t_plan_iso + t_exec_iso),
                "exec_time_sec": float(t_exec_iso),
                **m_iso,
            })

            # 4. Flat Multi-Path Laplace/Gaussian IS (1/M Pathfinder-style baseline)
            n_draws_matched = int(diag_pou["n_draws"])
            t_e0 = time.perf_counter()
            draws_mp, lw_mp, lz_mp = _run_flat_multipath_laplace(
                target, mus, Ls, k_exec, n_draws_matched
            )
            t_exec_mp = time.perf_counter() - t_e0
            m_mp = _evaluate_metrics(target, draws_mp, lw_mp, lz_mp, ref_samples, seed)
            rows.append({
                "target": tname,
                "dim": target.dim,
                "method": "flat_multipath_laplace",
                "seed": seed,
                "n_charts": int(mus.shape[0]),
                "n_holonomy_splits": 0,
                "n_ridge_spawns": 0,
                "n_nerve_edges": 0,
                "n_nerve_triangles": 0,
                "nerve_holonomy": float("nan"),
                "n_draws": n_draws_matched,
                "wall_time_sec": float(t_disc + t_exec_mp),
                "exec_time_sec": float(t_exec_mp),
                **m_mp,
            })

            # 5. Single-Origin Radial Jet IS (M=1 ablation without sheaf PoU)
            t_s0 = time.perf_counter()
            atlas_1 = jsa.plan_atlas(
                target.log_prob,
                mus[:1],
                Ls[:1],
                k_plan,
                n_pilot_rays=N_PILOT_RAYS,
                n_radial_pairs=N_RADIAL_PAIRS,
                use_acg=False,
                holonomy_split=False,
                ridge_spawn=False,
                use_rqmc=False,
            )
            draws_s1, lw_s1, lz_s1, diag_s1 = jsa.execute_frozen_atlas(
                target.log_prob,
                atlas_1,
                k_exec,
                total_rays=TOTAL_RAYS,
                n_radial_pairs=N_RADIAL_PAIRS,
                use_balance_heuristic=False,
                use_rqmc=False,
            )
            jax.block_until_ready(draws_s1)
            t_s1 = time.perf_counter() - t_s0
            m_s1 = _evaluate_metrics(
                target, np.asarray(draws_s1), np.asarray(lw_s1), lz_s1, ref_samples, seed
            )
            rows.append({
                "target": tname,
                "dim": target.dim,
                "method": "single_origin_jet",
                "seed": seed,
                "n_charts": 1,
                "n_holonomy_splits": 0,
                "n_ridge_spawns": 0,
                "n_nerve_edges": 0,
                "n_nerve_triangles": 0,
                "nerve_holonomy": 0.0,
                "n_draws": int(diag_s1["n_draws"]),
                "wall_time_sec": float(t_disc + t_s1),
                "exec_time_sec": float(t_s1),
                **m_s1,
            })

            for r in rows[-5:]:
                tvd_s = f"{r['mode_tvd']:.3f}" if np.isfinite(r["mode_tvd"]) else "   -- "
                hol_s = f"{r['nerve_holonomy']:.2f}" if np.isfinite(r["nerve_holonomy"]) else "  -- "
                print(
                    f"{r['target']:24s} {r['method']:22s} {r['seed']:4d} {r['n_charts']:2d} "
                    f"{100.0 * r['ess_ratio']:5.1f}% {r['log_z_abs_err']:8.4f} "
                    f"{r['swd']:7.3f} {tvd_s:>6s} {r['pareto_khat']:6.2f} {hol_s:>6s} {r['wall_time_sec']:5.2f}s",
                    flush=True,
                )

    # Save flat CSV and aggregated JSON summary
    results_dir = PAPER_DIR / "results"
    csv_path = write_results_csv(rows, results_dir / "bench_results.csv")

    summary: dict[str, Any] = {
        "config": {
            "targets": TARGET_NAMES,
            "seeds": SEEDS,
            "n_pilot_rays": N_PILOT_RAYS,
            "total_rays": TOTAL_RAYS,
            "n_radial_pairs": N_RADIAL_PAIRS,
            "n_ref_samples": N_REF_SAMPLES,
            "total_wall_time_sec": round(time.perf_counter() - t_global, 2),
        },
        "aggregates": {},
    }

    methods_list = [
        "jet_sheaf_pou",
        "jet_sheaf_mis",
        "jet_sheaf_iso_pou",
        "flat_multipath_laplace",
        "single_origin_jet",
    ]
    for tname in TARGET_NAMES:
        summary["aggregates"][tname] = {}
        for method in methods_list:
            sub = [r for r in rows if r["target"] == tname and r["method"] == method]
            def _mean_sd(key: str) -> dict[str, float | None]:
                vals = [r[key] for r in sub if np.isfinite(r[key])]
                if not vals:
                    return {"mean": None, "sd": None}
                return {
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                }

            summary["aggregates"][tname][method] = {
                "n_charts": _mean_sd("n_charts"),
                "n_holonomy_splits": _mean_sd("n_holonomy_splits"),
                "n_ridge_spawns": _mean_sd("n_ridge_spawns"),
                "ess_ratio": _mean_sd("ess_ratio"),
                "log_z_abs_err": _mean_sd("log_z_abs_err"),
                "swd": _mean_sd("swd"),
                "mode_tvd": _mean_sd("mode_tvd"),
                "pareto_khat": _mean_sd("pareto_khat"),
                "nerve_holonomy": _mean_sd("nerve_holonomy"),
                "wall_time_sec": _mean_sd("wall_time_sec"),
                "exec_time_sec": _mean_sd("exec_time_sec"),
            }

    json_path = write_results_json(summary, results_dir / "bench_summary.json")
    print(f"\nWrote {csv_path} ({len(rows)} rows) and {json_path} in {time.perf_counter() - t_global:.1f}s.")


if __name__ == "__main__":
    main()
