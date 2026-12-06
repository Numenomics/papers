"""Benchmark suite for Paper 1: Jet-Sheaf Atlas.

Compares seven exact-IS methods across six analytical benchmark targets
(all with exact log Z = 0 and analytical reference samplers) over 5 seeds:
  1. jet_sheaf_pou:          Jet-Sheaf Atlas (ACG + holonomy splitting + O(N) PoU)
  2. jet_sheaf_mis:          Jet-Sheaf Atlas (ACG + holonomy splitting + O(NM) MIS)
  3. jet_sheaf_iso_pou:      Ablation: Isotropic PoU (no ACG tilting, no holonomy split)
  4. flat_multipath_laplace: Multi-Path Pathfinder-style 1/M Laplace Gaussian IS
  5. gaussian_balance_mis:   Paired equal-allocation Gaussian mixture balance heuristic
  6. student_t_balance_mis:  Declared non-oracle Student-t (df=5) mixture balance heuristic
  7. single_origin_jet:      Single-Origin Radial Jet IS (M=1 ablation)

Outputs:
  - results/bench_results.csv
  - results/bench_summary.json
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy
from jax.scipy.special import gammaln, logsumexp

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
STUDENT_T_CONTROL_DF = 5.0  # matches atlas radial t_df=5.0 (non-oracle)


def _git_rev_parse(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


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
) -> tuple[np.ndarray, np.ndarray, float, jax.Array, jax.Array]:
    """Multi-Path Pathfinder-style 1/M extended-space Gaussian Laplace IS.

    Draws uniformly across the M discovered charts (1/M allocation) from
    q_k(theta) = N(mu_k, L_k L_k^T) and applies the extended-space weight
    w(k, theta) = p_tilde(theta) / q_k(theta), targeting p_tilde(theta, k) = (1/M) p_tilde(theta).
    Also returns (draws_jnp, lp_jnp) so the paired Gaussian balance control can score the exact same draws.
    """
    M, d = mus.shape
    log_det_Ls = jnp.sum(jnp.log(jnp.diagonal(Ls, axis1=-2, axis2=-1)), axis=-1)
    log_2pi = math.log(2.0 * math.pi)

    _, k_z = jax.random.split(exec_key)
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
    log_z_hat = logsumexp(log_w_raw) - jnp.log(n_draws)
    log_w_norm = log_w_raw - logsumexp(log_w_raw)
    jax.block_until_ready((draws, log_w_norm, log_z_hat))
    return (
        np.asarray(draws, dtype=np.float64),
        np.asarray(log_w_norm, dtype=np.float64),
        float(log_z_hat),
        draws,
        lp,
    )


def _run_gaussian_balance_mis(
    target: Target,
    mus: jax.Array,
    Ls: jax.Array,
    exec_key: jax.Array,
    n_draws: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Paired equal-allocation Gaussian mixture balance heuristic on the exact same draws."""
    M, d = mus.shape
    L_invs = jax.vmap(jnp.linalg.inv)(Ls)
    log_det_Ls = jnp.sum(jnp.log(jnp.diagonal(Ls, axis1=-2, axis2=-1)), axis=-1)
    log_2pi = math.log(2.0 * math.pi)

    _, k_z = jax.random.split(exec_key)
    base = n_draws // M
    rem = n_draws - base * M
    counts = [base + (1 if k < rem else 0) for k in range(M)]
    pis = jnp.asarray([c / n_draws for c in counts], dtype=jnp.float64)
    log_pis = jnp.log(pis)
    k_idx = jnp.asarray(
        np.concatenate([np.full(c, k, dtype=np.int32) for k, c in enumerate(counts)]),
        dtype=jnp.int32,
    )
    z = jax.random.normal(k_z, (n_draws, d), dtype=jnp.float64)
    draws = mus[k_idx] + jnp.einsum("nij,nj->ni", Ls[k_idx], z)

    # Closed-form mixture denominator log(sum_j pi_j N(theta; mu_j, L_j L_j^T))
    diffs = draws[:, None, :] - mus[None, :, :]          # (N, M, d)
    whitened = jnp.einsum("mij,nmj->nmi", L_invs, diffs)  # (N, M, d)
    maha_sq = jnp.sum(whitened**2, axis=-1)               # (N, M)
    log_q_all = -0.5 * maha_sq - log_det_Ls[None, :] - 0.5 * d * log_2pi
    log_q_mix = logsumexp(log_pis[None, :] + log_q_all, axis=-1)

    lp = jax.vmap(target.log_prob)(draws)
    log_w_raw = lp - log_q_mix
    log_z_hat = logsumexp(log_w_raw) - jnp.log(n_draws)
    log_w_norm = log_w_raw - logsumexp(log_w_raw)
    jax.block_until_ready((draws, log_w_norm, log_z_hat))
    return np.asarray(draws, dtype=np.float64), np.asarray(log_w_norm, dtype=np.float64), float(log_z_hat)


def _run_student_t_balance_mis(
    target: Target,
    mus: jax.Array,
    Ls: jax.Array,
    exec_key: jax.Array,
    n_draws: int,
    df: float = STUDENT_T_CONTROL_DF,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Declared non-oracle multivariate Student-t (df=5) mixture balance heuristic on Stage 0 charts."""
    M, d = mus.shape
    L_invs = jax.vmap(jnp.linalg.inv)(Ls)
    log_det_Ls = jnp.sum(jnp.log(jnp.diagonal(Ls, axis1=-2, axis2=-1)), axis=-1)
    c_t = gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * jnp.log(df * jnp.pi)

    k_g, k_chi = jax.random.split(exec_key)
    base = n_draws // M
    rem = n_draws - base * M
    counts = [base + (1 if k < rem else 0) for k in range(M)]
    pis = jnp.asarray([c / n_draws for c in counts], dtype=jnp.float64)
    log_pis = jnp.log(pis)
    k_idx = jnp.asarray(
        np.concatenate([np.full(c, k, dtype=np.int32) for k, c in enumerate(counts)]),
        dtype=jnp.int32,
    )
    g = jax.random.normal(k_g, (n_draws, d), dtype=jnp.float64)
    chi2 = 2.0 * jax.random.gamma(k_chi, 0.5 * df, shape=(n_draws, 1), dtype=jnp.float64)
    z_t = g / jnp.sqrt(chi2 / df)
    draws = mus[k_idx] + jnp.einsum("nij,nj->ni", Ls[k_idx], z_t)

    diffs = draws[:, None, :] - mus[None, :, :]          # (N, M, d)
    whitened = jnp.einsum("mij,nmj->nmi", L_invs, diffs)  # (N, M, d)
    maha_sq = jnp.sum(whitened**2, axis=-1)               # (N, M)
    log_q_all = c_t - log_det_Ls[None, :] - 0.5 * (df + d) * jnp.log1p(maha_sq / df)
    log_q_mix = logsumexp(log_pis[None, :] + log_q_all, axis=-1)

    lp = jax.vmap(target.log_prob)(draws)
    log_w_raw = lp - log_q_mix
    log_z_hat = logsumexp(log_w_raw) - jnp.log(n_draws)
    log_w_norm = log_w_raw - logsumexp(log_w_raw)
    jax.block_until_ready((draws, log_w_norm, log_z_hat))
    return np.asarray(draws, dtype=np.float64), np.asarray(log_w_norm, dtype=np.float64), float(log_z_hat)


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

    khat_ok = bool(np.isfinite(khat))
    return {
        "ess": float(ess_val),
        "ess_ratio": float(ess_ratio),
        "log_z_hat": float(log_z_hat),
        "log_z_abs_err": float(abs(log_z_hat)),  # exact log Z == 0 for all 6 targets
        "swd": float(swd),
        "mode_tvd": float(tvd),
        "pareto_khat": float(khat) if khat_ok else float("nan"),
        "khat_failed": 0 if khat_ok else 1,
    }


def _warmup_target(target: Target) -> None:
    """Partially warm up XLA compilation on representative 2-chart dummy shapes.

    Measured runs with different chart counts or 768-point discovery probes may
    still trigger first-use JAX compilation on seed 0.
    """
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(999), 5)
    # Warm up Stage 0 JIT helpers (value_and_grad, vmap, hessian)
    vag_fn, lp_batch, hess_fn = jsa._get_discover_fns(target.log_prob)
    x0 = jnp.zeros((target.dim,), dtype=jnp.float64)
    jax.block_until_ready(vag_fn(x0))
    jax.block_until_ready(lp_batch(jnp.zeros((4, target.dim), dtype=jnp.float64)))
    jax.block_until_ready(hess_fn(x0))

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
        enable_curved=False,
    )
    # Warm up PoU execution
    d_pou, _, _, _ = jsa.execute_frozen_atlas(
        target.log_prob,
        atlas,
        k2,
        total_rays=TOTAL_RAYS,
        n_radial_pairs=N_RADIAL_PAIRS,
        use_balance_heuristic=False,
        use_rqmc=False,
    )
    jax.block_until_ready(d_pou)
    # Warm up MIS execution (M=2 > 1 exercises _get_mis_evaluator)
    d_mis, _, _, _ = jsa.execute_frozen_atlas(
        target.log_prob,
        atlas,
        k3,
        total_rays=TOTAL_RAYS,
        n_radial_pairs=N_RADIAL_PAIRS,
        use_balance_heuristic=True,
        use_rqmc=False,
    )
    jax.block_until_ready(d_mis)
    # Warm up flat Laplace, Gaussian balance MIS, and Student-t balance MIS
    n_draws_w = TOTAL_RAYS * 2 * N_RADIAL_PAIRS
    _run_flat_multipath_laplace(target, mus, Ls, k4, n_draws_w)
    _run_gaussian_balance_mis(target, mus, Ls, k4, n_draws_w)
    _run_student_t_balance_mis(target, mus, Ls, k4, n_draws_w)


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
            jax.block_until_ready((mus, Ls))
            t_disc = time.perf_counter() - t_disc0

            # Stage 1 (Full): Ridge-chain spawning + Holonomy splitting + ACG tilting + RQMC + overlap sync + pilot-gated curved chart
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
                enable_curved=True,
            )
            jax.block_until_ready(atlas.pis)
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
            jax.block_until_ready((draws_pou, lw_pou))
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
                "n_acg_tilted": int(diag_pou["n_acg_tilted"]),
                "n_curved_charts": int(diag_pou["n_curved_charts"]),
                "n_nerve_edges": int(diag_pou["n_nerve_edges"]),
                "n_nerve_triangles": int(diag_pou["n_nerve_triangles"]),
                "nerve_holonomy": float(diag_pou["nerve_holonomy"]),
                "n_center_hits": int(diag_pou["n_center_hits"]),
                "n_nonfinite_weights": int(diag_pou["n_nonfinite_weights"]),
                "n_draws": int(diag_pou["n_draws"]),
                "disc_time_sec": float(t_disc),
                "plan_time_sec": float(t_plan),
                "exec_time_sec": float(t_exec_pou),
                "wall_time_sec": float(t_disc + t_plan + t_exec_pou),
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
            jax.block_until_ready((draws_mis, lw_mis))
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
                "n_acg_tilted": int(diag_mis["n_acg_tilted"]),
                "n_curved_charts": int(diag_mis["n_curved_charts"]),
                "n_nerve_edges": int(diag_mis["n_nerve_edges"]),
                "n_nerve_triangles": int(diag_mis["n_nerve_triangles"]),
                "nerve_holonomy": float(diag_mis["nerve_holonomy"]),
                "n_center_hits": int(diag_mis["n_center_hits"]),
                "n_nonfinite_weights": int(diag_mis["n_nonfinite_weights"]),
                "n_draws": int(diag_mis["n_draws"]),
                "disc_time_sec": float(t_disc),
                "plan_time_sec": float(t_plan),
                "exec_time_sec": float(t_exec_mis),
                "wall_time_sec": float(t_disc + t_plan + t_exec_mis),
                **m_mis,
            })

            # 3. Ablation: Isotropic PoU (no ridge spawn, no ACG, no holonomy split, no RQMC, no curved chart)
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
                enable_curved=False,
            )
            jax.block_until_ready(atlas_iso.pis)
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
            jax.block_until_ready((draws_iso, lw_iso))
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
                "n_acg_tilted": 0,
                "n_curved_charts": 0,
                "n_nerve_edges": int(diag_iso["n_nerve_edges"]),
                "n_nerve_triangles": int(diag_iso["n_nerve_triangles"]),
                "nerve_holonomy": float(diag_iso["nerve_holonomy"]),
                "n_center_hits": int(diag_iso["n_center_hits"]),
                "n_nonfinite_weights": int(diag_iso["n_nonfinite_weights"]),
                "n_draws": int(diag_iso["n_draws"]),
                "disc_time_sec": float(t_disc),
                "plan_time_sec": float(t_plan_iso),
                "exec_time_sec": float(t_exec_iso),
                "wall_time_sec": float(t_disc + t_plan_iso + t_exec_iso),
                **m_iso,
            })

            # 4. Flat Multi-Path Laplace/Gaussian IS (1/M Pathfinder-style baseline)
            n_draws_matched = int(diag_pou["n_draws"])
            t_e0 = time.perf_counter()
            draws_mp, lw_mp, lz_mp, _, _ = _run_flat_multipath_laplace(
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
                "n_acg_tilted": 0,
                "n_curved_charts": 0,
                "n_nerve_edges": 0,
                "n_nerve_triangles": 0,
                "nerve_holonomy": float("nan"),
                "n_center_hits": 0,
                "n_nonfinite_weights": int(np.sum(~np.isfinite(lw_mp))),
                "n_draws": n_draws_matched,
                "disc_time_sec": float(t_disc),
                "plan_time_sec": 0.0,
                "exec_time_sec": float(t_exec_mp),
                "wall_time_sec": float(t_disc + t_exec_mp),
                **m_mp,
            })

            # 5. Paired Gaussian Mixture Balance Heuristic (same draws as flat_multipath_laplace)
            t_e0 = time.perf_counter()
            draws_gb, lw_gb, lz_gb = _run_gaussian_balance_mis(
                target, mus, Ls, k_exec, n_draws_matched
            )
            t_exec_gb = time.perf_counter() - t_e0
            m_gb = _evaluate_metrics(target, draws_gb, lw_gb, lz_gb, ref_samples, seed)
            rows.append({
                "target": tname,
                "dim": target.dim,
                "method": "gaussian_balance_mis",
                "seed": seed,
                "n_charts": int(mus.shape[0]),
                "n_holonomy_splits": 0,
                "n_ridge_spawns": 0,
                "n_acg_tilted": 0,
                "n_curved_charts": 0,
                "n_nerve_edges": 0,
                "n_nerve_triangles": 0,
                "nerve_holonomy": float("nan"),
                "n_center_hits": 0,
                "n_nonfinite_weights": int(np.sum(~np.isfinite(lw_gb))),
                "n_draws": n_draws_matched,
                "disc_time_sec": float(t_disc),
                "plan_time_sec": 0.0,
                "exec_time_sec": float(t_exec_gb),
                "wall_time_sec": float(t_disc + t_exec_gb),
                **m_gb,
            })

            # 6. Declared Non-Oracle Student-t (df=5) Mixture Balance Heuristic on Stage 0 charts
            t_e0 = time.perf_counter()
            draws_tb, lw_tb, lz_tb = _run_student_t_balance_mis(
                target, mus, Ls, k_exec, n_draws_matched, df=STUDENT_T_CONTROL_DF
            )
            t_exec_tb = time.perf_counter() - t_e0
            m_tb = _evaluate_metrics(target, draws_tb, lw_tb, lz_tb, ref_samples, seed)
            rows.append({
                "target": tname,
                "dim": target.dim,
                "method": "student_t_balance_mis",
                "seed": seed,
                "n_charts": int(mus.shape[0]),
                "n_holonomy_splits": 0,
                "n_ridge_spawns": 0,
                "n_acg_tilted": 0,
                "n_curved_charts": 0,
                "n_nerve_edges": 0,
                "n_nerve_triangles": 0,
                "nerve_holonomy": float("nan"),
                "n_center_hits": 0,
                "n_nonfinite_weights": int(np.sum(~np.isfinite(lw_tb))),
                "n_draws": n_draws_matched,
                "disc_time_sec": float(t_disc),
                "plan_time_sec": 0.0,
                "exec_time_sec": float(t_exec_tb),
                "wall_time_sec": float(t_disc + t_exec_tb),
                **m_tb,
            })

            # 7. Single-Origin Radial Jet IS (M=1 ablation without sheaf PoU)
            t_sp0 = time.perf_counter()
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
                enable_curved=False,
            )
            jax.block_until_ready(atlas_1.pis)
            t_plan_s1 = time.perf_counter() - t_sp0
            t_se0 = time.perf_counter()
            draws_s1, lw_s1, lz_s1, diag_s1 = jsa.execute_frozen_atlas(
                target.log_prob,
                atlas_1,
                k_exec,
                total_rays=TOTAL_RAYS,
                n_radial_pairs=N_RADIAL_PAIRS,
                use_balance_heuristic=False,
                use_rqmc=False,
            )
            jax.block_until_ready((draws_s1, lw_s1))
            t_exec_s1 = time.perf_counter() - t_se0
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
                "n_acg_tilted": 0,
                "n_curved_charts": 0,
                "n_nerve_edges": 0,
                "n_nerve_triangles": 0,
                "nerve_holonomy": float("nan"),
                "n_center_hits": int(diag_s1["n_center_hits"]),
                "n_nonfinite_weights": int(diag_s1["n_nonfinite_weights"]),
                "n_draws": int(diag_s1["n_draws"]),
                "disc_time_sec": float(t_disc),
                "plan_time_sec": float(t_plan_s1),
                "exec_time_sec": float(t_exec_s1),
                "wall_time_sec": float(t_disc + t_plan_s1 + t_exec_s1),
                **m_s1,
            })

            for r in rows[-7:]:
                tvd_s = f"{r['mode_tvd']:.3f}" if np.isfinite(r["mode_tvd"]) else "   -- "
                hol_s = f"{r['nerve_holonomy']:.2f}" if np.isfinite(r["nerve_holonomy"]) else "  -- "
                khat_s = f"{r['pareto_khat']:6.2f}" if np.isfinite(r["pareto_khat"]) else "   nan"
                print(
                    f"{r['target']:24s} {r['method']:22s} {r['seed']:4d} {r['n_charts']:2d} "
                    f"{100.0 * r['ess_ratio']:5.1f}% {r['log_z_abs_err']:8.4f} "
                    f"{r['swd']:7.3f} {tvd_s:>6s} {khat_s} {hol_s:>6s} {r['wall_time_sec']:5.2f}s",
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
            "student_t_control_df": STUDENT_T_CONTROL_DF,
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

    methods_list = [
        "jet_sheaf_pou",
        "jet_sheaf_mis",
        "jet_sheaf_iso_pou",
        "flat_multipath_laplace",
        "gaussian_balance_mis",
        "student_t_balance_mis",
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

            hol_vals = [
                r["nerve_holonomy"]
                for r in sub
                if r["n_nerve_triangles"] > 0 and np.isfinite(r["nerve_holonomy"])
            ]
            hol_agg = (
                {
                    "mean": float(np.mean(hol_vals)),
                    "sd": float(np.std(hol_vals, ddof=1)) if len(hol_vals) > 1 else 0.0,
                    "n_eligible": len(hol_vals),
                }
                if hol_vals
                else {"mean": None, "sd": None, "n_eligible": 0}
            )

            summary["aggregates"][tname][method] = {
                "n_charts": _mean_sd("n_charts"),
                "n_holonomy_splits": _mean_sd("n_holonomy_splits"),
                "n_ridge_spawns": _mean_sd("n_ridge_spawns"),
                "n_acg_tilted": _mean_sd("n_acg_tilted"),
                "n_curved_charts": _mean_sd("n_curved_charts"),
                "n_nerve_edges": _mean_sd("n_nerve_edges"),
                "n_nerve_triangles": _mean_sd("n_nerve_triangles"),
                "ess_ratio": _mean_sd("ess_ratio"),
                "log_z_abs_err": _mean_sd("log_z_abs_err"),
                "swd": _mean_sd("swd"),
                "mode_tvd": _mean_sd("mode_tvd"),
                "pareto_khat": _mean_sd("pareto_khat"),
                "khat_failed_count": int(sum(r["khat_failed"] for r in sub)),
                "n_center_hits_total": int(sum(r["n_center_hits"] for r in sub)),
                "n_nonfinite_weights_total": int(sum(r["n_nonfinite_weights"] for r in sub)),
                "nerve_holonomy": hol_agg,
                "disc_time_sec": _mean_sd("disc_time_sec"),
                "plan_time_sec": _mean_sd("plan_time_sec"),
                "exec_time_sec": _mean_sd("exec_time_sec"),
                "wall_time_sec": _mean_sd("wall_time_sec"),
            }

    json_path = write_results_json(summary, results_dir / "bench_summary.json")
    print(f"\nWrote {csv_path} ({len(rows)} rows) and {json_path} in {time.perf_counter() - t_global:.1f}s.")


if __name__ == "__main__":
    main()
