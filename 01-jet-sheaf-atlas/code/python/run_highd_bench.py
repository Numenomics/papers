"""High-dimensional scale-up benchmark (d = 100, 250, 500) for Paper 1: Jet-Sheaf Atlas.

Compares Matrix-Free Deflated Two-Stage Lanczos/HVP DPLR against exact Dense Cholesky
(both with the 5-step damped Halley radial solver) and Gaussian / Student-t (df=5)
balance-heuristic controls across 4 analytical high-D targets (exact log Z = 0) and 3 seeds:
  - spiked_gaussian       : Factor-model ill-conditioned Gaussian (M=1, rank=8, cond~1e4)
  - spiked_student_t_nu3  : Heavy-tailed factor Student-t (M=1, nu=3.0, rank=8, cond~1e4)
  - spiked_t_mix_4mode    : 4-mode heavy-tailed ill-conditioned Student-t mixture (M=4, nu=4.0, rank=6/mode)
  - dense_ill_cond_gauss  : Dense Haar-rotated continuous-spectrum Gaussian (M=1, cond=1e4)
                            [explicit adversarial spectral-decay regime-boundary stress test]

Outputs:
  - results/highd_dplr_bench.csv
  - results/highd_dplr_bench.json
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, logsumexp

jax.config.update("jax_enable_x64", True)

PAPER_DIR = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_DIR.parent / "shared" / "python"
sys.path.insert(0, str(SHARED_PY))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_bridge import ensure_harlequin_on_path, write_results_csv, write_results_json

ensure_harlequin_on_path()

from shared.metrics import is_ess, pareto_khat
import jet_sheaf_atlas as jsa

DIMS = [100, 250, 500]
SEEDS = [0, 1, 2]
N_PILOT_RAYS = 32
TOTAL_RAYS = 256
N_RADIAL_PAIRS = 2   # 1,024 exact draws
DPLR_RANK = 16
DPLR_M_LANCZOS = 28
DPLR_M_PROBES = 64
STUDENT_T_DF = 5.0


@dataclass(frozen=True)
class BenchTarget:
    name: str
    dim: int
    log_prob: Callable[[jax.Array], jax.Array]
    known_modes: np.ndarray


def _make_spiked_precision(d: int, r: int, seed: int, cond_hi: float = 5000.0):
    rng = np.random.default_rng(seed)
    diag_np = np.geomspace(0.5, 5.0, d)
    U_q, _ = np.linalg.qr(rng.standard_normal((d, r)))
    lam_np = np.geomspace(20.0, cond_hi, r)
    B = (1.0 / np.sqrt(diag_np))[:, None] * U_q
    S_small = np.eye(r) + (np.sqrt(lam_np)[:, None] * (B.T @ B) * np.sqrt(lam_np)[None, :])
    _, logdet_S = np.linalg.slogdet(S_small)
    logdet_P = float(np.sum(np.log(diag_np)) + logdet_S)
    return diag_np, U_q, lam_np, logdet_P


def make_spiked_gaussian(d: int) -> BenchTarget:
    diag_np, U_q, lam_np, logdet_P = _make_spiked_precision(d, r=8, seed=1001 + d)
    log_norm = -0.5 * d * math.log(2.0 * math.pi) + 0.5 * logdet_P
    diag_j = jnp.asarray(diag_np, dtype=jnp.float64)
    U_j = jnp.asarray(U_q, dtype=jnp.float64)
    lam_j = jnp.asarray(lam_np, dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        proj = U_j.T @ theta
        quad = jnp.sum(diag_j * (theta**2)) + jnp.sum(lam_j * (proj**2))
        return log_norm - 0.5 * quad

    return BenchTarget(name="spiked_gaussian", dim=d, log_prob=log_prob, known_modes=np.zeros((1, d)))


def make_spiked_student_t(d: int, nu: float = 3.0) -> BenchTarget:
    diag_np, U_q, lam_np, logdet_P = _make_spiked_precision(d, r=8, seed=2002 + d)
    log_norm = float(
        gammaln(0.5 * (nu + d))
        - gammaln(0.5 * nu)
        - 0.5 * d * math.log(nu * math.pi)
        + 0.5 * logdet_P
    )
    diag_j = jnp.asarray(diag_np, dtype=jnp.float64)
    U_j = jnp.asarray(U_q, dtype=jnp.float64)
    lam_j = jnp.asarray(lam_np, dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        proj = U_j.T @ theta
        quad = jnp.sum(diag_j * (theta**2)) + jnp.sum(lam_j * (proj**2))
        return log_norm - 0.5 * (nu + d) * jnp.log1p(quad / nu)

    return BenchTarget(name="spiked_student_t_nu3", dim=d, log_prob=log_prob, known_modes=np.zeros((1, d)))


def make_spiked_t_mix_4mode(d: int, nu: float = 4.0) -> BenchTarget:
    M = 4
    r = 6
    centers_np = np.zeros((M, d), dtype=np.float64)
    centers_np[:, :2] = np.array([[-4.0, -4.0], [-4.0, 4.0], [4.0, -4.0], [4.0, 4.0]])
    weights_np = np.array([0.15, 0.25, 0.35, 0.25], dtype=np.float64)

    diags, Us, lams, log_norms = [], [], [], []
    for m in range(M):
        diag_np, U_q, lam_np, logdet_P = _make_spiked_precision(d, r=r, seed=3003 + 17 * m + d, cond_hi=4000.0)
        ln_m = float(
            gammaln(0.5 * (nu + d))
            - gammaln(0.5 * nu)
            - 0.5 * d * math.log(nu * math.pi)
            + 0.5 * logdet_P
        )
        diags.append(diag_np)
        Us.append(U_q)
        lams.append(lam_np)
        log_norms.append(ln_m)

    centers_j = jnp.asarray(centers_np, dtype=jnp.float64)
    log_w_j = jnp.asarray(np.log(weights_np), dtype=jnp.float64)
    diags_j = jnp.asarray(np.stack(diags, axis=0), dtype=jnp.float64)
    Us_j = jnp.asarray(np.stack(Us, axis=0), dtype=jnp.float64)
    lams_j = jnp.asarray(np.stack(lams, axis=0), dtype=jnp.float64)
    ln_j = jnp.asarray(np.array(log_norms), dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        diffs = theta[None, :] - centers_j
        projs = jnp.einsum("mdr,md->mr", Us_j, diffs)
        quads = jnp.sum(diags_j * (diffs**2), axis=-1) + jnp.sum(lams_j * (projs**2), axis=-1)
        comp_lp = ln_j - 0.5 * (nu + d) * jnp.log1p(quads / nu)
        return logsumexp(log_w_j + comp_lp)

    return BenchTarget(name="spiked_t_mix_4mode", dim=d, log_prob=log_prob, known_modes=centers_np)


def make_dense_ill_cond_gaussian(d: int) -> BenchTarget:
    rng = np.random.default_rng(12345 + d)
    q_np, _ = np.linalg.qr(rng.standard_normal((d, d)))
    eigvals_np = np.geomspace(1e-2, 1e2, d)
    q = jnp.asarray(q_np, dtype=jnp.float64)
    eigvals = jnp.asarray(eigvals_np, dtype=jnp.float64)
    log_norm = -0.5 * float(np.sum(np.log(2.0 * np.pi * eigvals_np)))

    def log_prob(theta: jax.Array) -> jax.Array:
        proj = q.T @ theta
        return -0.5 * jnp.sum((proj**2) / eigvals) + log_norm

    return BenchTarget(name="dense_ill_cond_gauss", dim=d, log_prob=log_prob, known_modes=np.zeros((1, d)))


def build_dplr_charts_from_modes(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    modes_np: np.ndarray,
    key: jax.Array,
    rank: int = DPLR_RANK,
    m_lanczos: int = DPLR_M_LANCZOS,
    m_diag_probes: int = DPLR_M_PROBES,
) -> jsa.DPLRCharts:
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
    ds_l, dis_l, Q_l, cf_l, ci_l, al_l, ld_l = [], [], [], [], [], [], []
    max_spread = 1.0
    for m_np in modes_np:
        ds, dis, Q, cf, ci, al, ld, spread = jsa.fit_dplr_factor(
            log_prob_fn, m_np, rng, rank=rank, m_lanczos=m_lanczos, m_diag_probes=m_diag_probes
        )
        ds_l.append(ds); dis_l.append(dis); Q_l.append(Q)
        cf_l.append(cf); ci_l.append(ci); al_l.append(al); ld_l.append(ld)
        max_spread = max(max_spread, spread)
    return jsa.DPLRCharts(
        mus=jnp.asarray(modes_np, dtype=jnp.float64),
        diag_sqrt=jnp.asarray(np.stack(ds_l, axis=0), dtype=jnp.float64),
        diag_inv_sqrt=jnp.asarray(np.stack(dis_l, axis=0), dtype=jnp.float64),
        Qs=jnp.asarray(np.stack(Q_l, axis=0), dtype=jnp.float64),
        c_fwd=jnp.asarray(np.stack(cf_l, axis=0), dtype=jnp.float64),
        c_inv=jnp.asarray(np.stack(ci_l, axis=0), dtype=jnp.float64),
        alphas=jnp.asarray(np.stack(al_l, axis=0), dtype=jnp.float64),
        log_det_Ls=jnp.asarray(np.array(ld_l, dtype=np.float64), dtype=jnp.float64),
        max_bulk_spread=max_spread,
    )


def build_dense_charts_from_modes(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    modes_np: np.ndarray,
) -> tuple[jax.Array, jax.Array]:
    _, _, hess_fn = jsa._get_discover_fns(log_prob_fn)
    Ls = [jsa._laplace_cholesky(hess_fn, m_np) for m_np in modes_np]
    return (
        jnp.asarray(modes_np, dtype=jnp.float64),
        jnp.asarray(np.stack(Ls, axis=0), dtype=jnp.float64),
    )


def _run_dense_gaussian_balance_mis(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    mus: jax.Array,
    Ls: jax.Array,
    exec_key: jax.Array,
    n_draws: int,
) -> tuple[np.ndarray, float]:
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
    diffs = draws[:, None, :] - mus[None, :, :]
    whitened = jnp.einsum("mij,nmj->nmi", L_invs, diffs)
    maha_sq = jnp.sum(whitened**2, axis=-1)
    log_q_all = -0.5 * maha_sq - log_det_Ls[None, :] - 0.5 * d * log_2pi
    log_q_mix = logsumexp(log_pis[None, :] + log_q_all, axis=-1)
    lp = jax.vmap(log_prob_fn)(draws)
    log_w_raw = lp - log_q_mix
    log_z_hat = logsumexp(log_w_raw) - jnp.log(n_draws)
    log_w_norm = log_w_raw - logsumexp(log_w_raw)
    jax.block_until_ready((log_w_norm, log_z_hat))
    return np.asarray(log_w_norm, dtype=np.float64), float(log_z_hat)


def _run_dense_student_t_balance_mis(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    mus: jax.Array,
    Ls: jax.Array,
    exec_key: jax.Array,
    n_draws: int,
    df: float = STUDENT_T_DF,
) -> tuple[np.ndarray, float]:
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
    diffs = draws[:, None, :] - mus[None, :, :]
    whitened = jnp.einsum("mij,nmj->nmi", L_invs, diffs)
    maha_sq = jnp.sum(whitened**2, axis=-1)
    log_q_all = c_t - log_det_Ls[None, :] - 0.5 * (df + d) * jnp.log1p(maha_sq / df)
    log_q_mix = logsumexp(log_pis[None, :] + log_q_all, axis=-1)
    lp = jax.vmap(log_prob_fn)(draws)
    log_w_raw = lp - log_q_mix
    log_z_hat = logsumexp(log_w_raw) - jnp.log(n_draws)
    log_w_norm = log_w_raw - logsumexp(log_w_raw)
    jax.block_until_ready((log_w_norm, log_z_hat))
    return np.asarray(log_w_norm, dtype=np.float64), float(log_z_hat)


def _metrics(lw_np: np.ndarray, log_z_hat: float) -> dict[str, float]:
    ess_val = is_ess(lw_np)
    khat = pareto_khat(lw_np)
    return {
        "ess_ratio": float(ess_val / len(lw_np)),
        "log_z_abs_err": float(abs(log_z_hat)),
        "pareto_khat": float(khat) if np.isfinite(khat) else float("nan"),
    }


def _warmup(target: BenchTarget) -> None:
    d = target.dim
    M = target.known_modes.shape[0]
    k1, k2 = jax.random.split(jax.random.PRNGKey(999), 2)
    n_draws = TOTAL_RAYS * 2 * N_RADIAL_PAIRS

    nh, nhb = jsa._get_hvp_fns(target.log_prob)
    jax.block_until_ready(nh(jnp.zeros(d), jnp.ones(d)))
    jax.block_until_ready(nhb(jnp.zeros(d), jnp.ones((DPLR_M_PROBES, d))))
    dummy_charts = jsa.DPLRCharts(
        mus=jnp.zeros((M, d)),
        diag_sqrt=jnp.ones((M, d)),
        diag_inv_sqrt=jnp.ones((M, d)),
        Qs=jnp.zeros((M, d, DPLR_RANK)),
        c_fwd=jnp.zeros((M, DPLR_RANK)),
        c_inv=jnp.zeros((M, DPLR_RANK)),
        alphas=jnp.zeros((M, DPLR_RANK)),
        log_det_Ls=jnp.zeros((M,)),
    )
    a_dplr = jsa.dplr_plan_atlas(target.log_prob, dummy_charts, k1, n_pilot_rays=N_PILOT_RAYS, n_radial_pairs=N_RADIAL_PAIRS)
    d_out, _, _, _ = jsa.dplr_execute_frozen_atlas(target.log_prob, a_dplr, k2, total_rays=TOTAL_RAYS, n_radial_pairs=N_RADIAL_PAIRS)
    jax.block_until_ready(d_out)
    jsa.run_dplr_gaussian_balance_mis(target.log_prob, dummy_charts, k2, n_draws)
    jsa.run_dplr_student_t_balance_mis(target.log_prob, dummy_charts, k2, n_draws, df=STUDENT_T_DF)

    vag, _, hess = jsa._get_discover_fns(target.log_prob)
    jax.block_until_ready(vag(jnp.zeros(d)))
    jax.block_until_ready(hess(jnp.zeros(d)))
    mus = jnp.zeros((M, d))
    Ls = jnp.broadcast_to(jnp.eye(d), (M, d, d))
    a_dense = jsa.plan_atlas(
        target.log_prob, mus, Ls, k1,
        n_pilot_rays=N_PILOT_RAYS, n_radial_pairs=N_RADIAL_PAIRS,
        use_acg=False, holonomy_split=False, ridge_spawn=False, use_rqmc=False, enable_curved=False,
    )
    d_out2, _, _, _ = jsa.execute_frozen_atlas(
        target.log_prob, a_dense, k2,
        total_rays=TOTAL_RAYS, n_radial_pairs=N_RADIAL_PAIRS,
        use_balance_heuristic=False, use_rqmc=False,
    )
    jax.block_until_ready(d_out2)
    _run_dense_gaussian_balance_mis(target.log_prob, mus, Ls, k2, n_draws)
    _run_dense_student_t_balance_mis(target.log_prob, mus, Ls, k2, n_draws, df=STUDENT_T_DF)


def main() -> None:
    t_start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    n_draws = TOTAL_RAYS * 2 * N_RADIAL_PAIRS

    print(
        f"{'Target':22s} {'d':>4s} {'Method':27s} {'Seed':>4s} {'M':>2s} "
        f"{'ESS%':>6s} {'|dlogZ|':>8s} {'khat':>6s} {'Sprd':>6s} {'TotPln':>6s} {'Exec':>6s} {'Wall':>6s}",
        flush=True,
    )

    factories = [
        make_spiked_gaussian,
        make_spiked_student_t,
        make_spiked_t_mix_4mode,
        make_dense_ill_cond_gaussian,
    ]

    for make_fn in factories:
        for d in DIMS:
            target = make_fn(d)
            _warmup(target)

            for seed in SEEDS:
                root_key = jax.random.PRNGKey(seed * 101 + 7)
                k_fac, k_plan, k_exec = jax.random.split(root_key, 3)

                t0 = time.perf_counter()
                charts = build_dplr_charts_from_modes(target.log_prob, target.known_modes, k_fac)
                jax.block_until_ready(charts.mus)
                t_fac_dplr = time.perf_counter() - t0

                t0 = time.perf_counter()
                atlas_dplr = jsa.dplr_plan_atlas(
                    target.log_prob, charts, k_plan,
                    n_pilot_rays=N_PILOT_RAYS, n_radial_pairs=N_RADIAL_PAIRS,
                )
                jax.block_until_ready(atlas_dplr.pis)
                t_plan_dplr = time.perf_counter() - t0

                # 1. dplr_jet_sheaf_pou
                t0 = time.perf_counter()
                draws, lw, lz, diag = jsa.dplr_execute_frozen_atlas(
                    target.log_prob, atlas_dplr, k_exec,
                    total_rays=TOTAL_RAYS, n_radial_pairs=N_RADIAL_PAIRS,
                )
                jax.block_until_ready((draws, lw))
                t_exec = time.perf_counter() - t0
                m = _metrics(np.asarray(lw, dtype=np.float64), lz)
                rows.append({
                    "target": target.name, "dim": d, "method": "dplr_jet_sheaf_pou", "seed": seed,
                    "n_charts": int(charts.mus.shape[0]),
                    "max_bulk_spread": float(charts.max_bulk_spread),
                    "factor_time_sec": t_fac_dplr, "plan_time_sec": t_plan_dplr,
                    "total_plan_sec": t_fac_dplr + t_plan_dplr, "exec_time_sec": t_exec,
                    "wall_time_sec": t_fac_dplr + t_plan_dplr + t_exec, **m,
                })

                # 2. dplr_gaussian_balance_mis
                t0 = time.perf_counter()
                _, lw_gb, lz_gb = jsa.run_dplr_gaussian_balance_mis(target.log_prob, charts, k_exec, n_draws)
                t_exec = time.perf_counter() - t0
                m = _metrics(lw_gb, lz_gb)
                rows.append({
                    "target": target.name, "dim": d, "method": "dplr_gaussian_balance_mis", "seed": seed,
                    "n_charts": int(charts.mus.shape[0]),
                    "max_bulk_spread": float(charts.max_bulk_spread),
                    "factor_time_sec": t_fac_dplr, "plan_time_sec": 0.0,
                    "total_plan_sec": t_fac_dplr, "exec_time_sec": t_exec,
                    "wall_time_sec": t_fac_dplr + t_exec, **m,
                })

                # 3. dplr_student_t_balance_mis
                t0 = time.perf_counter()
                _, lw_tb, lz_tb = jsa.run_dplr_student_t_balance_mis(
                    target.log_prob, charts, k_exec, n_draws, df=STUDENT_T_DF
                )
                t_exec = time.perf_counter() - t0
                m = _metrics(lw_tb, lz_tb)
                rows.append({
                    "target": target.name, "dim": d, "method": "dplr_student_t_balance_mis", "seed": seed,
                    "n_charts": int(charts.mus.shape[0]),
                    "max_bulk_spread": float(charts.max_bulk_spread),
                    "factor_time_sec": t_fac_dplr, "plan_time_sec": 0.0,
                    "total_plan_sec": t_fac_dplr, "exec_time_sec": t_exec,
                    "wall_time_sec": t_fac_dplr + t_exec, **m,
                })

                # Dense Factor + Plan (with 5-step Halley fix!)
                t0 = time.perf_counter()
                mus, Ls = build_dense_charts_from_modes(target.log_prob, target.known_modes)
                jax.block_until_ready((mus, Ls))
                t_fac_dense = time.perf_counter() - t0

                t0 = time.perf_counter()
                atlas_dense = jsa.plan_atlas(
                    target.log_prob, mus, Ls, k_plan,
                    n_pilot_rays=N_PILOT_RAYS, n_radial_pairs=N_RADIAL_PAIRS,
                    use_acg=False, holonomy_split=False, ridge_spawn=False, use_rqmc=False, enable_curved=False,
                )
                jax.block_until_ready(atlas_dense.pis)
                t_plan_dense = time.perf_counter() - t0

                # 4. dense_jet_sheaf_pou
                t0 = time.perf_counter()
                draws_d, lw_d, lz_d, _ = jsa.execute_frozen_atlas(
                    target.log_prob, atlas_dense, k_exec,
                    total_rays=TOTAL_RAYS, n_radial_pairs=N_RADIAL_PAIRS,
                    use_balance_heuristic=False, use_rqmc=False,
                )
                jax.block_until_ready((draws_d, lw_d))
                t_exec = time.perf_counter() - t0
                m = _metrics(np.asarray(lw_d, dtype=np.float64), lz_d)
                rows.append({
                    "target": target.name, "dim": d, "method": "dense_jet_sheaf_pou", "seed": seed,
                    "n_charts": int(mus.shape[0]),
                    "max_bulk_spread": float("nan"),
                    "factor_time_sec": t_fac_dense, "plan_time_sec": t_plan_dense,
                    "total_plan_sec": t_fac_dense + t_plan_dense, "exec_time_sec": t_exec,
                    "wall_time_sec": t_fac_dense + t_plan_dense + t_exec, **m,
                })

                # 5. dense_gaussian_balance_mis
                t0 = time.perf_counter()
                lw_dgb, lz_dgb = _run_dense_gaussian_balance_mis(target.log_prob, mus, Ls, k_exec, n_draws)
                t_exec = time.perf_counter() - t0
                m = _metrics(lw_dgb, lz_dgb)
                rows.append({
                    "target": target.name, "dim": d, "method": "dense_gaussian_balance_mis", "seed": seed,
                    "n_charts": int(mus.shape[0]),
                    "max_bulk_spread": float("nan"),
                    "factor_time_sec": t_fac_dense, "plan_time_sec": 0.0,
                    "total_plan_sec": t_fac_dense, "exec_time_sec": t_exec,
                    "wall_time_sec": t_fac_dense + t_exec, **m,
                })

                # 6. dense_student_t_balance_mis
                t0 = time.perf_counter()
                lw_dtb, lz_dtb = _run_dense_student_t_balance_mis(
                    target.log_prob, mus, Ls, k_exec, n_draws, df=STUDENT_T_DF
                )
                t_exec = time.perf_counter() - t0
                m = _metrics(lw_dtb, lz_dtb)
                rows.append({
                    "target": target.name, "dim": d, "method": "dense_student_t_balance_mis", "seed": seed,
                    "n_charts": int(mus.shape[0]),
                    "max_bulk_spread": float("nan"),
                    "factor_time_sec": t_fac_dense, "plan_time_sec": 0.0,
                    "total_plan_sec": t_fac_dense, "exec_time_sec": t_exec,
                    "wall_time_sec": t_fac_dense + t_exec, **m,
                })

                for r in rows[-6:]:
                    ks = f"{r['pareto_khat']:6.2f}" if np.isfinite(r["pareto_khat"]) else "   nan"
                    sp = f"{r['max_bulk_spread']:6.2f}" if np.isfinite(r["max_bulk_spread"]) else "    --"
                    print(
                        f"{r['target']:22s} {r['dim']:4d} {r['method']:27s} {r['seed']:4d} {r['n_charts']:2d} "
                        f"{100.0*r['ess_ratio']:5.1f}% {r['log_z_abs_err']:8.4f} {ks} {sp} "
                        f"{r['total_plan_sec']:5.3f}s {r['exec_time_sec']:5.3f}s {r['wall_time_sec']:5.3f}s",
                        flush=True,
                    )

    results_dir = PAPER_DIR / "results"
    csv_path = write_results_csv(rows, results_dir / "highd_dplr_bench.csv")

    agg: dict[str, Any] = {}
    for tname in sorted(set(r["target"] for r in rows)):
        agg[tname] = {}
        for d in DIMS:
            agg[tname][str(d)] = {}
            for method in [
                "dplr_jet_sheaf_pou", "dense_jet_sheaf_pou",
                "dplr_gaussian_balance_mis", "dplr_student_t_balance_mis",
                "dense_gaussian_balance_mis", "dense_student_t_balance_mis",
            ]:
                sub = [r for r in rows if r["target"] == tname and r["dim"] == d and r["method"] == method]
                def _ms(key: str):
                    vals = [r[key] for r in sub if np.isfinite(r[key])]
                    if not vals:
                        return {"mean": None, "sd": None}
                    return {
                        "mean": float(np.mean(vals)),
                        "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    }
                agg[tname][str(d)][method] = {
                    "n_charts": _ms("n_charts"),
                    "max_bulk_spread": _ms("max_bulk_spread"),
                    "ess_ratio": _ms("ess_ratio"),
                    "log_z_abs_err": _ms("log_z_abs_err"),
                    "pareto_khat": _ms("pareto_khat"),
                    "factor_time_sec": _ms("factor_time_sec"),
                    "plan_time_sec": _ms("plan_time_sec"),
                    "total_plan_sec": _ms("total_plan_sec"),
                    "exec_time_sec": _ms("exec_time_sec"),
                    "wall_time_sec": _ms("wall_time_sec"),
                }

    json_path = write_results_json(
        {
            "config": {
                "dims": DIMS, "seeds": SEEDS, "n_pilot_rays": N_PILOT_RAYS,
                "total_rays": TOTAL_RAYS, "n_radial_pairs": N_RADIAL_PAIRS,
                "dplr_rank": DPLR_RANK, "dplr_m_lanczos": DPLR_M_LANCZOS,
                "dplr_m_probes": DPLR_M_PROBES, "student_t_df": STUDENT_T_DF,
                "spectral_spread_gate": jsa.DPLR_SPECTRAL_SPREAD_GATE,
                "total_wall_sec": round(time.perf_counter() - t_start, 2),
            },
            "aggregates": agg,
        },
        results_dir / "highd_dplr_bench.json",
    )
    print(f"\nWrote {csv_path} ({len(rows)} rows) and {json_path} in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
