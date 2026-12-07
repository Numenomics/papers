"""Decisive ablations for Paper 01 (Jet-IS / Log-Radius 4th-Order Taylor-Mode IS).

Ablation A — Isolating the 1-layer triangular flow vs. radial Taylor-mode jets:
  On `rosenbrock_10d` and `neals_funnel_10d` (5 seeds, N=1,024 draws), freeze the exact
  same Phase-1 fitted triangular diffeomorphism Psi_k and compare three Phase-2 base laws:
    1. Map + Gaussian base (RQMC antithetic z ~ N(0, I_d))
    2. Map + Student-t (df=5) base (z ~ t_5(0, I_d))
    3. Map + Radial Jet (5-step damped Halley 4th-order Taylor-mode SAS-t_5)

Ablation B1 — Scale-matched Student-t (df=5) baseline vs. Mode-Hessian t_5 vs. Jet-IS:
  Scales the mode-Hessian Cholesky/DPLR factor by the radial-shell shift
  alpha = exp(mean(s_star) - 0.5 * log(d)) estimated from 8 pilot damped Halley rays
  (non-oracle), aligning the t_5 radial shell peak with the target's radial shell.
  Evaluated on `student_t_10d` (5 seeds) and `spiked_student_t_nu3` at d in {100, 500}
  (3 seeds, Dense and DPLR).

Ablation B2 — Mass-covering alpha-divergence (alpha=2 / chi^2 / ESS-maximizing) refinement
  vs. Reverse-KL ELBO on `rosenbrock_10d` (5 seeds), `neals_funnel_10d` (5 seeds), and
  `eight_schools_centered` (3 seeds, exact quadrature log Z = -32.004495) to test whether
  mass-covering training mitigates the systematic low log Z bias of reverse-KL curved maps.

Outputs:
  - results/ablations.csv
  - results/ablations.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, logsumexp
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

PAPER_DIR = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_DIR.parent / "shared" / "python"
sys.path.insert(0, str(SHARED_PY))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_bridge import ensure_harlequin_on_path, write_results_csv, write_results_json
from sota_and_posteriordb import load_posteriordb_model

ensure_harlequin_on_path()

from shared.metrics import is_ess, pareto_khat, sliced_wasserstein_distance
from shared.targets import get_target

import jet_sheaf_atlas as jsa
from run_highd_bench import build_dplr_charts_from_modes, make_spiked_student_t

N_DRAWS = 1024
TOTAL_RAYS = 256
N_RADIAL_PAIRS = 2
N_PILOT_RAYS = 32
N_REF_SAMPLES = 4000
EIGHT_SCHOOLS_LOG_Z = -32.004495


def _systematic_resample(draws: np.ndarray, log_w_norm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(draws)
    w = np.exp(log_w_norm - np.max(log_w_norm))
    w /= np.sum(w)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u = (rng.random() + np.arange(n)) / n
    idx = np.clip(np.searchsorted(cdf, u), 0, n - 1)
    return draws[idx]


def _eval_is_stats(
    draws: np.ndarray,
    log_w_raw: np.ndarray,
    true_log_z: float,
    ref_samples: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, float]:
    n = len(log_w_raw)
    lse = float(logsumexp(jnp.asarray(log_w_raw, dtype=jnp.float64)))
    log_z_hat = lse - math.log(n)
    log_w_norm = log_w_raw - lse
    ess = float(is_ess(log_w_norm))
    khat = float(pareto_khat(log_w_norm))
    swd = float("nan")
    if ref_samples is not None:
        rng = np.random.default_rng(10_000 + seed)
        resampled = _systematic_resample(draws, log_w_norm, rng)
        swd = float(sliced_wasserstein_distance(resampled, ref_samples, n_projections=128, seed=seed))
    return {
        "ess_pct": 100.0 * ess / n,
        "log_z_hat": log_z_hat,
        "log_z_signed_err": log_z_hat - true_log_z,
        "log_z_abs_err": abs(log_z_hat - true_log_z),
        "pareto_khat": khat,
        "swd": swd,
    }


def _eval_curved_with_base(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    atlas: jsa.FrozenAtlas,
    exec_key: jax.Array,
    base: str,  # "gaussian_rqmc", "t5", "radial_jet"
    n_draws: int = N_DRAWS,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a frozen curved map Psi_k under different Phase-2 base distributions."""
    d = atlas.mus.shape[1]
    if base == "radial_jet":
        draws, log_w_norm, log_z_hat, _ = jsa.execute_frozen_atlas(
            log_prob_fn,
            atlas,
            exec_key,
            total_rays=TOTAL_RAYS,
            n_radial_pairs=N_RADIAL_PAIRS,
            use_balance_heuristic=False,
            use_rqmc=True,
        )
        # Reconstruct log_w_raw up to exact log_z_hat
        log_w_raw = np.asarray(log_w_norm, dtype=np.float64) + float(log_z_hat) + math.log(len(draws))
        return np.asarray(draws, dtype=np.float64), log_w_raw

    mu = atlas.mus[0]
    Q = atlas.curved_Qs[0]
    log_s = atlas.curved_log_ss[0]
    A = atlas.curved_As[0]
    C = atlas.curved_Cs[0]
    W = atlas.curved_Ws[0]
    c_max = atlas.curved_c_max

    if base == "gaussian_rqmc":
        z_half = jsa._generate_rqmc_normals_np([n_draws // 2], d, exec_key)
        z = jnp.concatenate([z_half, -z_half], axis=0)
        log_q_base = -0.5 * d * math.log(2.0 * math.pi) - 0.5 * jnp.sum(z**2, axis=-1)
    elif base == "t5":
        df = 5.0
        k_g, k_chi = jax.random.split(exec_key)
        g_half = jsa._generate_rqmc_normals_np([n_draws // 2], d, k_g)
        g = jnp.concatenate([g_half, -g_half], axis=0)
        chi2 = 2.0 * jax.random.gamma(k_chi, 0.5 * df, shape=(n_draws, 1), dtype=jnp.float64)
        z = g / jnp.sqrt(chi2 / df)
        c_t = float(gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * math.log(df * math.pi))
        log_q_base = c_t - 0.5 * (df + d) * jnp.log1p(jnp.sum(z**2, axis=-1) / df)
    else:
        raise ValueError(f"Unknown base: {base}")

    def push_one(zi):
        theta, log_det = jsa.psi_forward(zi, mu, Q, log_s, A, C, W, c_max)
        lp = log_prob_fn(theta)
        return theta, lp, log_det

    draws, lp, log_det = jax.vmap(push_one)(z)
    log_w_raw = lp - (log_q_base - log_det)
    jax.block_until_ready((draws, log_w_raw))
    return np.asarray(draws, dtype=np.float64), np.asarray(log_w_raw, dtype=np.float64)


def _get_mass_covering_vag(log_prob_fn: Callable[[jax.Array], jax.Array], d: int, alpha: float = 2.0):
    """Differentiable mass-covering Renyi-alpha / chi2 objective on a fixed RQMC batch.

    For alpha > 1 (e.g., alpha = 2.0, chi^2 / log(1 + Var(w)/E[w]^2)):
        L_alpha(phi) = (1 / (alpha - 1)) * (logmeanexp(alpha * log_w) - alpha * logmeanexp(log_w))
    which is shift-invariant in log_w (independent of Z) and directly minimizes
    importance-weight variance (maximizing Kish ESS when alpha = 2).
    """
    @jax.jit
    def loss_fn(x, z_batch, Q0, reg_aw, c_max):
        mu, Q, log_s, A, C, W = jsa._unpack_curved_params(x, Q0, d)

        def one_log_w(zi):
            theta, log_det = jsa.psi_forward(zi, mu, Q, log_s, A, C, W, c_max)
            lp = log_prob_fn(theta)
            log_qz = -0.5 * d * math.log(2.0 * math.pi) - 0.5 * jnp.sum(zi**2)
            return lp + log_det - log_qz

        log_w = jax.vmap(one_log_w)(z_batch)
        n = log_w.shape[0]
        lme_alpha = logsumexp(alpha * log_w) - jnp.log(n)
        lme_1 = logsumexp(log_w) - jnp.log(n)
        # Renyi-alpha divergence up to constant: (1/(alpha-1)) * log E[(w/E[w])^alpha]
        # Blend with 0.25 * reverse-KL to keep location/scale well-behaved while covering tails
        renyi_term = (lme_alpha - alpha * lme_1) / (alpha - 1.0)
        rkl_term = -jnp.mean(log_w)
        reg = reg_aw * (jnp.sum(A**2) + jnp.sum(W**2))
        return renyi_term + 0.25 * rkl_term + reg

    return jax.value_and_grad(loss_fn)


def _fit_mass_covering_curved_atlas(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    d: int,
    plan_key: jax.Array,
    alpha: float = 2.0,
    n_qmc: int = 512,
    reg_aw: float = 1e-3,
    maxiter_rkl: int = 120,
    maxiter_mc: int = 120,
    c_max: float = 12.0,
) -> jsa.FrozenAtlas:
    """Warm-start with reverse-KL curved chart, then refine with mass-covering alpha-divergence."""
    k_g, k_c, k_mc = jax.random.split(plan_key, 3)
    mu_vi, Sigma_vi = jsa.fit_gaussian_vi_rqmc(log_prob_fn, d, k_g, n_qmc=256, maxiter=100)
    Q_hv = jsa.compute_hv_pca_basis(log_prob_fn, mu_vi, Sigma_vi)
    q0_list = [Q_hv]
    if np.max(np.abs(np.abs(Q_hv) - np.eye(d))) > 0.15:
        q0_list.append(np.eye(d, dtype=np.float64))

    z_half = jsa._generate_rqmc_normals_np([n_qmc // 2], d, k_c)
    z_batch_rkl = jnp.concatenate([z_half, -z_half], axis=0)
    z_half2 = jsa._generate_rqmc_normals_np([n_qmc // 2], d, k_mc)
    z_batch_mc = jnp.concatenate([z_half2, -z_half2], axis=0)

    vag_rkl = jsa._get_curved_elbo_vag(log_prob_fn, d)
    vag_mc = _get_mass_covering_vag(log_prob_fn, d, alpha=alpha)

    best_mc_fun = float("inf")
    best_params = None

    for Q0_np in q0_list:
        Q0 = jnp.asarray(Q0_np, dtype=jnp.float64)
        x0 = jsa._init_curved_x0_from_gauss(mu_vi, Sigma_vi, Q0_np, d)

        def obj_rkl(x_np):
            v, g = vag_rkl(jnp.asarray(x_np, dtype=jnp.float64), z_batch_rkl, Q0, reg_aw, c_max)
            vf, gf = float(v), np.asarray(g, dtype=np.float64)
            if not np.isfinite(vf) or not np.all(np.isfinite(gf)):
                return 1e12, np.clip(x_np - x0, -1.0, 1.0) * 1e3
            return vf, gf

        res1 = minimize(obj_rkl, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter_rkl, "ftol": 1e-10})
        x1 = res1.x

        def obj_mc(x_np):
            v, g = vag_mc(jnp.asarray(x_np, dtype=jnp.float64), z_batch_mc, Q0, reg_aw, c_max)
            vf, gf = float(v), np.asarray(g, dtype=np.float64)
            if not np.isfinite(vf) or not np.all(np.isfinite(gf)):
                return 1e12, np.clip(x_np - x1, -1.0, 1.0) * 1e3
            return vf, gf

        res2 = minimize(obj_mc, x1, jac=True, method="L-BFGS-B", options={"maxiter": maxiter_mc, "ftol": 1e-10})
        v_end, g_end = vag_mc(jnp.asarray(res2.x, dtype=jnp.float64), z_batch_mc, Q0, reg_aw, c_max)
        vf_end, gf_end = float(v_end), np.asarray(g_end, dtype=np.float64)
        if np.isfinite(vf_end) and np.all(np.isfinite(gf_end)) and vf_end < best_mc_fun:
            best_mc_fun = vf_end
            best_params = jsa._unpack_curved_params(jnp.asarray(res2.x, dtype=jnp.float64), Q0, d)

    assert best_params is not None
    mu, Q, log_s, A, C, W = best_params
    eye = jnp.eye(d, dtype=jnp.float64)[None, :, :]
    return jsa.FrozenAtlas(
        mus=mu[None, :],
        Ls=eye,
        L_invs=eye,
        log_det_Ls=jnp.zeros((1,), dtype=jnp.float64),
        pis=jnp.ones((1,), dtype=jnp.float64),
        acg_As=eye,
        acg_A_invs=eye,
        log_det_acg_As=jnp.zeros((1,), dtype=jnp.float64),
        pou_beta=2.0,
        t_df=5.0,
        infl=1.08,
        nerve_holonomy=float("nan"),
        n_nerve_edges=0,
        n_nerve_triangles=0,
        curved_Qs=Q[None, :, :],
        curved_log_ss=log_s[None, :],
        curved_As=A[None, :, :],
        curved_Cs=C[None, :, :],
        curved_Ws=W[None, :, :],
        curved_c_max=c_max,
    )


def _estimate_shell_scale_dense(log_prob_fn, mu, L, key, n_rays: int = 8) -> float:
    """Non-oracle radial-shell scale factor alpha = exp(median(s_star) - 0.5*log(d))."""
    d = mu.shape[0]
    raw = jax.random.normal(key, (n_rays, d), dtype=jnp.float64)
    us = raw / jnp.linalg.norm(raw, axis=-1, keepdims=True)
    mus = mu[None, :]
    Ls = L[None, :, :]
    L_invs = jnp.linalg.inv(L)[None, :, :]
    log_det_Ls = jnp.sum(jnp.log(jnp.diag(L)))[None]
    mask = jnp.ones((1,), dtype=jnp.float64)

    def fit_one(u):
        s_loc, tau, eps, delta = jsa.fit_ray_sas_t(
            log_prob_fn, 0, u, mus, Ls, L_invs, log_det_Ls, 2.0, 5.0, 1.08, chart_mask=mask
        )
        return s_loc + tau * jnp.sinh(eps / delta)

    s_stars = jax.vmap(fit_one)(us)
    s_med = float(jnp.median(s_stars))
    return float(math.exp(s_med - 0.5 * math.log(d)))


def _estimate_shell_scale_dplr(log_prob_fn, charts: jsa.DPLRCharts, key, n_rays: int = 8) -> float:
    """Non-oracle radial-shell scale factor for DPLR factor."""
    d = charts.mus.shape[1]
    raw = jax.random.normal(key, (n_rays, d), dtype=jnp.float64)
    us = raw / jnp.linalg.norm(raw, axis=-1, keepdims=True)
    mask = jnp.ones((1,), dtype=jnp.float64)

    def fit_one(u):
        s_loc, tau, eps, delta = jsa.dplr_fit_ray_sas_t(
            log_prob_fn,
            0,
            u,
            charts.mus,
            charts.diag_sqrt,
            charts.diag_inv_sqrt,
            charts.Qs,
            charts.c_fwd,
            charts.alphas,
            charts.log_det_Ls,
            2.0,
            5.0,
            1.08,
            chart_mask=mask,
        )
        return s_loc + tau * jnp.sinh(eps / delta)

    s_stars = jax.vmap(fit_one)(us)
    s_med = float(jnp.median(s_stars))
    return float(math.exp(s_med - 0.5 * math.log(d)))


def _run_dense_t5_mis(log_prob_fn, mu, L, exec_key, n_draws=N_DRAWS, df=5.0):
    d = mu.shape[0]
    L_inv = jnp.linalg.inv(L)
    log_det_L = jnp.sum(jnp.log(jnp.diag(L)))
    c_t = float(gammaln(0.5 * (df + d)) - gammaln(0.5 * df) - 0.5 * d * math.log(df * math.pi))
    k_g, k_chi = jax.random.split(exec_key)
    g = jax.random.normal(k_g, (n_draws, d), dtype=jnp.float64)
    chi2 = 2.0 * jax.random.gamma(k_chi, 0.5 * df, shape=(n_draws, 1), dtype=jnp.float64)
    z_t = g / jnp.sqrt(chi2 / df)
    draws = mu[None, :] + z_t @ L.T
    whitened = (draws - mu[None, :]) @ L_inv.T
    maha_sq = jnp.sum(whitened**2, axis=-1)
    log_q = c_t - log_det_L - 0.5 * (df + d) * jnp.log1p(maha_sq / df)
    lp = jax.vmap(log_prob_fn)(draws)
    log_w_raw = lp - log_q
    jax.block_until_ready((draws, log_w_raw))
    return np.asarray(draws, dtype=np.float64), np.asarray(log_w_raw, dtype=np.float64)


def _run_dplr_t5_scaled(log_prob_fn, charts: jsa.DPLRCharts, scale: float, exec_key, n_draws=N_DRAWS, df=5.0):
    """Run DPLR Student-t (df=5) with factor scaled by `scale` (i.e. L -> scale * L)."""
    d = charts.mus.shape[1]
    scaled_charts = jsa.DPLRCharts(
        mus=charts.mus,
        diag_sqrt=charts.diag_sqrt / scale,
        diag_inv_sqrt=charts.diag_inv_sqrt * scale,
        Qs=charts.Qs,
        c_fwd=charts.c_fwd,
        c_inv=charts.c_inv,
        alphas=charts.alphas,
        log_det_Ls=charts.log_det_Ls + d * math.log(scale),
        max_bulk_spread=charts.max_bulk_spread,
    )
    draws, log_w_norm, log_z_hat = jsa.run_dplr_student_t_balance_mis(
        log_prob_fn, scaled_charts, exec_key, n_draws=n_draws, df=df
    )
    log_w_raw = np.asarray(log_w_norm, dtype=np.float64) + float(log_z_hat) + math.log(n_draws)
    return np.asarray(draws, dtype=np.float64), log_w_raw


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-b2", action="store_true")
    args = parser.parse_args()

    t0_all = time.perf_counter()
    rows: list[dict[str, Any]] = []

    if not args.only_b2:
        # =====================================================================
        # ABLATION A: Map + Gaussian base vs Map + t5 base vs Map + Radial Jet
        # =====================================================================
        print("=== Ablation A: Curved Map Base-Law Isolation ===", flush=True)
        for tname in ["rosenbrock_10d", "neals_funnel_10d"]:
            target = get_target(tname)
            ref_samples = np.asarray(
                target.exact_sample(jax.random.PRNGKey(7777), N_REF_SAMPLES), dtype=np.float64
            )
            for seed in range(5):
                plan_key = jax.random.PRNGKey(seed * 101 + 17)
                exec_key = jax.random.PRNGKey(seed * 101 + 83)
                mus, Ls = jsa.discover_charts(target.log_prob, target.dim, plan_key)
                atlas = jsa.plan_atlas(
                    target.log_prob,
                    mus,
                    Ls,
                    plan_key,
                    n_pilot_rays=N_PILOT_RAYS,
                    enable_curved=True,
                )
                assert atlas.curved_Qs is not None, f"Curved chart did not activate on {tname} seed {seed}"
                for base in ["gaussian_rqmc", "t5", "radial_jet"]:
                    draws, log_w_raw = _eval_curved_with_base(target.log_prob, atlas, exec_key, base=base)
                    st = _eval_is_stats(draws, log_w_raw, true_log_z=0.0, ref_samples=ref_samples, seed=seed)
                    row = {
                        "ablation": "A_curved_base",
                        "target": tname,
                        "dim": target.dim,
                        "method": f"map_{base}",
                        "seed": seed,
                        **st,
                    }
                    rows.append(row)
                    print(
                        f"  {tname:18s} {row['method']:18s} s={seed} "
                        f"ESS={st['ess_pct']:5.1f}% dlogZ={st['log_z_signed_err']:+7.4f} "
                        f"khat={st['pareto_khat']:+5.2f} SWD={st['swd']:.3f}",
                        flush=True,
                    )

        # =====================================================================
        # ABLATION B1: Scale-Matched Student-t (df=5) vs Mode-Hessian t_5 vs Jet-IS
        # =====================================================================
        print("\n=== Ablation B1: Scale-Matched Student-t (df=5) ===", flush=True)
        # B1.1: student_t_10d (Dense, 5 seeds)
        target_t = get_target("student_t_10d")
        ref_t = np.asarray(target_t.exact_sample(jax.random.PRNGKey(7777), N_REF_SAMPLES), dtype=np.float64)
        for seed in range(5):
            plan_key = jax.random.PRNGKey(seed * 101 + 17)
            exec_key = jax.random.PRNGKey(seed * 101 + 83)
            mus, Ls = jsa.discover_charts(target_t.log_prob, target_t.dim, plan_key)
            mu0, L0 = mus[0], Ls[0]
            scale = _estimate_shell_scale_dense(target_t.log_prob, mu0, L0, plan_key, n_rays=8)
            # Mode-Hessian t5
            d1, lw1 = _run_dense_t5_mis(target_t.log_prob, mu0, L0, exec_key)
            st1 = _eval_is_stats(d1, lw1, 0.0, ref_t, seed)
            # Shell-scaled t5
            d2, lw2 = _run_dense_t5_mis(target_t.log_prob, mu0, L0 * scale, exec_key)
            st2 = _eval_is_stats(d2, lw2, 0.0, ref_t, seed)
            # Jet-IS (PoU)
            atlas = jsa.plan_atlas(target_t.log_prob, mus, Ls, plan_key, n_pilot_rays=N_PILOT_RAYS, enable_curved=False)
            d3, lwn3, lz3, _ = jsa.execute_frozen_atlas(
                target_t.log_prob, atlas, exec_key, total_rays=TOTAL_RAYS, n_radial_pairs=N_RADIAL_PAIRS
            )
            lw3 = np.asarray(lwn3, dtype=np.float64) + float(lz3) + math.log(N_DRAWS)
            st3 = _eval_is_stats(np.asarray(d3, dtype=np.float64), lw3, 0.0, ref_t, seed)
            for mname, st in [("mode_hessian_t5", st1), ("shell_scaled_t5", st2), ("jet_is_pou", st3)]:
                row = {"ablation": "B1_scale_matched_t5", "target": "student_t_10d", "dim": 10, "method": mname, "seed": seed, "shell_scale": scale, **st}
                rows.append(row)
                print(
                    f"  student_t_10d      {mname:18s} s={seed} alpha={scale:.3f} "
                    f"ESS={st['ess_pct']:5.1f}% |dlogZ|={st['log_z_abs_err']:.4f} "
                    f"khat={st['pareto_khat']:+5.2f} SWD={st['swd']:.3f}",
                    flush=True,
                )

        # B1.2: Spiked Student-t (nu=3) at d=100 and d=500 (DPLR, 3 seeds)
        for d in [100, 500]:
            bt = make_spiked_student_t(d, nu=3.0)
            charts = build_dplr_charts_from_modes(
                bt.log_prob,
                bt.known_modes,
                jax.random.PRNGKey(42 + d),
                rank=16,
                m_lanczos=28,
                m_diag_probes=64,
            )
            for seed in range(3):
                plan_key = jax.random.PRNGKey(seed * 131 + d)
                exec_key = jax.random.PRNGKey(seed * 131 + d + 5000)
                scale = _estimate_shell_scale_dplr(bt.log_prob, charts, plan_key, n_rays=8)
                d1, lw1 = _run_dplr_t5_scaled(bt.log_prob, charts, 1.0, exec_key)
                st1 = _eval_is_stats(d1, lw1, 0.0, None, seed)
                d2, lw2 = _run_dplr_t5_scaled(bt.log_prob, charts, scale, exec_key)
                st2 = _eval_is_stats(d2, lw2, 0.0, None, seed)
                fatlas = jsa.dplr_plan_atlas(bt.log_prob, charts, plan_key, n_pilot_rays=N_PILOT_RAYS)
                d3, lwn3, lz3, _ = jsa.dplr_execute_frozen_atlas(
                    bt.log_prob, fatlas, exec_key, total_rays=TOTAL_RAYS, n_radial_pairs=N_RADIAL_PAIRS
                )
                lw3 = np.asarray(lwn3, dtype=np.float64) + float(lz3) + math.log(N_DRAWS)
                st3 = _eval_is_stats(np.asarray(d3, dtype=np.float64), lw3, 0.0, None, seed)
                for mname, st in [("dplr_mode_t5", st1), ("dplr_shell_t5", st2), ("dplr_jet_is", st3)]:
                    row = {"ablation": "B1_scale_matched_t5", "target": f"spiked_t_nu3_{d}d", "dim": d, "method": mname, "seed": seed, "shell_scale": scale, **st}
                    rows.append(row)
                    print(
                        f"  spiked_t_{d}d      {mname:18s} s={seed} alpha={scale:.3f} "
                        f"ESS={st['ess_pct']:5.1f}% |dlogZ|={st['log_z_abs_err']:.4f} "
                        f"khat={st['pareto_khat']:+5.2f}",
                        flush=True,
                    )

    # =========================================================================
    # ABLATION B2: Mass-Covering alpha-divergence (alpha=2) vs Reverse-KL ELBO
    # =========================================================================
    print("\n=== Ablation B2: Mass-Covering alpha=2 Refinement vs Reverse-KL ===", flush=True)
    pdb_es = load_posteriordb_model("eight_schools_centered")
    b2_targets = [
        ("rosenbrock_10d", get_target("rosenbrock_10d").log_prob, 10, 0.0, 5),
        ("neals_funnel_10d", get_target("neals_funnel_10d").log_prob, 10, 0.0, 5),
        ("eight_schools_centered", pdb_es.log_prob, pdb_es.dim, EIGHT_SCHOOLS_LOG_Z, 3),
    ]
    for tname, lp_fn, d, true_lz, n_seeds in b2_targets:
        for seed in range(n_seeds):
            plan_key = jax.random.PRNGKey(seed * 101 + 17)
            exec_key = jax.random.PRNGKey(seed * 101 + 83)

            # Standard Reverse-KL curved atlas
            mus, Ls = jsa.discover_charts(lp_fn, d, plan_key)
            atlas_rkl = jsa.plan_atlas(lp_fn, mus, Ls, plan_key, n_pilot_rays=N_PILOT_RAYS, enable_curved=True)
            d_rkl, lw_rkl = _eval_curved_with_base(lp_fn, atlas_rkl, exec_key, base="radial_jet")
            st_rkl = _eval_is_stats(d_rkl, lw_rkl, true_lz, None, seed)

            # Mass-covering alpha=2 curved atlas (evaluated with radial jet AND Gaussian base)
            atlas_mc = _fit_mass_covering_curved_atlas(lp_fn, d, plan_key, alpha=2.0)
            d_mc_jet, lw_mc_jet = _eval_curved_with_base(lp_fn, atlas_mc, exec_key, base="radial_jet")
            st_mc_jet = _eval_is_stats(d_mc_jet, lw_mc_jet, true_lz, None, seed)
            d_mc_g, lw_mc_g = _eval_curved_with_base(lp_fn, atlas_mc, exec_key, base="gaussian_rqmc")
            st_mc_g = _eval_is_stats(d_mc_g, lw_mc_g, true_lz, None, seed)

            for mname, st in [
                ("rkl_map_jet", st_rkl),
                ("alpha2_map_jet", st_mc_jet),
                ("alpha2_map_gauss", st_mc_g),
            ]:
                row = {"ablation": "B2_mass_covering", "target": tname, "dim": d, "method": mname, "seed": seed, **st}
                rows.append(row)
                print(
                    f"  {tname:22s} {mname:18s} s={seed} "
                    f"ESS={st['ess_pct']:5.1f}% dlogZ={st['log_z_signed_err']:+8.4f} "
                    f"khat={st['pareto_khat']:+5.2f}",
                    flush=True,
                )

    # Aggregate summary
    summary: dict[str, Any] = {"elapsed_sec": time.perf_counter() - t0_all, "groups": {}}
    keys = sorted({(r["ablation"], r["target"], r["method"]) for r in rows})
    for abl, tgt, mth in keys:
        grp = [r for r in rows if r["ablation"] == abl and r["target"] == tgt and r["method"] == mth]
        ess = np.array([r["ess_pct"] for r in grp])
        dlz = np.array([r["log_z_signed_err"] for r in grp])
        adz = np.array([r["log_z_abs_err"] for r in grp])
        kh = np.array([r["pareto_khat"] for r in grp])
        swd = np.array([r["swd"] for r in grp])
        summary["groups"][f"{abl}|{tgt}|{mth}"] = {
            "n_seeds": len(grp),
            "ess_pct_mean": float(np.mean(ess)),
            "ess_pct_sd": float(np.std(ess, ddof=1)) if len(grp) > 1 else 0.0,
            "log_z_signed_mean": float(np.mean(dlz)),
            "log_z_signed_sd": float(np.std(dlz, ddof=1)) if len(grp) > 1 else 0.0,
            "log_z_abs_mean": float(np.mean(adz)),
            "log_z_abs_sd": float(np.std(adz, ddof=1)) if len(grp) > 1 else 0.0,
            "n_below_truth": int(np.sum(dlz < 0.0)),
            "khat_mean": float(np.nanmean(kh)),
            "khat_sd": float(np.nanstd(kh, ddof=1)) if len(grp) > 1 else 0.0,
            "swd_mean": float(np.nanmean(swd)) if not np.all(np.isnan(swd)) else float("nan"),
        }

    suffix = "_b2" if args.only_b2 else ""
    out_csv = PAPER_DIR / "results" / f"ablations{suffix}.csv"
    out_json = PAPER_DIR / "results" / f"ablations{suffix}.json"
    # Ensure consistent keys across rows (shell_scale only in B1)
    all_keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    norm_rows = [{k: r.get(k, float("nan")) for k in all_keys} for r in rows]
    write_results_csv(norm_rows, out_csv)
    write_results_json({"rows": norm_rows, "summary": summary}, out_json)
    print(f"\nSaved {len(rows)} rows to {out_csv} and {out_json} in {summary['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
