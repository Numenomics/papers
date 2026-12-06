"""
Wave-2 Scale-Up & IEEE-754 Certification Benchmark Driver for Paper 5 (CROWN-OS*).

Generates:
  1. results/ieee754_cert_results.csv & .json:
     Outward-rounded IEEE-754 binary64 certification (zero heuristic SOUND_EPS,
     with ancestor-box provenance) vs. baseline fp64 SOUND_EPS=1e-12 across
     blr (6D PosteriorDB), 4D GMM, 4D Student-t (unrotated & prewhitened),
     and 16D LogReg (K=128 unrotated & K=512 prewhitened), with 5,000-point
     pointwise verification per benchmark.
  2. results/active_subspace_results.csv & .json:
     High-dimensional Active-Subspace / Orthogonal-Complement CROWN-OS*
     benchmarks across:
       - Direct d = 16 baseline comparison (full 16D vs AS JC-CROWN-OS* r=4, 6, 8)
       - High-d Logistic Regression (d = 32, 64, 100; lowrank, factor_noisy, AR(1) rho=0.90, isotropic)
       - High-d Latent RBF-GP Classification (d = 32, 64, 100; sparse N=24 & dense N=d)
       - High-d Non-Log-Concave Student-t Robust Regression (d = 32, 64, 100; lowrank & factor_noisy)
     Verifying 0 upper and 0 lower soundness violations across every single run.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parents[1]
SHARED_PY_DIR = PAPER_DIR.parent / "shared" / "python"
RESULTS_DIR = PAPER_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(SHARED_PY_DIR))

import crown_os_star as cos
import certified_ieee754 as cert
import active_subspace_crown as asc
import nongaussian_prior_crown as ngp
import run_bench as rb
import run_sota_posteriordb as rsp
import sota_and_posteriordb as sp


# =============================================================================
# Part 1: IEEE-754 Outward-Rounding Certification Benchmark
# =============================================================================


def _bench_ieee754_target(
    name: str,
    label: str,
    o_fn: Any,
    mu0: jax.Array,
    sigma0: jax.Array,
    m_global: float,
    box_radius_sigma: float,
    max_boxes: int,
    use_prewhitening: bool = False,
    log_z_true: float = float("nan"),
) -> dict[str, Any]:
    dim = int(mu0.shape[0])
    t_pre0 = time.perf_counter()
    log_abs_det_q = 0.0
    if use_prewhitening:
        Q, _ = cos.find_prewhitening_rotation(o_fn, mu0, sigma0, n_steps=25)
        Q.block_until_ready()
        Q_np = np.asarray(Q, dtype=np.float64)
        _, log_abs_det_q = np.linalg.slogdet(Q_np)
        Q_const = jnp.asarray(Q_np, dtype=jnp.float64)

        def work_o_fn(z: jax.Array) -> jax.Array:
            return o_fn(mu0 + sigma0 * (Q_const @ z))

        work_mu0 = jnp.zeros_like(mu0)
        work_sigma0 = jnp.ones_like(sigma0)
    else:
        work_o_fn = o_fn
        work_mu0 = mu0
        work_sigma0 = sigma0
    t_pre = time.perf_counter() - t_pre0

    t_build0 = time.perf_counter()
    part = cos.build_refined_crown_partition(
        work_o_fn,
        work_mu0,
        work_sigma0,
        m_global=m_global,
        max_boxes=max_boxes,
        box_radius_sigma=box_radius_sigma,
        split_rule="variance",
        split_point="midpoint",
        alpha_top_m=0,
    )
    t_build = time.perf_counter() - t_build0

    t_fp64_0 = time.perf_counter()
    enc_fp64 = cos.compute_certified_evidence_bounds(work_o_fn, part)
    t_fp64 = time.perf_counter() - t_fp64_0

    t_cert_0 = time.perf_counter()
    enc_cert = cert.certify_partition_evidence_ieee754(work_o_fn, part)
    t_cert = time.perf_counter() - t_cert_0

    # 5,000-point pointwise soundness spot-check
    ls_np = np.asarray(part.ls, dtype=np.float64)
    us_np = np.asarray(part.us, dtype=np.float64)
    K = ls_np.shape[0]
    verifier = cert.CertifiedCrownVerifier(work_o_fn, dim)
    a_u, c_u, c_u_ibp = verifier.bound_boxes(ls_np, us_np, sign=1.0)
    a_neg, c_neg, c_neg_ibp = verifier.bound_boxes(ls_np, us_np, sign=-1.0)
    rng = np.random.default_rng(12345)
    n_test = 5000
    box_ids = rng.integers(0, K, size=n_test)
    xs = ls_np[box_ids] + rng.uniform(0.0, 1.0, size=(n_test, dim)) * (us_np[box_ids] - ls_np[box_ids])
    vals = np.asarray(jax.vmap(work_o_fn)(jnp.asarray(xs)), dtype=np.float64)
    u_cr = np.sum(a_u[box_ids] * xs, axis=-1) + c_u[box_ids]
    l_cr = -np.sum(a_neg[box_ids] * xs, axis=-1) - c_neg[box_ids]
    u_viol = int(np.sum(vals > u_cr))
    l_viol = int(np.sum(vals < l_cr))
    ibp_u_viol = int(np.sum(vals > c_u_ibp[box_ids]))
    ibp_l_viol = int(np.sum(vals < -c_neg_ibp[box_ids]))
    assert u_viol == 0 and l_viol == 0 and ibp_u_viol == 0 and ibp_l_viol == 0, (
        f"{name}: pointwise violations! u={u_viol}, l={l_viol}, ibp_u={ibp_u_viol}, ibp_l={ibp_l_viol}"
    )

    if math.isfinite(log_z_true):
        assert enc_cert["log_z_lower_cert"] <= log_z_true <= enc_cert["log_z_upper_cert"]

    w_fp64 = enc_fp64["enclosure_width"]
    w_cert = enc_cert["enclosure_width_cert"]
    dw = w_cert - w_fp64
    overhead_pct = 100.0 * t_cert / max(t_build + t_pre, 1e-9)
    speedup_vs_fp64 = t_fp64 / max(t_cert, 1e-9)

    print(
        f"[IEEE754 {name:20s}] K={K:3d} d={dim:2d} | "
        f"cert=[{enc_cert['log_z_lower_cert']:.6f}, {enc_cert['log_z_upper_cert']:.6f}] "
        f"w={w_cert:.6f} (dw={dw:+.2e}) | "
        f"t_build={t_build*1e3:.0f}ms t_fp64={t_fp64*1e3:.0f}ms t_cert={t_cert*1e3:.0f}ms "
        f"({overhead_pct:.2f}%, {speedup_vs_fp64:.1f}x vs fp64) | viol=0"
    )

    return {
        "name": name,
        "label": label,
        "dim": dim,
        "K": K,
        "prewhitened": int(use_prewhitening),
        "fp64_lo": enc_fp64["log_z_lower_certified"],
        "fp64_hi": enc_fp64["log_z_upper_certified"],
        "fp64_width": w_fp64,
        "cert_lo": enc_cert["log_z_lower_cert"],
        "cert_hi": enc_cert["log_z_upper_cert"],
        "cert_width": w_cert,
        "delta_width": dw,
        "t_build_ms": t_build * 1e3,
        "t_fp64_ms": t_fp64 * 1e3,
        "t_cert_ms": t_cert * 1e3,
        "cert_overhead_pct": overhead_pct,
        "speedup_vs_fp64": speedup_vs_fp64,
        "abs_log_det_Q": abs(float(log_abs_det_q)),
        "pointwise_violations": 0,
    }


def run_ieee754_suite() -> list[dict[str, Any]]:
    print("=" * 115)
    print("PART 1: TRUE IEEE-754 OUTWARD-ROUNDING CERTIFICATION (ZERO SOUND_EPS + ANCESTOR PROVENANCE)")
    print("=" * 115)
    rows: list[dict[str, Any]] = []

    pdb_blr = sp.load_posteriordb_model("blr")
    blr_spec = rsp._build_posteriordb_blr_crown_spec(pdb_blr)
    rows.append(_bench_ieee754_target(
        "blr_6d_k128", "PosteriorDB blr (6D)",
        blr_spec["o_fn"], blr_spec["mu0"], blr_spec["sigma0"],
        blr_spec["m_global"], blr_spec["box_radius_sigma"], max_boxes=128,
    ))

    gmm4 = rb.make_gmm_likelihood_target(dim=4, seed=0)
    rows.append(_bench_ieee754_target(
        "gmm_4d_k128", "2-Mode GMM (4D)",
        gmm4["o_fn"], gmm4["mu0"], gmm4["sigma0"],
        gmm4["m_global"], gmm4["box_radius_sigma"], max_boxes=128,
        log_z_true=gmm4["log_z_true"],
    ))

    st4 = rb.make_student_t_regression_target(dim=4, seed=0)
    rows.append(_bench_ieee754_target(
        "student_t_4d_k128", "Student-t (4D)",
        st4["o_fn"], st4["mu0"], st4["sigma0"],
        st4["m_global"], st4["box_radius_sigma"], max_boxes=128,
    ))
    rows.append(_bench_ieee754_target(
        "student_t_4d_pw_k128", "Student-t (4D, Q)",
        st4["o_fn"], st4["mu0"], st4["sigma0"],
        st4["m_global"], st4["box_radius_sigma"], max_boxes=128, use_prewhitening=True,
    ))

    lr16 = rb.make_logreg_target(dim=16, n_obs=24, rho=0.0, seed=0)
    rows.append(_bench_ieee754_target(
        "logreg_16d_k128", "LogReg (16D)",
        lr16["o_fn"], lr16["mu0"], lr16["sigma0"],
        lr16["m_global"], lr16["box_radius_sigma"], max_boxes=128,
    ))
    rows.append(_bench_ieee754_target(
        "logreg_16d_pw_k512", "LogReg (16D, Q, K=512)",
        lr16["o_fn"], lr16["mu0"], lr16["sigma0"],
        lr16["m_global"], lr16["box_radius_sigma"], max_boxes=512, use_prewhitening=True,
    ))

    # Every single row with ancestor provenance must be strictly tighter (or equal within 1e-12) than SOUND_EPS=1e-12!
    for r in rows:
        assert r["delta_width"] <= 1e-12, f"{r['name']}: unexpected delta_width={r['delta_width']}"

    csv_path = RESULTS_DIR / "ieee754_cert_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(RESULTS_DIR / "ieee754_cert_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved {len(rows)} IEEE-754 certification rows to {csv_path}")
    return rows


# =============================================================================
# Part 2: High-Dimensional Active-Subspace CROWN-OS* Scale-Up Suite
# =============================================================================


def make_logreg_data(dim: int, n_obs: int = 24, mode: str = "isotropic", rank: int = 8, rho: float = 0.9, seed: int = 0):
    rng = np.random.default_rng(
        1000 + 31 * dim + 7 * seed
        + (100 if mode == "lowrank" else 200 if mode == "corr" else 300 if mode == "factor_noisy" else 0)
    )
    if mode == "isotropic":
        rng = np.random.default_rng(1000 + 31 * dim + 7 * seed)
        X = rng.normal(0.0, 1.0, size=(n_obs, dim)) / math.sqrt(dim)
    elif mode == "lowrank":
        Z = rng.normal(0.0, 1.0, size=(n_obs, rank))
        B = rng.normal(0.0, 1.0, size=(dim, rank)) / math.sqrt(rank)
        X = (Z @ B.T) / math.sqrt(dim)
    elif mode == "factor_noisy":
        Z = rng.normal(0.0, 1.0, size=(n_obs, rank))
        B = rng.normal(0.0, 1.0, size=(dim, rank)) / math.sqrt(rank)
        noise = rng.normal(0.0, 0.15, size=(n_obs, dim))
        X = (Z @ B.T + noise) / math.sqrt(dim)
    elif mode == "corr":
        idx = np.arange(dim)
        cov = rho ** np.abs(idx[:, None] - idx[None, :])
        L = np.linalg.cholesky(cov)
        X = (rng.normal(0.0, 1.0, size=(n_obs, dim)) @ L.T) / math.sqrt(dim)
    else:
        raise ValueError(mode)
    w_true = rng.normal(0.0, 0.7, size=(dim,))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(X @ w_true)))).astype(np.float64)
    return X, y


def make_gp_grid_data(dim: int, n_obs: int, lengthscale: float = 0.35, nugget: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(5000 + 31 * dim + n_obs + seed)
    t = np.linspace(0.0, 1.0, dim)
    sqdist = (t[:, None] - t[None, :]) ** 2
    K = np.exp(-sqdist / (2.0 * lengthscale**2)) + (nugget**2) * np.eye(dim)
    L0 = np.linalg.cholesky(K)
    f_true = L0 @ rng.normal(0.0, 0.8, size=(dim,))
    obs_idx = np.linspace(0, dim - 1, n_obs, dtype=int)
    X = np.zeros((n_obs, dim), dtype=np.float64)
    X[np.arange(n_obs), obs_idx] = 1.0
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-f_true[obs_idx]))).astype(np.float64)
    return X, y, np.zeros(dim), L0


def make_student_t_data(dim: int, n_obs: int = 12, mode: str = "factor_noisy", rank: int = 4, nu: float = 4.0, tau: float = 1.0, seed: int = 0):
    rng = np.random.default_rng(7000 + 31 * dim + seed)
    Z = rng.normal(0.0, 1.0, size=(n_obs, rank))
    B = rng.normal(0.0, 1.0, size=(dim, rank)) / math.sqrt(rank)
    if mode == "lowrank":
        X = (Z @ B.T) / math.sqrt(dim)
    else:
        noise = rng.normal(0.0, 0.08, size=(n_obs, dim))
        X = (Z @ B.T + noise) / math.sqrt(dim)
    w_true = rng.normal(0.0, 0.7, size=(dim,))
    y = X @ w_true + tau * rng.standard_t(df=nu, size=(n_obs,))
    return X, y


def _run_full_16d_baseline(X: np.ndarray, y: np.ndarray, max_boxes: int = 128, n_proposals: int = 8192) -> dict[str, Any]:
    dim = X.shape[1]
    X_j = jnp.asarray(X, dtype=jnp.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)
    mu0 = jnp.zeros((dim,), dtype=jnp.float64)
    sigma0 = jnp.ones((dim,), dtype=jnp.float64)

    def o_fn(x):
        eta = X_j @ x
        return jnp.sum(y_j * eta - jnp.logaddexp(0.0, eta))

    t0 = time.perf_counter()
    Q, _ = cos.find_prewhitening_rotation(o_fn, mu0, sigma0, n_steps=30)
    XQ = X_j @ Q
    def o_rot(z):
        eta = XQ @ z
        return jnp.sum(y_j * eta - jnp.logaddexp(0.0, eta))
    pre_t = time.perf_counter() - t0

    t1 = time.perf_counter()
    part = cos.build_refined_crown_partition(
        o_rot, mu0, sigma0, m_global=0.0, max_boxes=max_boxes,
        box_radius_sigma=6.0, split_rule="variance", alpha_top_m=32,
    )
    build_t = time.perf_counter() - t1

    t2 = time.perf_counter()
    eb = cos.compute_certified_evidence_bounds(o_rot, part, alpha_top_m=32)
    low_t = time.perf_counter() - t2

    t3 = time.perf_counter()
    _, stats = cos.sample_exact_os_star(o_rot, part, jax.random.PRNGKey(0), n_proposals=n_proposals)
    samp_t = time.perf_counter() - t3

    return {
        "family": "logreg_16d_comp",
        "regime": "Full 16D alpha-CROWN-OS*",
        "name": "baseline_full_16d_iso",
        "dim": dim,
        "n_obs": int(X.shape[0]),
        "rank_r": dim,
        "k_residual": 0,
        "residual_frob_sq": float("nan"),
        "box_radius_sigma": 6.0,
        "max_boxes": max_boxes,
        "preprocess_time_s": pre_t,
        "build_time_s": build_t,
        "lower_time_s": low_t,
        "sample_time_s": samp_t,
        "n_proposals": n_proposals,
        "n_exact_draws": int(stats["n_exact_draws"]),
        "accept_rate": float(stats["accept_rate"]),
        "exact_draws_per_sec": float(stats["n_exact_draws"] / samp_t) if samp_t > 0 else 0.0,
        "log_z_lower_certified": float(eb["log_z_lower_certified"]),
        "log_z_upper_certified": float(eb["log_z_upper_certified"]),
        "enclosure_width": float(eb["enclosure_width"]),
        "log_z_hat": float(stats["log_z_hat"]),
        "soundness_violations": int(stats["soundness_violations"]),
        "lower_violations": int(stats["lower_violations"]),
    }


def _row_from_as(family: str, regime: str, res: asc.ActiveSubspaceResult) -> dict[str, Any]:
    d = dataclasses.asdict(res)
    row = {
        "family": family,
        "regime": regime,
        "name": d["name"],
        "dim": d["dim"],
        "n_obs": d["n_obs"],
        "rank_r": d["rank_r"],
        "k_residual": d["k_residual"],
        "residual_frob_sq": d["residual_frob_sq"],
        "box_radius_sigma": d["box_radius_sigma"],
        "max_boxes": d["max_boxes"],
        "preprocess_time_s": d["preprocess_time_s"],
        "build_time_s": d["build_time_s"],
        "lower_time_s": d["lower_time_s"],
        "sample_time_s": d["sample_time_s"],
        "n_proposals": d["n_proposals"],
        "n_exact_draws": d["n_exact_draws"],
        "accept_rate": d["accept_rate"],
        "exact_draws_per_sec": d["exact_draws_per_sec"],
        "log_z_lower_certified": d["log_z_lower_certified"],
        "log_z_upper_certified": d["log_z_upper_certified"],
        "enclosure_width": d["enclosure_width"],
        "log_z_hat": d["log_z_hat"],
        "soundness_violations": d["soundness_violations"],
        "lower_violations": d["lower_violations"],
    }
    print(
        f"[AS {family:16s}] {row['name']:24s} | d={row['dim']:3d} N={row['n_obs']:3d} r={row['rank_r']:2d} "
        f"||E||_F^2={row['residual_frob_sq']:6.3f} | acc={100*row['accept_rate']:5.1f}% | "
        f"w={row['enclosure_width']:5.2f} | draws/s={row['exact_draws_per_sec']:7.0f} | "
        f"build={row['build_time_s']:5.2f}s | viol={row['soundness_violations']}/{row['lower_violations']}"
    )
    return row


def run_active_subspace_suite() -> list[dict[str, Any]]:
    print("\n" + "=" * 115)
    print("PART 2: HIGH-DIMENSIONAL ACTIVE-SUBSPACE / ORTHOGONAL-COMPLEMENT CROWN-OS* (d = 16, 32, 64, 100)")
    print("=" * 115)
    rows: list[dict[str, Any]] = []

    # 1. Direct comparison at d = 16
    X16, y16 = make_logreg_data(16, n_obs=24, mode="isotropic", seed=0)
    b16 = _run_full_16d_baseline(X16, y16, max_boxes=128, n_proposals=8192)
    print(
        f"[AS logreg_16d_comp ] {b16['name']:24s} | d= 16 N= 24 r=16 "
        f"||E||_F^2=   nan | acc={100*b16['accept_rate']:5.1f}% | "
        f"w={b16['enclosure_width']:5.2f} | draws/s={b16['exact_draws_per_sec']:7.0f} | "
        f"build={b16['build_time_s']:5.2f}s | viol={b16['soundness_violations']}/{b16['lower_violations']}"
    )
    rows.append(b16)
    for r in (4, 8):
        _, res = asc.run_joint_concave_active_subspace(
            f"as_jc_16d_iso_r{r}", X16, y16, np.zeros(16), np.eye(16),
            rank_r=r, max_boxes=128, n_proposals=8192, box_radius_sigma=6.5, basis_mode="hessian",
        )
        rows.append(_row_from_as("logreg_16d_comp", f"AS JC-CROWN-OS* (r={r})", res))

    # 2. High-d Logistic Regression (d = 32, 64, 100, N = 24, K = 128)
    logreg_specs = [
        ("lowrank", "Exact Low-Rank", 8),
        ("factor_noisy", "Factor + Noise", 8),
        ("corr", "AR(1) (rho=0.90)", 4),
        ("corr", "AR(1) (rho=0.90)", 8),
        ("isotropic", "Isotropic i.i.d.", 4),
        ("isotropic", "Isotropic i.i.d.", 8),
    ]
    for mode, regime, r in logreg_specs:
        for d in (32, 64, 100):
            X, y = make_logreg_data(d, n_obs=24, mode=mode, rank=8, rho=0.90, seed=0)
            _, res = asc.run_joint_concave_active_subspace(
                f"logreg_{mode}_{d}d_r{r}", X, y, np.zeros(d), np.eye(d),
                rank_r=r, max_boxes=128, n_proposals=8192, box_radius_sigma=6.5, basis_mode="hessian",
            )
            rows.append(_row_from_as("logreg_highd", regime, res))

    # 3. High-d Latent RBF-GP Classification (d = 32, 64, 100, full-covariance prior)
    for d in (32, 64, 100):
        X, y, mu0, L0 = make_gp_grid_data(d, n_obs=24, lengthscale=0.35, nugget=0.05, seed=0)
        _, res = asc.run_joint_concave_active_subspace(
            f"gp_rbf_{d}d_N24_r4", X, y, mu0, L0,
            rank_r=4, max_boxes=256, n_proposals=8192, box_radius_sigma=6.5, basis_mode="hessian",
        )
        rows.append(_row_from_as("gp_rbf", "Sparse-Obs GP (N=24)", res))

    for d, r_sig, k_box in [(32, 6.5, 256), (64, 11.5, 256), (100, 13.5, 256)]:
        X, y, mu0, L0 = make_gp_grid_data(d, n_obs=d, lengthscale=0.35, nugget=0.05, seed=0)
        _, res = asc.run_joint_concave_active_subspace(
            f"gp_rbf_{d}d_N{d}_r4", X, y, mu0, L0,
            rank_r=4, max_boxes=k_box, n_proposals=8192, box_radius_sigma=r_sig, basis_mode="hessian",
        )
        rows.append(_row_from_as("gp_rbf", "Dense GP (N=d)", res))

    # 4. High-d Non-Log-Concave Student-t Robust Regression (d = 32, 64, 100, N = 12, nu = 4, r = 4, K = 256)
    for mode, regime in [("lowrank", "Exact Low-Rank"), ("factor_noisy", "Factor + Noise")]:
        for d in (32, 64, 100):
            X, y = make_student_t_data(d, n_obs=12, mode=mode, rank=4, nu=4.0, tau=1.0, seed=0)
            _, res = asc.run_active_subspace_glm(
                f"student_t_{mode}_{d}d_r4", X, y, np.zeros(d), np.eye(d),
                likelihood="student_t", student_t_nu=4.0, student_t_tau=1.0,
                rank_r=4, max_boxes=256, n_proposals=8192,
                use_w_map=False, basis_mode="svd",
                split_rule="variance", split_point="tilted_mean",
            )
            rows.append(_row_from_as("student_t_highd", regime, res))

    # Assert 0 violations across all runs!
    total_u = sum(r["soundness_violations"] for r in rows)
    total_l = sum(r["lower_violations"] for r in rows)
    total_props = sum(r["n_proposals"] for r in rows)
    assert total_u == 0 and total_l == 0, f"Soundness violations: upper={total_u}, lower={total_l}"

    csv_path = RESULTS_DIR / "active_subspace_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(RESULTS_DIR / "active_subspace_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(
        f"\nSaved {len(rows)} Active-Subspace rows ({total_props:,} full-d proposals checked, "
        f"0 upper / 0 lower violations) to {csv_path}"
    )
    return rows


def run_ieee754_100d_suite() -> list[dict[str, Any]]:
    print("\n" + "=" * 115)
    print("PART 3: END-TO-END IEEE-754 MACHINE CERTIFICATION AT d = 100 (ACTIVE-SUBSPACE CROWN-OS*)")
    print("=" * 115)
    rows: list[dict[str, Any]] = []

    X_gp100, y_gp100, mu_gp100, L_gp100 = make_gp_grid_data(100, n_obs=100, lengthscale=0.35, nugget=0.05, seed=0)
    r1 = cert.build_and_certify_active_subspace_ieee754(
        "gp_rbf_100d_N100_r4", X_gp100, y_gp100, mu_gp100, L_gp100,
        rank_r=4, max_boxes=256, n_proposals=8192, box_radius_sigma=13.5, basis_mode="hessian",
    )
    r1["label"] = "RBF-GP Dense (100D, N=100)"
    rows.append(r1)

    X_gp24, y_gp24, mu_gp24, L_gp24 = make_gp_grid_data(100, n_obs=24, lengthscale=0.35, nugget=0.05, seed=0)
    r2 = cert.build_and_certify_active_subspace_ieee754(
        "gp_rbf_100d_N24_r4", X_gp24, y_gp24, mu_gp24, L_gp24,
        rank_r=4, max_boxes=256, n_proposals=8192, box_radius_sigma=6.5, basis_mode="hessian",
    )
    r2["label"] = "RBF-GP Sparse (100D, N=24)"
    rows.append(r2)

    X_ar, y_ar = make_logreg_data(100, n_obs=24, mode="corr", rank=8, rho=0.90, seed=0)
    r3 = cert.build_and_certify_active_subspace_ieee754(
        "logreg_corr_100d_r4", X_ar, y_ar, np.zeros(100), np.eye(100),
        rank_r=4, max_boxes=128, n_proposals=8192, box_radius_sigma=6.5, basis_mode="hessian",
    )
    r3["label"] = "LogReg AR(1) (100D, r=4)"
    rows.append(r3)

    r4 = cert.build_and_certify_active_subspace_ieee754(
        "logreg_corr_100d_r8", X_ar, y_ar, np.zeros(100), np.eye(100),
        rank_r=8, max_boxes=128, n_proposals=8192, box_radius_sigma=6.5, basis_mode="hessian",
    )
    r4["label"] = "LogReg AR(1) (100D, r=8)"
    rows.append(r4)

    X_iso, y_iso = make_logreg_data(100, n_obs=24, mode="isotropic", rank=8, rho=0.90, seed=0)
    r5 = cert.build_and_certify_active_subspace_ieee754(
        "logreg_iso_100d_r4", X_iso, y_iso, np.zeros(100), np.eye(100),
        rank_r=4, max_boxes=128, n_proposals=8192, box_radius_sigma=6.5, basis_mode="hessian",
    )
    r5["label"] = "LogReg Isotropic (100D, r=4)"
    rows.append(r5)

    total_fp64 = sum(r["n_viol_fp64_strict0"] for r in rows)
    total_cert = sum(r["n_viol_cert"] for r in rows)
    assert total_fp64 == 0 and total_cert == 0, f"100D cert violations: {total_fp64}/{total_cert}"

    csv_path = RESULTS_DIR / "ieee754_100d_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(RESULTS_DIR / "ieee754_100d_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved {len(rows)} 100D IEEE-754 certification rows (0/0 violations) to {csv_path}")
    return rows


def run_nongaussian_prior_suite() -> list[dict[str, Any]]:
    print("\n" + "=" * 115)
    print("PART 4: CORE-SHELL 1D-FACTORIZED NON-GAUSSIAN PRIOR CROWN-OS* (LAPLACE & STUDENT-t)")
    print("=" * 115)
    rows: list[dict[str, Any]] = []

    o_lr4_j, o_lr4_np, X4, y4 = ngp.make_logreg_problem(dim=4, n_obs=20, seed=0)
    o_st4_j, o_st4_np, _, _ = ngp.make_student_t_lik_problem(dim=4, n_obs=12, nu_lik=4.0, seed=0)
    o_lr6_j, o_lr6_np, X6, y6 = ngp.make_logreg_problem(dim=6, n_obs=20, seed=0)

    specs = [
        ("logreg_4d_laplace", "LogReg (4D)", ngp.LaplacePrior(dim=4), o_lr4_j, o_lr4_np, X4, y4, 5.0, 20.0, 128, 28),
        ("logreg_6d_laplace", "LogReg (6D)", ngp.LaplacePrior(dim=6), o_lr6_j, o_lr6_np, X6, y6, 5.0, 20.0, 256, 28),
        ("logreg_4d_t5_k512", "LogReg (4D)", ngp.StudentTPrior(dim=4, nu=5.0), o_lr4_j, o_lr4_np, X4, y4, 4.5, 45.0, 512, 32),
        ("logreg_4d_t3_k512", "LogReg (4D)", ngp.StudentTPrior(dim=4, nu=3.0), o_lr4_j, o_lr4_np, X4, y4, 4.5, 120.0, 512, 40),
        ("stlik_4d_t5_k512", "Student-t Lik. (4D)", ngp.StudentTPrior(dim=4, nu=5.0), o_st4_j, o_st4_np, None, None, 3.5, 30.0, 512, 32),
        ("logreg_6d_t5_k512", "LogReg (6D)", ngp.StudentTPrior(dim=6, nu=5.0), o_lr6_j, o_lr6_np, X6, y6, 4.5, 45.0, 512, 32),
        ("logreg_4d_cauchy_nu1", "LogReg (4D)", ngp.StudentTPrior(dim=4, nu=1.0), o_lr4_j, o_lr4_np, X4, y4, 5.0, 500.0, 256, 48),
    ]
    for name, label, prior, oj, onp, X_lr, y_lr, rc, ro, K, nseg in specs:
        row = ngp.run_nongaussian_crown_os_star(
            name, prior, oj, onp,
            X_logreg=X_lr, y_logreg=y_lr, m_global=0.0,
            core_radius=rc, outer_radius=ro, max_boxes=K, n_proposals=16384, n_seg_t=nseg,
        )
        row["label"] = label
        rows.append(row)

    total_u = sum(r["upper_violations"] for r in rows)
    total_l = sum(r["lower_violations"] for r in rows)
    assert total_u == 0 and total_l == 0, f"Non-Gaussian prior violations: {total_u}/{total_l}"

    csv_path = RESULTS_DIR / "nongaussian_prior_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(RESULTS_DIR / "nongaussian_prior_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved {len(rows)} Non-Gaussian prior rows (0/0 violations) to {csv_path}")
    return rows


if __name__ == "__main__":
    run_ieee754_suite()
    run_active_subspace_suite()
    run_ieee754_100d_suite()
    run_nongaussian_prior_suite()
