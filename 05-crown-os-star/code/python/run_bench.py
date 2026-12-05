"""
Benchmark runner for Paper 5: CROWN-Accelerated Piecewise-Tilted OS* Exact Sampling.

Runs four benchmark experiments on CPU with synchronized checkpoint timings,
separate preprocessing/build/lower-bound/sampling clocks, global-ceiling
interior candidates for all methods, and full upper/lower runtime diagnostics:
  1. Dimensional scaling (2D-16D) on Bayesian Logistic Regression (K=128, plus 16D K=512):
     alpha-CROWN-OS* (optimized tangents + variance-weighted split + affine-fused Q) vs
     CROWN-OS* (midpoint tangents) vs Unrefined CROWN-OS* (K=1) vs IBP-OS*.
  2. Non-log-concave & nonlinear model zoo:
     4D Multimodal GMM (exact log Z, tilted-mean split + lower alpha-CROWN),
     4D Student-t robust regression (K=128 & K=512 + lower alpha-CROWN),
     7D 1-hidden-layer tanh BNN and 7D ReLU BNN (tilted-mean split + lower alpha-CROWN).
  3. Pre-whitening orthogonal rotation Q in O(d) & alpha-CROWN ablation on
     correlated Bayesian Logistic Regression (rho=0.85, d in {4, 6, 8}).
  4. Evidence enclosure [log L_tot, log U_tot] convergence vs K
     in {1, 4, 16, 64, 128, 256, 512} for alpha-CROWN-OS* vs CROWN-OS* vs IBP-OS*.

Writes:
  - results/bench_results.csv
  - results/convergence_results.csv
  - results/bench_summary.json
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[2]
SHARED_PY_DIR = PAPER_DIR.parent / "shared" / "python"
sys.path.insert(0, str(PAPER_DIR / "code" / "python"))
sys.path.insert(0, str(SHARED_PY_DIR))

from bench_bridge import write_results_csv, write_results_json
import crown_os_star as cos


# =============================================================================
# Target Constructors (Factorized Gaussian Prior + Differentiable o(x))
# =============================================================================


def make_logreg_target(
    dim: int,
    n_obs: int = 24,
    rho: float = 0.0,
    prior_std: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Bayesian logistic regression with N(0, prior_std^2 I) prior and m_global = 0."""
    rng = np.random.default_rng(1000 + 31 * dim + 7 * seed + int(100 * rho))
    if rho > 0.0:
        idx = np.arange(dim)
        cov = rho ** np.abs(idx[:, None] - idx[None, :])
        L = np.linalg.cholesky(cov)
        X_np = rng.normal(0.0, 1.0, size=(n_obs, dim)) @ L.T
    else:
        X_np = rng.normal(0.0, 1.0, size=(n_obs, dim))
    X_np = X_np / math.sqrt(dim)
    w_true = rng.normal(0.0, 0.7, size=(dim,))
    logits_true = X_np @ w_true
    probs_true = 1.0 / (1.0 + np.exp(-logits_true))
    y_np = rng.binomial(1, probs_true).astype(np.float64)

    X = jnp.asarray(X_np, dtype=jnp.float64)
    y = jnp.asarray(y_np, dtype=jnp.float64)

    def o_fn(x: jax.Array) -> jax.Array:
        logits = X @ x
        return jnp.sum(y * logits - jnp.logaddexp(0.0, logits))

    return {
        "name": f"logreg_{dim}d" if rho == 0.0 else f"logreg_corr_{dim}d",
        "dim": dim,
        "o_fn": o_fn,
        "mu0": jnp.zeros((dim,), dtype=jnp.float64),
        "sigma0": jnp.full((dim,), prior_std, dtype=jnp.float64),
        "m_global": 0.0,  # log Bernoulli likelihood <= 0 everywhere
        "log_z_true": float("nan"),
        "box_radius_sigma": 6.0,
    }


def make_gmm_likelihood_target(dim: int = 4, seed: int = 0) -> dict[str, Any]:
    """
    Multimodal 2-component Gaussian mixture likelihood with N(0, I) prior.
    Exact log Z is available in closed form.
    """
    rng = np.random.default_rng(2000 + seed)
    c1_np = np.zeros(dim, dtype=np.float64)
    c2_np = np.zeros(dim, dtype=np.float64)
    c1_np[:2] = np.array([1.8, -1.4])
    c2_np[:2] = np.array([-1.8, 1.4])
    if dim > 2:
        delta = rng.uniform(-0.4, 0.4, size=(dim - 2,))
        c1_np[2:] = delta
        c2_np[2:] = -delta

    c1 = jnp.asarray(c1_np, dtype=jnp.float64)
    c2 = jnp.asarray(c2_np, dtype=jnp.float64)
    s_lik = 0.85
    w1, w2 = 0.4, 0.6

    def o_fn(x: jax.Array) -> jax.Array:
        q1 = -0.5 * jnp.sum(((x - c1) / s_lik) ** 2)
        q2 = -0.5 * jnp.sum(((x - c2) / s_lik) ** 2)
        return jnp.log(w1 * jnp.exp(q1) + w2 * jnp.exp(q2))

    def _comp_log_z(c: jax.Array) -> jax.Array:
        return 0.5 * dim * jnp.log(s_lik**2 / (1.0 + s_lik**2)) - 0.5 * jnp.sum(c**2) / (
            1.0 + s_lik**2
        )

    true_log_z = float(
        jnp.logaddexp(jnp.log(w1) + _comp_log_z(c1), jnp.log(w2) + _comp_log_z(c2))
    )
    return {
        "name": f"gmm_2mode_{dim}d",
        "dim": dim,
        "o_fn": o_fn,
        "mu0": jnp.zeros((dim,), dtype=jnp.float64),
        "sigma0": jnp.ones((dim,), dtype=jnp.float64),
        "m_global": 0.0,  # log(w1*exp(q1) + w2*exp(q2)) <= log(w1 + w2) = 0
        "log_z_true": true_log_z,
        "box_radius_sigma": 6.0,
    }


def make_student_t_regression_target(
    dim: int = 4, n_obs: int = 20, nu: float = 3.0, seed: int = 0
) -> dict[str, Any]:
    """Robust Bayesian linear regression with heavy-tailed Student-t(nu) noise and outliers."""
    rng = np.random.default_rng(3000 + seed)
    X_np = rng.normal(0.0, 1.0, size=(n_obs, dim)) / math.sqrt(dim)
    w_true = rng.normal(0.0, 0.8, size=(dim,))
    noise = rng.normal(0.0, 0.6, size=(n_obs,))
    noise[:3] += np.array([5.0, -4.5, 4.0])  # heavy outliers
    y_np = X_np @ w_true + noise

    X = jnp.asarray(X_np, dtype=jnp.float64)
    y = jnp.asarray(y_np, dtype=jnp.float64)
    scale = 1.0

    def o_fn(x: jax.Array) -> jax.Array:
        resid = (y - X @ x) / scale
        return -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p((resid**2) / nu))

    return {
        "name": f"student_t_reg_{dim}d",
        "dim": dim,
        "o_fn": o_fn,
        "mu0": jnp.zeros((dim,), dtype=jnp.float64),
        "sigma0": jnp.ones((dim,), dtype=jnp.float64),
        "m_global": 0.0,  # -0.5*(nu+1)*sum(log1p(r^2/nu)) <= 0 everywhere
        "log_z_true": float("nan"),
        "box_radius_sigma": 6.0,
    }


def make_bnn_target(
    activation: str = "tanh",
    n_obs: int = 12,
    n_hidden: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    """
    1-hidden-layer BNN posterior (1 input -> n_hidden -> 1 output):
      theta = [W1 (n_hidden), b1 (n_hidden), W2 (n_hidden), b2 (1)]
      dim = 3 * n_hidden + 1 (7D for n_hidden=2).
    Exercises bilinear dot_general/mul + tanh or ReLU relaxations.
    """
    rng = np.random.default_rng(4000 + seed + (0 if activation == "tanh" else 17))
    x_obs_np = rng.uniform(-1.5, 1.5, size=(n_obs, 1))
    y_obs_np = 0.6 * np.sin(1.2 * x_obs_np[:, 0]) + rng.normal(0.0, 0.5, size=(n_obs,))
    x_obs = jnp.asarray(x_obs_np, dtype=jnp.float64)
    y_obs = jnp.asarray(y_obs_np, dtype=jnp.float64)
    dim = 3 * n_hidden + 1
    obs_sigma = 0.8

    def o_fn(theta: jax.Array) -> jax.Array:
        W1 = theta[0:n_hidden].reshape((1, n_hidden))
        b1 = theta[n_hidden : 2 * n_hidden]
        W2 = theta[2 * n_hidden : 3 * n_hidden]
        b2 = theta[3 * n_hidden]
        pre = x_obs @ W1 + b1
        if activation == "tanh":
            h = jnp.tanh(pre)
        else:
            h = jnp.maximum(0.0, pre)
        pred = h @ W2 + b2
        return -0.5 * jnp.sum(((y_obs - pred) / obs_sigma) ** 2)

    return {
        "name": f"bnn_{activation}_{dim}d",
        "dim": dim,
        "o_fn": o_fn,
        "mu0": jnp.zeros((dim,), dtype=jnp.float64),
        "sigma0": jnp.full((dim,), 0.6, dtype=jnp.float64),
        "m_global": 0.0,  # -0.5 * sum(resid^2) <= 0 everywhere
        "log_z_true": float("nan"),
        "box_radius_sigma": 5.5,
    }


# =============================================================================
# Single Run Helper
# =============================================================================


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_revision() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(PAPER_DIR), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _score_partition_seeds(
    experiment: str,
    target: dict[str, Any],
    work_o_fn: Callable[[jax.Array], jax.Array],
    part: cos.TiltedPartition,
    method: str,
    seeds: tuple[int, ...],
    t_preprocess: float,
    t_build: float,
    n_proposals: int,
    use_ibp_only: bool,
    lower_alpha_top_m: int = 0,
    lower_alpha_steps: int = 6,
) -> list[dict[str, Any]]:
    """Compute evidence bounds once (timed) and run exact OS* sampling across seeds."""
    t_lb0 = time.perf_counter()
    enc = cos.compute_certified_evidence_bounds(
        work_o_fn,
        part,
        use_ibp_only=use_ibp_only,
        alpha_top_m=lower_alpha_top_m,
        alpha_steps=lower_alpha_steps,
        alpha_lr=0.8,
    )
    t_lower = time.perf_counter() - t_lb0

    if math.isfinite(target["log_z_true"]):
        tz = target["log_z_true"]
        assert enc["log_z_lower_certified"] <= tz + 1e-9, (
            f"Lower bound violated true log Z: {enc['log_z_lower_certified']} > {tz}"
        )
        assert enc["log_z_upper_certified"] >= tz - 1e-9, (
            f"Upper bound violated true log Z: {enc['log_z_upper_certified']} < {tz}"
        )

    max_boxes = int(part.ls.shape[0])
    out_rows = []
    for seed in seeds:
        t1 = time.perf_counter()
        key = jax.random.PRNGKey(9000 + 97 * seed + max_boxes)
        draws, stats = cos.sample_exact_os_star(
            work_o_fn, part, key, n_proposals=n_proposals
        )
        draws.block_until_ready()
        t_sample = time.perf_counter() - t1

        assert stats["soundness_violations"] == 0.0, (
            f"SOUNDNESS VIOLATION in {target['name']} ({method}): {stats['soundness_violations']}"
        )
        assert stats["lower_violations"] == 0.0, (
            f"LOWER BOUND VIOLATION in {target['name']} ({method}): {stats['lower_violations']}"
        )
        total_time = t_preprocess + t_build + t_sample
        total_with_lower = total_time + t_lower
        draws_per_sec = stats["n_exact_draws"] / max(total_time, 1e-9)
        sample_draws_per_sec = stats["n_exact_draws"] / max(t_sample, 1e-9)
        out_rows.append(
            {
                "experiment": experiment,
                "target": target["name"],
                "dim": int(target["dim"]),
                "method": method,
                "seed": int(seed),
                "max_boxes": max_boxes,
                "n_proposals": int(n_proposals),
                "n_exact_draws": int(stats["n_exact_draws"]),
                "accept_rate": float(stats["accept_rate"]),
                "zero_accepts": int(stats["zero_accepts"]),
                "soundness_violations": int(stats["soundness_violations"]),
                "lower_violations": int(stats["lower_violations"]),
                "n_above_zero": int(stats["n_above_zero"]),
                "n_tail_draws": int(stats["n_tail_draws"]),
                "max_upper_gap": float(stats["max_upper_gap"]),
                "min_lower_gap": float(stats["min_lower_gap"]),
                "log_z_lower_certified": float(enc["log_z_lower_certified"]),
                "log_z_upper_certified": float(enc["log_z_upper_certified"]),
                "enclosure_width": float(enc["enclosure_width"]),
                "log_z_hat": float(stats["log_z_hat"]),
                "log_z_upper_95": float(stats["log_z_upper_95"]),
                "log_z_true": float(target["log_z_true"]),
                "preprocess_time_s": float(t_preprocess),
                "build_time_s": float(t_build),
                "lower_bound_time_s": float(t_lower),
                "sample_time_s": float(t_sample),
                "total_time_s": float(total_time),
                "total_with_lower_s": float(total_with_lower),
                "draws_per_sec": float(draws_per_sec),
                "sample_draws_per_sec": float(sample_draws_per_sec),
            }
        )
    return out_rows


def evaluate_method(
    experiment: str,
    target: dict[str, Any],
    method: str,
    max_boxes: int,
    seeds: tuple[int, ...] = (0, 1, 2),
    n_proposals: int = 4096,
    use_ibp_only: bool = False,
    use_prewhitening: bool = False,
    split_rule: str = "gradient_gap",
    split_point: str = "midpoint",
    alpha_top_m: int = 0,
    alpha_steps: int = 6,
    alpha_lr: float = 0.8,
    lower_alpha_top_m: int = 0,
    also_unrefined_name: str | None = None,
    extra_snapshot_exp: tuple[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Build partition, compute evidence enclosure, and draw exact OS* samples."""
    o_fn = target["o_fn"]
    mu0 = target["mu0"]
    sigma0 = target["sigma0"]
    m_global = float(target["m_global"])
    radius = float(target["box_radius_sigma"])

    t_pre0 = time.perf_counter()
    if use_prewhitening:
        Q, _ = cos.find_prewhitening_rotation(o_fn, mu0, sigma0, n_steps=25)
        Q.block_until_ready()
        Q_const = jnp.asarray(Q, dtype=jnp.float64)

        def o_rot(z: jax.Array) -> jax.Array:
            return o_fn(mu0 + sigma0 * (Q_const @ z))

        work_o_fn = o_rot
        work_mu0 = jnp.zeros_like(mu0)
        work_sigma0 = jnp.ones_like(sigma0)
        t_preprocess = time.perf_counter() - t_pre0
    else:
        work_o_fn = o_fn
        work_mu0 = mu0
        work_sigma0 = sigma0
        t_preprocess = 0.0

    snap_list: list[int] = []
    if also_unrefined_name is not None:
        snap_list.append(1)
    if extra_snapshot_exp is not None:
        snap_list.append(extra_snapshot_exp[0])
    snap_ks = tuple(sorted(set(snap_list))) if snap_list else None
    part = cos.build_refined_crown_partition(
        work_o_fn,
        work_mu0,
        work_sigma0,
        m_global=m_global,
        max_boxes=max_boxes,
        box_radius_sigma=radius,
        use_ibp_only=use_ibp_only,
        snapshot_ks=snap_ks,
        split_rule=split_rule,
        split_point=split_point,
        alpha_top_m=alpha_top_m,
        alpha_steps=alpha_steps,
        alpha_lr=alpha_lr,
    )
    t_build = float(part.build_time_s)

    if extra_snapshot_exp is not None and part.snapshots is not None:
        snap_k, snap_exp = extra_snapshot_exp
        snap_part = part.snapshots[snap_k]
        out = _score_partition_seeds(
            experiment,
            target,
            work_o_fn,
            snap_part,
            method,
            seeds,
            t_preprocess,
            float(snap_part.build_time_s),
            n_proposals,
            use_ibp_only,
            lower_alpha_top_m=lower_alpha_top_m,
            lower_alpha_steps=alpha_steps,
        )
        out.extend(
            _score_partition_seeds(
                snap_exp,
                target,
                work_o_fn,
                part,
                method,
                seeds,
                t_preprocess,
                t_build,
                n_proposals,
                use_ibp_only,
                lower_alpha_top_m=lower_alpha_top_m,
                lower_alpha_steps=alpha_steps,
            )
        )
    else:
        out = _score_partition_seeds(
            experiment,
            target,
            work_o_fn,
            part,
            method,
            seeds,
            t_preprocess,
            t_build,
            n_proposals,
            use_ibp_only,
            lower_alpha_top_m=lower_alpha_top_m,
            lower_alpha_steps=alpha_steps,
        )
    if also_unrefined_name is not None and part.snapshots is not None:
        p1 = part.snapshots[1]
        out.extend(
            _score_partition_seeds(
                experiment,
                target,
                work_o_fn,
                p1,
                also_unrefined_name,
                seeds,
                t_preprocess,
                float(p1.build_time_s),
                n_proposals,
                use_ibp_only,
            )
        )
    return out


def main() -> None:
    t_global_start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    conv_rows: list[dict[str, Any]] = []
    eval_seeds = (0, 1, 2)

    # -------------------------------------------------------------------------
    # Experiment 1: Dimensional Scaling (2D-16D) on Bayesian Logistic Regression
    # -------------------------------------------------------------------------
    print("[Exp 1] Dimensional scaling on Bayesian Logistic Regression (2D-16D)...", flush=True)
    logreg_targets: dict[int, dict[str, Any]] = {}
    for dim in (2, 4, 6, 8, 10, 12, 16):
        tgt = make_logreg_target(dim=dim, n_obs=24, rho=0.0, prior_std=1.0, seed=0)
        logreg_targets[dim] = tgt
        k_build = 512 if dim == 16 else 128
        extra_snap = (128, "scaling_logreg_k512") if dim == 16 else None
        rows.extend(
            evaluate_method(
                "scaling_logreg",
                tgt,
                "alpha-CROWN-OS*",
                max_boxes=k_build,
                seeds=eval_seeds,
                use_prewhitening=True,
                split_rule="variance",
                split_point="midpoint",
                alpha_top_m=24,
                alpha_steps=6,
                alpha_lr=0.8,
                extra_snapshot_exp=extra_snap,
            )
        )
        rows.extend(
            evaluate_method(
                "scaling_logreg",
                tgt,
                "CROWN-OS*",
                max_boxes=k_build,
                seeds=eval_seeds,
                also_unrefined_name="Unrefined CROWN-OS*",
                extra_snapshot_exp=extra_snap,
            )
        )
        rows.extend(
            evaluate_method(
                "scaling_logreg",
                tgt,
                "IBP-OS*",
                max_boxes=k_build,
                seeds=eval_seeds,
                use_ibp_only=True,
                extra_snapshot_exp=extra_snap,
            )
        )

    # -------------------------------------------------------------------------
    # Experiment 2 & 4 (shared K=512 builds for GMM & Student-t + 7D BNNs)
    # -------------------------------------------------------------------------
    print("[Exp 2 & 4] Model zoo (GMM, Student-t, tanh/ReLU BNN) & K=512 convergence...", flush=True)
    gmm_4d = make_gmm_likelihood_target(dim=4, seed=0)
    st_4d = make_student_t_regression_target(dim=4, n_obs=20, nu=3.0, seed=0)
    bnn_tanh = make_bnn_target(activation="tanh", n_obs=12, n_hidden=2, seed=0)
    bnn_relu = make_bnn_target(activation="relu", n_obs=12, n_hidden=2, seed=0)

    snap_ks = (1, 4, 16, 64, 128, 256, 512)
    for tgt, sp_alpha, lower_m_alpha, emit_zoo_ks in (
        (logreg_targets[4], "midpoint", 0, ()),
        (gmm_4d, "tilted_mean", 24, (128,)),
        (st_4d, "midpoint", 24, (128, 512)),
    ):
        for method, use_ibp, split_r, split_p, a_top, l_top in (
            ("alpha-CROWN-OS*", False, "variance", sp_alpha, 24, lower_m_alpha),
            ("CROWN-OS*", False, "gradient_gap", "midpoint", 0, 0),
            ("IBP-OS*", True, "gradient_gap", "midpoint", 0, 0),
        ):
            part_full = cos.build_refined_crown_partition(
                tgt["o_fn"],
                tgt["mu0"],
                tgt["sigma0"],
                m_global=float(tgt["m_global"]),
                max_boxes=max(snap_ks),
                box_radius_sigma=float(tgt["box_radius_sigma"]),
                use_ibp_only=use_ibp,
                snapshot_ks=snap_ks,
                split_rule=split_r,
                split_point=split_p,
                alpha_top_m=a_top,
                alpha_steps=6,
                alpha_lr=0.8,
            )
            assert part_full.snapshots is not None
            for k in snap_ks:
                pk = part_full.snapshots[k]
                conv_rows.extend(
                    _score_partition_seeds(
                        "convergence",
                        tgt,
                        tgt["o_fn"],
                        pk,
                        method,
                        seeds=(0,),
                        t_preprocess=0.0,
                        t_build=float(pk.build_time_s),
                        n_proposals=2048,
                        use_ibp_only=use_ibp,
                        lower_alpha_top_m=l_top if k >= 16 else 0,
                        lower_alpha_steps=6,
                    )
                )
            for zk in emit_zoo_ks:
                pzk = part_full.snapshots[zk]
                rows.extend(
                    _score_partition_seeds(
                        "model_zoo",
                        tgt,
                        tgt["o_fn"],
                        pzk,
                        method,
                        seeds=eval_seeds,
                        t_preprocess=0.0,
                        t_build=float(pzk.build_time_s),
                        n_proposals=4096,
                        use_ibp_only=use_ibp,
                        lower_alpha_top_m=l_top,
                        lower_alpha_steps=6,
                    )
                )
            if emit_zoo_ks and method == "CROWN-OS*":
                p1 = part_full.snapshots[1]
                rows.extend(
                    _score_partition_seeds(
                        "model_zoo",
                        tgt,
                        tgt["o_fn"],
                        p1,
                        "Unrefined CROWN-OS*",
                        seeds=eval_seeds,
                        t_preprocess=0.0,
                        t_build=float(p1.build_time_s),
                        n_proposals=4096,
                        use_ibp_only=False,
                    )
                )

    for tgt, k_boxes in (
        (bnn_tanh, 256),
        (bnn_relu, 256),
    ):
        rows.extend(
            evaluate_method(
                "model_zoo",
                tgt,
                "alpha-CROWN-OS*",
                max_boxes=k_boxes,
                seeds=eval_seeds,
                split_rule="variance",
                split_point="tilted_mean",
                alpha_top_m=24,
                alpha_steps=6,
                alpha_lr=0.8,
                lower_alpha_top_m=24,
            )
        )
        rows.extend(
            evaluate_method(
                "model_zoo",
                tgt,
                "CROWN-OS*",
                max_boxes=k_boxes,
                seeds=eval_seeds,
                also_unrefined_name="Unrefined CROWN-OS*",
            )
        )
        rows.extend(
            evaluate_method(
                "model_zoo",
                tgt,
                "IBP-OS*",
                max_boxes=k_boxes,
                seeds=eval_seeds,
                use_ibp_only=True,
            )
        )

    # -------------------------------------------------------------------------
    # Experiment 3: Pre-Whitening Rotation Q & alpha-CROWN Ablation
    # -------------------------------------------------------------------------
    print("[Exp 3] Pre-whitening rotation Q & alpha-CROWN ablation (rho=0.85, 4D/6D/8D)...", flush=True)
    for dim in (4, 6, 8):
        tgt = make_logreg_target(dim=dim, n_obs=32, rho=0.85, prior_std=1.2, seed=0)
        rows.extend(
            evaluate_method(
                "prewhitening_ablation",
                tgt,
                "alpha-CROWN-OS* (Rotated Q)",
                max_boxes=128,
                seeds=eval_seeds,
                use_prewhitening=True,
                split_rule="variance",
                split_point="midpoint",
                alpha_top_m=24,
                alpha_steps=6,
                alpha_lr=0.8,
            )
        )
        rows.extend(
            evaluate_method(
                "prewhitening_ablation",
                tgt,
                "CROWN-OS* (Rotated Q)",
                max_boxes=128,
                seeds=eval_seeds,
                use_prewhitening=True,
            )
        )
        rows.extend(
            evaluate_method(
                "prewhitening_ablation",
                tgt,
                "CROWN-OS* (Axis-Aligned)",
                max_boxes=128,
                seeds=eval_seeds,
                use_prewhitening=False,
            )
        )
        rows.extend(
            evaluate_method(
                "prewhitening_ablation",
                tgt,
                "IBP-OS* (Axis-Aligned)",
                max_boxes=128,
                seeds=eval_seeds,
                use_ibp_only=True,
            )
        )

    total_wall = time.perf_counter() - t_global_start
    all_rows = rows + conv_rows
    total_violations = sum(r["soundness_violations"] for r in all_rows)
    total_lower_violations = sum(r["lower_violations"] for r in all_rows)
    total_above_zero = sum(r["n_above_zero"] for r in all_rows)
    total_tail_draws = sum(r["n_tail_draws"] for r in all_rows)
    total_proposals = sum(r["n_proposals"] for r in all_rows)
    max_upper_gap = max(r["max_upper_gap"] for r in all_rows)
    min_lower_gap = min(
        (r["min_lower_gap"] for r in all_rows if math.isfinite(r["min_lower_gap"])),
        default=float("nan"),
    )

    results_dir = PAPER_DIR / "results"
    write_results_csv(rows, results_dir / "bench_results.csv")
    write_results_csv(conv_rows, results_dir / "convergence_results.csv")

    summary = {
        "code_revision": _git_revision(),
        "source_sha256": {
            "crown_os_star.py": _file_sha256(Path(__file__).resolve().parent / "crown_os_star.py"),
            "run_bench.py": _file_sha256(Path(__file__).resolve()),
        },
        "total_wall_clock_s": round(total_wall, 3),
        "total_runs": len(all_rows),
        "total_proposals_checked": int(total_proposals),
        "total_soundness_violations": int(total_violations),
        "total_lower_violations": int(total_lower_violations),
        "total_above_zero": int(total_above_zero),
        "total_tail_draws": int(total_tail_draws),
        "max_upper_gap": float(max_upper_gap),
        "min_lower_gap": float(min_lower_gap),
        "device": str(jax.devices()[0]),
        "jax_version": jax.__version__,
        "x64_enabled": bool(jax.config.jax_enable_x64),
    }
    (results_dir / "bench_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"\nDone in {total_wall:.2f}s | {summary['total_runs']} runs | "
        f"{total_proposals} proposals checked | upper_viol = {total_violations} | "
        f"lower_viol = {total_lower_violations} | max_gap = {max_upper_gap:.3e}"
    )


if __name__ == "__main__":
    main()
