"""
SOTA Reference-Point (BlackJAX Window-Adapted NUTS & Adaptive Tempered SMC)
and Domain-Matched posteriordb Validation for Paper 5: alpha-CROWN-OS*.

Compares alpha-CROWN-OS* against BlackJAX Window-Adapted NUTS and BlackJAX
Adaptive Tempered SMC on:
  1. Key exact-sampling benchmarks:
     - logreg_4d (4D Bayesian logistic regression)
     - logreg_12d (12D Bayesian logistic regression)
     - gmm_4d_2mode (4D 2-mode GMM likelihood with exact analytical log Z)
     - student_t_4d (4D heavy-tailed Student-t robust regression)
     - bnn_7d_tanh (7D single-hidden-layer tanh BNN)
  2. Domain-matched posteriordb validation:
     - blr (sblrc-blr, 6D Bayesian linear regression with half-normal sigma prior),
       scored against posteriordb reference loc/scale.

Writes:
  - results/sota_posteriordb.csv
  - results/sota_posteriordb.json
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

import blackjax
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[2]
SHARED_PY_DIR = PAPER_DIR.parent / "shared" / "python"
sys.path.insert(0, str(PAPER_DIR / "code" / "python"))
sys.path.insert(0, str(SHARED_PY_DIR))

from bench_bridge import write_results_csv
import crown_os_star as cos
import run_bench as rb
import sota_and_posteriordb as sp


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


def _run_blackjax_adaptive_smc_weighted(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    key: jax.Array,
    n_particles: int = 512,
    n_mcmc_steps: int = 5,
    prior_scale: float = 2.5,
    max_steps: int = 200,
) -> dict[str, Any]:
    """
    Run BlackJAX Adaptive Tempered SMC from an isotropic Gaussian base N(0, prior_scale^2 I),
    retaining final particle weights, weight ESS, terminal temperature, and ancestor diversity.
    """
    t0 = time.perf_counter()
    k_init, k_run = jax.random.split(key)

    def log_prior(x: jax.Array) -> jax.Array:
        return jnp.sum(
            -0.5 * jnp.log(2.0 * jnp.pi)
            - math.log(prior_scale)
            - 0.5 * (x / prior_scale) ** 2
        )

    def log_lik(x: jax.Array) -> jax.Array:
        return log_prob(x) - log_prior(x)

    init_particles = jax.random.normal(k_init, (n_particles, dim)) * prior_scale
    rmh_step = blackjax.rmh.build_kernel()
    rmh_init = blackjax.rmh.init

    def _rmh_proposal(rng_key, position):
        return position + jax.random.normal(rng_key, position.shape) * (0.5 / jnp.sqrt(dim))

    smc = blackjax.adaptive_tempered_smc(
        logprior_fn=log_prior,
        loglikelihood_fn=log_lik,
        mcmc_step_fn=lambda rng, state, lpdf: rmh_step(rng, state, lpdf, _rmh_proposal),
        mcmc_init_fn=rmh_init,
        mcmc_parameters={},
        resampling_fn=blackjax.smc.resampling.systematic,
        target_ess=0.75,
        num_mcmc_steps=n_mcmc_steps,
    )

    state = smc.init(init_particles)
    step_jit = jax.jit(smc.step)
    log_z_acc = 0.0
    n_steps = 0
    k_cur = k_run
    while float(state.tempering_param) < 1.0 and n_steps < max_steps:
        k_cur, k_step = jax.random.split(k_cur)
        state, info = step_jit(k_step, state)
        log_z_acc += float(info.log_likelihood_increment)
        n_steps += 1

    state.particles.block_until_ready()
    wall_s = time.perf_counter() - t0
    final_temp = float(state.tempering_param)
    assert final_temp >= 1.0 - 1e-12, (
        f"SMC failed to reach temperature 1.0 within {max_steps} steps (final_temp={final_temp})"
    )

    draws = np.asarray(state.particles, dtype=np.float64)
    w = np.asarray(state.weights, dtype=np.float64)
    w = w / np.sum(w)
    weight_ess = float(1.0 / np.sum(w**2))
    n_unique = int(np.unique(np.round(draws, 12), axis=0).shape[0])
    return {
        "draws": draws,
        "weights": w,
        "weight_ess": weight_ess,
        "n_particles": int(n_particles),
        "n_unique": n_unique,
        "final_temp": final_temp,
        "log_z_hat": float(log_z_acc),
        "n_steps": int(n_steps),
        "wall_s": float(wall_s),
    }


def _nuts_common_param_diagnostics(
    chains_unconstrained: np.ndarray, model: sp.PosteriorDBModel
) -> tuple[float, float]:
    """Compute min ESS and max R-hat on the model's common constrained parameters."""
    c_chains = model.to_constrained(jnp.asarray(chains_unconstrained, dtype=jnp.float64))
    ess_vals = np.asarray(
        blackjax.diagnostics.effective_sample_size(c_chains, chain_axis=0, sample_axis=1),
        dtype=np.float64,
    )
    rhat_vals = np.asarray(
        blackjax.diagnostics.potential_scale_reduction(c_chains, chain_axis=0, sample_axis=1),
        dtype=np.float64,
    )
    return float(np.nanmin(ess_vals)), float(np.nanmax(rhat_vals))


def _make_full_log_prob(tgt: dict[str, Any]) -> Callable[[jax.Array], jax.Array]:
    """Return full unnormalized log density log N(x; mu0, sigma0^2) + o_fn(x)."""
    mu0 = tgt["mu0"]
    sigma0 = tgt["sigma0"]
    o_fn = tgt["o_fn"]

    def log_prob(x: jax.Array) -> jax.Array:
        base = jnp.sum(
            -0.5 * jnp.log(2.0 * jnp.pi)
            - jnp.log(sigma0)
            - 0.5 * ((x - mu0) / sigma0) ** 2
        )
        return base + o_fn(x)

    return log_prob


def _gmm_mode1_fraction(
    draws: np.ndarray, dim: int = 4, seed: int = 0, weights: np.ndarray | None = None
) -> float:
    """Fraction (or weighted fraction) of draws closer to mode c1 than mode c2."""
    if draws.shape[0] == 0:
        return float("nan")
    rng = np.random.default_rng(2000 + seed)
    c1 = np.zeros(dim, dtype=np.float64)
    c2 = np.zeros(dim, dtype=np.float64)
    c1[:2] = np.array([1.8, -1.4])
    c2[:2] = np.array([-1.8, 1.4])
    if dim > 2:
        delta = rng.uniform(-0.4, 0.4, size=(dim - 2,))
        c1[2:] = delta
        c2[2:] = -delta
    d1 = np.sum((draws - c1[None, :]) ** 2, axis=-1)
    d2 = np.sum((draws - c2[None, :]) ** 2, axis=-1)
    ind = (d1 < d2).astype(np.float64)
    if weights is None:
        return float(np.mean(ind))
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    return float(np.sum(w * ind))


def _run_alpha_crown_target(
    tgt: dict[str, Any],
    max_boxes: int,
    use_prewhitening: bool,
    split_point: str,
    lower_alpha_top_m: int,
    n_proposals: int = 4096,
    seed: int = 0,
    extra_preprocess_s: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run alpha-CROWN-OS* on a standard factorized-Gaussian target with separate clocks."""
    o_fn = tgt["o_fn"]
    mu0 = tgt["mu0"]
    sigma0 = tgt["sigma0"]
    m_global = float(tgt["m_global"])
    radius = float(tgt["box_radius_sigma"])

    t0 = time.perf_counter()
    t_pre0 = t0
    if use_prewhitening:
        Q, _ = cos.find_prewhitening_rotation(o_fn, mu0, sigma0, n_steps=25)
        Q.block_until_ready()
        Q_const = jnp.asarray(Q, dtype=jnp.float64)

        def work_o_fn(z: jax.Array) -> jax.Array:
            return o_fn(mu0 + sigma0 * (Q_const @ z))

        work_mu0 = jnp.zeros_like(mu0)
        work_sigma0 = jnp.ones_like(sigma0)
        t_preprocess = (time.perf_counter() - t_pre0) + extra_preprocess_s
    else:
        Q_const = None
        work_o_fn = o_fn
        work_mu0 = mu0
        work_sigma0 = sigma0
        t_preprocess = extra_preprocess_s

    part = cos.build_refined_crown_partition(
        work_o_fn,
        work_mu0,
        work_sigma0,
        m_global=m_global,
        max_boxes=max_boxes,
        box_radius_sigma=radius,
        split_rule="variance",
        split_point=split_point,
        alpha_top_m=24,
        alpha_steps=6,
        alpha_lr=0.8,
    )
    t_build = float(part.build_time_s)

    t_lb0 = time.perf_counter()
    enc = cos.compute_certified_evidence_bounds(
        work_o_fn,
        part,
        alpha_top_m=lower_alpha_top_m,
        alpha_steps=6,
        alpha_lr=0.8,
    )
    t_lower = time.perf_counter() - t_lb0

    t_s0 = time.perf_counter()
    draws_work, stats = cos.sample_exact_os_star(
        work_o_fn, part, jax.random.PRNGKey(9000 + seed), n_proposals=n_proposals
    )
    draws_work.block_until_ready()
    draws_np = np.asarray(draws_work, dtype=np.float64)
    if Q_const is not None and draws_np.shape[0] > 0:
        draws_np = np.asarray(mu0)[None, :] + np.asarray(sigma0)[None, :] * (
            draws_np @ np.asarray(Q_const).T
        )
    if "to_unconstrained" in tgt and draws_np.shape[0] > 0:
        draws_np = tgt["to_unconstrained"](draws_np)
    t_sample = time.perf_counter() - t_s0
    wall_s = (time.perf_counter() - t0) + extra_preprocess_s

    assert stats["soundness_violations"] == 0.0, (
        f"SOUNDNESS VIOLATION on {tgt['name']}: {stats['soundness_violations']}"
    )
    assert stats["lower_violations"] == 0.0, (
        f"LOWER BOUND VIOLATION on {tgt['name']}: {stats['lower_violations']}"
    )
    if math.isfinite(tgt["log_z_true"]):
        tz = float(tgt["log_z_true"])
        assert enc["log_z_lower_certified"] <= tz + 1e-9
        assert enc["log_z_upper_certified"] >= tz - 1e-9

    info = {
        "max_boxes": int(max_boxes),
        "accept_rate": float(stats["accept_rate"]),
        "n_exact_draws": int(stats["n_exact_draws"]),
        "soundness_violations": int(stats["soundness_violations"]),
        "lower_violations": int(stats["lower_violations"]),
        "n_above_zero": int(stats["n_above_zero"]),
        "n_tail_draws": int(stats["n_tail_draws"]),
        "max_upper_gap": float(stats["max_upper_gap"]),
        "min_lower_gap": float(stats["min_lower_gap"]),
        "log_z_lower": float(enc["log_z_lower_certified"]),
        "log_z_upper": float(enc["log_z_upper_certified"]),
        "enclosure_width": float(enc["enclosure_width"]),
        "log_z_hat": float(stats["log_z_hat"]),
        "preprocess_time_s": float(t_preprocess),
        "build_time_s": float(t_build),
        "lower_bound_time_s": float(t_lower),
        "sample_time_s": float(t_sample),
        "wall_s": float(wall_s),
    }
    return draws_np, info


def _build_posteriordb_blr_crown_spec(pdb_model: sp.PosteriorDBModel) -> dict[str, Any]:
    """
    Build an exact QR-standardized bijection for posteriordb sblrc-blr:
      beta = beta_ols + exp(s) * R^{-1} u,   s = log(sigma),
    with exact Jacobian determinant exp(D * s) / |det R|.
    Preserves the exact posterior distribution and normalizing constant Z.
    """
    data = json.loads((sp.APIN_DATA_DIR / "sblrc.json").read_text(encoding="utf-8"))
    X_np = np.asarray(data["X"], dtype=np.float64)
    y_np = np.asarray(data["y"], dtype=np.float64)
    N, D = X_np.shape
    Q_qr, R_qr = np.linalg.qr(X_np, mode="reduced")
    beta_ols = np.linalg.solve(R_qr, Q_qr.T @ y_np)
    rss_min = float(np.sum((y_np - X_np @ beta_ols) ** 2))
    R_inv = np.linalg.inv(R_qr)
    log_abs_det_R = float(np.sum(np.log(np.abs(np.diag(R_qr)))))

    R_inv_j = jnp.asarray(R_inv, dtype=jnp.float64)
    b_ols_j = jnp.asarray(beta_ols, dtype=jnp.float64)

    mu_s = 0.5 * math.log(rss_min / (N - D))
    sig_s = 0.40
    mu0 = jnp.array([0.0] * D + [mu_s], dtype=jnp.float64)
    sigma0 = jnp.array([1.0] * D + [sig_s], dtype=jnp.float64)

    const_term = float(
        -D * math.log(10.0)
        - 0.5 * math.log(2.0 * math.pi * 100.0)
        - 0.5 * N * math.log(2.0 * math.pi)
        - log_abs_det_R
        + 0.5 * math.log(2.0 * math.pi * sig_s**2)
    )

    # Float64 implementation of the analytical global upper bound M_global >= sup_{s in R} g(s):
    # g(s)   = const_term - 0.5*exp(2s)/100 - A*s - 0.5*r*exp(-2s) + 0.5*((s - mu_s)/sig_s)^2,
    #          where A = N - D - 1 > 0 and r = rss_min > 0.
    # g'(s)  = -0.01*exp(2s) - A + r*exp(-2s) + (s - mu_s)/sig_s^2.
    # g''(s) = -0.02*exp(2s) - 2*r*exp(-2s) + 1/sig_s^2.
    # 1) Right tail s >= s_hi: since g''(s) <= -0.02*exp(2*s_hi) + 1/sig_s^2 < 0 for all s >= s_hi,
    #    g'(s) is strictly decreasing on [s_hi, inf); checking full g'(s_hi) < 0 proves sup_{s >= s_hi} g(s) = g(s_hi).
    # 2) Left tail s <= s_lo: since g''(s) <= -2*r*exp(-2*s_lo) + 1/sig_s^2 < 0 for all s <= s_lo,
    #    g'(s) is strictly decreasing on (-inf, s_lo]; checking full g'(s_lo) > 0 proves sup_{s <= s_lo} g(s) = g(s_lo).
    # 3) Compact interval [s_lo, s_hi]: monotone interval upper bound over 10,000 subintervals.
    A_deg = float(N - D - 1)
    s_lo, s_hi = -5.0, 5.0
    assert A_deg > 0.0 and rss_min > 0.0 and s_hi > mu_s and s_lo < mu_s
    g_prime_hi = -0.01 * math.exp(2.0 * s_hi) - A_deg + rss_min * math.exp(-2.0 * s_hi) + (s_hi - mu_s) / (sig_s**2)
    g_prime_lo = -0.01 * math.exp(2.0 * s_lo) - A_deg + rss_min * math.exp(-2.0 * s_lo) + (s_lo - mu_s) / (sig_s**2)
    # Full endpoint derivative and exterior curvature certificates:
    assert g_prime_hi < 0.0, f"Right-tail derivative not negative: g'(s_hi)={g_prime_hi}"
    assert 0.02 * math.exp(2.0 * s_hi) > 1.0 / (sig_s**2), "Right-tail g''(s) < 0 failed"
    assert g_prime_lo > 0.0, f"Left-tail derivative not positive: g'(s_lo)={g_prime_lo}"
    assert 2.0 * rss_min * math.exp(-2.0 * s_lo) > 1.0 / (sig_s**2), "Left-tail g''(s) < 0 failed"
    edges = np.linspace(s_lo, s_hi, 10001)
    a_sub, b_sub = edges[:-1], edges[1:]
    quad_hi = 0.5 * np.maximum((a_sub - mu_s) ** 2, (b_sub - mu_s) ** 2) / (sig_s**2)
    sub_upper = (
        const_term
        - 0.5 * np.exp(2.0 * a_sub) / 100.0
        - (N - D - 1.0) * a_sub
        - 0.5 * np.exp(-2.0 * b_sub) * rss_min
        + quad_hi
    )
    m_global = float(np.max(sub_upper)) + 1e-10

    def o_fn(w: jax.Array) -> jax.Array:
        u = w[:D]
        s = w[D]
        exp_s_vec = jnp.broadcast_to(jnp.exp(s), (D,))
        beta = b_ols_j + exp_s_vec * (R_inv_j @ u)
        return (
            const_term
            - 0.5 * jnp.sum(beta**2) / 100.0
            - 0.5 * jnp.exp(2.0 * s) / 100.0
            - (N - D - 1.0) * s
            - 0.5 * jnp.exp(-2.0 * s) * rss_min
            + 0.5 * ((s - mu_s) / sig_s) ** 2
        )

    # Verify bijection matches pdb_model.log_prob + log|det J| to float64 precision
    w_chk = jnp.array([0.3, -0.5, 0.2, 0.7, -0.1, 0.05], dtype=jnp.float64)
    beta_chk = b_ols_j + jnp.exp(w_chk[D]) * (R_inv_j @ w_chk[:D])
    z_chk = jnp.concatenate([beta_chk, w_chk[D : D + 1]])
    base_chk = jnp.sum(
        -0.5 * jnp.log(2.0 * jnp.pi)
        - jnp.log(sigma0)
        - 0.5 * ((w_chk - mu0) / sigma0) ** 2
    )
    target_chk = pdb_model.log_prob(z_chk) + D * w_chk[D] - log_abs_det_R
    assert abs(float(base_chk + o_fn(w_chk) - target_chk)) < 1e-10

    def to_unconstrained(draws_w: np.ndarray) -> np.ndarray:
        u = draws_w[:, :D]
        s = draws_w[:, D : D + 1]
        beta = beta_ols[None, :] + np.exp(s) * (u @ R_inv.T)
        return np.concatenate([beta, s], axis=-1)

    return {
        "name": "posteriordb_blr",
        "dim": D + 1,
        "o_fn": o_fn,
        "mu0": mu0,
        "sigma0": sigma0,
        "m_global": m_global,
        "log_z_true": float("nan"),
        "box_radius_sigma": 6.5,
        "to_unconstrained": to_unconstrained,
    }


def _make_row(
    *,
    target: str,
    target_label: str,
    dim: int,
    method: str,
    draw_type: str,
    evidence_type: str,
    max_boxes: int | None = None,
    accept_rate: float = float("nan"),
    n_draws_or_ess: float = float("nan"),
    smc_weight_ess: float = float("nan"),
    smc_n_steps: int | None = None,
    smc_final_temp: float = float("nan"),
    smc_unique_particles: int | None = None,
    max_rhat: float = float("nan"),
    divergences: int | None = None,
    log_z_lower: float = float("nan"),
    log_z_upper: float = float("nan"),
    enclosure_width: float = float("nan"),
    log_z_hat: float = float("nan"),
    log_z_true: float = float("nan"),
    mode1_frac: float = float("nan"),
    max_mean_z: float = float("nan"),
    rms_mean_z: float = float("nan"),
    max_sd_rel_err: float = float("nan"),
    soundness_violations: int | None = None,
    lower_violations: int | None = None,
    n_above_zero: int | None = None,
    n_tail_draws: int | None = None,
    max_upper_gap: float = float("nan"),
    preprocess_time_s: float = float("nan"),
    build_time_s: float = float("nan"),
    lower_bound_time_s: float = float("nan"),
    sample_time_s: float = float("nan"),
    wall_s: float = float("nan"),
) -> dict[str, Any]:
    return {
        "target": target,
        "target_label": target_label,
        "dim": int(dim),
        "method": method,
        "draw_type": draw_type,
        "evidence_type": evidence_type,
        "max_boxes": "" if max_boxes is None else int(max_boxes),
        "accept_rate": accept_rate,
        "n_draws_or_ess": n_draws_or_ess,
        "smc_weight_ess": smc_weight_ess,
        "smc_n_steps": "" if smc_n_steps is None else int(smc_n_steps),
        "smc_final_temp": smc_final_temp,
        "smc_unique_particles": "" if smc_unique_particles is None else int(smc_unique_particles),
        "max_rhat": max_rhat,
        "divergences": "" if divergences is None else int(divergences),
        "log_z_lower": log_z_lower,
        "log_z_upper": log_z_upper,
        "enclosure_width": enclosure_width,
        "log_z_hat": log_z_hat,
        "log_z_true": log_z_true,
        "mode1_frac": mode1_frac,
        "max_mean_z": max_mean_z,
        "rms_mean_z": rms_mean_z,
        "max_sd_rel_err": max_sd_rel_err,
        "soundness_violations": "" if soundness_violations is None else int(soundness_violations),
        "lower_violations": "" if lower_violations is None else int(lower_violations),
        "n_above_zero": "" if n_above_zero is None else int(n_above_zero),
        "n_tail_draws": "" if n_tail_draws is None else int(n_tail_draws),
        "max_upper_gap": max_upper_gap,
        "preprocess_time_s": preprocess_time_s,
        "build_time_s": build_time_s,
        "lower_bound_time_s": lower_bound_time_s,
        "sample_time_s": sample_time_s,
        "wall_s": wall_s,
    }


def main() -> None:
    t_start = time.perf_counter()
    rows: list[dict[str, Any]] = []

    # 1. Exact-sampling benchmarks
    bench_specs = [
        (
            "logreg_4d",
            "LogReg (4D)",
            rb.make_logreg_target(dim=4, n_obs=24, rho=0.0, prior_std=1.0, seed=0),
            128,
            True,
            "midpoint",
            0,
        ),
        (
            "logreg_12d",
            "LogReg (12D)",
            rb.make_logreg_target(dim=12, n_obs=24, rho=0.0, prior_std=1.0, seed=0),
            128,
            True,
            "midpoint",
            0,
        ),
        (
            "gmm_4d_2mode",
            "2-Mode GMM (4D)",
            rb.make_gmm_likelihood_target(dim=4, seed=0),
            128,
            False,
            "tilted_mean",
            24,
        ),
        (
            "student_t_4d",
            "Student-t (4D)",
            rb.make_student_t_regression_target(dim=4, n_obs=20, nu=3.0, seed=0),
            256,
            False,
            "midpoint",
            24,
        ),
        (
            "bnn_7d_tanh",
            "tanh BNN (7D)",
            rb.make_bnn_target(activation="tanh", n_obs=12, n_hidden=2, seed=0),
            256,
            False,
            "tilted_mean",
            24,
        ),
    ]

    for idx, (tkey, tlabel, tgt, k_boxes, use_pw, spoint, lower_m) in enumerate(bench_specs):
        print(f"[{idx + 1}/6] Running {tkey} ({tgt['dim']}D)...", flush=True)
        full_lp = _make_full_log_prob(tgt)
        dim = int(tgt["dim"])
        is_gmm = tkey == "gmm_4d_2mode"

        # alpha-CROWN-OS*
        draws_c, info_c = _run_alpha_crown_target(
            tgt,
            max_boxes=k_boxes,
            use_prewhitening=use_pw,
            split_point=spoint,
            lower_alpha_top_m=lower_m,
            n_proposals=4096,
            seed=0,
        )
        m1_c = _gmm_mode1_fraction(draws_c) if is_gmm else float("nan")
        rows.append(
            _make_row(
                target=tkey,
                target_label=tlabel,
                dim=dim,
                method="alpha-CROWN-OS*",
                draw_type="Exact i.i.d.",
                evidence_type="Float64 [L, U]",
                max_boxes=k_boxes,
                accept_rate=info_c["accept_rate"],
                n_draws_or_ess=float(info_c["n_exact_draws"]),
                log_z_lower=info_c["log_z_lower"],
                log_z_upper=info_c["log_z_upper"],
                enclosure_width=info_c["enclosure_width"],
                log_z_hat=info_c["log_z_hat"],
                log_z_true=float(tgt["log_z_true"]),
                mode1_frac=m1_c,
                soundness_violations=info_c["soundness_violations"],
                lower_violations=info_c["lower_violations"],
                n_above_zero=info_c["n_above_zero"],
                n_tail_draws=info_c["n_tail_draws"],
                max_upper_gap=info_c["max_upper_gap"],
                preprocess_time_s=info_c["preprocess_time_s"],
                build_time_s=info_c["build_time_s"],
                lower_bound_time_s=info_c["lower_bound_time_s"],
                sample_time_s=info_c["sample_time_s"],
                wall_s=info_c["wall_s"],
            )
        )

        # BlackJAX Window-Adapted NUTS
        nuts = sp.run_blackjax_nuts(
            full_lp, dim, jax.random.PRNGKey(100 + idx), n_warmup=300, n_samples=400, n_chains=4
        )
        m1_n = _gmm_mode1_fraction(nuts["draws"]) if is_gmm else float("nan")
        rows.append(
            _make_row(
                target=tkey,
                target_label=tlabel,
                dim=dim,
                method="BlackJAX NUTS",
                draw_type="Asymptotic MCMC",
                evidence_type="None",
                n_draws_or_ess=nuts["min_ess"],
                max_rhat=nuts["max_rhat"],
                divergences=nuts["divergences"],
                log_z_true=float(tgt["log_z_true"]),
                mode1_frac=m1_n,
                wall_s=nuts["wall_s"],
            )
        )

        # BlackJAX Adaptive Tempered SMC (retaining final particle weights)
        smc = _run_blackjax_adaptive_smc_weighted(
            full_lp, dim, jax.random.PRNGKey(200 + idx), n_particles=512, n_mcmc_steps=5
        )
        m1_s = (
            _gmm_mode1_fraction(smc["draws"], weights=smc["weights"])
            if is_gmm
            else float("nan")
        )
        rows.append(
            _make_row(
                target=tkey,
                target_label=tlabel,
                dim=dim,
                method="BlackJAX SMC",
                draw_type="Asymptotic SMC",
                evidence_type="Stochastic log Z",
                n_draws_or_ess=float(smc["n_particles"]),
                smc_weight_ess=smc["weight_ess"],
                smc_n_steps=smc["n_steps"],
                smc_final_temp=smc["final_temp"],
                smc_unique_particles=smc["n_unique"],
                log_z_hat=smc["log_z_hat"],
                log_z_true=float(tgt["log_z_true"]),
                mode1_frac=m1_s,
                wall_s=smc["wall_s"],
            )
        )

    # 2. Domain-matched posteriordb validation: blr (sblrc-blr, 6D)
    print("[6/6] Running posteriordb blr (sblrc-blr, 6D)...", flush=True)
    pdb_blr = sp.load_posteriordb_model("blr")
    t_qr0 = time.perf_counter()
    blr_spec = _build_posteriordb_blr_crown_spec(pdb_blr)
    t_qr_setup = time.perf_counter() - t_qr0

    draws_z_blr, info_blr = _run_alpha_crown_target(
        blr_spec,
        max_boxes=64,
        use_prewhitening=False,
        split_point="midpoint",
        lower_alpha_top_m=24,
        n_proposals=4096,
        seed=0,
        extra_preprocess_s=t_qr_setup,
    )
    sc_crown = sp.score_against_posteriordb(draws_z_blr, pdb_blr)
    rows.append(
        _make_row(
            target="posteriordb_blr",
            target_label="posteriordb blr (6D)",
            dim=pdb_blr.dim,
            method="alpha-CROWN-OS*",
            draw_type="Exact i.i.d.",
            evidence_type="Float64 [L, U]",
            max_boxes=64,
            accept_rate=info_blr["accept_rate"],
            n_draws_or_ess=float(info_blr["n_exact_draws"]),
            log_z_lower=info_blr["log_z_lower"],
            log_z_upper=info_blr["log_z_upper"],
            enclosure_width=info_blr["enclosure_width"],
            log_z_hat=info_blr["log_z_hat"],
            max_mean_z=sc_crown["max_mean_z"],
            rms_mean_z=sc_crown["rms_mean_z"],
            max_sd_rel_err=sc_crown["max_sd_rel_err"],
            soundness_violations=info_blr["soundness_violations"],
            lower_violations=info_blr["lower_violations"],
            n_above_zero=info_blr["n_above_zero"],
            n_tail_draws=info_blr["n_tail_draws"],
            max_upper_gap=info_blr["max_upper_gap"],
            preprocess_time_s=info_blr["preprocess_time_s"],
            build_time_s=info_blr["build_time_s"],
            lower_bound_time_s=info_blr["lower_bound_time_s"],
            sample_time_s=info_blr["sample_time_s"],
            wall_s=info_blr["wall_s"],
        )
    )

    nuts_blr = sp.run_blackjax_nuts(
        pdb_blr.log_prob,
        pdb_blr.dim,
        jax.random.PRNGKey(300),
        n_warmup=400,
        n_samples=500,
        n_chains=4,
    )
    nuts_blr_ess, nuts_blr_rhat = _nuts_common_param_diagnostics(
        nuts_blr["chains"], pdb_blr
    )
    sc_nuts = sp.score_against_posteriordb(nuts_blr["draws"], pdb_blr)
    rows.append(
        _make_row(
            target="posteriordb_blr",
            target_label="posteriordb blr (6D)",
            dim=pdb_blr.dim,
            method="BlackJAX NUTS",
            draw_type="Asymptotic MCMC",
            evidence_type="None",
            n_draws_or_ess=nuts_blr_ess,
            max_rhat=nuts_blr_rhat,
            divergences=nuts_blr["divergences"],
            max_mean_z=sc_nuts["max_mean_z"],
            rms_mean_z=sc_nuts["rms_mean_z"],
            max_sd_rel_err=sc_nuts["max_sd_rel_err"],
            wall_s=nuts_blr["wall_s"],
        )
    )

    smc_blr = _run_blackjax_adaptive_smc_weighted(
        pdb_blr.log_prob,
        pdb_blr.dim,
        jax.random.PRNGKey(400),
        n_particles=512,
        n_mcmc_steps=5,
    )
    sc_smc = sp.score_against_posteriordb(
        smc_blr["draws"], pdb_blr, weights=smc_blr["weights"]
    )
    rows.append(
        _make_row(
            target="posteriordb_blr",
            target_label="posteriordb blr (6D)",
            dim=pdb_blr.dim,
            method="BlackJAX SMC",
            draw_type="Asymptotic SMC",
            evidence_type="Stochastic log Z",
            n_draws_or_ess=float(smc_blr["n_particles"]),
            smc_weight_ess=smc_blr["weight_ess"],
            smc_n_steps=smc_blr["n_steps"],
            smc_final_temp=smc_blr["final_temp"],
            smc_unique_particles=smc_blr["n_unique"],
            log_z_hat=smc_blr["log_z_hat"],
            max_mean_z=sc_smc["max_mean_z"],
            rms_mean_z=sc_smc["rms_mean_z"],
            max_sd_rel_err=sc_smc["max_sd_rel_err"],
            wall_s=smc_blr["wall_s"],
        )
    )

    # Also run BlackJAX NUTS and SMC on the exact same QR-standardized target
    # for an apples-to-apples comparison with alpha-CROWN-OS*.
    blr_qr_lp = _make_full_log_prob(blr_spec)
    nuts_blr_qr = sp.run_blackjax_nuts(
        blr_qr_lp,
        pdb_blr.dim,
        jax.random.PRNGKey(301),
        n_warmup=400,
        n_samples=500,
        n_chains=4,
    )
    qr_chains_shape = nuts_blr_qr["chains"].shape
    qr_chains_uncon = blr_spec["to_unconstrained"](
        nuts_blr_qr["chains"].reshape(-1, pdb_blr.dim)
    ).reshape(qr_chains_shape)
    nuts_blr_qr_ess, nuts_blr_qr_rhat = _nuts_common_param_diagnostics(
        qr_chains_uncon, pdb_blr
    )
    sc_nuts_qr = sp.score_against_posteriordb(
        blr_spec["to_unconstrained"](nuts_blr_qr["draws"]), pdb_blr
    )
    rows.append(
        _make_row(
            target="posteriordb_blr",
            target_label="posteriordb blr (6D)",
            dim=pdb_blr.dim,
            method="BlackJAX NUTS (QR)",
            draw_type="Asymptotic MCMC",
            evidence_type="None",
            n_draws_or_ess=nuts_blr_qr_ess,
            max_rhat=nuts_blr_qr_rhat,
            divergences=nuts_blr_qr["divergences"],
            max_mean_z=sc_nuts_qr["max_mean_z"],
            rms_mean_z=sc_nuts_qr["rms_mean_z"],
            max_sd_rel_err=sc_nuts_qr["max_sd_rel_err"],
            wall_s=nuts_blr_qr["wall_s"],
        )
    )

    smc_blr_qr = _run_blackjax_adaptive_smc_weighted(
        blr_qr_lp,
        pdb_blr.dim,
        jax.random.PRNGKey(401),
        n_particles=512,
        n_mcmc_steps=5,
    )
    sc_smc_qr = sp.score_against_posteriordb(
        blr_spec["to_unconstrained"](smc_blr_qr["draws"]),
        pdb_blr,
        weights=smc_blr_qr["weights"],
    )
    rows.append(
        _make_row(
            target="posteriordb_blr",
            target_label="posteriordb blr (6D)",
            dim=pdb_blr.dim,
            method="BlackJAX SMC (QR)",
            draw_type="Asymptotic SMC",
            evidence_type="Stochastic log Z",
            n_draws_or_ess=float(smc_blr_qr["n_particles"]),
            smc_weight_ess=smc_blr_qr["weight_ess"],
            smc_n_steps=smc_blr_qr["n_steps"],
            smc_final_temp=smc_blr_qr["final_temp"],
            smc_unique_particles=smc_blr_qr["n_unique"],
            log_z_hat=smc_blr_qr["log_z_hat"],
            max_mean_z=sc_smc_qr["max_mean_z"],
            rms_mean_z=sc_smc_qr["rms_mean_z"],
            max_sd_rel_err=sc_smc_qr["max_sd_rel_err"],
            wall_s=smc_blr_qr["wall_s"],
        )
    )

    total_wall = time.perf_counter() - t_start
    total_viol = sum(
        int(r["soundness_violations"])
        for r in rows
        if r["soundness_violations"] != ""
    )
    total_lower_viol = sum(
        int(r["lower_violations"])
        for r in rows
        if r["lower_violations"] != ""
    )

    results_dir = PAPER_DIR / "results"
    write_results_csv(rows, results_dir / "sota_posteriordb.csv")
    payload = _sanitize_json(
        {
            "code_revision": _git_revision(),
            "source_sha256": {
                "crown_os_star.py": _file_sha256(Path(__file__).resolve().parent / "crown_os_star.py"),
                "run_sota_posteriordb.py": _file_sha256(Path(__file__).resolve()),
            },
            "total_wall_s": round(total_wall, 3),
            "total_soundness_violations": total_viol,
            "total_lower_violations": total_lower_viol,
            "posteriordb_model": pdb_blr.posteriordb_id,
            "rows": rows,
        }
    )
    (results_dir / "sota_posteriordb.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"\nDone in {total_wall:.2f}s | {len(rows)} rows | "
        f"upper_viol = {total_viol} | lower_viol = {total_lower_viol}"
    )
    for r in rows:
        print(
            f"  {r['target']:16s} | {r['method']:16s} | "
            f"ess/n={r['n_draws_or_ess']:7.1f} | "
            f"logZ_hat={r['log_z_hat']:8.2f} | "
            f"[L,U]=[{r['log_z_lower']:7.2f},{r['log_z_upper']:7.2f}] | "
            f"rhat={r['max_rhat']:5.2f} | m1={r['mode1_frac']:4.2f} | "
            f"maxZ={r['max_mean_z']:6.3f} | t={r['wall_s']:5.2f}s"
        )


if __name__ == "__main__":
    main()
