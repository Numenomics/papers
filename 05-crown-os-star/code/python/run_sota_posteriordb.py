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

import json
import math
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
import run_bench as rb
import sota_and_posteriordb as sp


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


def _gmm_mode1_fraction(draws: np.ndarray, dim: int = 4, seed: int = 0) -> float:
    """Fraction of draws closer to mode c1 than mode c2 (true posterior weight = 0.40)."""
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
    return float(np.mean(d1 < d2))


def _run_alpha_crown_target(
    tgt: dict[str, Any],
    max_boxes: int,
    use_prewhitening: bool,
    split_point: str,
    lower_alpha_top_m: int,
    n_proposals: int = 4096,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run alpha-CROWN-OS* on a standard factorized-Gaussian target."""
    o_fn = tgt["o_fn"]
    mu0 = tgt["mu0"]
    sigma0 = tgt["sigma0"]
    m_global = float(tgt["m_global"])
    radius = float(tgt["box_radius_sigma"])

    t0 = time.perf_counter()
    if use_prewhitening:
        Q, _ = cos.find_prewhitening_rotation(o_fn, mu0, sigma0, n_steps=25)
        Q_const = jnp.asarray(Q, dtype=jnp.float64)

        def work_o_fn(z: jax.Array) -> jax.Array:
            return o_fn(mu0 + sigma0 * (Q_const @ z))

        work_mu0 = jnp.zeros_like(mu0)
        work_sigma0 = jnp.ones_like(sigma0)
    else:
        Q_const = None
        work_o_fn = o_fn
        work_mu0 = mu0
        work_sigma0 = sigma0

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
    enc = cos.compute_certified_evidence_bounds(
        work_o_fn,
        part,
        alpha_top_m=lower_alpha_top_m,
        alpha_steps=6,
        alpha_lr=0.8,
    )
    draws_work, stats = cos.sample_exact_os_star(
        work_o_fn, part, jax.random.PRNGKey(9000 + seed), n_proposals=n_proposals
    )
    wall_s = time.perf_counter() - t0

    assert stats["soundness_violations"] == 0.0, (
        f"SOUNDNESS VIOLATION on {tgt['name']}: {stats['soundness_violations']}"
    )
    if math.isfinite(tgt["log_z_true"]):
        tz = float(tgt["log_z_true"])
        assert enc["log_z_lower_certified"] <= tz + 1e-9
        assert enc["log_z_upper_certified"] >= tz - 1e-9

    draws_np = np.asarray(draws_work, dtype=np.float64)
    if Q_const is not None and draws_np.shape[0] > 0:
        draws_np = np.asarray(mu0)[None, :] + np.asarray(sigma0)[None, :] * (
            draws_np @ np.asarray(Q_const).T
        )

    info = {
        "max_boxes": int(max_boxes),
        "accept_rate": float(stats["accept_rate"]),
        "n_exact_draws": int(stats["n_exact_draws"]),
        "soundness_violations": int(stats["soundness_violations"]),
        "log_z_lower": float(enc["log_z_lower_certified"]),
        "log_z_upper": float(enc["log_z_upper_certified"]),
        "enclosure_width": float(enc["enclosure_width"]),
        "log_z_hat": float(stats["log_z_hat"]),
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

    # Proven analytical global upper bound M_global >= sup_{s in R} g(s):
    # g(s) = const_term - 0.5*exp(2s)/100 - (N-D-1)*s - 0.5*rss_min*exp(-2s)
    #        + 0.5*((s - mu_s)/sig_s)^2.
    # 1) Right tail s >= s_hi: since N-D-1 > 0 and -0.5*rss_min*exp(-2s) < 0,
    #    g'(s) < -0.01*exp(2s) + (s - mu_s)/sig_s^2.
    #    Verify g'(s_hi) < 0 and g''(s) < 0 for all s >= s_hi => sup_{s >= s_hi} g(s) = g(s_hi).
    # 2) Left tail s <= s_lo: g'(s) > rss_min*exp(-2s) - (N-D-1) - (mu_s - s)/sig_s^2 - 0.01*exp(2s_lo).
    #    Verify g'(s_lo) > 0 and d/ds[rss_min*exp(-2s) - (mu_s - s)/sig_s^2] < 0 for s <= s_lo
    #    => sup_{s <= s_lo} g(s) = g(s_lo).
    # 3) Compact interval [s_lo, s_hi]: rigorous monotone interval upper bound over
    #    10,000 subintervals [a_i, b_i].
    s_lo, s_hi = -5.0, 5.0
    assert N - D - 1 > 0 and s_hi > mu_s and s_lo < mu_s
    # Right-tail monotonicity certificate:
    assert 0.02 * math.exp(2.0 * s_hi) > 1.0 / (sig_s**2)
    assert 0.01 * math.exp(2.0 * s_hi) > (s_hi - mu_s) / (sig_s**2)
    # Left-tail monotonicity certificate:
    assert 2.0 * rss_min * math.exp(-2.0 * s_lo) > 1.0 / (sig_s**2)
    assert rss_min * math.exp(-2.0 * s_lo) > (
        (N - D - 1.0) + (mu_s - s_lo) / (sig_s**2) + 0.01 * math.exp(2.0 * s_lo)
    )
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
                evidence_type="Certified [L, U]",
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

        # BlackJAX Adaptive Tempered SMC
        smc = sp.run_blackjax_adaptive_smc(
            full_lp, dim, jax.random.PRNGKey(200 + idx), n_particles=512, n_mcmc_steps=5
        )
        m1_s = _gmm_mode1_fraction(smc["draws"]) if is_gmm else float("nan")
        rows.append(
            _make_row(
                target=tkey,
                target_label=tlabel,
                dim=dim,
                method="BlackJAX SMC",
                draw_type="Asymptotic SMC",
                evidence_type="Stochastic log Z",
                n_draws_or_ess=float(len(smc["draws"])),
                log_z_hat=smc["log_z_hat"],
                log_z_true=float(tgt["log_z_true"]),
                mode1_frac=m1_s,
                wall_s=smc["wall_s"],
            )
        )

    # 2. Domain-matched posteriordb validation: blr (sblrc-blr, 6D)
    print("[6/6] Running posteriordb blr (sblrc-blr, 6D)...", flush=True)
    pdb_blr = sp.load_posteriordb_model("blr")
    blr_spec = _build_posteriordb_blr_crown_spec(pdb_blr)

    draws_w, info_blr = _run_alpha_crown_target(
        blr_spec,
        max_boxes=64,
        use_prewhitening=False,
        split_point="midpoint",
        lower_alpha_top_m=24,
        n_proposals=4096,
        seed=0,
    )
    draws_z_blr = blr_spec["to_unconstrained"](draws_w)
    sc_crown = sp.score_against_posteriordb(draws_z_blr, pdb_blr)
    rows.append(
        _make_row(
            target="posteriordb_blr",
            target_label="posteriordb blr (6D)",
            dim=pdb_blr.dim,
            method="alpha-CROWN-OS*",
            draw_type="Exact i.i.d.",
            evidence_type="Certified [L, U]",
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
    sc_nuts = sp.score_against_posteriordb(nuts_blr["draws"], pdb_blr)
    rows.append(
        _make_row(
            target="posteriordb_blr",
            target_label="posteriordb blr (6D)",
            dim=pdb_blr.dim,
            method="BlackJAX NUTS",
            draw_type="Asymptotic MCMC",
            evidence_type="None",
            n_draws_or_ess=nuts_blr["min_ess"],
            max_rhat=nuts_blr["max_rhat"],
            divergences=nuts_blr["divergences"],
            max_mean_z=sc_nuts["max_mean_z"],
            rms_mean_z=sc_nuts["rms_mean_z"],
            max_sd_rel_err=sc_nuts["max_sd_rel_err"],
            wall_s=nuts_blr["wall_s"],
        )
    )

    smc_blr = sp.run_blackjax_adaptive_smc(
        pdb_blr.log_prob,
        pdb_blr.dim,
        jax.random.PRNGKey(400),
        n_particles=512,
        n_mcmc_steps=5,
    )
    sc_smc = sp.score_against_posteriordb(smc_blr["draws"], pdb_blr)
    rows.append(
        _make_row(
            target="posteriordb_blr",
            target_label="posteriordb blr (6D)",
            dim=pdb_blr.dim,
            method="BlackJAX SMC",
            draw_type="Asymptotic SMC",
            evidence_type="Stochastic log Z",
            n_draws_or_ess=float(len(smc_blr["draws"])),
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
            n_draws_or_ess=nuts_blr_qr["min_ess"],
            max_rhat=nuts_blr_qr["max_rhat"],
            divergences=nuts_blr_qr["divergences"],
            max_mean_z=sc_nuts_qr["max_mean_z"],
            rms_mean_z=sc_nuts_qr["rms_mean_z"],
            max_sd_rel_err=sc_nuts_qr["max_sd_rel_err"],
            wall_s=nuts_blr_qr["wall_s"],
        )
    )

    smc_blr_qr = sp.run_blackjax_adaptive_smc(
        blr_qr_lp,
        pdb_blr.dim,
        jax.random.PRNGKey(401),
        n_particles=512,
        n_mcmc_steps=5,
    )
    sc_smc_qr = sp.score_against_posteriordb(
        blr_spec["to_unconstrained"](smc_blr_qr["draws"]), pdb_blr
    )
    rows.append(
        _make_row(
            target="posteriordb_blr",
            target_label="posteriordb blr (6D)",
            dim=pdb_blr.dim,
            method="BlackJAX SMC (QR)",
            draw_type="Asymptotic SMC",
            evidence_type="Stochastic log Z",
            n_draws_or_ess=float(len(smc_blr_qr["draws"])),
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

    results_dir = PAPER_DIR / "results"
    write_results_csv(rows, results_dir / "sota_posteriordb.csv")
    write_results_json(
        {
            "total_wall_s": round(total_wall, 3),
            "total_soundness_violations": total_viol,
            "posteriordb_model": pdb_blr.posteriordb_id,
            "rows": rows,
        },
        results_dir / "sota_posteriordb.json",
    )

    print(
        f"\nDone in {total_wall:.2f}s | {len(rows)} rows | "
        f"soundness_violations = {total_viol}"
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
