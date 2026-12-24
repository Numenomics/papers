"""Multi-seed benchmark suite for Paper 8:
Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization.

Benchmarks 4 methods across 3 seeds on 7 hierarchical/regression posteriors:
  1. linear_gaussian_d52      (d=52:  50 latent + 2 hyperparams, numerical quadrature reference)
  2. poisson_glmm_d42         (d=42:  40 random effects + 2 hyperparams, numerical quadrature reference)
  3. poisson_glmm_d202        (d=202: 200 random effects + 2 hyperparams, numerical quadrature reference)
  4. eight_schools_centered   (d=10:  posteriordb reference)
  5. eight_schools_noncentered(d=10:  posteriordb reference)
  6. blr                      (d=6:   posteriordb reference)
  7. linespots_beta_glmm_d47  (d=47:  real-world Linespots EXAM Beta GLMM, long-NUTS reference)

Methods:
  - Polished Black-Box INLA (ours)
  - Unpolished Black-Box INLA (ablation: same partition & q(theta), no joint polish)
  - BlackJAX NUTS (diag mass matrix, 4 chains, full warmup + sampling grad evals)
  - BlackJAX Multi-Path Pathfinder (8 paths, 1024 IS draws + PSIS k-hat)

Outputs strict RFC-8259 JSON (allow_nan=False) and tidy CSVs under results/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import blackjax
import blackjax.vi.pathfinder as bj_pf
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln as sp_gammaln
from scipy.special import logsumexp

jax.config.update("jax_enable_x64", True)

THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parents[1]
RESULTS_DIR = PAPER_DIR / "results"
DATA_DIR = THIS_DIR / "data"
SHARED_PY = PAPER_DIR.parent / "shared" / "python"

sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(SHARED_PY))

from polished_inla import (
    EvalCounts,
    discover_partition,
    psis_smooth,
    run_polished_inla,
    run_unpolished_inla,
)
from sota_and_posteriordb import load_posteriordb_model


@dataclass
class BenchmarkTarget:
    name: str
    display_name: str
    dim: int
    log_prob: Callable[[jax.Array], jax.Array]
    to_eval_space: Callable[[np.ndarray], np.ndarray]
    ref_mean: np.ndarray
    ref_sd: np.ndarray
    exact_log_z: float | None
    true_hyper_desc: str
    ref_diagnostics: dict[str, Any]


def _clean_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for strict RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    return obj


# --------------------------------------------------------------------------- #
# Target Definitions
# --------------------------------------------------------------------------- #


def build_linear_gaussian_d52(seed: int = 42) -> BenchmarkTarget:
    """d=52 linear-Gaussian hierarchy (50 latent + 2 hyperparams) with exact truth."""
    d_x = 50
    rng = np.random.default_rng(seed)
    sigma_y = 0.8
    x_true = rng.normal(0.7, 1.2, size=d_x)
    y = rng.normal(x_true, sigma_y)
    y_j = jnp.asarray(y, dtype=jnp.float64)

    def _nlpdf(v, m, s):
        return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(s) - 0.5 * ((v - m) / s) ** 2

    def log_prob(z: jax.Array) -> jax.Array:
        x = z[:d_x]
        mu = z[d_x]
        log_tau = z[d_x + 1]
        tau = jnp.exp(log_tau)
        lp = _nlpdf(log_tau, 0.0, 0.7) + _nlpdf(mu, 0.0, 2.0)
        lp = lp + jnp.sum(_nlpdf(x, mu, tau)) + jnp.sum(_nlpdf(y_j, x, sigma_y))
        return lp

    def _solve_lg_gh(n_gh: int) -> tuple[float, np.ndarray, np.ndarray]:
        gh_x, gh_w = np.polynomial.hermite.hermgauss(n_gh)
        lt_grid = np.sqrt(2.0) * 0.7 * gh_x
        log_w_prior = np.log(gh_w) - 0.5 * np.log(np.pi)

        log_lik_lt = np.empty_like(lt_grid)
        cond_m_mu = np.empty_like(lt_grid)
        cond_v_mu = np.empty_like(lt_grid)
        cond_m_x = np.empty((len(lt_grid), d_x))
        cond_v_x = np.empty((len(lt_grid), d_x))

        for i, lt in enumerate(lt_grid):
            tau2 = np.exp(2.0 * lt)
            v = tau2 + sigma_y**2
            prec_mu = 1.0 / 4.0 + d_x / v
            var_mu = 1.0 / prec_mu
            m_mu = var_mu * (np.sum(y) / v)

            logdet = (d_x - 1) * np.log(v) + np.log(v + 4.0 * d_x)
            sum_y = np.sum(y)
            quad = np.sum(y**2) / v - (4.0 * sum_y**2) / (v * (v + 4.0 * d_x))
            log_lik_lt[i] = -0.5 * d_x * np.log(2.0 * np.pi) - 0.5 * logdet - 0.5 * quad

            cond_m_mu[i] = m_mu
            cond_v_mu[i] = var_mu
            w_y = (1.0 / sigma_y**2) / (1.0 / sigma_y**2 + 1.0 / tau2)
            cond_m_x[i] = w_y * y + (1.0 - w_y) * m_mu
            var_x_given_mu = 1.0 / (1.0 / sigma_y**2 + 1.0 / tau2)
            cond_v_x[i] = var_x_given_mu + ((1.0 - w_y) ** 2) * var_mu

        lw = log_w_prior + log_lik_lt
        lz = float(logsumexp(lw))
        pw = np.exp(lw - lz)

        rm = np.zeros(d_x + 2)
        rv = np.zeros(d_x + 2)
        rm[:d_x] = np.sum(pw[:, None] * cond_m_x, axis=0)
        rv[:d_x] = np.sum(pw[:, None] * (cond_v_x + (cond_m_x - rm[None, :d_x]) ** 2), axis=0)
        rm[d_x] = float(np.sum(pw * cond_m_mu))
        rv[d_x] = float(np.sum(pw * (cond_v_mu + (cond_m_mu - rm[d_x]) ** 2)))
        rm[d_x + 1] = float(np.sum(pw * lt_grid))
        rv[d_x + 1] = float(np.sum(pw * (lt_grid - rm[d_x + 1]) ** 2))
        return lz, rm, np.sqrt(rv)

    lz_80, rm_80, _ = _solve_lg_gh(80)
    exact_log_z, ref_mean, ref_sd = _solve_lg_gh(160)
    max_z_diff_80_160 = float(np.max(np.abs(rm_80 - ref_mean) / np.maximum(ref_sd, 1e-8)))

    return BenchmarkTarget(
        name="linear_gaussian_d52",
        display_name="Linear-Gaussian (d=52)",
        dim=d_x + 2,
        log_prob=log_prob,
        to_eval_space=lambda z: z,
        ref_mean=ref_mean,
        ref_sd=ref_sd,
        exact_log_z=exact_log_z,
        true_hyper_desc="mu, log_tau (2D)",
        ref_diagnostics={
            "method": "exact_conditional_analytic_plus_1d_gauss_hermite",
            "gh_order": 160,
            "log_z_gh80": lz_80,
            "log_z_gh160": exact_log_z,
            "abs_log_z_diff_80_vs_160": abs(lz_80 - exact_log_z),
            "max_std_mean_diff_80_vs_160": max_z_diff_80_160,
        },
    )


def build_poisson_glmm_d42(seed: int = 101) -> BenchmarkTarget:
    """d=42 Strictly Proper Hierarchical Poisson GLMM (40 random effects + 2 hyperparams).

    Uses exact overflow-safe Poisson log-likelihood (no rate cap) so exp(x) dominates
    y*x and the Gaussian prior everywhere, guaranteeing a strictly finite normalizing constant.
    Low-count Poisson observations induce genuine skewness in p(x_j | theta, y_j),
    allowing comparison of the Gaussian approximation and the joint correction.
    """
    d_x = 40
    rng = np.random.default_rng(seed)
    x_true = rng.normal(-0.3, 0.7, size=d_x)
    y = rng.poisson(np.exp(x_true)).astype(np.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)

    def _nlpdf(v, m, s):
        return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(s) - 0.5 * ((v - m) / s) ** 2

    def log_prob(z: jax.Array) -> jax.Array:
        x = z[:d_x]
        mu = z[d_x]
        log_s = z[d_x + 1]
        out_s = jnp.abs(log_s) > 30.0
        s = jnp.exp(jnp.clip(log_s, -30.0, 30.0))
        lp = _nlpdf(mu, 0.0, 1.5) + _nlpdf(log_s, -0.3, 0.5)
        lp = lp + jnp.sum(_nlpdf(x, mu, s))
        # Exact overflow-safe Poisson log-likelihood (no cap on exp(x)!)
        x_safe = jnp.minimum(x, 700.0)
        ll_pois = jnp.where(
            x > 700.0,
            -jnp.inf,
            y_j * x - jnp.exp(x_safe) - jax.scipy.special.gammaln(y_j + 1.0),
        )
        return jnp.where(out_s, -jnp.inf, lp + jnp.sum(ll_pois))

    def _solve_poisson_quad(
        mu_bounds: tuple[float, float],
        ls_bounds: tuple[float, float],
        n_outer: int,
        n_gh: int,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        mu_nodes = np.linspace(mu_bounds[0], mu_bounds[1], n_outer)
        ls_nodes = np.linspace(ls_bounds[0], ls_bounds[1], n_outer)
        d_mu = float(mu_nodes[1] - mu_nodes[0])
        d_ls = float(ls_nodes[1] - ls_nodes[0])
        lw_m = -0.5 * np.log(2.0 * np.pi) - np.log(1.5) - 0.5 * (mu_nodes / 1.5) ** 2 + np.log(d_mu)
        lw_s = -0.5 * np.log(2.0 * np.pi) - np.log(0.5) - 0.5 * ((ls_nodes + 0.3) / 0.5) ** 2 + np.log(d_ls)

        gh_x, wx = np.polynomial.hermite.hermgauss(n_gh)
        lw_x = np.log(wx) - 0.5 * np.log(np.pi)

        n_grid = len(mu_nodes) * len(ls_nodes)
        lw_2d = np.empty(n_grid)
        mu_flat = np.empty(n_grid)
        ls_flat = np.empty(n_grid)
        ex_grid = np.empty((n_grid, d_x))
        ex2_grid = np.empty((n_grid, d_x))

        idx = 0
        for im, mu_v in enumerate(mu_nodes):
            for is_, ls_v in enumerate(ls_nodes):
                s_v = np.exp(ls_v)
                x_nodes = mu_v + np.sqrt(2.0) * s_v * gh_x
                x_safe = np.minimum(x_nodes, 700.0)
                ll = np.where(
                    x_nodes[None, :] > 700.0,
                    -np.inf,
                    y[:, None] * x_nodes[None, :] - np.exp(x_safe[None, :]) - sp_gammaln(y[:, None] + 1.0),
                )
                lwn = ll + lw_x[None, :]
                lz_j = logsumexp(lwn, axis=1)
                wn = np.exp(lwn - lz_j[:, None])
                ex_grid[idx] = np.sum(wn * x_nodes[None, :], axis=1)
                ex2_grid[idx] = np.sum(wn * (x_nodes[None, :] ** 2), axis=1)
                lw_2d[idx] = lw_m[im] + lw_s[is_] + float(np.sum(lz_j))
                mu_flat[idx] = mu_v
                ls_flat[idx] = ls_v
                idx += 1

        lz = float(logsumexp(lw_2d))
        pw = np.exp(lw_2d - lz)

        rm = np.zeros(d_x + 2)
        rs = np.zeros(d_x + 2)
        rm[:d_x] = np.sum(pw[:, None] * ex_grid, axis=0)
        ref_ex2 = np.sum(pw[:, None] * ex2_grid, axis=0)
        rs[:d_x] = np.sqrt(np.maximum(ref_ex2 - rm[:d_x] ** 2, 1e-12))
        rm[d_x] = float(np.sum(pw * mu_flat))
        rs[d_x] = float(np.sqrt(max(np.sum(pw * (mu_flat - rm[d_x]) ** 2), 1e-12)))
        rm[d_x + 1] = float(np.sum(pw * ls_flat))
        rs[d_x + 1] = float(np.sqrt(max(np.sum(pw * (ls_flat - rm[d_x + 1]) ** 2), 1e-12)))
        return lz, rm, rs

    # Verify quadrature convergence in both node order (80 vs 160 GH, 65 vs 97 vs 129 outer)
    # and outer domain bounds ([-2.5, 1.5] x [-2.5, 1.2] vs [-4.0, 2.5] x [-4.0, 2.0]).
    lz_coarse, rm_coarse, _ = _solve_poisson_quad((-2.5, 1.5), (-2.5, 1.2), n_outer=65, n_gh=80)
    lz_order, rm_order, _ = _solve_poisson_quad((-2.5, 1.5), (-2.5, 1.2), n_outer=97, n_gh=160)
    exact_log_z, ref_mean, ref_sd = _solve_poisson_quad((-4.0, 2.5), (-4.0, 2.0), n_outer=129, n_gh=160)

    ref_diag = {
        "method": "2d_midpoint_plus_1d_gauss_hermite",
        "coarse_65x65_gh80_log_z": lz_coarse,
        "refined_order_97x97_gh160_log_z": lz_order,
        "wide_domain_129x129_gh160_log_z": exact_log_z,
        "abs_log_z_diff_coarse_vs_wide": abs(lz_coarse - exact_log_z),
        "abs_log_z_diff_order_vs_wide": abs(lz_order - exact_log_z),
        "max_std_mean_diff_coarse_vs_wide": float(np.max(np.abs(rm_coarse - ref_mean) / np.maximum(ref_sd, 1e-8))),
        "max_std_mean_diff_order_vs_wide": float(np.max(np.abs(rm_order - ref_mean) / np.maximum(ref_sd, 1e-8))),
        "wide_mu_bounds": [-4.0, 2.5],
        "wide_log_s_bounds": [-4.0, 2.0],
    }
    print(
        f"[INFO] Poisson GLMM quadrature convergence: "
        f"|dlogZ(coarse->wide)|={ref_diag['abs_log_z_diff_coarse_vs_wide']:.3e}, "
        f"|dlogZ(order->wide)|={ref_diag['abs_log_z_diff_order_vs_wide']:.3e}, "
        f"max_z_diff(order->wide)={ref_diag['max_std_mean_diff_order_vs_wide']:.3e}",
        flush=True,
    )

    return BenchmarkTarget(
        name="poisson_glmm_d42",
        display_name="Poisson GLMM (d=42)",
        dim=d_x + 2,
        log_prob=log_prob,
        to_eval_space=lambda z: z,
        ref_mean=ref_mean,
        ref_sd=ref_sd,
        exact_log_z=exact_log_z,
        true_hyper_desc="mu, log_sigma (2D)",
        ref_diagnostics=ref_diag,
    )


def build_poisson_glmm_d202(seed: int = 202) -> BenchmarkTarget:
    """d=202 Strictly Proper High-Dimensional Sparse Poisson GLMM (200 random effects + 2 hyperparams).

    Demonstrates automatic sparsity detection + star coloring (chi = 2 vs d_x = 201,
    100x HVP compression) scaling cleanly to 200+ dimensions with exact 2D quadrature truth.
    """
    d_x = 200
    rng = np.random.default_rng(seed)
    x_true = rng.normal(-0.3, 0.5, size=d_x)
    y = rng.poisson(np.exp(x_true)).astype(np.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)

    def _nlpdf(v, m, s):
        return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(s) - 0.5 * ((v - m) / s) ** 2

    def log_prob(z: jax.Array) -> jax.Array:
        x = z[:d_x]
        mu = z[d_x]
        log_s = z[d_x + 1]
        out_s = jnp.abs(log_s) > 30.0
        s = jnp.exp(jnp.clip(log_s, -30.0, 30.0))
        lp = _nlpdf(mu, 0.0, 1.5) + _nlpdf(log_s, -0.5, 0.4)
        lp = lp + jnp.sum(_nlpdf(x, mu, s))
        x_safe = jnp.minimum(x, 700.0)
        ll_pois = jnp.where(
            x > 700.0,
            -jnp.inf,
            y_j * x - jnp.exp(x_safe) - jax.scipy.special.gammaln(y_j + 1.0),
        )
        return jnp.where(out_s, -jnp.inf, lp + jnp.sum(ll_pois))

    def _solve_poisson202_quad(
        mu_bounds: tuple[float, float],
        ls_bounds: tuple[float, float],
        n_outer: int,
        n_gh: int,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        mu_nodes = np.linspace(mu_bounds[0], mu_bounds[1], n_outer)
        ls_nodes = np.linspace(ls_bounds[0], ls_bounds[1], n_outer)
        d_mu = float(mu_nodes[1] - mu_nodes[0])
        d_ls = float(ls_nodes[1] - ls_nodes[0])
        lw_m = -0.5 * np.log(2.0 * np.pi) - np.log(1.5) - 0.5 * (mu_nodes / 1.5) ** 2 + np.log(d_mu)
        lw_s = -0.5 * np.log(2.0 * np.pi) - np.log(0.4) - 0.5 * ((ls_nodes + 0.5) / 0.4) ** 2 + np.log(d_ls)

        gh_x, wx = np.polynomial.hermite.hermgauss(n_gh)
        lw_x = np.log(wx) - 0.5 * np.log(np.pi)

        n_grid = len(mu_nodes) * len(ls_nodes)
        lw_2d = np.empty(n_grid)
        mu_flat = np.empty(n_grid)
        ls_flat = np.empty(n_grid)
        ex_grid = np.empty((n_grid, d_x))
        ex2_grid = np.empty((n_grid, d_x))

        y_uniq, inv_idx = np.unique(y, return_inverse=True)
        counts_uniq = np.bincount(inv_idx).astype(np.float64)
        gl_uniq = sp_gammaln(y_uniq + 1.0)

        idx = 0
        for im, mu_v in enumerate(mu_nodes):
            for is_, ls_v in enumerate(ls_nodes):
                s_v = np.exp(ls_v)
                x_nodes = mu_v + np.sqrt(2.0) * s_v * gh_x
                x_safe = np.minimum(x_nodes, 700.0)
                ll_u = np.where(
                    x_nodes[None, :] > 700.0,
                    -np.inf,
                    y_uniq[:, None] * x_nodes[None, :] - np.exp(x_safe[None, :]) - gl_uniq[:, None],
                )
                lwn = ll_u + lw_x[None, :]
                lz_u = logsumexp(lwn, axis=1)
                wn = np.exp(lwn - lz_u[:, None])
                ex_u = np.sum(wn * x_nodes[None, :], axis=1)
                ex2_u = np.sum(wn * (x_nodes[None, :] ** 2), axis=1)
                ex_grid[idx] = ex_u[inv_idx]
                ex2_grid[idx] = ex2_u[inv_idx]
                lw_2d[idx] = lw_m[im] + lw_s[is_] + float(np.sum(counts_uniq * lz_u))
                mu_flat[idx] = mu_v
                ls_flat[idx] = ls_v
                idx += 1

        lz = float(logsumexp(lw_2d))
        pw = np.exp(lw_2d - lz)
        rm = np.zeros(d_x + 2)
        rs = np.zeros(d_x + 2)
        rm[:d_x] = np.sum(pw[:, None] * ex_grid, axis=0)
        ref_ex2 = np.sum(pw[:, None] * ex2_grid, axis=0)
        rs[:d_x] = np.sqrt(np.maximum(ref_ex2 - rm[:d_x] ** 2, 1e-12))
        rm[d_x] = float(np.sum(pw * mu_flat))
        rs[d_x] = float(np.sqrt(max(np.sum(pw * (mu_flat - rm[d_x]) ** 2), 1e-12)))
        rm[d_x + 1] = float(np.sum(pw * ls_flat))
        rs[d_x + 1] = float(np.sqrt(max(np.sum(pw * (ls_flat - rm[d_x + 1]) ** 2), 1e-12)))
        return lz, rm, rs

    lz_coarse, rm_coarse, _ = _solve_poisson202_quad((-2.0, 1.0), (-2.5, 0.8), n_outer=65, n_gh=80)
    lz_order, rm_order, _ = _solve_poisson202_quad((-2.0, 1.0), (-2.5, 0.8), n_outer=97, n_gh=160)
    exact_log_z, ref_mean, ref_sd = _solve_poisson202_quad((-3.5, 2.0), (-3.5, 1.5), n_outer=129, n_gh=160)

    ref_diag = {
        "method": "2d_midpoint_plus_1d_gauss_hermite",
        "coarse_65x65_gh80_log_z": lz_coarse,
        "refined_order_97x97_gh160_log_z": lz_order,
        "wide_domain_129x129_gh160_log_z": exact_log_z,
        "abs_log_z_diff_coarse_vs_wide": abs(lz_coarse - exact_log_z),
        "abs_log_z_diff_order_vs_wide": abs(lz_order - exact_log_z),
        "max_std_mean_diff_coarse_vs_wide": float(np.max(np.abs(rm_coarse - ref_mean) / np.maximum(ref_sd, 1e-8))),
        "max_std_mean_diff_order_vs_wide": float(np.max(np.abs(rm_order - ref_mean) / np.maximum(ref_sd, 1e-8))),
        "wide_mu_bounds": [-3.5, 2.0],
        "wide_log_s_bounds": [-3.5, 1.5],
    }
    print(
        f"[INFO] Poisson GLMM (d=202) quadrature convergence: "
        f"|dlogZ(coarse->wide)|={ref_diag['abs_log_z_diff_coarse_vs_wide']:.3e}, "
        f"|dlogZ(order->wide)|={ref_diag['abs_log_z_diff_order_vs_wide']:.3e}, "
        f"max_z_diff(order->wide)={ref_diag['max_std_mean_diff_order_vs_wide']:.3e}",
        flush=True,
    )

    return BenchmarkTarget(
        name="poisson_glmm_d202",
        display_name="Poisson GLMM (d=202)",
        dim=d_x + 2,
        log_prob=log_prob,
        to_eval_space=lambda z: z,
        ref_mean=ref_mean,
        ref_sd=ref_sd,
        exact_log_z=exact_log_z,
        true_hyper_desc="mu, log_sigma (2D) + 200 RE",
        ref_diagnostics=ref_diag,
    )


def build_posteriordb_target(name: str, display_name: str, hyper_desc: str) -> BenchmarkTarget:
    m = load_posteriordb_model(name)

    def _to_c(draws: np.ndarray) -> np.ndarray:
        return np.asarray(m.to_constrained(jnp.asarray(draws, dtype=jnp.float64)), dtype=np.float64)

    prior_note = (
        "Full Cauchy density restricted to tau > 0 (omits +log 2 half-Cauchy constant)"
        if "eight_schools" in name
        else "Full Normal density restricted to sigma > 0 (omits +log 2 half-Normal constant)"
    )

    return BenchmarkTarget(
        name=name,
        display_name=display_name,
        dim=m.dim,
        log_prob=m.log_prob,
        to_eval_space=_to_c,
        ref_mean=m.ref_loc,
        ref_sd=m.ref_scale,
        exact_log_z=None,
        true_hyper_desc=hyper_desc,
        ref_diagnostics={
            "method": "posteriordb_reference_draws",
            "prior_normalization_convention": prior_note,
        },
    )


def build_linespots_beta_glmm_d47() -> BenchmarkTarget | None:
    """Real-world Linespots d=47 Strictly Proper Hierarchical Beta GLMM (mexam4 on EXAM, N=480).

    3 outer nonlinear scale/dispersion hyperparameters: log_phi, log_sd_proj, log_sd_lang.
    44 inner coordinates: 32 Project random intercepts + 8 language random intercepts + 4 fixed effects.
    """
    csv_path = DATA_DIR / "full_evaluation.csv"
    if not csv_path.exists():
        print(f"[WARN] Linespots CSV not found at {csv_path}; skipping real-world case study.")
        return None

    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    valid = [r for r in rows if float(r["FixCount"]) > 0]
    y_np = np.array([float(r["EXAM"]) for r in valid], dtype=np.float64)
    alg_np = np.array([1.0 if r["Algorithm"] == "Linespots" else 0.0 for r in valid], dtype=np.float64)
    loc_raw = np.array([float(r["LOC"]) for r in valid], dtype=np.float64)
    fix_raw = np.array([float(r["FixCount"]) for r in valid], dtype=np.float64)
    loc_np = (loc_raw - loc_raw.mean()) / loc_raw.std()
    fix_np = (fix_raw - fix_raw.mean()) / fix_raw.std()

    proj_names = sorted(set(r["Project"] for r in valid))
    lang_names = sorted(set(r["language"] for r in valid))
    proj_map = {p: i for i, p in enumerate(proj_names)}
    lang_map = {l: i for i, l in enumerate(lang_names)}
    proj_idx = jnp.asarray([proj_map[r["Project"]] for r in valid], dtype=jnp.int32)
    lang_idx = jnp.asarray([lang_map[r["language"]] for r in valid], dtype=jnp.int32)
    n_proj = len(proj_names)  # 32
    n_lang = len(lang_names)  # 8
    assert n_proj == 32 and n_lang == 8 and len(valid) == 480

    y_j = jnp.asarray(y_np, dtype=jnp.float64)
    alg_j = jnp.asarray(alg_np, dtype=jnp.float64)
    loc_j = jnp.asarray(loc_np, dtype=jnp.float64)
    fix_j = jnp.asarray(fix_np, dtype=jnp.float64)
    log_y = jnp.log(y_j)
    log_1my = jnp.log1p(-y_j)

    def _nlpdf(v, m, s):
        return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(s) - 0.5 * ((v - m) / s) ** 2

    def _weibull_pos_lpdf(log_s: jax.Array, k: float = 2.0, lam: float = 1.0) -> jax.Array:
        # s = exp(log_s) ~ Weibull(k, lam), including +log_s Jacobian (strictly proper on R)
        s = jnp.exp(jnp.clip(log_s, -30.0, 30.0))
        return jnp.log(k) - k * jnp.log(lam) + (k - 1.0) * log_s - (s / lam) ** k + log_s

    log_phi_prior_mean = float(np.log(50.0))
    log_phi_prior_sd = 0.75

    def log_prob(z: jax.Array) -> jax.Array:
        # Layout: [u_proj (32), u_lang (8), beta0, beta_alg, beta_loc, beta_fix, log_phi, log_sd_proj, log_sd_lang]
        u_proj = z[:n_proj]
        u_lang = z[n_proj : n_proj + n_lang]
        b0 = z[40]
        b_alg = z[41]
        b_loc = z[42]
        b_fix = z[43]
        log_phi = z[44]
        log_sd_p = z[45]
        log_sd_l = z[46]

        # Strictly proper overflow guard: zero density (-inf) outside float64-safe region,
        # NEVER freezing prior/likelihood while adding an unbounded Jacobian!
        out_of_bounds = (
            (jnp.abs(log_phi) > 30.0)
            | (jnp.abs(log_sd_p) > 30.0)
            | (jnp.abs(log_sd_l) > 30.0)
        )
        phi = jnp.exp(jnp.clip(log_phi, -30.0, 30.0))
        sd_p = jnp.exp(jnp.clip(log_sd_p, -30.0, 30.0))
        sd_l = jnp.exp(jnp.clip(log_sd_l, -30.0, 30.0))

        # Strictly proper priors on unconstrained coordinates:
        #   beta_0 ~ N(-1, 1^2), beta_{alg,loc,fix} ~ N(0, 0.25^2)
        #   log_phi ~ N(log(50), 0.75^2) (proper on R, no Jacobian mismatch)
        #   sd_proj, sd_lang ~ Weibull(2, 1) transformed to log scale with +log_s Jacobian
        lp = _nlpdf(b0, -1.0, 1.0)
        lp = lp + _nlpdf(b_alg, 0.0, 0.25) + _nlpdf(b_loc, 0.0, 0.25) + _nlpdf(b_fix, 0.0, 0.25)
        lp = lp + _nlpdf(log_phi, log_phi_prior_mean, log_phi_prior_sd)
        lp = lp + _weibull_pos_lpdf(log_sd_p, 2.0, 1.0) + _weibull_pos_lpdf(log_sd_l, 2.0, 1.0)

        # Hierarchical random intercepts (centered)
        lp = lp + jnp.sum(_nlpdf(u_proj, 0.0, sd_p)) + jnp.sum(_nlpdf(u_lang, 0.0, sd_l))

        # Beta(mu * phi, (1 - mu) * phi) likelihood with logit link
        eta = b0 + b_alg * alg_j + b_loc * loc_j + b_fix * fix_j + u_proj[proj_idx] + u_lang[lang_idx]
        out_of_bounds = out_of_bounds | jnp.any(jnp.abs(eta) > 30.0)
        mu = jax.nn.sigmoid(jnp.clip(eta, -30.0, 30.0))
        a = jnp.maximum(mu * phi, 1e-12)
        b = jnp.maximum((1.0 - mu) * phi, 1e-12)
        ll = (
            jax.scipy.special.gammaln(a + b)
            - jax.scipy.special.gammaln(a)
            - jax.scipy.special.gammaln(b)
            + (a - 1.0) * log_y
            + (b - 1.0) * log_1my
        )
        return jnp.where(out_of_bounds, -jnp.inf, lp + jnp.sum(ll))

    # Compute high-precision gold-standard NUTS reference (4 chains x 1200 warmup + 1500 samples)
    print("[INFO] Computing long BlackJAX NUTS reference for proper Linespots d=47 Beta GLMM...", flush=True)
    ref_nuts = _run_nuts_metered(
        log_prob, dim=47, seed=999, n_warmup=1200, n_samples=1500, n_chains=4, init_scale=0.1
    )
    ref_draws = ref_nuts["draws"]
    ref_mean = np.mean(ref_draws, axis=0)
    ref_sd = np.std(ref_draws, axis=0, ddof=1)
    ess_per_coord = ref_nuts["ess_per_coord"]
    mcse = ref_sd / np.sqrt(np.maximum(ess_per_coord, 1.0))
    std_mcse = mcse / np.maximum(ref_sd, 1e-8)

    print(
        f"[INFO] Linespots reference NUTS done: max_rhat={ref_nuts['max_rhat']:.4f}, "
        f"min_ess={ref_nuts['min_ess']:.1f}, max_std_mcse={float(np.max(std_mcse)):.4f}, "
        f"divs={ref_nuts['divergences']}, wall={ref_nuts['wall_s']:.1f}s",
        flush=True,
    )

    ref_diag = {
        "method": "blackjax_nuts_4x_1200w_1500s",
        "seed": 999,
        "n_chains": 4,
        "n_warmup": 1200,
        "n_samples": 1500,
        "max_rhat": ref_nuts["max_rhat"],
        "min_ess": ref_nuts["min_ess"],
        "median_ess": ref_nuts["median_ess"],
        "divergences": ref_nuts["divergences"],
        "wall_s": ref_nuts["wall_s"],
        "grad_evals": ref_nuts["grad_evals"],
        "max_mcse": float(np.max(mcse)),
        "rms_mcse": float(np.sqrt(np.mean(mcse**2))),
        "max_std_mcse": float(np.max(std_mcse)),
        "rms_std_mcse": float(np.sqrt(np.mean(std_mcse**2))),
        "ref_mean": ref_mean.tolist(),
        "ref_sd": ref_sd.tolist(),
        "mcse": mcse.tolist(),
        "preprocessing": {
            "filter": "FixCount > 0 (N = 480, 32 projects, 8 languages)",
            "covariates": "Algorithm indicator (Linespots=1), z-scored LOC and FixCount (population std)",
            "priors": "b0~N(-1,1), b_alg/b_loc/b_fix~N(0,0.25^2), log_phi~N(log(50),0.75^2), sd_proj/sd_lang~Weibull(2,1) on log scale with +log_s Jacobian",
            "overflow_guard": "|log_phi|, |log_sd_p|, |log_sd_l|, |eta| > 30 -> -inf; Beta shape floor 1e-12",
        },
    }

    return BenchmarkTarget(
        name="linespots_beta_glmm_d47",
        display_name="Linespots Beta GLMM (d=47)",
        dim=47,
        log_prob=log_prob,
        to_eval_space=lambda z: z,
        ref_mean=ref_mean,
        ref_sd=ref_sd,
        exact_log_z=None,
        true_hyper_desc="3 nonlinear (log_phi, 2 log_sd) + 44 inner",
        ref_diagnostics=ref_diag,
    )


# --------------------------------------------------------------------------- #
# Metered SOTA Baselines (BlackJAX NUTS & Multi-Path Pathfinder)
# --------------------------------------------------------------------------- #


def _run_nuts_metered(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    seed: int,
    n_warmup: int = 500,
    n_samples: int = 500,
    n_chains: int = 4,
    init_scale: float = 0.25,
) -> dict[str, Any]:
    """Run BlackJAX window-adapted NUTS with honest total (warmup + sampling) grad evals."""
    t0 = time.perf_counter()
    key = jax.random.PRNGKey(seed)
    k_init, k_warm, k_run = jax.random.split(key, 3)
    init_pos = jax.random.normal(k_init, (n_chains, dim)) * init_scale

    warmup = blackjax.window_adaptation(blackjax.nuts, log_prob)

    def _run_chain(pos0, kw, kr):
        (state, params), warm_info = warmup.run(kw, pos0, num_steps=n_warmup)
        warm_steps = jnp.sum(warm_info.info.num_integration_steps)
        kernel = blackjax.nuts(log_prob, **params).step

        def _step(st, k):
            st_next, info = kernel(k, st)
            return st_next, (st_next.position, info.num_integration_steps, info.is_divergent)

        _, (pos_seq, steps_seq, div_seq) = jax.lax.scan(_step, state, jax.random.split(kr, n_samples))
        return pos_seq, warm_steps, jnp.sum(steps_seq), jnp.sum(div_seq)

    warm_keys = jax.random.split(k_warm, n_chains)
    run_keys = jax.random.split(k_run, n_chains)
    chains, warm_steps, samp_steps, divs = jax.vmap(_run_chain)(init_pos, warm_keys, run_keys)
    chains.block_until_ready()

    ess_vals = np.asarray(blackjax.diagnostics.effective_sample_size(chains, chain_axis=0, sample_axis=1))
    rhat_vals = np.asarray(blackjax.diagnostics.potential_scale_reduction(chains, chain_axis=0, sample_axis=1))
    # Count warmup integration steps + sampling integration steps + n_chains warmup initialization gradients
    total_grad = int(jnp.sum(warm_steps) + jnp.sum(samp_steps) + n_chains)
    draws = np.asarray(chains, dtype=np.float64).reshape(-1, dim)
    # Include moment estimation inside common timing endpoint
    _ = np.mean(draws, axis=0)
    _ = np.std(draws, axis=0, ddof=1)
    wall_s = time.perf_counter() - t0
    return {
        "draws": draws,
        "ess_per_coord": ess_vals,
        "min_ess": float(np.nanmin(ess_vals)),
        "median_ess": float(np.nanmedian(ess_vals)),
        "max_rhat": float(np.nanmax(rhat_vals)),
        "divergences": int(jnp.sum(divs)),
        "grad_evals": total_grad,
        "wall_s": float(wall_s),
    }


def _run_pathfinder_metered(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    seed: int,
    num_paths: int = 8,
    num_samples: int = 1024,
    init_scale: float = 0.5,
) -> dict[str, Any]:
    """Run BlackJAX Multi-Path Pathfinder (8-path component-wise IS + PSIS k-hat).

    Each path supplies its own proposal denominator log q_k (stratified component-wise IS,
    not a balance-weighted mixture). Optimizer/line-search/ELBO fit evaluations are not
    exposed by BlackJAX's PathfinderInfo and are therefore labeled uninstrumented (None).
    """
    t0 = time.perf_counter()
    key = jax.random.PRNGKey(seed)
    k_init, k_fit, k_samp = jax.random.split(key, 3)
    init_pos = jax.random.normal(k_init, (num_paths, dim)) * init_scale
    n_per_path = max(16, num_samples // num_paths)

    def _fit_one(pos0, kf, ks):
        state, info = bj_pf.approximate(kf, log_prob, pos0)
        draws_k, logq_k = bj_pf.sample(ks, state, num_samples=n_per_path)
        logp_k = jax.vmap(log_prob)(draws_k)
        return draws_k, logp_k, logq_k

    fit_keys = jax.random.split(k_fit, num_paths)
    samp_keys = jax.random.split(k_samp, num_paths)
    draws_all, logp_all, logq_all = jax.vmap(_fit_one)(init_pos, fit_keys, samp_keys)
    draws_all.block_until_ready()

    draws = np.asarray(draws_all, dtype=np.float64).reshape(-1, dim)
    log_w = np.asarray((logp_all - logq_all).reshape(-1), dtype=np.float64)
    finite = np.isfinite(log_w) & np.all(np.isfinite(draws), axis=-1)
    n_tot = len(draws)
    if np.sum(finite) < 8:
        wall_s = time.perf_counter() - t0
        return {
            "draws": draws,
            "weights": np.full(n_tot, 1.0 / n_tot),
            "log_z_hat": float("nan"),
            "pareto_k": float("inf"),
            "ess": 0.0,
            "ess_ratio": 0.0,
            "logp_evals": n_tot,
            "grad_evals": None,
            "wall_s": float(wall_s),
        }
    draws_f = draws[finite]
    lw_f = log_w[finite]
    log_z_hat = float(logsumexp(lw_f) - np.log(n_tot))
    w_raw = np.exp(lw_f - logsumexp(lw_f))
    ess = float(1.0 / np.sum(w_raw**2))
    w_psis, pareto_k = psis_smooth(lw_f)
    # Include moment computation inside common timing endpoint
    m_tmp = np.sum(w_psis[:, None] * draws_f, axis=0)
    _ = np.sqrt(np.maximum(np.sum(w_psis[:, None] * (draws_f - m_tmp[None, :]) ** 2, axis=0), 1e-16))
    wall_s = time.perf_counter() - t0
    return {
        "draws": draws_f,
        "weights": w_psis,
        "log_z_hat": log_z_hat,
        "pareto_k": pareto_k,
        "ess": ess,
        "ess_ratio": ess / n_tot,
        "logp_evals": n_tot,
        "grad_evals": None,
        "wall_s": float(wall_s),
    }


def _score_moments(
    draws: np.ndarray,
    weights: np.ndarray | None,
    target: BenchmarkTarget,
    override_mean_unconstrained: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standardized mean and relative SD errors against target reference."""
    c_draws = target.to_eval_space(draws)
    if weights is None:
        mean = np.mean(c_draws, axis=0)
        sd = np.std(c_draws, axis=0, ddof=1)
    else:
        w = weights / np.sum(weights)
        mean = np.sum(w[:, None] * c_draws, axis=0)
        sd = np.sqrt(np.maximum(np.sum(w[:, None] * (c_draws - mean[None, :]) ** 2, axis=0), 1e-16))

    if override_mean_unconstrained is not None and target.name not in (
        "eight_schools_centered",
        "eight_schools_noncentered",
        "blr",
    ):
        mean = override_mean_unconstrained

    mean_z = np.abs(mean - target.ref_mean) / np.maximum(target.ref_sd, 1e-8)
    sd_err = np.abs(sd / np.maximum(target.ref_sd, 1e-8) - 1.0)
    return {
        "rms_mean_z": float(np.sqrt(np.mean(mean_z**2))),
        "max_mean_z": float(np.max(mean_z)),
        "rms_sd_rel_err": float(np.sqrt(np.mean(sd_err**2))),
        "max_sd_rel_err": float(np.max(sd_err)),
    }


# --------------------------------------------------------------------------- #
# Main Benchmark Runner
# --------------------------------------------------------------------------- #


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [0, 1, 2]

    targets: list[BenchmarkTarget] = [
        build_linear_gaussian_d52(seed=42),
        build_poisson_glmm_d42(seed=101),
        build_poisson_glmm_d202(seed=202),
        build_posteriordb_target("eight_schools_centered", "Eight Schools (Centered, d=10)", "mu, log_tau (2D)"),
        build_posteriordb_target("eight_schools_noncentered", "Eight Schools (Non-Centered, d=10)", "log_tau (1D)"),
        build_posteriordb_target("blr", "Bayesian Linear Reg. (d=6)", "log_sigma (1D)"),
    ]
    linespots = build_linespots_beta_glmm_d47()
    if linespots is not None:
        targets.append(linespots)

    all_runs: list[dict[str, Any]] = []

    for tgt in targets:
        print(f"\n=== Target: {tgt.display_name} (d={tgt.dim}) ===", flush=True)
        # Tune sample budgets moderately for CPU runtime while keeping high statistical precision
        n_pilot = 128 if tgt.dim <= 50 else 96
        n_samp = 1536 if tgt.name in ("poisson_glmm_d42", "poisson_glmm_d202") else 1024
        nuts_warm = 500
        nuts_samp = 500

        for seed in seeds:
            # 1. Polished Black-Box INLA
            res_pol = run_polished_inla(
                tgt.log_prob,
                tgt.dim,
                seed=seed,
                n_pilot=n_pilot,
                n_samples=n_samp,
                max_theta_dim=8,
                use_stein_cv=True,
                imh_khat_threshold=0.7,
            )
            sc_pol = _score_moments(res_pol.draws, res_pol.weights, tgt)
            sc_pol_stein = _score_moments(
                res_pol.draws, res_pol.weights, tgt, override_mean_unconstrained=res_pol.mean_stein
            )
            lz_err_pol = (
                abs(res_pol.log_z_hat - tgt.exact_log_z) if tgt.exact_log_z is not None else None
            )
            uses_stein_eval = tgt.name not in (
                "eight_schools_centered",
                "eight_schools_noncentered",
                "blr",
            )
            pol_mean_est_label = "Stein CV" if uses_stein_eval else "PSIS (constrained)"
            if res_pol.imh_triggered:
                pol_mean_est_label = "Laplace-NUTS" if len(res_pol.x_idx) else "IMH"
            row_pol = {
                "target": tgt.name,
                "target_label": tgt.display_name,
                "dim": tgt.dim,
                "method": "Polished INLA",
                "mean_estimator": pol_mean_est_label,
                "seed": seed,
                "d_theta": len(res_pol.theta_idx),
                "d_x": len(res_pol.x_idx),
                "is_quadratic_x": res_pol.is_quadratic_x,
                "chromatic_number": res_pol.chromatic_number,
                "used_sparse_hessian": res_pol.used_sparse_hessian,
                "theta_idx": res_pol.theta_idx.tolist(),
                "theta_probe": res_pol.theta_probe.tolist(),
                "theta_sym": res_pol.theta_sym.tolist(),
                "jitter_count": res_pol.jitter_count,
                "rms_mean_z": sc_pol["rms_mean_z"],
                "rms_mean_z_stein": sc_pol_stein["rms_mean_z"],
                "max_mean_z": sc_pol["max_mean_z"],
                "rms_sd_rel_err": sc_pol["rms_sd_rel_err"],
                "log_z_hat": res_pol.log_z_hat,
                "log_z_se_raw": res_pol.log_z_se,
                "exact_log_z": tgt.exact_log_z,
                "log_z_err": lz_err_pol,
                "pareto_k": res_pol.pareto_k,
                "ess": res_pol.ess,
                "ess_ratio": res_pol.ess_ratio,
                "imh_triggered": res_pol.imh_triggered,
                "imh_accept_rate": res_pol.imh_accept_rate,
                "divergences": None,
                "max_rhat": res_pol.imh_max_rhat,
                "logp_evals": res_pol.eval_counts.logp_evals,
                "grad_evals": res_pol.eval_counts.grad_evals,
                "hvp_evals": res_pol.eval_counts.hvp_evals,
                "total_evals": res_pol.eval_counts.total_evals,
                "wall_s": res_pol.wall_s,
            }
            all_runs.append(row_pol)

            # 2. Unpolished Black-Box INLA (ablation)
            res_unp = run_unpolished_inla(
                tgt.log_prob,
                tgt.dim,
                seed=seed,
                n_pilot=n_pilot,
                n_samples=n_samp,
                max_theta_dim=8,
            )
            sc_unp = _score_moments(res_unp.draws, res_unp.weights, tgt)
            lz_err_unp = (
                abs(res_unp.log_z_hat - tgt.exact_log_z) if tgt.exact_log_z is not None else None
            )
            row_unp = {
                "target": tgt.name,
                "target_label": tgt.display_name,
                "dim": tgt.dim,
                "method": "Unpolished INLA",
                "mean_estimator": "PSIS (Laplace)",
                "seed": seed,
                "d_theta": len(res_unp.theta_idx),
                "d_x": len(res_unp.x_idx),
                "is_quadratic_x": res_unp.is_quadratic_x,
                "chromatic_number": res_unp.chromatic_number,
                "used_sparse_hessian": res_unp.used_sparse_hessian,
                "theta_idx": res_unp.theta_idx.tolist(),
                "theta_probe": res_unp.theta_probe.tolist(),
                "theta_sym": res_unp.theta_sym.tolist(),
                "jitter_count": res_unp.jitter_count,
                "rms_mean_z": sc_unp["rms_mean_z"],
                "rms_mean_z_stein": sc_unp["rms_mean_z"],
                "max_mean_z": sc_unp["max_mean_z"],
                "rms_sd_rel_err": sc_unp["rms_sd_rel_err"],
                "log_z_hat": res_unp.log_z_hat,
                "log_z_se_raw": res_unp.log_z_se,
                "exact_log_z": tgt.exact_log_z,
                "log_z_err": lz_err_unp,
                "pareto_k": res_unp.pareto_k,
                "ess": res_unp.ess,
                "ess_ratio": res_unp.ess_ratio,
                "imh_triggered": False,
                "imh_accept_rate": None,
                "divergences": None,
                "max_rhat": None,
                "logp_evals": res_unp.eval_counts.logp_evals,
                "grad_evals": res_unp.eval_counts.grad_evals,
                "hvp_evals": res_unp.eval_counts.hvp_evals,
                "total_evals": res_unp.eval_counts.total_evals,
                "wall_s": res_unp.wall_s,
            }
            all_runs.append(row_unp)

            # 3. BlackJAX NUTS (diag)
            res_nuts = _run_nuts_metered(
                tgt.log_prob,
                tgt.dim,
                seed=seed + 100,
                n_warmup=nuts_warm,
                n_samples=nuts_samp,
                n_chains=4,
                init_scale=0.15 if tgt.dim >= 40 else 0.3,
            )
            sc_nuts = _score_moments(res_nuts["draws"], None, tgt)
            row_nuts = {
                "target": tgt.name,
                "target_label": tgt.display_name,
                "dim": tgt.dim,
                "method": "BlackJAX NUTS",
                "mean_estimator": "MCMC mean",
                "seed": seed,
                "d_theta": None,
                "d_x": None,
                "is_quadratic_x": None,
                "chromatic_number": None,
                "used_sparse_hessian": None,
                "theta_idx": None,
                "theta_probe": None,
                "theta_sym": None,
                "jitter_count": None,
                "rms_mean_z": sc_nuts["rms_mean_z"],
                "rms_mean_z_stein": sc_nuts["rms_mean_z"],
                "max_mean_z": sc_nuts["max_mean_z"],
                "rms_sd_rel_err": sc_nuts["rms_sd_rel_err"],
                "log_z_hat": None,
                "log_z_se_raw": None,
                "exact_log_z": tgt.exact_log_z,
                "log_z_err": None,
                "pareto_k": None,
                "ess": res_nuts["min_ess"],
                "ess_ratio": res_nuts["min_ess"] / float(nuts_samp * 4),
                "imh_triggered": False,
                "imh_accept_rate": None,
                "divergences": res_nuts["divergences"],
                "max_rhat": res_nuts["max_rhat"],
                "logp_evals": 0,
                "grad_evals": res_nuts["grad_evals"],
                "hvp_evals": 0,
                "total_evals": res_nuts["grad_evals"],
                "wall_s": res_nuts["wall_s"],
            }
            all_runs.append(row_nuts)

            # 4. BlackJAX Multi-Path Pathfinder (8-path component-wise IS)
            res_pf = _run_pathfinder_metered(
                tgt.log_prob,
                tgt.dim,
                seed=seed + 200,
                num_paths=8,
                num_samples=1024,
                init_scale=0.3,
            )
            sc_pf = _score_moments(res_pf["draws"], res_pf["weights"], tgt)
            lz_err_pf = (
                abs(res_pf["log_z_hat"] - tgt.exact_log_z)
                if (tgt.exact_log_z is not None and math.isfinite(res_pf["log_z_hat"]))
                else None
            )
            row_pf = {
                "target": tgt.name,
                "target_label": tgt.display_name,
                "dim": tgt.dim,
                "method": "Pathfinder (8-path)",
                "mean_estimator": "PSIS (comp. IS)",
                "seed": seed,
                "d_theta": None,
                "d_x": None,
                "is_quadratic_x": None,
                "chromatic_number": None,
                "used_sparse_hessian": None,
                "theta_idx": None,
                "theta_probe": None,
                "theta_sym": None,
                "jitter_count": None,
                "rms_mean_z": sc_pf["rms_mean_z"],
                "rms_mean_z_stein": sc_pf["rms_mean_z"],
                "max_mean_z": sc_pf["max_mean_z"],
                "rms_sd_rel_err": sc_pf["rms_sd_rel_err"],
                "log_z_hat": res_pf["log_z_hat"],
                "log_z_se_raw": None,
                "exact_log_z": tgt.exact_log_z,
                "log_z_err": lz_err_pf,
                "pareto_k": res_pf["pareto_k"],
                "ess": res_pf["ess"],
                "ess_ratio": res_pf["ess_ratio"],
                "imh_triggered": False,
                "imh_accept_rate": None,
                "divergences": None,
                "max_rhat": None,
                "logp_evals": res_pf["logp_evals"],
                "grad_evals": None,
                "hvp_evals": 0,
                "total_evals": None,
                "wall_s": res_pf["wall_s"],
            }
            all_runs.append(row_pf)

            print(
                f"  seed={seed} | PolINLA: z_err={row_pol['rms_mean_z']:.3f} (Stein={row_pol['rms_mean_z_stein']:.3f}), "
                f"sd_err={row_pol['rms_sd_rel_err']:.3f}, k={row_pol['pareto_k']:.2f}, "
                f"evals={row_pol['total_evals']}, t={row_pol['wall_s']:.2f}s | "
                f"UnpINLA: z_err={row_unp['rms_mean_z']:.3f}, sd_err={row_unp['rms_sd_rel_err']:.3f} | "
                f"NUTS: z_err={row_nuts['rms_mean_z']:.3f}, divs={row_nuts['divergences']}, "
                f"evals={row_nuts['total_evals']}, t={row_nuts['wall_s']:.2f}s | "
                f"PF: z_err={row_pf['rms_mean_z']:.3f}, k={row_pf['pareto_k']:.2f}",
                flush=True,
            )

    # Aggregate summary by (target, method)
    summary_rows: list[dict[str, Any]] = []
    seen_pairs: list[tuple[str, str]] = []
    for r in all_runs:
        pair = (r["target"], r["method"])
        if pair not in seen_pairs:
            seen_pairs.append(pair)

    def _safe_stats(vals: list[Any]) -> tuple[float | None, float | None]:
        clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        if not clean:
            return None, None
        return float(np.mean(clean)), float(np.std(clean, ddof=1) if len(clean) > 1 else 0.0)

    for tgt_name, meth in seen_pairs:
        sub = [r for r in all_runs if r["target"] == tgt_name and r["method"] == meth]
        mz_m, mz_s = _safe_stats([r["rms_mean_z"] for r in sub])
        mzs_m, mzs_s = _safe_stats([r["rms_mean_z_stein"] for r in sub])
        sd_m, sd_s = _safe_stats([r["rms_sd_rel_err"] for r in sub])
        lzh_m, lzh_s = _safe_stats([r["log_z_hat"] for r in sub])
        lzse_m, _ = _safe_stats([r["log_z_se_raw"] for r in sub])
        lz_m, lz_s = _safe_stats([r["log_z_err"] for r in sub])
        k_m, k_s = _safe_stats([r["pareto_k"] for r in sub])
        ess_m, ess_s = _safe_stats([r["ess"] for r in sub])
        lp_m, _ = _safe_stats([r["logp_evals"] for r in sub])
        gr_m, _ = _safe_stats([r["grad_evals"] for r in sub])
        hvp_m, _ = _safe_stats([r["hvp_evals"] for r in sub])
        ev_m, ev_s = _safe_stats([r["total_evals"] for r in sub])
        w_m, w_s = _safe_stats([r["wall_s"] for r in sub])
        div_m, _ = _safe_stats([r["divergences"] for r in sub])
        jit_sum = (
            sum(int(r["jitter_count"]) for r in sub if r["jitter_count"] is not None)
            if any(r["jitter_count"] is not None for r in sub)
            else None
        )

        summary_rows.append(
            {
                "target": tgt_name,
                "target_label": sub[0]["target_label"],
                "dim": sub[0]["dim"],
                "method": meth,
                "mean_estimator": " / ".join(sorted({r["mean_estimator"] for r in sub})),
                "d_theta": sub[0]["d_theta"],
                "d_x": sub[0]["d_x"],
                "is_quadratic_x": sub[0]["is_quadratic_x"],
                "chromatic_number": sub[0]["chromatic_number"],
                "used_sparse_hessian": sub[0]["used_sparse_hessian"],
                "rms_mean_z_mean": mz_m,
                "rms_mean_z_sd": mz_s,
                "rms_mean_z_stein_mean": mzs_m,
                "rms_mean_z_stein_sd": mzs_s,
                "rms_sd_rel_err_mean": sd_m,
                "rms_sd_rel_err_sd": sd_s,
                "log_z_hat_mean": lzh_m,
                "log_z_hat_sd": lzh_s,
                "log_z_se_raw_mean": lzse_m,
                "log_z_err_mean": lz_m,
                "log_z_err_sd": lz_s,
                "pareto_k_mean": k_m,
                "pareto_k_sd": k_s,
                "ess_mean": ess_m,
                "ess_sd": ess_s,
                "logp_evals_mean": lp_m,
                "grad_evals_mean": gr_m,
                "hvp_evals_mean": hvp_m,
                "total_evals_mean": ev_m,
                "total_evals_sd": ev_s,
                "wall_s_mean": w_m,
                "wall_s_sd": w_s,
                "divergences_mean": div_m,
                "imh_triggered_count": sum(1 for r in sub if r["imh_triggered"]),
                "jitter_count_sum": jit_sum,
            }
        )

    # Write strict RFC-8259 JSON
    ref_diagnostics = {tgt.name: tgt.ref_diagnostics for tgt in targets}
    payload = _clean_json(
        {
            "source_sha256": {
                name: hashlib.sha256((THIS_DIR / name).read_bytes()).hexdigest()
                for name in ("polished_inla.py", "run_bench.py")
            },
            "seeds": seeds,
            "reference_diagnostics": ref_diagnostics,
            "runs": all_runs,
            "summary": summary_rows,
        }
    )
    json_path = RESULTS_DIR / "bench_results.json"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Write tidy CSVs
    run_cols = [
        "target", "target_label", "dim", "method", "mean_estimator", "seed",
        "d_theta", "d_x", "is_quadratic_x", "chromatic_number", "used_sparse_hessian", "jitter_count",
        "rms_mean_z", "rms_mean_z_stein", "max_mean_z", "rms_sd_rel_err",
        "log_z_hat", "log_z_se_raw", "exact_log_z", "log_z_err", "pareto_k", "ess", "ess_ratio",
        "imh_triggered", "imh_accept_rate", "divergences", "max_rhat",
        "logp_evals", "grad_evals", "hvp_evals", "total_evals", "wall_s",
    ]
    with (RESULTS_DIR / "bench_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=run_cols)
        w.writeheader()
        for r in payload["runs"]:
            w.writerow({c: r.get(c, "") for c in run_cols})

    sum_cols = list(summary_rows[0].keys())
    with (RESULTS_DIR / "bench_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sum_cols)
        w.writeheader()
        for r in payload["summary"]:
            w.writerow({c: r.get(c, "") for c in sum_cols})

    print(f"\n[DONE] Saved {json_path}, bench_runs.csv, bench_summary.csv", flush=True)


if __name__ == "__main__":
    main()
