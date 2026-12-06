"""Benchmark target models: synthetic pathologies, posteriordb, and real-world case studies.

All targets are pure JAX float64 unconstrained log-densities on R^d.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln

jax.config.update("jax_enable_x64", True)

THIS_DIR = Path(__file__).resolve().parent
DATA_DIR = THIS_DIR / "data"
SHARED_PY = THIS_DIR.parents[2] / "shared" / "python"
if str(SHARED_PY) not in sys.path:
    sys.path.insert(0, str(SHARED_PY))

from sota_and_posteriordb import load_posteriordb_model  # noqa: E402


@dataclass(frozen=True)
class BenchmarkTarget:
    name: str
    category: str  # "synthetic", "posteriordb", "real_world"
    dim: int
    log_prob: Callable[[jax.Array], jax.Array]
    description: str
    ref_mean: np.ndarray | None = None
    ref_sd: np.ndarray | None = None
    to_constrained: Callable[[jax.Array], jax.Array] | None = None


def _normal_lpdf(x: jax.Array, mu: jax.Array | float, sigma: jax.Array | float) -> jax.Array:
    return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2


def _weibull_log_scale_lpdf(log_s: jax.Array, k: float = 2.0, lam: float = 1.0) -> jax.Array:
    """Weibull(k, lam) prior on s = exp(log_s) including +log_s Jacobian."""
    # p(s) = (k/lam) * (s/lam)^(k-1) * exp(-(s/lam)^k), ds/d(log_s) = s
    # log p(log_s) = log(k) - k*log(lam) + k*log_s - (exp(log_s)/lam)^k
    s = jnp.exp(log_s)
    return jnp.log(k) - k * jnp.log(lam) + k * log_s - (s / lam) ** k


def _gamma_log_param_lpdf(log_x: jax.Array, shape: float, rate: float) -> jax.Array:
    """Gamma(shape, rate) prior on x = exp(log_x) including +log_x Jacobian."""
    x = jnp.exp(log_x)
    return shape * jnp.log(rate) - gammaln(shape) + shape * log_x - rate * x


# ---------------------------------------------------------------------------
# 1. Synthetic pathologies
# ---------------------------------------------------------------------------


def make_neals_funnel(dim: int) -> BenchmarkTarget:
    def log_prob(theta: jax.Array) -> jax.Array:
        v = theta[0]
        x = theta[1:]
        lp_v = _normal_lpdf(v, 0.0, 3.0)
        lp_x = -0.5 * jnp.sum(x**2 * jnp.exp(-v) + v + jnp.log(2.0 * jnp.pi))
        return lp_v + lp_x

    ref_mean = np.zeros(dim, dtype=np.float64)
    # Exact marginal variance of x_i: E[exp(v)] = exp(0.5 * 9) = exp(4.5)
    ref_sd = np.full(dim, np.exp(2.25), dtype=np.float64)
    ref_sd[0] = 3.0
    return BenchmarkTarget(
        name=f"neals_funnel_{dim}d",
        category="synthetic",
        dim=dim,
        log_prob=log_prob,
        description=f"{dim}D Neal's centered hierarchical funnel",
        ref_mean=ref_mean,
        ref_sd=ref_sd,
    )


def make_mixed_hierarchical_funnel() -> BenchmarkTarget:
    """12D mixed hierarchical funnel: 5 data-poor (sigma=10) + 5 data-rich (sigma=0.05) groups."""
    y_poor = jnp.array([1.2, -0.8, 0.5, 2.1, -1.5], dtype=jnp.float64)
    s_poor = jnp.full(5, 10.0, dtype=jnp.float64)
    y_rich = jnp.array([1.5, -1.2, 0.9, -0.4, 2.0], dtype=jnp.float64)
    s_rich = jnp.full(5, 0.05, dtype=jnp.float64)
    y = jnp.concatenate([y_poor, y_rich])
    s = jnp.concatenate([s_poor, s_rich])

    def log_prob(theta: jax.Array) -> jax.Array:
        eff = theta[:10]
        mu = theta[10]
        log_tau = theta[11]
        tau = jnp.exp(log_tau)
        lp = _normal_lpdf(mu, 0.0, 3.0) + _normal_lpdf(log_tau, 0.0, 1.5)
        lp = lp + jnp.sum(_normal_lpdf(eff, mu, tau))
        lp = lp + jnp.sum(_normal_lpdf(y, eff, s))
        return lp

    return BenchmarkTarget(
        name="mixed_hierarchical_funnel",
        category="synthetic",
        dim=12,
        log_prob=log_prob,
        description="12D mixed data-poor/data-rich hierarchical funnel",
    )


def make_hierarchical_funnel_100d_2parent() -> BenchmarkTarget:
    """100D two-parent mixed data-poor/data-rich centered hierarchical funnel.

    Family A: 48 data-poor groups (sigma_y = 10.0) under (mu_a, log_tau_a).
    Family B: 40 data-poor groups (sigma_y = 10.0) + 8 data-rich groups (sigma_y = 0.1)
              under (mu_b, log_tau_b).
    Total dimension d = 48 + 48 + 2 + 2 = 100.
    """
    rng = np.random.default_rng(42)
    n_a = 48
    theta_a_true = rng.normal(0.5, 1.0, size=n_a)
    s_a = np.full(n_a, 10.0, dtype=np.float64)
    y_a = rng.normal(theta_a_true, s_a)

    n_b_poor, n_b_rich = 40, 8
    theta_b_true = rng.normal(-0.5, 1.0, size=n_b_poor + n_b_rich)
    s_b = np.concatenate([np.full(n_b_poor, 10.0), np.full(n_b_rich, 0.1)])
    y_b = rng.normal(theta_b_true, s_b)

    y_a_j = jnp.asarray(y_a, dtype=jnp.float64)
    s_a_j = jnp.asarray(s_a, dtype=jnp.float64)
    y_b_j = jnp.asarray(y_b, dtype=jnp.float64)
    s_b_j = jnp.asarray(s_b, dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        eff_a = theta[0:48]
        eff_b = theta[48:96]
        mu_a, mu_b = theta[96], theta[97]
        log_tau_a, log_tau_b = theta[98], theta[99]
        tau_a, tau_b = jnp.exp(log_tau_a), jnp.exp(log_tau_b)

        lp = (
            _normal_lpdf(mu_a, 0.0, 3.0)
            + _normal_lpdf(mu_b, 0.0, 3.0)
            + _normal_lpdf(log_tau_a, 0.0, 1.5)
            + _normal_lpdf(log_tau_b, 0.0, 1.5)
        )
        lp = lp + jnp.sum(_normal_lpdf(eff_a, mu_a, tau_a))
        lp = lp + jnp.sum(_normal_lpdf(eff_b, mu_b, tau_b))
        lp = lp + jnp.sum(_normal_lpdf(y_a_j, eff_a, s_a_j))
        lp = lp + jnp.sum(_normal_lpdf(y_b_j, eff_b, s_b_j))
        return lp

    return BenchmarkTarget(
        name="hierarchical_funnel_100d_2parent",
        category="synthetic",
        dim=100,
        log_prob=log_prob,
        description="100D 2-parent mixed hierarchical funnel (48 poor + 40 poor/8 rich)",
    )


def make_rosenbrock(dim: int = 10, b: float = 50.0) -> BenchmarkTarget:
    """Standard 10D block/hybrid Rosenbrock (5 coupled 2D banana pairs, Pagani et al. 2022).

    Exact marginals per pair (X, Y):
      X ~ N(1, 1) => mean = 1.0, var = 1.0
      Y | X ~ N(X^2, 1 / (2*b)) => E[Y] = E[X^2] = 2.0,
      Var(Y) = Var(X^2) + 1 / (2*b) = 6.0 + 1 / (2*b)  (= 6.01 for b = 50).
    """
    def log_prob(theta: jax.Array) -> jax.Array:
        x_even = theta[0::2]
        x_odd = theta[1::2]
        return -jnp.sum(b * (x_odd - x_even ** 2) ** 2 + 0.5 * (1.0 - x_even) ** 2)

    ref_mean = np.empty(dim, dtype=np.float64)
    ref_sd = np.empty(dim, dtype=np.float64)
    ref_mean[0::2] = 1.0
    ref_mean[1::2] = 2.0
    ref_sd[0::2] = 1.0
    ref_sd[1::2] = np.sqrt(6.0 + 1.0 / (2.0 * b))

    return BenchmarkTarget(
        name=f"rosenbrock_{dim}d",
        category="synthetic",
        dim=dim,
        log_prob=log_prob,
        description=f"{dim}D block Rosenbrock (5x2D curved ridges, b={b:.0f})",
        ref_mean=ref_mean,
        ref_sd=ref_sd,
    )


def make_ill_cond_gaussian(dim: int = 100, kappa: float = 1e4) -> BenchmarkTarget:
    rng = np.random.default_rng(42)
    Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigs = np.geomspace(1.0, kappa, dim)
    prec = jnp.asarray((Q * eigs) @ Q.T, dtype=jnp.float64)
    cov = (Q * (1.0 / eigs)) @ Q.T
    mu_np = rng.standard_normal(dim)
    mu = jnp.asarray(mu_np, dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        diff = theta - mu
        return -0.5 * jnp.dot(diff, prec @ diff)

    return BenchmarkTarget(
        name=f"ill_cond_gaussian_{dim}d",
        category="synthetic",
        dim=dim,
        log_prob=log_prob,
        description=f"{dim}D rotated ill-conditioned Gaussian (kappa={kappa:.0e})",
        ref_mean=mu_np,
        ref_sd=np.sqrt(np.diag(cov)),
    )


# ---------------------------------------------------------------------------
# 2. posteriordb models
# ---------------------------------------------------------------------------


def make_posteriordb_target(name: str) -> BenchmarkTarget:
    m = load_posteriordb_model(name)
    return BenchmarkTarget(
        name=name,
        category="posteriordb",
        dim=m.dim,
        log_prob=m.log_prob,
        description=f"posteriordb {m.posteriordb_id} (d={m.dim})",
        ref_mean=m.ref_loc,
        ref_sd=m.ref_scale,
        to_constrained=m.to_constrained,
    )


# ---------------------------------------------------------------------------
# 3. Real-world case studies
# ---------------------------------------------------------------------------


def make_linespots_beta_glmm() -> BenchmarkTarget:
    """Real-world Linespots d=47 Hierarchical Beta GLMM (N=480, 32 Projects, 8 Languages).

    Model M4 (centered hierarchical parameterization):
      AUROC ~ Beta(mu * phi, (1 - mu) * phi)
      logit(mu) = beta_0 + beta_alg * Alg + beta_loc * LOC_z + beta_fix * Fix_z
                  + u_proj[Project] + u_lang[language]
      u_proj ~ N(0, sigma_proj^2),  u_lang ~ N(0, sigma_lang^2)
    """
    csv_path = DATA_DIR / "full_evaluation.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")

    rows = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            if float(r["FixCount"]) > 0.0:
                rows.append(r)

    y_np = np.clip(np.array([float(r["AUROC"]) for r in rows], dtype=np.float64), 1e-5, 1.0 - 1e-5)
    alg_np = np.array([1.0 if r["Algorithm"] == "Linespots" else 0.0 for r in rows], dtype=np.float64)
    loc_raw = np.array([float(r["LOC"]) for r in rows], dtype=np.float64)
    fix_raw = np.array([float(r["FixCount"]) for r in rows], dtype=np.float64)
    loc_z = (loc_raw - loc_raw.mean()) / (loc_raw.std() + 1e-12)
    fix_z = (fix_raw - fix_raw.mean()) / (fix_raw.std() + 1e-12)

    projects = sorted({r["Project"] for r in rows})
    languages = sorted({r["language"] for r in rows})
    proj_map = {p: i for i, p in enumerate(projects)}
    lang_map = {l: i for i, l in enumerate(languages)}
    proj_idx = jnp.asarray([proj_map[r["Project"]] for r in rows], dtype=jnp.int32)
    lang_idx = jnp.asarray([lang_map[r["language"]] for r in rows], dtype=jnp.int32)

    J_proj = len(projects)
    J_lang = len(languages)
    dim = 4 + J_proj + J_lang + 3  # 4 fixed + 32 proj + 8 lang + log_s_proj + log_s_lang + log_phi = 47

    y_j = jnp.asarray(y_np, dtype=jnp.float64)
    log_y = jnp.log(y_j)
    log_1my = jnp.log1p(-y_j)
    alg_j = jnp.asarray(alg_np, dtype=jnp.float64)
    loc_j = jnp.asarray(loc_z, dtype=jnp.float64)
    fix_j = jnp.asarray(fix_z, dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        b0, b_alg, b_loc, b_fix = theta[0], theta[1], theta[2], theta[3]
        u_proj = theta[4 : 4 + J_proj]
        u_lang = theta[4 + J_proj : 4 + J_proj + J_lang]
        log_sp = theta[4 + J_proj + J_lang]
        log_sl = theta[5 + J_proj + J_lang]
        log_phi = theta[6 + J_proj + J_lang]

        sp = jnp.exp(log_sp)
        sl = jnp.exp(log_sl)
        phi = jnp.exp(log_phi)

        # Priors matching Linespots RQ1_analysis_report.Rmd
        lp = (
            _normal_lpdf(b0, -2.0, 1.0)
            + _normal_lpdf(b_alg, 0.0, 0.25)
            + _normal_lpdf(b_loc, 0.0, 0.25)
            + _normal_lpdf(b_fix, 0.0, 0.25)
            + _weibull_log_scale_lpdf(log_sp, k=2.0, lam=1.0)
            + _weibull_log_scale_lpdf(log_sl, k=2.0, lam=1.0)
            + _gamma_log_param_lpdf(log_phi, shape=6.25, rate=0.125)
        )
        # Centered hierarchical random effects
        lp = lp + jnp.sum(_normal_lpdf(u_proj, 0.0, sp))
        lp = lp + jnp.sum(_normal_lpdf(u_lang, 0.0, sl))

        # Beta(mu * phi, (1 - mu) * phi) likelihood
        eta = b0 + b_alg * alg_j + b_loc * loc_j + b_fix * fix_j + u_proj[proj_idx] + u_lang[lang_idx]
        mu = jax.nn.sigmoid(eta)
        mu = jnp.clip(mu, 1e-7, 1.0 - 1e-7)
        a = mu * phi
        b = (1.0 - mu) * phi
        ll = jnp.sum(gammaln(phi) - gammaln(a) - gammaln(b) + (a - 1.0) * log_y + (b - 1.0) * log_1my)
        return lp + ll

    return BenchmarkTarget(
        name="linespots_beta_glmm",
        category="real_world",
        dim=dim,
        log_prob=log_prob,
        description=f"Real-world Linespots Beta GLMM (N={len(rows)}, J_proj={J_proj}, J_lang={J_lang}, d={dim})",
    )


def make_bodyfat_gamma() -> BenchmarkTarget:
    """Real-world Bodyfat d=15 Gamma-log regression (N=249 with siri > 1, K=13 collinear predictors)."""
    txt_path = DATA_DIR / "bodyfat.txt"
    if not txt_path.exists():
        raise FileNotFoundError(f"Missing {txt_path}")

    pred_cols = [
        "age", "weight", "height", "neck", "chest", "abdomen",
        "hip", "thigh", "knee", "ankle", "biceps", "forearm", "wrist",
    ]
    rows = []
    with txt_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        for r in reader:
            if float(r["siri"]) > 1.0:
                rows.append(r)

    y_np = np.array([float(r["siri"]) for r in rows], dtype=np.float64)
    X_raw = np.array([[float(r[c]) for c in pred_cols] for r in rows], dtype=np.float64)
    X_z = (X_raw - X_raw.mean(axis=0)) / (X_raw.std(axis=0) + 1e-12)

    y_j = jnp.asarray(y_np, dtype=jnp.float64)
    log_y = jnp.log(y_j)
    X_j = jnp.asarray(X_z, dtype=jnp.float64)
    K = X_z.shape[1]
    dim = 1 + K + 1  # intercept + 13 slopes + log_shape = 15

    def log_prob(theta: jax.Array) -> jax.Array:
        b0 = theta[0]
        beta = theta[1 : 1 + K]
        log_alpha = theta[1 + K]
        alpha = jnp.exp(log_alpha)

        lp = _normal_lpdf(b0, 3.0, 1.0) + jnp.sum(_normal_lpdf(beta, 0.0, 1.0))
        lp = lp + _gamma_log_param_lpdf(log_alpha, shape=2.0, rate=0.1)

        log_mu = b0 + X_j @ beta
        log_rate = log_alpha - log_mu
        rate = jnp.exp(log_rate)
        ll = jnp.sum(alpha * log_rate - gammaln(alpha) + (alpha - 1.0) * log_y - rate * y_j)
        return lp + ll

    return BenchmarkTarget(
        name="bodyfat_gamma",
        category="real_world",
        dim=dim,
        log_prob=log_prob,
        description=f"Real-world Bodyfat Gamma-log GLM (N={len(rows)}, K={K}, d={dim})",
    )


def get_all_targets() -> list[BenchmarkTarget]:
    """Return the full benchmark suite of 11 targets."""
    return [
        make_neals_funnel(10),
        make_neals_funnel(20),
        make_mixed_hierarchical_funnel(),
        make_hierarchical_funnel_100d_2parent(),
        make_rosenbrock(10, b=50.0),
        make_ill_cond_gaussian(100, kappa=1e4),
        make_posteriordb_target("eight_schools_centered"),
        make_posteriordb_target("eight_schools_noncentered"),
        make_posteriordb_target("blr"),
        make_linespots_beta_glmm(),
        make_bodyfat_gamma(),
    ]
