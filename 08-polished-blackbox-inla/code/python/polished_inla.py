"""Exact-Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization.

Purely black-box JAX implementation requiring only an unnormalized log-density
``log_prob(z)`` on R^d.

Pipeline:
1. Automatic (theta, x) partitioning via scale-invariant third-order
   curvature-coupling sensitivity (reverse-over-forward AD of probe quadratic
   forms v^T H(z) v).
2. Exact quadratic / Schur-complement fast path when H_xx(theta, x) is constant
   in x (1 Newton step, zero inner-Laplace error), and damped Newton-Laplace
   for general non-Gaussian likelihoods.
3. Marginal mode optimization of g(theta) = log p(theta, x*(theta)) + (d_x/2) log(2pi)
   - 0.5 log det H_xx(theta), followed by a frozen two-stage defensive
   Student-t mixture proposal q(theta) paired with a closed-form normalized
   defensive conditional proposal q(x | theta).
4. Exact joint importance polishing with unbiased log Z, Vehtari et al. (2024)
   PSIS Pareto k-hat diagnostic, split-half Stein control variates, and a
   k-hat-gated Independence Metropolis-Hastings (IMH) fallback when k-hat >= 0.7.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2, norm
from scipy.stats.qmc import Sobol

jax.config.update("jax_enable_x64", True)

_LOG_2PI = float(np.log(2.0 * np.pi))


# --------------------------------------------------------------------------- #
# Structured output containers
# --------------------------------------------------------------------------- #


@dataclass
class EvalCounts:
    """Honest accounting of all target evaluations (logp, grad, HVP)."""

    logp_evals: int = 0
    grad_evals: int = 0
    hvp_evals: int = 0

    @property
    def total_evals(self) -> int:
        return int(self.logp_evals + self.grad_evals + self.hvp_evals)

    def to_dict(self) -> dict[str, int]:
        return {
            "logp_evals": int(self.logp_evals),
            "grad_evals": int(self.grad_evals),
            "hvp_evals": int(self.hvp_evals),
            "total_evals": self.total_evals,
        }


@dataclass
class PartitionResult:
    """Result of automatic curvature-coupling (theta, x) partitioning."""

    theta_idx: np.ndarray
    x_idx: np.ndarray
    theta_probe: np.ndarray
    theta_sym: np.ndarray
    coupling_scores: np.ndarray
    is_quadratic_x: bool
    quad_rel_err: float
    z_ref: np.ndarray


@dataclass
class PolishedINLAResult:
    """Complete output of Exact-Polished or Unpolished Black-Box INLA."""

    method: str
    dim: int
    theta_idx: np.ndarray
    x_idx: np.ndarray
    theta_probe: np.ndarray
    theta_sym: np.ndarray
    is_quadratic_x: bool
    quad_rel_err: float
    jitter_count: int
    draws: np.ndarray
    log_weights: np.ndarray
    weights: np.ndarray
    psis_weights: np.ndarray
    mean: np.ndarray
    mean_stein: np.ndarray
    sd: np.ndarray
    q05: np.ndarray
    q95: np.ndarray
    log_z_hat: float
    log_z_se: float
    pareto_k: float
    ess: float
    ess_ratio: float
    imh_triggered: bool
    imh_accept_rate: float | None
    eval_counts: EvalCounts
    wall_s: float


# --------------------------------------------------------------------------- #
# PSIS Pareto k-hat (Vehtari et al. 2024, Zhang-Stephens empirical Bayes GPD)
# --------------------------------------------------------------------------- #


def _gpd_fit_zhang_stephens(x: np.ndarray) -> tuple[float, float]:
    """Fit Generalized Pareto Distribution (k, sigma) via Zhang & Stephens (2009)."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n < 5 or x[-1] <= 0.0:
        return 0.0, 1e-12

    m = 30 + int(np.floor(np.sqrt(n)))
    q25 = x[int(np.floor(0.25 * n + 0.5)) - 1]
    q25 = max(q25, 1e-12)
    b_max = 1.0 / max(x[-1], 1e-12)
    # Grid of theta values as in Vehtari et al. (2024) / BlackJAX / ArviZ
    j = np.arange(1, m + 1, dtype=np.float64)
    theta = b_max + (1.0 - np.sqrt(m / (j - 0.5))) / (3.0 * q25)

    # Profile log-likelihood l(theta)
    # 1 - theta * x must be > 0; clamp safely
    arg = np.maximum(1.0 - theta[:, None] * x[None, :], 1e-300)
    k_grid = np.mean(np.log(arg), axis=1)
    # Note: Zhang-Stephens parameterization has k = -mean(log(1 - theta * x))?
    # Let's check exact sign: for GPD with CDF 1 - (1 + k*x/sigma)^(-1/k),
    # theta = -k / sigma. When k > 0 (heavy tail), theta < 0, so 1 - theta*x > 1,
    # log(1 - theta*x) > 0, and k_hat = mean(log(1 - theta*x)) > 0.
    # Let's verify: loglik = -n * (log(-k_grid / theta) + k_grid + 1).
    # For theta < 0, -k_grid / theta = k_grid / (-theta) > 0.
    # For theta > 0, 1 - theta*x < 1, k_grid < 0, so -k_grid / theta > 0!
    ratio = np.where(np.abs(theta) > 1e-15, -k_grid / theta, np.mean(x))
    ratio = np.maximum(ratio, 1e-300)
    l_theta = n * (-np.log(ratio) - k_grid - 1.0)
    l_theta = l_theta - np.max(l_theta)
    w = np.exp(l_theta)
    w_sum = np.sum(w)
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        return 0.0, float(np.mean(x))
    w /= w_sum
    theta_hat = float(np.sum(w * theta))
    arg_hat = np.maximum(1.0 - theta_hat * x, 1e-300)
    k_hat = float(np.mean(np.log(arg_hat)))
    if abs(theta_hat) > 1e-15:
        sigma_hat = float(-k_hat / theta_hat)
    else:
        sigma_hat = float(np.mean(x))
    # Empirical Bayes prior shrinkage toward k = 0.5 (Vehtari et al. 2024 eq. 6)
    k_hat = float((n * k_hat + 10.0 * 0.5) / (n + 10.0))
    sigma_hat = max(sigma_hat, 1e-12)
    return k_hat, sigma_hat


def psis_smooth(log_w: np.ndarray) -> tuple[np.ndarray, float]:
    """Pareto-smoothed importance sampling (Vehtari et al. 2024).

    Returns (smoothed_normalized_weights, pareto_k).
    Handles negative, near-zero (exponential limit), and positive GPD shapes.
    Returns ``pareto_k = nan`` when the sample is too small or tail excesses are
    effectively tied so no informative GPD tail fit exists.
    """
    lw = np.asarray(log_w, dtype=np.float64).copy()
    n = len(lw)
    if n == 0:
        return np.array([], dtype=np.float64), float("nan")
    if np.any(np.isnan(lw)) or np.any(np.isposinf(lw)):
        return np.full(n, 1.0 / n), float("inf")

    finite = np.isfinite(lw)
    n_finite = int(np.sum(finite))
    if n_finite == 0:
        return np.full(n, 1.0 / n), float("inf")

    max_lw = float(np.max(lw[finite]))
    lw = lw - max_lw

    # Tail size M_tail = min(n_finite/5, 3*sqrt(n_finite))
    m_tail = int(min(np.floor(n_finite / 5.0), np.floor(3.0 * np.sqrt(n_finite))))
    if n_finite < 10 or m_tail < 5:
        w = np.exp(lw - logsumexp(lw))
        return w, float("nan")

    order = np.argsort(lw)
    cutoff_idx = n - m_tail - 1
    cutoff = lw[order[cutoff_idx]]
    if not np.isfinite(cutoff):
        w = np.exp(lw - logsumexp(lw))
        return w, float("nan")

    tail_idx = order[n - m_tail :]
    tail_excess = np.exp(lw[tail_idx]) - np.exp(cutoff)
    if np.max(tail_excess) <= 1e-14 or float(np.ptp(tail_excess)) <= 1e-14:
        w = np.exp(lw - logsumexp(lw))
        return w, float("nan")

    k_hat, sigma_hat = _gpd_fit_zhang_stephens(tail_excess)

    # Replace tail values with expected GPD order statistics for ALL finite k_hat
    # (negative, near-zero exponential limit, and positive shapes).
    lw_smooth = lw.copy()
    p = (np.arange(1, m_tail + 1, dtype=np.float64) - 0.5) / m_tail
    if abs(k_hat) < 1e-6:
        q_gpd = -sigma_hat * np.log1p(-p)
    else:
        q_gpd = (sigma_hat / k_hat) * ((1.0 - p) ** (-k_hat) - 1.0)
    smoothed_tail = np.log(np.maximum(np.exp(cutoff) + q_gpd, 1e-300))
    # Truncate at max observed log-weight (Vehtari et al. 2024)
    smoothed_tail = np.minimum(smoothed_tail, 0.0)
    lw_smooth[tail_idx] = smoothed_tail

    lw_smooth = lw_smooth - logsumexp(lw_smooth)
    return np.exp(lw_smooth), float(k_hat)


# --------------------------------------------------------------------------- #
# Normalized Multivariate Normal & Student-t helpers
# --------------------------------------------------------------------------- #


def _cholesky_spd(mat: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Return lower Cholesky factor of symmetric matrix with eigenvalue floor."""
    a = 0.5 * (mat + mat.T)
    evals, evecs = np.linalg.eigh(a)
    if np.min(evals) < floor:
        evals = np.maximum(evals, floor)
        a = (evecs * evals[None, :]) @ evecs.T
        a = 0.5 * (a + a.T)
    return np.linalg.cholesky(a)


def _mvt_logpdf(
    x: np.ndarray,
    loc: np.ndarray,
    chol_cov: np.ndarray,
    df: float,
) -> np.ndarray:
    """Exact normalized log-pdf of multivariate Student-t(loc, chol_cov @ chol_cov^T, df)."""
    x = np.atleast_2d(x)
    d = loc.shape[0]
    diff = x - loc[None, :]
    # Solve L y = diff^T -> y = L^{-1} diff^T
    y = np.linalg.solve(chol_cov, diff.T)
    maha2 = np.sum(y * y, axis=0)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol_cov))))
    c = (
        float(gammaln(0.5 * (df + d)) - gammaln(0.5 * df))
        - 0.5 * d * np.log(df * np.pi)
        - 0.5 * logdet
    )
    return c - 0.5 * (df + d) * np.log1p(maha2 / df)


def _mvn_logpdf_prec(
    x: np.ndarray,
    loc: np.ndarray,
    chol_prec: np.ndarray,
) -> np.ndarray:
    """Exact normalized log-pdf of N(loc, (chol_prec @ chol_prec^T)^{-1})."""
    x = np.atleast_2d(x)
    d = loc.shape[0]
    diff = x - loc[None, :]
    # H = L_p L_p^T -> diff^T H diff = ||L_p^T diff||^2
    z = diff @ chol_prec
    quad = np.sum(z * z, axis=1)
    logdet_prec = 2.0 * float(np.sum(np.log(np.diag(chol_prec))))
    return -0.5 * d * _LOG_2PI + 0.5 * logdet_prec - 0.5 * quad


def _mvt_logpdf_prec(
    x: np.ndarray,
    loc: np.ndarray,
    chol_prec: np.ndarray,
    scale: float,
    df: float,
) -> np.ndarray:
    """Exact normalized log-pdf of t_df(loc, scale^2 * (chol_prec @ chol_prec^T)^{-1})."""
    x = np.atleast_2d(x)
    d = loc.shape[0]
    diff = x - loc[None, :]
    z = (diff @ chol_prec) / scale
    maha2 = np.sum(z * z, axis=1)
    logdet_cov = 2.0 * d * np.log(scale) - 2.0 * float(np.sum(np.log(np.diag(chol_prec))))
    c = (
        float(gammaln(0.5 * (df + d)) - gammaln(0.5 * df))
        - 0.5 * d * np.log(df * np.pi)
        - 0.5 * logdet_cov
    )
    return c - 0.5 * (df + d) * np.log1p(maha2 / df)


def _sample_mvt_qmc(
    n: int,
    loc: np.ndarray,
    chol_cov: np.ndarray,
    df: float,
    rng: np.random.Generator,
    use_qmc: bool = True,
) -> np.ndarray:
    """Draw n samples from multivariate Student-t using scrambled Sobol QMC or PRNG."""
    d = loc.shape[0]
    if use_qmc and d <= 32:
        seed = int(rng.integers(0, 2**31 - 1))
        sobol = Sobol(d=d + 1, scramble=True, seed=seed)
        m_pow2 = int(np.ceil(np.log2(max(n, 2))))
        u = sobol.random_base2(m_pow2)[:n]
        u = np.clip(u, 1e-12, 1.0 - 1e-12)
        g = norm.ppf(u[:, :d])
        c2 = chi2.ppf(u[:, d], df=df)
    else:
        g = rng.standard_normal((n, d))
        c2 = rng.chisquare(df=df, size=n)
    scale = np.sqrt(df / c2)[:, None]
    return loc[None, :] + (g @ chol_cov.T) * scale


class DefensiveTMixture:
    """Exact normalized mixture of multivariate Student-t distributions on R^{d_theta}."""

    def __init__(
        self,
        weights: list[float],
        locs: list[np.ndarray],
        chol_covs: list[np.ndarray],
        dfs: list[float],
    ) -> None:
        w = np.asarray(weights, dtype=np.float64)
        self.weights = w / np.sum(w)
        self.log_weights = np.log(self.weights)
        self.locs = [np.asarray(m, dtype=np.float64) for m in locs]
        self.chol_covs = [np.asarray(L, dtype=np.float64) for L in chol_covs]
        self.dfs = [float(v) for v in dfs]
        self.dim = self.locs[0].shape[0]

    def sample(self, n: int, rng: np.random.Generator, use_qmc: bool = True) -> np.ndarray:
        counts = rng.multinomial(n, self.weights)
        parts = []
        for k, nk in enumerate(counts):
            if nk > 0:
                parts.append(
                    _sample_mvt_qmc(
                        int(nk), self.locs[k], self.chol_covs[k], self.dfs[k], rng, use_qmc=use_qmc
                    )
                )
        out = np.vstack(parts)
        rng.shuffle(out, axis=0)
        return out

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        comp = np.stack(
            [
                self.log_weights[k] + _mvt_logpdf(x, self.locs[k], self.chol_covs[k], self.dfs[k])
                for k in range(len(self.weights))
            ],
            axis=0,
        )
        return logsumexp(comp, axis=0)


# --------------------------------------------------------------------------- #
# Step 1: Automatic Curvature-Coupling (theta, x) Partitioning
# --------------------------------------------------------------------------- #


def _find_reference_point(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    counts: EvalCounts,
    init: np.ndarray | None = None,
    maxiter: int = 35,
) -> np.ndarray:
    """Find a well-conditioned interior reference point via L-BFGS-B."""
    vg_fn = jax.jit(jax.value_and_grad(log_prob))
    z0 = np.zeros(dim, dtype=np.float64) if init is None else np.asarray(init, dtype=np.float64)

    def obj(z: np.ndarray) -> tuple[float, np.ndarray]:
        val, g = vg_fn(jnp.asarray(z, dtype=jnp.float64))
        counts.grad_evals += 1
        v_f = float(val)
        g_np = np.asarray(g, dtype=np.float64)
        if not np.isfinite(v_f) or not np.all(np.isfinite(g_np)):
            return 1e30, np.zeros(dim, dtype=np.float64)
        return -v_f, -g_np

    res = minimize(
        obj,
        z0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-7, "gtol": 1e-4},
    )
    cand = np.asarray(res.x, dtype=np.float64)
    if not np.all(np.isfinite(cand)):
        return z0
    return cand


def _spectral_gap_select(scores: np.ndarray, dim: int, max_theta_dim: int) -> np.ndarray:
    """Select high-coupling coordinates via largest log-spectral gap up to max_theta_dim."""
    max_score = float(np.max(scores))
    if max_score < 1e-6:
        return np.array([], dtype=np.int64)
    order = np.argsort(scores)[::-1]
    sorted_s = scores[order]
    k_cap = min(max_theta_dim, dim - 1)
    n_active = int(np.sum(sorted_s > 1e-4 * max_score))
    if n_active <= k_cap:
        k_sel = max(1, n_active)
    else:
        eps = 1e-12
        log_s = np.log(sorted_s[: k_cap + 1] + eps)
        gaps = log_s[:-1] - log_s[1:]
        best_k = int(np.argmax(gaps)) + 1
        if gaps[best_k - 1] >= np.log(1.5):
            k_sel = best_k
        else:
            k_sel = k_cap
    return np.sort(order[:k_sel]).astype(np.int64)


def discover_partition(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    rng: np.random.Generator,
    counts: EvalCounts,
    max_theta_dim: int = 8,
    n_probes: int = 8,
    init: np.ndarray | None = None,
) -> PartitionResult:
    """Heuristically partition z into hyperparameters theta and latent block x.

    Combines two third-order curvature-coupling heuristics via the union of
    their log-spectral-gap selections:
    1. Global quadratic-form curvature coupling via Rademacher probes:
           c_probe(i) = sqrt(mean_r ( s_i * d/dz_i [ (S v_r)^T H(z) (S v_r) ] )^2),
       capturing coordinates that modulate global joint curvature (e.g. shared
       means, dispersion parameters, and large-group variance scales).
    2. Per-coordinate symmetric diagonal-Hessian & self-curvature sensitivity:
           M_{j,i} = |s_i * (d H_{jj}(z_ref) / dz_i) / H_{jj}(z_ref)|,
           c_sym(i) = sqrt(sum_{j!=i} M_{j,i}^2 + sum_{j!=i} M_{i,j}^2 + M_{i,i}^2),
       preventing small-group variance hyperparameters (whose cross-coupling is
       diluted across many unaffected coordinates in global probes) from being
       left inside the latent block x.
    """
    z_ref = _find_reference_point(log_prob, dim, counts, init=init, maxiter=35)
    z_j = jnp.asarray(z_ref, dtype=jnp.float64)

    grad_fn = jax.grad(log_prob)
    hess_fn = jax.jit(jax.hessian(log_prob))
    H0 = -np.asarray(hess_fn(z_j), dtype=jnp.float64)
    counts.hvp_evals += dim

    H0 = 0.5 * (H0 + H0.T)
    diag_h = np.maximum(np.diag(H0), 1e-4)
    scales = 1.0 / np.sqrt(diag_h)
    scales = np.clip(scales, 1e-3, 1e2)
    s_j = jnp.asarray(scales, dtype=jnp.float64)

    # 1. Global Rademacher probe quadratic-form coupling at nudged interior point
    nudge = rng.standard_normal(dim) * 0.15 * scales
    z_probe = jnp.asarray(z_ref + nudge, dtype=jnp.float64)
    probes = rng.choice(np.array([-1.0, 1.0]), size=(n_probes, dim))
    probes_j = jnp.asarray(probes, dtype=jnp.float64)

    def _probe_grad_single(v: jax.Array) -> jax.Array:
        sv = s_j * v

        def _quad_form(z: jax.Array) -> jax.Array:
            _, hv = jax.jvp(grad_fn, (z,), (sv,))
            return -jnp.dot(sv, hv)

        return jax.grad(_quad_form)(z_probe)

    probe_grads = np.asarray(jax.jit(jax.vmap(_probe_grad_single))(probes_j), dtype=np.float64)
    counts.hvp_evals += 2 * n_probes

    scaled_pg = probe_grads * scales[None, :]
    s_probe = np.sqrt(np.mean(scaled_pg**2, axis=0))
    s_probe = np.where(np.isfinite(s_probe), s_probe, 0.0)

    # 2. Exact per-coordinate symmetric diagonal-Hessian & self-curvature sensitivity at z_ref
    eye = jnp.eye(dim, dtype=jnp.float64)

    def _diag_row_j(e_j: jax.Array) -> jax.Array:
        def _h_jj(z: jax.Array) -> jax.Array:
            _, hv = jax.jvp(grad_fn, (z,), (e_j,))
            return -jnp.dot(e_j, hv)

        return jax.grad(_h_jj)(z_j)

    dH_diag = np.asarray(jax.jit(jax.vmap(_diag_row_j))(eye), dtype=np.float64)
    counts.hvp_evals += 2 * dim

    M = np.abs(dH_diag * scales[None, :] / diag_h[:, None])
    M = np.where(np.isfinite(M), M, 0.0)
    self_curv = np.diag(M).copy()
    M_off = M.copy()
    np.fill_diagonal(M_off, 0.0)
    s_sym = np.sqrt(np.sum(M_off**2, axis=0) + np.sum(M_off**2, axis=1) + self_curv**2)
    s_sym = np.where(np.isfinite(s_sym), s_sym, 0.0)

    # Combined median-normalized score for reporting and cap tie-breaking
    med_p = float(np.median(s_probe))
    med_s = float(np.median(s_sym))
    norm_p = s_probe / med_p if med_p > 1e-12 else s_probe / max(float(np.max(s_probe)), 1e-12)
    norm_s = s_sym / med_s if med_s > 1e-12 else s_sym / max(float(np.max(s_sym)), 1e-12)
    scores = np.maximum(norm_p, norm_s)

    if dim <= 2 or (float(np.max(s_probe)) < 1e-6 and float(np.max(s_sym)) < 1e-6):
        theta_idx = np.arange(dim, dtype=np.int64)
        x_idx = np.array([], dtype=np.int64)
        return PartitionResult(
            theta_idx=theta_idx,
            x_idx=x_idx,
            theta_probe=np.array([], dtype=np.int64),
            theta_sym=np.array([], dtype=np.int64),
            coupling_scores=scores,
            is_quadratic_x=False,
            quad_rel_err=0.0,
            z_ref=z_ref,
        )

    th_probe = _spectral_gap_select(s_probe, dim, max_theta_dim)
    th_sym = _spectral_gap_select(s_sym, dim, max_theta_dim)
    theta_idx = np.union1d(th_probe, th_sym).astype(np.int64)
    k_cap = min(max_theta_dim, dim - 1)
    if len(theta_idx) > k_cap:
        keep = np.argsort(scores[theta_idx])[::-1][:k_cap]
        theta_idx = np.sort(theta_idx[keep]).astype(np.int64)
    elif len(theta_idx) == 0:
        theta_idx = np.array([int(np.argmax(scores))], dtype=np.int64)

    mask = np.ones(dim, dtype=bool)
    mask[theta_idx] = False
    x_idx = np.nonzero(mask)[0].astype(np.int64)

    # Test whether p(x | theta, y) is exact quadratic in x (constant H_xx in x)
    is_quad, quad_err = _test_quadratic_conditional(
        log_prob, z_ref, theta_idx, x_idx, scales, rng, counts
    )

    return PartitionResult(
        theta_idx=theta_idx,
        x_idx=x_idx,
        theta_probe=th_probe,
        theta_sym=th_sym,
        coupling_scores=scores,
        is_quadratic_x=is_quad,
        quad_rel_err=quad_err,
        z_ref=z_ref,
    )


def _test_quadratic_conditional(
    log_prob: Callable[[jax.Array], jax.Array],
    z_ref: np.ndarray,
    theta_idx: np.ndarray,
    x_idx: np.ndarray,
    scales: np.ndarray,
    rng: np.random.Generator,
    counts: EvalCounts,
    tol: float = 1e-6,
) -> tuple[bool, float]:
    """Randomized curvature-constancy test for H_xx(theta, x) independent of x."""
    if len(x_idx) == 0:
        return False, float("inf")

    t_idx = jnp.asarray(theta_idx, dtype=jnp.int64)
    l_idx = jnp.asarray(x_idx, dtype=jnp.int64)
    dim = len(z_ref)

    def _assemble(th: jax.Array, x: jax.Array) -> jax.Array:
        z = jnp.zeros(dim, dtype=jnp.float64)
        z = z.at[t_idx].set(th)
        z = z.at[l_idx].set(x)
        return z

    def _hvp_x(th: jax.Array, x: jax.Array, v: jax.Array) -> jax.Array:
        def _grad_x(xx: jax.Array) -> jax.Array:
            return jax.grad(lambda u: log_prob(_assemble(th, u)))(xx)

        _, hv = jax.jvp(_grad_x, (x,), (v,))
        return -hv

    hvp_jit = jax.jit(_hvp_x)

    th0 = jnp.asarray(z_ref[theta_idx], dtype=jnp.float64)
    x0 = jnp.asarray(z_ref[x_idx], dtype=jnp.float64)
    sx = scales[x_idx]

    # Check 3 hyperparameter points (th0, th0 + 0.5, and 0) at perturbed x positions
    # so funnel-neck prior dominance cannot mask non-Gaussian likelihood curvature.
    max_rel = 0.0
    th_list = [th0, th0 + jnp.full_like(th0, 0.5), jnp.zeros_like(th0)]
    step_x = np.maximum(0.5 * sx, 0.3)
    for th_cur in th_list:
        dx = jnp.asarray(rng.standard_normal(len(x_idx)) * step_x, dtype=jnp.float64)
        v = jnp.asarray(rng.standard_normal(len(x_idx)), dtype=jnp.float64)
        hv0 = np.asarray(hvp_jit(th_cur, x0, v), dtype=np.float64)
        hv1 = np.asarray(hvp_jit(th_cur, x0 + dx, v), dtype=np.float64)
        counts.hvp_evals += 2
        if not (np.all(np.isfinite(hv0)) and np.all(np.isfinite(hv1))):
            return False, float("inf")
        denom = max(float(np.linalg.norm(hv0)), 1e-12)
        rel = float(np.linalg.norm(hv1 - hv0) / denom)
        max_rel = max(max_rel, rel)

    return bool(max_rel < tol), float(max_rel)


# --------------------------------------------------------------------------- #
# Step 2: Inner Conditional Newton-Laplace & Exact Schur-Complement Engine
# --------------------------------------------------------------------------- #


class _ConditionalLaplaceEngine:
    """JIT-compiled inner conditional mode & Hessian engine for fixed (theta_idx, x_idx).

    - Quadratic conditionals: exact 1-step Schur-complement / Newton marginalization.
    - Non-Gaussian conditionals:
      * ``eval_single`` (marginal mode optimization): exact damped Newton with
        backtracking line search (immune to extreme initial funnel necks).
      * ``eval_batch`` (pilot & execution draws): chunked BFGS mode search
        warm-started from the marginal-mode inverse Hessian ``B0 = H_xx(th_hat, x_hat)^{-1}``
        (zero Hessians during inner iterations), followed by a single exact
        ``H_xx(th, x_b)`` evaluation and a free 1-step Newton polish.
    """

    def __init__(
        self,
        log_prob: Callable[[jax.Array], jax.Array],
        dim: int,
        theta_idx: np.ndarray,
        x_idx: np.ndarray,
        is_quadratic_x: bool,
        max_newton_steps: int = 12,
        max_bfgs_steps: int = 35,
        newton_tol: float = 1e-7,
        chunk_size: int | None = None,
    ) -> None:
        self.log_prob = log_prob
        self.dim = int(dim)
        self.theta_idx = np.asarray(theta_idx, dtype=np.int64)
        self.x_idx = np.asarray(x_idx, dtype=np.int64)
        self.d_theta = len(self.theta_idx)
        self.d_x = len(self.x_idx)
        self.is_quadratic_x = bool(is_quadratic_x)
        self.max_newton_steps = int(max_newton_steps)
        self.max_bfgs_steps = int(max_bfgs_steps)
        self.newton_tol = float(newton_tol)
        self.chunk_size = int(chunk_size if chunk_size is not None else (64 if self.is_quadratic_x else 32))

        t_idx = jnp.asarray(self.theta_idx, dtype=jnp.int64)
        l_idx = jnp.asarray(self.x_idx, dtype=jnp.int64)
        d = self.dim
        dx = self.d_x
        eye = jnp.eye(dx, dtype=jnp.float64)

        def assemble(th: jax.Array, x: jax.Array) -> jax.Array:
            z = jnp.zeros(d, dtype=jnp.float64)
            z = z.at[t_idx].set(th)
            z = z.at[l_idx].set(x)
            return z

        self._assemble = assemble

        def logp_x(th: jax.Array, x: jax.Array) -> jax.Array:
            return log_prob(assemble(th, x))

        vg_x = jax.value_and_grad(logp_x, argnums=1)
        hess_x = jax.hessian(logp_x, argnums=1)

        def _safe_cholesky(H: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Try unregularized SPD Cholesky first; fall back to jitter ladder and flag intervention."""
            H = 0.5 * (H + H.T)
            L_raw = jnp.linalg.cholesky(H)
            ok_raw = jnp.all(jnp.isfinite(L_raw))

            def _fallback_ladder(_):
                L0 = jnp.linalg.cholesky(H + 1e-10 * eye)
                ok0 = jnp.all(jnp.isfinite(L0))

                def _fallback1(__):
                    L1 = jnp.linalg.cholesky(H + 1e-5 * eye)
                    ok1 = jnp.all(jnp.isfinite(L1))

                    def _eigh_fix(___):
                        evals, evecs = jnp.linalg.eigh(H)
                        evals = jnp.maximum(evals, 1e-4)
                        H_spd = (evecs * evals[None, :]) @ evecs.T
                        return jnp.linalg.cholesky(0.5 * (H_spd + H_spd.T) + 1e-8 * eye)

                    return jax.lax.cond(ok1, lambda ___: L1, _eigh_fix, None)

                return jax.lax.cond(ok0, lambda __: L0, _fallback1, None)

            L_out = jax.lax.cond(ok_raw, lambda _: L_raw, _fallback_ladder, None)
            jitter_flag = jnp.where(ok_raw, jnp.int32(0), jnp.int32(1))
            return L_out, jitter_flag

        def _solve_one_quad(th: jax.Array, x0: jax.Array, _B0: jax.Array):
            """Exact 1-step Schur-complement / Newton marginalization for quadratic x."""
            lp0, g0 = vg_x(th, x0)
            H = -hess_x(th, x0)
            L, jit_flag = _safe_cholesky(H)
            step = jax.scipy.linalg.cho_solve((L, True), g0)
            x_star = x0 + step
            lp_star = lp0 + 0.5 * jnp.dot(g0, step)
            logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
            g_val = lp_star + 0.5 * dx * _LOG_2PI - 0.5 * logdet
            return x_star, L, lp_star, g_val, jnp.int32(1), jnp.int32(1), jnp.int32(0), jit_flag

        def _solve_one_newton(th: jax.Array, x0: jax.Array, _B0: jax.Array):
            """Exact damped Newton with backtracking line search for single-point mode finding."""
            lp0, g0 = vg_x(th, x0)

            def cond_fn(carry):
                x, lp, g, it, n_ls, n_jit, done = carry
                return (~done) & (it < self.max_newton_steps)

            def body_fn(carry):
                x, lp, g, it, n_ls, n_jit, done = carry
                H = -hess_x(th, x)
                L, jf = _safe_cholesky(H)
                step = jax.scipy.linalg.cho_solve((L, True), g)
                snorm = jnp.linalg.norm(step)
                step = jnp.where(snorm > 20.0, step * (20.0 / jnp.maximum(snorm, 1e-12)), step)

                def ls_cond(ls_carry):
                    alpha, lp_new, k_ls, accepted = ls_carry
                    return (~accepted) & (k_ls < 6)

                def ls_body(ls_carry):
                    alpha, lp_new, k_ls, accepted = ls_carry
                    x_try = x + alpha * step
                    lp_try = logp_x(th, x_try)
                    ok = jnp.isfinite(lp_try) & (lp_try >= lp - 1e-10)
                    return (
                        jnp.where(ok, alpha, 0.5 * alpha),
                        jnp.where(ok, lp_try, lp_new),
                        k_ls + 1,
                        ok,
                    )

                alpha_fin, lp_fin, k_ls, accepted = jax.lax.while_loop(
                    ls_cond, ls_body, (jnp.float64(1.0), lp, jnp.int32(0), jnp.bool_(False))
                )
                x_next = jnp.where(accepted, x + alpha_fin * step, x)
                lp_next, g_next = vg_x(th, x_next)
                gnorm = jnp.linalg.norm(g_next)
                converged = (~accepted) | (gnorm < self.newton_tol) | (jnp.linalg.norm(alpha_fin * step) < self.newton_tol)
                return (x_next, lp_next, g_next, it + 1, n_ls + k_ls, n_jit + jf, converged)

            x_star, lp_star, g_star, n_it, n_ls, n_jit, _ = jax.lax.while_loop(
                cond_fn, body_fn, (x0, lp0, g0, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.bool_(False))
            )
            H_star = -hess_x(th, x_star)
            L_star, jf_star = _safe_cholesky(H_star)
            logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(L_star)))
            g_val = lp_star + 0.5 * dx * _LOG_2PI - 0.5 * logdet
            return x_star, L_star, lp_star, g_val, n_it + jnp.int32(1), n_it + jnp.int32(1), n_ls, n_jit + jf_star

        def _solve_one_bfgs(th: jax.Array, x0: jax.Array, B0: jax.Array):
            """BFGS mode search (warm-started with B0 = H_hat^{-1}) + 1 exact Hessian + 1 free polish."""
            lp0, g0 = vg_x(th, x0)

            def cond_fn(carry):
                x, lp, g, B, it, n_vg, n_ls, done = carry
                return (~done) & (it < self.max_bfgs_steps)

            def body_fn(carry):
                x, lp, g, B, it, n_vg, n_ls, done = carry
                p = B @ g
                gp = jnp.dot(g, p)
                p = jnp.where(gp > 0.0, p, B0 @ g)
                gp = jnp.dot(g, p)
                p = jnp.where(gp > 0.0, p, g)
                pnorm = jnp.linalg.norm(p)
                p = jnp.where(pnorm > 15.0, p * (15.0 / jnp.maximum(pnorm, 1e-12)), p)

                def ls_cond(ls_c):
                    alpha, lp_new, k_ls, acc = ls_c
                    return (~acc) & (k_ls < 8)

                def ls_body(ls_c):
                    alpha, lp_new, k_ls, acc = ls_c
                    lp_try = logp_x(th, x + alpha * p)
                    ok = jnp.isfinite(lp_try) & (lp_try >= lp - 1e-10)
                    return (
                        jnp.where(ok, alpha, 0.5 * alpha),
                        jnp.where(ok, lp_try, lp_new),
                        k_ls + 1,
                        ok,
                    )

                alpha_fin, _, k_ls, acc = jax.lax.while_loop(
                    ls_cond, ls_body, (jnp.float64(1.0), lp, jnp.int32(0), jnp.bool_(False))
                )
                s = jnp.where(acc, alpha_fin * p, jnp.zeros_like(x))
                x_next = x + s
                lp_next, g_next = vg_x(th, x_next)

                y = g - g_next
                sy = jnp.dot(s, y)
                rho = jnp.where(sy > 1e-12, 1.0 / jnp.maximum(sy, 1e-12), 0.0)
                By = B @ y
                yBy = jnp.dot(y, By)
                B_upd = (
                    B
                    + (sy + yBy) * (rho * rho) * jnp.outer(s, s)
                    - rho * (jnp.outer(By, s) + jnp.outer(s, By))
                )
                B_next = jnp.where((sy > 1e-12) & acc, 0.5 * (B_upd + B_upd.T), B)

                gnorm = jnp.linalg.norm(g_next)
                snorm = jnp.linalg.norm(s)
                conv = (~acc) | (gnorm < self.newton_tol) | (snorm < self.newton_tol)
                return (x_next, lp_next, g_next, B_next, it + 1, n_vg + 1, n_ls + k_ls, conv)

            x_b, lp_b, g_b, _, _, n_vg, n_ls, _ = jax.lax.while_loop(
                cond_fn,
                body_fn,
                (x0, lp0, g0, B0, jnp.int32(0), jnp.int32(1), jnp.int32(0), jnp.bool_(False)),
            )

            # Single exact Hessian at x_b + free 1-step Newton mode-polish using L_star
            H_star = -hess_x(th, x_b)
            L_star, jf_star = _safe_cholesky(H_star)
            step = jax.scipy.linalg.cho_solve((L_star, True), g_b)
            snorm = jnp.linalg.norm(step)
            step = jnp.where(snorm > 5.0, step * (5.0 / jnp.maximum(snorm, 1e-12)), step)
            x_p = x_b + step
            lp_p = logp_x(th, x_p)
            use_p = jnp.isfinite(lp_p) & (lp_p > lp_b)
            x_star = jnp.where(use_p, x_p, x_b)
            lp_star = jnp.where(use_p, lp_p, lp_b)

            logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(L_star)))
            g_val = lp_star + 0.5 * dx * _LOG_2PI - 0.5 * logdet
            return x_star, L_star, lp_star, g_val, jnp.int32(1), n_vg, n_ls + jnp.int32(1), jf_star

        self._solve_one = jax.jit(_solve_one_quad if self.is_quadratic_x else _solve_one_newton)
        self._solve_chunk = jax.jit(
            jax.vmap(_solve_one_quad if self.is_quadratic_x else _solve_one_bfgs, in_axes=(0, None, None))
        )
        self._batch_logp = jax.jit(jax.vmap(log_prob))
        self._batch_vg = jax.jit(jax.vmap(jax.value_and_grad(log_prob)))
        self._B0 = np.eye(dx, dtype=np.float64)
        self.jitter_count = 0

    def set_warm_inv_hess_from_chol(self, L_prec: np.ndarray) -> None:
        """Set BFGS initial inverse Hessian B0 = (L L^T)^{-1} = L^{-T} L^{-1} at zero AD cost."""
        inv_L = np.linalg.solve(L_prec, np.eye(self.d_x, dtype=np.float64))
        B0 = inv_L.T @ inv_L
        self._B0 = 0.5 * (B0 + B0.T)

    def eval_single(
        self, theta: np.ndarray, x_warm: np.ndarray, counts: EvalCounts
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Evaluate conditional mode x*(theta), Cholesky L_xx(theta), log p(theta, x*), g(theta)."""
        th_j = jnp.asarray(theta, dtype=jnp.float64)
        xw_j = jnp.asarray(x_warm, dtype=jnp.float64)
        B0_j = jnp.asarray(self._B0, dtype=jnp.float64)
        x_star, L, lp_star, g_val, n_hess, n_vg, n_ls, n_jit = self._solve_one(th_j, xw_j, B0_j)
        counts.grad_evals += int(n_vg)
        counts.hvp_evals += int(n_hess) * self.d_x
        counts.logp_evals += int(n_ls)
        self.jitter_count += int(n_jit)
        return (
            np.asarray(x_star, dtype=np.float64),
            np.asarray(L, dtype=np.float64),
            float(lp_star),
            float(g_val),
        )

    def eval_batch(
        self, thetas: np.ndarray, x_warm: np.ndarray, counts: EvalCounts
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Chunked vectorized conditional Laplace evaluation over a batch of theta values."""
        m = len(thetas)
        xw_j = jnp.asarray(x_warm, dtype=jnp.float64)
        B0_j = jnp.asarray(self._B0, dtype=jnp.float64)
        xs_list, L_list, lp_list, g_list = [], [], [], []
        tot_h, tot_vg, tot_ls, tot_jit = 0, 0, 0, 0
        cs = self.chunk_size
        for start in range(0, m, cs):
            chunk = jnp.asarray(thetas[start : start + cs], dtype=jnp.float64)
            x_s, Ls, lp_s, g_s, nh, nvg, nls, njit = self._solve_chunk(chunk, xw_j, B0_j)
            xs_list.append(np.asarray(x_s, dtype=np.float64))
            L_list.append(np.asarray(Ls, dtype=np.float64))
            lp_list.append(np.asarray(lp_s, dtype=np.float64))
            g_list.append(np.asarray(g_s, dtype=np.float64))
            tot_h += int(jnp.sum(nh))
            tot_vg += int(jnp.sum(nvg))
            tot_ls += int(jnp.sum(nls))
            tot_jit += int(jnp.sum(njit))
        counts.grad_evals += tot_vg
        counts.hvp_evals += tot_h * self.d_x
        counts.logp_evals += tot_ls
        self.jitter_count += tot_jit
        return (
            np.vstack(xs_list),
            np.concatenate(L_list, axis=0),
            np.concatenate(lp_list, axis=0),
            np.concatenate(g_list, axis=0),
        )

    def assemble_batch(self, thetas: np.ndarray, xs: np.ndarray) -> np.ndarray:
        out = np.empty((len(thetas), self.dim), dtype=np.float64)
        out[:, self.theta_idx] = thetas
        out[:, self.x_idx] = xs
        return out

    def batch_logp(self, zs: np.ndarray, counts: EvalCounts) -> np.ndarray:
        vals = np.asarray(self._batch_logp(jnp.asarray(zs, dtype=jnp.float64)), dtype=np.float64)
        counts.logp_evals += len(zs)
        return vals

    def batch_value_and_grad(self, zs: np.ndarray, counts: EvalCounts) -> tuple[np.ndarray, np.ndarray]:
        vals, grads = self._batch_vg(jnp.asarray(zs, dtype=jnp.float64))
        counts.grad_evals += len(zs)
        return np.asarray(vals, dtype=np.float64), np.asarray(grads, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Step 3: Marginal Mode Optimization & Defensive Proposal Construction
# --------------------------------------------------------------------------- #


def _optimize_marginal_g(
    engine: _ConditionalLaplaceEngine,
    theta0: np.ndarray,
    x_warm: np.ndarray,
    counts: EvalCounts,
    maxiter: int = 35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Find marginal mode theta_hat = argmax g(theta) and local Hessian H_g."""
    d_th = len(theta0)
    best = {"theta": theta0.copy(), "x": x_warm.copy(), "g": -np.inf}

    def _neg_g(th: np.ndarray) -> float:
        xs, _, _, gv = engine.eval_single(th, best["x"], counts)
        if not np.isfinite(gv):
            return 1e30
        if gv > best["g"]:
            best["g"] = gv
            best["theta"] = th.copy()
            best["x"] = xs.copy()
        return -gv

    res = minimize(
        _neg_g,
        theta0,
        method="BFGS",
        options={"maxiter": maxiter, "gtol": 1e-4, "eps": 1e-4},
    )
    th_hat = best["theta"] if np.isfinite(best["g"]) else np.asarray(res.x, dtype=np.float64)
    x_hat, L_hat, _, g_hat = engine.eval_single(th_hat, best["x"], counts)
    if not engine.is_quadratic_x:
        engine.set_warm_inv_hess_from_chol(L_hat)

    # Central-difference Hessian of -g(theta) at th_hat (d_theta is small!)
    eps = 1e-3
    # Batch all perturbations in 1 vmap call for speed!
    pts = []
    # Diagonal: th +/- eps e_i
    for i in range(d_th):
        ei = np.zeros(d_th, dtype=np.float64)
        ei[i] = eps
        pts.append(th_hat + ei)
        pts.append(th_hat - ei)
    # Off-diagonal: th + eps e_i + eps e_j, th + eps e_i - eps e_j, th - eps e_i + eps e_j, th - eps e_i - eps e_j
    pairs = [(i, j) for i in range(d_th) for j in range(i + 1, d_th)]
    for i, j in pairs:
        ei = np.zeros(d_th, dtype=np.float64)
        ej = np.zeros(d_th, dtype=np.float64)
        ei[i] = eps
        ej[j] = eps
        pts.append(th_hat + ei + ej)
        pts.append(th_hat + ei - ej)
        pts.append(th_hat - ei + ej)
        pts.append(th_hat - ei - ej)

    pts_arr = np.asarray(pts, dtype=np.float64)
    _, _, _, g_pts = engine.eval_batch(pts_arr, x_hat, counts)

    H_g = np.zeros((d_th, d_th), dtype=np.float64)
    for i in range(d_th):
        gp = g_pts[2 * i]
        gm = g_pts[2 * i + 1]
        H_g[i, i] = -(gp - 2.0 * g_hat + gm) / (eps * eps)

    idx = 2 * d_th
    for i, j in pairs:
        gpp, gpm, gmp, gmm = g_pts[idx : idx + 4]
        idx += 4
        val = -(gpp - gpm - gmp + gmm) / (4.0 * eps * eps)
        H_g[i, j] = val
        H_g[j, i] = val

    H_g = 0.5 * (H_g + H_g.T)
    evals, evecs = np.linalg.eigh(H_g)
    evals = np.maximum(evals, 1e-3)
    cov_g = (evecs / evals[None, :]) @ evecs.T
    cov_g = 0.5 * (cov_g + cov_g.T)
    return th_hat, x_hat, cov_g, float(g_hat)


def _build_frozen_theta_proposal(
    engine: _ConditionalLaplaceEngine,
    th_hat: np.ndarray,
    x_hat: np.ndarray,
    cov_g: np.ndarray,
    rng: np.random.Generator,
    counts: EvalCounts,
    n_pilot: int = 128,
) -> tuple[DefensiveTMixture, np.ndarray, np.ndarray]:
    """Two-stage adaptive defensive Student-t mixture q(theta), frozen before polishing."""
    L0 = _cholesky_spd(cov_g, floor=1e-6)
    # Stage 1 pilot: moderately inflated Student-t(df=5) around marginal mode
    pilot_q = DefensiveTMixture(
        weights=[1.0],
        locs=[th_hat],
        chol_covs=[1.25 * L0],
        dfs=[5.0],
    )
    th_pilot = pilot_q.sample(n_pilot, rng, use_qmc=True)
    x_pilot, _, _, g_pilot = engine.eval_batch(th_pilot, x_hat, counts)
    logq_pilot = pilot_q.logpdf(th_pilot)
    lw_pilot = g_pilot - logq_pilot
    finite = np.isfinite(lw_pilot)
    if np.sum(finite) >= max(8, len(th_hat) + 2):
        lw_f = lw_pilot[finite]
        th_f = th_pilot[finite]
        w_f = np.exp(lw_f - logsumexp(lw_f))
        mu1 = np.sum(w_f[:, None] * th_f, axis=0)
        diff = th_f - mu1[None, :]
        cov1 = (diff.T * w_f[None, :]) @ diff
        # Blend with regularized cov_g to prevent rank collapse when pilot ESS is small
        ess1 = float(1.0 / np.sum(w_f**2))
        blend = float(np.clip(ess1 / (ess1 + 4.0 * len(th_hat)), 0.25, 0.90))
        cov_adapt = blend * cov1 + (1.0 - blend) * cov_g
        L1 = _cholesky_spd(cov_adapt, floor=1e-6)
        # Pick best pilot x as warm start
        best_idx = int(np.argmax(g_pilot[finite]))
        x_warm_out = x_pilot[finite][best_idx]
    else:
        mu1 = th_hat
        L1 = L0
        x_warm_out = x_hat

    # Frozen defensive 2-component Student-t mixture:
    # 70% adapted body (df=7, 1.1x scale) + 30% heavy-tailed defensive cover (df=3, 1.6x scale)
    q_frozen = DefensiveTMixture(
        weights=[0.70, 0.30],
        locs=[mu1, th_hat],
        chol_covs=[1.10 * L1, 1.60 * L0],
        dfs=[7.0, 3.0],
    )
    return q_frozen, x_warm_out, mu1


# --------------------------------------------------------------------------- #
# Step 4: Conditional Sampling, Exact Joint Weights, Stein CV & IMH Fallback
# --------------------------------------------------------------------------- #


def _sample_and_logpdf_conditional_x(
    x_stars: np.ndarray,
    L_precs: np.ndarray,
    is_quadratic_x: bool,
    rng: np.random.Generator,
    defensive_alpha: float = 0.15,
    defensive_df: float = 8.0,
    defensive_scale: float = 1.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample x_m ~ q(x | theta_m) and return exact normalized log q(x_m | theta_m).

    For quadratic conditionals, q(x | theta) = N(x*(theta), H_xx(theta)^{-1}) is exact.
    For non-Gaussian conditionals, q(x | theta) is a closed-form defensive mixture:
        (1 - alpha) N(x*, H_xx^{-1}) + alpha * t_{df}(x*, scale^2 * H_xx^{-1}).
    """
    m, d_x = x_stars.shape
    xs = np.empty((m, d_x), dtype=np.float64)
    log_qx = np.empty(m, dtype=np.float64)

    if is_quadratic_x:
        g = rng.standard_normal((m, d_x))
        for i in range(m):
            # H = L L^T => H^{-1} = L^{-T} L^{-1}; solve L^T delta = g
            delta = np.linalg.solve(L_precs[i].T, g[i])
            xs[i] = x_stars[i] + delta
            logdet_prec = 2.0 * float(np.sum(np.log(np.diag(L_precs[i]))))
            log_qx[i] = -0.5 * d_x * _LOG_2PI + 0.5 * logdet_prec - 0.5 * float(np.dot(g[i], g[i]))
        return xs, log_qx

    # Defensive Gaussian + Student-t mixture
    use_t = rng.random(m) < defensive_alpha
    g = rng.standard_normal((m, d_x))
    c2 = rng.chisquare(df=defensive_df, size=m)
    t_mult = defensive_scale * np.sqrt(defensive_df / c2)

    log_a0 = np.log(1.0 - defensive_alpha)
    log_a1 = np.log(defensive_alpha)
    t_const = (
        float(gammaln(0.5 * (defensive_df + d_x)) - gammaln(0.5 * defensive_df))
        - 0.5 * d_x * np.log(defensive_df * np.pi)
        - d_x * np.log(defensive_scale)
    )

    for i in range(m):
        L = L_precs[i]
        delta = np.linalg.solve(L.T, g[i])
        if use_t[i]:
            delta = delta * t_mult[i]
        xi = x_stars[i] + delta
        xs[i] = xi

        # Exact normalized log density of the 2-component mixture
        # u = L^T (xi - x*) => ||u||^2 = (xi - x*)^T H (xi - x*)
        u = L.T @ delta
        quad = float(np.dot(u, u))
        logdet_prec = 2.0 * float(np.sum(np.log(np.diag(L))))
        lp_g = -0.5 * d_x * _LOG_2PI + 0.5 * logdet_prec - 0.5 * quad
        lp_t = t_const + 0.5 * logdet_prec - 0.5 * (defensive_df + d_x) * np.log1p(
            quad / (defensive_df * defensive_scale * defensive_scale)
        )
        log_qx[i] = float(logsumexp([log_a0 + lp_g, log_a1 + lp_t]))

    return xs, log_qx


def _stein_control_variate_mean(
    draws: np.ndarray,
    grads: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Split-half cross-fitted Stein control variate for posterior mean estimation.

    Uses the zero-mean Stein identity E_p[grad log p(z)] = 0.
    For each fold, fits the *entire* multiplier c_j = beta_j * var_j (both the
    variance scaling and damping coefficient beta_j in [0, 1]) on the
    complementary half-sample so no full-sample scale estimate leaks into the
    evaluation fold. Note that self-normalization introduces O(1/M) finite-sample
    bias and scrambled QMC halves share randomization.
    """
    m, d = draws.shape
    if m < 20 or not np.all(np.isfinite(grads)):
        return np.sum(weights[:, None] * draws, axis=0)

    mid = m // 2

    def _fit_multiplier(z_tr: np.ndarray, g_tr: np.ndarray, w_tr: np.ndarray) -> np.ndarray:
        w_tr = w_tr / np.sum(w_tr)
        mz = np.sum(w_tr[:, None] * z_tr, axis=0)
        dz = z_tr - mz[None, :]
        var_tr = np.maximum(np.sum(w_tr[:, None] * (dz * dz), axis=0), 1e-12)
        h_tr = g_tr * var_tr[None, :]
        mh = np.sum(w_tr[:, None] * h_tr, axis=0)
        dh = h_tr - mh[None, :]
        cov_zh = np.sum(w_tr[:, None] * dz * dh, axis=0)
        var_h = np.sum(w_tr[:, None] * dh * dh, axis=0) + 1e-12
        # Minimize Var(z + beta * h) => beta = -Cov(z, h) / Var(h)
        beta = np.clip(-cov_zh / var_h, 0.0, 1.0)
        return beta * var_tr

    w1 = weights[:mid]
    w2 = weights[mid:]
    if np.sum(w1) <= 0 or np.sum(w2) <= 0:
        return np.sum(weights[:, None] * draws, axis=0)

    c_for_2 = _fit_multiplier(draws[:mid], grads[:mid], w1)
    c_for_1 = _fit_multiplier(draws[mid:], grads[mid:], w2)

    adj1 = draws[:mid] + c_for_1[None, :] * grads[:mid]
    adj2 = draws[mid:] + c_for_2[None, :] * grads[mid:]
    adj = np.vstack([adj1, adj2])
    return np.sum(weights[:, None] * adj, axis=0)


def _chain_min_ess(chain: np.ndarray) -> float:
    """Compute minimum per-coordinate autocorrelation ESS (Geyer initial positive sequence)."""
    n, d = chain.shape
    if n < 4:
        return float(n)
    ess_list = np.empty(d, dtype=np.float64)
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    for j in range(d):
        x = chain[:, j] - np.mean(chain[:, j])
        var = float(np.dot(x, x) / n)
        if var <= 1e-30:
            ess_list[j] = 1.0
            continue
        f = np.fft.rfft(x, n=n_fft)
        acf = np.fft.irfft(f * np.conjugate(f), n=n_fft)[:n]
        acf = acf / (var * np.arange(n, 0, -1, dtype=np.float64))
        # Geyer's initial positive sequence: sum consecutive lag pairs while > 0
        tau = -1.0
        for k in range(0, (n - 1) // 2):
            pair_sum = float(acf[2 * k] + acf[2 * k + 1])
            if pair_sum <= 0.0:
                break
            tau += 2.0 * pair_sum
        tau = max(tau, 1.0)
        ess_list[j] = float(np.clip(n / tau, 1.0, float(n)))
    return float(np.min(ess_list))


def _validate_importance_log_weights(
    z_draws: np.ndarray,
    log_p: np.ndarray,
    log_q: np.ndarray,
) -> np.ndarray:
    """Compute exact log importance weights, separating legitimate zero density from numerical failure.

    Legitimate zero target density (log_p == -inf) yields log_w == -inf (exact weight 0).
    Non-finite proposal draws/densities, NaN target densities, or +inf weight ratios raise.
    """
    if not np.all(np.isfinite(z_draws)) or not np.all(np.isfinite(log_q)):
        raise RuntimeError("Non-finite proposal draw or log proposal density encountered.")
    if np.any(np.isnan(log_p)) or np.any(np.isposinf(log_p)):
        raise RuntimeError("Target log-density produced NaN or +inf.")
    log_w = np.where(np.isneginf(log_p), -np.inf, log_p - log_q)
    if np.any(np.isnan(log_w)) or np.any(np.isposinf(log_w)):
        raise RuntimeError("Importance log-weight ratio produced NaN or +inf.")
    return log_w


def _run_imh_fallback(
    init_z: np.ndarray,
    init_log_w: float,
    n_steps: int,
    propose_iid_fn: Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float]:
    """Exact Independence Metropolis-Hastings (IMH) chain using fresh IID draws from frozen q.

    Each transition draws a fresh independent proposal z' ~ q(theta, x) (distinct from the
    diagnostic pool used to trigger the k-hat gate and choose the warm-start state) and accepts
    with probability min(1, exp(log_w' - log_w)). This defines an exact Markov kernel invariant
    to the true joint posterior p(theta, x | y).
    """
    z_cand, log_w_cand = propose_iid_fn(n_steps, rng)
    cur_z = np.asarray(init_z, dtype=np.float64).copy()
    cur_lw = float(init_log_w)

    chain = np.empty((n_steps, cur_z.shape[0]), dtype=np.float64)
    accepts = 0
    for t in range(n_steps):
        cand_lw = float(log_w_cand[t])
        if np.isneginf(cand_lw):
            accepted = False
        elif np.isneginf(cur_lw):
            accepted = True
        else:
            log_alpha = cand_lw - cur_lw
            accepted = (log_alpha >= 0.0) or (np.log(rng.random()) < log_alpha)
        if accepted:
            cur_z = z_cand[t]
            cur_lw = cand_lw
            accepts += 1
        chain[t] = cur_z

    acc_rate = float(accepts / max(n_steps, 1))
    chain_ess = _chain_min_ess(chain)
    return chain, acc_rate, chain_ess


def _weighted_quantiles(draws: np.ndarray, weights: np.ndarray, qs: tuple[float, ...]) -> list[np.ndarray]:
    """Compute weighted marginal quantiles for each coordinate."""
    w = weights / np.sum(weights)
    d = draws.shape[1]
    out = [np.empty(d, dtype=np.float64) for _ in qs]
    for j in range(d):
        order = np.argsort(draws[:, j])
        vals = draws[order, j]
        cw = np.cumsum(w[order])
        cw /= cw[-1]
        for qi, q in enumerate(qs):
            out[qi][j] = float(np.interp(q, cw, vals))
    return out


# --------------------------------------------------------------------------- #
# Public API: Exact-Polished Black-Box Generalized INLA
# --------------------------------------------------------------------------- #


def run_polished_inla(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    seed: int = 0,
    n_pilot: int = 128,
    n_samples: int = 1024,
    max_theta_dim: int = 8,
    use_stein_cv: bool = True,
    imh_khat_threshold: float = 0.7,
    partition: PartitionResult | None = None,
    init: np.ndarray | None = None,
    use_qmc: bool = True,
) -> PolishedINLAResult:
    """Run Exact-Polished Black-Box Generalized INLA on an unconstrained log-density."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    counts = EvalCounts()

    # 1. Automatic (theta, x) curvature-coupling partitioning
    if partition is None:
        part = discover_partition(
            log_prob, dim, rng, counts, max_theta_dim=max_theta_dim, init=init
        )
    else:
        part = partition

    # Edge case: no latent block (all coordinates in theta) -> defensive Student-t IS + polish
    if len(part.x_idx) == 0:
        return _run_all_theta_fallback(
            log_prob, dim, part, rng, counts, n_pilot, n_samples, use_stein_cv, imh_khat_threshold, t0, use_qmc=use_qmc
        )

    # 2. Build conditional Laplace / Schur-complement engine
    engine = _ConditionalLaplaceEngine(
        log_prob=log_prob,
        dim=dim,
        theta_idx=part.theta_idx,
        x_idx=part.x_idx,
        is_quadratic_x=part.is_quadratic_x,
    )

    # 3. Marginal mode optimization of g(theta) & frozen two-stage defensive q(theta)
    th0 = part.z_ref[part.theta_idx]
    x0 = part.z_ref[part.x_idx]
    th_hat, x_hat, cov_g, _ = _optimize_marginal_g(engine, th0, x0, counts)
    q_theta, x_warm, _ = _build_frozen_theta_proposal(
        engine, th_hat, x_hat, cov_g, rng, counts, n_pilot=n_pilot
    )

    # 4. Execution batch from FROZEN joint proposal q(theta, x) = q(theta) q(x | theta)
    th_draws = q_theta.sample(n_samples, rng, use_qmc=use_qmc)
    log_q_theta = q_theta.logpdf(th_draws)
    x_stars, L_precs, _, _ = engine.eval_batch(th_draws, x_warm, counts)
    x_draws, log_q_x = _sample_and_logpdf_conditional_x(
        x_stars, L_precs, part.is_quadratic_x, rng
    )
    z_draws = engine.assemble_batch(th_draws, x_draws)

    # Exact joint target evaluation (+ gradients if Stein CV is enabled)
    if use_stein_cv:
        log_p_joint, grads_joint = engine.batch_value_and_grad(z_draws, counts)
    else:
        log_p_joint = engine.batch_logp(z_draws, counts)
        grads_joint = None

    log_q_joint = log_q_theta + log_q_x
    log_w = _validate_importance_log_weights(z_draws, log_p_joint, log_q_joint)

    if int(np.sum(np.isfinite(log_w))) < 8:
        raise RuntimeError("Polished INLA produced fewer than 8 finite importance weights.")

    # Unbiased marginal likelihood Z_hat = (1/M) sum_m exp(log_w_m) (conditional on frozen q)
    log_z_hat = float(logsumexp(log_w) - np.log(n_samples))
    w_raw = np.exp(log_w - logsumexp(log_w))
    ess_is = float(1.0 / np.sum(w_raw**2))
    # Delta-method SE of log Z_hat (IID formula; ignores within-scramble covariance under QMC)
    log_z_se = float(np.sqrt(max(1.0 / max(ess_is, 1.0) - 1.0 / n_samples, 0.0)))

    # PSIS Pareto k-hat & smoothed weights
    w_psis, pareto_k = psis_smooth(log_w)

    # Moment & quantile estimation
    imh_triggered = bool(np.isfinite(pareto_k) and pareto_k >= imh_khat_threshold)
    imh_acc: float | None = None

    if imh_triggered:
        # Warm-start state from the independent diagnostic pool, then run fresh IID proposals
        init_idx = int(rng.choice(n_samples, p=w_raw))

        def _propose_iid_joint(n_prop: int, rng_prop: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            th_p = q_theta.sample(n_prop, rng_prop, use_qmc=False)
            lq_th_p = q_theta.logpdf(th_p)
            xs_p, Lp_p, _, _ = engine.eval_batch(th_p, x_warm, counts)
            x_p, lq_x_p = _sample_and_logpdf_conditional_x(
                xs_p, Lp_p, part.is_quadratic_x, rng_prop
            )
            z_p = engine.assemble_batch(th_p, x_p)
            lp_p = engine.batch_logp(z_p, counts)
            lw_p = _validate_importance_log_weights(z_p, lp_p, lq_th_p + lq_x_p)
            return z_p, lw_p

        imh_draws, imh_acc, ess_out = _run_imh_fallback(
            z_draws[init_idx], float(log_w[init_idx]), n_samples, _propose_iid_joint, rng
        )
        mean = np.mean(imh_draws, axis=0)
        sd = np.std(imh_draws, axis=0, ddof=1)
        q05 = np.quantile(imh_draws, 0.05, axis=0)
        q95 = np.quantile(imh_draws, 0.95, axis=0)
        mean_stein = mean.copy()
        out_draws = imh_draws
        out_weights = np.full(len(imh_draws), 1.0 / len(imh_draws))
        out_log_weights = np.zeros(len(imh_draws), dtype=np.float64)
        out_psis_weights = out_weights.copy()
        ess_ratio_out = ess_out / float(len(imh_draws))
    else:
        mean = np.sum(w_psis[:, None] * z_draws, axis=0)
        sd = np.sqrt(np.maximum(np.sum(w_psis[:, None] * (z_draws - mean[None, :]) ** 2, axis=0), 1e-16))
        q05, q95 = _weighted_quantiles(z_draws, w_psis, (0.05, 0.95))
        if use_stein_cv and grads_joint is not None:
            mean_stein = _stein_control_variate_mean(z_draws, grads_joint, w_psis)
        else:
            mean_stein = mean.copy()
        out_draws = z_draws
        out_weights = w_psis
        out_log_weights = log_w
        out_psis_weights = w_psis
        ess_out = ess_is
        ess_ratio_out = ess_is / float(n_samples)

    wall_s = time.perf_counter() - t0
    return PolishedINLAResult(
        method="polished_inla",
        dim=dim,
        theta_idx=part.theta_idx,
        x_idx=part.x_idx,
        theta_probe=part.theta_probe,
        theta_sym=part.theta_sym,
        is_quadratic_x=part.is_quadratic_x,
        quad_rel_err=part.quad_rel_err,
        jitter_count=engine.jitter_count,
        draws=out_draws,
        log_weights=out_log_weights,
        weights=out_weights,
        psis_weights=out_psis_weights,
        mean=mean,
        mean_stein=mean_stein,
        sd=sd,
        q05=q05,
        q95=q95,
        log_z_hat=log_z_hat,
        log_z_se=log_z_se,
        pareto_k=pareto_k,
        ess=ess_out,
        ess_ratio=ess_ratio_out,
        imh_triggered=imh_triggered,
        imh_accept_rate=imh_acc,
        eval_counts=counts,
        wall_s=float(wall_s),
    )


def run_unpolished_inla(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    seed: int = 0,
    n_pilot: int = 128,
    n_samples: int = 1024,
    max_theta_dim: int = 8,
    partition: PartitionResult | None = None,
    init: np.ndarray | None = None,
) -> PolishedINLAResult:
    """Run Unpolished Black-Box INLA (ablation baseline: Laplace surrogate without joint polish).

    Uses the exact same automatic (theta, x) partition, marginal mode, and frozen
    q(theta), but weights draws solely by the Laplace-approximated marginal
    g(theta) - log q(theta) and samples x ~ N(x*(theta), H_xx(theta)^{-1})
    without evaluating exact joint importance weights p(theta, x) / q(theta, x).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    counts = EvalCounts()

    if partition is None:
        part = discover_partition(
            log_prob, dim, rng, counts, max_theta_dim=max_theta_dim, init=init
        )
    else:
        part = partition

    if len(part.x_idx) == 0:
        return _run_all_theta_fallback(
            log_prob, dim, part, rng, counts, n_pilot, n_samples, False, 1e9, t0
        )

    engine = _ConditionalLaplaceEngine(
        log_prob=log_prob,
        dim=dim,
        theta_idx=part.theta_idx,
        x_idx=part.x_idx,
        is_quadratic_x=part.is_quadratic_x,
    )

    th0 = part.z_ref[part.theta_idx]
    x0 = part.z_ref[part.x_idx]
    th_hat, x_hat, cov_g, _ = _optimize_marginal_g(engine, th0, x0, counts)
    q_theta, x_warm, _ = _build_frozen_theta_proposal(
        engine, th_hat, x_hat, cov_g, rng, counts, n_pilot=n_pilot
    )

    # Unpolished: weight only by Laplace marginal g(theta) / q(theta) and draw x from Gaussian Laplace!
    th_draws = q_theta.sample(n_samples, rng, use_qmc=True)
    log_q_theta = q_theta.logpdf(th_draws)
    x_stars, L_precs, _, g_vals = engine.eval_batch(th_draws, x_warm, counts)
    x_draws, _ = _sample_and_logpdf_conditional_x(
        x_stars, L_precs, is_quadratic_x=True, rng=rng
    )
    z_draws = engine.assemble_batch(th_draws, x_draws)

    log_w_laplace = g_vals - log_q_theta
    finite = np.isfinite(log_w_laplace)
    log_w_laplace = np.where(finite, log_w_laplace, -1e300)

    log_z_hat = float(logsumexp(log_w_laplace) - np.log(n_samples))
    w_raw = np.exp(log_w_laplace - logsumexp(log_w_laplace))
    ess = float(1.0 / np.sum(w_raw**2))
    log_z_se = float(np.sqrt(max(1.0 / max(ess, 1.0) - 1.0 / n_samples, 0.0)))
    w_psis, pareto_k = psis_smooth(log_w_laplace)

    mean = np.sum(w_psis[:, None] * z_draws, axis=0)
    sd = np.sqrt(np.maximum(np.sum(w_psis[:, None] * (z_draws - mean[None, :]) ** 2, axis=0), 1e-16))
    q05, q95 = _weighted_quantiles(z_draws, w_psis, (0.05, 0.95))

    wall_s = time.perf_counter() - t0
    return PolishedINLAResult(
        method="unpolished_inla",
        dim=dim,
        theta_idx=part.theta_idx,
        x_idx=part.x_idx,
        theta_probe=part.theta_probe,
        theta_sym=part.theta_sym,
        is_quadratic_x=part.is_quadratic_x,
        quad_rel_err=part.quad_rel_err,
        jitter_count=engine.jitter_count,
        draws=z_draws,
        log_weights=log_w_laplace,
        weights=w_psis,
        psis_weights=w_psis,
        mean=mean,
        mean_stein=mean.copy(),
        sd=sd,
        q05=q05,
        q95=q95,
        log_z_hat=log_z_hat,
        log_z_se=log_z_se,
        pareto_k=pareto_k,
        ess=ess,
        ess_ratio=ess / n_samples,
        imh_triggered=False,
        imh_accept_rate=None,
        eval_counts=counts,
        wall_s=float(wall_s),
    )


def _run_all_theta_fallback(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    part: PartitionResult,
    rng: np.random.Generator,
    counts: EvalCounts,
    n_pilot: int,
    n_samples: int,
    use_stein_cv: bool,
    imh_khat_threshold: float,
    t0: float,
    use_qmc: bool = True,
) -> PolishedINLAResult:
    """Graceful degradation when no latent block is found: defensive Student-t IS + polish + IMH gate."""
    hess_fn = jax.jit(jax.hessian(log_prob))
    H0 = -np.asarray(hess_fn(jnp.asarray(part.z_ref, dtype=jnp.float64)), dtype=np.float64)
    counts.hvp_evals += dim
    H0 = 0.5 * (H0 + H0.T)
    evals, evecs = np.linalg.eigh(H0)
    evals = np.maximum(evals, 1e-4)
    cov0 = (evecs / evals[None, :]) @ evecs.T
    L0 = _cholesky_spd(cov0, floor=1e-6)

    q_frozen = DefensiveTMixture(
        weights=[0.70, 0.30],
        locs=[part.z_ref, part.z_ref],
        chol_covs=[1.10 * L0, 1.60 * L0],
        dfs=[7.0, 3.0],
    )
    lp_batch = jax.jit(jax.vmap(log_prob))
    z_draws = q_frozen.sample(n_samples, rng, use_qmc=use_qmc)
    log_q = q_frozen.logpdf(z_draws)
    if use_stein_cv:
        vg_batch = jax.jit(jax.vmap(jax.value_and_grad(log_prob)))
        lp, gr = vg_batch(jnp.asarray(z_draws, dtype=jnp.float64))
        log_p = np.asarray(lp, dtype=np.float64)
        grads = np.asarray(gr, dtype=np.float64)
        counts.grad_evals += n_samples
    else:
        log_p = np.asarray(lp_batch(jnp.asarray(z_draws, dtype=jnp.float64)), dtype=np.float64)
        grads = None
        counts.logp_evals += n_samples

    log_w = _validate_importance_log_weights(z_draws, log_p, log_q)
    if int(np.sum(np.isfinite(log_w))) < 8:
        raise RuntimeError("All-theta Polished INLA produced fewer than 8 finite importance weights.")

    log_z_hat = float(logsumexp(log_w) - np.log(n_samples))
    w_raw = np.exp(log_w - logsumexp(log_w))
    ess_is = float(1.0 / np.sum(w_raw**2))
    log_z_se = float(np.sqrt(max(1.0 / max(ess_is, 1.0) - 1.0 / n_samples, 0.0)))
    w_psis, pareto_k = psis_smooth(log_w)

    imh_triggered = bool(np.isfinite(pareto_k) and pareto_k >= imh_khat_threshold)
    imh_acc: float | None = None

    if imh_triggered:
        init_idx = int(rng.choice(n_samples, p=w_raw))

        def _propose_iid_theta(n_prop: int, rng_prop: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            z_p = q_frozen.sample(n_prop, rng_prop, use_qmc=False)
            lq_p = q_frozen.logpdf(z_p)
            lp_p = np.asarray(lp_batch(jnp.asarray(z_p, dtype=jnp.float64)), dtype=np.float64)
            counts.logp_evals += n_prop
            lw_p = _validate_importance_log_weights(z_p, lp_p, lq_p)
            return z_p, lw_p

        imh_draws, imh_acc, ess_out = _run_imh_fallback(
            z_draws[init_idx], float(log_w[init_idx]), n_samples, _propose_iid_theta, rng
        )
        mean = np.mean(imh_draws, axis=0)
        sd = np.std(imh_draws, axis=0, ddof=1)
        q05 = np.quantile(imh_draws, 0.05, axis=0)
        q95 = np.quantile(imh_draws, 0.95, axis=0)
        mean_stein = mean.copy()
        out_draws = imh_draws
        out_weights = np.full(len(imh_draws), 1.0 / len(imh_draws))
        out_log_weights = np.zeros(len(imh_draws), dtype=np.float64)
        out_psis_weights = out_weights.copy()
        ess_ratio_out = ess_out / float(len(imh_draws))
    else:
        mean = np.sum(w_psis[:, None] * z_draws, axis=0)
        sd = np.sqrt(np.maximum(np.sum(w_psis[:, None] * (z_draws - mean[None, :]) ** 2, axis=0), 1e-16))
        q05, q95 = _weighted_quantiles(z_draws, w_psis, (0.05, 0.95))
        mean_stein = (
            _stein_control_variate_mean(z_draws, grads, w_psis)
            if (use_stein_cv and grads is not None)
            else mean.copy()
        )
        out_draws = z_draws
        out_weights = w_psis
        out_log_weights = log_w
        out_psis_weights = w_psis
        ess_out = ess_is
        ess_ratio_out = ess_is / float(n_samples)

    wall_s = time.perf_counter() - t0
    return PolishedINLAResult(
        method="polished_inla",
        dim=dim,
        theta_idx=part.theta_idx,
        x_idx=part.x_idx,
        theta_probe=part.theta_probe,
        theta_sym=part.theta_sym,
        is_quadratic_x=False,
        quad_rel_err=part.quad_rel_err,
        jitter_count=0,
        draws=out_draws,
        log_weights=out_log_weights,
        weights=out_weights,
        psis_weights=out_psis_weights,
        mean=mean,
        mean_stein=mean_stein,
        sd=sd,
        q05=q05,
        q95=q95,
        log_z_hat=log_z_hat,
        log_z_se=log_z_se,
        pareto_k=pareto_k,
        ess=ess_out,
        ess_ratio=ess_ratio_out,
        imh_triggered=imh_triggered,
        imh_accept_rate=imh_acc,
        eval_counts=counts,
        wall_s=float(wall_s),
    )
