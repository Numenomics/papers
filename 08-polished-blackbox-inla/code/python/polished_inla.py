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
   joint (k-hat, ESS/M)-gated 4-chain Independence Metropolis-Hastings (IMH)
   fallback with split-Rhat convergence diagnostics.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular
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
class SparsityColoring:
    """Automatic sparsity detection and star-coloring plan for symmetric inner Hessian H_xx."""

    is_sparse: bool
    chromatic_number: int
    d_x: int
    nnz_offdiag_frac: float
    colors: np.ndarray
    color_basis: jax.Array | None = None
    src_color: jax.Array | None = None
    src_row: jax.Array | None = None
    dst_i: jax.Array | None = None
    dst_j: jax.Array | None = None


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
    chromatic_number: int
    used_sparse_hessian: bool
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
    imh_max_rhat: float | None = None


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
    # Solve L y = diff^T -> y = L^{-1} diff^T via O(d^2) triangular solve
    y = solve_triangular(chol_cov, diff.T, lower=True, check_finite=False)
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
# Step 2: Automatic Sparsity Detection, Star Coloring & Inner Laplace Engine
# --------------------------------------------------------------------------- #


def _star_color_graph(adj: np.ndarray) -> tuple[np.ndarray, int]:
    """Greedy largest-degree-first star coloring for direct symmetric Hessian recovery.

    A proper distance-1 coloring is a star coloring iff every 2-colored induced
    subgraph is a collection of stars (no bichromatic P_4). Under a star coloring,
    every edge (i, j) has at least one endpoint with a unique neighbor of the
    other endpoint's color, allowing exact 1-to-1 scatter recovery of H_ij from
    H @ V without triangular substitution (Gebremedhin et al., 2005).
    """
    n = adj.shape[0]
    if n == 0:
        return np.array([], dtype=np.int64), 0
    neighbors = [np.flatnonzero(adj[i]).tolist() for i in range(n)]
    order = sorted(range(n), key=lambda i: len(neighbors[i]), reverse=True)
    color = np.full(n, -1, dtype=np.int64)

    for v in order:
        forbidden: set[int] = set()
        nbr_by_color: dict[int, list[int]] = {}
        for w in neighbors[v]:
            cw = int(color[w])
            if cw >= 0:
                forbidden.add(cw)
                nbr_by_color.setdefault(cw, []).append(w)

        for cw, ws in nbr_by_color.items():
            if len(ws) >= 2:
                for w in ws:
                    for x in neighbors[w]:
                        cx = int(color[x])
                        if cx >= 0 and x != v:
                            forbidden.add(cx)
            else:
                w = ws[0]
                for x in neighbors[w]:
                    cx = int(color[x])
                    if cx >= 0 and x != v:
                        for y in neighbors[x]:
                            if y != w and int(color[y]) == cw:
                                forbidden.add(cx)
                                break

        c = 0
        while c in forbidden:
            c += 1
        color[v] = c

    return color, int(np.max(color)) + 1


def _build_sparse_recovery_plan(
    adj: np.ndarray, color: np.ndarray, n_colors: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build static gather/scatter index arrays for direct symmetric recovery from H @ V."""
    n = adj.shape[0]
    color_basis = np.zeros((n_colors, n), dtype=np.float64)
    for j in range(n):
        color_basis[color[j], j] = 1.0

    nbrs = [np.flatnonzero(adj[i]) for i in range(n)]
    nbr_color_counts: list[dict[int, int]] = []
    for i in range(n):
        cnt: dict[int, int] = {}
        for j in nbrs[i]:
            cj = int(color[j])
            cnt[cj] = cnt.get(cj, 0) + 1
        nbr_color_counts.append(cnt)

    src_color: list[int] = []
    src_row: list[int] = []
    dst_i: list[int] = []
    dst_j: list[int] = []

    for i in range(n):
        src_color.append(int(color[i]))
        src_row.append(i)
        dst_i.append(i)
        dst_j.append(i)

    for i in range(n):
        for j in nbrs[i]:
            if j <= i:
                continue
            ci = int(color[i])
            cj = int(color[j])
            if nbr_color_counts[i].get(cj, 0) == 1:
                sc, sr = cj, i
            elif nbr_color_counts[j].get(ci, 0) == 1:
                sc, sr = ci, j
            else:
                raise RuntimeError(f"Star coloring invariant violated on edge ({i}, {j}).")
            src_color.extend((sc, sc))
            src_row.extend((sr, sr))
            dst_i.extend((i, j))
            dst_j.extend((j, i))

    return (
        jnp.asarray(color_basis, dtype=jnp.float64),
        jnp.asarray(src_color, dtype=jnp.int32),
        jnp.asarray(src_row, dtype=jnp.int32),
        jnp.asarray(dst_i, dtype=jnp.int32),
        jnp.asarray(dst_j, dtype=jnp.int32),
    )


def detect_hessian_sparsity_and_color(
    logp_x: Callable[[jax.Array, jax.Array], jax.Array],
    th_ref: np.ndarray,
    x_ref: np.ndarray,
    rng: np.random.Generator,
    counts: EvalCounts,
    rel_tol: float = 1e-10,
) -> SparsityColoring:
    """Detect exact symmetric sparsity pattern of H_xx in Phase 1 and build star-coloring plan.

    Probes the exact dense H_xx at (th_ref, x_ref) and at a second perturbed point
    (th_pert, x_pert), taking the union of thresholded nonzeros
        |H_ij| > rel_tol * sqrt(|H_ii * H_jj|)
    so accidental zeros at a single point cannot drop a structural edge. Activates
    graph-colored sparse HVPs whenever d_x >= 4 and chi < 0.5 * d_x.
    """
    d_x = len(x_ref)
    if d_x < 4:
        return SparsityColoring(
            is_sparse=False,
            chromatic_number=d_x,
            d_x=d_x,
            nnz_offdiag_frac=1.0,
            colors=np.arange(d_x, dtype=np.int64),
        )

    dense_hess_jit = jax.jit(jax.hessian(logp_x, argnums=1))
    th0 = jnp.asarray(th_ref, dtype=jnp.float64)
    x0 = jnp.asarray(x_ref, dtype=jnp.float64)
    H1 = np.asarray(dense_hess_jit(th0, x0), dtype=np.float64)
    H1 = 0.5 * (H1 + H1.T)

    diag1 = np.maximum(np.abs(np.diag(H1)), 1e-4)
    scale_x = np.clip(1.0 / np.sqrt(diag1), 1e-2, 1.0)
    th1 = jnp.asarray(th_ref + rng.standard_normal(len(th_ref)) * 0.15, dtype=jnp.float64)
    x1 = jnp.asarray(x_ref + rng.standard_normal(d_x) * 0.25 * scale_x, dtype=jnp.float64)
    H2 = np.asarray(dense_hess_jit(th1, x1), dtype=np.float64)
    H2 = 0.5 * (H2 + H2.T)
    counts.hvp_evals += 2 * d_x

    if not (np.all(np.isfinite(H1)) and np.all(np.isfinite(H2))):
        return SparsityColoring(
            is_sparse=False,
            chromatic_number=d_x,
            d_x=d_x,
            nnz_offdiag_frac=1.0,
            colors=np.arange(d_x, dtype=np.int64),
        )

    def _adj_from_H(H: np.ndarray) -> np.ndarray:
        d_abs = np.abs(np.diag(H))
        denom = np.sqrt(np.maximum(np.outer(d_abs, d_abs), 1e-24))
        adj_m = np.abs(H) > (rel_tol * denom)
        adj_m = adj_m | adj_m.T
        np.fill_diagonal(adj_m, False)
        return adj_m

    adj = _adj_from_H(H1) | _adj_from_H(H2)
    nnz_frac = float(np.sum(adj)) / float(max(d_x * (d_x - 1), 1))
    colors, chi = _star_color_graph(adj)

    if chi < 0.5 * d_x:
        cb, sc, sr, di, dj = _build_sparse_recovery_plan(adj, colors, chi)
        return SparsityColoring(
            is_sparse=True,
            chromatic_number=chi,
            d_x=d_x,
            nnz_offdiag_frac=nnz_frac,
            colors=colors,
            color_basis=cb,
            src_color=sc,
            src_row=sr,
            dst_i=di,
            dst_j=dj,
        )

    return SparsityColoring(
        is_sparse=False,
        chromatic_number=d_x,
        d_x=d_x,
        nnz_offdiag_frac=nnz_frac,
        colors=colors,
    )


def build_sparse_hessian_fn(
    logp_x: Callable[[jax.Array, jax.Array], jax.Array],
    d_x: int,
    coloring: SparsityColoring | None,
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """Return a chi-HVP graph-colored Hessian function if sparse, else exact dense jax.hessian."""
    if coloring is None or not coloring.is_sparse:
        return jax.hessian(logp_x, argnums=1)

    color_basis = coloring.color_basis
    src_color = coloring.src_color
    src_row = coloring.src_row
    dst_i = coloring.dst_i
    dst_j = coloring.dst_j

    def _hess_sparse(th: jax.Array, x: jax.Array) -> jax.Array:
        def _grad_x(xx: jax.Array) -> jax.Array:
            return jax.grad(lambda u: logp_x(th, u))(xx)

        def _hvp_one(v: jax.Array) -> jax.Array:
            _, hv = jax.jvp(_grad_x, (x,), (v,))
            return hv

        hv_mat = jax.vmap(_hvp_one)(color_basis)  # (chi, d_x)
        vals = hv_mat[src_color, src_row]
        H = jnp.zeros((d_x, d_x), dtype=jnp.float64)
        return H.at[dst_i, dst_j].set(vals)

    return _hess_sparse


def _safe_cholesky_np(H: np.ndarray) -> tuple[np.ndarray, int]:
    """Try unregularized SPD Cholesky first; fall back to jitter ladder and flag intervention."""
    d = H.shape[0]
    if not np.all(np.isfinite(H)):
        return np.eye(d, dtype=np.float64), 1
    H = 0.5 * (H + H.T)
    try:
        L = np.linalg.cholesky(H)
        if np.all(np.isfinite(L)):
            return L, 0
    except np.linalg.LinAlgError:
        pass
    eye = np.eye(d, dtype=np.float64)
    for jit in (1e-10, 1e-5):
        try:
            L = np.linalg.cholesky(H + jit * eye)
            if np.all(np.isfinite(L)):
                return L, 1
        except np.linalg.LinAlgError:
            pass
    evals, evecs = np.linalg.eigh(H)
    evals = np.maximum(evals, 1e-4)
    H_spd = (evecs * evals[None, :]) @ evecs.T
    return np.linalg.cholesky(0.5 * (H_spd + H_spd.T) + 1e-8 * eye), 1


def _batch_cholesky_safe_np(Hs: np.ndarray) -> tuple[np.ndarray, int]:
    """Vectorized SPD Cholesky with per-matrix jitter fallback only when needed."""
    Hs = 0.5 * (Hs + np.swapaxes(Hs, -1, -2))
    try:
        Ls = np.linalg.cholesky(Hs)
        if np.all(np.isfinite(Ls)):
            return Ls, 0
    except np.linalg.LinAlgError:
        pass
    m, d, _ = Hs.shape
    Ls = np.empty((m, d, d), dtype=np.float64)
    n_jit = 0
    for i in range(m):
        L_i, jf = _safe_cholesky_np(Hs[i])
        Ls[i] = L_i
        n_jit += jf
    return Ls, n_jit


def _batch_cho_solve_np(Ls: np.ndarray, bs: np.ndarray) -> np.ndarray:
    """Solve (L L^T) x = b for batched lower-triangular L (m, d, d) via O(d^2) triangular solves."""
    m, d = bs.shape
    out = np.zeros((m, d), dtype=np.float64)
    for i in range(m):
        if not np.all(np.isfinite(bs[i])):
            continue
        y = solve_triangular(Ls[i], bs[i], lower=True, check_finite=False)
        sol = solve_triangular(Ls[i], y, lower=True, trans="T", check_finite=False)
        if np.all(np.isfinite(sol)):
            out[i] = sol
    return out


class _ConditionalLaplaceEngine:
    """JIT-compiled inner conditional mode & Hessian engine for fixed (theta_idx, x_idx).

    Automatically exploits Phase-1 star-colored sparse inner Hessians whenever
    chi < 0.5 * d_x, reducing H_xx cost from d_x HVPs to chi HVPs while remaining
    exact to machine precision.

    - Quadratic conditionals: exact 1-step Schur-complement / Newton marginalization.
    - Non-Gaussian conditionals: outer-loop active-set vectorized damped Newton with
      backtracking line search (avoiding vmap(while_loop) lane waste and vmap(cond)
      eager eigendecomposition overhead) and O(d_x^2) triangular solves.
    """

    def __init__(
        self,
        log_prob: Callable[[jax.Array], jax.Array],
        dim: int,
        theta_idx: np.ndarray,
        x_idx: np.ndarray,
        is_quadratic_x: bool,
        coloring: SparsityColoring | None = None,
        max_newton_steps: int = 10,
        newton_tol: float = 1e-6,
        chunk_size: int = 128,
    ) -> None:
        self.log_prob = log_prob
        self.dim = int(dim)
        self.theta_idx = np.asarray(theta_idx, dtype=np.int64)
        self.x_idx = np.asarray(x_idx, dtype=np.int64)
        self.d_theta = len(self.theta_idx)
        self.d_x = len(self.x_idx)
        self.is_quadratic_x = bool(is_quadratic_x)
        self.max_newton_steps = int(max_newton_steps)
        self.newton_tol = float(newton_tol)
        self.chunk_size = int(chunk_size)

        t_idx = jnp.asarray(self.theta_idx, dtype=jnp.int64)
        l_idx = jnp.asarray(self.x_idx, dtype=jnp.int64)
        d = self.dim
        dx = self.d_x

        def assemble(th: jax.Array, x: jax.Array) -> jax.Array:
            z = jnp.zeros(d, dtype=jnp.float64)
            z = z.at[t_idx].set(th)
            z = z.at[l_idx].set(x)
            return z

        self._assemble = assemble

        def logp_x(th: jax.Array, x: jax.Array) -> jax.Array:
            return log_prob(assemble(th, x))

        self._logp_x = logp_x
        self.coloring = coloring
        self.used_sparse_hessian = bool(coloring is not None and coloring.is_sparse)
        self.chromatic_number = int(coloring.chromatic_number) if coloring is not None else dx
        self.hvp_per_hess = self.chromatic_number if self.used_sparse_hessian else dx

        vg_x = jax.value_and_grad(logp_x, argnums=1)
        hess_x = build_sparse_hessian_fn(logp_x, dx, coloring)

        self._lp_one = jax.jit(logp_x)
        self._vg_one = jax.jit(vg_x)
        self._hess_one = jax.jit(hess_x)
        self._lp_batch = jax.jit(jax.vmap(logp_x))
        self._vg_batch = jax.jit(jax.vmap(vg_x))
        self._hess_batch = jax.jit(jax.vmap(hess_x))
        self._batch_logp = jax.jit(jax.vmap(log_prob))
        self._batch_vg = jax.jit(jax.vmap(jax.value_and_grad(log_prob)))
        self.jitter_count = 0

    def set_warm_inv_hess_from_chol(self, L_prec: np.ndarray) -> None:
        """Retained for API compatibility; Newton engine uses exact (sparse) Hessians directly."""
        _ = L_prec

    def _call_padded(self, fn: Callable, th_arr: np.ndarray, x_arr: np.ndarray):
        """Evaluate a JITted vmapped kernel at fixed batch size chunk_size to avoid recompilation."""
        n = len(th_arr)
        cs = self.chunk_size
        if n == cs:
            return fn(jnp.asarray(th_arr, dtype=jnp.float64), jnp.asarray(x_arr, dtype=jnp.float64))
        pad = cs - n
        th_p = np.pad(th_arr, ((0, pad), (0, 0)), mode="edge")
        x_p = np.pad(x_arr, ((0, pad), (0, 0)), mode="edge")
        out = fn(jnp.asarray(th_p, dtype=jnp.float64), jnp.asarray(x_p, dtype=jnp.float64))
        if isinstance(out, tuple):
            return tuple(o[:n] for o in out)
        return out[:n]

    def eval_single(
        self, theta: np.ndarray, x_warm: np.ndarray, counts: EvalCounts
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Evaluate conditional mode x*(theta), Cholesky L_xx(theta), log p(theta, x*), g(theta)."""
        th_j = jnp.asarray(theta, dtype=jnp.float64)
        x = np.asarray(x_warm, dtype=np.float64).copy()
        lp, g = self._vg_one(th_j, jnp.asarray(x, dtype=jnp.float64))
        lp_f = float(lp)
        g_np = np.asarray(g, dtype=np.float64)
        counts.grad_evals += 1

        if self.is_quadratic_x:
            H = -np.asarray(self._hess_one(th_j, jnp.asarray(x, dtype=jnp.float64)), dtype=np.float64)
            counts.hvp_evals += self.hvp_per_hess
            L, jf = _safe_cholesky_np(H)
            self.jitter_count += jf
            if np.all(np.isfinite(g_np)):
                y = solve_triangular(L, g_np, lower=True, check_finite=False)
                step = solve_triangular(L, y, lower=True, trans="T", check_finite=False)
                if not np.all(np.isfinite(step)):
                    step = np.zeros_like(g_np)
            else:
                step = np.zeros_like(g_np)
            x_star = x + step
            lp_star = float(self._lp_one(th_j, jnp.asarray(x_star, dtype=jnp.float64)))
            counts.logp_evals += 1
            logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
            g_val = lp_star + 0.5 * self.d_x * _LOG_2PI - 0.5 * logdet if np.isfinite(lp_star) else -np.inf
            return x_star, L, lp_star, g_val

        for _ in range(self.max_newton_steps):
            H = -np.asarray(self._hess_one(th_j, jnp.asarray(x, dtype=jnp.float64)), dtype=np.float64)
            counts.hvp_evals += self.hvp_per_hess
            L, jf = _safe_cholesky_np(H)
            self.jitter_count += jf
            y = solve_triangular(L, g_np, lower=True, check_finite=False)
            step = solve_triangular(L, y, lower=True, trans="T", check_finite=False)
            snorm = float(np.linalg.norm(step))
            if snorm > 20.0:
                step *= 20.0 / snorm

            alpha = 1.0
            accepted = False
            for _ls in range(6):
                x_try = x + alpha * step
                lp_try = float(self._lp_one(th_j, jnp.asarray(x_try, dtype=jnp.float64)))
                counts.logp_evals += 1
                if np.isfinite(lp_try) and lp_try >= lp_f - 1e-10:
                    x = x_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

            lp, g = self._vg_one(th_j, jnp.asarray(x, dtype=jnp.float64))
            lp_f = float(lp)
            g_np = np.asarray(g, dtype=np.float64)
            counts.grad_evals += 1
            if float(np.linalg.norm(g_np)) < self.newton_tol or float(np.linalg.norm(alpha * step)) < self.newton_tol:
                break

        H_star = -np.asarray(self._hess_one(th_j, jnp.asarray(x, dtype=jnp.float64)), dtype=np.float64)
        counts.hvp_evals += self.hvp_per_hess
        L_star, jf = _safe_cholesky_np(H_star)
        self.jitter_count += jf
        logdet = 2.0 * float(np.sum(np.log(np.diag(L_star))))
        g_val = lp_f + 0.5 * self.d_x * _LOG_2PI - 0.5 * logdet
        return x, L_star, lp_f, g_val

    def eval_batch(
        self, thetas: np.ndarray, x_warm: np.ndarray, counts: EvalCounts
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Outer-loop active-set vectorized conditional Laplace evaluation over a batch of theta."""
        m = len(thetas)
        dx = self.d_x
        cs = self.chunk_size
        x_cur = np.broadcast_to(np.asarray(x_warm, dtype=np.float64), (m, dx)).copy()
        lp_cur = np.empty(m, dtype=np.float64)
        g_cur = np.empty((m, dx), dtype=np.float64)
        L_out = np.empty((m, dx, dx), dtype=np.float64)
        g_val_out = np.empty(m, dtype=np.float64)

        for s in range(0, m, cs):
            e = min(s + cs, m)
            lp_c, g_c = self._call_padded(self._vg_batch, thetas[s:e], x_cur[s:e])
            lp_cur[s:e] = np.asarray(lp_c, dtype=np.float64)
            g_cur[s:e] = np.asarray(g_c, dtype=np.float64)
            counts.grad_evals += e - s

        if self.is_quadratic_x:
            for s in range(0, m, cs):
                e = min(s + cs, m)
                H_c = -np.asarray(self._call_padded(self._hess_batch, thetas[s:e], x_cur[s:e]), dtype=np.float64)
                counts.hvp_evals += (e - s) * self.hvp_per_hess
                L_c, nj = _batch_cholesky_safe_np(H_c)
                self.jitter_count += nj
                step = _batch_cho_solve_np(L_c, g_cur[s:e])
                x_cur[s:e] = x_cur[s:e] + step
                lp_s = np.asarray(self._call_padded(self._lp_batch, thetas[s:e], x_cur[s:e]), dtype=np.float64)
                counts.logp_evals += e - s
                lp_cur[s:e] = lp_s
                L_out[s:e] = L_c
                logdet = 2.0 * np.sum(np.log(np.diagonal(L_c, axis1=1, axis2=2)), axis=1)
                g_val_out[s:e] = np.where(
                    np.isfinite(lp_s),
                    lp_s + 0.5 * dx * _LOG_2PI - 0.5 * logdet,
                    -np.inf,
                )
            return x_cur, L_out, lp_cur, g_val_out

        # Non-Gaussian: active-set vectorized damped Newton
        active = np.arange(m, dtype=np.int64)
        for _it in range(self.max_newton_steps):
            if len(active) == 0:
                break
            n_act = len(active)
            H_act = np.empty((n_act, dx, dx), dtype=np.float64)
            for s in range(0, n_act, cs):
                e = min(s + cs, n_act)
                idx = active[s:e]
                H_c = -np.asarray(self._call_padded(self._hess_batch, thetas[idx], x_cur[idx]), dtype=np.float64)
                H_act[s:e] = H_c
                counts.hvp_evals += (e - s) * self.hvp_per_hess

            L_act, nj = _batch_cholesky_safe_np(H_act)
            self.jitter_count += nj
            step = _batch_cho_solve_np(L_act, g_cur[active])
            snorm = np.linalg.norm(step, axis=1)
            too_big = snorm > 20.0
            if np.any(too_big):
                step[too_big] *= (20.0 / snorm[too_big])[:, None]

            alpha = np.ones(n_act, dtype=np.float64)
            accepted = np.zeros(n_act, dtype=bool)
            for _ls in range(6):
                need = np.flatnonzero(~accepted)
                if len(need) == 0:
                    break
                x_try = x_cur[active[need]] + alpha[need, None] * step[need]
                lp_try = np.empty(len(need), dtype=np.float64)
                for s in range(0, len(need), cs):
                    e = min(s + cs, len(need))
                    sub = need[s:e]
                    lp_c = self._call_padded(self._lp_batch, thetas[active[sub]], x_try[s:e])
                    lp_try[s:e] = np.asarray(lp_c, dtype=np.float64)
                    counts.logp_evals += e - s
                ok = np.isfinite(lp_try) & (lp_try >= lp_cur[active[need]] - 1e-10)
                acc_local = need[ok]
                if len(acc_local) > 0:
                    x_cur[active[acc_local]] = x_try[ok]
                    accepted[acc_local] = True
                alpha[need[~ok]] *= 0.5

            moved_local = np.flatnonzero(accepted)
            if len(moved_local) == 0:
                break
            moved_idx = active[moved_local]
            for s in range(0, len(moved_idx), cs):
                e = min(s + cs, len(moved_idx))
                idx = moved_idx[s:e]
                lp_c, g_c = self._call_padded(self._vg_batch, thetas[idx], x_cur[idx])
                lp_cur[idx] = np.asarray(lp_c, dtype=np.float64)
                g_cur[idx] = np.asarray(g_c, dtype=np.float64)
                counts.grad_evals += e - s

            gnorm = np.linalg.norm(g_cur[moved_idx], axis=1)
            step_taken = np.linalg.norm(alpha[moved_local, None] * step[moved_local], axis=1)
            still_active = (gnorm >= self.newton_tol) & (step_taken >= self.newton_tol)
            active = moved_idx[still_active]

        # Final exact H_xx at x_star
        for s in range(0, m, cs):
            e = min(s + cs, m)
            H_c = -np.asarray(self._call_padded(self._hess_batch, thetas[s:e], x_cur[s:e]), dtype=np.float64)
            counts.hvp_evals += (e - s) * self.hvp_per_hess
            L_c, nj = _batch_cholesky_safe_np(H_c)
            self.jitter_count += nj
            L_out[s:e] = L_c
            logdet = 2.0 * np.sum(np.log(np.diagonal(L_c, axis1=1, axis2=2)), axis=1)
            g_val_out[s:e] = lp_cur[s:e] + 0.5 * dx * _LOG_2PI - 0.5 * logdet

        return x_cur, L_out, lp_cur, g_val_out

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
    conditional_family: str = "shared_t",
) -> tuple[np.ndarray, np.ndarray]:
    """Sample x_m ~ q(x | theta_m) and return exact normalized log q(x_m | theta_m).

    For quadratic conditionals, q(x | theta) = N(x*(theta), H_xx(theta)^{-1}) is exact.
    For non-Gaussian conditionals, supports:
      - ``"shared_t"``: closed-form defensive mixture
        (1 - alpha) N(x*, H_xx^{-1}) + alpha * t_{df}(x*, scale^2 * H_xx^{-1}).
      - ``"coordwise_t"``: whitened coordinatewise independent Student-t_{df}
        (each whitened coordinate u_j ~ t_{df}(0, scale^2), x = x* + L^{-T} u).

    Uses pre-solve O(d_x) Mahalanobis norm caching ||g||_2^2 before the precision-Cholesky
    triangular solve L^T delta = g, eliminating the O(d_x^2) L^T @ delta matmul
    (backported from numenomics `polished_inla.rs`).
    """
    m, d_x = x_stars.shape
    xs = np.empty((m, d_x), dtype=np.float64)
    log_qx = np.empty(m, dtype=np.float64)

    if is_quadratic_x:
        g = rng.standard_normal((m, d_x))
        for i in range(m):
            # H = L L^T => H^{-1} = L^{-T} L^{-1}; solve L^T delta = g via O(d^2) triangular solve
            z_norm_sq = float(np.dot(g[i], g[i]))
            delta = solve_triangular(L_precs[i], g[i], lower=True, trans="T", check_finite=False)
            xs[i] = x_stars[i] + delta
            logdet_prec = 2.0 * float(np.sum(np.log(np.diag(L_precs[i]))))
            log_qx[i] = -0.5 * d_x * _LOG_2PI + 0.5 * logdet_prec - 0.5 * z_norm_sq
        return xs, log_qx

    if conditional_family == "coordwise_t":
        # Independent whitened 1D Student-t_{df}(0, scale^2) per coordinate:
        # u_j = g_j * scale * sqrt(df / chi2_j), x = x* + L^{-T} u.
        g = rng.standard_normal((m, d_x))
        c2 = rng.chisquare(df=defensive_df, size=(m, d_x))
        u_all = g * (defensive_scale * np.sqrt(defensive_df / c2))
        t1_const = (
            float(gammaln(0.5 * (defensive_df + 1.0)) - gammaln(0.5 * defensive_df))
            - 0.5 * np.log(defensive_df * np.pi)
            - np.log(defensive_scale)
        )
        inv_denom = 1.0 / (defensive_df * defensive_scale * defensive_scale)
        half_df1 = 0.5 * (defensive_df + 1.0)
        for i in range(m):
            L = L_precs[i]
            u_i = u_all[i]
            delta = solve_triangular(L, u_i, lower=True, trans="T", check_finite=False)
            xs[i] = x_stars[i] + delta
            logdet_prec = 2.0 * float(np.sum(np.log(np.diag(L))))
            lp_u = d_x * t1_const - half_df1 * float(np.sum(np.log1p((u_i * u_i) * inv_denom)))
            log_qx[i] = 0.5 * logdet_prec + lp_u
        return xs, log_qx

    # Defensive Gaussian + shared-scale Student-t mixture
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
        # O(d_x) pre-solve Mahalanobis caching: L^T delta = g * mult => ||L^T delta||^2 = ||g||^2 * mult^2
        z_norm_sq = float(np.dot(g[i], g[i]))
        delta = solve_triangular(L, g[i], lower=True, trans="T", check_finite=False)
        if use_t[i]:
            delta = delta * t_mult[i]
            quad = z_norm_sq * float(t_mult[i] * t_mult[i])
        else:
            quad = z_norm_sq
        xs[i] = x_stars[i] + delta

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


def _split_rhat(chains: np.ndarray) -> float:
    """Compute maximum per-coordinate split-Rhat across chains of shape (n_chains, n_steps, dim)."""
    n_chains, n_steps, d = chains.shape
    half = n_steps // 2
    if n_chains < 1 or half < 2:
        return float("nan")
    split = np.concatenate(
        [chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0
    )  # (2 * n_chains, half, d)
    n = half
    chain_means = np.mean(split, axis=1)
    chain_vars = np.var(split, axis=1, ddof=1)
    W = np.mean(chain_vars, axis=0)
    B = n * np.var(chain_means, axis=0, ddof=1)
    var_plus = ((n - 1.0) / n) * W + (1.0 / n) * B
    rhats = np.empty(d, dtype=np.float64)
    for j in range(d):
        if W[j] <= 1e-30:
            rhats[j] = float("inf") if B[j] > 1e-30 else 1.0
        else:
            rhats[j] = float(np.sqrt(var_plus[j] / W[j]))
    return float(np.max(rhats))


def _multi_chain_min_ess(chains: np.ndarray) -> float:
    """Compute minimum per-coordinate multi-chain autocorrelation ESS (Geyer IPS)."""
    m, n, d = chains.shape
    total = m * n
    if n < 4:
        return float(total)
    if m == 1:
        return _chain_min_ess(chains[0])

    ess_list = np.empty(d, dtype=np.float64)
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    lag_div = np.arange(n, 0, -1, dtype=np.float64)
    for j in range(d):
        sub = chains[:, :, j]  # (m, n)
        means = np.mean(sub, axis=1)
        vars_c = np.var(sub, axis=1, ddof=1)
        W = float(np.mean(vars_c))
        B = float(n * np.var(means, ddof=1))
        var_plus = ((n - 1.0) / n) * W + (1.0 / n) * B
        if var_plus <= 1e-30:
            ess_list[j] = 1.0
            continue
        if W <= 1e-30:
            # All chains frozen at distinct constants -> minimal ESS
            ess_list[j] = 1.0
            continue
        acov_sum = np.zeros(n, dtype=np.float64)
        for c in range(m):
            if vars_c[c] <= 1e-30:
                continue
            xc = sub[c] - means[c]
            v_bi = float(np.dot(xc, xc) / n)
            f = np.fft.rfft(xc, n=n_fft)
            acf_c = np.fft.irfft(f * np.conjugate(f), n=n_fft)[:n] / (v_bi * lag_div)
            acov_sum += vars_c[c] * acf_c
        mean_acov = acov_sum / m
        rho_hat = 1.0 - (W - mean_acov) / var_plus
        tau = -1.0
        for k in range(0, (n - 1) // 2):
            pair_sum = float(rho_hat[2 * k] + rho_hat[2 * k + 1])
            if pair_sum <= 0.0:
                break
            tau += 2.0 * pair_sum
        tau = max(tau, 1.0)
        ess_list[j] = float(np.clip(total / tau, 1.0, float(total)))
    return float(np.min(ess_list))


def _should_trigger_imh(
    pareto_k: float,
    ess_ratio: float,
    imh_khat_threshold: float,
    imh_khat_soft: float,
    imh_ess_ratio_floor: float,
) -> bool:
    """Joint Clean-IS certificate gate for triggering IMH fallback.

    Triggers whenever pareto_k >= imh_khat_threshold OR
    (pareto_k >= imh_khat_soft and ess_ratio < imh_ess_ratio_floor).
    """
    if not np.isfinite(pareto_k):
        return False
    return bool(
        (pareto_k >= imh_khat_threshold)
        or (pareto_k >= imh_khat_soft and ess_ratio < imh_ess_ratio_floor)
    )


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
    init_zs: np.ndarray,
    init_log_ws: np.ndarray,
    n_steps: int,
    propose_iid_fn: Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    n_chains: int = 4,
) -> tuple[np.ndarray, float, float, float]:
    """Multi-chain exact Independence Metropolis-Hastings (IMH) using fresh IID draws from frozen q.

    Runs ``n_chains`` independent fresh-IID IMH chains (splitting total budget ``n_steps``
    across chains initialized from independent weighted draws of the diagnostic pool),
    computing both multi-chain autocorrelation ESS and split-Rhat (``imh_max_rhat``) so
    bulk-trapped IMH is immediately surfaced.
    """
    init_zs_arr = np.asarray(init_zs, dtype=np.float64)
    if init_zs_arr.ndim == 1:
        init_zs_arr = np.broadcast_to(init_zs_arr[None, :], (n_chains, init_zs_arr.shape[0])).copy()
    init_lws_arr = np.asarray(init_log_ws, dtype=np.float64)
    if init_lws_arr.ndim == 0:
        init_lws_arr = np.full(n_chains, float(init_lws_arr), dtype=np.float64)

    n_c = int(init_zs_arr.shape[0])
    d = int(init_zs_arr.shape[1])
    steps_per_chain = max(4, int(n_steps) // max(n_c, 1))
    total_steps = n_c * steps_per_chain

    z_cand_all, log_w_cand_all = propose_iid_fn(total_steps, rng)
    z_cand = z_cand_all.reshape(n_c, steps_per_chain, d)
    log_w_cand = log_w_cand_all.reshape(n_c, steps_per_chain)

    chains = np.empty((n_c, steps_per_chain, d), dtype=np.float64)
    accepts = 0
    for c in range(n_c):
        cur_z = init_zs_arr[c].copy()
        cur_lw = float(init_lws_arr[c])
        for t in range(steps_per_chain):
            cand_lw = float(log_w_cand[c, t])
            if np.isneginf(cand_lw):
                accepted = False
            elif np.isneginf(cur_lw):
                accepted = True
            else:
                log_alpha = cand_lw - cur_lw
                accepted = (log_alpha >= 0.0) or (np.log(rng.random()) < log_alpha)
            if accepted:
                cur_z = z_cand[c, t]
                cur_lw = cand_lw
                accepts += 1
            chains[c, t] = cur_z

    acc_rate = float(accepts / max(total_steps, 1))
    imh_min_ess = _multi_chain_min_ess(chains)
    imh_max_rhat = _split_rhat(chains)
    pooled = chains.reshape(total_steps, d)
    return pooled, acc_rate, imh_min_ess, imh_max_rhat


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


def _run_laplace_nuts_escalation(
    log_prob: Callable[[jax.Array], jax.Array],
    init_zs: np.ndarray,
    inv_mass_diag: np.ndarray,
    n_steps: int,
    rng: np.random.Generator,
    counts: EvalCounts,
    n_warmup: int = 120,
) -> tuple[np.ndarray, float, float, float]:
    """Harlequin #102-style Laplace-preconditioned NUTS escalation.

    Warm-starts ``n_chains`` parallel BlackJAX NUTS chains from weighted draws of the
    diagnostic IS pool using the Laplace/IS-pool diagonal inverse mass matrix and a
    short dual-averaging step-size adaptation (``n_warmup`` steps) followed by
    ``steps_per_chain`` sampling steps. All gradient evaluations are added to ``counts``.
    """
    import blackjax

    init_arr = np.asarray(init_zs, dtype=np.float64)
    n_c, d = init_arr.shape
    steps_per_chain = max(32, int(n_steps) // max(n_c, 1))
    imm = jnp.asarray(np.clip(inv_mass_diag, 1e-4, 1e4), dtype=jnp.float64)
    seed_int = int(rng.integers(0, 2**31 - 1))
    key = jax.random.PRNGKey(seed_int)
    k_warm, k_run = jax.random.split(key, 2)
    warm_keys = jax.random.split(k_warm, n_c)
    run_keys = jax.random.split(k_run, n_c)
    init_j = jnp.asarray(init_arr, dtype=jnp.float64)

    da_init, da_update, da_final = blackjax.adaptation.step_size.dual_averaging_adaptation(
        target=0.80
    )

    def _run_chain(pos0, kw, kr):
        state0 = blackjax.nuts.init(pos0, log_prob)
        da_state0 = da_init(jnp.asarray(0.1, dtype=jnp.float64))

        def _warm_step(carry, k):
            st, da_st = carry
            eps = jnp.exp(da_st.log_step_size)
            st_next, info = blackjax.nuts.build_kernel()(
                k, st, log_prob, eps, imm
            )
            da_next = da_update(da_st, info.acceptance_rate)
            return (st_next, da_next), info.num_integration_steps

        (st_warm, da_fin), warm_steps = jax.lax.scan(
            _warm_step, (state0, da_state0), jax.random.split(kw, n_warmup)
        )
        eps_final = da_final(da_fin)
        kernel = blackjax.nuts(log_prob, step_size=eps_final, inverse_mass_matrix=imm).step

        def _samp_step(st, k):
            st_next, info = kernel(k, st)
            return st_next, (st_next.position, info.num_integration_steps, info.acceptance_rate)

        _, (pos_seq, samp_steps, acc_seq) = jax.lax.scan(
            _samp_step, st_warm, jax.random.split(kr, steps_per_chain)
        )
        return pos_seq, jnp.sum(warm_steps), jnp.sum(samp_steps), jnp.mean(acc_seq)

    chains_j, warm_s, samp_s, acc_means = jax.vmap(_run_chain)(init_j, warm_keys, run_keys)
    chains_j.block_until_ready()

    total_grad = int(jnp.sum(warm_s) + jnp.sum(samp_s) + n_c)
    counts.grad_evals += total_grad
    chains = np.asarray(chains_j, dtype=np.float64)
    acc_rate = float(np.mean(np.asarray(acc_means, dtype=np.float64)))
    min_ess = _multi_chain_min_ess(chains)
    max_rhat = _split_rhat(chains)
    pooled = chains.reshape(-1, d)
    return pooled, acc_rate, min_ess, max_rhat


def run_polished_inla(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    seed: int = 0,
    n_pilot: int = 128,
    n_samples: int = 1024,
    max_theta_dim: int = 8,
    use_stein_cv: bool = True,
    imh_khat_threshold: float = 0.7,
    imh_khat_soft: float = 0.50,
    imh_ess_ratio_floor: float = 0.05,
    n_imh_chains: int = 4,
    partition: PartitionResult | None = None,
    init: np.ndarray | None = None,
    use_qmc: bool = True,
    conditional_family: str = "shared_t",
    fallback_mode: str = "laplace_nuts",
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
            log_prob,
            dim,
            part,
            rng,
            counts,
            n_pilot,
            n_samples,
            use_stein_cv,
            imh_khat_threshold,
            t0,
            use_qmc=use_qmc,
            imh_khat_soft=imh_khat_soft,
            imh_ess_ratio_floor=imh_ess_ratio_floor,
            n_imh_chains=n_imh_chains,
        )

    # 2. Phase-1 automatic sparsity detection & star coloring of H_xx, then build engine
    t_idx = jnp.asarray(part.theta_idx, dtype=jnp.int64)
    l_idx = jnp.asarray(part.x_idx, dtype=jnp.int64)

    def _logp_x_probe(th: jax.Array, x: jax.Array) -> jax.Array:
        z = jnp.zeros(dim, dtype=jnp.float64).at[t_idx].set(th).at[l_idx].set(x)
        return log_prob(z)

    th0 = part.z_ref[part.theta_idx]
    x0 = part.z_ref[part.x_idx]
    coloring = detect_hessian_sparsity_and_color(_logp_x_probe, th0, x0, rng, counts)

    engine = _ConditionalLaplaceEngine(
        log_prob=log_prob,
        dim=dim,
        theta_idx=part.theta_idx,
        x_idx=part.x_idx,
        is_quadratic_x=part.is_quadratic_x,
        coloring=coloring,
    )

    # 3. Marginal mode optimization of g(theta) & frozen two-stage defensive q(theta)
    th_hat, x_hat, cov_g, _ = _optimize_marginal_g(engine, th0, x0, counts)
    q_theta, x_warm, _ = _build_frozen_theta_proposal(
        engine, th_hat, x_hat, cov_g, rng, counts, n_pilot=n_pilot
    )

    # 4. Execution batch from FROZEN joint proposal q(theta, x) = q(theta) q(x | theta)
    th_draws = q_theta.sample(n_samples, rng, use_qmc=use_qmc)
    log_q_theta = q_theta.logpdf(th_draws)
    x_stars, L_precs, _, _ = engine.eval_batch(th_draws, x_warm, counts)
    x_draws, log_q_x = _sample_and_logpdf_conditional_x(
        x_stars, L_precs, part.is_quadratic_x, rng, conditional_family=conditional_family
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
    ess_ratio_is = ess_is / float(n_samples)
    imh_triggered = _should_trigger_imh(
        pareto_k, ess_ratio_is, imh_khat_threshold, imh_khat_soft, imh_ess_ratio_floor
    )
    imh_acc: float | None = None
    imh_max_rhat: float | None = None

    if imh_triggered:
        # Warm-start n_imh_chains independent chains from the diagnostic pool
        init_indices = rng.choice(n_samples, size=n_imh_chains, replace=True, p=w_raw)

        if fallback_mode == "laplace_nuts":
            # Harlequin #102-style Laplace-preconditioned NUTS escalation
            pool_mean = np.sum(w_psis[:, None] * z_draws, axis=0)
            pool_var = np.sum(w_psis[:, None] * (z_draws - pool_mean[None, :]) ** 2, axis=0)
            imh_draws, imh_acc, ess_out, imh_max_rhat = _run_laplace_nuts_escalation(
                log_prob,
                z_draws[init_indices],
                pool_var,
                n_samples,
                rng,
                counts,
            )
        else:
            def _propose_iid_joint(n_prop: int, rng_prop: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
                th_p = q_theta.sample(n_prop, rng_prop, use_qmc=False)
                lq_th_p = q_theta.logpdf(th_p)
                xs_p, Lp_p, _, _ = engine.eval_batch(th_p, x_warm, counts)
                x_p, lq_x_p = _sample_and_logpdf_conditional_x(
                    xs_p, Lp_p, part.is_quadratic_x, rng_prop, conditional_family=conditional_family
                )
                z_p = engine.assemble_batch(th_p, x_p)
                lp_p = engine.batch_logp(z_p, counts)
                lw_p = _validate_importance_log_weights(z_p, lp_p, lq_th_p + lq_x_p)
                return z_p, lw_p

            imh_draws, imh_acc, ess_out, imh_max_rhat = _run_imh_fallback(
                z_draws[init_indices],
                log_w[init_indices],
                n_samples,
                _propose_iid_joint,
                rng,
                n_chains=n_imh_chains,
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
        chromatic_number=engine.chromatic_number,
        used_sparse_hessian=engine.used_sparse_hessian,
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
        imh_max_rhat=imh_max_rhat,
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
            log_prob,
            dim,
            part,
            rng,
            counts,
            n_pilot,
            n_samples,
            False,
            1e9,
            t0,
            imh_khat_soft=1e9,
            imh_ess_ratio_floor=0.0,
        )

    t_idx = jnp.asarray(part.theta_idx, dtype=jnp.int64)
    l_idx = jnp.asarray(part.x_idx, dtype=jnp.int64)

    def _logp_x_probe(th: jax.Array, x: jax.Array) -> jax.Array:
        z = jnp.zeros(dim, dtype=jnp.float64).at[t_idx].set(th).at[l_idx].set(x)
        return log_prob(z)

    th0 = part.z_ref[part.theta_idx]
    x0 = part.z_ref[part.x_idx]
    coloring = detect_hessian_sparsity_and_color(_logp_x_probe, th0, x0, rng, counts)

    engine = _ConditionalLaplaceEngine(
        log_prob=log_prob,
        dim=dim,
        theta_idx=part.theta_idx,
        x_idx=part.x_idx,
        is_quadratic_x=part.is_quadratic_x,
        coloring=coloring,
    )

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
        chromatic_number=engine.chromatic_number,
        used_sparse_hessian=engine.used_sparse_hessian,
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
    imh_khat_soft: float = 0.50,
    imh_ess_ratio_floor: float = 0.05,
    n_imh_chains: int = 4,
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

    ess_ratio_is = ess_is / float(n_samples)
    imh_triggered = _should_trigger_imh(
        pareto_k, ess_ratio_is, imh_khat_threshold, imh_khat_soft, imh_ess_ratio_floor
    )
    imh_acc: float | None = None
    imh_max_rhat: float | None = None

    if imh_triggered:
        init_indices = rng.choice(n_samples, size=n_imh_chains, replace=True, p=w_raw)

        def _propose_iid_theta(n_prop: int, rng_prop: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            z_p = q_frozen.sample(n_prop, rng_prop, use_qmc=False)
            lq_p = q_frozen.logpdf(z_p)
            lp_p = np.asarray(lp_batch(jnp.asarray(z_p, dtype=jnp.float64)), dtype=np.float64)
            counts.logp_evals += n_prop
            lw_p = _validate_importance_log_weights(z_p, lp_p, lq_p)
            return z_p, lw_p

        imh_draws, imh_acc, ess_out, imh_max_rhat = _run_imh_fallback(
            z_draws[init_indices],
            log_w[init_indices],
            n_samples,
            _propose_iid_theta,
            rng,
            n_chains=n_imh_chains,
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
        chromatic_number=0,
        used_sparse_hessian=False,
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
        imh_max_rhat=imh_max_rhat,
    )
