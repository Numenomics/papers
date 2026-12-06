"""Bayes-AFL: Coverage-Guided Adversarial Fuzzing for Bayesian Inference.

Key components:
  1. Constructive Pushforward Diffeomorphism AST (Tier A) with exact analytical
     forward, inverse, log-density, exact gradients, and exact i.i.d. sampling.
  2. Exact Latent-Space Mode-Weight TVD via soft Bayes responsibilities.
  3. Red Hygiene checks and Oracle Solvability Gate.
  4. Fast vectorized inference solvers (Local HMC, Laplace/Pathfinder IS,
     Tempered SMC, and BayesSort Gen-1 / Gen-2 / Gen-3 adaptive routers) with
     standard diagnostics (rank-normalized split R-hat, PSIS Pareto k-hat, ESS).
  5. Diagnostic-Bitmap Coverage-Guided Fuzzer with silent-failure-margin
     energy scheduling, 8 structured AST mutation operators, and Delta-Shrinking.
  6. Tier B realistic applied Bayesian model suite (6 models) for transfer validation.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

# Add harlequin root so shared.metrics and shared.targets import cleanly.
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
HARLEQUIN_ROOT = WORKSPACE_ROOT / "harlequin"
if HARLEQUIN_ROOT.exists() and str(HARLEQUIN_ROOT) not in sys.path:
    sys.path.insert(0, str(HARLEQUIN_ROOT))

from shared.metrics import (  # noqa: E402
    energy_distance,
    is_ess,
    sliced_wasserstein_distance,
)


def pareto_khat(log_weights: np.ndarray) -> float:
    """Offset-invariant PSIS Pareto shape k_hat (Zhang & Stephens 2009 grid-averaged fit).

    Centers log-weights before testing near-uniformity with an explicit absolute
    tolerance (atol=1e-12, rtol=0), so arbitrary additive log offsets leave k_hat
    strictly invariant. Returns +inf on non-finite weights or degenerate tails (<5
    positive excesses).
    """
    lw = np.asarray(log_weights, dtype=np.float64).ravel()
    if lw.size < 20:
        raise ValueError("pareto_khat requires at least 20 log-weights.")
    if not np.all(np.isfinite(lw)):
        return float("inf")

    lw = lw - np.max(lw)
    if float(np.max(np.abs(lw))) <= 1e-12:
        return 0.0

    w = np.exp(lw)
    w_sorted = np.sort(w)
    s = len(w_sorted)

    m_tail = min(int(np.ceil(3.0 * np.sqrt(s))), s // 5)
    m_tail = max(m_tail, 5)
    cutoff_idx = s - m_tail - 1
    u = w_sorted[cutoff_idx]
    x = w_sorted[cutoff_idx + 1 :] - u

    x = x[x > 0.0]
    n = len(x)
    if n < 5:
        return float("inf")

    m_grid = 30 + int(np.floor(np.sqrt(n)))
    q25 = x[max(0, int(np.floor(n / 4.0 + 0.5)) - 1)]
    if q25 <= 1e-15:
        q25 = float(np.mean(x))

    j = np.arange(1, m_grid + 1, dtype=np.float64)
    theta = (1.0 / x[-1]) + (1.0 - np.sqrt(m_grid / (j - 0.5))) / (3.0 * q25)

    prod = np.clip(1.0 - theta[:, None] * x[None, :], 1e-15, None)
    k_zs = -np.mean(np.log(prod), axis=1)

    valid = np.abs(k_zs) > 1e-12
    log_lik = np.full(m_grid, -np.inf, dtype=np.float64)
    log_lik[valid] = n * (np.log(theta[valid] / k_zs[valid]) + k_zs[valid] - 1.0)
    if not np.any(np.isfinite(log_lik)):
        return 0.0

    log_lik -= np.max(log_lik)
    weights = np.exp(log_lik)
    weights /= np.sum(weights)

    return float(-np.sum(weights * k_zs))

# ---------------------------------------------------------------------------
# Constants & Grammar Bounds
# ---------------------------------------------------------------------------

SOLVABLE_E_TRUE_MAX = 0.35
MAX_GRAD_NORM_P99 = 500.0
MIN_COV_EIG = 1e-4
MAX_COV_EIG = 1e4

FUNNEL_ALPHA_MAX = 1.15
ROSEN_ALPHA_MAX = 0.50
SINH_SKEW_MAX = 1.25
SINH_TAIL_LO, SINH_TAIL_HI = 0.55, 1.85
PINCH_ALPHA_MAX = 0.65
SCALE_LO, SCALE_HI = 0.20, 2.50
MEAN_CLIP = 4.50
MAX_WARPS = 5

SILENT_RHAT_MAX = 1.05
SILENT_KHAT_MAX = 0.50
SILENT_ERR_MIN = 0.25


# ---------------------------------------------------------------------------
# Diagnostics: Rank-Normalized Split R-hat (Vehtari et al. 2021)
# ---------------------------------------------------------------------------


def rank_split_rhat(chains: np.ndarray) -> float:
    """Compute maximum rank-normalized split R-hat across dimensions.

    Parameters
    ----------
    chains : ndarray of shape (C, N, D)
    """
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, N, D), got {arr.shape}")
    c, n, d = arr.shape
    half = n // 2
    if c < 2 or half < 4:
        return float("nan")
    split = np.concatenate([arr[:, :half, :], arr[:, half : 2 * half, :]], axis=0)
    m = split.shape[0]
    total = m * half

    rhats = np.ones(d, dtype=np.float64)
    for j in range(d):
        vals = split[:, :, j].ravel()
        if not np.all(np.isfinite(vals)) or np.std(vals) < 1e-12:
            rhats[j] = 1.0 if np.all(np.isfinite(vals)) else float("inf")
            continue
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(total, dtype=np.float64)
        ranks[order] = np.arange(1, total + 1, dtype=np.float64)
        z = norm.ppf((ranks - 0.375) / (total + 0.25)).reshape(m, half)

        chain_means = np.mean(z, axis=1)
        chain_vars = np.var(z, axis=1, ddof=1)
        w = float(np.mean(chain_vars))
        b = float(half * np.var(chain_means, ddof=1))
        if w < 1e-15:
            rhats[j] = 1.0
        else:
            var_plus = ((half - 1.0) / half) * w + b / half
            rhats[j] = float(np.sqrt(max(var_plus / w, 1.0)))
    return float(np.max(rhats))


# ---------------------------------------------------------------------------
# 1. Constructive Pushforward Diffeomorphism AST (Tier A)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MixBase:
    """Base mixture distribution ('normal' or 'student_t') in R^D."""

    kind: str  # "normal" | "student_t"
    weights: np.ndarray  # (K,)
    means: np.ndarray  # (K, D)
    scales: np.ndarray  # (K, D)
    df: float = 5.0

    @property
    def dim(self) -> int:
        return int(self.means.shape[1])

    @property
    def n_components(self) -> int:
        return int(self.means.shape[0])

    def _component_log_prob_batch(self, z: np.ndarray) -> np.ndarray:
        """Return (N, K) component log densities."""
        z2 = np.atleast_2d(np.asarray(z, dtype=np.float64))
        diff = (z2[:, None, :] - self.means[None, :, :]) / self.scales[None, :, :]
        if self.kind == "normal":
            lp = -0.5 * np.sum(diff**2, axis=-1) - np.sum(
                np.log(self.scales) + 0.5 * np.log(2.0 * np.pi), axis=-1
            )[None, :]
        elif self.kind == "student_t":
            nu = float(self.df)
            c = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(nu * np.pi)
            lp_1d = c - np.log(self.scales)[None, :, :] - 0.5 * (nu + 1.0) * np.log1p(
                (diff**2) / nu
            )
            lp = np.sum(lp_1d, axis=-1)
        else:
            raise ValueError(f"Unknown MixBase kind: {self.kind}")
        return lp

    def log_prob_and_grad_batch(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact batched log_prob (N,) and grad_z log_prob (N, D)."""
        z2 = np.atleast_2d(np.asarray(z, dtype=np.float64))
        log_w = np.log(self.weights)[None, :]
        comp_lp = self._component_log_prob_batch(z2)  # (N, K)
        joint = log_w + comp_lp
        lp = logsumexp(joint, axis=-1)  # (N,)
        resp = np.exp(joint - lp[:, None])  # (N, K)

        diff = (z2[:, None, :] - self.means[None, :, :]) / self.scales[None, :, :]
        if self.kind == "normal":
            comp_grad = -diff / self.scales[None, :, :]
        elif self.kind == "student_t":
            nu = float(self.df)
            comp_grad = -((nu + 1.0) * diff) / ((nu + diff**2) * self.scales[None, :, :])
        else:
            raise ValueError(f"Unknown MixBase kind: {self.kind}")

        grad = np.sum(resp[:, :, None] * comp_grad, axis=1)  # (N, D)
        return lp, grad

    def responsibilities_batch(self, z: np.ndarray) -> np.ndarray:
        """Exact posterior component membership probabilities of shape (N, K)."""
        z2 = np.atleast_2d(np.asarray(z, dtype=np.float64))
        joint = np.log(self.weights)[None, :] + self._component_log_prob_batch(z2)
        return np.exp(joint - logsumexp(joint, axis=-1, keepdims=True))

    def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
        comp_idx = rng.choice(self.n_components, size=n, p=self.weights)
        means = self.means[comp_idx]
        scales = self.scales[comp_idx]
        eps = rng.standard_normal((n, self.dim))
        if self.kind == "student_t":
            nu = float(self.df)
            chi2 = rng.chisquare(nu, size=(n, self.dim))
            eps = eps / np.sqrt(chi2 / nu)
        return means + scales * eps


@dataclass(frozen=True)
class FunnelWarp:
    """Smoothly capped Neal's funnel warp along a single conditioning axis."""

    axis: int = 0
    alpha: float = 0.5

    def forward_and_log_det_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = x.shape[1]
        ax = int(self.axis) % d
        xa = x[:, ax]
        s = 3.5 * np.tanh(xa / 3.5)
        log_scale = 0.5 * self.alpha * s
        scale = np.exp(log_scale)
        y = x * scale[:, None]
        y[:, ax] = xa
        return y, (d - 1) * log_scale

    def inverse_with_vjp_batch(
        self, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
        d = y.shape[1]
        ax = int(self.axis) % d
        ya = y[:, ax]
        t = np.tanh(ya / 3.5)
        s = 3.5 * t
        ds_dya = 1.0 - t**2
        dls_dya = 0.5 * self.alpha * ds_dya
        log_scale = 0.5 * self.alpha * s
        inv_scale = np.exp(-log_scale)
        x = y * inv_scale[:, None]
        x[:, ax] = ya
        ld_fwd = (d - 1) * log_scale

        def pullback(gx: np.ndarray, g_ld: np.ndarray) -> np.ndarray:
            # x_j = y_j * exp(-log_scale(y_a)) for j != a; x_a = y_a
            # dx_j / dy_a = -x_j * dls_dya
            gy = gx * inv_scale[:, None]
            cross = -np.sum(gx * x, axis=1) + gx[:, ax] * ya
            gy[:, ax] = gx[:, ax] + cross * dls_dya + g_ld * (d - 1) * dls_dya
            return gy

        return x, ld_fwd, pullback


@dataclass(frozen=True)
class RosenbrockShear:
    """Volume-preserving quadratic shear along a conditioning axis."""

    axis: int = 0
    alpha: float = 0.25
    offset: float = 1.0

    def forward_and_log_det_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = x.shape[1]
        ax = int(self.axis) % d
        xa = x[:, ax]
        shift = self.alpha * (xa**2 - self.offset)
        y = x + shift[:, None]
        y[:, ax] = xa
        return y, np.zeros(len(x), dtype=np.float64)

    def inverse_with_vjp_batch(
        self, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
        d = y.shape[1]
        ax = int(self.axis) % d
        ya = y[:, ax]
        shift = self.alpha * (ya**2 - self.offset)
        x = y - shift[:, None]
        x[:, ax] = ya
        ld_fwd = np.zeros(len(y), dtype=np.float64)

        def pullback(gx: np.ndarray, g_ld: np.ndarray) -> np.ndarray:
            gy = gx.copy()
            sum_other = np.sum(gx, axis=1) - gx[:, ax]
            gy[:, ax] = gx[:, ax] - 2.0 * self.alpha * ya * sum_other
            return gy

        return x, ld_fwd, pullback


@dataclass(frozen=True)
class SinhArcsinh:
    """Elementwise sinh-arcsinh skew and tail-weight diffeomorphism."""

    skew: np.ndarray  # (D,)
    tail: np.ndarray  # (D,), > 0

    def forward_and_log_det_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        skew = np.asarray(self.skew, dtype=np.float64)[None, :]
        tail = np.asarray(self.tail, dtype=np.float64)[None, :]
        u = tail * np.arcsinh(x) + skew
        y = np.sinh(u)
        ld = np.sum(np.log(np.cosh(u)) + np.log(tail) - 0.5 * np.log1p(x**2), axis=1)
        return y, ld

    def inverse_with_vjp_batch(
        self, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
        skew = np.asarray(self.skew, dtype=np.float64)[None, :]
        tail = np.asarray(self.tail, dtype=np.float64)[None, :]
        u = np.arcsinh(y)
        a = (u - skew) / tail
        x = np.sinh(a)
        cosh_a = np.cosh(a)
        cosh_u = np.cosh(u)  # sqrt(1 + y^2)
        ld_fwd = np.sum(np.log(cosh_u) + np.log(tail) - np.log(cosh_a), axis=1)
        # dx/dy = cosh(a) / (tail * cosh(u))
        dx_dy = cosh_a / (tail * cosh_u)
        # d(ld_fwd)/dy = (tanh(u) - tanh(a) / tail) / cosh(u)
        dld_dy = (np.tanh(u) - np.tanh(a) / tail) / cosh_u

        def pullback(gx: np.ndarray, g_ld: np.ndarray) -> np.ndarray:
            return gx * dx_dy + g_ld[:, None] * dld_dy

        return x, ld_fwd, pullback


@dataclass(frozen=True)
class PlanarPinch:
    """Invertible rank-1 planar diffeomorphism y = x + alpha * tanh(u^T x + bias) * u."""

    direction: np.ndarray  # (D,)
    alpha: float = 0.4
    bias: float = 0.0

    def _unit_dir(self) -> np.ndarray:
        u = np.asarray(self.direction, dtype=np.float64)
        nrm = float(np.linalg.norm(u))
        if not np.isfinite(nrm) or nrm <= 0.0:
            raise ValueError("PlanarPinch direction must be a finite nonzero vector.")
        return u / nrm

    def forward_and_log_det_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = self._unit_dir()
        s = x @ u
        t = np.tanh(s + self.bias)
        y = x + (self.alpha * t)[:, None] * u[None, :]
        ld = np.log1p(self.alpha * (1.0 - t**2))
        return y, ld

    def inverse_with_vjp_batch(
        self, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
        u = self._unit_dir()
        s_y = y @ u
        s_x = s_y.copy()
        for _ in range(8):
            t = np.tanh(s_x + self.bias)
            f = s_x + self.alpha * t - s_y
            df = 1.0 + self.alpha * (1.0 - t**2)
            s_x = s_x - f / df
        t_x = np.tanh(s_x + self.bias)
        sech2 = 1.0 - t_x**2
        df_x = 1.0 + self.alpha * sech2
        x = y - (s_y - s_x)[:, None] * u[None, :]
        ld_fwd = np.log(df_x)

        # ds_x / ds_y = 1 / df_x
        # d(ld_fwd)/ds_y = (-2 * alpha * t_x * sech2 / df_x) * (1 / df_x)
        dsx_dsy = 1.0 / df_x
        dld_dsy = (-2.0 * self.alpha * t_x * sech2) / (df_x**2)

        def pullback(gx: np.ndarray, g_ld: np.ndarray) -> np.ndarray:
            # x = y + (s_x(u^T y) - u^T y) u
            # dx/dy = I + (dsx_dsy - 1) u u^T
            gx_dot_u = gx @ u
            coeff = gx_dot_u * (dsx_dsy - 1.0) + g_ld * dld_dsy
            return gx + coeff[:, None] * u[None, :]

        return x, ld_fwd, pullback


@dataclass(frozen=True)
class OrthogonalMix:
    """Rigid orthogonal rotation/reflection + optional shift: y = x @ Q^T + shift."""

    matrix: np.ndarray  # (D, D)
    shift: np.ndarray | None = None

    def forward_and_log_det_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(self.matrix, dtype=np.float64)
        y = x @ q.T
        if self.shift is not None:
            y = y + np.asarray(self.shift, dtype=np.float64)[None, :]
        return y, np.zeros(len(x), dtype=np.float64)

    def inverse_with_vjp_batch(
        self, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
        q = np.asarray(self.matrix, dtype=np.float64)
        yr = y if self.shift is None else (y - np.asarray(self.shift, dtype=np.float64)[None, :])
        x = yr @ q
        ld_fwd = np.zeros(len(y), dtype=np.float64)

        def pullback(gx: np.ndarray, g_ld: np.ndarray) -> np.ndarray:
            return gx @ q.T

        return x, ld_fwd, pullback


def _softplus_np(v: np.ndarray) -> np.ndarray:
    return np.maximum(v, 0.0) + np.log1p(np.exp(-np.abs(v)))


def _sigmoid_np(v: np.ndarray) -> np.ndarray:
    return np.where(v >= 0.0, 1.0 / (1.0 + np.exp(-v)), np.exp(v) / (1.0 + np.exp(v)))


def _corr_cholesky(dim: int, rho: float, corr_type: str = "ar1") -> tuple[np.ndarray, np.ndarray, float]:
    """Return (L, L_inv, log_det_L) for an AR(1) or equicorrelated correlation matrix."""
    idx = np.arange(dim)
    if corr_type == "ar1":
        r = float(np.clip(rho, -0.95, 0.95))
        sigma = r ** np.abs(idx[:, None] - idx[None, :])
    elif corr_type == "equicorr":
        lo = -1.0 / max(dim - 1, 1)
        if not (lo < rho < 1.0):
            raise ValueError(
                f"Equicorrelation rho={rho} violates positive-definiteness (-1/(D-1) < rho < 1) for dim={dim}"
            )
        r = float(rho)
        sigma = np.full((dim, dim), r, dtype=np.float64)
        np.fill_diagonal(sigma, 1.0)
    else:
        raise ValueError(f"Unknown corr_type: {corr_type}")
    L = np.linalg.cholesky(sigma)
    L_inv = np.linalg.inv(L)
    log_det_L = float(np.sum(np.log(np.diag(L))))
    return L, L_inv, log_det_L


@dataclass(frozen=True)
class PartiallyCenteredGroupFunnel:
    """Stan-like hierarchical group-scale funnel with partial centering.

    For hyper-location axis a_mu, hyper-log-scale axis a_tau, and group axes G:
        log_sigma(x_{a_tau}) = alpha * cap * tanh(x_{a_tau} / cap) + log_sigma0
        y_j = gamma * x_{a_mu} + exp(log_sigma(x_{a_tau})) * x_j    for j in G
        y_k = x_k                                                    otherwise.
    Globally linearly bounded with asymptotic growth exponent p(T_k) = 1.0.
    """

    mu_axis: int
    tau_axis: int
    group_axes: tuple[int, ...]
    alpha: float = 0.75
    gamma: float = 0.65
    log_sigma0: float = 0.0
    cap: float = 3.5

    def _validated_axes(self, dim: int) -> tuple[int, int, np.ndarray]:
        a_mu = int(self.mu_axis) % dim
        a_tau = int(self.tau_axis) % dim
        if a_mu == a_tau:
            a_tau = (a_mu + 1) % dim
        g = tuple(sorted({int(ax) % dim for ax in self.group_axes} - {a_mu, a_tau}))
        if not g:
            g = tuple(ax for ax in range(dim) if ax not in (a_mu, a_tau))
        return a_mu, a_tau, np.asarray(g, dtype=np.int64)

    def forward_and_log_det_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x2 = np.atleast_2d(np.asarray(x, dtype=np.float64))
        d = x2.shape[1]
        a_mu, a_tau, g_idx = self._validated_axes(d)
        c = float(self.cap)
        s = c * np.tanh(x2[:, a_tau] / c)
        log_sig = float(self.alpha) * s + float(self.log_sigma0)
        sig = np.exp(log_sig)
        y = x2.copy()
        y[:, g_idx] = float(self.gamma) * x2[:, a_mu : a_mu + 1] + sig[:, None] * x2[:, g_idx]
        ld = float(len(g_idx)) * log_sig
        return y, ld

    def inverse_with_vjp_batch(
        self, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
        y2 = np.atleast_2d(np.asarray(y, dtype=np.float64))
        d = y2.shape[1]
        a_mu, a_tau, g_idx = self._validated_axes(d)
        c = float(self.cap)
        t = np.tanh(y2[:, a_tau] / c)
        s = c * t
        dls_dtau = float(self.alpha) * (1.0 - t**2)
        log_sig = float(self.alpha) * s + float(self.log_sigma0)
        inv_sig = np.exp(-log_sig)
        x = y2.copy()
        x[:, g_idx] = inv_sig[:, None] * (y2[:, g_idx] - float(self.gamma) * y2[:, a_mu : a_mu + 1])
        ld_fwd = float(len(g_idx)) * log_sig
        gamma = float(self.gamma)
        n_g = float(len(g_idx))

        def pullback(gx: np.ndarray, g_ld: np.ndarray) -> np.ndarray:
            gy = gx.copy()
            gx_g = gx[:, g_idx]
            gy[:, g_idx] = gx_g * inv_sig[:, None]
            gy[:, a_mu] = gx[:, a_mu] - gamma * inv_sig * np.sum(gx_g, axis=1)
            cross = -np.sum(gx_g * x[:, g_idx], axis=1)
            gy[:, a_tau] = gx[:, a_tau] + dls_dtau * (cross + n_g * g_ld)
            return gy

        return x, ld_fwd, pullback


@dataclass(frozen=True)
class LocalGlobalHorseshoeWarp:
    """Regularized Horseshoe local-global shrinkage warp (Piironen & Vehtari 2017).

    Partition coordinates into global log-scale a_tau, and M pairs (a_lam_m, a_beta_m):
        u_tau = alpha_tau * cap * tanh(x_{a_tau} / cap) + shift_tau
        u_lam_m = alpha_lam * cap * tanh(x_{a_lam_m} / cap)
        u_m = u_tau + u_lam_m
        log_tilde_sigma_m = u_m - 0.5 * softplus(2 * (u_m - log_slab))
        y_{a_beta_m} = exp(log_tilde_sigma_m) * x_{a_beta_m}
    Globally linearly bounded with asymptotic growth exponent p(T_k) = 1.0.
    """

    tau_axis: int
    local_axes: tuple[int, ...]
    beta_axes: tuple[int, ...]
    alpha_tau: float = 0.85
    alpha_lam: float = 0.85
    log_slab: float = 1.2
    shift_tau: float = -0.6
    cap: float = 3.5

    def _validated_axes(self, dim: int) -> tuple[int, np.ndarray, np.ndarray]:
        a_tau = int(self.tau_axis) % dim
        used = {a_tau}
        lams: list[int] = []
        betas: list[int] = []
        for la, ba in zip(self.local_axes, self.beta_axes):
            li = int(la) % dim
            bi = int(ba) % dim
            if li not in used and bi not in used and li != bi:
                used.add(li)
                used.add(bi)
                lams.append(li)
                betas.append(bi)
        if not lams:
            rem = [i for i in range(dim) if i != a_tau]
            m = len(rem) // 2
            lams = rem[:m]
            betas = rem[m : 2 * m]
        return a_tau, np.asarray(lams, dtype=np.int64), np.asarray(betas, dtype=np.int64)

    def forward_and_log_det_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x2 = np.atleast_2d(np.asarray(x, dtype=np.float64))
        d = x2.shape[1]
        a_tau, l_idx, b_idx = self._validated_axes(d)
        if len(l_idx) == 0:
            return x2.copy(), np.zeros(len(x2), dtype=np.float64)
        c = float(self.cap)
        u_tau = float(self.alpha_tau) * c * np.tanh(x2[:, a_tau : a_tau + 1] / c) + float(self.shift_tau)
        u_lam = float(self.alpha_lam) * c * np.tanh(x2[:, l_idx] / c)
        u = u_tau + u_lam
        v = 2.0 * (u - float(self.log_slab))
        log_sig = u - 0.5 * _softplus_np(v)
        y = x2.copy()
        y[:, b_idx] = np.exp(log_sig) * x2[:, b_idx]
        ld = np.sum(log_sig, axis=1)
        return y, ld

    def inverse_with_vjp_batch(
        self, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
        y2 = np.atleast_2d(np.asarray(y, dtype=np.float64))
        d = y2.shape[1]
        a_tau, l_idx, b_idx = self._validated_axes(d)
        if len(l_idx) == 0:
            return y2.copy(), np.zeros(len(y2), dtype=np.float64), lambda gx, g_ld: gx.copy()
        c = float(self.cap)
        t_tau = np.tanh(y2[:, a_tau] / c)
        t_lam = np.tanh(y2[:, l_idx] / c)
        u_tau = float(self.alpha_tau) * c * t_tau[:, None] + float(self.shift_tau)
        u_lam = float(self.alpha_lam) * c * t_lam
        u = u_tau + u_lam
        v = 2.0 * (u - float(self.log_slab))
        log_sig = u - 0.5 * _softplus_np(v)
        inv_sig = np.exp(-log_sig)
        x = y2.copy()
        x[:, b_idx] = y2[:, b_idx] * inv_sig
        ld_fwd = np.sum(log_sig, axis=1)

        r = _sigmoid_np(-v)
        alpha_tau = float(self.alpha_tau)
        alpha_lam = float(self.alpha_lam)
        sech2_tau = 1.0 - t_tau**2
        sech2_lam = 1.0 - t_lam**2

        def pullback(gx: np.ndarray, g_ld: np.ndarray) -> np.ndarray:
            gy = gx.copy()
            gx_b = gx[:, b_idx]
            gy[:, b_idx] = gx_b * inv_sig
            q = (-gx_b * x[:, b_idx] + g_ld[:, None]) * r
            gy[:, l_idx] = gx[:, l_idx] + q * (alpha_lam * sech2_lam)
            gy[:, a_tau] = gx[:, a_tau] + np.sum(q, axis=1) * (alpha_tau * sech2_tau)
            return gy

        return x, ld_fwd, pullback


@dataclass(frozen=True)
class CorrelatedLogisticSkewBlock:
    """Collinear Cholesky correlation + exact invertible smooth barrier-skew map.

    Elementwise bent-linear hyperbola:
        u_j = a_j x_j + b_j (sqrt(x_j^2 + eps^2) - eps),
        a_j = 0.5 * (s_pos_j + s_neg_j),  b_j = 0.5 * (s_pos_j - s_neg_j)
    followed by collinear correlation mixing:
        y = u @ L(rho)^T.
    Globally bi-Lipschitz with asymptotic growth exponent p(T_k) = 1.0.
    """

    skew_pos: np.ndarray  # (D,), > 0
    skew_neg: np.ndarray  # (D,), > 0
    rho: float = 0.75
    eps: float = 0.5
    corr_type: str = "ar1"

    def forward_and_log_det_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x2 = np.atleast_2d(np.asarray(x, dtype=np.float64))
        d = x2.shape[1]
        sp = np.broadcast_to(np.asarray(self.skew_pos, dtype=np.float64), (d,))[None, :]
        sn = np.broadcast_to(np.asarray(self.skew_neg, dtype=np.float64), (d,))[None, :]
        a = 0.5 * (sp + sn)
        b = 0.5 * (sp - sn)
        eps = float(self.eps)
        rx = np.sqrt(x2**2 + eps**2)
        u = a * x2 + b * (rx - eps)
        phi_p = a + b * (x2 / rx)
        L, _, log_det_L = _corr_cholesky(d, self.rho, self.corr_type)
        y = u @ L.T
        ld = np.sum(np.log(phi_p), axis=1) + log_det_L
        return y, ld

    def inverse_with_vjp_batch(
        self, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
        y2 = np.atleast_2d(np.asarray(y, dtype=np.float64))
        d = y2.shape[1]
        sp = np.broadcast_to(np.asarray(self.skew_pos, dtype=np.float64), (d,))[None, :]
        sn = np.broadcast_to(np.asarray(self.skew_neg, dtype=np.float64), (d,))[None, :]
        a = 0.5 * (sp + sn)
        b = 0.5 * (sp - sn)
        p = sp * sn
        eps = float(self.eps)

        _, L_inv, log_det_L = _corr_cholesky(d, self.rho, self.corr_type)
        u = y2 @ L_inv.T
        w = u + b * eps
        rw = np.sqrt(w**2 + p * (eps**2))
        x = (a * w - b * rw) / p
        rx = np.sqrt(x**2 + eps**2)
        phi_p = a + b * (x / rx)
        phi_pp = b * (eps**2) / (rx**3)
        ld_fwd = np.sum(np.log(phi_p), axis=1) + log_det_L

        def pullback(gx: np.ndarray, g_ld: np.ndarray) -> np.ndarray:
            gu = gx / phi_p + g_ld[:, None] * (phi_pp / (phi_p**2))
            return gu @ L_inv

        return x, ld_fwd, pullback


Warp = (
    FunnelWarp
    | RosenbrockShear
    | SinhArcsinh
    | PlanarPinch
    | OrthogonalMix
    | PartiallyCenteredGroupFunnel
    | LocalGlobalHorseshoeWarp
    | CorrelatedLogisticSkewBlock
)


@dataclass(frozen=True)
class PushforwardProgram:
    """Exact invertible pushforward generative model: X = T_K(...T_1(Z)), Z ~ MixBase."""

    base: MixBase
    warps: tuple[Warp, ...] = ()
    name: str = "fuzz_target"
    hidden_log_z: float = 0.0

    @property
    def dim(self) -> int:
        return self.base.dim

    def ast_node_count(self) -> int:
        """Count AST structural nodes: 1 base + K components + number of warps."""
        return 1 + self.base.n_components + len(self.warps)

    def warp_intensity(self) -> float:
        """Total L1 deformation intensity across non-isometric warps."""
        total = 0.0
        for w in self.warps:
            if isinstance(w, FunnelWarp):
                total += abs(float(w.alpha))
            elif isinstance(w, RosenbrockShear):
                total += abs(float(w.alpha))
            elif isinstance(w, SinhArcsinh):
                total += float(np.mean(np.abs(w.skew)) + np.mean(np.abs(w.tail - 1.0)))
            elif isinstance(w, PlanarPinch):
                total += abs(float(w.alpha))
            elif isinstance(w, PartiallyCenteredGroupFunnel):
                total += abs(float(w.alpha)) + abs(float(w.gamma))
            elif isinstance(w, LocalGlobalHorseshoeWarp):
                total += abs(float(w.alpha_tau)) + abs(float(w.alpha_lam))
            elif isinstance(w, CorrelatedLogisticSkewBlock):
                sp = np.asarray(w.skew_pos, dtype=np.float64)
                sn = np.asarray(w.skew_neg, dtype=np.float64)
                total += abs(float(w.rho)) + float(np.mean(np.abs(sp - sn)))
        return float(total)

    def forward_and_log_det_batch(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.atleast_2d(np.asarray(z, dtype=np.float64))
        total_ld = np.zeros(len(x), dtype=np.float64)
        for w in self.warps:
            x, ld = w.forward_and_log_det_batch(x)
            total_ld = total_ld + ld
        return x, total_ld

    def inverse_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.atleast_2d(np.asarray(x, dtype=np.float64))
        total_ld_fwd = np.zeros(len(z), dtype=np.float64)
        for w in reversed(self.warps):
            z, ld_fwd, _ = w.inverse_with_vjp_batch(z)
            total_ld_fwd = total_ld_fwd + ld_fwd
        return z, total_ld_fwd

    def log_prob_and_grad_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact batched log_prob (N,) and analytical gradient (N, D)."""
        z = np.atleast_2d(np.asarray(x, dtype=np.float64))
        pullbacks: list[Callable[[np.ndarray, np.ndarray], np.ndarray]] = []
        total_ld_fwd = np.zeros(len(z), dtype=np.float64)
        for w in reversed(self.warps):
            z, ld_fwd, pb = w.inverse_with_vjp_batch(z)
            total_ld_fwd = total_ld_fwd + ld_fwd
            pullbacks.append(pb)

        lp_z, gz = self.base.log_prob_and_grad_batch(z)
        lp_x = lp_z - total_ld_fwd + self.hidden_log_z

        # Backpropagate through inverse warps: d(lp_z - sum ld_fwd) / dx
        g_cur = gz
        g_ld = -np.ones(len(z), dtype=np.float64)
        for pb in reversed(pullbacks):
            g_cur = pb(g_cur, g_ld)
        return lp_x, g_cur

    def sample_exact(self, rng: np.random.Generator, n: int) -> np.ndarray:
        z = self.base.sample_exact(rng, n)
        x, _ = self.forward_and_log_det_batch(z)
        return x

    def with_random_isometry(self, rng: np.random.Generator) -> PushforwardProgram:
        a = rng.standard_normal((self.dim, self.dim))
        q, r = np.linalg.qr(a)
        signs = np.sign(np.diag(r))
        signs[signs == 0] = 1.0
        q = q * signs[None, :]
        shift = rng.standard_normal(self.dim) * 1.5
        hidden_c = float(rng.uniform(-15.0, 15.0))
        return replace(
            self,
            warps=self.warps + (OrthogonalMix(matrix=q, shift=shift),),
            hidden_log_z=hidden_c,
        )

    def primary_warp_name(self) -> str:
        for w in self.warps:
            if not isinstance(w, OrthogonalMix):
                return type(w).__name__
        return type(self.warps[0]).__name__ if self.warps else "Identity"

    def signature(self) -> str:
        w_names = "+".join(type(w).__name__ for w in self.warps) or "Identity"
        return f"d{self.dim}:{self.base.kind}(M={self.base.n_components}):{w_names}"


def program_to_dict(prog: PushforwardProgram) -> dict[str, Any]:
    """Serialize a PushforwardProgram (base, warps, isometries, hidden_log_z) losslessly."""
    warps_out: list[dict[str, Any]] = []
    for w in prog.warps:
        if isinstance(w, FunnelWarp):
            warps_out.append({"type": "FunnelWarp", "axis": int(w.axis), "alpha": float(w.alpha)})
        elif isinstance(w, RosenbrockShear):
            warps_out.append(
                {
                    "type": "RosenbrockShear",
                    "axis": int(w.axis),
                    "alpha": float(w.alpha),
                    "offset": float(w.offset),
                }
            )
        elif isinstance(w, SinhArcsinh):
            warps_out.append(
                {
                    "type": "SinhArcsinh",
                    "skew": np.asarray(w.skew, dtype=np.float64).tolist(),
                    "tail": np.asarray(w.tail, dtype=np.float64).tolist(),
                }
            )
        elif isinstance(w, PlanarPinch):
            warps_out.append(
                {
                    "type": "PlanarPinch",
                    "direction": np.asarray(w.direction, dtype=np.float64).tolist(),
                    "alpha": float(w.alpha),
                    "bias": float(w.bias),
                }
            )
        elif isinstance(w, OrthogonalMix):
            warps_out.append(
                {
                    "type": "OrthogonalMix",
                    "matrix": np.asarray(w.matrix, dtype=np.float64).tolist(),
                    "shift": None if w.shift is None else np.asarray(w.shift, dtype=np.float64).tolist(),
                }
            )
        elif isinstance(w, PartiallyCenteredGroupFunnel):
            warps_out.append(
                {
                    "type": "PartiallyCenteredGroupFunnel",
                    "mu_axis": int(w.mu_axis),
                    "tau_axis": int(w.tau_axis),
                    "group_axes": [int(ax) for ax in w.group_axes],
                    "alpha": float(w.alpha),
                    "gamma": float(w.gamma),
                    "log_sigma0": float(w.log_sigma0),
                    "cap": float(w.cap),
                }
            )
        elif isinstance(w, LocalGlobalHorseshoeWarp):
            warps_out.append(
                {
                    "type": "LocalGlobalHorseshoeWarp",
                    "tau_axis": int(w.tau_axis),
                    "local_axes": [int(ax) for ax in w.local_axes],
                    "beta_axes": [int(ax) for ax in w.beta_axes],
                    "alpha_tau": float(w.alpha_tau),
                    "alpha_lam": float(w.alpha_lam),
                    "log_slab": float(w.log_slab),
                    "shift_tau": float(w.shift_tau),
                    "cap": float(w.cap),
                }
            )
        elif isinstance(w, CorrelatedLogisticSkewBlock):
            warps_out.append(
                {
                    "type": "CorrelatedLogisticSkewBlock",
                    "skew_pos": np.asarray(w.skew_pos, dtype=np.float64).tolist(),
                    "skew_neg": np.asarray(w.skew_neg, dtype=np.float64).tolist(),
                    "rho": float(w.rho),
                    "eps": float(w.eps),
                    "corr_type": str(w.corr_type),
                }
            )
        else:
            raise TypeError(f"Unsupported warp type: {type(w)}")
    return {
        "name": prog.name,
        "signature": prog.signature(),
        "hidden_log_z": float(prog.hidden_log_z),
        "base": {
            "kind": prog.base.kind,
            "weights": np.asarray(prog.base.weights, dtype=np.float64).tolist(),
            "means": np.asarray(prog.base.means, dtype=np.float64).tolist(),
            "scales": np.asarray(prog.base.scales, dtype=np.float64).tolist(),
            "df": float(prog.base.df),
        },
        "warps": warps_out,
    }


def program_from_dict(data: dict[str, Any]) -> PushforwardProgram:
    """Deserialize a PushforwardProgram produced by program_to_dict."""
    b = data["base"]
    base = MixBase(
        kind=str(b["kind"]),
        weights=np.asarray(b["weights"], dtype=np.float64),
        means=np.asarray(b["means"], dtype=np.float64),
        scales=np.asarray(b["scales"], dtype=np.float64),
        df=float(b["df"]),
    )
    warps: list[Warp] = []
    for wd in data["warps"]:
        t = wd["type"]
        if t == "FunnelWarp":
            warps.append(FunnelWarp(axis=int(wd["axis"]), alpha=float(wd["alpha"])))
        elif t == "RosenbrockShear":
            warps.append(
                RosenbrockShear(
                    axis=int(wd["axis"]), alpha=float(wd["alpha"]), offset=float(wd["offset"])
                )
            )
        elif t == "SinhArcsinh":
            warps.append(
                SinhArcsinh(
                    skew=np.asarray(wd["skew"], dtype=np.float64),
                    tail=np.asarray(wd["tail"], dtype=np.float64),
                )
            )
        elif t == "PlanarPinch":
            warps.append(
                PlanarPinch(
                    direction=np.asarray(wd["direction"], dtype=np.float64),
                    alpha=float(wd["alpha"]),
                    bias=float(wd["bias"]),
                )
            )
        elif t == "OrthogonalMix":
            sh = wd.get("shift", None)
            warps.append(
                OrthogonalMix(
                    matrix=np.asarray(wd["matrix"], dtype=np.float64),
                    shift=None if sh is None else np.asarray(sh, dtype=np.float64),
                )
            )
        elif t == "PartiallyCenteredGroupFunnel":
            warps.append(
                PartiallyCenteredGroupFunnel(
                    mu_axis=int(wd["mu_axis"]),
                    tau_axis=int(wd["tau_axis"]),
                    group_axes=tuple(int(ax) for ax in wd["group_axes"]),
                    alpha=float(wd.get("alpha", 0.75)),
                    gamma=float(wd.get("gamma", 0.65)),
                    log_sigma0=float(wd.get("log_sigma0", 0.0)),
                    cap=float(wd.get("cap", 3.5)),
                )
            )
        elif t == "LocalGlobalHorseshoeWarp":
            warps.append(
                LocalGlobalHorseshoeWarp(
                    tau_axis=int(wd["tau_axis"]),
                    local_axes=tuple(int(ax) for ax in wd["local_axes"]),
                    beta_axes=tuple(int(ax) for ax in wd["beta_axes"]),
                    alpha_tau=float(wd.get("alpha_tau", 0.85)),
                    alpha_lam=float(wd.get("alpha_lam", 0.85)),
                    log_slab=float(wd.get("log_slab", 1.2)),
                    shift_tau=float(wd.get("shift_tau", -0.6)),
                    cap=float(wd.get("cap", 3.5)),
                )
            )
        elif t == "CorrelatedLogisticSkewBlock":
            warps.append(
                CorrelatedLogisticSkewBlock(
                    skew_pos=np.asarray(wd["skew_pos"], dtype=np.float64),
                    skew_neg=np.asarray(wd["skew_neg"], dtype=np.float64),
                    rho=float(wd.get("rho", 0.75)),
                    eps=float(wd.get("eps", 0.5)),
                    corr_type=str(wd.get("corr_type", "ar1")),
                )
            )
        else:
            raise ValueError(f"Unknown warp type: {t}")
    return PushforwardProgram(
        base=base,
        warps=tuple(warps),
        name=str(data.get("name", "fuzz_target")),
        hidden_log_z=float(data.get("hidden_log_z", 0.0)),
    )


def warp_growth_exponent(w: Warp) -> float:
    """Upper bound on asymptotic polynomial growth exponent p(T_k) of warp w."""
    if isinstance(
        w,
        (
            PartiallyCenteredGroupFunnel,
            LocalGlobalHorseshoeWarp,
            CorrelatedLogisticSkewBlock,
            OrthogonalMix,
            FunnelWarp,
            PlanarPinch,
        ),
    ):
        return 1.0
    if isinstance(w, RosenbrockShear):
        return 2.0 if abs(float(w.alpha)) > 0.0 else 1.0
    if isinstance(w, SinhArcsinh):
        return float(max(1.0, float(np.max(np.asarray(w.tail, dtype=np.float64)))))
    raise TypeError(f"Unknown warp type: {type(w)}")


def compositional_growth_exponent(prog: PushforwardProgram) -> float:
    """Product upper bound p(T) <= prod_k p(T_k) on compositional tail growth."""
    p = 1.0
    for w in prog.warps:
        p *= warp_growth_exponent(w)
    return float(p)


def has_guaranteed_finite_variance(prog: PushforwardProgram) -> tuple[bool, float, str]:
    """Certify E[||T(Z)||^2] < inf via exact compositional growth-exponent bound."""
    p = compositional_growth_exponent(prog)
    if prog.base.kind == "normal":
        return True, p, f"normal base, p(T)={p:.3f} -> finite all moments"
    if prog.base.kind == "student_t":
        nu = float(prog.base.df)
        ok = (2.0 * p) < nu
        return ok, p, f"student_t(nu={nu:.2f}), 2*p(T)={2.0 * p:.3f} {'<' if ok else '>='} nu"
    return False, p, f"unknown base {prog.base.kind}"


# ---------------------------------------------------------------------------
# 2. Exact Ground-Truth Evaluation & Latent-Space Mode-TVD
# ---------------------------------------------------------------------------


def _resample_draws(
    draws: np.ndarray, log_w: np.ndarray, n_out: int, rng: np.random.Generator
) -> np.ndarray:
    lw = np.asarray(log_w, dtype=np.float64)
    lw_centered = lw - np.max(lw)
    if float(np.max(np.abs(lw_centered))) <= 1e-12:
        if len(draws) <= n_out:
            return draws
        idx = rng.choice(len(draws), size=n_out, replace=False)
        return draws[idx]
    lw_norm = lw_centered - logsumexp(lw_centered)
    w = np.exp(lw_norm)
    w /= np.sum(w)
    idx = rng.choice(len(draws), size=n_out, replace=True, p=w)
    return draws[idx]


def evaluate_against_exact(
    program: PushforwardProgram,
    draws: np.ndarray,
    log_w: np.ndarray,
    seed: int = 0,
    n_ref: int = 800,
) -> dict[str, float]:
    """Compute NED, NQE, SWD, exact latent Mode-Weight TVD, and combined e_true."""
    draws_arr = np.asarray(draws, dtype=np.float64)
    lw_arr = np.asarray(log_w, dtype=np.float64)
    if not (np.all(np.isfinite(draws_arr)) and np.all(np.isfinite(lw_arr))):
        return {"ned": 10.0, "nqe": 10.0, "swd": 10.0, "tvd": 1.0, "e_true": 10.0}

    rng = np.random.default_rng(seed + 777)
    draws_eval = _resample_draws(draws_arr, lw_arr, n_out=n_ref, rng=rng)
    exact_samples = program.sample_exact(rng, n_ref)

    centered = exact_samples - np.mean(exact_samples, axis=0, keepdims=True)
    rms_scale = float(np.sqrt(np.mean(np.sum(centered**2, axis=1)))) + 1e-8
    ed = energy_distance(draws_eval, exact_samples, max_samples=400, seed=seed)
    ned = float(ed / rms_scale)

    swd_raw = sliced_wasserstein_distance(draws_eval, exact_samples, n_projections=64, seed=seed)
    swd_norm = float(swd_raw / (rms_scale / np.sqrt(program.dim)))

    dirs = rng.standard_normal((program.dim, 32))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12
    px = draws_eval @ dirs
    py = exact_samples @ dirs
    qs = np.linspace(0.05, 0.95, 19)
    qx = np.quantile(px, qs, axis=0)
    qy = np.quantile(py, qs, axis=0)
    std_y = np.std(py, axis=0) + 1e-8
    nqe = float(np.mean(np.sqrt(np.mean(((qx - qy) / std_y[None, :]) ** 2, axis=0))))

    if program.base.n_components == 1:
        tvd = 0.0
    else:
        z_hat, _ = program.inverse_batch(draws_arr)
        resp = program.base.responsibilities_batch(z_hat)  # (N, K)
        lw_norm = lw_arr - logsumexp(lw_arr)
        w = np.exp(lw_norm)
        w /= np.sum(w)
        w_hat = np.sum(w[:, None] * resp, axis=0)
        tvd = 0.5 * float(np.sum(np.abs(w_hat - program.base.weights)))

    e_true = float(max(ned, nqe, tvd))
    return {"ned": ned, "nqe": nqe, "swd": swd_norm, "tvd": tvd, "e_true": e_true}


# ---------------------------------------------------------------------------
# 3. Red Hygiene & Oracle Solvability Gate
# ---------------------------------------------------------------------------


def check_grammar_bounds(program: PushforwardProgram) -> tuple[bool, str]:
    base = program.base
    dim = program.dim
    if not (2 <= dim <= 12):
        return False, f"dim={dim} out of [2, 12]"
    if not (1 <= base.n_components <= 5):
        return False, f"n_components={base.n_components} out of [1, 5]"
    if len(program.warps) > 6:
        return False, f"n_warps={len(program.warps)} > 6"
    if base.kind not in ("normal", "student_t"):
        return False, f"invalid base kind {base.kind}"
    if base.kind == "student_t" and base.df < 2.5:
        return False, f"student_t df={base.df} < 2.5"
    if np.any(base.weights < 0.05) or not np.isclose(np.sum(base.weights), 1.0, atol=1e-4):
        return False, "invalid mixture weights"
    if np.any(base.scales < 0.1) or np.any(base.scales > 5.0):
        return False, "scales out of [0.1, 5.0]"
    if np.any(np.abs(base.means) > 6.0):
        return False, "means out of [-6.0, 6.0]"

    for w in program.warps:
        if isinstance(w, FunnelWarp) and abs(w.alpha) > 1.5:
            return False, "FunnelWarp alpha out of bounds"
        if isinstance(w, RosenbrockShear) and abs(w.alpha) > 0.8:
            return False, "RosenbrockShear alpha out of bounds"
        if isinstance(w, SinhArcsinh):
            if np.any(np.abs(w.skew) > 1.8) or np.any(w.tail < 0.4) or np.any(w.tail > 2.2):
                return False, "SinhArcsinh params out of bounds"
        if isinstance(w, PlanarPinch) and abs(w.alpha) > 0.85:
            return False, "PlanarPinch alpha out of bounds"
        if isinstance(w, OrthogonalMix):
            q = np.asarray(w.matrix, dtype=np.float64)
            if q.shape != (dim, dim) or np.max(np.abs(q.T @ q - np.eye(dim))) > 1e-4:
                return False, "OrthogonalMix not orthogonal"
        if isinstance(w, PartiallyCenteredGroupFunnel):
            if abs(w.alpha) > 1.35 or abs(w.gamma) > 1.35 or abs(w.log_sigma0) > 1.5:
                return False, "PartiallyCenteredGroupFunnel params out of bounds"
        if isinstance(w, LocalGlobalHorseshoeWarp):
            if not (0.0 <= w.alpha_tau <= 1.35) or not (0.0 <= w.alpha_lam <= 1.35):
                return False, "LocalGlobalHorseshoeWarp alphas out of bounds"
            if not (-0.5 <= w.log_slab <= 3.0) or abs(w.shift_tau) > 2.0:
                return False, "LocalGlobalHorseshoeWarp slab/shift out of bounds"
        if isinstance(w, CorrelatedLogisticSkewBlock):
            sp = np.asarray(w.skew_pos, dtype=np.float64)
            sn = np.asarray(w.skew_neg, dtype=np.float64)
            if np.any(sp < 0.2) or np.any(sp > 3.5) or np.any(sn < 0.2) or np.any(sn > 3.5):
                return False, "CorrelatedLogisticSkewBlock skew out of bounds"
            if w.corr_type == "equicorr":
                lo_eq = -1.0 / max(dim - 1, 1)
                if not (lo_eq < w.rho <= 0.95) or w.eps < 0.1:
                    return False, "CorrelatedLogisticSkewBlock equicorr rho/eps out of bounds"
            elif abs(w.rho) > 0.95 or w.eps < 0.1:
                return False, "CorrelatedLogisticSkewBlock rho/eps out of bounds"
    return True, "ok"


def check_red_hygiene(
    program: PushforwardProgram, rng: np.random.Generator
) -> tuple[bool, str, dict[str, float]]:
    """Verify grammar bounds, bijection round-trip, numerical Jacobian log-det,
    finite log_prob/grad, gradient norm cap, and non-degenerate covariance."""
    ok_b, reason_b = check_grammar_bounds(program)
    if not ok_b:
        return False, reason_b, {}

    z_test = program.base.sample_exact(rng, 4)
    x_test, ld_fwd = program.forward_and_log_det_batch(z_test)
    z_rec, ld_inv = program.inverse_batch(x_test)
    rt_err = float(np.max(np.abs(z_rec - z_test)))
    if not np.isfinite(rt_err) or rt_err > 1e-4:
        return False, f"bijection round-trip err {rt_err:.2e}", {}

    # Central finite-difference Jacobian log-det check on first test point
    eps = 1e-6
    d = program.dim
    z0 = z_test[0]
    jac = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        dz = np.zeros(d, dtype=np.float64)
        dz[j] = eps
        xp, _ = program.forward_and_log_det_batch((z0 + dz)[None, :])
        xm, _ = program.forward_and_log_det_batch((z0 - dz)[None, :])
        jac[:, j] = (xp[0] - xm[0]) / (2.0 * eps)
    _, ld_num = np.linalg.slogdet(jac)
    jac_err = float(abs(ld_num - ld_fwd[0]))
    if not np.isfinite(jac_err) or jac_err > 1e-4:
        return False, f"Jacobian mismatch {jac_err:.2e}", {}

    xs = program.sample_exact(rng, 64)
    lps, grads = program.log_prob_and_grad_batch(xs)
    if not (np.all(np.isfinite(lps)) and np.all(np.isfinite(grads))):
        return False, "non-finite log_prob or grad", {}

    grad_norms = np.linalg.norm(grads, axis=-1)
    p99_grad = float(np.percentile(grad_norms, 99))
    if p99_grad > MAX_GRAD_NORM_P99:
        return False, f"p99 grad norm {p99_grad:.1f} > {MAX_GRAD_NORM_P99}", {}

    cov = np.cov(xs, rowvar=False)
    eigs = np.linalg.eigvalsh(cov)
    min_eig, max_eig = float(np.min(eigs)), float(np.max(eigs))
    if not (np.isfinite(min_eig) and np.isfinite(max_eig)):
        return False, "non-finite covariance eigs", {}
    if min_eig < MIN_COV_EIG or max_eig > MAX_COV_EIG:
        return False, f"degenerate cov eigs [{min_eig:.2e}, {max_eig:.2e}]", {}

    return True, "ok", {
        "rt_err": rt_err,
        "jac_err": jac_err,
        "p99_grad": p99_grad,
        "min_eig": min_eig,
        "max_eig": max_eig,
    }


# ---------------------------------------------------------------------------
# 4. Fast Vectorized Inference Solvers & BayesSort Router (Gen-1 & Gen-2)
# ---------------------------------------------------------------------------


@dataclass
class MeteredOracle:
    """Counts batched log_prob / grad evaluations."""

    dim: int
    fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
    calls: int = 0

    def eval_batch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x2 = np.atleast_2d(np.asarray(x, dtype=np.float64))
        self.calls += len(x2)
        return self.fn(x2)


def _weighted_mean_var(draws: np.ndarray, log_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lw = log_w - logsumexp(log_w)
    w = np.exp(lw)
    w /= np.sum(w)
    mean = np.sum(w[:, None] * draws, axis=0)
    var = np.sum(w[:, None] * ((draws - mean[None, :]) ** 2), axis=0)
    return mean, np.clip(var, 1e-4, 1e4)


def run_scout_modes(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    n_starts: int = 16,
    n_steps: int = 45,
    lr: float = 0.18,
) -> dict[str, Any]:
    """Multi-start Adam mode scout with basin deduplication and diagonal curvature."""
    d = oracle.dim
    x = rng.normal(0.0, 2.2, size=(n_starts, d))
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    b1, b2, eps = 0.9, 0.99, 1e-8

    for t in range(1, n_steps + 1):
        _, g = oracle.eval_batch(x)
        g = np.where(np.isfinite(g), g, 0.0)
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        g = np.where(gn > 40.0, g * (40.0 / (gn + 1e-12)), g)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g**2)
        mh = m / (1.0 - b1**t)
        vh = v / (1.0 - b2**t)
        step_lr = lr * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / n_steps))
        x = x + step_lr * mh / (np.sqrt(vh) + eps)

    lps, grads = oracle.eval_batch(x)
    valid = np.isfinite(lps) & np.all(np.isfinite(x), axis=1)
    if not np.any(valid):
        return {
            "modes": np.zeros((1, d)),
            "n_basins": 1,
            "inv_hess_diag": np.ones(d),
            "grad_norm": 100.0,
        }
    xv, lpv, gv = x[valid], lps[valid], grads[valid]
    order = np.argsort(-lpv)
    xv, lpv, gv = xv[order], lpv[order], gv[order]

    # Deduplicate basins: merge if close or midpoint density within 4 nats
    modes = [xv[0]]
    mode_lps = [lpv[0]]
    for i in range(1, len(xv)):
        if lpv[i] < lpv[0] - 10.0:
            continue
        is_new = True
        for m_pt, m_lp in zip(modes, mode_lps):
            if np.linalg.norm(xv[i] - m_pt) < 1.2:
                is_new = False
                break
            mid = 0.5 * (xv[i] + m_pt)
            lp_mid, _ = oracle.eval_batch(mid[None, :])
            if np.isfinite(lp_mid[0]) and lp_mid[0] > min(lpv[i], m_lp) - 3.5:
                is_new = False
                break
        if is_new:
            modes.append(xv[i])
            mode_lps.append(lpv[i])
            if len(modes) >= 6:
                break

    best_mode = modes[0]
    # Finite-difference diagonal Hessian at best_mode
    delta = 1e-3
    pts = np.vstack([best_mode + delta * np.eye(d), best_mode - delta * np.eye(d)])
    _, gp = oracle.eval_batch(pts)
    h_diag = np.array([(gp[j, j] - gp[d + j, j]) / (2.0 * delta) for j in range(d)])
    neg_h = np.clip(-h_diag, 1e-2, 1e3)
    inv_hess_diag = np.clip(1.0 / neg_h, 1e-3, 25.0)
    grad_norm = float(np.linalg.norm(gv[0]))

    return {
        "modes": np.asarray(modes, dtype=np.float64),
        "n_basins": len(modes),
        "inv_hess_diag": inv_hess_diag,
        "grad_norm": grad_norm,
    }


def run_pathfinder_is(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    mode: np.ndarray,
    inv_hess_diag: np.ndarray,
    n_draws: int = 400,
) -> dict[str, Any]:
    """Laplace / Pathfinder-like diagonal Gaussian Importance Sampling."""
    d = oracle.dim
    loc = np.asarray(mode, dtype=np.float64).ravel()
    scale = np.sqrt(np.clip(inv_hess_diag, 1e-4, 50.0))
    z = rng.standard_normal((n_draws, d))
    draws = loc[None, :] + z * scale[None, :]
    log_q = -0.5 * np.sum(z**2, axis=1) - 0.5 * d * np.log(2.0 * np.pi) - np.sum(np.log(scale))
    log_p, _ = oracle.eval_batch(draws)
    log_w = np.where(np.isfinite(log_p), log_p - log_q, -1e12)
    k_hat = float(pareto_khat(log_w))
    ess = float(is_ess(log_w))
    mean, var = _weighted_mean_var(draws, log_w)
    return {
        "draws": draws,
        "log_w": log_w,
        "k_hat": k_hat,
        "ess": ess,
        "ess_frac": ess / n_draws,
        "mean": mean,
        "var": var,
        "rhat": float("nan"),
        "divergences": 0,
        "div_rate": 0.0,
        "route": "is",
    }


def run_tail_repair_is(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    mean: np.ndarray,
    var: np.ndarray,
    n_draws: int = 500,
    df: float = 3.5,
) -> dict[str, Any]:
    """Heavy-tailed Student-t defensive Importance Sampling (Stage 2)."""
    d = oracle.dim
    loc = np.asarray(mean, dtype=np.float64).ravel()
    scale = 1.25 * np.sqrt(np.clip(var, 1e-4, 50.0))
    z = rng.standard_normal((n_draws, d))
    chi2 = rng.chisquare(df, size=(n_draws, 1))
    t_draw = z / np.sqrt(chi2 / df)
    draws = loc[None, :] + t_draw * scale[None, :]

    quad = np.sum(t_draw**2, axis=1)
    c = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - np.sum(np.log(scale))
    )
    log_q = c - 0.5 * (df + d) * np.log1p(quad / df)
    log_p, _ = oracle.eval_batch(draws)
    log_w = np.where(np.isfinite(log_p), log_p - log_q, -1e12)
    k_hat = float(pareto_khat(log_w))
    ess = float(is_ess(log_w))
    m_out, v_out = _weighted_mean_var(draws, log_w)
    return {
        "draws": draws,
        "log_w": log_w,
        "k_hat": k_hat,
        "ess": ess,
        "ess_frac": ess / n_draws,
        "mean": m_out,
        "var": v_out,
        "rhat": float("nan"),
        "divergences": 0,
        "div_rate": 0.0,
        "route": "is",
    }


def run_local_hmc(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    init_pos: np.ndarray,
    inv_hess_diag: np.ndarray | None = None,
    n_chains: int = 4,
    n_warmup: int = 70,
    n_samples: int = 90,
    n_leapfrog: int = 8,
    step_size: float = 0.22,
) -> dict[str, Any]:
    """Vectorized 4-chain preconditioned HMC (NUTS/HMC-like local MCMC)."""
    d = oracle.dim
    m_inv = (
        np.ones(d, dtype=np.float64)
        if inv_hess_diag is None
        else np.clip(np.asarray(inv_hess_diag, dtype=np.float64), 1e-3, 50.0)
    )
    init_arr = np.asarray(init_pos, dtype=np.float64)
    if init_arr.ndim == 1:
        q = np.tile(init_arr[None, :], (n_chains, 1)) + 0.15 * rng.standard_normal((n_chains, d))
    else:
        idx = np.arange(n_chains) % len(init_arr)
        q = init_arr[idx] + 0.15 * rng.standard_normal((n_chains, d))

    eps = np.full(n_chains, step_size, dtype=np.float64)
    lp_q, g_q = oracle.eval_batch(q)
    lp_q = np.where(np.isfinite(lp_q), lp_q, -1e12)
    g_q = np.where(np.isfinite(g_q), g_q, 0.0)

    chains = np.empty((n_chains, n_samples, d), dtype=np.float64)
    n_div = 0
    total_steps = n_warmup + n_samples

    for s in range(total_steps):
        sqrt_m = np.sqrt(1.0 / m_inv)
        p0 = rng.standard_normal((n_chains, d)) * sqrt_m[None, :]
        ke0 = 0.5 * np.sum((p0**2) * m_inv[None, :], axis=1)

        eps_j = eps * rng.uniform(0.85, 1.15, size=n_chains)
        ql = q.copy()
        pl = p0 + 0.5 * eps_j[:, None] * g_q
        for lf in range(n_leapfrog):
            ql = ql + eps_j[:, None] * (pl * m_inv[None, :])
            lp_new, g_new = oracle.eval_batch(ql)
            if lf < n_leapfrog - 1:
                pl = pl + eps_j[:, None] * np.where(np.isfinite(g_new), g_new, 0.0)
            else:
                pl = pl + 0.5 * eps_j[:, None] * np.where(np.isfinite(g_new), g_new, 0.0)

        ke1 = 0.5 * np.sum((pl**2) * m_inv[None, :], axis=1)
        dh = (lp_new - ke1) - (lp_q - ke0)
        diverged = (~np.isfinite(dh)) | (np.abs(dh) > 500.0)
        if s >= n_warmup:
            n_div += int(np.sum(diverged))
        log_alpha = np.where(diverged, -np.inf, dh)
        accept = np.log(rng.uniform(size=n_chains)) < log_alpha

        q = np.where(accept[:, None], ql, q)
        lp_q = np.where(accept, lp_new, lp_q)
        g_q = np.where(accept[:, None], np.where(np.isfinite(g_new), g_new, 0.0), g_q)

        if s < n_warmup:
            acc_p = np.minimum(1.0, np.exp(np.clip(log_alpha, -50.0, 0.0)))
            eps = np.clip(eps * np.exp(0.08 * (acc_p - 0.68)), 5e-3, 1.2)
            if s == n_warmup // 2 and s > 8:
                # Light diagonal mass update
                pass
        else:
            chains[:, s - n_warmup, :] = q

    rhat = rank_split_rhat(chains)
    draws = chains.reshape(-1, d)
    log_w = np.zeros(len(draws), dtype=np.float64)
    return {
        "draws": draws,
        "chains": chains,
        "log_w": log_w,
        "rhat": rhat,
        "k_hat": float("nan"),
        "ess": float(len(draws)),
        "ess_frac": 1.0,
        "divergences": int(n_div),
        "div_rate": float(n_div / max(1, n_chains * n_samples)),
        "route": "mcmc",
    }


def run_tempered_smc(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    init_modes: np.ndarray | None = None,
    n_particles: int = 256,
    n_temps: int = 12,
    prior_scale: float = 3.2,
    n_rejuv: int = 2,
    center_prior: bool = False,
    track_max_khat: bool = False,
) -> dict[str, Any]:
    """Tempered SMC with adaptive-ESS schedule, systematic resampling, and HMC rejuvenation."""
    d = oracle.dim
    has_modes = init_modes is not None and len(init_modes) > 0
    if has_modes:
        modes = np.asarray(init_modes, dtype=np.float64)
        k_m = len(modes)
        m_scale = 0.85
        if center_prior:
            prior_loc = np.mean(modes, axis=0)
            rad = float(np.max(np.linalg.norm(modes - prior_loc[None, :], axis=1))) if k_m > 1 else 0.0
            eff_prior_scale = max(prior_scale, 1.35 * rad + 2.0)
        else:
            prior_loc = np.zeros(d, dtype=np.float64)
            eff_prior_scale = prior_scale

        def log_prior_and_grad(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            diff_b = (x - prior_loc[None, :]) / eff_prior_scale
            lp_b = -0.5 * np.sum(diff_b**2, axis=1) - d * np.log(
                eff_prior_scale * np.sqrt(2.0 * np.pi)
            )
            g_b = -diff_b / eff_prior_scale

            diff = (x[:, None, :] - modes[None, :, :]) / m_scale
            lp_c = -0.5 * np.sum(diff**2, axis=-1) - d * np.log(m_scale * np.sqrt(2.0 * np.pi))
            lp_m = logsumexp(lp_c, axis=1) - np.log(k_m)
            resp_m = np.exp(lp_c - logsumexp(lp_c, axis=1, keepdims=True))
            g_m = np.sum(resp_m[:, :, None] * (-diff / m_scale), axis=1)

            log_p0 = np.logaddexp(np.log(0.35) + lp_b, np.log(0.65) + lp_m)
            w_b = np.exp(np.log(0.35) + lp_b - log_p0)
            w_m = 1.0 - w_b
            g0 = w_b[:, None] * g_b + w_m[:, None] * g_m
            return log_p0, g0

        n_broad = int(0.35 * n_particles)
        n_mod = n_particles - n_broad
        x_b = prior_loc[None, :] + rng.normal(0.0, eff_prior_scale, size=(n_broad, d))
        idx_m = rng.integers(0, k_m, size=n_mod)
        x_m = modes[idx_m] + rng.normal(0.0, m_scale, size=(n_mod, d))
        x = np.vstack([x_b, x_m])
    else:
        def log_prior_and_grad(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            lp = -0.5 * np.sum((x / prior_scale) ** 2, axis=1) - d * np.log(
                prior_scale * np.sqrt(2.0 * np.pi)
            )
            return lp, -x / (prior_scale**2)

        x = rng.normal(0.0, prior_scale, size=(n_particles, d))

    lp0, g0 = log_prior_and_grad(x)
    lpt, gt = oracle.eval_batch(x)
    lpt = np.where(np.isfinite(lpt), lpt, -1e12)
    gt = np.where(np.isfinite(gt), gt, 0.0)

    betas = np.linspace(0.0, 1.0, n_temps + 1)
    log_w = np.zeros(n_particles, dtype=np.float64)
    max_stage_khat = -float("inf")
    min_stage_ess_frac = 1.0

    for k in range(n_temps):
        db = betas[k + 1] - betas[k]
        b_next = betas[k + 1]
        log_w = log_w + db * (lpt - lp0)
        lw_norm = log_w - logsumexp(log_w)
        w = np.exp(lw_norm)
        ess_frac = 1.0 / (n_particles * float(np.sum(w**2)))
        min_stage_ess_frac = min(min_stage_ess_frac, ess_frac)
        if track_max_khat:
            step_khat = float(pareto_khat(log_w))
            if not np.isfinite(step_khat):
                max_stage_khat = float("inf")
            else:
                max_stage_khat = max(max_stage_khat, step_khat)

        if ess_frac < 0.65:
            cdf = np.cumsum(w)
            u = (rng.uniform() + np.arange(n_particles)) / n_particles
            anc = np.clip(np.searchsorted(cdf, u), 0, n_particles - 1)
            x, lp0, g0, lpt, gt = x[anc], lp0[anc], g0[anc], lpt[anc], gt[anc]
            log_w = np.zeros(n_particles, dtype=np.float64)

        # Short preconditioned HMC rejuvenation steps
        std_x = np.clip(np.std(x, axis=0), 0.05, 5.0)
        step = 0.28 / np.sqrt(d)
        for _ in range(n_rejuv):
            p0 = rng.standard_normal((n_particles, d)) / std_x[None, :]
            ke0 = 0.5 * np.sum((p0 * std_x[None, :]) ** 2, axis=1)
            cur_lp = (1.0 - b_next) * lp0 + b_next * lpt
            cur_g = (1.0 - b_next) * g0 + b_next * gt

            ql = x.copy()
            pl = p0 + 0.5 * step * cur_g
            for lf in range(3):
                ql = ql + step * (pl * (std_x[None, :] ** 2))
                lp0_p, g0_p = log_prior_and_grad(ql)
                lpt_p, gt_p = oracle.eval_batch(ql)
                lpt_p = np.where(np.isfinite(lpt_p), lpt_p, -1e12)
                gt_p = np.where(np.isfinite(gt_p), gt_p, 0.0)
                g_p = (1.0 - b_next) * g0_p + b_next * gt_p
                pl = pl + (step if lf < 2 else 0.5 * step) * g_p

            prop_lp = (1.0 - b_next) * lp0_p + b_next * lpt_p
            ke1 = 0.5 * np.sum((pl * std_x[None, :]) ** 2, axis=1)
            dh = (prop_lp - ke1) - (cur_lp - ke0)
            acc = np.isfinite(dh) & (np.log(rng.uniform(size=n_particles)) < dh)
            x = np.where(acc[:, None], ql, x)
            lp0 = np.where(acc, lp0_p, lp0)
            g0 = np.where(acc[:, None], g0_p, g0)
            lpt = np.where(acc, lpt_p, lpt)
            gt = np.where(acc[:, None], gt_p, gt)

    k_hat_final = float(pareto_khat(log_w))
    if track_max_khat:
        if (not np.isfinite(k_hat_final)) or (not np.isfinite(max_stage_khat)):
            k_hat = float("inf")
        else:
            k_hat = max(k_hat_final, max_stage_khat)
    else:
        k_hat = k_hat_final
    ess = float(is_ess(log_w))
    return {
        "draws": x,
        "log_w": log_w,
        "k_hat": k_hat,
        "ess": ess,
        "ess_frac": ess / n_particles,
        "min_stage_ess_frac": min_stage_ess_frac,
        "rhat": float("nan"),
        "divergences": 0,
        "div_rate": 0.0,
        "route": "smc",
    }


def _tail_envelope_audit(
    oracle: MeteredOracle, rng: np.random.Generator, mean: np.ndarray, var: np.ndarray
) -> bool:
    """Gen-2 outer-shell log-density envelope audit (detects heavy tails / skew / lobes)."""
    d = oracle.dim
    sd = np.sqrt(np.clip(var, 1e-4, 200.0))
    u = rng.standard_normal((10, d))
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    pts = mean[None, :] + 6.0 * u * sd[None, :]
    lps, _ = oracle.eval_batch(pts)
    lp_m, _ = oracle.eval_batch(mean[None, :])
    if not np.isfinite(lp_m[0]):
        return True
    gauss = lp_m[0] - 0.5 * (6.0**2)
    finite = np.isfinite(lps)
    if not np.any(finite):
        return True
    excess = float(np.max(lps[finite] - gauss))
    return excess > 6.0


def _dispersed_basin_audit(
    oracle: MeteredOracle, rng: np.random.Generator, mode: np.ndarray, inv_hess_diag: np.ndarray
) -> bool:
    """Gen-2 dispersed multiscale basin audit (detects hidden secondary modes)."""
    d = oracle.dim
    sd = np.sqrt(np.clip(inv_hess_diag, 1e-3, 100.0))
    shells = np.array([1.5, 1.5, 3.0, 3.0, 6.0, 6.0, 12.0, 12.0])
    u = rng.standard_normal((len(shells), d))
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    x = mode[None, :] + u * shells[:, None] * sd[None, :]
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    for t in range(1, 22):
        _, g = oracle.eval_batch(x)
        g = np.where(np.isfinite(g), g, 0.0)
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        g = np.where(gn > 40.0, g * (40.0 / (gn + 1e-12)), g)
        m = 0.9 * m + 0.1 * g
        v = 0.99 * v + 0.01 * (g**2)
        mh = m / (1.0 - 0.9**t)
        vh = v / (1.0 - 0.99**t)
        x = x + 0.2 * mh / (np.sqrt(vh) + 1e-8)

    lps, grads = oracle.eval_batch(x)
    lp_mode, _ = oracle.eval_batch(mode[None, :])
    if not np.isfinite(lp_mode[0]):
        return True
    finite = np.isfinite(lps) & np.all(np.isfinite(x), axis=1)
    if not np.any(finite):
        return True
    dist = np.sqrt(np.mean(((x - mode[None, :]) / sd[None, :]) ** 2, axis=1))
    wgrad = np.linalg.norm(grads * sd[None, :], axis=1)
    competing = finite & (lps > lp_mode[0] - 5.0) & (dist > 1.5) & (wgrad < 1.5)
    denser = finite & (lps > lp_mode[0] + 0.3)
    return bool(np.any(competing) or np.any(denser))


def _spectral_hessian_cov(
    oracle: MeteredOracle, mode: np.ndarray, delta: float = 1e-3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Compute PSD inverse-Hessian covariance and spectral square-root V_scale from 2*d FD grads."""
    d = oracle.dim
    pts = np.vstack([mode + delta * np.eye(d), mode - delta * np.eye(d)])
    _, gp = oracle.eval_batch(pts)
    h_raw = (gp[:d, :].T - gp[d:, :].T) / (2.0 * delta)
    h_sym = 0.5 * (h_raw + h_raw.T)
    eigvals, eigvecs = np.linalg.eigh(-h_sym)
    eigvals_clipped = np.clip(eigvals, 1e-2, 1e3)
    inv_eigvals = np.clip(1.0 / eigvals_clipped, 1e-3, 25.0)
    sqrt_inv = np.sqrt(inv_eigvals)
    v_scale = eigvecs * sqrt_inv[None, :]
    v_inv = (1.0 / sqrt_inv)[:, None] * eigvecs.T
    log_det_v = float(np.sum(np.log(sqrt_inv)))
    cov = v_scale @ v_scale.T
    inv_hess_diag = np.clip(np.diag(cov), 1e-3, 25.0)
    return cov, v_scale, v_inv, log_det_v, inv_hess_diag


def run_fullcov_laplace_is(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    mode: np.ndarray,
    v_scale: np.ndarray,
    log_det_v: float,
    n_draws: int = 400,
) -> dict[str, Any]:
    """Full-covariance spectral-aligned Gaussian Laplace Importance Sampling (Gen-3 Stage 1)."""
    d = oracle.dim
    loc = np.asarray(mode, dtype=np.float64).ravel()
    z = rng.standard_normal((n_draws, d))
    draws = loc[None, :] + z @ v_scale.T
    log_q = -0.5 * np.sum(z**2, axis=1) - 0.5 * d * np.log(2.0 * np.pi) - float(log_det_v)
    log_p, _ = oracle.eval_batch(draws)
    log_w = np.where(np.isfinite(log_p), log_p - log_q, -1e12)
    k_hat = float(pareto_khat(log_w))
    ess = float(is_ess(log_w))
    mean, var = _weighted_mean_var(draws, log_w)
    return {
        "draws": draws,
        "log_w": log_w,
        "k_hat": k_hat,
        "ess": ess,
        "ess_frac": ess / n_draws,
        "mean": mean,
        "var": var,
        "rhat": float("nan"),
        "divergences": 0,
        "div_rate": 0.0,
        "route": "is",
    }


def run_spectral_indep_t_is(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    loc: np.ndarray,
    v_scale: np.ndarray,
    log_det_v: float,
    n_draws: int = 500,
    df: float = 2.5,
    scale_mult: float = 1.35,
) -> dict[str, Any]:
    """Principal-axis whitened independent-1D Student-t IS (Gen-3 Stage 2)."""
    d = oracle.dim
    loc_v = np.asarray(loc, dtype=np.float64).ravel()
    v_s = float(scale_mult) * v_scale
    log_det_vs = float(log_det_v) + d * np.log(float(scale_mult))
    z = rng.standard_normal((n_draws, d))
    chi2 = rng.chisquare(df, size=(n_draws, d))
    t_draw = z / np.sqrt(chi2 / df)
    draws = loc_v[None, :] + t_draw @ v_s.T
    c_1d = gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df) - 0.5 * np.log(df * np.pi)
    log_q = d * c_1d - log_det_vs - 0.5 * (df + 1.0) * np.sum(np.log1p((t_draw**2) / df), axis=1)
    log_p, _ = oracle.eval_batch(draws)
    log_w = np.where(np.isfinite(log_p), log_p - log_q, -1e12)
    k_hat = float(pareto_khat(log_w))
    ess = float(is_ess(log_w))
    mean, var = _weighted_mean_var(draws, log_w)
    return {
        "draws": draws,
        "log_w": log_w,
        "k_hat": k_hat,
        "ess": ess,
        "ess_frac": ess / n_draws,
        "mean": mean,
        "var": var,
        "rhat": float("nan"),
        "divergences": 0,
        "div_rate": 0.0,
        "route": "is",
    }


def run_overdispersed_mode_probe(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    n_starts: int = 24,
    n_steps: int = 45,
    lr: float = 0.20,
) -> dict[str, Any]:
    """Phase-0 overdispersed multi-start MAP/gradient-basin probe for BayesSort Gen-3.

    Combines multiscale Gaussian + heavy-tailed Student-t starts to catch shifted
    or minority basins under arbitrary isometries, computes full spectral inverse
    Hessian at the best mode (zero extra evals beyond diagonal FD), detects density
    valleys along 5-point chords, and measures whitened stationary-point dispersion
    and directional asymmetry/Laplace-residual mismatch.
    """
    d = oracle.dim
    n1 = n_starts // 3
    n2 = n_starts // 3
    n3 = n_starts - n1 - n2
    x1 = rng.normal(0.0, 2.0, size=(n1, d))
    x2 = rng.normal(0.0, 4.5, size=(n2, d))
    chi2 = rng.chisquare(3.0, size=(n3, 1))
    x3 = rng.standard_normal((n3, d)) * (3.2 / np.sqrt(chi2 / 3.0))
    x = np.vstack([x1, x2, x3])

    m = np.zeros_like(x)
    v = np.zeros_like(x)
    b1, b2, eps = 0.9, 0.99, 1e-8

    for t in range(1, n_steps + 1):
        _, g = oracle.eval_batch(x)
        g = np.where(np.isfinite(g), g, 0.0)
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        g = np.where(gn > 40.0, g * (40.0 / (gn + 1e-12)), g)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g**2)
        mh = m / (1.0 - b1**t)
        vh = v / (1.0 - b2**t)
        step_lr = lr * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / n_steps))
        x = x + step_lr * mh / (np.sqrt(vh) + eps)

    lps, grads = oracle.eval_batch(x)
    valid = np.isfinite(lps) & np.all(np.isfinite(x), axis=1)
    if not np.any(valid):
        return {
            "modes": np.zeros((1, d)),
            "n_basins": 1,
            "cov": np.eye(d),
            "v_scale": np.eye(d),
            "v_inv": np.eye(d),
            "log_det_v": 0.0,
            "inv_hess_diag": np.ones(d),
            "grad_norm": 100.0,
            "basin_disagreement": True,
            "score_dispersion": float("inf"),
            "tail_mismatch": True,
            "asym_max": 100.0,
        }
    xv, lpv, gv = x[valid], lps[valid], grads[valid]
    order = np.argsort(-lpv)
    xv, lpv, gv = xv[order], lpv[order], gv[order]

    # Full spectral inverse Hessian at best endpoint (reuses 2*d FD gradient batch)
    best_mode = xv[0]
    best_lp = float(lpv[0])
    cov, v_scale, v_inv, log_det_v, inv_hess_diag = _spectral_hessian_cov(oracle, best_mode)
    sd_mode = np.sqrt(inv_hess_diag)

    # Deduplicate basins using 5-point chord valley test and 14-nat retention window
    modes = [best_mode]
    mode_lps = [best_lp]
    for i in range(1, len(xv)):
        if lpv[i] < best_lp - 14.0:
            continue
        is_new = True
        for m_pt, m_lp in zip(modes, mode_lps):
            wh = (xv[i] - m_pt) @ v_inv.T
            wdist = float(np.sqrt(np.mean(wh**2)))
            if np.linalg.norm(xv[i] - m_pt) < 0.75 and wdist < 1.2:
                is_new = False
                break
            chord = np.vstack([
                (1.0 - t_c) * xv[i] + t_c * m_pt for t_c in (0.20, 0.35, 0.50, 0.65, 0.80)
            ])
            lp_c, _ = oracle.eval_batch(chord)
            min_lp_c = float(np.min(lp_c)) if np.all(np.isfinite(lp_c)) else -1e9
            if min_lp_c > min(lpv[i], m_lp) - 0.35:
                is_new = False
                break
        if is_new:
            modes.append(xv[i])
            mode_lps.append(lpv[i])
            if len(modes) >= 6:
                break

    # Translation-invariant antipodal radial sweep if only 1 basin found
    if len(modes) == 1:
        u_sw = rng.standard_normal((8, d))
        u_sw /= np.linalg.norm(u_sw, axis=1, keepdims=True) + 1e-12
        eff_sd = np.maximum(sd_mode, 1.0)
        radii = np.array([2.5, 2.5, 4.0, 4.0, 6.0, 6.0, 9.0, 9.0])[:, None]
        x_sw = np.vstack([
            best_mode[None, :] + radii * u_sw * eff_sd[None, :],
            best_mode[None, :] - radii * u_sw * eff_sd[None, :],
        ])
        m_sw = np.zeros_like(x_sw)
        v_sw = np.zeros_like(x_sw)
        for t in range(1, 36):
            _, g_sw = oracle.eval_batch(x_sw)
            g_sw = np.where(np.isfinite(g_sw), g_sw, 0.0)
            gn_sw = np.linalg.norm(g_sw, axis=1, keepdims=True)
            g_sw = np.where(gn_sw > 40.0, g_sw * (40.0 / (gn_sw + 1e-12)), g_sw)
            m_sw = 0.9 * m_sw + 0.1 * g_sw
            v_sw = 0.99 * v_sw + 0.01 * (g_sw**2)
            mh_sw = m_sw / (1.0 - 0.9**t)
            vh_sw = v_sw / (1.0 - 0.99**t)
            x_sw = x_sw + 0.26 * mh_sw / (np.sqrt(vh_sw) + 1e-8)
        lp_sw, _ = oracle.eval_batch(x_sw)
        val_sw = np.isfinite(lp_sw) & np.all(np.isfinite(x_sw), axis=1)
        if np.any(val_sw):
            xs_v, lps_v = x_sw[val_sw], lp_sw[val_sw]
            ord_sw = np.argsort(-lps_v)
            xs_v, lps_v = xs_v[ord_sw], lps_v[ord_sw]
            for i in range(len(xs_v)):
                if lps_v[i] < best_lp - 14.0:
                    continue
                is_new = True
                for m_pt, m_lp in zip(modes, mode_lps):
                    wh = (xs_v[i] - m_pt) @ v_inv.T
                    wdist = float(np.sqrt(np.mean(wh**2)))
                    if np.linalg.norm(xs_v[i] - m_pt) < 0.75 and wdist < 1.2:
                        is_new = False
                        break
                    chord = np.vstack([
                        (1.0 - t_c) * xs_v[i] + t_c * m_pt for t_c in (0.20, 0.35, 0.50, 0.65, 0.80)
                    ])
                    lp_c, _ = oracle.eval_batch(chord)
                    min_lp_c = float(np.min(lp_c)) if np.all(np.isfinite(lp_c)) else -1e9
                    if min_lp_c > min(lps_v[i], m_lp) - 0.35:
                        is_new = False
                        break
                if is_new:
                    modes.append(xs_v[i])
                    mode_lps.append(lps_v[i])
                    if len(modes) >= 6:
                        break

    # Whitened stationary-point score dispersion using full spectral metric
    wgrad = np.linalg.norm(gv @ v_scale, axis=1)
    stat_mask = (lpv >= best_lp - 12.0) & (wgrad < 0.5)
    if np.sum(stat_mask) >= 2:
        wh_stat = (xv[stat_mask] - best_mode[None, :]) @ v_inv.T
        score_dispersion = float(np.max(np.sqrt(np.mean(wh_stat**2, axis=1))))
    else:
        score_dispersion = 0.0

    # Full-whitened directional tail & asymmetry probe
    u_dir = rng.standard_normal((12, d))
    u_dir /= np.linalg.norm(u_dir, axis=1, keepdims=True) + 1e-12
    p_pos3 = best_mode[None, :] + 3.0 * (u_dir @ v_scale.T)
    p_neg3 = best_mode[None, :] - 3.0 * (u_dir @ v_scale.T)
    p_pos6 = best_mode[None, :] + 6.0 * (u_dir @ v_scale.T)
    lp_probe, _ = oracle.eval_batch(np.vstack([p_pos3, p_neg3, p_pos6]))
    lp_p3, lp_n3, lp_p6 = lp_probe[:12], lp_probe[12:24], lp_probe[24:]
    fin6 = np.isfinite(lp_p6)
    tail_excess = float(np.max(lp_p6[fin6] - (best_lp - 0.5 * 36.0))) if np.any(fin6) else 100.0
    fin3 = np.isfinite(lp_p3) & np.isfinite(lp_n3)
    asym_max = float(np.max(np.abs(lp_p3[fin3] - lp_n3[fin3]))) if np.any(fin3) else 100.0

    # Overdispersed Laplace-residual probe (chord-verified before promoting a secondary basin)
    z_mc = rng.standard_normal((48, d))
    chi2_mc = rng.chisquare(4.0, size=(48, 1))
    t_mc = 2.8 * (z_mc / np.sqrt(chi2_mc / 4.0))
    x_mc = best_mode[None, :] + t_mc @ v_scale.T
    lp_mc, _ = oracle.eval_batch(x_mc)
    quad_mc = np.sum(t_mc**2, axis=1)
    lp_laplace_mc = best_lp - 0.5 * quad_mc
    wdist_mc = np.sqrt(quad_mc / d)
    fin_mc = np.isfinite(lp_mc) & (wdist_mc > 2.2)
    laplace_excess = float(np.max(lp_mc[fin_mc] - lp_laplace_mc[fin_mc])) if np.any(fin_mc) else 0.0
    if laplace_excess > 6.0 and len(modes) == 1:
        cand_idx = int(np.argmax(np.where(fin_mc, lp_mc - lp_laplace_mc, -1e9)))
        x_ref = x_mc[cand_idx : cand_idx + 1].copy()
        for _ in range(12):
            _, g_ref = oracle.eval_batch(x_ref)
            g_ref = np.where(np.isfinite(g_ref), g_ref, 0.0)
            gn_r = float(np.linalg.norm(g_ref))
            if gn_r > 20.0:
                g_ref = g_ref * (20.0 / gn_r)
            x_ref = x_ref + 0.15 * g_ref
        lp_ref, _ = oracle.eval_batch(x_ref)
        if np.isfinite(lp_ref[0]) and lp_ref[0] >= best_lp - 14.0:
            chord = np.vstack([
                (1.0 - t_c) * x_ref[0] + t_c * best_mode for t_c in (0.20, 0.35, 0.50, 0.65, 0.80)
            ])
            lp_c, _ = oracle.eval_batch(chord)
            min_lp_c = float(np.min(lp_c)) if np.all(np.isfinite(lp_c)) else -1e9
            if min_lp_c <= min(float(lp_ref[0]), best_lp) - 0.35:
                modes.append(x_ref[0])
                mode_lps.append(float(lp_ref[0]))

    tail_mismatch = bool((tail_excess > 5.0) or (asym_max > 5.0) or (laplace_excess > 6.0))
    basin_disagreement = bool((len(modes) > 1) or (score_dispersion > 2.5))
    grad_norm = float(np.linalg.norm(gv[0]))

    return {
        "modes": np.asarray(modes, dtype=np.float64),
        "n_basins": len(modes),
        "cov": cov,
        "v_scale": v_scale,
        "v_inv": v_inv,
        "log_det_v": log_det_v,
        "inv_hess_diag": inv_hess_diag,
        "grad_norm": grad_norm,
        "basin_disagreement": basin_disagreement,
        "score_dispersion": score_dispersion,
        "tail_mismatch": tail_mismatch,
        "asym_max": asym_max,
    }


def run_fullcov_spherical_t_is(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    loc: np.ndarray,
    v_scale: np.ndarray,
    log_det_v: float,
    n_draws: int = 250,
    df: float = 3.0,
    scale_mult: float = 1.25,
) -> dict[str, Any]:
    """Full-covariance spherical multivariate Student-t IS probe (Gen-3 disagreement check)."""
    d = oracle.dim
    loc_v = np.asarray(loc, dtype=np.float64).ravel()
    v_s = float(scale_mult) * v_scale
    log_det_vs = float(log_det_v) + d * np.log(float(scale_mult))
    z = rng.standard_normal((n_draws, d))
    chi2 = rng.chisquare(df, size=(n_draws, 1))
    t_draw = z / np.sqrt(chi2 / df)
    draws = loc_v[None, :] + t_draw @ v_s.T
    quad = np.sum(t_draw**2, axis=1)
    c = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - log_det_vs
    )
    log_q = c - 0.5 * (df + d) * np.log1p(quad / df)
    log_p, _ = oracle.eval_batch(draws)
    log_w = np.where(np.isfinite(log_p), log_p - log_q, -1e12)
    k_hat = float(pareto_khat(log_w))
    ess = float(is_ess(log_w))
    mean, var = _weighted_mean_var(draws, log_w)
    return {
        "draws": draws,
        "log_w": log_w,
        "k_hat": k_hat,
        "ess": ess,
        "ess_frac": ess / n_draws,
        "mean": mean,
        "var": var,
        "rhat": float("nan"),
        "divergences": 0,
        "div_rate": 0.0,
        "route": "is",
    }


def _multi_diagnostic_disagreement(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    mode: np.ndarray,
    inv_hess_diag: np.ndarray,
    pf_plan: dict[str, Any],
    v_scale: np.ndarray | None = None,
    log_det_v: float | None = None,
) -> bool:
    """Compare Gaussian Laplace IS against defensive heavy-tailed Student-t IS.

    Flags silent mismatch when the two proposals disagree on posterior mean/scale
    or when the defensive proposal exhibits elevated Pareto k-hat.
    """
    if v_scale is not None and log_det_v is not None:
        tr_probe = run_fullcov_spherical_t_is(
            oracle, rng, pf_plan["mean"], v_scale, log_det_v, n_draws=250, df=3.0, scale_mult=1.25
        )
    else:
        tr_probe = run_tail_repair_is(oracle, rng, pf_plan["mean"], pf_plan["var"], n_draws=250, df=3.0)
    k1 = float(pf_plan["k_hat"])
    k2 = float(tr_probe["k_hat"])
    if (not np.isfinite(k1)) or (not np.isfinite(k2)) or max(k1, k2) >= 0.50:
        return True
    sd = np.sqrt(np.clip(pf_plan["var"], 1e-4, 1e3))
    mean_shift = float(np.sqrt(np.mean(((tr_probe["mean"] - pf_plan["mean"]) / sd) ** 2)))
    log_var_diff = float(np.max(np.abs(np.log(np.clip(tr_probe["var"], 1e-5, 1e4) / np.clip(pf_plan["var"], 1e-5, 1e4)))))
    return bool((mean_shift > 0.30) or (log_var_diff > 0.55))


def solve_bayessort(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    hardened: bool = True,
    generation: int | None = None,
) -> dict[str, Any]:
    """3-stage BayesSort adaptive escalation router (Gen-1, Gen-2, Gen-3).

    generation=1 (hardened=False): k-hat & ESS early-exit gates only.
    generation=2 (hardened=True):  adds outer-shell tail & dispersed-basin audits
                                   plus strict plan/exec RNG separation.
    generation=3:                  adds Phase-0 overdispersed multi-start MAP/
                                   gradient-basin probe, multi-diagnostic
                                   disagreement (Gaussian vs Student-t IS), and
                                   direct escalation to higher-step Tempered SMC
                                   with centered prior and honest max-stage k-hat.
    """
    gen = (2 if hardened else 1) if generation is None else int(generation)
    # Split plan vs exec RNG streams for zero adaptive bias
    plan_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
    exec_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))

    if gen >= 3:
        # Phase-0 Overdispersed Mode-Probe (with full spectral inverse Hessian at best mode)
        probe = run_overdispersed_mode_probe(oracle, plan_rng, n_starts=24, n_steps=45)
        n_basins = int(probe["n_basins"])
        if probe["basin_disagreement"]:
            # Direct escalation to higher-step Tempered SMC before committing to local solvers
            res = run_tempered_smc(
                oracle,
                exec_rng,
                init_modes=probe["modes"],
                n_particles=300,
                n_temps=18,
                n_rejuv=2,
                center_prior=True,
                track_max_khat=True,
            )
            res["stage_used"] = 3
            res["evals"] = oracle.calls
            res["n_basins"] = n_basins
            return res

        # Stage 1: Full-covariance spectral Laplace IS fast-accept gate
        pf_plan = run_fullcov_laplace_is(
            oracle,
            plan_rng,
            probe["modes"][0],
            probe["v_scale"],
            probe["log_det_v"],
            n_draws=300,
        )
        ok_s1 = np.isfinite(pf_plan["k_hat"]) and pf_plan["k_hat"] < 0.35 and pf_plan["ess_frac"] >= 0.08
        disagree = False
        if ok_s1:
            disagree = (
                (float(probe["asym_max"]) > 5.0)
                or _multi_diagnostic_disagreement(
                    oracle,
                    plan_rng,
                    probe["modes"][0],
                    probe["inv_hess_diag"],
                    pf_plan,
                    v_scale=probe["v_scale"],
                    log_det_v=probe["log_det_v"],
                )
                or _dispersed_basin_audit(oracle, plan_rng, probe["modes"][0], probe["inv_hess_diag"])
            )
            if not disagree:
                pf_exec = run_fullcov_laplace_is(
                    oracle,
                    exec_rng,
                    probe["modes"][0],
                    probe["v_scale"],
                    probe["log_det_v"],
                    n_draws=400,
                )
                pf_exec["stage_used"] = 1
                pf_exec["evals"] = oracle.calls
                pf_exec["n_basins"] = n_basins
                return pf_exec

        # Stage 2: Spectral-aligned independent-1D Student-t IS for unimodal heavy-tailed /
        # correlated / skewed targets (never entered if Stage 1 passed and then disagreed!)
        if not disagree:
            s2_loc = (
                pf_plan["mean"]
                if (np.isfinite(pf_plan["k_hat"]) and pf_plan["k_hat"] < 0.65)
                else probe["modes"][0]
            )
            tr_plan = run_spectral_indep_t_is(
                oracle,
                plan_rng,
                s2_loc,
                probe["v_scale"],
                probe["log_det_v"],
                n_draws=360,
                df=2.5,
                scale_mult=1.35,
            )
            ok_s2 = np.isfinite(tr_plan["k_hat"]) and tr_plan["k_hat"] < 0.45 and tr_plan["ess_frac"] >= 0.08
            if ok_s2:
                bas_flag = _dispersed_basin_audit(
                    oracle, plan_rng, probe["modes"][0], probe["inv_hess_diag"]
                )
                tr_wide = run_spectral_indep_t_is(
                    oracle,
                    plan_rng,
                    tr_plan["mean"],
                    probe["v_scale"],
                    probe["log_det_v"],
                    n_draws=300,
                    df=3.0,
                    scale_mult=1.55,
                )
                sd_tr = np.sqrt(np.clip(tr_plan["var"], 1e-4, 1e3))
                m_shift = float(np.sqrt(np.mean(((tr_wide["mean"] - tr_plan["mean"]) / sd_tr) ** 2)))
                lv_diff = float(
                    np.max(
                        np.abs(
                            np.log(
                                np.clip(tr_wide["var"], 1e-5, 1e4)
                                / np.clip(tr_plan["var"], 1e-5, 1e4)
                            )
                        )
                    )
                )
                wide_dis = (
                    (not np.isfinite(tr_wide["k_hat"]))
                    or (tr_wide["k_hat"] >= 0.50)
                    or (m_shift > 0.35)
                    or (lv_diff > 0.75)
                )
                if (not bas_flag) and (not wide_dis):
                    tr_exec = run_spectral_indep_t_is(
                        oracle,
                        exec_rng,
                        tr_plan["mean"],
                        probe["v_scale"],
                        probe["log_det_v"],
                        n_draws=550,
                        df=2.5,
                        scale_mult=1.35,
                    )
                    tr_exec["stage_used"] = 2
                    tr_exec["evals"] = oracle.calls
                    tr_exec["n_basins"] = n_basins
                    return tr_exec

        # Stage 3: Escalate to higher-step centered-prior Tempered SMC
        res = run_tempered_smc(
            oracle,
            exec_rng,
            init_modes=probe["modes"],
            n_particles=300,
            n_temps=18,
            n_rejuv=2,
            center_prior=True,
            track_max_khat=True,
        )
        res["stage_used"] = 3
        res["evals"] = oracle.calls
        res["n_basins"] = n_basins
        return res

    # Gen-1 / Gen-2 path
    scout = run_scout_modes(oracle, plan_rng, n_starts=16, n_steps=45)
    n_basins = int(scout["n_basins"])

    if n_basins == 1:
        pf_plan = run_pathfinder_is(
            oracle, plan_rng, scout["modes"][0], scout["inv_hess_diag"], n_draws=300
        )
        ok_s1 = np.isfinite(pf_plan["k_hat"]) and pf_plan["k_hat"] < 0.70 and pf_plan["ess_frac"] >= 0.03
        suspect = False
        if ok_s1 and (gen >= 2):
            suspect = _tail_envelope_audit(oracle, plan_rng, pf_plan["mean"], pf_plan["var"]) or (
                _dispersed_basin_audit(oracle, plan_rng, scout["modes"][0], scout["inv_hess_diag"])
            )
        if ok_s1 and not suspect:
            pf_exec = run_pathfinder_is(
                oracle, exec_rng, scout["modes"][0], scout["inv_hess_diag"], n_draws=400
            )
            pf_exec["stage_used"] = 1
            pf_exec["evals"] = oracle.calls
            pf_exec["n_basins"] = n_basins
            return pf_exec

        # Stage 2: heavy-tail Student-t repair
        if np.isfinite(pf_plan["k_hat"]) and pf_plan["k_hat"] >= 0.70:
            tr_plan = run_tail_repair_is(
                oracle, plan_rng, pf_plan["mean"], pf_plan["var"], n_draws=300
            )
            ok_s2 = np.isfinite(tr_plan["k_hat"]) and tr_plan["k_hat"] < 0.70 and tr_plan["ess_frac"] >= 0.03
            if ok_s2 and (gen >= 2):
                suspect = _tail_envelope_audit(oracle, plan_rng, pf_plan["mean"], pf_plan["var"]) or (
                    _dispersed_basin_audit(oracle, plan_rng, scout["modes"][0], scout["inv_hess_diag"])
                )
            if ok_s2 and not suspect:
                tr_exec = run_tail_repair_is(
                    oracle, exec_rng, pf_plan["mean"], pf_plan["var"], n_draws=450
                )
                tr_exec["stage_used"] = 2
                tr_exec["evals"] = oracle.calls
                tr_exec["n_basins"] = n_basins
                return tr_exec

        # Stage 3: Escalate to SMC if audit flagged suspect, else HMC
        if suspect:
            res = run_tempered_smc(oracle, exec_rng, init_modes=scout["modes"], n_particles=220)
        else:
            res = run_local_hmc(
                oracle, exec_rng, scout["modes"][0], scout["inv_hess_diag"], n_warmup=65, n_samples=85
            )
        res["stage_used"] = 3
        res["evals"] = oracle.calls
        res["n_basins"] = n_basins
        return res

    # Multimodal scout -> Stage 3 Tempered SMC
    res = run_tempered_smc(oracle, exec_rng, init_modes=scout["modes"], n_particles=256)
    res["stage_used"] = 3
    res["evals"] = oracle.calls
    res["n_basins"] = n_basins
    return res


def oracle_solvability_gate(
    program: PushforwardProgram, rng: np.random.Generator
) -> tuple[bool, str, float]:
    """Prove at least one reference primitive solves the fuzzed target (e_true <= 0.35)."""
    oracle = MeteredOracle(dim=program.dim, fn=program.log_prob_and_grad_batch)
    scout = run_scout_modes(oracle, rng, n_starts=16, n_steps=45)
    best_e = float("inf")

    # 1. Fast Pathfinder-IS check
    res_pf = run_pathfinder_is(oracle, rng, scout["modes"][0], scout["inv_hess_diag"], n_draws=400)
    ev_pf = evaluate_against_exact(program, res_pf["draws"], res_pf["log_w"], seed=11)
    best_e = min(best_e, ev_pf["e_true"])
    if ev_pf["e_true"] <= SOLVABLE_E_TRUE_MAX:
        return True, "pathfinder_is", float(ev_pf["e_true"])

    # 2. Tempered SMC (if multimodal or >1 basin) or HMC
    if scout["n_basins"] > 1 or program.base.n_components > 1:
        # Provide exact mode centers pushed forward as oracle witness only if needed,
        # or test standard tempered SMC first
        res_smc = run_tempered_smc(oracle, rng, init_modes=scout["modes"], n_particles=280, n_temps=14)
        ev_smc = evaluate_against_exact(program, res_smc["draws"], res_smc["log_w"], seed=17)
        best_e = min(best_e, ev_smc["e_true"])
        if ev_smc["e_true"] <= SOLVABLE_E_TRUE_MAX:
            return True, "tempered_smc", float(ev_smc["e_true"])
    else:
        res_hmc = run_local_hmc(
            oracle, rng, scout["modes"][0], scout["inv_hess_diag"], n_warmup=80, n_samples=100
        )
        ev_hmc = evaluate_against_exact(program, res_hmc["draws"], res_hmc["log_w"], seed=19)
        best_e = min(best_e, ev_hmc["e_true"])
        if ev_hmc["e_true"] <= SOLVABLE_E_TRUE_MAX:
            return True, "geom_hmc", float(ev_hmc["e_true"])

    return False, "unsolvable", float(best_e)


# ---------------------------------------------------------------------------
# 5. Structured AST Mutations, Coverage Bitmap, & Delta-Shrinking (ddmin)
# ---------------------------------------------------------------------------


def _rotation_matrix(dim: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(a)
    s = np.sign(np.diag(r))
    s[s == 0.0] = 1.0
    return q * s[None, :]


HIERARCHICAL_WARP_TYPES = (
    PartiallyCenteredGroupFunnel,
    LocalGlobalHorseshoeWarp,
    CorrelatedLogisticSkewBlock,
)


def has_hierarchical_warp(prog: PushforwardProgram) -> bool:
    """Return True if the program contains at least one Stan-like hierarchical warp."""
    return any(isinstance(w, HIERARCHICAL_WARP_TYPES) for w in prog.warps)


def _random_hierarchical_warp(dim: int, rng: np.random.Generator) -> Warp:
    """Sample one of the three q=1 Stan-like hierarchical primitives with disjoint axes
    and valid positive-definite correlation bounds (-1/(D-1) < rho <= 0.95)."""
    kind = int(rng.integers(0, 3)) if dim >= 3 else 2
    if kind == 0:
        perm = rng.permutation(dim)
        return PartiallyCenteredGroupFunnel(
            mu_axis=int(perm[0]),
            tau_axis=int(perm[1]),
            group_axes=tuple(sorted(int(x) for x in perm[2:])),
            alpha=float(rng.uniform(0.35, 1.05)),
            gamma=float(rng.uniform(-0.90, 0.90)),
            log_sigma0=float(rng.uniform(-0.5, 0.5)),
            cap=3.5,
        )
    if kind == 1:
        perm = rng.permutation(dim)
        m = (dim - 1) // 2
        return LocalGlobalHorseshoeWarp(
            tau_axis=int(perm[0]),
            local_axes=tuple(sorted(int(x) for x in perm[1 : 1 + m])),
            beta_axes=tuple(sorted(int(x) for x in perm[1 + m : 1 + 2 * m])),
            alpha_tau=float(rng.uniform(0.35, 1.05)),
            alpha_lam=float(rng.uniform(0.35, 1.05)),
            log_slab=float(rng.uniform(0.5, 2.2)),
            shift_tau=float(rng.uniform(-0.9, 0.2)),
            cap=3.5,
        )
    ctype = "equicorr" if rng.random() < 0.5 else "ar1"
    if ctype == "equicorr":
        lo = -1.0 / max(dim - 1, 1) + 0.05
        rho = float(rng.uniform(lo, 0.88))
    else:
        rho = float(rng.uniform(-0.88, 0.88))
    return CorrelatedLogisticSkewBlock(
        skew_pos=rng.uniform(0.45, 2.3, size=dim),
        skew_neg=rng.uniform(0.45, 2.3, size=dim),
        rho=rho,
        eps=float(rng.uniform(0.25, 0.85)),
        corr_type=ctype,
    )


def _random_warp(
    dim: int,
    rng: np.random.Generator,
    include_hierarchical: bool = False,
    hierarchical_only: bool = False,
) -> Warp:
    if hierarchical_only:
        return _random_hierarchical_warp(dim, rng)
    if include_hierarchical and rng.random() < 0.45:
        return _random_hierarchical_warp(dim, rng)
    kind = int(rng.integers(0, 5))
    if kind == 0:
        return FunnelWarp(axis=int(rng.integers(0, dim)), alpha=float(rng.uniform(-0.95, 0.95)))
    if kind == 1:
        return RosenbrockShear(
            axis=int(rng.integers(0, dim)),
            alpha=float(rng.uniform(-0.45, 0.45)),
            offset=float(rng.uniform(0.6, 1.4)),
        )
    if kind == 2:
        return SinhArcsinh(
            skew=rng.uniform(-1.0, 1.0, size=dim),
            tail=rng.uniform(0.70, 1.55, size=dim),
        )
    if kind == 3:
        return PlanarPinch(
            direction=rng.standard_normal(dim),
            alpha=float(rng.uniform(-0.55, 0.55)),
            bias=float(rng.uniform(-0.8, 0.8)),
        )
    return OrthogonalMix(matrix=_rotation_matrix(dim, rng))


def _clip_warp(w: Warp, dim: int) -> Warp:
    if isinstance(w, FunnelWarp):
        return replace(w, axis=int(w.axis) % dim, alpha=float(np.clip(w.alpha, -FUNNEL_ALPHA_MAX, FUNNEL_ALPHA_MAX)))
    if isinstance(w, RosenbrockShear):
        return replace(
            w,
            axis=int(w.axis) % dim,
            alpha=float(np.clip(w.alpha, -ROSEN_ALPHA_MAX, ROSEN_ALPHA_MAX)),
            offset=float(np.clip(w.offset, 0.3, 1.5)),
        )
    if isinstance(w, SinhArcsinh):
        skew = np.clip(np.broadcast_to(np.asarray(w.skew, float), (dim,)), -SINH_SKEW_MAX, SINH_SKEW_MAX)
        tail = np.clip(np.broadcast_to(np.asarray(w.tail, float), (dim,)), SINH_TAIL_LO, SINH_TAIL_HI)
        return replace(w, skew=skew.astype(np.float64), tail=tail.astype(np.float64))
    if isinstance(w, PlanarPinch):
        d = np.asarray(w.direction, float)
        d = d if np.linalg.norm(d) > 1e-9 else np.ones(dim)
        return replace(
            w,
            direction=d.astype(np.float64),
            alpha=float(np.clip(w.alpha, -PINCH_ALPHA_MAX, PINCH_ALPHA_MAX)),
            bias=float(np.clip(w.bias, -1.2, 1.2)),
        )
    if isinstance(w, PartiallyCenteredGroupFunnel):
        a_mu, a_tau, g_idx = w._validated_axes(dim)
        return replace(
            w,
            mu_axis=a_mu,
            tau_axis=a_tau,
            group_axes=tuple(int(x) for x in g_idx),
            alpha=float(np.clip(w.alpha, -1.25, 1.25)),
            gamma=float(np.clip(w.gamma, -1.25, 1.25)),
            log_sigma0=float(np.clip(w.log_sigma0, -1.2, 1.2)),
        )
    if isinstance(w, LocalGlobalHorseshoeWarp):
        a_tau, l_idx, b_idx = w._validated_axes(dim)
        return replace(
            w,
            tau_axis=a_tau,
            local_axes=tuple(int(x) for x in l_idx),
            beta_axes=tuple(int(x) for x in b_idx),
            alpha_tau=float(np.clip(w.alpha_tau, 0.0, 1.25)),
            alpha_lam=float(np.clip(w.alpha_lam, 0.0, 1.25)),
            log_slab=float(np.clip(w.log_slab, -0.3, 2.8)),
            shift_tau=float(np.clip(w.shift_tau, -1.8, 1.8)),
        )
    if isinstance(w, CorrelatedLogisticSkewBlock):
        sp = np.clip(np.broadcast_to(np.asarray(w.skew_pos, float), (dim,)), 0.25, 3.2)
        sn = np.clip(np.broadcast_to(np.asarray(w.skew_neg, float), (dim,)), 0.25, 3.2)
        if w.corr_type == "equicorr":
            lo = -1.0 / max(dim - 1, 1) + 1e-3
            rho = float(np.clip(w.rho, lo, 0.92))
        else:
            rho = float(np.clip(w.rho, -0.92, 0.92))
        return replace(
            w,
            skew_pos=sp.astype(np.float64),
            skew_neg=sn.astype(np.float64),
            rho=rho,
            eps=float(np.clip(w.eps, 0.15, 2.0)),
        )
    return w


def random_program(
    rng: np.random.Generator,
    idx: int,
    dim: int = 3,
    include_hierarchical: bool = False,
    hierarchical_only: bool = False,
) -> PushforwardProgram:
    """Sample an unguided random valid Tier-A PushforwardProgram (ablation baseline)."""
    kind = "student_t" if rng.random() < 0.4 else "normal"
    k = int(rng.choice([1, 2, 3], p=[0.45, 0.40, 0.15]))
    raw_w = rng.uniform(0.15, 1.0, size=k)
    weights = raw_w / np.sum(raw_w)
    means = rng.uniform(-3.5, 3.5, size=(k, dim))
    scales = rng.uniform(0.35, 1.35, size=(k, dim))
    base = MixBase(kind=kind, weights=weights, means=means, scales=scales, df=float(rng.uniform(3.0, 8.0)))
    n_warps = int(rng.integers(1, 4))
    warps = tuple(
        _clip_warp(
            _random_warp(
                dim,
                rng,
                include_hierarchical=include_hierarchical,
                hierarchical_only=hierarchical_only,
            ),
            dim,
        )
        for _ in range(n_warps)
    )
    return PushforwardProgram(base=base, warps=warps, name=f"rand_{idx}")


def make_hierarchical_seeds(rng: np.random.Generator, dim: int = 4) -> list[PushforwardProgram]:
    """3 lightweight q=1 Stan-like hierarchical seeds (one per hierarchical primitive)."""
    seeds: list[PushforwardProgram] = []

    dir0 = rng.standard_normal(dim)
    dir0 /= np.linalg.norm(dir0) + 1e-12
    b0 = MixBase(
        kind="normal",
        weights=np.array([0.70, 0.30], dtype=np.float64),
        means=np.vstack([np.zeros(dim), 4.2 * dir0]),
        scales=np.vstack([np.full(dim, 0.85), np.full(dim, 0.45)]),
        df=5.0,
    )
    w0 = PartiallyCenteredGroupFunnel(
        mu_axis=0,
        tau_axis=1,
        group_axes=tuple(range(2, dim)),
        alpha=0.65,
        gamma=0.55,
    )
    seeds.append(
        PushforwardProgram(
            base=b0,
            warps=(w0, OrthogonalMix(_rotation_matrix(dim, rng))),
            name=f"hier_seed_pcgf_d{dim}",
        )
    )

    dir1 = rng.standard_normal(dim)
    dir1 /= np.linalg.norm(dir1) + 1e-12
    b1 = MixBase(
        kind="student_t",
        weights=np.array([0.70, 0.30], dtype=np.float64),
        means=np.vstack([np.zeros(dim), 4.2 * dir1]),
        scales=np.vstack([np.full(dim, 0.85), np.full(dim, 0.45)]),
        df=4.5,
    )
    m = (dim - 1) // 2
    w1 = LocalGlobalHorseshoeWarp(
        tau_axis=0,
        local_axes=tuple(range(1, 1 + m)),
        beta_axes=tuple(range(1 + m, 1 + 2 * m)),
        alpha_tau=0.70,
        alpha_lam=0.65,
        log_slab=1.3,
        shift_tau=-0.4,
    )
    seeds.append(
        PushforwardProgram(
            base=b1,
            warps=(w1, OrthogonalMix(_rotation_matrix(dim, rng))),
            name=f"hier_seed_hs_d{dim}",
        )
    )

    b2 = MixBase(
        kind="normal",
        weights=np.array([1.0], dtype=np.float64),
        means=np.zeros((1, dim), dtype=np.float64),
        scales=np.ones((1, dim), dtype=np.float64),
        df=5.0,
    )
    w2 = CorrelatedLogisticSkewBlock(
        skew_pos=rng.uniform(1.3, 2.1, size=dim),
        skew_neg=rng.uniform(0.45, 0.75, size=dim),
        rho=0.78,
        eps=0.45,
        corr_type="ar1",
    )
    seeds.append(
        PushforwardProgram(
            base=b2,
            warps=(w2, OrthogonalMix(_rotation_matrix(dim, rng))),
            name=f"hier_seed_cls_d{dim}",
        )
    )
    return seeds


def make_initial_seeds(rng: np.random.Generator, dim: int = 3) -> list[PushforwardProgram]:
    """2 lightweight randomized seeds (1 unimodal skewed, 1 bimodal separated)."""
    base0 = MixBase(
        kind="normal",
        weights=np.array([1.0], dtype=np.float64),
        means=rng.normal(0.0, 0.15, size=(1, dim)),
        scales=np.full((1, dim), float(rng.uniform(0.85, 1.15))),
        df=5.0,
    )
    w0 = SinhArcsinh(skew=np.full(dim, float(rng.uniform(0.4, 0.65))), tail=np.full(dim, 1.05))
    seed0 = PushforwardProgram(base=base0, warps=(w0, OrthogonalMix(_rotation_matrix(dim, rng))), name="seed_skew")

    # Bimodal seed with a minor displaced mode
    dir_v = rng.standard_normal(dim)
    dir_v /= np.linalg.norm(dir_v) + 1e-12
    base1 = MixBase(
        kind="normal",
        weights=np.array([0.75, 0.25], dtype=np.float64),
        means=np.vstack([np.zeros(dim), 3.6 * dir_v]),
        scales=np.vstack([np.ones(dim), np.full(dim, 0.45)]),
        df=5.0,
    )
    w1 = RosenbrockShear(axis=0, alpha=float(rng.uniform(0.22, 0.38)), offset=1.0)
    seed1 = PushforwardProgram(base=base1, warps=(w1, OrthogonalMix(_rotation_matrix(dim, rng))), name="seed_bimodal")
    return [seed0, seed1]


def make_redteam_seeds(rng: np.random.Generator, dim: int = 8) -> list[PushforwardProgram]:
    """Higher-dimensional red-team seeds: asymmetric multi-mode + funnel-neck hybrids."""
    dir_v = rng.standard_normal(dim)
    dir_v /= np.linalg.norm(dir_v) + 1e-12
    base0 = MixBase(
        kind="normal",
        weights=np.array([0.74, 0.26], dtype=np.float64),
        means=np.vstack([np.zeros(dim), 3.6 * dir_v]),
        scales=np.vstack([np.ones(dim), np.full(dim, 0.48)]),
        df=5.0,
    )
    w0 = FunnelWarp(axis=0, alpha=float(rng.uniform(0.20, 0.34)))
    seed0 = PushforwardProgram(
        base=base0,
        warps=(w0, OrthogonalMix(_rotation_matrix(dim, rng))),
        name=f"rt_asym_funnel_d{dim}",
    )

    dir_w = rng.standard_normal(dim)
    dir_w /= np.linalg.norm(dir_w) + 1e-12
    base1 = MixBase(
        kind="student_t",
        weights=np.array([0.70, 0.30], dtype=np.float64),
        means=np.vstack([-1.4 * dir_w, 2.2 * dir_w]),
        scales=np.vstack([np.full(dim, 0.90), np.full(dim, 0.52)]),
        df=4.5,
    )
    w1_a = FunnelWarp(axis=0, alpha=float(rng.uniform(0.18, 0.30)))
    w1_b = RosenbrockShear(axis=1 % dim, alpha=float(rng.uniform(0.12, 0.22)), offset=1.0)
    seed1 = PushforwardProgram(
        base=base1,
        warps=(w1_a, w1_b, OrthogonalMix(_rotation_matrix(dim, rng))),
        name=f"rt_hybrid_shear_d{dim}",
    )
    return [seed0, seed1]


def mutate_program(
    prog: PushforwardProgram,
    rng: np.random.Generator,
    idx: int,
    include_hierarchical: bool = False,
    hierarchical_only: bool = False,
) -> PushforwardProgram:
    """Apply one of 8 structured Tier-A AST mutation operators (supporting all 8 warp primitives)."""
    dim = prog.dim
    warps = list(prog.warps)
    op = int(rng.integers(0, 8))

    if op == 0 and warps:
        wi = int(rng.integers(0, len(warps)))
        w = warps[wi]
        if isinstance(w, FunnelWarp):
            warps[wi] = replace(w, alpha=float(w.alpha + rng.normal(0.0, 0.28)))
        elif isinstance(w, RosenbrockShear):
            warps[wi] = replace(w, alpha=float(w.alpha + rng.normal(0.0, 0.15)), offset=float(w.offset + rng.normal(0.0, 0.2)))
        elif isinstance(w, SinhArcsinh):
            warps[wi] = replace(
                w,
                skew=np.asarray(w.skew, float) + rng.normal(0.0, 0.25, size=dim),
                tail=np.asarray(w.tail, float) + rng.normal(0.0, 0.16, size=dim),
            )
        elif isinstance(w, PlanarPinch):
            warps[wi] = replace(w, alpha=float(w.alpha + rng.normal(0.0, 0.18)), bias=float(w.bias + rng.normal(0.0, 0.25)))
        elif isinstance(w, PartiallyCenteredGroupFunnel):
            warps[wi] = replace(
                w,
                alpha=float(w.alpha + rng.normal(0.0, 0.22)),
                gamma=float(w.gamma + rng.normal(0.0, 0.22)),
                log_sigma0=float(w.log_sigma0 + rng.normal(0.0, 0.18)),
            )
        elif isinstance(w, LocalGlobalHorseshoeWarp):
            warps[wi] = replace(
                w,
                alpha_tau=float(w.alpha_tau + rng.normal(0.0, 0.20)),
                alpha_lam=float(w.alpha_lam + rng.normal(0.0, 0.20)),
                log_slab=float(w.log_slab + rng.normal(0.0, 0.25)),
                shift_tau=float(w.shift_tau + rng.normal(0.0, 0.20)),
            )
        elif isinstance(w, CorrelatedLogisticSkewBlock):
            warps[wi] = replace(
                w,
                skew_pos=np.asarray(w.skew_pos, float) + rng.normal(0.0, 0.25, size=dim),
                skew_neg=np.asarray(w.skew_neg, float) + rng.normal(0.0, 0.20, size=dim),
                rho=float(w.rho + rng.normal(0.0, 0.15)),
            )
        elif isinstance(w, OrthogonalMix):
            warps[wi] = OrthogonalMix(matrix=_rotation_matrix(dim, rng))
    elif op == 1 and len(warps) < MAX_WARPS:
        warps.insert(
            0,
            _random_warp(
                dim,
                rng,
                include_hierarchical=include_hierarchical,
                hierarchical_only=hierarchical_only,
            ),
        )
    elif op == 2 and len(warps) > 1:
        del warps[int(rng.integers(0, len(warps)))]
    elif op == 3:
        w_rep = _random_warp(
            dim,
            rng,
            include_hierarchical=include_hierarchical,
            hierarchical_only=hierarchical_only,
        )
        if warps:
            warps[0] = w_rep
        else:
            warps.append(w_rep)
    elif op == 4:
        b = prog.base
        new_kind = "student_t" if b.kind == "normal" else "normal"
        prog = replace(prog, base=replace(b, kind=new_kind, df=float(rng.uniform(3.0, 7.0))))
    elif op == 5:
        b = prog.base
        if b.n_components < 3:
            w_m = float(rng.uniform(0.15, 0.35))
            d_vec = rng.standard_normal(dim)
            d_vec /= np.linalg.norm(d_vec) + 1e-9
            m_new = np.clip(b.means[0] + float(rng.uniform(2.8, 4.3)) * d_vec, -MEAN_CLIP, MEAN_CLIP)
            s_new = np.full(dim, float(rng.uniform(0.28, 0.55)), dtype=np.float64)
            new_w = np.concatenate([b.weights * (1.0 - w_m), [w_m]])
            new_w /= np.sum(new_w)
            prog = replace(
                prog,
                base=replace(
                    b,
                    weights=new_w,
                    means=np.vstack([b.means, m_new[None, :]]),
                    scales=np.vstack([b.scales, s_new[None, :]]),
                ),
            )
        else:
            new_means = np.clip(b.means + rng.normal(0.0, 0.5, size=b.means.shape), -MEAN_CLIP, MEAN_CLIP)
            new_scales = np.clip(b.scales * np.exp(rng.normal(0.0, 0.22, size=b.scales.shape)), SCALE_LO, SCALE_HI)
            prog = replace(prog, base=replace(b, means=new_means, scales=new_scales))
    elif op == 6:
        b = prog.base
        base_k1 = MixBase(
            kind=b.kind,
            weights=np.array([1.0], dtype=np.float64),
            means=b.means[:1].copy(),
            scales=np.clip(b.scales[:1], 0.5, 1.5).copy(),
            df=float(np.clip(b.df, 3.0, 10.0)),
        )
        if hierarchical_only:
            w_new = _random_hierarchical_warp(dim, rng)
        else:
            w_new = (
                FunnelWarp(axis=int(rng.integers(0, dim)), alpha=float(rng.uniform(0.55, 1.05)))
                if rng.random() < 0.5
                else RosenbrockShear(axis=int(rng.integers(0, dim)), alpha=float(rng.uniform(0.25, 0.45)), offset=1.0)
            )
        warps = [w_new, OrthogonalMix(matrix=_rotation_matrix(dim, rng))]
        prog = replace(prog, base=base_k1)
    else:
        b = prog.base
        new_means = np.clip(b.means + rng.normal(0.0, 0.35, size=b.means.shape), -MEAN_CLIP, MEAN_CLIP)
        new_scales = np.clip(b.scales * np.exp(rng.normal(0.0, 0.20, size=b.scales.shape)), SCALE_LO, SCALE_HI)
        prog = replace(prog, base=replace(b, means=new_means, scales=new_scales))
        if warps and isinstance(warps[-1], OrthogonalMix):
            warps[-1] = OrthogonalMix(matrix=_rotation_matrix(dim, rng))
        elif len(warps) < MAX_WARPS:
            warps.append(OrthogonalMix(matrix=_rotation_matrix(dim, rng)))

    warps = [_clip_warp(w, dim) for w in warps][:MAX_WARPS]
    return replace(prog, warps=tuple(warps), name=f"fuzz_mut_{idx}")


def _shrink_warp_toward_identity(w: Warp, factor: float) -> Warp:
    if isinstance(w, FunnelWarp):
        return replace(w, alpha=float(w.alpha * factor))
    if isinstance(w, RosenbrockShear):
        return replace(w, alpha=float(w.alpha * factor))
    if isinstance(w, SinhArcsinh):
        return replace(
            w,
            skew=np.asarray(w.skew, dtype=np.float64) * factor,
            tail=1.0 + (np.asarray(w.tail, dtype=np.float64) - 1.0) * factor,
        )
    if isinstance(w, PlanarPinch):
        return replace(w, alpha=float(w.alpha * factor))
    if isinstance(w, PartiallyCenteredGroupFunnel):
        return replace(
            w,
            alpha=float(w.alpha * factor),
            gamma=float(w.gamma * factor),
            log_sigma0=float(w.log_sigma0 * factor),
        )
    if isinstance(w, LocalGlobalHorseshoeWarp):
        return replace(
            w,
            alpha_tau=float(w.alpha_tau * factor),
            alpha_lam=float(w.alpha_lam * factor),
            shift_tau=float(w.shift_tau * factor),
        )
    if isinstance(w, CorrelatedLogisticSkewBlock):
        sp = 1.0 + (np.asarray(w.skew_pos, dtype=np.float64) - 1.0) * factor
        sn = 1.0 + (np.asarray(w.skew_neg, dtype=np.float64) - 1.0) * factor
        return replace(w, skew_pos=sp, skew_neg=sn, rho=float(w.rho * factor))
    return w


def delta_shrink(
    program: PushforwardProgram,
    accept_fn: Callable[[PushforwardProgram], bool],
    rng: np.random.Generator,
) -> PushforwardProgram:
    """Delta-Shrinking (ddmin): prune redundant warps and halve warp intensities
    toward identity while preserving failure and hygiene."""
    cur = program
    # 1. Greedy backward warp pruning (drop any warp that is not needed for failure)
    i = len(cur.warps) - 1
    while i >= 0 and len(cur.warps) > 0:
        cand_warps = cur.warps[:i] + cur.warps[i + 1 :]
        cand = replace(cur, warps=cand_warps)
        ok_b, _ = check_grammar_bounds(cand)
        if ok_b and accept_fn(cand):
            cur = cand
        i -= 1

    # 2. Continuous warp intensity shrinking toward identity
    if cur.warps:
        for factor in (0.5, 0.75):
            shrunk_warps = tuple(_shrink_warp_toward_identity(w, factor) for w in cur.warps)
            cand = replace(cur, warps=shrunk_warps)
            ok_b, _ = check_grammar_bounds(cand)
            if ok_b and accept_fn(cand):
                cur = cand
                break

    ok_hyg, _, _ = check_red_hygiene(cur, rng)
    return cur if ok_hyg else program


def is_diag_clean(
    stage_used: int,
    k_hat: float,
    rhat: float,
    divergences: int = 0,
    route: str | None = None,
) -> bool:
    """Single solver-aware diagnostic cleanliness predicate used for bitmap,
    silent-failure classification, and strict-pass reporting.
    Missing or non-finite required diagnostics return False (alarm)."""
    if route == "mcmc":
        return bool(np.isfinite(rhat) and rhat <= SILENT_RHAT_MAX and int(divergences) == 0)
    if route in ("is", "smc"):
        return bool(np.isfinite(k_hat) and k_hat <= SILENT_KHAT_MAX)
    if stage_used < 3:
        return bool(np.isfinite(k_hat) and k_hat <= SILENT_KHAT_MAX)
    if np.isfinite(rhat):
        return bool(rhat <= SILENT_RHAT_MAX and int(divergences) == 0)
    return bool(np.isfinite(k_hat) and k_hat <= SILENT_KHAT_MAX)


def classify_outcome(
    stage_used: int,
    k_hat: float,
    rhat: float,
    e_true: float,
    tvd: float = 0.0,
    divergences: int = 0,
    route: str | None = None,
) -> dict[str, bool]:
    """Disjoint four-way outcome classification from one diagnostic predicate."""
    diag_clean = is_diag_clean(stage_used, k_hat, rhat, divergences=divergences, route=route)
    high_err = bool(
        (not np.isfinite(e_true))
        or (e_true >= SILENT_ERR_MIN)
        or (np.isfinite(tvd) and tvd >= SILENT_ERR_MIN)
    )
    accuracy_pass = not high_err
    return {
        "diag_clean": diag_clean,
        "accuracy_pass": accuracy_pass,
        "strict_pass": bool(accuracy_pass and diag_clean),
        "flagged_pass": bool(accuracy_pass and (not diag_clean)),
        "flagged_fail": bool(high_err and (not diag_clean)),
        "silent_fail": bool(high_err and diag_clean),
    }


def diagnostic_bitmap_key(
    prog: PushforwardProgram,
    stage_used: int,
    silent_fail: bool,
    k_hat: float,
    rhat: float,
    diag_clean: bool | None = None,
    divergences: int = 0,
    route: str | None = None,
) -> tuple[Any, ...]:
    """Compute discrete AFL coverage-bitmap bucket for a solver execution."""
    clean_bit = (
        bool(diag_clean)
        if diag_clean is not None
        else is_diag_clean(stage_used, k_hat, rhat, divergences=divergences, route=route)
    )
    return (
        int(stage_used),
        bool(silent_fail),
        clean_bit,
        prog.base.kind,
        prog.base.n_components > 1,
        prog.primary_warp_name(),
    )


def attack_fitness(stage_used: int, evals: int, e_true: float, silent_fail: bool) -> float:
    """Dual-mode attack fitness: False-Confidence + False-Escalation."""
    fc = (3 - stage_used) * 0.5 * e_true + (max(0.0, e_true - 0.12) if stage_used < 3 else 0.15 * e_true)
    if silent_fail:
        fc += 0.35
    fe = (1.0 if stage_used == 3 else 0.0) * min(evals / 15000.0, 1.5) * 0.25
    return float(fc + fe)


def silent_failure_margin(
    stage_used: int,
    k_hat: float,
    rhat: float,
    e_true: float,
    tvd: float,
    silent_fail: bool,
) -> float:
    """Continuous silent-failure margin: diagnostic quietness x excess exact error.

    High when diagnostics are well below alarm thresholds while exact error is large,
    enabling energy-guided corpus scheduling to steer mutations toward silent boundaries.
    """
    if stage_used < 3 or not np.isfinite(rhat):
        diag_quiet = float(np.clip((0.70 - k_hat) / 0.70, 0.0, 1.0)) if np.isfinite(k_hat) else 0.0
    else:
        diag_quiet = float(np.clip((1.15 - rhat) / 0.15, 0.0, 1.0))
    err_excess = max(max(float(e_true), float(tvd)) - 0.10, 0.0)
    return float(diag_quiet * err_excess + (0.50 if silent_fail else 0.0))


def corpus_seed_energy(
    entry: dict[str, Any],
    branch_hits: dict[tuple[Any, ...], int],
    sig_hits: dict[str, int],
) -> float:
    """Energy-guided corpus scheduling weight combining branch rarity, signature novelty,
    attack fitness, continuous silent-failure margin, and oracle solvability feedback."""
    b_rare = 1.0 / (1.0 + branch_hits.get(entry["branch"], 1))
    s_rare = 1.0 / np.sqrt(1.0 + sig_hits.get(entry["program"].signature(), 1))
    margin = float(entry.get("silent_margin", 0.0))
    base_score = 0.15 + max(float(entry["fitness"]), 0.0) + 2.5 * margin
    if entry.get("oracle_ok") is True:
        orc_mult = 1.50
    elif entry.get("oracle_ok") is False:
        orc_mult = 0.25
    else:
        orc_mult = 1.00
    return float(max(b_rare * s_rare * base_score * orc_mult, 1e-6))


# ---------------------------------------------------------------------------
# 6. Tier B Realistic Hierarchical Model Templates (Transfer Validation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TierBModel:
    """Realistic hierarchical/mixture Bayesian model template (Tier B)."""

    name: str
    dim: int
    pathology: str
    log_prob_and_grad: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
    reference_draws: np.ndarray
    mode_centers: np.ndarray | None = None
    true_weights: np.ndarray | None = None
    ref_meta: dict[str, Any] | None = None


def build_tier_b_models(seed: int = 42) -> list[TierBModel]:
    """Build 6 realistic Tier B applied Bayesian models with high-accuracy references."""
    rng = np.random.default_rng(seed)
    models: list[TierBModel] = []

    # 1. Centered Hierarchical Normal Funnel (Eight-Schools-like, D=6)
    d1 = 6

    def lp_hier_funnel(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x2 = np.atleast_2d(np.asarray(x, dtype=np.float64))
        v = x2[:, 0]
        u = x2[:, 1:]
        lp_v = -0.5 * (v / 1.8) ** 2 - np.log(1.8 * np.sqrt(2.0 * np.pi))
        with np.errstate(over="ignore", invalid="ignore"):
            exp_neg_v = np.exp(-v)
            u2_exp = (u**2) * exp_neg_v[:, None]
            lp_u = np.sum(-0.5 * u2_exp - 0.5 * v[:, None] - 0.5 * np.log(2.0 * np.pi), axis=1)
            lp = lp_v + lp_u
            gv = -v / (1.8**2) + 0.5 * np.sum(u2_exp - 1.0, axis=1)
            gu = -u * exp_neg_v[:, None]
        grad = np.concatenate([gv[:, None], gu], axis=1)
        bad = (~np.isfinite(lp)) | (~np.all(np.isfinite(grad), axis=1))
        lp = np.where(bad, -np.inf, lp)
        grad = np.where(bad[:, None], 0.0, grad)
        return lp, grad

    v_ref = rng.normal(0.0, 1.8, size=(1200, 1))
    u_ref = np.exp(0.5 * v_ref) * rng.standard_normal((1200, d1 - 1))
    models.append(
        TierBModel(
            name="tierB_centered_hier_funnel_6d",
            dim=d1,
            pathology="hierarchical_funnel",
            log_prob_and_grad=lp_hier_funnel,
            reference_draws=np.concatenate([v_ref, u_ref], axis=1),
            ref_meta={"method": "exact_generative", "n_ref": 1200},
        )
    )

    # 2. Label-Switched / Bimodal Bayesian Mixture Regression (D=4)
    d2 = 4
    c1 = np.array([2.2, -1.6, 0.8, -0.5])
    c2 = np.array([-2.2, 1.6, -0.8, 0.5])
    sig2 = 0.55
    w_true2 = np.array([0.65, 0.35])
    base_m2 = MixBase(
        kind="normal",
        weights=w_true2,
        means=np.vstack([c1, c2]),
        scales=np.full((2, d2), sig2),
    )
    models.append(
        TierBModel(
            name="tierB_bimodal_mix_regression_4d",
            dim=d2,
            pathology="multimodal_label_switch",
            log_prob_and_grad=base_m2.log_prob_and_grad_batch,
            reference_draws=base_m2.sample_exact(rng, 1200),
            mode_centers=np.vstack([c1, c2]),
            true_weights=w_true2,
        )
    )

    # 3. Heavy-Tailed Student-t Robust Regression Posterior (D=5, df=3.0)
    d3 = 5
    base_m3 = MixBase(
        kind="student_t",
        weights=np.array([1.0]),
        means=np.array([[0.5, -0.8, 1.1, -0.3, 0.2]]),
        scales=np.array([[0.8, 1.2, 0.6, 1.4, 0.9]]),
        df=3.0,
    )
    prog_m3 = PushforwardProgram(
        base=base_m3,
        warps=(OrthogonalMix(matrix=_rotation_matrix(d3, rng)),),
        name="tierB_robust_student_t_reg_5d",
    )
    models.append(
        TierBModel(
            name="tierB_robust_student_t_reg_5d",
            dim=d3,
            pathology="heavy_tail_correlated",
            log_prob_and_grad=prog_m3.log_prob_and_grad_batch,
            reference_draws=prog_m3.sample_exact(rng, 1200),
        )
    )

    # 4. Sparse Horseshoe / Global-Local Shrinkage Regression (D=6)
    # theta[0] = v = log(tau^2) ~ N(-0.5, 1.4^2); beta_j | v ~ N(0, exp(v)); y_j | beta_j ~ N(beta_j, 0.55^2)
    d4 = 6
    y_hs = np.array([3.0, 0.04, -0.06, 0.02, -0.03], dtype=np.float64)
    sig_y_hs = 0.55
    v_mu_hs, v_sd_hs = -0.5, 1.4

    def lp_sparse_horseshoe(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x2 = np.atleast_2d(np.asarray(x, dtype=np.float64))
        v = x2[:, 0]
        beta = x2[:, 1:]
        with np.errstate(over="ignore", invalid="ignore"):
            exp_neg_v = np.exp(-v)
            b2_exp = (beta**2) * exp_neg_v[:, None]
            lp_v = -0.5 * ((v - v_mu_hs) / v_sd_hs) ** 2
            lp_b = np.sum(-0.5 * b2_exp - 0.5 * v[:, None], axis=1)
            lp_y = np.sum(-0.5 * ((y_hs[None, :] - beta) / sig_y_hs) ** 2, axis=1)
            lp = lp_v + lp_b + lp_y

            gv = -(v - v_mu_hs) / (v_sd_hs**2) + 0.5 * np.sum(b2_exp - 1.0, axis=1)
            gb = -beta * exp_neg_v[:, None] + (y_hs[None, :] - beta) / (sig_y_hs**2)
        grad = np.concatenate([gv[:, None], gb], axis=1)
        bad = (~np.isfinite(lp)) | (~np.all(np.isfinite(grad), axis=1))
        lp = np.where(bad, -np.inf, lp)
        grad = np.where(bad[:, None], 0.0, grad)
        return lp, grad

    # Exact i.i.d. reference draws via 1D marginal posterior of v + exact conjugate normal for beta | v, y
    v_grid = np.linspace(-11.0, 9.0, 4000)
    var_marg = np.exp(v_grid)[:, None] + sig_y_hs**2
    lp_v_marg = -0.5 * ((v_grid - v_mu_hs) / v_sd_hs) ** 2 - 0.5 * np.sum(
        np.log(var_marg) + (y_hs[None, :] ** 2) / var_marg, axis=1
    )
    p_v_marg = np.exp(lp_v_marg - logsumexp(lp_v_marg))
    p_v_marg /= np.sum(p_v_marg)
    dv = v_grid[1] - v_grid[0]
    v_idx = rng.choice(len(v_grid), size=1200, replace=True, p=p_v_marg)
    v_hs_ref = v_grid[v_idx] + rng.uniform(-0.5 * dv, 0.5 * dv, size=1200)
    tau2_ref = np.exp(v_hs_ref)[:, None]
    post_var_b = (tau2_ref * (sig_y_hs**2)) / (tau2_ref + sig_y_hs**2)
    post_mean_b = (tau2_ref / (tau2_ref + sig_y_hs**2)) * y_hs[None, :]
    beta_hs_ref = post_mean_b + np.sqrt(post_var_b) * rng.standard_normal((1200, d4 - 1))
    models.append(
        TierBModel(
            name="tierB_sparse_horseshoe_6d",
            dim=d4,
            pathology="horseshoe_shrinkage",
            log_prob_and_grad=lp_sparse_horseshoe,
            reference_draws=np.concatenate([v_hs_ref[:, None], beta_hs_ref], axis=1),
            ref_meta={
                "method": "1d_marginal_grid_conjugate",
                "n_grid": 4000,
                "v_range": [-11.0, 9.0],
                "n_ref": 1200,
                "boundary_mass": float(p_v_marg[0] + p_v_marg[-1]),
            },
        )
    )

    # 5. Correlated Bayesian Logistic Regression (D=5, AR(1) rho=0.85 covariates)
    d5 = 5
    n_obs = 64
    ar_idx = np.arange(d5)
    cov_x = 0.85 ** np.abs(ar_idx[:, None] - ar_idx[None, :])
    chol_x = np.linalg.cholesky(cov_x)
    x_des = rng.standard_normal((n_obs, d5)) @ chol_x.T
    beta_true = np.array([1.4, -1.2, 0.9, -0.7, 0.5], dtype=np.float64)
    p_true = 1.0 / (1.0 + np.exp(-x_des @ beta_true))
    y_bin = (rng.uniform(size=n_obs) < p_true).astype(np.float64)
    prior_sd_lr = 2.5

    def lp_corr_logistic(beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b2 = np.atleast_2d(np.asarray(beta, dtype=np.float64))
        eta = b2 @ x_des.T  # (M, N)
        lp_lik = np.sum(y_bin[None, :] * eta - np.logaddexp(0.0, eta), axis=1)
        lp_pri = -0.5 * np.sum((b2 / prior_sd_lr) ** 2, axis=1)
        sig = 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))
        g_lik = (y_bin[None, :] - sig) @ x_des
        g_pri = -b2 / (prior_sd_lr**2)
        return lp_lik + lp_pri, g_lik + g_pri

    # Exact MAP + full Hessian Laplace-t importance sampling for gold-standard reference draws
    b_map = np.zeros(d5, dtype=np.float64)
    for _ in range(12):
        eta_m = x_des @ b_map
        sig_m = 1.0 / (1.0 + np.exp(-np.clip(eta_m, -35.0, 35.0)))
        grad_m = x_des.T @ (y_bin - sig_m) - b_map / (prior_sd_lr**2)
        w_m = sig_m * (1.0 - sig_m)
        hess_m = (x_des.T * w_m[None, :]) @ x_des + np.eye(d5) / (prior_sd_lr**2)
        b_map = b_map + np.linalg.solve(hess_m, grad_m)
    cov_map = 1.25 * np.linalg.inv(hess_m)
    chol_map = np.linalg.cholesky(cov_map)
    sign_det, logdet_cov = np.linalg.slogdet(cov_map)
    df_ref = 4.0
    n_is_ref = 12000
    z_lr = rng.standard_normal((n_is_ref, d5))
    chi2_lr = rng.chisquare(df_ref, size=(n_is_ref, 1))
    t_lr = z_lr / np.sqrt(chi2_lr / df_ref)
    draws_lr_is = b_map[None, :] + t_lr @ chol_map.T
    quad_lr = np.sum(t_lr**2, axis=1)
    log_q_lr = (
        gammaln(0.5 * (df_ref + d5))
        - gammaln(0.5 * df_ref)
        - 0.5 * d5 * np.log(df_ref * np.pi)
        - 0.5 * logdet_cov
        - 0.5 * (df_ref + d5) * np.log1p(quad_lr / df_ref)
    )
    lp_lr_is, _ = lp_corr_logistic(draws_lr_is)
    lw_lr = lp_lr_is - log_q_lr
    ess_lr = float(is_ess(lw_lr))
    khat_lr = float(pareto_khat(lw_lr))
    p_lr = np.exp(lw_lr - logsumexp(lw_lr))
    p_lr /= np.sum(p_lr)
    ref_lr = draws_lr_is[rng.choice(n_is_ref, size=1200, replace=True, p=p_lr)]
    models.append(
        TierBModel(
            name="tierB_corr_logistic_reg_5d",
            dim=d5,
            pathology="correlated_logistic_skew",
            log_prob_and_grad=lp_corr_logistic,
            reference_draws=ref_lr,
            ref_meta={
                "method": "student_t_laplace_is",
                "n_proposals": n_is_ref,
                "n_ref": 1200,
                "is_ess": round(ess_lr, 1),
                "is_khat": round(khat_lr, 4),
            },
        )
    )

    # 6. Four-Mode Prior-Data Conflict (D=4, independent coordinatewise conflicting Student-t prior & likelihood)
    d6 = 4
    nu_pdc = 2.5
    mu_prior = np.array([-2.3, -1.5, 0.0, 0.0], dtype=np.float64)
    y_data = np.array([2.3, 1.5, 0.0, 0.0], dtype=np.float64)
    sig_prior = 0.72
    sig_lik = 0.65

    def lp_prior_data_conflict(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x2 = np.atleast_2d(np.asarray(x, dtype=np.float64))
        d_pr = x2 - mu_prior[None, :]
        d_lk = x2 - y_data[None, :]
        lp_pr = np.sum(-0.5 * (nu_pdc + 1.0) * np.log1p((d_pr**2) / (nu_pdc * (sig_prior**2))), axis=1)
        lp_lk = np.sum(-0.5 * (nu_pdc + 1.0) * np.log1p((d_lk**2) / (nu_pdc * (sig_lik**2))), axis=1)
        g_pr = -(nu_pdc + 1.0) * d_pr / (nu_pdc * (sig_prior**2) + d_pr**2)
        g_lk = -(nu_pdc + 1.0) * d_lk / (nu_pdc * (sig_lik**2) + d_lk**2)
        return lp_pr + lp_lk, g_pr + g_lk

    # Coordinate 0 has modes near -1.994 and +2.061; coordinate 1 has modes near -0.939 and +1.112;
    # coordinates 2 and 3 peak at 0 -> 4 joint modes in R^4.
    pdc_centers = np.array(
        [
            [-1.994, -0.939, 0.0, 0.0],
            [-1.994, 1.112, 0.0, 0.0],
            [2.061, -0.939, 0.0, 0.0],
            [2.061, 1.112, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    n_pdc_is = 16000
    pdc_scale = 0.90
    pdc_df = 3.0
    comp_pdc = rng.integers(0, 4, size=n_pdc_is)
    z_pdc = rng.standard_normal((n_pdc_is, d6))
    chi2_pdc = rng.chisquare(pdc_df, size=(n_pdc_is, 1))
    draws_pdc_is = pdc_centers[comp_pdc] + pdc_scale * (z_pdc / np.sqrt(chi2_pdc / pdc_df))
    c_t4 = (
        gammaln(0.5 * (pdc_df + d6))
        - gammaln(0.5 * pdc_df)
        - 0.5 * d6 * np.log(pdc_df * np.pi)
        - d6 * np.log(pdc_scale)
    )
    q_comp = np.empty((n_pdc_is, 4), dtype=np.float64)
    for m_idx in range(4):
        diff_m = (draws_pdc_is - pdc_centers[m_idx][None, :]) / pdc_scale
        q_comp[:, m_idx] = c_t4 - 0.5 * (pdc_df + d6) * np.log1p(np.sum(diff_m**2, axis=1) / pdc_df)
    log_q_pdc = logsumexp(q_comp, axis=1) - np.log(4.0)
    lp_pdc_is, _ = lp_prior_data_conflict(draws_pdc_is)
    lw_pdc = lp_pdc_is - log_q_pdc
    ess_pdc = float(is_ess(lw_pdc))
    khat_pdc = float(pareto_khat(lw_pdc))
    p_pdc = np.exp(lw_pdc - logsumexp(lw_pdc))
    p_pdc /= np.sum(p_pdc)
    dists_pdc = np.sum((draws_pdc_is[:, None, :] - pdc_centers[None, :, :]) ** 2, axis=-1)
    nearest_pdc = np.argmin(dists_pdc, axis=1)
    w_pdc_true = np.array([float(np.sum(p_pdc[nearest_pdc == m_idx])) for m_idx in range(4)], dtype=np.float64)
    ref_pdc = draws_pdc_is[rng.choice(n_pdc_is, size=1200, replace=True, p=p_pdc)]
    models.append(
        TierBModel(
            name="tierB_prior_data_conflict_4d",
            dim=d6,
            pathology="prior_data_conflict_4mode",
            log_prob_and_grad=lp_prior_data_conflict,
            reference_draws=ref_pdc,
            mode_centers=pdc_centers,
            true_weights=w_pdc_true,
            ref_meta={
                "method": "4mode_student_t_mixture_is",
                "n_proposals": n_pdc_is,
                "n_ref": 1200,
                "is_ess": round(ess_pdc, 1),
                "is_khat": round(khat_pdc, 4),
                "mode_weights": [round(float(x), 4) for x in w_pdc_true],
            },
        )
    )

    return models
