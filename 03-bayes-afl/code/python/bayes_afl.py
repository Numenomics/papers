"""Bayes-AFL: Coverage-Guided Adversarial Fuzzing for Bayesian Inference.

Clean, modular paper implementation adapted from Harlequin #108 (Bayes-AFL)
and #102 (BayesSort).

Key components:
  1. Constructive Pushforward Diffeomorphism AST (Tier A) with exact analytical
     forward, inverse, log-density, exact gradients, and exact i.i.d. sampling.
  2. Exact Latent-Space Mode-Weight TVD via soft Bayes responsibilities.
  3. Red Hygiene checks and Oracle Solvability Gate.
  4. Fast vectorized inference solvers (Local HMC, Laplace/Pathfinder IS,
     Tempered SMC, and BayesSort Gen-1 / Gen-2 adaptive routers) with standard
     diagnostics (rank-normalized split R-hat, PSIS Pareto k-hat, ESS).
  5. Diagnostic-Bitmap Coverage-Guided Fuzzer with branch-hit energy scheduling,
     8 structured AST mutation operators, and Delta-Shrinking (ddmin).
  6. Tier B realistic hierarchical model templates for real-world transfer.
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
    pareto_khat,
    sliced_wasserstein_distance,
)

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
        return u / (np.linalg.norm(u) + 1e-12)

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


Warp = FunnelWarp | RosenbrockShear | SinhArcsinh | PlanarPinch | OrthogonalMix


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
        return f"d{self.dim}:{self.base.kind}(K={self.base.n_components}):{w_names}"


# ---------------------------------------------------------------------------
# 2. Exact Ground-Truth Evaluation & Latent-Space Mode-TVD
# ---------------------------------------------------------------------------


def _resample_draws(
    draws: np.ndarray, log_w: np.ndarray, n_out: int, rng: np.random.Generator
) -> np.ndarray:
    lw = np.asarray(log_w, dtype=np.float64)
    if np.allclose(lw, lw[0], atol=1e-12):
        if len(draws) <= n_out:
            return draws
        idx = rng.choice(len(draws), size=n_out, replace=False)
        return draws[idx]
    lw = lw - logsumexp(lw)
    w = np.exp(lw)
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
    if not (2 <= dim <= 10):
        return False, f"dim={dim} out of [2, 10]"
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
        "div_rate": 0.0,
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
        "div_rate": 0.0,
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
        "k_hat": 0.0,
        "ess": float(len(draws)),
        "ess_frac": 1.0,
        "div_rate": float(n_div / max(1, n_chains * n_samples)),
    }


def run_tempered_smc(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    init_modes: np.ndarray | None = None,
    n_particles: int = 256,
    n_temps: int = 12,
    prior_scale: float = 3.2,
) -> dict[str, Any]:
    """Tempered SMC with adaptive-ESS schedule, systematic resampling, and HMC rejuvenation."""
    d = oracle.dim
    has_modes = init_modes is not None and len(init_modes) > 0
    if has_modes:
        modes = np.asarray(init_modes, dtype=np.float64)
        k_m = len(modes)
        m_scale = 0.85

        def log_prior_and_grad(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            lp_b = -0.5 * np.sum((x / prior_scale) ** 2, axis=1) - d * np.log(
                prior_scale * np.sqrt(2.0 * np.pi)
            )
            g_b = -x / (prior_scale**2)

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
        x_b = rng.normal(0.0, prior_scale, size=(n_broad, d))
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

    for k in range(n_temps):
        db = betas[k + 1] - betas[k]
        b_next = betas[k + 1]
        log_w = log_w + db * (lpt - lp0)
        lw_norm = log_w - logsumexp(log_w)
        w = np.exp(lw_norm)
        ess_frac = 1.0 / (n_particles * float(np.sum(w**2)))

        if ess_frac < 0.65:
            cdf = np.cumsum(w)
            u = (rng.uniform() + np.arange(n_particles)) / n_particles
            anc = np.clip(np.searchsorted(cdf, u), 0, n_particles - 1)
            x, lp0, g0, lpt, gt = x[anc], lp0[anc], g0[anc], lpt[anc], gt[anc]
            log_w = np.zeros(n_particles, dtype=np.float64)

        # 2 short preconditioned HMC rejuvenation steps
        std_x = np.clip(np.std(x, axis=0), 0.05, 5.0)
        step = 0.28 / np.sqrt(d)
        for _ in range(2):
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

    k_hat = float(pareto_khat(log_w))
    ess = float(is_ess(log_w))
    return {
        "draws": x,
        "log_w": log_w,
        "k_hat": k_hat,
        "ess": ess,
        "ess_frac": ess / n_particles,
        "rhat": float("nan"),
        "div_rate": 0.0,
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


def solve_bayessort(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    hardened: bool = True,
) -> dict[str, Any]:
    """3-stage BayesSort escalation cascade (#102).

    hardened=False: Gen-1 router (k-hat & ESS early-exit gates only).
    hardened=True:  Gen-2 router (adds outer-shell tail & dispersed-basin audits
                    plus strict plan/exec key separation).
    """
    # Split plan vs exec RNG streams for zero adaptive bias
    plan_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
    exec_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))

    scout = run_scout_modes(oracle, plan_rng, n_starts=16, n_steps=45)
    n_basins = int(scout["n_basins"])

    if n_basins == 1:
        pf_plan = run_pathfinder_is(
            oracle, plan_rng, scout["modes"][0], scout["inv_hess_diag"], n_draws=300
        )
        ok_s1 = np.isfinite(pf_plan["k_hat"]) and pf_plan["k_hat"] < 0.70 and pf_plan["ess_frac"] >= 0.03
        suspect = False
        if ok_s1 and hardened:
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
            if ok_s2 and hardened:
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


def _random_warp(dim: int, rng: np.random.Generator) -> Warp:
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
    return w


def random_program(rng: np.random.Generator, idx: int, dim: int = 3) -> PushforwardProgram:
    """Sample an unguided random valid Tier-A PushforwardProgram (ablation baseline)."""
    kind = "student_t" if rng.random() < 0.4 else "normal"
    k = int(rng.choice([1, 2, 3], p=[0.45, 0.40, 0.15]))
    raw_w = rng.uniform(0.15, 1.0, size=k)
    weights = raw_w / np.sum(raw_w)
    means = rng.uniform(-3.5, 3.5, size=(k, dim))
    scales = rng.uniform(0.35, 1.35, size=(k, dim))
    base = MixBase(kind=kind, weights=weights, means=means, scales=scales, df=float(rng.uniform(3.0, 8.0)))
    n_warps = int(rng.integers(1, 4))
    warps = tuple(_clip_warp(_random_warp(dim, rng), dim) for _ in range(n_warps))
    return PushforwardProgram(base=base, warps=warps, name=f"rand_{idx}")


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


def mutate_program(prog: PushforwardProgram, rng: np.random.Generator, idx: int) -> PushforwardProgram:
    """Apply one of 8 structured Tier-A AST mutation operators."""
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
        elif isinstance(w, OrthogonalMix):
            warps[wi] = OrthogonalMix(matrix=_rotation_matrix(dim, rng))
    elif op == 1 and len(warps) < MAX_WARPS:
        warps.insert(0, _random_warp(dim, rng))
    elif op == 2 and len(warps) > 1:
        del warps[int(rng.integers(0, len(warps)))]
    elif op == 3:
        if warps:
            warps[0] = _random_warp(dim, rng)
        else:
            warps.append(_random_warp(dim, rng))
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


def diagnostic_bitmap_key(
    prog: PushforwardProgram,
    stage_used: int,
    silent_fail: bool,
    k_hat: float,
    rhat: float,
) -> tuple[Any, ...]:
    """Compute discrete AFL coverage-bitmap bucket for a solver execution."""
    diag_clean = (
        (np.isfinite(k_hat) and k_hat <= SILENT_KHAT_MAX)
        if stage_used < 3
        else (np.isfinite(rhat) and rhat <= SILENT_RHAT_MAX)
    )
    return (
        int(stage_used),
        bool(silent_fail),
        bool(diag_clean),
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


def build_tier_b_models(seed: int = 42) -> list[TierBModel]:
    """Build 3 realistic Tier B hierarchical/mixture models with known references."""
    rng = np.random.default_rng(seed)
    models: list[TierBModel] = []

    # 1. Centered Hierarchical Normal Funnel (Eight-Schools-like, D=6)
    # theta[0] = log_tau, theta[1:] = group effects ~ N(0, exp(log_tau)^2)
    # Exact analytical sampling via hierarchical generative form (prior-only funnel
    # plus weak likelihood on group mean -> exact closed-form conditional normal!)
    d1 = 6

    def lp_hier_funnel(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x2 = np.atleast_2d(x)
        v = x2[:, 0]
        u = x2[:, 1:]
        # v ~ N(0, 1.8^2), u_j | v ~ N(0, exp(v))
        lp_v = -0.5 * (v / 1.8) ** 2 - np.log(1.8 * np.sqrt(2.0 * np.pi))
        exp_neg_v = np.exp(-np.clip(v, -12.0, 12.0))
        lp_u = np.sum(-0.5 * (u**2) * exp_neg_v[:, None] - 0.5 * v[:, None] - 0.5 * np.log(2.0 * np.pi), axis=1)
        lp = lp_v + lp_u

        gv = -v / (1.8**2) + 0.5 * np.sum((u**2) * exp_neg_v[:, None] - 1.0, axis=1)
        gu = -u * exp_neg_v[:, None]
        grad = np.concatenate([gv[:, None], gu], axis=1)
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
        )
    )

    # 2. Label-Switched / Bimodal Bayesian Mixture Regression (D=4)
    # Exact symmetric 2-component posterior over regression slopes (beta_1, beta_2)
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
    return models
