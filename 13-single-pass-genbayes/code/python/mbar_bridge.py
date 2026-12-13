"""MBAR Path-Sandwich Bridge calibration engine.

Implements:
1. Exact Multistate Bennett Acceptance Ratio (MBAR; Kong et al. 2003; Shirts & Chodera 2008)
   free-energy solver via thermodynamic integration init + fixed-point warmup + damped
   Newton-Raphson (with BFGS fallback) on the strictly convex negative profile log-likelihood,
   enforcing verified gauge-fixed self-consistency residual < 1e-11 and returning overlap/spectral
   conditioning diagnostics.
2. Numerically stable Pareto Smoothed Importance Sampling (PSIS; Vehtari et al. 2024) with
   scale-equivariant Zhang & Stephens (2009) empirical Bayes GPD tail fitting, smoothing across
   both positive and negative shapes, explicit degenerate-collapse detection, and optional r_eff.
3. Affine-invariant Path-Reweighted Posterior-Sandwich calibration supporting:
   - HC2 capped penalized leverage adjustment for i.i.d. data (MacKinnon & White 1985),
   - Bartlett HAC long-run variance with precision-whitened affine-invariant Andrews (1991)
     AR(1) plug-in bandwidth 4*rho^2 / (1 - rho^2)^2 (Newey & West 1987; Andrews 1991),
   - Cluster-robust CR1 sandwich scores for longitudinal/grouped data (Liang & Zeger 1986).
4. Strictly interior bracketed root-finding over [eta_1, eta_M] with multi-crossing detection
   and continuous Brent refinement (scipy.optimize.brentq).
5. Simultaneous single-pass PSIS-LOO with per-observation max k_hat reporting and exact
   conjugate Gaussian LOO verification.
6. Dimension-aware geometric anchor placement guided by Theorem 2.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import brentq, minimize

from models import ModelSpec, pointwise_score_and_hessian_np


def recommended_anchors(
    dim: int,
    eta_min: float = 0.04,
    eta_max: float = 1.25,
    c0: float = 1.6,
    min_anchors: int = 3,
    max_anchors: int | None = None,
) -> tuple[float, ...]:
    """Theorem 2 geometric anchor schedule: M = 1 + ceil(sqrt(d / (16 * c0)) * log(eta_max / eta_min))."""
    log_span = np.log(eta_max / eta_min)
    m_needed = 1 + int(np.ceil(np.sqrt(dim / (16.0 * c0)) * log_span))
    m_anchors = max(m_needed, min_anchors)
    if max_anchors is not None:
        m_anchors = min(m_anchors, max_anchors)
    return tuple(float(x) for x in np.geomspace(eta_min, eta_max, m_anchors))


def theorem2_sup_weight_bound(dim: int, etas_ref: np.ndarray) -> float:
    """Analytical Theorem 2 upper bound on sup_theta w_MBAR(theta; eta) under curvature d_eff/2."""
    M = len(etas_ref)
    if M <= 1:
        return float("inf")
    etas_sorted = np.sort(etas_ref)
    max_delta = float(np.max(np.diff(np.log(etas_sorted))))
    return float(M * np.exp(dim * (max_delta ** 2) / 16.0))


@dataclass(frozen=True)
class PSISResult:
    log_weights: np.ndarray
    k_hat: float
    ess: float
    tail_size: int
    status: str


def _gpd_fit_zhang_stephens_1d(x: np.ndarray) -> tuple[float, float, bool]:
    """Scale-equivariant empirical Bayes GPD fit (Zhang & Stephens 2009) for sorted positive excesses."""
    n = x.shape[0]
    if n < 5 or not np.all(np.isfinite(x)) or x[-1] <= 0.0:
        return float("inf"), float("nan"), False

    scale_ref = float(x[-1])
    x_s = x / scale_ref  # x_s[-1] == 1.0

    m = 30 + int(np.floor(np.sqrt(n)))
    q25_idx = max(0, int(np.floor(n / 4.0 + 0.5)) - 1)
    x_star = float(x_s[q25_idx])
    if x_star <= 1e-300:
        return float("inf"), float("nan"), False

    j = np.arange(1, m + 1, dtype=np.float64)
    theta = 1.0 + (1.0 - np.sqrt(m / (j - 0.5))) / (3.0 * x_star)

    prod = 1.0 - theta[:, None] * x_s[None, :]
    valid = np.all(prod > 0.0, axis=1)
    if not np.any(valid):
        return float("inf"), float("nan"), False
    theta = theta[valid]
    prod = prod[valid]

    k_vec = np.mean(np.log(prod), axis=1)
    sigma_vec = np.where(np.abs(theta) > 1e-12, -k_vec / theta, np.mean(x_s))
    pos = np.isfinite(sigma_vec) & (sigma_vec > 0.0) & np.isfinite(k_vec)
    if not np.any(pos):
        return float("inf"), float("nan"), False
    theta = theta[pos]
    k_vec = k_vec[pos]
    sigma_vec = sigma_vec[pos]

    l_theta = -n * (np.log(sigma_vec) + k_vec + 1.0)
    l_theta -= np.max(l_theta)
    w = np.exp(l_theta)
    w_sum = float(np.sum(w))
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        return float("inf"), float("nan"), False
    w /= w_sum

    theta_hat = float(np.sum(w * theta))
    prod_hat = 1.0 - theta_hat * x_s
    if not np.all(prod_hat > 0.0):
        return float("inf"), float("nan"), False

    k_raw = float(np.mean(np.log(prod_hat)))
    sigma_s = float(-k_raw / theta_hat) if abs(theta_hat) > 1e-12 else float(np.mean(x_s))
    if not np.isfinite(k_raw) or not np.isfinite(sigma_s) or sigma_s <= 0.0:
        return float("inf"), float("nan"), False

    # Weakly informative shrinkage toward k = 0.5 for small tail sizes (Vehtari et al. 2024)
    k_hat = (n * k_raw + 10.0 * 0.5) / (n + 10.0)
    sigma_hat = max(sigma_s * scale_ref, 1e-300)
    return float(k_hat), float(sigma_hat), True


def _gpd_log1p_quantiles(p: np.ndarray, k_hat: float, sigma_hat: float) -> np.ndarray:
    """Numerically stable log(1 + Q_GPD(p; k_hat, sigma_hat)) for positive, zero, and negative k_hat."""
    neg_log_1mp = -np.log1p(-p)  # positive
    if abs(k_hat) < 1e-6:
        q = sigma_hat * neg_log_1mp
        return np.log1p(np.maximum(q, 0.0))

    a = k_hat * neg_log_1mp
    if k_hat > 0.0:
        out = np.empty_like(a)
        small = a < 500.0
        if np.any(small):
            q_s = (sigma_hat / k_hat) * np.expm1(a[small])
            out[small] = np.log1p(np.maximum(q_s, 0.0))
        if np.any(~small):
            # Asymptotic log(1 + (sigma/k)*exp(a)) = log(sigma/k) + a
            out[~small] = np.log(sigma_hat / k_hat) + a[~small]
        return out
    else:
        # k_hat < 0 => a < 0, expm1(a) in (-1, 0), q > 0 bounded by -sigma_hat / k_hat
        q = (sigma_hat / k_hat) * np.expm1(a)
        return np.log1p(np.maximum(q, 0.0))


def psis_smooth_detailed(log_w: np.ndarray, r_eff: float = 1.0) -> PSISResult:
    """Pareto-smooth a 1D array of unnormalized log importance weights with explicit status.

    Distinguishes truly constant weights, flat-top bounded weights, degenerate spike collapse,
    and well-behaved tails, smoothing both positive and negative GPD shapes per Vehtari et al. (2024).
    """
    lw = np.asarray(log_w, dtype=np.float64)
    S = lw.shape[0]
    if S == 0 or not np.all(np.isfinite(lw)):
        return PSISResult(
            log_weights=np.full(S, -np.inf, dtype=np.float64),
            k_hat=float("inf"),
            ess=0.0,
            tail_size=0,
            status="invalid_nonfinite",
        )

    lw = lw - np.max(lw)
    lse_raw = float(np.log(np.sum(np.exp(lw))))
    lw_raw_norm = lw - lse_raw
    w_raw = np.exp(lw_raw_norm)
    ess_raw = float(1.0 / np.sum(w_raw ** 2))

    # Truly constant weights across the entire sample
    if float(np.max(lw) - np.min(lw)) < 1e-12:
        return PSISResult(
            log_weights=lw_raw_norm,
            k_hat=0.0,
            ess=float(S),
            tail_size=0,
            status="constant",
        )

    r_eff_safe = max(float(r_eff), 1e-6)
    M = int(min(np.floor(0.2 * S), np.floor(3.0 * np.sqrt(S / r_eff_safe))))
    M = max(M, 5)
    if M >= S - 1:
        return PSISResult(
            log_weights=lw_raw_norm,
            k_hat=float("inf"),
            ess=ess_raw,
            tail_size=0,
            status="too_few_draws",
        )

    part_idx = np.argpartition(lw, S - M - 1)
    cutoff = float(lw[part_idx[S - M - 1]])
    top_idx = part_idx[S - M:]
    tail_order = np.argsort(lw[top_idx])
    top_idx_sorted = top_idx[tail_order]
    tail_lw = lw[top_idx_sorted]
    tail_diff = tail_lw - cutoff

    # Flat plateau at the top (top M+1 draws tied at the maximum -> bounded, not collapsed)
    if tail_diff[-1] < 1e-10:
        if ess_raw >= 0.5 * M:
            return PSISResult(
                log_weights=lw_raw_norm,
                k_hat=0.0,
                ess=ess_raw,
                tail_size=M,
                status="flat_top",
            )
        return PSISResult(
            log_weights=lw_raw_norm,
            k_hat=float("inf"),
            ess=ess_raw,
            tail_size=M,
            status="degenerate_collapse",
        )

    # Detect degenerate spike collapse or log-space overflow risk BEFORE exponentiating
    q25_idx = max(0, int(np.floor(M / 4.0 + 0.5)) - 1)
    x_star_log = float(tail_diff[q25_idx])
    n_pos = int(np.sum(tail_diff > 1e-12))
    if (
        x_star_log <= 1e-12
        or n_pos < 5
        or tail_diff[-1] > 700.0
        or (tail_diff[-1] - x_star_log) > 700.0
    ):
        return PSISResult(
            log_weights=lw_raw_norm,
            k_hat=float("inf"),
            ess=ess_raw,
            tail_size=M,
            status="degenerate_collapse",
        )

    excess = np.expm1(tail_diff)
    k_hat, sigma_hat, ok = _gpd_fit_zhang_stephens_1d(excess)
    if not ok or not np.isfinite(k_hat) or not np.isfinite(sigma_hat) or sigma_hat <= 0.0:
        return PSISResult(
            log_weights=lw_raw_norm,
            k_hat=float("inf"),
            ess=ess_raw,
            tail_size=M,
            status="degenerate_collapse",
        )

    # Smooth tail order statistics for both positive, zero, and negative shapes (Vehtari et al. 2024)
    lw_out = lw.copy()
    p = (np.arange(1, M + 1, dtype=np.float64) - 0.5) / M
    log1p_q = _gpd_log1p_quantiles(p, k_hat, sigma_hat)
    smoothed_tail = np.minimum(cutoff + log1p_q, 0.0)
    if np.all(np.isfinite(smoothed_tail)):
        lw_out[top_idx_sorted] = smoothed_tail

    lw_out -= np.max(lw_out)
    lw_out -= np.log(np.sum(np.exp(lw_out)))
    w = np.exp(lw_out)
    ess = float(1.0 / np.sum(w ** 2))

    if k_hat < 0.5:
        status = "ok"
    elif k_hat < 0.7:
        status = "marginal"
    else:
        status = "unreliable"

    return PSISResult(
        log_weights=lw_out,
        k_hat=float(k_hat),
        ess=ess,
        tail_size=M,
        status=status,
    )


def psis_smooth_log_weights(
    log_w: np.ndarray, r_eff: float = 1.0
) -> tuple[np.ndarray, float, float]:
    """Pareto-smooth a 1D array of unnormalized log importance weights."""
    res = psis_smooth_detailed(log_w, r_eff=r_eff)
    return res.log_weights, res.k_hat, res.ess


def psis_loo_from_log_weights(
    log_w_base: np.ndarray,
    ll_mat: np.ndarray,
    eta: float,
    r_eff: float = 1.0,
) -> tuple[float, float, np.ndarray]:
    """Compute PSIS-LOO elpd at learning rate eta from pooled MBAR bridge draws.

    Returns:
        elpd_loo: sum_i log p(y_i | y_{-i}, eta)
        max_k_hat: maximum per-observation Pareto k_hat across observations i=1..n
        k_hat_per_obs: (n,) array of per-observation Pareto k_hat values
    """
    n = ll_mat.shape[1]
    elpd = 0.0
    k_per_obs = np.empty(n, dtype=np.float64)
    for i in range(n):
        lw_i = log_w_base - eta * ll_mat[:, i]
        res_i = psis_smooth_detailed(lw_i, r_eff=r_eff)
        k_per_obs[i] = res_i.k_hat
        a = res_i.log_weights + ll_mat[:, i]
        m = float(np.max(a))
        elpd += m + float(np.log(np.sum(np.exp(a - m))))
    max_k = float(np.max(k_per_obs))
    return float(elpd), max_k, k_per_obs


def exact_gaussian_loo_elpd(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    eta: float,
) -> float:
    """Exact closed-form conjugate Gaussian LOO elpd at temperature eta.

    For Gaussian working likelihood N(x^T theta, sigma^2) scaled by eta and prior N(0, prior_std^2 I):
      theta | y_{-i}, eta ~ N(mu_{-i}, C_{-i}),
      y_i | y_{-i}, eta ~ N(x_i^T mu_{-i}, sigma^2 + x_i^T C_{-i} x_i).
    Uses exact rank-one Woodbury downdates from full-data posterior precision.
    """
    if spec.family != "gaussian":
        raise ValueError("exact_gaussian_loo_elpd is only defined for family='gaussian'")
    n, d = X.shape
    s2 = spec.sigma_model ** 2
    prior_prec = 1.0 / (spec.prior_std ** 2)
    P_full = (eta / s2) * (X.T @ X) + prior_prec * np.eye(d, dtype=np.float64)
    C_full = np.linalg.inv(P_full)
    mu_full = C_full @ ((eta / s2) * (X.T @ y))

    # Leverage under tempered posterior: h_i = (eta / s2) * x_i^T C_full x_i
    Cx = X @ C_full  # (n, d)
    xCx = np.sum(Cx * X, axis=1)  # (n,)
    h_i = (eta / s2) * xCx
    # Woodbury downdate:
    # C_{-i} = C_full + (eta / s2) / (1 - h_i) * (C_full x_i)(C_full x_i)^T
    # x_i^T C_{-i} x_i = xCx / (1 - h_i)
    # x_i^T mu_{-i} = (x_i^T mu_full - h_i * y_i) / (1 - h_i)
    denom = np.maximum(1.0 - h_i, 1e-12)
    pred_mean = (X @ mu_full - h_i * y) / denom
    pred_var = s2 + xCx / denom
    elpd_i = -0.5 * (np.log(2.0 * np.pi * pred_var) + ((y - pred_mean) ** 2) / pred_var)
    return float(np.sum(elpd_i))


@dataclass(frozen=True)
class MBARSolution:
    f_k: np.ndarray
    converged: bool
    max_residual: float
    n_iter: int
    method_used: str
    overlap_matrix: np.ndarray
    spectral_gap: float
    min_adjacent_overlap: float


def mbar_self_consistency_residual(
    f_k: np.ndarray,
    eta_ll: np.ndarray,
    log_N_k: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Evaluate one exact gauge-fixed MBAR self-consistency step and return (max_abs_diff, f_new)."""
    log_terms = log_N_k[:, None] + eta_ll + f_k[:, None]
    m_max = np.max(log_terms, axis=0)
    log_denom = m_max + np.log(np.sum(np.exp(log_terms - m_max[None, :]), axis=0))

    diff = eta_ll - log_denom[None, :]
    d_max = np.max(diff, axis=1)
    log_z_new = d_max + np.log(np.sum(np.exp(diff - d_max[:, None]), axis=1))
    f_new = -log_z_new
    f_new -= f_new[0]
    res = float(np.max(np.abs(f_new - f_k)))
    return res, f_new


def _mbar_nll_grad_hess(
    f_free: np.ndarray,
    eta_ll: np.ndarray,
    N_k: np.ndarray,
    log_N_k: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Strictly convex MBAR negative profile log-likelihood, gradient, and exact Hessian (gauge f_0=0)."""
    K = len(N_k)
    N_tot = float(np.sum(N_k))
    f = np.empty(K, dtype=np.float64)
    f[0] = 0.0
    f[1:] = f_free

    log_terms = log_N_k[:, None] + eta_ll + f[:, None]
    m_max = np.max(log_terms, axis=0)
    exp_shift = np.exp(log_terms - m_max[None, :])
    sum_exp = np.sum(exp_shift, axis=0)
    log_denom = m_max + np.log(sum_exp)

    # Objective: (1/N) sum_m log(sum_j N_j exp(a_{jm} + f_j)) - sum_k (N_k / N) f_k
    obj = (float(np.sum(log_denom)) - float(np.dot(N_k, f))) / N_tot

    # W_{k,m} = N_k exp(a_{km} + f_k) / sum_j N_j exp(a_{jm} + f_j), sum_k W_{k,m} == 1
    W = exp_shift / sum_exp[None, :]
    row_sums = np.sum(W, axis=1)
    grad_full = (row_sums - N_k) / N_tot

    # Hessian: (1/N) (diag(row_sums) - W W^T), restricted to indices 1..K-1
    W_free = W[1:, :]
    hess_free = (np.diag(row_sums[1:]) - (W_free @ W_free.T)) / N_tot
    hess_free = 0.5 * (hess_free + hess_free.T)
    return obj, grad_full[1:], hess_free


def solve_mbar_detailed(
    total_ll_by_state: np.ndarray,
    etas_ref: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-12,
) -> MBARSolution:
    """Solve exact MBAR relative free energies f_k = -log[Z(eta_k)/Z(eta_1)] with verified residual.

    Algorithm:
      1. Thermodynamic integration trapezoidal initialization.
      2. Short fixed-point warmup (20 iterations) into the quadratic Newton basin.
      3. Damped Newton-Raphson with backtracking Armijo line search on the strictly convex
         MBAR negative profile log-likelihood.
      4. BFGS fallback if Newton residual remains above tol.
    Also returns the symmetric normalized overlap matrix O and graph Laplacian spectral gap.
    """
    total_ll_by_state = np.asarray(total_ll_by_state, dtype=np.float64)
    etas_ref = np.asarray(etas_ref, dtype=np.float64)
    if total_ll_by_state.ndim != 2:
        raise ValueError("total_ll_by_state must be a 2D array of shape (K, S_k)")
    K, S_k = total_ll_by_state.shape
    if (
        K == 0
        or S_k == 0
        or etas_ref.shape != (K,)
        or not np.all(np.isfinite(total_ll_by_state))
        or not np.all(np.isfinite(etas_ref))
    ):
        return MBARSolution(
            f_k=np.zeros(K, dtype=np.float64),
            converged=False,
            max_residual=float("inf"),
            n_iter=0,
            method_used="invalid_nonfinite",
            overlap_matrix=np.full((K, K), np.nan, dtype=np.float64),
            spectral_gap=float("nan"),
            min_adjacent_overlap=float("nan"),
        )
    if K == 1:
        return MBARSolution(
            f_k=np.zeros(1, dtype=np.float64),
            converged=True,
            max_residual=0.0,
            n_iter=0,
            method_used="trivial",
            overlap_matrix=np.ones((1, 1), dtype=np.float64),
            spectral_gap=1.0,
            min_adjacent_overlap=1.0,
        )

    ll_flat = total_ll_by_state.reshape(-1)
    N_k = np.full(K, float(S_k), dtype=np.float64)
    log_N_k = np.log(N_k)
    eta_ll = etas_ref[:, None] * ll_flat[None, :]  # (K, N_total)

    # 1. Thermodynamic integration trapezoidal initialization
    order = np.argsort(etas_ref)
    etas_sorted = etas_ref[order]
    mean_ll = np.mean(total_ll_by_state, axis=1)[order]

    f_sorted = np.zeros(K, dtype=np.float64)
    for k in range(1, K):
        d_eta = etas_sorted[k] - etas_sorted[k - 1]
        f_sorted[k] = f_sorted[k - 1] - 0.5 * d_eta * (mean_ll[k - 1] + mean_ll[k])

    f = np.empty(K, dtype=np.float64)
    f[order] = f_sorted
    f -= f[0]

    # 2. Short fixed-point warmup (20 iterations)
    n_iter = 0
    method_used = "fixed_point"
    res = float("inf")
    for _ in range(20):
        n_iter += 1
        res, f_new = mbar_self_consistency_residual(f, eta_ll, log_N_k)
        f = f_new
        if res < tol:
            break

    # 3. Damped Newton-Raphson on strictly convex MBAR negative log-likelihood
    # Uses objective Armijo condition away from root AND exact residual-decrease merit near root
    # (immune to float64 ULP cancellation in Phi(f) when ||delta|| < sqrt(eps_mach)).
    if res >= tol:
        method_used = "damped_newton"
        f_free = f[1:].copy()
        eye_free = np.eye(K - 1, dtype=np.float64)
        for _ in range(max_iter):
            n_iter += 1
            val, grad, hess = _mbar_nll_grad_hess(f_free, eta_ll, N_k, log_N_k)

            # Solve damped Newton step safely
            step = None
            for damp in (0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1e-1):
                try:
                    c, _ = cho_factor(hess + damp * eye_free, lower=True)
                    step = -solve_triangular(c.T, solve_triangular(c, grad, lower=True), lower=False)
                    if float(np.dot(grad, step)) < 0.0:
                        break
                except np.linalg.LinAlgError:
                    continue
            if step is None:
                step = -grad

            # Backtracking line search with hybrid objective / residual merit
            g_dot_s = float(np.dot(grad, step))
            alpha = 1.0
            accepted = False
            f_cand = np.empty(K, dtype=np.float64)
            f_cand[0] = 0.0
            for _ls in range(25):
                cand = f_free + alpha * step
                f_cand[1:] = cand
                cand_val, _, _ = _mbar_nll_grad_hess(cand, eta_ll, N_k, log_N_k)
                res_cand, f_upd = mbar_self_consistency_residual(f_cand, eta_ll, log_N_k)
                if np.isfinite(cand_val) and (
                    res_cand < res
                    or cand_val <= val + 1e-4 * alpha * g_dot_s
                ):
                    f_free = cand
                    f = f_cand.copy()
                    res = res_cand
                    if res < tol:
                        f = f_upd
                        res, _ = mbar_self_consistency_residual(f, eta_ll, log_N_k)
                    accepted = True
                    break
                alpha *= 0.5

            if res < tol or not accepted:
                break

    # 4. BFGS fallback + residual-guided Newton polishing if residual still exceeds tol
    if res >= tol:
        method_used = "bfgs_fallback"

        def _obj_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            v, g, _ = _mbar_nll_grad_hess(x, eta_ll, N_k, log_N_k)
            return v, g

        opt = minimize(
            _obj_grad,
            f[1:].copy(),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-14, "maxiter": 500},
        )
        f_bfgs = np.empty(K, dtype=np.float64)
        f_bfgs[0] = 0.0
        f_bfgs[1:] = opt.x
        n_iter += int(opt.nit)
        res_bfgs, f_upd = mbar_self_consistency_residual(f_bfgs, eta_ll, log_N_k)
        if res_bfgs < res:
            f = f_bfgs
            res = res_bfgs
        res_upd, _ = mbar_self_consistency_residual(f_upd, eta_ll, log_N_k)
        if res_upd < res:
            f = f_upd
            res = res_upd

        # Final Newton polishing directly on exact gradient/Hessian (bypasses obj ULP floor)
        eye_free = np.eye(K - 1, dtype=np.float64)
        for _ in range(15):
            if res < tol:
                break
            _, grad, hess = _mbar_nll_grad_hess(f[1:], eta_ll, N_k, log_N_k)
            try:
                c, _ = cho_factor(hess + 1e-14 * eye_free, lower=True)
                step = -solve_triangular(c.T, solve_triangular(c, grad, lower=True), lower=False)
            except np.linalg.LinAlgError:
                break
            f_cand = f.copy()
            f_cand[1:] += step
            res_cand, f_upd = mbar_self_consistency_residual(f_cand, eta_ll, log_N_k)
            if res_cand < res:
                f = f_cand
                res = res_cand
                n_iter += 1
            else:
                break

    # 5. Compute overlap matrix O_{kl} = (1/sqrt(N_k N_l)) sum_m W_{k,m} W_{l,m}
    if not np.all(np.isfinite(f)):
        return MBARSolution(
            f_k=f,
            converged=False,
            max_residual=float("inf"),
            n_iter=n_iter,
            method_used=method_used,
            overlap_matrix=np.full((K, K), np.nan, dtype=np.float64),
            spectral_gap=float("nan"),
            min_adjacent_overlap=float("nan"),
        )
    log_terms = log_N_k[:, None] + eta_ll + f[:, None]
    m_max = np.max(log_terms, axis=0)
    exp_shift = np.exp(log_terms - m_max[None, :])
    W = exp_shift / np.sum(exp_shift, axis=0)[None, :]
    inv_sqrt_N = 1.0 / np.sqrt(N_k)
    overlap = (inv_sqrt_N[:, None] * (W @ W.T)) * inv_sqrt_N[None, :]
    overlap = 0.5 * (overlap + overlap.T)

    if not np.all(np.isfinite(overlap)):
        return MBARSolution(
            f_k=f,
            converged=False,
            max_residual=float("inf"),
            n_iter=n_iter,
            method_used=method_used,
            overlap_matrix=overlap,
            spectral_gap=float("nan"),
            min_adjacent_overlap=float("nan"),
        )

    # Graph Laplacian L = I - O has eigenvalues 0 = lam_0 <= lam_1 <= ... <= lam_{K-1}
    try:
        lap_eigs = np.linalg.eigvalsh(np.eye(K) - overlap)
        spectral_gap = float(max(lap_eigs[1], 0.0)) if K >= 2 else 1.0
    except np.linalg.LinAlgError:
        return MBARSolution(
            f_k=f,
            converged=False,
            max_residual=float("inf"),
            n_iter=n_iter,
            method_used=method_used,
            overlap_matrix=overlap,
            spectral_gap=float("nan"),
            min_adjacent_overlap=float("nan"),
        )
    adj_overlaps = [float(overlap[order[k], order[k + 1]]) for k in range(K - 1)]
    min_adj_overlap = float(min(adj_overlaps)) if adj_overlaps else 1.0

    return MBARSolution(
        f_k=f,
        converged=bool(np.isfinite(res) and res < max(tol, 1e-11)),
        max_residual=float(res),
        n_iter=n_iter,
        method_used=method_used,
        overlap_matrix=overlap,
        spectral_gap=spectral_gap,
        min_adjacent_overlap=min_adj_overlap,
    )


def solve_mbar(
    total_ll_by_state: np.ndarray,
    etas_ref: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-12,
) -> np.ndarray:
    """Convenience wrapper returning the converged MBAR relative free energy vector f_k.

    Raises RuntimeError if the MBAR solver fails to achieve verified convergence.
    """
    sol = solve_mbar_detailed(total_ll_by_state, etas_ref, max_iter=max_iter, tol=tol)
    if not sol.converged:
        raise RuntimeError(
            f"MBAR solver failed to converge (max_residual={sol.max_residual:.3e}, "
            f"method={sol.method_used}, spectral_gap={sol.spectral_gap:.3e})"
        )
    return sol.f_k


def safe_mahalanobis_sq(
    diff: np.ndarray,
    cov: np.ndarray,
    rcond: float = 1e-12,
) -> tuple[float, bool]:
    """Compute squared Mahalanobis distance diff^T cov^{-1} diff strictly via SPD factorization.

    Verifies symmetry, finiteness, positive definiteness (lambda_min > rcond * lambda_max),
    Cholesky factorization, and non-negativity (d2 >= 0.0). Returns (d2, True) when valid,
    or (nan, False) when cov is singular, rank-deficient, or non-PD.
    """
    diff_arr = np.asarray(diff, dtype=np.float64)
    cov_arr = np.asarray(cov, dtype=np.float64)
    if cov_arr.ndim == 0:
        cov_arr = cov_arr.reshape(1, 1)
    if not (np.all(np.isfinite(diff_arr)) and np.all(np.isfinite(cov_arr))):
        return float("nan"), False
    cov_sym = 0.5 * (cov_arr + cov_arr.T)
    try:
        eigvals = np.linalg.eigvalsh(cov_sym)
    except np.linalg.LinAlgError:
        return float("nan"), False
    lam_max = float(eigvals[-1])
    lam_min = float(eigvals[0])
    if not np.isfinite(lam_max) or lam_max <= 0.0 or lam_min <= rcond * lam_max:
        return float("nan"), False
    try:
        L_chol, _ = cho_factor(cov_sym, lower=True)
    except np.linalg.LinAlgError:
        return float("nan"), False
    z = solve_triangular(L_chol, diff_arr, lower=True)
    d2 = float(np.dot(z, z))
    if not np.isfinite(d2) or d2 < 0.0:
        return float("nan"), False
    return d2, True


def safe_calibration_ratio(
    cov_eta: np.ndarray,
    cov_sand: np.ndarray,
    rcond: float = 1e-12,
    ratio_mode: str = "wishart_debiased",
    ess: float | None = None,
) -> tuple[float, bool]:
    """Compute affine-invariant calibration ratio matching cov_eta to cov_sand.

    Supported ``ratio_mode`` values:
      - ``'wishart_debiased'`` (default): applies the finite-sample Wishart-inverse
        debiasing factor ``(ess - d - 2) / ess`` to ``(1/d) tr(cov_eta^{-1} cov_sand)``
        whenever ``ess`` is provided (requiring ``ess > d + 2``), eliminating the
        ``O((d + 2) / N_eff)`` upward bias from inverting noisy ``cov_eta``.
      - ``'reciprocal'``: ``[(1/d) tr(cov_sand^{-1} cov_eta)]^{-1}``, which enters
        the Monte Carlo covariance ``cov_eta`` linearly and has zero Wishart-inverse
        bias (monotone increasing in eta, matching ``1`` at the harmonic-mean root).
      - ``'raw'``: legacy un-debiased ``(1/d) tr(cov_eta^{-1} cov_sand)``.

    Checks diagonal positivity, scale-invariant correlation conditioning
    (lambda_min(R) > rcond * lambda_max(R)), and Cholesky factorization.
    Returns (ratio, True) if well-conditioned SPD, or (nan, False) if singular/ill-conditioned.
    """
    cov_arr = np.asarray(cov_eta, dtype=np.float64)
    sand_arr = np.asarray(cov_sand, dtype=np.float64)
    d = cov_arr.shape[0]
    if not (np.all(np.isfinite(cov_arr)) and np.all(np.isfinite(sand_arr))):
        return float("nan"), False
    cov_sym = 0.5 * (cov_arr + cov_arr.T)
    sand_sym = 0.5 * (sand_arr + sand_arr.T)

    def _check_spd_chol(mat: np.ndarray):
        diag = np.diag(mat)
        if np.any(diag <= 0.0):
            return None
        inv_sd = 1.0 / np.sqrt(diag)
        corr = mat * np.outer(inv_sd, inv_sd)
        corr = 0.5 * (corr + corr.T)
        try:
            corr_eigs = np.linalg.eigvalsh(corr)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(corr_eigs)) or float(corr_eigs[0]) <= rcond * float(corr_eigs[-1]):
            return None
        try:
            return cho_factor(mat, lower=True)
        except np.linalg.LinAlgError:
            return None

    # Always verify cov_eta is well-conditioned SPD
    cov_chol = _check_spd_chol(cov_sym)
    if cov_chol is None:
        return float("nan"), False

    if ratio_mode == "reciprocal":
        sand_chol = _check_spd_chol(sand_sym)
        if sand_chol is None:
            return float("nan"), False
        solved = cho_solve(sand_chol, cov_sym)
        r_inv = float(np.trace(solved) / d)
        if not np.isfinite(r_inv) or r_inv <= 0.0:
            return float("nan"), False
        return float(1.0 / r_inv), True

    solved = cho_solve(cov_chol, sand_sym)
    ratio = float(np.trace(solved) / d)
    if not np.isfinite(ratio) or ratio < 0.0:
        return float("nan"), False

    if ratio_mode == "wishart_debiased" and ess is not None:
        if not np.isfinite(ess) or ess <= float(d + 2):
            return float("nan"), False
        ratio *= float(ess - d - 2.0) / float(ess)
    elif ratio_mode not in ("raw", "wishart_debiased"):
        raise ValueError(f"Unknown ratio_mode: {ratio_mode!r}")

    return ratio, True


def mbar_raw_log_weights(
    total_ll_flat: np.ndarray,
    etas_ref: np.ndarray,
    f_k: np.ndarray,
    eta_target: float,
) -> np.ndarray:
    """Compute exact unnormalized MBAR MIS log importance weights for target eta_target."""
    log_mix_terms = etas_ref[:, None] * total_ll_flat[None, :] + f_k[:, None]
    m_max = np.max(log_mix_terms, axis=0)
    log_denom = m_max + np.log(np.sum(np.exp(log_mix_terms - m_max[None, :]), axis=0))
    return eta_target * total_ll_flat - log_denom


def compute_score_meat_matrix(
    scores: np.ndarray,
    w_hess: np.ndarray,
    X: np.ndarray,
    H_tot_inv: np.ndarray,
    eta: float,
    score_mode: str = "hc2",
    cluster_ids: np.ndarray | None = None,
    hac_bandwidth: float | int | None = None,
) -> np.ndarray:
    """Compute finite-sample affine-covariant score meat matrix J(theta).

    Supported modes:
      - 'hc2': capped penalized leverage HC2 adjustment, h_ii = clip(eta * w_i * x_i^T H_tot^{-1} x_i, 0, 0.75).
      - 'hac': strictly continuous Bartlett kernel w(l; b_n) = max(0, 1 - l / (b_n + 1)) over 1 <= l <= ceil(b_n)
               with strictly affine-invariant precision-whitened AR(1) plug-in real bandwidth
               b_n = clip(max(1.1447 * (alpha_1 * n)^{1/3}, 4 * (n / 100)^{2/9}), 1, max(1, n // 4)),
               alpha_1 = 4*rho^2 / (1 - rho^2)^2 (Andrews 1991; Newey & West 1987), and exact
               affine-equivariant PSD guard J_psd = L^{-T} M_c L^{-1} in whitened coordinates.
      - 'cluster': CR1 small-sample cluster sandwich requiring G >= 2 clusters and n > d.
    """
    n, d = scores.shape
    h_ii = eta * w_hess * np.sum((X @ H_tot_inv) * X, axis=1)
    h_ii = np.clip(h_ii, 0.0, 0.75)

    if score_mode == "hc2":
        hc2_scale = 1.0 / (1.0 - h_ii)
        return scores.T @ (scores * hc2_scale[:, None])

    elif score_mode == "hac":
        # Leverage-adjusted scores transform as s_tilde = A^{-T} s under theta_tilde = A theta
        s_adj = scores / np.sqrt(1.0 - h_ii)[:, None]
        gamma0 = s_adj.T @ s_adj

        if hac_bandwidth is None:
            # Precision-whitened lag-1 autocorrelation: tr(H_tot^{-1} Gamma_1) / tr(H_tot^{-1} Gamma_0)
            # Strictly invariant under ANY invertible linear reparameterization theta -> A theta
            s_Hinv = s_adj @ H_tot_inv  # (n, d)
            gamma0_w = max(float(np.sum(s_Hinv * s_adj)), 1e-30)
            gamma1_w = float(np.sum(s_Hinv[1:] * s_adj[:-1]))
            rho_hat = float(np.clip(gamma1_w / gamma0_w, 0.0, 0.90))
            # Continuous Andrews (1991, Eq. 6.4) AR(1) Bartlett bandwidth with continuous n^{2/9} floor
            alpha1 = (4.0 * (rho_hat ** 2)) / ((1.0 - (rho_hat ** 2)) ** 2)
            b_andrews = 1.1447 * ((alpha1 * n) ** (1.0 / 3.0))
            b_floor = 4.0 * ((n / 100.0) ** (2.0 / 9.0))
            b_n = float(np.clip(max(b_andrews, b_floor), 1.0, max(1.0, float(n // 4))))
        else:
            b_n = float(max(0.0, min(float(hac_bandwidth), float(n - 1))))

        # Strictly continuous Bartlett lag window: w(l; b_n) = max(0, 1 - l / (b_n + 1))
        # Matches classic Newey-West at every integer b_n, has zero jump discontinuities on R_+,
        # and preserves exact PSD Fejer spectral positivity for every real b_n >= 0.
        J = gamma0.copy()
        max_lag = min(int(np.ceil(b_n)), n - 1)
        for lag in range(1, max_lag + 1):
            w_bartlett = max(0.0, 1.0 - lag / (b_n + 1.0))
            if w_bartlett > 0.0:
                gamma_l = s_adj[lag:].T @ s_adj[:-lag]
                J += w_bartlett * (gamma_l + gamma_l.T)

        J = 0.5 * (J + J.T)

        # Affine-equivariant PSD numerical guard in precision-whitened coordinates M = L^T J L
        # where H_tot^{-1} = L L^T; inverse congruence is J_psd = L^{-T} M_c L^{-1}.
        L_chol, _ = cho_factor(0.5 * (H_tot_inv + H_tot_inv.T), lower=True)
        L = np.tril(L_chol)
        M = L.T @ J @ L
        M = 0.5 * (M + M.T)
        eigvals, eigvecs = np.linalg.eigh(M)
        scale_tr = max(float(np.mean(np.maximum(eigvals, 0.0))), 1e-30)
        floor_val = 1e-12 * scale_tr
        if float(np.min(eigvals)) < floor_val:
            eigvals_c = np.maximum(eigvals, floor_val)
            M_c = (eigvecs * eigvals_c[None, :]) @ eigvecs.T
            # Reconstruct J_psd = L^{-T} M_c L^{-1} using transposed lower-triangular solves
            tmp = solve_triangular(L, M_c, lower=True, trans="T")
            J = solve_triangular(L, tmp.T, lower=True, trans="T").T
            J = 0.5 * (J + J.T)

        return J

    elif score_mode == "cluster":
        if cluster_ids is None:
            raise ValueError("cluster_ids must be provided when score_mode='cluster'")
        unique_c = np.unique(cluster_ids)
        G = len(unique_c)
        if G < 2:
            raise ValueError(f"CR1 cluster sandwich requires at least G >= 2 independent clusters, got G={G}")
        if n <= d:
            raise ValueError(f"CR1 cluster degrees-of-freedom correction requires n > d, got n={n}, d={d}")
        S_clusters = np.zeros((G, d), dtype=np.float64)
        for idx, cid in enumerate(unique_c):
            S_clusters[idx] = np.sum(scores[cluster_ids == cid], axis=0)
        # CR1 small-sample cluster degrees-of-freedom correction (Liang & Zeger 1986)
        dof_adj = (G / (G - 1.0)) * ((n - 1.0) / (n - d))
        return dof_adj * (S_clusters.T @ S_clusters)

    else:
        raise ValueError(f"Unknown score_mode: {score_mode}")


def weighted_quantiles(
    samples: np.ndarray, weights: np.ndarray, probs: tuple[float, ...] = (0.025, 0.975)
) -> np.ndarray:
    """Compute weighted quantiles along axis 0 via linear interpolation of the empirical weighted CDF."""
    w = np.asarray(weights, dtype=np.float64)
    d = samples.shape[1]
    w_sum = float(np.sum(w))
    if not (np.all(np.isfinite(w)) and np.isfinite(w_sum) and w_sum > 0.0 and np.all(np.isfinite(samples))):
        return np.full((len(probs), d), np.nan, dtype=np.float64)
    w = w / w_sum
    out = np.empty((len(probs), d), dtype=np.float64)
    for j in range(d):
        order = np.argsort(samples[:, j])
        s_sorted = samples[order, j]
        cdf = np.cumsum(w[order])
        cdf[-1] = 1.0
        for p_idx, p in enumerate(probs):
            out[p_idx, j] = float(np.interp(p, cdf, s_sorted))
    return out


def systematic_resample(
    samples: np.ndarray, weights: np.ndarray, n_out: int, rng: np.random.Generator
) -> np.ndarray:
    """Low-variance systematic resampling from weighted posterior draws."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u0 = rng.uniform(0.0, 1.0 / n_out)
    u = u0 + np.arange(n_out, dtype=np.float64) / n_out
    idx = np.searchsorted(cdf, u)
    idx = np.clip(idx, 0, samples.shape[0] - 1)
    return samples[idx]


@dataclass
class PathCalibrationResult:
    eta_grid: np.ndarray
    eta_psand: float
    eta_loo: float
    ratio_grid: np.ndarray
    ratio_at_psand: float
    root_eq_residual: float
    status: str
    pass_flag: bool
    elpd_loo_grid: np.ndarray
    k_hat_grid: np.ndarray
    ess_grid: np.ndarray
    loo_max_k_grid: np.ndarray
    k_hat_at_psand: float
    ess_at_psand: float
    psis_status_psand: str
    psis_passed_psand: bool
    k_hat_at_loo: float
    loo_max_k_at_loo: float
    ess_at_loo: float
    max_k_over_path: float
    min_ess_over_path: float
    path_passed: bool
    f_k: np.ndarray
    mbar_converged: bool
    mbar_residual: float
    mbar_spectral_gap: float
    mbar_min_adj_overlap: float
    n_crossings: int
    boundary_hit: str
    samples_psand: np.ndarray | None
    samples_loo: np.ndarray | None
    weights_psand: np.ndarray
    mean_weighted_psand: np.ndarray
    cov_weighted_psand: np.ndarray
    q025_weighted_psand: np.ndarray
    q975_weighted_psand: np.ndarray
    calib_psand_ms: float
    calib_loo_ms: float


def calibrate_path_from_bridge(
    samples_by_state: np.ndarray,
    etas_ref: np.ndarray,
    ll_mat_by_state: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    spec: ModelSpec,
    cluster_ids: np.ndarray | None = None,
    eta_grid: np.ndarray | None = None,
    n_out: int = 2000,
    seed: int = 0,
    compute_loo: bool = False,
    loo_stride: int = 2,
    score_mode_override: str | None = None,
    prior_prec_mat: np.ndarray | None = None,
    r_eff: float = 1.0,
    resample_on_boundary: bool = False,
    resample_on_failure: bool = False,
    ratio_mode: str = "wishart_debiased",
) -> PathCalibrationResult:
    """Evaluate the strictly bracketed interior temperature path eta in [eta_1, eta_M] in a single pass.

    Checks MBAR convergence, SPD covariance conditioning, PSIS tail reliability, and interior
    root convergence BEFORE resampling.
    Return policy for resampled draws (`samples_psand`):
      - Default (`resample_on_boundary=False, resample_on_failure=False`): returns calibrated draws
        STRICTLY when `pass_flag` is True (`status == "calibrated_interior"`). All non-passing
        statuses (`boundary_low`, `boundary_high`, `unconverged_root`, `singular_covariance`,
        `mbar_failed`, `psis_failed`) return `samples_psand=None`.
      - `resample_on_boundary=True`: explicitly opts into certified boundary draws when weights
        are certified (`mbar_converged`, `psis_passed_psand`, `cov_valid_psand`) and status is
        `boundary_low` or `boundary_high`, while still returning `None` on failed calibrations.
      - `resample_on_failure=True`: explicit diagnostic/ablation override returning resampled draws
        on any non-passing status whenever finite positive weights exist.
    """
    t0 = time.perf_counter()

    etas_ref = np.asarray(etas_ref, dtype=np.float64)
    eta_lo_bound = float(np.min(etas_ref))
    eta_hi_bound = float(np.max(etas_ref))

    if eta_grid is None:
        eta_grid = np.geomspace(eta_lo_bound, eta_hi_bound, 50)
    else:
        eta_grid = np.asarray(eta_grid, dtype=np.float64)
        # Enforce strictly bracketed interior [eta_1, eta_M] (never extrapolate outside anchors)
        in_bounds = (eta_grid >= eta_lo_bound - 1e-12) & (eta_grid <= eta_hi_bound + 1e-12)
        if np.any(in_bounds):
            eta_grid = np.sort(np.unique(np.clip(eta_grid[in_bounds], eta_lo_bound, eta_hi_bound)))
            if abs(eta_grid[0] - eta_lo_bound) > 1e-12:
                eta_grid = np.concatenate(([eta_lo_bound], eta_grid))
            if abs(eta_grid[-1] - eta_hi_bound) > 1e-12:
                eta_grid = np.concatenate((eta_grid, [eta_hi_bound]))
        else:
            eta_grid = np.geomspace(eta_lo_bound, eta_hi_bound, 50)

    score_mode = score_mode_override if score_mode_override is not None else spec.score_mode
    K, S_k, d = samples_by_state.shape
    samples_flat = samples_by_state.reshape(-1, d)
    ll_flat = ll_mat_by_state.reshape(-1, ll_mat_by_state.shape[-1])
    total_ll_by_state = np.sum(ll_mat_by_state, axis=-1)  # (K, S_k)
    total_ll_flat = total_ll_by_state.reshape(-1)         # (N_tot,)

    mbar_sol = solve_mbar_detailed(total_ll_by_state, etas_ref, tol=1e-12)
    f_k = mbar_sol.f_k

    if prior_prec_mat is None:
        P0 = (1.0 / (spec.prior_std ** 2)) * np.eye(d, dtype=np.float64)
    else:
        P0 = np.asarray(prior_prec_mat, dtype=np.float64)

    n_grid = len(eta_grid)
    ratio_grid = np.empty(n_grid, dtype=np.float64)
    elpd_loo_grid = np.full(n_grid, np.nan, dtype=np.float64)
    k_hat_grid = np.empty(n_grid, dtype=np.float64)
    ess_grid = np.empty(n_grid, dtype=np.float64)
    loo_max_k_grid = np.full(n_grid, np.nan, dtype=np.float64)

    raw_lw_cache: list[np.ndarray] = []

    # Precompute log mixture denominator once (shared across all grid points & Brent evaluations)
    inputs_finite = bool(
        mbar_sol.converged
        and np.all(np.isfinite(total_ll_flat))
        and np.all(np.isfinite(etas_ref))
        and np.all(np.isfinite(f_k))
        and np.all(np.isfinite(samples_flat))
    )
    if inputs_finite:
        log_mix_terms = etas_ref[:, None] * total_ll_flat[None, :] + f_k[:, None]
        m_max = np.max(log_mix_terms, axis=0)
        log_denom = m_max + np.log(np.sum(np.exp(log_mix_terms - m_max[None, :]), axis=0))
    else:
        log_denom = np.full(total_ll_flat.shape, np.nan, dtype=np.float64)

    def _eval_at_eta(eta_val: float) -> tuple[float, bool, PSISResult, np.ndarray, np.ndarray, np.ndarray]:
        if not inputs_finite:
            lw_bad = np.full(total_ll_flat.shape, np.nan, dtype=np.float64)
            psis_bad = psis_smooth_detailed(lw_bad, r_eff=r_eff)
            return (
                float("nan"),
                False,
                psis_bad,
                np.zeros(total_ll_flat.shape, dtype=np.float64),
                np.full(d, np.nan, dtype=np.float64),
                np.full((d, d), np.nan, dtype=np.float64),
            )
        lw_raw = eta_val * total_ll_flat - log_denom
        psis_res = psis_smooth_detailed(lw_raw, r_eff=r_eff)
        w = np.exp(psis_res.log_weights)
        mean_eta = w @ samples_flat
        diff = samples_flat - mean_eta[None, :]
        cov_eta = (diff.T * w[None, :]) @ diff

        scores, w_hess, H_lik = pointwise_score_and_hessian_np(mean_eta, X_train, y_train, spec)
        H_tot = 0.5 * ((eta_val * H_lik + P0) + (eta_val * H_lik + P0).T)
        try:
            H_fac, H_low = cho_factor(H_tot, lower=True)
            H_tot_inv = cho_solve((H_fac, H_low), np.eye(d, dtype=np.float64))
            H_tot_inv = 0.5 * (H_tot_inv + H_tot_inv.T)
        except np.linalg.LinAlgError:
            return float("nan"), False, psis_res, w, mean_eta, cov_eta

        J_mat = compute_score_meat_matrix(
            scores=scores,
            w_hess=w_hess,
            X=X_train,
            H_tot_inv=H_tot_inv,
            eta=eta_val,
            score_mode=score_mode,
            cluster_ids=cluster_ids,
        )
        cov_sand = H_tot_inv @ ((eta_val ** 2) * J_mat) @ H_tot_inv
        ratio, cov_valid = safe_calibration_ratio(
            cov_eta, cov_sand, ratio_mode=ratio_mode, ess=psis_res.ess
        )
        return ratio, cov_valid, psis_res, w, mean_eta, cov_eta

    for g_idx, eta in enumerate(eta_grid):
        eta_f = float(eta)
        lw_raw = (
            eta_f * total_ll_flat - log_denom
            if inputs_finite
            else np.full(total_ll_flat.shape, np.nan, dtype=np.float64)
        )
        raw_lw_cache.append(lw_raw)
        ratio_v, _, psis_res, _, _, _ = _eval_at_eta(eta_f)
        k_hat_grid[g_idx] = psis_res.k_hat
        ess_grid[g_idx] = psis_res.ess
        ratio_grid[g_idx] = ratio_v

    # Full-interior crossing detection & continuous Brent root refinement
    upward_brackets: list[tuple[int, float]] = []
    downward_brackets: list[tuple[int, float]] = []
    for i in range(n_grid - 1):
        if not (np.isfinite(ratio_grid[i]) and np.isfinite(ratio_grid[i + 1])):
            continue
        r0 = ratio_grid[i] - 1.0
        r1 = ratio_grid[i + 1] - 1.0
        k_pair = float(max(k_hat_grid[i], k_hat_grid[i + 1]))
        if r0 <= 0.0 and r1 >= 0.0 and (r0 < 0.0 or r1 > 0.0):
            upward_brackets.append((i, k_pair))
        elif r0 >= 0.0 and r1 <= 0.0 and (r0 > 0.0 or r1 < 0.0):
            downward_brackets.append((i, k_pair))

    n_crossings = len(upward_brackets) + len(downward_brackets)
    boundary_hit = "none"

    root_tol = 1e-9

    def _refine_bracket(idx: int) -> float:
        a = float(eta_grid[idx])
        b = float(eta_grid[idx + 1])
        fa = float(ratio_grid[idx] - 1.0)
        fb = float(ratio_grid[idx + 1] - 1.0)
        if abs(fa) < 1e-12:
            return a
        if abs(fb) < 1e-12:
            return b
        try:
            return float(brentq(lambda e: _eval_at_eta(float(e))[0] - 1.0, a, b, xtol=root_tol, rtol=root_tol, maxiter=60))
        except ValueError:
            t = float(np.clip(-fa / (fb - fa), 0.0, 1.0))
            return float(a + t * (b - a))

    if upward_brackets:
        # Prefer reliable (max k < 0.7) upward crossings; among them choose the highest-eta crossing
        reliable_up = [b for b in upward_brackets if np.isfinite(b[1]) and b[1] < 0.7]
        if reliable_up:
            chosen_idx = reliable_up[-1][0]
        else:
            chosen_idx = min(upward_brackets, key=lambda b: (b[1], -b[0]))[0]
        eta_psand = _refine_bracket(chosen_idx)
    elif downward_brackets:
        reliable_dn = [b for b in downward_brackets if np.isfinite(b[1]) and b[1] < 0.7]
        if reliable_dn:
            chosen_idx = reliable_dn[-1][0]
        else:
            chosen_idx = min(downward_brackets, key=lambda b: (b[1], -b[0]))[0]
        eta_psand = _refine_bracket(chosen_idx)
    else:
        finite_ratios = ratio_grid[np.isfinite(ratio_grid)]
        if len(finite_ratios) == 0 or float(np.median(finite_ratios)) >= 1.0:
            eta_psand = float(eta_grid[0])
            boundary_hit = "lower"
        else:
            eta_psand = float(eta_grid[-1])
            boundary_hit = "upper"

    # A bracket may itself end at a root on the outermost anchor.
    if abs(eta_psand - eta_lo_bound) <= root_tol:
        boundary_hit = "lower"
    elif abs(eta_psand - eta_hi_bound) <= root_tol:
        boundary_hit = "upper"

    rng = np.random.default_rng(seed)
    ratio_psand, cov_valid_psand, psis_psand, w_psand, mean_w_psand, cov_w_psand = _eval_at_eta(eta_psand)
    root_eq_residual = float(abs(ratio_psand - 1.0)) if np.isfinite(ratio_psand) else float("inf")

    max_k_path = float(np.max(k_hat_grid))
    min_ess_path = float(np.min(ess_grid))
    psis_passed_psand = bool(np.isfinite(psis_psand.k_hat) and psis_psand.k_hat < 0.7)
    path_passed = bool(mbar_sol.converged and np.isfinite(max_k_path) and max_k_path < 0.7)

    # Determine explicit calibration status BEFORE resampling
    if not mbar_sol.converged:
        status = "mbar_failed"
    elif not psis_passed_psand:
        status = "psis_failed"
    elif not cov_valid_psand or not np.isfinite(ratio_psand):
        status = "singular_covariance"
    elif boundary_hit == "lower":
        status = "boundary_low"
    elif boundary_hit == "upper":
        status = "boundary_high"
    elif root_eq_residual > 1e-4:
        status = "unconverged_root"
    else:
        status = "calibrated_interior"

    # Strict pass_flag requires verified MBAR convergence, PSIS pass, SPD covariance,
    # AND converged interior root (status == "calibrated_interior").
    weights_certified = bool(mbar_sol.converged and psis_passed_psand and cov_valid_psand)
    pass_flag = bool(weights_certified and status == "calibrated_interior")

    q_w = weighted_quantiles(samples_flat, w_psand, probs=(0.025, 0.975))
    # Gate default calibrated draws strictly on pass_flag. Boundary draws and diagnostic
    # failure draws require explicit opt-in via resample_on_boundary or resample_on_failure.
    allow_boundary = bool(
        resample_on_boundary and weights_certified and status in ("boundary_low", "boundary_high")
    )
    can_resample = bool(
        np.all(np.isfinite(w_psand)) and float(np.sum(w_psand)) > 0.0 and np.all(np.isfinite(samples_flat))
    )
    if pass_flag or allow_boundary or (resample_on_failure and can_resample):
        samples_psand: np.ndarray | None = systematic_resample(samples_flat, w_psand, n_out=n_out, rng=rng)
    else:
        samples_psand = None
    calib_psand_ms = (time.perf_counter() - t0) * 1000.0

    t_loo = time.perf_counter()
    if compute_loo:
        if inputs_finite:
            for g_idx in range(0, n_grid, max(1, loo_stride)):
                elpd_val, max_k_loo, _ = psis_loo_from_log_weights(
                    raw_lw_cache[g_idx], ll_flat, float(eta_grid[g_idx]), r_eff=r_eff
                )
                elpd_loo_grid[g_idx] = elpd_val
                loo_max_k_grid[g_idx] = max_k_loo
        if np.any(np.isfinite(elpd_loo_grid)):
            best_loo_idx = int(np.nanargmax(elpd_loo_grid))
            eta_loo = float(eta_grid[best_loo_idx])
            loo_max_k_at_loo = float(loo_max_k_grid[best_loo_idx])
            lw_loo_raw = eta_loo * total_ll_flat - log_denom
            psis_loo = psis_smooth_detailed(lw_loo_raw, r_eff=r_eff)
            k_loo = psis_loo.k_hat
            ess_loo = psis_loo.ess
            loo_weights_ok = bool(mbar_sol.converged and np.isfinite(k_loo) and k_loo < 0.7)
            w_loo = np.exp(psis_loo.log_weights)
            can_rs_loo = bool(np.all(np.isfinite(w_loo)) and float(np.sum(w_loo)) > 0.0)
            if loo_weights_ok or (resample_on_failure and can_rs_loo):
                samples_loo: np.ndarray | None = systematic_resample(
                    samples_flat, w_loo, n_out=n_out, rng=rng
                )
            else:
                samples_loo = None
        else:
            eta_loo = float(eta_grid[0])
            k_loo = float("inf")
            loo_max_k_at_loo = float("inf")
            ess_loo = 0.0
            samples_loo = None
    else:
        eta_loo = 1.0
        k_loo = 0.0
        loo_max_k_at_loo = float("nan")
        ess_loo = float(n_out)
        samples_loo = samples_psand
    calib_loo_ms = (time.perf_counter() - t_loo) * 1000.0

    return PathCalibrationResult(
        eta_grid=eta_grid,
        eta_psand=eta_psand,
        eta_loo=eta_loo,
        ratio_grid=ratio_grid,
        ratio_at_psand=ratio_psand,
        root_eq_residual=root_eq_residual,
        status=status,
        pass_flag=pass_flag,
        elpd_loo_grid=elpd_loo_grid,
        k_hat_grid=k_hat_grid,
        ess_grid=ess_grid,
        loo_max_k_grid=loo_max_k_grid,
        k_hat_at_psand=psis_psand.k_hat,
        ess_at_psand=psis_psand.ess,
        psis_status_psand=psis_psand.status,
        psis_passed_psand=psis_passed_psand,
        k_hat_at_loo=k_loo,
        loo_max_k_at_loo=loo_max_k_at_loo,
        ess_at_loo=ess_loo,
        max_k_over_path=max_k_path,
        min_ess_over_path=min_ess_path,
        path_passed=path_passed,
        f_k=f_k,
        mbar_converged=mbar_sol.converged,
        mbar_residual=mbar_sol.max_residual,
        mbar_spectral_gap=mbar_sol.spectral_gap,
        mbar_min_adj_overlap=mbar_sol.min_adjacent_overlap,
        n_crossings=n_crossings,
        boundary_hit=boundary_hit,
        samples_psand=samples_psand,
        samples_loo=samples_loo,
        weights_psand=w_psand,
        mean_weighted_psand=mean_w_psand,
        cov_weighted_psand=cov_w_psand,
        q025_weighted_psand=q_w[0],
        q975_weighted_psand=q_w[1],
        calib_psand_ms=calib_psand_ms,
        calib_loo_ms=calib_loo_ms,
    )
