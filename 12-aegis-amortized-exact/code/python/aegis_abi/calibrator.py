"""Self-healing misspecification temperature calibration for Aegis-ABI Layer 3.

Supports:
1. Composite-likelihood / trace-matching temperature scaling eta = d / tr(H^{-1} J)
   (and Lyddon et al. 2019's Fisher-information match tr(H J^{-1} H^T) / tr(H))
   when per-observation log-likelihood scores and observed Hessians are available.
2. Simulation-calibrated AR(1)-prewhitened Newey-West (HAC) + Summary Mahalanobis
   single-pass calibration (Andrews & Monahan 1992) with exact exchangeable
   order-statistic Bonferroni null gates fitted strictly on Regime-0 simulations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class CalibratorState:
    """Null-calibrated statistics fitted strictly on well-specified Regime-0 draws."""

    summary_mean: np.ndarray
    summary_inv_cov: np.ndarray
    tau_null_thresh: float
    ood_null_thresh: float
    hac_lags: int = 6
    eta_min: float = 0.015


def exchangeable_order_statistic_threshold(
    values: np.ndarray,
    channel_alpha: float = 0.025,
) -> float:
    """Exact exchangeable upper-tail threshold: order statistic ceil((N + 1) * (1 - alpha)).

    Under exchangeability of N calibration values and a new test value under the null,
    P(T_test > T_(k)) <= channel_alpha where k = ceil((N + 1) * (1 - channel_alpha))
    (1-indexed). For N = 400 and channel_alpha = 0.025 (Bonferroni for 2 channels at
    overall alpha = 0.05), k = ceil(401 * 0.975) = 391 (0-indexed 390).
    """
    v = np.sort(np.asarray(values, dtype=np.float64).ravel())
    n = v.size
    if n == 0:
        raise ValueError("Calibration array cannot be empty.")
    k_1idx = int(math.ceil((n + 1) * (1.0 - channel_alpha)))
    if k_1idx > n:
        return float("inf")
    return float(v[max(k_1idx - 1, 0)])


def godambe_sandwich_eta(
    grad_per_obs: np.ndarray,
    hess_total: np.ndarray,
    eta_min: float = 0.02,
    ridge: float = 1e-4,
) -> float:
    """Composite-likelihood / trace-matching scalar temperature eta* in [eta_min, 1].

    Given per-observation score vectors g_i = grad_theta log p(y_i | theta_hat) of shape (N, D)
    and observed negative log-likelihood Hessian H = -sum_i grad^2 log p(y_i | theta_hat) of shape (D, D):
        J = sum_i g_i g_i^T,
        eta_trace = clip( D / tr(H^{-1} J), eta_min, 1.0 ).

    Note: This is the composite-likelihood / trace-matching rule (scaling by average
    eigenvalue of H^{-1} J). It equals 1.0 when J = H and 1/c when J = c H, and differs
    from Lyddon et al. (2019)'s Fisher-information match tr(H J^{-1} H^T) / tr(H)
    (see `lyddon_fisher_eta`) when H^{-1} J is anisotropic. For serially dependent data,
    J should be replaced by a HAC score covariance estimator.
    """
    g = np.asarray(grad_per_obs, dtype=np.float64)
    H = np.asarray(hess_total, dtype=np.float64)
    d = H.shape[0]
    J = g.T @ g
    H_reg = 0.5 * (H + H.T) + ridge * np.eye(d)
    try:
        H_inv_J = np.linalg.solve(H_reg, J)
    except np.linalg.LinAlgError:
        H_inv_J = np.linalg.pinv(H_reg) @ J

    inflation = float(np.trace(H_inv_J)) / float(d)
    if not np.isfinite(inflation) or inflation <= 1.0:
        return 1.0
    return float(np.clip(1.0 / inflation, eta_min, 1.0))


def lyddon_fisher_eta(
    grad_per_obs: np.ndarray,
    hess_total: np.ndarray,
    eta_min: float = 0.02,
    ridge: float = 1e-4,
) -> float:
    """Lyddon, Holmes & Walker (2019, Sec. 4) Fisher-information matching learning rate:

        eta_LHW = clip( tr(H J^{-1} H^T) / tr(H), eta_min, 1.0 ),

    where H = -sum_i grad^2 log p(y_i | theta_hat) and J = sum_i g_i g_i^T.
    """
    g = np.asarray(grad_per_obs, dtype=np.float64)
    H = np.asarray(hess_total, dtype=np.float64)
    d = H.shape[0]
    H_sym = 0.5 * (H + H.T)
    J_reg = g.T @ g + ridge * np.eye(d)
    tr_H = float(np.trace(H_sym))
    if not np.isfinite(tr_H) or tr_H <= 0.0:
        return 1.0
    try:
        J_inv_H = np.linalg.solve(J_reg, H_sym)
    except np.linalg.LinAlgError:
        J_inv_H = np.linalg.pinv(J_reg) @ H_sym
    eta = float(np.trace(H_sym @ J_inv_H)) / tr_H
    if not np.isfinite(eta):
        return 1.0
    return float(np.clip(eta, eta_min, 1.0))


def ar1_prewhitened_hac_inflation(
    residuals: np.ndarray,
    sigma_obs: float,
    d_params: int = 4,
    hac_lags: int = 6,
    rho_clip: float = 0.88,
) -> np.ndarray:
    """Compute AR(1)-prewhitened Newey-West (Andrews & Monahan 1992) variance inflation.

    Includes explicit finite-sample degrees-of-freedom adjustments (`dof = N - d_params`
    for raw residuals, `dof_e = (N - 1) - d_params` for prewhitened innovations) and a
    positive-variance safeguard floor `lrv_e >= 0.5 * var(e)` before recoloring by
    `1 / (1 - rho_hat)^2`.
    """
    r = np.asarray(residuals, dtype=np.float64)
    if r.ndim == 1:
        r = r[None, :]
    m, n = r.shape
    dof = float(max(n - d_params, 1))
    var0 = float(sigma_obs) ** 2

    gamma0 = np.sum(r**2, axis=-1) / dof

    # Step 1: Yule-Walker / OLS AR(1) prewhitening estimate
    num = np.sum(r[:, 1:] * r[:, :-1], axis=-1)
    den = np.sum(r[:, :-1] ** 2, axis=-1) + 1e-12
    rho_hat = np.clip(num / den, -rho_clip, rho_clip)

    # Step 2: Prewhitened innovations e_t
    e = r[:, 1:] - rho_hat[:, None] * r[:, :-1]
    dof_e = float(max((n - 1) - d_params, 1))

    # Step 3: Bartlett HAC on prewhitened innovations with half-innovation-variance floor
    innov_var = np.sum(e**2, axis=-1) / dof_e
    lrv_e = innov_var.copy()
    max_lag = min(hac_lags, e.shape[1] - 1)
    for lag in range(1, max_lag + 1):
        weight = 1.0 - float(lag) / float(max_lag + 1)
        gamma_l = np.sum(e[:, lag:] * e[:, :-lag], axis=-1) / dof_e
        lrv_e += 2.0 * weight * gamma_l
    lrv_e = np.maximum(lrv_e, 0.5 * innov_var)

    # Step 4: Recolor by 1 / (1 - rho_hat)^2
    recolor = 1.0 / np.maximum((1.0 - rho_hat) ** 2, 1e-3)
    lrv_recolored = lrv_e * recolor

    # Step 5: Raw Bartlett HAC and conservative maximum with gamma0
    lrv_raw = gamma0.copy()
    for lag in range(1, min(hac_lags, n - 1) + 1):
        weight = 1.0 - float(lag) / float(hac_lags + 1)
        gamma_l = np.sum(r[:, lag:] * r[:, :-lag], axis=-1) / dof
        lrv_raw += 2.0 * weight * gamma_l

    eff_var = np.maximum(gamma0, np.maximum(lrv_raw, lrv_recolored))
    return eff_var / var0


def summary_mahalanobis(
    summaries: np.ndarray,
    mean: np.ndarray,
    inv_cov: np.ndarray,
) -> np.ndarray:
    """Mahalanobis distance of summaries (M, D_s) from well-specified reference."""
    s = np.asarray(summaries, dtype=np.float64)
    if s.ndim == 1:
        s = s[None, :]
    diff = s - mean[None, :]
    d2 = np.einsum("mi,ij,mj->m", diff, inv_cov, diff)
    return np.sqrt(np.maximum(d2, 0.0))


def null_calibrated_eta(
    residuals: np.ndarray,
    summaries: np.ndarray,
    cal_state: CalibratorState,
    sigma_obs: float,
    d_params: int = 4,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Compute single-pass automatic eta*(y_obs) using exchangeable Bonferroni null gates."""
    tau_hac = ar1_prewhitened_hac_inflation(
        residuals,
        sigma_obs=sigma_obs,
        d_params=d_params,
        hac_lags=cal_state.hac_lags,
    )
    ood_dist = summary_mahalanobis(
        summaries, cal_state.summary_mean, cal_state.summary_inv_cov
    )

    flagged = (tau_hac > cal_state.tau_null_thresh) | (
        ood_dist > cal_state.ood_null_thresh
    )
    eta_hac = 1.0 / np.maximum(tau_hac, 1.0)
    ood_excess = np.maximum(0.0, ood_dist / max(cal_state.ood_null_thresh, 1e-6) - 1.0)
    eta_ood = 1.0 / (1.0 + 4.0 * (ood_excess**2))

    eta_raw = np.minimum(eta_hac, eta_ood)
    eta_star = np.where(flagged, np.clip(eta_raw, cal_state.eta_min, 1.0), 1.0)

    return eta_star, {
        "tau_hac": tau_hac,
        "ood_dist": ood_dist,
        "flagged": flagged,
    }
