"""
Active-Subspace / Low-Rank Orthogonal-Complement CROWN-OS* (Tier 0 Exact).

Decomposes standardized prior coordinates y = Q_r z + Q_perp w with
Q = [Q_r, Q_perp] in O(d), integrating w in R^{d-r} analytically under the
Gaussian prior N(0, I_{d-r}) via exact quadratic-in-w bounds:

  o_tilde(z, w) <= o_tilde(z, w0) + g(z)^T (w - w0)
                   + 0.5 (w - w0)^T Lambda_+ (w - w0)     (all w in R^{d-r})

where Lambda_+ = 0 for log-concave likelihoods (e.g. logistic regression, GP
classification) and Lambda_+ = lambda_max E^T E (with lambda_max ||E||_2^2 < 1)
for non-log-concave smooth likelihoods (e.g. Student-t robust regression).

Running alpha-CROWN-OS* strictly in R^r on the marginalized log-target psi(z)
yields:
  - 100% Tier 0 exact i.i.d. draws on unbounded R^d (0 soundness violations),
  - Closed-form conditional Gaussian proposals w | z ~ N(m_+(z), P_+^{-1}),
  - Certified deterministic evidence enclosures [log L_tot, log U_tot] on log Z.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

import crown_os_star as cos


@dataclass
class ActiveSubspaceResult:
    name: str
    dim: int
    n_obs: int
    rank_r: int
    k_residual: int
    sigma_r_plus_1: float
    residual_frob_sq: float
    m_psi: float
    box_radius_sigma: float
    max_boxes: int
    preprocess_time_s: float
    build_time_s: float
    lower_time_s: float
    sample_time_s: float
    n_proposals: int
    n_exact_draws: int
    accept_rate: float
    exact_draws_per_sec: float
    log_z_lower_certified: float
    log_z_upper_certified: float
    enclosure_width: float
    log_z_hat: float
    soundness_violations: int
    lower_violations: int
    max_upper_gap: float
    min_lower_gap: float
    n_tail_draws: int


def _sigmoid_via_tanh(eta: jax.Array) -> jax.Array:
    """CROWN-compatible sigmoid using only affine ops and tanh."""
    return 0.5 + 0.5 * jnp.tanh(0.5 * eta)


def _find_map_newton(
    o_y_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    n_steps: int = 35,
) -> tuple[np.ndarray, np.ndarray]:
    """Find MAP y_map and negative log-likelihood Hessian H_lik at y_map."""

    def neg_log_post(y: jax.Array) -> jax.Array:
        return 0.5 * jnp.sum(y**2) - o_y_fn(y)

    grad_fn = jax.jit(jax.grad(neg_log_post))
    hess_fn = jax.jit(jax.hessian(neg_log_post))

    y = jnp.zeros((dim,), dtype=jnp.float64)
    for _ in range(n_steps):
        g = grad_fn(y)
        if float(jnp.linalg.norm(g)) < 1e-8:
            break
        H = hess_fn(y)
        eigvals, eigvecs = jnp.linalg.eigh(0.5 * (H + H.T))
        eigvals_pd = jnp.maximum(eigvals, 1e-2)
        step = eigvecs @ ((eigvecs.T @ g) / eigvals_pd)
        sn = jnp.linalg.norm(step)
        step = jnp.where(sn > 2.0, step * (2.0 / sn), step)
        y = y - step

    H_post = np.asarray(hess_fn(y), dtype=np.float64)
    H_post = 0.5 * (H_post + H_post.T)
    H_lik = H_post - np.eye(dim, dtype=np.float64)
    return np.asarray(y, dtype=np.float64), H_lik


def _compute_active_basis_glm(
    X_tilde: np.ndarray,
    rank_r: int,
    basis_mode: str = "svd",
    H_lik: np.ndarray | None = None,
    o_y_fn: Callable[[jax.Array], jax.Array] | None = None,
    prewhiten_active: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct orthonormal Q_r (d, r) and compact residual SVD of E = X_tilde @ Q_perp.

    Returns:
      Q_r: (d, r) orthonormal active basis
      A_r: (N, r) active design matrix X_tilde @ Q_r
      U_E: (N, k_E) left singular vectors of E = X_tilde @ (I - Q_r Q_r^T)
      s_E: (k_E,) positive singular values of E
      V_E_amb: (d, k_E) right singular vectors of E embedded in R^d (orthogonal to Q_r)
    """
    n_obs, dim = X_tilde.shape
    r = min(rank_r, dim)

    if basis_mode == "hessian" and H_lik is not None:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (H_lik + H_lik.T))
        Q_r = eigvecs[:, -r:][:, ::-1].copy()
    else:
        # Unweighted SVD of X_tilde: provably minimizes ||E||_2 and ||E||_F
        _, _, Vt = np.linalg.svd(X_tilde, full_matrices=False)
        if Vt.shape[0] >= r:
            Q_r = Vt[:r, :].T.copy()
        else:
            # Pad with orthogonal complement if rank(X_tilde) < r
            Q_full, _ = np.linalg.qr(
                np.hstack([Vt.T, np.eye(dim, dtype=np.float64)[:, : r - Vt.shape[0]]])
            )
            Q_r = Q_full[:, :r].copy()

    # Re-orthonormalize Q_r to machine precision
    Q_r, _ = np.linalg.qr(Q_r, mode="reduced")

    # Optional Hessian pre-whitening strictly within the r-dimensional active subspace
    if prewhiten_active and o_y_fn is not None and r > 1:
        Q_r_j = jnp.asarray(Q_r, dtype=jnp.float64)
        R_j, _ = cos.find_prewhitening_rotation(
            lambda z: o_y_fn(Q_r_j @ z),
            jnp.zeros((r,), dtype=jnp.float64),
            jnp.ones((r,), dtype=jnp.float64),
            n_steps=25,
        )
        R_np = np.asarray(R_j, dtype=np.float64)
        Q_r = Q_r @ R_np
        Q_r, _ = np.linalg.qr(Q_r, mode="reduced")

    A_r = X_tilde @ Q_r
    # Exact residual operator E_amb = X_tilde @ (I - Q_r Q_r^T) in ambient R^d
    E_amb = X_tilde - A_r @ Q_r.T
    U_full, s_full, Vt_full = np.linalg.svd(E_amb, full_matrices=False)

    # Keep all nonzero complement singular values up to max rank min(N, d - r).
    # Never discard small nonzero singular values (e.g. <= 1e-14): a nonzero residual
    # predictor can vary without bound on the Gaussian complement.
    max_k = min(X_tilde.shape[0], X_tilde.shape[1] - r)
    if max_k > 0:
        V_cand = Vt_full[:max_k, :].T
        V_cand = V_cand - Q_r @ (Q_r.T @ V_cand)
        keep_cols = np.linalg.norm(V_cand, axis=0) > 0.0
        V_cand = V_cand[:, keep_cols]
        if V_cand.shape[1] > 0:
            V_E_amb, _ = np.linalg.qr(V_cand, mode="reduced")
            E_proj = E_amb @ V_E_amb
            U_E, s_E, Wt = np.linalg.svd(E_proj, full_matrices=False)
            nz = s_E > 0.0
            U_E = U_E[:, nz]
            s_E = s_E[nz]
            V_E_amb = (V_E_amb @ Wt.T)[:, nz]
        else:
            U_E = np.zeros((X_tilde.shape[0], 0), dtype=np.float64)
            s_E = np.zeros((0,), dtype=np.float64)
            V_E_amb = np.zeros((X_tilde.shape[1], 0), dtype=np.float64)
    else:
        U_E = np.zeros((X_tilde.shape[0], 0), dtype=np.float64)
        s_E = np.zeros((0,), dtype=np.float64)
        V_E_amb = np.zeros((X_tilde.shape[1], 0), dtype=np.float64)

    return Q_r, A_r, U_E, s_E, V_E_amb


def _choose_box_radius(
    dim_r: int,
    m_psi: float,
    psi_ref: float,
    min_radius: float = 6.0,
    max_radius: float = 11.0,
) -> float:
    """
    Choose box_radius_sigma R in R^r so exterior tail mass
    exp(m_psi) * P(Omega_tail) <= exp(psi_ref - 14.0), keeping tail negligible.
    """
    target_log_tail_prob = (psi_ref - 14.0) - m_psi
    # P(Omega_tail) <= 2 * dim_r * Phi(-R) <= dim_r * exp(-R^2 / 2)
    # => log(dim_r) - R^2 / 2 <= target_log_tail_prob
    req_r2 = 2.0 * max(0.0, math.log(max(dim_r, 1)) - target_log_tail_prob)
    R = math.sqrt(req_r2) if req_r2 > 0.0 else min_radius
    return float(min(max_radius, max(min_radius, R)))


def _compute_lower_bound_for_fn(
    fn_low: Callable[[jax.Array], jax.Array],
    part: cos.TiltedPartition,
    alpha_top_m: int = 32,
    alpha_steps: int = 6,
    alpha_lr: float = 0.6,
) -> tuple[float, jax.Array, jax.Array]:
    """
    Compute certified float64 lower bound log L_tot for an r-dim function fn_low
    over the interior boxes (part.ls, part.us) of an existing TiltedPartition.
    Returns (log_z_lower, lower_a, lower_c).
    """
    dim_r = int(part.mu0.shape[0])
    zeros_r = jnp.zeros((dim_r,), dtype=jnp.float64)
    alpha_b, n_alpha = cos._make_alpha_crown_with_ibp_bounder(fn_low, dim_r)

    @jax.jit
    def _lower_box(l_b: jax.Array, u_b: jax.Array):
        a_neg, c_neg, c_ibp_neg = alpha_b(l_b, u_b, None, -1.0)
        lm_cr = cos.tilted_gaussian_box_log_mass(
            l_b, u_b, -a_neg, -c_neg, part.mu0, part.sigma0
        )
        lm_ibp = cos.tilted_gaussian_box_log_mass(
            l_b, u_b, zeros_r, -c_ibp_neg, part.mu0, part.sigma0
        )
        use_cr = jnp.isfinite(lm_cr) & (lm_cr >= lm_ibp)
        return (
            jnp.where(use_cr, -a_neg, zeros_r),
            jnp.where(use_cr, -c_neg, -c_ibp_neg),
            jnp.where(use_cr, lm_cr, lm_ibp),
        )

    lower_a, lower_c, lower_lms = jax.vmap(_lower_box)(part.ls, part.us)

    if alpha_top_m > 0 and alpha_steps > 0 and n_alpha > 0:
        m = min(int(part.ls.shape[0]), int(alpha_top_m))
        top_idx = jnp.asarray(
            np.argsort(np.asarray(part.log_masses, dtype=np.float64))[-m:],
            dtype=jnp.int32,
        )
        a_opt, c_opt, lm_opt = jax.jit(
            lambda ls_t, us_t, a_t, c_t, lm_t: cos._optimize_alpha_boxes_batch(
                alpha_b,
                n_alpha,
                ls_t,
                us_t,
                a_t,
                c_t,
                lm_t,
                part.mu0,
                part.sigma0,
                n_steps=alpha_steps,
                lr=alpha_lr,
                sign=-1.0,
            )
        )(
            part.ls[top_idx],
            part.us[top_idx],
            lower_a[top_idx],
            lower_c[top_idx],
            lower_lms[top_idx],
        )
        lower_a = lower_a.at[top_idx].set(a_opt)
        lower_c = lower_c.at[top_idx].set(c_opt)
        lower_lms = lower_lms.at[top_idx].set(lm_opt)

    lower_lms.block_until_ready()
    log_z_lower = float(jax.scipy.special.logsumexp(lower_lms))
    return log_z_lower, lower_a, lower_c


def run_active_subspace_glm(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    mu0: np.ndarray,
    L0: np.ndarray,
    likelihood: str = "logistic",
    student_t_nu: float = 4.0,
    student_t_tau: float = 1.0,
    rank_r: int = 8,
    max_boxes: int = 128,
    n_proposals: int = 8192,
    use_w_map: bool = True,
    basis_mode: str = "svd",
    alpha_top_m: int = 32,
    alpha_steps: int = 6,
    alpha_lr: float = 0.6,
    split_rule: str = "variance",
    split_point: str = "midpoint",
    seed: int = 0,
    tol: float = 1e-9,
) -> tuple[np.ndarray, ActiveSubspaceResult]:
    """
    Run Active-Subspace / Orthogonal-Complement alpha-CROWN-OS* on a GLM / GP
    posterior with Gaussian prior N(mu0, L0 L0^T) and linear predictor
    eta = X @ theta = eta0 + X_tilde @ y, y ~ N(0, I_d).

    Supports:
      - likelihood="logistic": log-concave Bernoulli logistic (Lambda_+ = 0, Lambda_- = 0.25 E^T E)
      - likelihood="student_t": non-log-concave Student-t regression
        (Lambda_+ = lambda_max E^T E, Lambda_- = lambda_min E^T E)

    Verifies 0 soundness violations on ALL proposed (z, w) in R^d!
    """
    t0 = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu0 = np.asarray(mu0, dtype=np.float64)
    L0 = np.asarray(L0, dtype=np.float64)
    n_obs, dim = X.shape

    eta0 = X @ mu0
    X_tilde = X @ L0  # (N, d)
    eta0_j = jnp.asarray(eta0, dtype=jnp.float64)
    X_tilde_j = jnp.asarray(X_tilde, dtype=jnp.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)

    if likelihood == "logistic":
        def o_eta_fn(eta: jax.Array) -> jax.Array:
            return jnp.sum(y_j * eta - jnp.logaddexp(0.0, eta))

        def grad_eta_fn(eta: jax.Array) -> jax.Array:
            return y_j - _sigmoid_via_tanh(eta)

        lambda_pos = 0.0
        lambda_neg = 0.25
        grad_eta_inf_bound = 1.0  # |y_i - sigmoid(eta_i)| <= 1
    elif likelihood == "student_t":
        nu = float(student_t_nu)
        tau = float(student_t_tau)
        s2 = nu * (tau ** 2)
        half_nup1 = 0.5 * (nu + 1.0)

        def o_eta_fn(eta: jax.Array) -> jax.Array:
            r = y_j - eta
            return -half_nup1 * jnp.sum(jnp.log1p((r ** 2) / s2))

        def grad_eta_fn(eta: jax.Array) -> jax.Array:
            # d/d(eta) [ -((nu+1)/2) log(1 + (y-eta)^2/s2) ] = (nu+1)*(y-eta) / (s2 + (y-eta)^2)
            # Note: variable division is not supported in CROWN, so for Student-t
            # we use a CROWN-friendly form or bound g(z) via exact IBP/Lipschitz!
            r = y_j - eta
            return (nu + 1.0) * r / (s2 + r ** 2)

        # Exact global second-derivative bounds of phi(r) = -((nu+1)/2) log(1 + r^2/s^2):
        # phi''(r) = -(nu+1)/s^2 * (1 - r^2/s^2) / (1 + r^2/s^2)^2
        # min at r=0: -(nu+1)/s^2; max at r^2=3 s^2: +(nu+1)/(8 s^2)
        lambda_pos = (nu + 1.0) / (8.0 * s2)
        lambda_neg = (nu + 1.0) / s2
        # Exact global max of |phi'(r)| at |r|=s: (nu+1)/(2 s)
        grad_eta_inf_bound = (nu + 1.0) / (2.0 * math.sqrt(s2))
    else:
        raise ValueError(f"Unsupported likelihood: {likelihood}")

    def o_y_fn(y_vec: jax.Array) -> jax.Array:
        return o_eta_fn(eta0_j + X_tilde_j @ y_vec)

    # Stage 0: Find MAP & Hessian, build orthonormal active subspace Q_r and compact residual SVD
    y_map, H_lik = _find_map_newton(o_y_fn, dim, n_steps=35)
    Q_r, A_r, U_E, s_E, V_E_amb = _compute_active_basis_glm(
        X_tilde,
        rank_r=rank_r,
        basis_mode=basis_mode,
        H_lik=H_lik,
        o_y_fn=o_y_fn,
        prewhiten_active=True,
    )
    r = Q_r.shape[1]
    k_E = int(s_E.shape[0])
    sigma_r_plus_1 = float(s_E[0]) if k_E > 0 else 0.0
    residual_frob_sq = float(np.sum(s_E ** 2)) if k_E > 0 else 0.0

    # Check P_+ = I - lambda_pos E^T E > 0
    if k_E > 0 and lambda_pos * (sigma_r_plus_1 ** 2) >= 0.999:
        raise ValueError(
            f"Residual spectral norm too large for non-log-concave P_+ > 0: "
            f"lambda_pos * s_E[0]^2 = {lambda_pos * sigma_r_plus_1**2:.4f} >= 1. "
            f"Increase rank_r above {rank_r}."
        )

    # Anchor w0 in the k_E-dimensional active residual subspace V_E_amb
    if use_w_map and k_E > 0:
        w0_E = V_E_amb.T @ y_map  # (k_E,)
        eta_w0 = U_E @ (s_E * w0_E)  # = E_amb @ (V_E_amb @ w0_E)
    else:
        w0_E = np.zeros((k_E,), dtype=np.float64)
        eta_w0 = np.zeros((n_obs,), dtype=np.float64)

    # Eigenvalues of P_+ = I - lambda_pos * diag(s_E^2) and P_- = I + lambda_neg * diag(s_E^2)
    p_plus_eigs = 1.0 - lambda_pos * (s_E ** 2)  # (k_E,)
    p_minus_eigs = 1.0 + lambda_neg * (s_E ** 2)  # (k_E,)
    half_logdet_p_plus = 0.5 * float(np.sum(np.log(p_plus_eigs))) if k_E > 0 else 0.0
    half_logdet_p_minus = 0.5 * float(np.sum(np.log(p_minus_eigs))) if k_E > 0 else 0.0

    A_r_j = jnp.asarray(A_r, dtype=jnp.float64)
    eta_base_j = jnp.asarray(eta0 + eta_w0, dtype=jnp.float64)
    U_E_j = jnp.asarray(U_E, dtype=jnp.float64)
    s_E_j = jnp.asarray(s_E, dtype=jnp.float64)
    w0_E_j = jnp.asarray(w0_E, dtype=jnp.float64)
    inv_p_plus_j = jnp.asarray(1.0 / p_plus_eigs, dtype=jnp.float64) if k_E > 0 else jnp.zeros((0,), dtype=jnp.float64)
    inv_p_minus_j = jnp.asarray(1.0 / p_minus_eigs, dtype=jnp.float64) if k_E > 0 else jnp.zeros((0,), dtype=jnp.float64)
    lam_pos_s2_w0_j = jnp.asarray(lambda_pos * (s_E ** 2) * w0_E, dtype=jnp.float64) if k_E > 0 else jnp.zeros((0,), dtype=jnp.float64)
    lam_neg_s2_w0_j = jnp.asarray(lambda_neg * (s_E ** 2) * w0_E, dtype=jnp.float64) if k_E > 0 else jnp.zeros((0,), dtype=jnp.float64)
    quad_w0_pos = 0.5 * float(np.sum(lambda_pos * (s_E ** 2) * (w0_E ** 2))) if k_E > 0 else 0.0
    quad_w0_neg = 0.5 * float(np.sum(lambda_neg * (s_E ** 2) * (w0_E ** 2))) if k_E > 0 else 0.0

    # Construct the exact r-dimensional marginalized upper-target psi(z) and lower-target psi_low(z)
    if k_E == 0:
        # Exact nullspace: E = 0!
        def psi_fn(z: jax.Array) -> jax.Array:
            return o_eta_fn(eta_base_j + A_r_j @ z)

        psi_low_fn = psi_fn
        m_psi = 0.0
    elif likelihood == "logistic":
        # Full CROWN-traceable psi(z) and psi_low(z) (no variable division!)
        def psi_fn(z: jax.Array) -> jax.Array:
            eta = eta_base_j + A_r_j @ z
            o_val = o_eta_fn(eta)
            r_vec = grad_eta_fn(eta)
            g_E = s_E_j * (U_E_j.T @ r_vec)  # (k_E,)
            return o_val - jnp.dot(g_E, w0_E_j) + 0.5 * jnp.sum(g_E ** 2)

        def psi_low_fn(z: jax.Array) -> jax.Array:
            eta = eta_base_j + A_r_j @ z
            o_val = o_eta_fn(eta)
            r_vec = grad_eta_fn(eta)
            g_E = s_E_j * (U_E_j.T @ r_vec)
            b_minus = g_E + lam_neg_s2_w0_j
            return (
                o_val
                - jnp.dot(g_E, w0_E_j)
                - quad_w0_neg
                + 0.5 * jnp.sum(inv_p_minus_j * (b_minus ** 2))
                - half_logdet_p_minus
            )

        # Certified global upper bound M_psi >= psi(z) for all z in R^r:
        # o_val <= 0; -g_E^T w0_E = -r^T (U_E (s_E * w0_E)) <= ||eta_w0||_1;
        # 0.5 ||g_E||_2^2 = 0.5 ||diag(s_E) U_E^T r||_2^2 <= 0.5 * s_E[0]^2 * N
        # Even tighter: sum_j s_E[j]^2 * ||U_E[:, j]||_1^2 is also valid, take min!
        g_norm_sq_bound = min(
            (sigma_r_plus_1 ** 2) * n_obs,
            float(np.sum((s_E ** 2) * (np.sum(np.abs(U_E), axis=0) ** 2))),
        )
        m_psi = float(np.sum(np.abs(eta_w0))) + 0.5 * g_norm_sq_bound
    else:
        # Student-t: grad_eta_fn has variable division (r / (s2 + r^2)),
        # so CROWN cannot trace grad_eta_fn directly. Instead, use the exact
        # global upper bound on the residual quadratic term (with w0_E = 0):
        #   psi(z) = o_eta(eta0 + A_r z) + 0.5 * sum_j (s_j^2 / p_plus_j) * (U_E[:, j]^T r(z))^2 - 0.5 logdet P_+
        # Since |r_i(z)| <= G_max globally:
        #   sum_j (s_j^2 / p_plus_j) * (U_E[:, j]^T r(z))^2 <= G_max^2 * min(max_j(s_j^2/p_plus_j)*N, sum_j (s_j^2/p_plus_j)*||U_E[:,j]||_1^2)
        # Note: we set w0_E = 0 for Student-t so psi_upper_surrogate(z) = o_eta(z) + C_res is 100% CROWN-traceable!
        w0_E = np.zeros((k_E,), dtype=np.float64)
        eta_w0 = np.zeros((n_obs,), dtype=np.float64)
        eta_base_j = eta0_j
        w0_E_j = jnp.zeros((k_E,), dtype=jnp.float64)
        lam_pos_s2_w0_j = jnp.zeros((k_E,), dtype=jnp.float64)
        lam_neg_s2_w0_j = jnp.zeros((k_E,), dtype=jnp.float64)
        quad_w0_pos = 0.0
        quad_w0_neg = 0.0

        w_eigs = (s_E ** 2) / p_plus_eigs
        quad_bound = (grad_eta_inf_bound ** 2) * min(
            float(np.max(w_eigs)) * n_obs,
            float(np.sum(w_eigs * (np.sum(np.abs(U_E), axis=0) ** 2))),
        )
        c_res_upper = 0.5 * quad_bound - half_logdet_p_plus

        def psi_fn(z: jax.Array) -> jax.Array:
            return o_eta_fn(eta_base_j + A_r_j @ z) + c_res_upper

        def psi_low_fn(z: jax.Array) -> jax.Array:
            # Drop nonnegative 0.5 * g_E^T P_-^{-1} g_E >= 0 for CROWN-traceable exact lower bound
            return o_eta_fn(eta_base_j + A_r_j @ z) - half_logdet_p_minus

        m_psi = float(c_res_upper)  # since o_eta <= 0 everywhere

    z_map = Q_r.T @ y_map
    psi_ref = float(psi_fn(jnp.asarray(z_map, dtype=jnp.float64)))
    box_radius = _choose_box_radius(r, m_psi, psi_ref, min_radius=6.0, max_radius=11.0)
    preprocess_time_s = time.perf_counter() - t0

    # Stage 1: Run alpha-CROWN-OS* strictly in R^r on psi_fn(z)
    t_build = time.perf_counter()
    part_z = cos.build_refined_crown_partition(
        psi_fn,
        mu0=jnp.zeros((r,), dtype=jnp.float64),
        sigma0=jnp.ones((r,), dtype=jnp.float64),
        m_global=m_psi,
        max_boxes=max_boxes,
        box_radius_sigma=box_radius,
        use_ibp_only=False,
        split_rule=split_rule,
        split_point=split_point,
        alpha_top_m=alpha_top_m,
        alpha_steps=alpha_steps,
        alpha_lr=alpha_lr,
        use_global_ceiling_interior=True,
    )
    build_time_s = time.perf_counter() - t_build

    # Stage 2: Certified evidence bounds [log L_tot, log U_tot]
    t_low = time.perf_counter()
    all_upper = jnp.concatenate(
        [part_z.log_masses, jnp.array([part_z.log_mass_tail], dtype=jnp.float64)]
    )
    log_z_upper = float(jax.scipy.special.logsumexp(all_upper))
    log_z_lower, lower_a, lower_c = _compute_lower_bound_for_fn(
        psi_low_fn,
        part_z,
        alpha_top_m=alpha_top_m,
        alpha_steps=alpha_steps,
        alpha_lr=alpha_lr,
    )
    lower_time_s = time.perf_counter() - t_low

    if log_z_lower > log_z_upper + 1e-9:
        raise RuntimeError(
            f"Invalid enclosure order: log_z_lower={log_z_lower} > log_z_upper={log_z_upper}"
        )

    # Stage 3: Tier 0 Exact OS* Sampling in R^d
    t_samp = time.perf_counter()
    rng_key = jax.random.PRNGKey(10000 + 97 * seed + dim)
    key_z, key_w = jax.random.split(rng_key)

    zs, log_env_psi, u_acc, box_ids, is_interior = cos._sample_proposals_batch_impl(
        part_z.ls,
        part_z.us,
        part_z.a_tilts,
        part_z.c_tilts,
        part_z.log_masses,
        part_z.log_mass_tail,
        part_z.L0,
        part_z.U0,
        part_z.mu0,
        part_z.sigma0,
        n_proposals,
        part_z.m_global,
        key_z,
    )
    zs_np = np.asarray(zs, dtype=np.float64)  # (M, r)
    log_env_psi_np = np.asarray(log_env_psi, dtype=np.float64)  # (M,)
    u_acc_np = np.asarray(u_acc, dtype=np.float64)
    box_ids_np = np.asarray(box_ids, dtype=np.int32)
    is_interior_np = np.asarray(is_interior, dtype=bool)

    # Sample w | z in ambient R^d (orthogonal to Q_r):
    #   xi ~ N(0, I_d), project out Q_r: w_perp_std = xi - Q_r (Q_r^T xi)
    #   In V_E_amb subspace (k_E dims), transform standard normal component to N(m_+(z), P_+^{-1})
    np_rng = np.random.default_rng(20000 + 97 * seed + dim)
    xi = np_rng.standard_normal(size=(n_proposals, dim))
    w_amb = xi - (xi @ Q_r) @ Q_r.T  # exact N(0, I - Q_r Q_r^T)

    if k_E > 0:
        eta_z = (eta0 + eta_w0)[None, :] + zs_np @ A_r.T  # (M, N)
        if likelihood == "logistic":
            r_mat = y[None, :] - (0.5 + 0.5 * np.tanh(0.5 * eta_z))
        else:
            res = y[None, :] - eta_z
            r_mat = (student_t_nu + 1.0) * res / (student_t_nu * student_t_tau ** 2 + res ** 2)
        g_E_mat = (r_mat @ U_E) * s_E[None, :]  # (M, k_E)
        b_plus_mat = g_E_mat - (lambda_pos * (s_E ** 2) * w0_E)[None, :]  # (M, k_E)
        m_plus_mat = b_plus_mat / p_plus_eigs[None, :]  # (M, k_E)

        # Component of w_amb along V_E_amb is standard normal N(0, I_{k_E})
        w_E_std = w_amb @ V_E_amb  # (M, k_E)
        w_E_new = m_plus_mat + w_E_std / np.sqrt(p_plus_eigs)[None, :]  # (M, k_E)
        w_amb = w_amb + (w_E_new - w_E_std) @ V_E_amb.T

        # Exact log density ratio log(q_{w|z}(w|z) / N(w | 0, I))
        # = 0.5 logdet P_+ + 0.5 w_E^T Lambda_+ w_E + b_+^T w_E - 0.5 b_+^T P_+^{-1} b_+
        log_w_ratio = (
            half_logdet_p_plus
            + 0.5 * np.sum((lambda_pos * (s_E ** 2))[None, :] * (w_E_new ** 2), axis=-1)
            + np.sum(b_plus_mat * w_E_new, axis=-1)
            - 0.5 * np.sum((b_plus_mat ** 2) / p_plus_eigs[None, :], axis=-1)
        )
        log_env_total = log_env_psi_np + log_w_ratio
    else:
        log_env_total = log_env_psi_np

    # Reconstruct full ambient y = Q_r z + w_amb and theta = mu0 + L0 y
    y_full = zs_np @ Q_r.T + w_amb  # (M, d)
    theta_full = mu0[None, :] + y_full @ L0.T  # (M, d)

    # Evaluate TRUE full-d log-likelihood o(theta) on the ACTUAL reconstructed theta in R^d!
    eta_true = theta_full @ X.T  # (M, N)
    if likelihood == "logistic":
        log_true_o = np.sum(y[None, :] * eta_true - np.logaddexp(0.0, eta_true), axis=-1)
    else:
        res_true = y[None, :] - eta_true
        log_true_o = -0.5 * (student_t_nu + 1.0) * np.sum(
            np.log1p((res_true ** 2) / (student_t_nu * student_t_tau ** 2)), axis=-1
        )

    # Soundness check: MUST satisfy log_true_o <= log_env_total on EVERY proposal in R^d!
    gap = log_true_o - log_env_total
    finite_ok = (
        np.all(np.isfinite(theta_full), axis=-1)
        & np.isfinite(log_env_total)
        & (~np.isnan(log_true_o))
        & (~np.isposinf(log_true_o))
    )
    viol_mask = (~finite_ok) | (gap > tol)
    n_viol = int(np.sum(viol_mask))
    max_upper_gap = float(np.max(gap))

    # Lower-bound spot check on interior proposals z
    lower_violations = 0
    min_lower_gap = float("nan")
    if np.any(is_interior_np):
        int_idx = np.where(is_interior_np)[0]
        zs_i = zs[int_idx]
        psi_low_vals = np.asarray(jax.jit(jax.vmap(psi_low_fn))(zs_i), dtype=np.float64)
        la_np = np.asarray(lower_a, dtype=np.float64)[box_ids_np[int_idx]]
        lc_np = np.asarray(lower_c, dtype=np.float64)[box_ids_np[int_idx]]
        log_low = np.sum(la_np * zs_np[int_idx], axis=-1) + lc_np
        low_gap = psi_low_vals - log_low
        lower_violations = int(np.sum((~np.isfinite(log_low)) | (low_gap < -tol)))
        min_lower_gap = float(np.min(low_gap))

    if n_viol > 0 or lower_violations > 0:
        raise RuntimeError(
            f"[{name}] Soundness violation! upper={n_viol} (max_gap={max_upper_gap:.3e}), "
            f"lower={lower_violations} (min_gap={min_lower_gap:.3e})"
        )

    accepted_mask = (~viol_mask) & (np.log(u_acc_np) <= gap)
    exact_draws = theta_full[accepted_mask]
    sample_time_s = time.perf_counter() - t_samp

    n_acc = int(exact_draws.shape[0])
    acc_rate = float(n_acc / n_proposals)
    log_z_hat = float("-inf") if n_acc == 0 else float(log_z_upper + math.log(acc_rate))
    draws_per_sec = float(n_acc / sample_time_s) if sample_time_s > 0 else 0.0

    res = ActiveSubspaceResult(
        name=name,
        dim=dim,
        n_obs=n_obs,
        rank_r=r,
        k_residual=k_E,
        sigma_r_plus_1=sigma_r_plus_1,
        residual_frob_sq=residual_frob_sq,
        m_psi=m_psi,
        box_radius_sigma=box_radius,
        max_boxes=max_boxes,
        preprocess_time_s=preprocess_time_s,
        build_time_s=build_time_s,
        lower_time_s=lower_time_s,
        sample_time_s=sample_time_s,
        n_proposals=n_proposals,
        n_exact_draws=n_acc,
        accept_rate=acc_rate,
        exact_draws_per_sec=draws_per_sec,
        log_z_lower_certified=log_z_lower,
        log_z_upper_certified=log_z_upper,
        enclosure_width=log_z_upper - log_z_lower,
        log_z_hat=log_z_hat,
        soundness_violations=n_viol,
        lower_violations=lower_violations,
        max_upper_gap=max_upper_gap,
        min_lower_gap=min_lower_gap,
        n_tail_draws=int(np.sum(~is_interior_np)),
    )
    return exact_draws, res


# =============================================================================
# Joint-Concave Box-Tangent Active-Subspace CROWN-OS* (Zero IBP Blowup on w!)
# =============================================================================


@jax.jit
def _box_mass_and_moments_std_jit(
    l_b: jax.Array, u_b: jax.Array, a: jax.Array, c: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    mu0_r = jnp.zeros_like(l_b)
    sig0_r = jnp.ones_like(l_b)
    lm_z = cos.tilted_gaussian_box_log_mass(l_b, u_b, a, c, mu0_r, sig0_r)
    ez, varz = cos.tilted_gaussian_box_moments(l_b, u_b, a, mu0_r, sig0_r)
    return lm_z, ez, varz


def _box_tangent_envelope_logistic(
    l_b: np.ndarray,
    u_b: np.ndarray,
    eta_bar: np.ndarray,
    eta0: np.ndarray,
    A_r: np.ndarray,
    U_E: np.ndarray,
    s_E: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray]:
    """
    Exact global linear upper bound from concavity of logistic log-likelihood
    at tangent point eta_bar in R^N:
      o_tilde(z, w) <= c + a^T z + b_E^T w_E   for ALL (z, w) in R^r x R^{d-r}.
    Returns (a, b_E, c, log_mass, ez, varz).
    """
    sig = 1.0 / (1.0 + np.exp(-np.clip(eta_bar, -500.0, 500.0)))
    r_vec = y - sig  # phi'(eta_bar)
    phi_bar = float(np.sum(y * eta_bar - np.logaddexp(0.0, eta_bar)))
    a = A_r.T @ r_vec  # (r,)
    b_E = s_E * (U_E.T @ r_vec) if s_E.shape[0] > 0 else np.zeros((0,), dtype=np.float64)
    c = phi_bar + float(np.dot(r_vec, eta0 - eta_bar))

    # Exact 1D-factorized tilted Gaussian box mass + moments in R^r
    lm_z_j, ez_j, varz_j = _box_mass_and_moments_std_jit(
        jnp.asarray(l_b, dtype=jnp.float64),
        jnp.asarray(u_b, dtype=jnp.float64),
        jnp.asarray(a, dtype=jnp.float64),
        jnp.asarray(c, dtype=jnp.float64),
    )
    lm_total = float(lm_z_j) + 0.5 * float(np.sum(b_E ** 2))
    return a, b_E, c, lm_total, np.asarray(ez_j, dtype=np.float64), np.asarray(varz_j, dtype=np.float64)


def _optimize_box_tangent_logistic(
    l_b: np.ndarray,
    u_b: np.ndarray,
    eta_init: np.ndarray,
    eta0: np.ndarray,
    A_r: np.ndarray,
    U_E: np.ndarray,
    s_E: np.ndarray,
    y: np.ndarray,
    n_iter: int = 5,
    damping: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Damped fixed-point optimization of tangent eta_bar to minimize log U(B_k).
    At every iterate, eta_bar produces a 100% globally sound upper bound on B_k x R^{d-r};
    we track and return the strictly best (lowest log_mass) iterate.
    """
    eta_bar = eta_init.copy()
    best = None
    for _ in range(n_iter):
        a, b_E, c, lm, ez, varz = _box_tangent_envelope_logistic(
            l_b, u_b, eta_bar, eta0, A_r, U_E, s_E, y
        )
        if best is None or lm < best[3]:
            best = (a, b_E, c, lm, ez, varz, eta_bar.copy())
        # Exact stationary condition: eta_bar = eta0 + A_r E[z] + E b_E
        eta_target = eta0 + A_r @ ez + (U_E @ (s_E * b_E) if s_E.shape[0] > 0 else 0.0)
        if np.linalg.norm(eta_target - eta_bar) < 1e-6:
            break
        eta_bar = (1.0 - damping) * eta_bar + damping * eta_target
    assert best is not None
    return best


def run_joint_concave_active_subspace(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    mu0: np.ndarray,
    L0: np.ndarray,
    rank_r: int = 8,
    max_boxes: int = 128,
    n_proposals: int = 8192,
    box_radius_sigma: float | None = None,
    basis_mode: str = "hessian",
    n_tangent_iter: int = 5,
    alpha_top_m_lower: int = 32,
    alpha_steps_lower: int = 6,
    seed: int = 0,
    tol: float = 1e-9,
) -> tuple[np.ndarray, ActiveSubspaceResult]:
    """
    Joint-Concave Box-Tangent Orthogonal-Complement CROWN-OS* for logistic / GP
    classification models on R^d.

    For each box B_k in R^r, global concavity of log-likelihood at tangent eta_bar_k
    gives:
      o_tilde(z, w) <= c_k + a_k^T z + b_k^T w   for ALL (z, w) in R^r x R^{d-r}.
    Integrating w ~ N(0, I_{d-r}) analytically adds 0.5 ||b_k||_2^2 with ZERO
    IBP overestimation. Exterior tail Omega_tail^z x R^{d-r} uses exact global
    ceiling m_global = 0.

    Certified lower bound uses exact w-marginalization at w_map:
      log int N(w|0,I) exp(o_tilde(z, w)) dw
        >= o_tilde(z, w_map) - 0.5 ||w_map||^2 - 0.5 logdet(I + 0.25 E^T E),
    lower-bounded in R^r via alpha-CROWN.
    """
    t0 = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu0 = np.asarray(mu0, dtype=np.float64)
    L0 = np.asarray(L0, dtype=np.float64)
    n_obs, dim = X.shape

    eta0 = X @ mu0
    X_tilde = X @ L0
    eta0_j = jnp.asarray(eta0, dtype=jnp.float64)
    X_tilde_j = jnp.asarray(X_tilde, dtype=jnp.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)

    def o_y_fn(y_vec: jax.Array) -> jax.Array:
        eta = eta0_j + X_tilde_j @ y_vec
        return jnp.sum(y_j * eta - jnp.logaddexp(0.0, eta))

    # Stage 0: MAP + Hessian + orthonormal active basis Q_r + compact residual SVD
    y_map, H_lik = _find_map_newton(o_y_fn, dim, n_steps=35)
    Q_r, A_r, U_E, s_E, V_E_amb = _compute_active_basis_glm(
        X_tilde,
        rank_r=rank_r,
        basis_mode=basis_mode,
        H_lik=H_lik,
        o_y_fn=o_y_fn,
        prewhiten_active=True,
    )
    r = Q_r.shape[1]
    k_E = int(s_E.shape[0])
    sigma_r_plus_1 = float(s_E[0]) if k_E > 0 else 0.0
    residual_frob_sq = float(np.sum(s_E ** 2)) if k_E > 0 else 0.0

    w_map_E = V_E_amb.T @ y_map if k_E > 0 else np.zeros((0,), dtype=np.float64)
    eta_w_map = U_E @ (s_E * w_map_E) if k_E > 0 else np.zeros((n_obs,), dtype=np.float64)
    if box_radius_sigma is None:
        psi_ref = float(o_y_fn(jnp.asarray(y_map))) - 0.5 * float(np.dot(y_map, y_map))
        box_radius_sigma = _choose_box_radius(
            r, m_psi=0.0, psi_ref=psi_ref, min_radius=6.5, max_radius=16.0
        )
    preprocess_time_s = time.perf_counter() - t0

    # Stage 1: Iterative monotonic box refinement in R^r
    t_build = time.perf_counter()
    L0_r = np.full((r,), -box_radius_sigma, dtype=np.float64)
    U0_r = np.full((r,), box_radius_sigma, dtype=np.float64)
    mu0_r_j = jnp.zeros((r,), dtype=jnp.float64)
    sig0_r_j = jnp.ones((r,), dtype=jnp.float64)

    z_map = Q_r.T @ y_map
    eta_init_0 = eta0 + A_r @ np.clip(z_map, L0_r, U0_r) + eta_w_map
    a0, b0, c0, lm0, ez0, varz0, eta_bar0 = _optimize_box_tangent_logistic(
        L0_r, U0_r, eta_init_0, eta0, A_r, U_E, s_E, y, n_iter=n_tangent_iter
    )
    # Offer constant global ceiling (a=0, b=0, c=0)
    lm0_ceil = float(
        cos.tilted_gaussian_box_log_mass(
            jnp.asarray(L0_r), jnp.asarray(U0_r),
            jnp.zeros((r,)), jnp.asarray(0.0), mu0_r_j, sig0_r_j
        )
    )
    if lm0_ceil < lm0:
        a0 = np.zeros((r,), dtype=np.float64)
        b0 = np.zeros((k_E,), dtype=np.float64)
        c0 = 0.0
        lm0 = lm0_ceil
        ez0_j, varz0_j = cos.tilted_gaussian_box_moments(
            jnp.asarray(L0_r), jnp.asarray(U0_r), jnp.zeros((r,)), mu0_r_j, sig0_r_j
        )
        ez0, varz0 = np.asarray(ez0_j), np.asarray(varz0_j)

    ls_list = [L0_r]
    us_list = [U0_r]
    a_list = [a0]
    b_list = [b0]
    c_list = [c0]
    lm_list = [lm0]
    ez_list = [ez0]
    varz_list = [varz0]
    eta_list = [eta_bar0]

    for _ in range(max_boxes - 1):
        idx = int(np.argmax(lm_list))
        l_p = ls_list[idx]
        u_p = us_list[idx]
        a_p = a_list[idx]
        b_p = b_list[idx]
        c_p = c_list[idx]
        ez_p = ez_list[idx]
        varz_p = varz_list[idx]
        eta_p = eta_list[idx]

        # Curvature-weighted variance split rule in R^r
        sig_p = 1.0 / (1.0 + np.exp(-np.clip(eta_p, -500.0, 500.0)))
        w_curv = sig_p * (1.0 - sig_p)  # (N,)
        diag_H_r = np.sum((A_r ** 2) * w_curv[:, None], axis=0)  # (r,)
        scores = varz_p * np.maximum(diag_H_r, 1e-12)
        # Avoid degenerate splits
        widths = u_p - l_p
        scores = np.where(widths > 1e-9, scores, -1.0)
        j_split = int(np.argmax(scores))

        # Clamped tilted-mean split point
        mid = float(np.clip(ez_p[j_split], l_p[j_split] + 0.2 * widths[j_split], l_p[j_split] + 0.8 * widths[j_split]))
        l_L, u_L = l_p.copy(), u_p.copy()
        u_L[j_split] = mid
        l_R, u_R = l_p.copy(), u_p.copy()
        l_R[j_split] = mid

        children = []
        for l_c, u_c in [(l_L, u_L), (l_R, u_R)]:
            z_center = 0.5 * (l_c + u_c)
            eta_init_c = eta0 + A_r @ z_center + (U_E @ (s_E * b_p) if k_E > 0 else 0.0)
            a_c, b_c, c_c, lm_c, ez_c, varz_c, eta_c = _optimize_box_tangent_logistic(
                l_c, u_c, eta_init_c, eta0, A_r, U_E, s_E, y, n_iter=n_tangent_iter
            )
            # Inherited parent plane check for strict monotonicity
            lm_inh_z = float(
                cos.tilted_gaussian_box_log_mass(
                    jnp.asarray(l_c), jnp.asarray(u_c),
                    jnp.asarray(a_p), jnp.asarray(c_p), mu0_r_j, sig0_r_j
                )
            )
            lm_inh = lm_inh_z + 0.5 * float(np.sum(b_p ** 2))
            if lm_inh < lm_c:
                a_c, b_c, c_c, lm_c, eta_c = a_p.copy(), b_p.copy(), c_p, lm_inh, eta_p.copy()
                ez_j, varz_j = cos.tilted_gaussian_box_moments(
                    jnp.asarray(l_c), jnp.asarray(u_c), jnp.asarray(a_c), mu0_r_j, sig0_r_j
                )
                ez_c, varz_c = np.asarray(ez_j), np.asarray(varz_j)
            children.append((l_c, u_c, a_c, b_c, c_c, lm_c, ez_c, varz_c, eta_c))

        # Replace parent with left child, append right child
        ls_list[idx], us_list[idx], a_list[idx], b_list[idx], c_list[idx], lm_list[idx], ez_list[idx], varz_list[idx], eta_list[idx] = children[0]
        l_r, u_r, a_r, b_r, c_r, lm_r, ez_r, varz_r, eta_r = children[1]
        ls_list.append(l_r)
        us_list.append(u_r)
        a_list.append(a_r)
        b_list.append(b_r)
        c_list.append(c_r)
        lm_list.append(lm_r)
        ez_list.append(ez_r)
        varz_list.append(varz_r)
        eta_list.append(eta_r)

    ls_arr = np.stack(ls_list, axis=0)  # (K, r)
    us_arr = np.stack(us_list, axis=0)
    a_arr = np.stack(a_list, axis=0)  # (K, r)
    b_arr = np.stack(b_list, axis=0)  # (K, k_E)
    c_arr = np.asarray(c_list, dtype=np.float64)  # (K,)
    lm_arr = np.asarray(lm_list, dtype=np.float64)  # (K,)

    # Exact exterior tail log-mass in R^r with m_global = 0.0 via disjoint log-slabs
    # (avoids underflow of log_p_in to 0.0 at large radii such as R = 11.5 or 13.5).
    log_mass_tail = cos.gaussian_tail_log_mass(L0_r, U0_r, mu0_r_j, sig0_r_j, m_global=0.0)

    build_time_s = time.perf_counter() - t_build

    # Stage 2: Certified evidence bounds [log L_tot, log U_tot]
    t_low = time.perf_counter()
    all_upper = np.concatenate([lm_arr, np.array([log_mass_tail], dtype=np.float64)])
    m_u = float(np.max(all_upper))
    log_z_upper = m_u + math.log(float(np.sum(np.exp(all_upper - m_u))))

    # Exact w-marginal lower bound at w_map_E:
    #   log int N(w|0,I) exp(o_tilde(z, w)) dw >= o_tilde(z, w_map) - 0.5 ||w_map||^2 - 0.5 logdet(I + 0.25 E^T E)
    half_logdet_p_minus = 0.5 * float(np.sum(np.log1p(0.25 * (s_E ** 2)))) if k_E > 0 else 0.0
    const_lb_shift = -0.5 * float(np.sum(w_map_E ** 2)) - half_logdet_p_minus
    eta_lb_base_j = jnp.asarray(eta0 + eta_w_map, dtype=jnp.float64)
    A_r_j = jnp.asarray(A_r, dtype=jnp.float64)

    def psi_low_fn(z: jax.Array) -> jax.Array:
        eta = eta_lb_base_j + A_r_j @ z
        return jnp.sum(y_j * eta - jnp.logaddexp(0.0, eta)) + const_lb_shift

    part_dummy = cos.TiltedPartition(
        ls=jnp.asarray(ls_arr, dtype=jnp.float64),
        us=jnp.asarray(us_arr, dtype=jnp.float64),
        a_tilts=jnp.asarray(a_arr, dtype=jnp.float64),
        c_tilts=jnp.asarray(c_arr + 0.5 * np.sum(b_arr ** 2, axis=-1), dtype=jnp.float64),
        log_masses=jnp.asarray(lm_arr, dtype=jnp.float64),
        log_mass_tail=log_mass_tail,
        L0=jnp.asarray(L0_r, dtype=jnp.float64),
        U0=jnp.asarray(U0_r, dtype=jnp.float64),
        mu0=mu0_r_j,
        sigma0=sig0_r_j,
        m_global=0.0,
    )
    log_z_lower, lower_a, lower_c = _compute_lower_bound_for_fn(
        psi_low_fn,
        part_dummy,
        alpha_top_m=alpha_top_m_lower,
        alpha_steps=alpha_steps_lower,
        alpha_lr=0.6,
    )
    lower_time_s = time.perf_counter() - t_low

    if log_z_lower > log_z_upper + 1e-9:
        raise RuntimeError(
            f"Invalid enclosure order: log_z_lower={log_z_lower} > log_z_upper={log_z_upper}"
        )

    # Stage 3: Tier 0 Exact OS* Sampling in R^d
    t_samp = time.perf_counter()
    rng_key = jax.random.PRNGKey(30000 + 97 * seed + dim)
    zs, log_env_z_plus_halfb2, u_acc, box_ids, is_interior = cos._sample_proposals_batch_impl(
        part_dummy.ls,
        part_dummy.us,
        part_dummy.a_tilts,
        part_dummy.c_tilts,
        part_dummy.log_masses,
        part_dummy.log_mass_tail,
        part_dummy.L0,
        part_dummy.U0,
        part_dummy.mu0,
        part_dummy.sigma0,
        n_proposals,
        0.0,
        rng_key,
    )
    zs_np = np.asarray(zs, dtype=np.float64)
    log_env_z_np = np.asarray(log_env_z_plus_halfb2, dtype=np.float64)
    u_acc_np = np.asarray(u_acc, dtype=np.float64)
    box_ids_np = np.asarray(box_ids, dtype=np.int32)
    is_interior_np = np.asarray(is_interior, dtype=bool)

    np_rng = np.random.default_rng(40000 + 97 * seed + dim)
    xi = np_rng.standard_normal(size=(n_proposals, dim))
    w_amb = xi - (xi @ Q_r) @ Q_r.T  # exact N(0, I - Q_r Q_r^T)

    if k_E > 0:
        # For interior draws in box k: w_E ~ N(b_k, I_{k_E}); for tail draws: w_E ~ N(0, I_{k_E})
        b_prop = np.zeros((n_proposals, k_E), dtype=np.float64)
        if np.any(is_interior_np):
            b_prop[is_interior_np] = b_arr[box_ids_np[is_interior_np]]
        w_E_std = w_amb @ V_E_amb  # (M, k_E)
        w_E_new = w_E_std + b_prop
        w_amb = w_amb + b_prop @ V_E_amb.T

        # Note: part_dummy.c_tilts already included +0.5 ||b_k||^2 for interior boxes,
        # so log_env_z_np = c_k + a_k^T z + 0.5 ||b_k||^2 on interior (and 0 on tail).
        # Adding log(N(w_E | b_k, I) / N(w_E | 0, I)) = b_k^T w_E - 0.5 ||b_k||^2
        # cancels 0.5 ||b_k||^2 identically, giving log_env_total = c_k + a_k^T z + b_k^T w_E!
        log_w_ratio = np.sum(b_prop * w_E_new, axis=-1) - 0.5 * np.sum(b_prop ** 2, axis=-1)
        log_env_total = log_env_z_np + log_w_ratio
    else:
        log_env_total = log_env_z_np

    y_full = zs_np @ Q_r.T + w_amb
    theta_full = mu0[None, :] + y_full @ L0.T

    eta_true = theta_full @ X.T
    log_true_o = np.sum(y[None, :] * eta_true - np.logaddexp(0.0, eta_true), axis=-1)

    gap = log_true_o - log_env_total
    finite_ok = (
        np.all(np.isfinite(theta_full), axis=-1)
        & np.isfinite(log_env_total)
        & (~np.isnan(log_true_o))
        & (~np.isposinf(log_true_o))
    )
    viol_mask = (~finite_ok) | (gap > tol)
    n_viol = int(np.sum(viol_mask))
    max_upper_gap = float(np.max(gap))

    lower_violations = 0
    min_lower_gap = float("nan")
    if np.any(is_interior_np):
        int_idx = np.where(is_interior_np)[0]
        zs_i = zs[int_idx]
        psi_low_vals = np.asarray(jax.jit(jax.vmap(psi_low_fn))(zs_i), dtype=np.float64)
        la_np = np.asarray(lower_a, dtype=np.float64)[box_ids_np[int_idx]]
        lc_np = np.asarray(lower_c, dtype=np.float64)[box_ids_np[int_idx]]
        log_low = np.sum(la_np * zs_np[int_idx], axis=-1) + lc_np
        low_gap = psi_low_vals - log_low
        lower_violations = int(np.sum((~np.isfinite(log_low)) | (low_gap < -tol)))
        min_lower_gap = float(np.min(low_gap))

    if n_viol > 0 or lower_violations > 0:
        raise RuntimeError(
            f"[{name}] Soundness violation! upper={n_viol} (max_gap={max_upper_gap:.3e}), "
            f"lower={lower_violations} (min_gap={min_lower_gap:.3e})"
        )

    accepted_mask = (~viol_mask) & (np.log(u_acc_np) <= gap)
    exact_draws = theta_full[accepted_mask]
    sample_time_s = time.perf_counter() - t_samp

    n_acc = int(exact_draws.shape[0])
    acc_rate = float(n_acc / n_proposals)
    log_z_hat = float("-inf") if n_acc == 0 else float(log_z_upper + math.log(acc_rate))
    draws_per_sec = float(n_acc / sample_time_s) if sample_time_s > 0 else 0.0

    res = ActiveSubspaceResult(
        name=name,
        dim=dim,
        n_obs=n_obs,
        rank_r=r,
        k_residual=k_E,
        sigma_r_plus_1=sigma_r_plus_1,
        residual_frob_sq=residual_frob_sq,
        m_psi=0.0,
        box_radius_sigma=box_radius_sigma,
        max_boxes=max_boxes,
        preprocess_time_s=preprocess_time_s,
        build_time_s=build_time_s,
        lower_time_s=lower_time_s,
        sample_time_s=sample_time_s,
        n_proposals=n_proposals,
        n_exact_draws=n_acc,
        accept_rate=acc_rate,
        exact_draws_per_sec=draws_per_sec,
        log_z_lower_certified=log_z_lower,
        log_z_upper_certified=log_z_upper,
        enclosure_width=log_z_upper - log_z_lower,
        log_z_hat=log_z_hat,
        soundness_violations=n_viol,
        lower_violations=lower_violations,
        max_upper_gap=max_upper_gap,
        min_lower_gap=min_lower_gap,
        n_tail_draws=int(np.sum(~is_interior_np)),
    )
    return exact_draws, res

