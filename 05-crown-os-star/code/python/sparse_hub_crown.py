"""
Lossless Global-Hub + Local-Block Sparse CROWN-OS* with Outward-Rounded
IEEE-754 Binary64 Evidence Certification up to d = 502.

Exploits conditional independence in factor-graph / hierarchical models of the form
    p(theta, x_1, ..., x_M) propto p_0(theta) * prod_{m=1}^M p_0(x_m) exp(o_m(theta, x_m))
where theta in R^{d_g} is a low-dimensional global hub and x_m in R^{d_loc} are
conditionally independent local block parameters (d = d_g + M * d_loc).

Inside each global box B_k = [l_theta, u_theta], local factor CROWN bounds
    o_m(theta, x_m) <= a_{k,m,j}^T theta + b_{k,m,j}^T x_m + c_{k,m,j}
are decoupled across m via a shared global slope a_{shared,k,m} (soundly absorbing
the slope residual (a_{k,m,j} - a_{shared,k,m})^T theta over B_k into the local
intercept), enabling exact O(M * K_loc) factorized local integration and exact
i.i.d. hierarchical rejection sampling with outward-rounded IEEE-754 certification.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import erfcx

THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parent.parent
sys.path.insert(0, str(THIS_DIR))

import certified_ieee754 as cert
import crown_os_star as cos


# =============================================================================
# 1. Fast Float64 Tilted Gaussian Box Log-Mass (Vectorized NumPy, Partition Build)
# =============================================================================


def _fast_log_int_exp_quad(lam: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Fast vectorized float64 log int_0^w exp(-lam*t - 0.5*t^2) dt for lam >= 0, w >= 0."""
    inv_s2 = 1.0 / math.sqrt(2.0)
    z1 = lam * inv_s2
    z2 = (lam + w) * inv_s2
    e1 = erfcx(z1)
    e2 = erfcx(z2)
    q = lam * w + 0.5 * w * w

    small = q < 1e-4
    w_s = np.where(small, w, 1.0)
    lam_s = np.where(small, lam, 0.0)
    poly = 1.0 - 0.5 * lam_s * w_s + ((lam_s * lam_s - 1.0) / 6.0) * (w_s * w_s)
    res_small = np.log(np.maximum(1e-300, w_s * np.maximum(1e-12, poly)))

    diff = np.maximum(1e-300, e1 - np.exp(-np.minimum(q, 700.0)) * e2)
    res_gen = 0.5 * math.log(0.5 * math.pi) + np.log(diff)
    return np.where(small, res_small, res_gen)


def fast_tilted_gaussian_box_log_mass(
    l: np.ndarray,
    u: np.ndarray,
    a_tilt: np.ndarray,
    c_tilt: np.ndarray,
    mu0: np.ndarray,
    sigma0: np.ndarray,
) -> np.ndarray:
    """Fast vectorized float64 tilted Gaussian box log-mass."""
    yl = (l - mu0) / sigma0
    yu = (u - mu0) / sigma0
    w = np.maximum(0.0, yu - yl)
    g = sigma0 * a_tilt

    left_of_box = g <= yl
    right_of_box = g >= yu
    in_box = (~left_of_box) & (~right_of_box)

    x_star = np.clip(mu0 + (sigma0 * sigma0) * a_tilt, l, u)
    log_j = np.empty_like(w, dtype=np.float64)

    if np.any(left_of_box):
        log_j[left_of_box] = _fast_log_int_exp_quad(
            yl[left_of_box] - g[left_of_box], w[left_of_box]
        )
    if np.any(right_of_box):
        log_j[right_of_box] = _fast_log_int_exp_quad(
            g[right_of_box] - yu[right_of_box], w[right_of_box]
        )
    if np.any(in_box):
        sig_b = np.broadcast_to(sigma0, l.shape)[in_box]
        w1 = np.maximum(0.0, (x_star[in_box] - l[in_box]) / sig_b)
        w2 = np.maximum(0.0, (u[in_box] - x_star[in_box]) / sig_b)
        j1 = _fast_log_int_exp_quad(np.zeros_like(w1), w1)
        j2 = _fast_log_int_exp_quad(np.zeros_like(w2), w2)
        log_j[in_box] = np.logaddexp(j1, j2)

    z_star = (x_star - mu0) / sigma0
    peak = c_tilt + np.sum(a_tilt * x_star - 0.5 * z_star * z_star, axis=-1)
    return peak + np.sum(log_j - 0.5 * math.log(2.0 * math.pi), axis=-1)


def _fast_logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(a - m_safe), axis=axis)
    res = np.squeeze(m_safe, axis=axis) + np.log(np.where(s > 0.0, s, 1.0))
    return np.where(np.isfinite(np.squeeze(m, axis=axis)), res, np.squeeze(m, axis=axis))


def _sample_gumbel_log_space(
    shape: tuple[int, ...], rng: np.random.Generator
) -> np.ndarray:
    """
    Draw i.i.d. Gumbel(0, 1) variates G = -log(E), E ~ Exp(1), in float64 without
    2^-53 truncation of the upper Gumbel tail (E -> 0) or -inf spikes.
    Refines V == 0 dyadically by 2^-53 so E = -log1p(-V) preserves true exponential
    density down to float64 subnormals (~1e-308).
    """
    v = rng.random(shape)
    zero_mask = v == 0.0
    if np.any(zero_mask):
        scale = 1.0
        while np.any(zero_mask) and scale > 0.0:
            scale *= 2.0**-53
            idx = np.where(zero_mask)
            v_next = rng.random(idx[0].shape[0])
            v[idx] = scale * v_next
            zero_mask = v == 0.0
        if np.any(zero_mask):
            v = np.where(zero_mask, np.finfo(np.float64).tiny, v)
    e = -np.log1p(-v)
    return -np.log(e)


def gumbel_max_categorical(
    log_weights: np.ndarray,
    rng: np.random.Generator,
    size: int | None = None,
) -> np.ndarray:
    """
    Log-space categorical sampling via the Gumbel-max trick:
        argmax_j (log_w_j + G_j),  G_j ~ Gumbel(0, 1).
    Avoids float64 cumulative-sum 2^-53 rounding of tiny tail log-masses
    (e.g. log_w ~ -100.9, p ~ 1.56e-44).
    If size is given and log_weights is 1D (K,), returns shape (size,).
    Otherwise draws along axis=-1 and returns shape log_weights.shape[:-1].
    """
    lw = np.asarray(log_weights, dtype=np.float64)
    if size is not None:
        if lw.ndim != 1:
            raise ValueError("size argument is only supported for 1D log_weights.")
        g = _sample_gumbel_log_space((size, lw.shape[0]), rng)
        return np.argmax(lw[None, :] + g, axis=-1)
    g = _sample_gumbel_log_space(lw.shape, rng)
    return np.argmax(lw + g, axis=-1)


# =============================================================================
# 2. Fast Float64 Factor CROWN Bounders (Partition Build)
# =============================================================================


def _logistic_crown_bounds_fast(
    l_th: np.ndarray,
    u_th: np.ndarray,
    l_x: np.ndarray,
    u_x: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
) -> dict[str, np.ndarray]:
    Z_pos = np.maximum(Z, 0.0)
    Z_neg = np.minimum(Z, 0.0)
    eta_th_lo = np.einsum("mrd,kd->kmr", Z_pos, l_th) + np.einsum("mrd,kd->kmr", Z_neg, u_th)
    eta_th_hi = np.einsum("mrd,kd->kmr", Z_pos, u_th) + np.einsum("mrd,kd->kmr", Z_neg, l_th)

    W_pos = np.maximum(W, 0.0)
    W_neg = np.minimum(W, 0.0)
    eta_x_lo = np.einsum("mrk,mjk->mjr", W_pos, l_x) + np.einsum("mrk,mjk->mjr", W_neg, u_x)
    eta_x_hi = np.einsum("mrk,mjk->mjr", W_pos, u_x) + np.einsum("mrk,mjk->mjr", W_neg, l_x)

    eta_lo = eta_th_lo[:, :, None, :] + eta_x_lo[None, :, :, :]
    eta_hi = eta_th_hi[:, :, None, :] + eta_x_hi[None, :, :, :]

    def _sp(z: np.ndarray) -> np.ndarray:
        return np.where(z > 0.0, z + np.log1p(np.exp(-np.abs(z))), np.log1p(np.exp(-np.abs(z))))

    def _sig(z: np.ndarray) -> np.ndarray:
        return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

    eta_m = 0.5 * (eta_lo + eta_hi)
    lb_a = _sig(eta_m)
    lb_b = _sp(eta_m) - lb_a * eta_m

    w_eta = eta_hi - eta_lo
    sp_lo = _sp(eta_lo)
    sp_hi = _sp(eta_hi)
    ub_a = np.where(w_eta > 1e-12, (sp_hi - sp_lo) / np.maximum(w_eta, 1e-12), lb_a)
    ub_b = np.maximum(sp_lo - ub_a * eta_lo, sp_hi - ub_a * eta_hi)

    s_hi = y[None, :, None, :] - lb_a
    c_hi = np.sum(-lb_b, axis=-1)
    s_lo = y[None, :, None, :] - ub_a
    c_lo = np.sum(-ub_b, axis=-1)

    a_hi = np.einsum("kmjr,mrd->kmjd", s_hi, Z)
    b_hi = np.einsum("kmjr,mrl->kmjl", s_hi, W)
    a_lo = np.einsum("kmjr,mrd->kmjd", s_lo, Z)
    b_lo = np.einsum("kmjr,mrl->kmjl", s_lo, W)
    return {"a_hi": a_hi, "b_hi": b_hi, "c_hi": c_hi, "a_lo": a_lo, "b_lo": b_lo, "c_lo": c_lo}


def _student_t_crown_bounds_fast(
    l_th: np.ndarray,
    u_th: np.ndarray,
    l_x: np.ndarray,
    u_x: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
    nu: float = 4.0,
    scale: float = 1.0,
) -> dict[str, np.ndarray]:
    Z_pos = np.maximum(Z, 0.0)
    Z_neg = np.minimum(Z, 0.0)
    eta_th_lo = np.einsum("mrd,kd->kmr", Z_pos, l_th) + np.einsum("mrd,kd->kmr", Z_neg, u_th)
    eta_th_hi = np.einsum("mrd,kd->kmr", Z_pos, u_th) + np.einsum("mrd,kd->kmr", Z_neg, l_th)

    W_pos = np.maximum(W, 0.0)
    W_neg = np.minimum(W, 0.0)
    eta_x_lo = np.einsum("mrk,mjk->mjr", W_pos, l_x) + np.einsum("mrk,mjk->mjr", W_neg, u_x)
    eta_x_hi = np.einsum("mrk,mjk->mjr", W_pos, u_x) + np.einsum("mrk,mjk->mjr", W_neg, l_x)

    eta_lo = eta_th_lo[:, :, None, :] + eta_x_lo[None, :, :, :]
    eta_hi = eta_th_hi[:, :, None, :] + eta_x_hi[None, :, :, :]

    y_b = y[None, :, None, :]
    r_lo = eta_lo - y_b
    r_hi = eta_hi - y_b
    denom = nu * scale * scale

    crosses = (r_lo < 0.0) & (r_hi > 0.0)
    u_lo = np.where(crosses, 0.0, np.minimum(r_lo * r_lo, r_hi * r_hi)) / denom
    u_hi = np.maximum(r_lo * r_lo, r_hi * r_hi) / denom

    u_m = 0.5 * (u_lo + u_hi)
    du = u_hi - u_lo
    f_lo = np.log1p(u_lo)
    f_hi = np.log1p(u_hi)
    f_m = np.log1p(u_m)

    lb_a = np.where(du > 1e-12, (f_hi - f_lo) / np.maximum(du, 1e-12), 1.0 / (1.0 + u_m))
    lb_b = np.minimum(f_lo - lb_a * u_lo, f_hi - lb_a * u_hi)
    ub_a = 1.0 / (1.0 + u_m)
    ub_b = f_m - ub_a * u_m

    wt = -0.5 * (nu + 1.0)
    k_u = wt * lb_a
    b_u = wt * lb_b
    k_l = wt * ub_a
    b_l = wt * ub_b

    r0 = 0.5 * (r_lo + r_hi)
    u_al = (2.0 * r0) / denom
    u_bl = -(r0 * r0) / denom
    u_au = (r_lo + r_hi) / denom
    u_bu = -(r_lo * r_hi) / denom

    s_hi = k_u * u_al
    c_hi = np.sum(k_u * u_bl + b_u - s_hi * y_b, axis=-1)
    s_lo = k_l * u_au
    c_lo = np.sum(k_l * u_bu + b_l - s_lo * y_b, axis=-1)

    a_hi = np.einsum("kmjr,mrd->kmjd", s_hi, Z)
    b_hi = np.einsum("kmjr,mrl->kmjl", s_hi, W)
    a_lo = np.einsum("kmjr,mrd->kmjd", s_lo, Z)
    b_lo = np.einsum("kmjr,mrl->kmjl", s_lo, W)
    return {"a_hi": a_hi, "b_hi": b_hi, "c_hi": c_hi, "a_lo": a_lo, "b_lo": b_lo, "c_lo": c_lo}


def _gaussian_crown_bounds_fast(
    l_th: np.ndarray,
    u_th: np.ndarray,
    l_x: np.ndarray,
    u_x: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
    sigma_y: float = 1.0,
) -> dict[str, np.ndarray]:
    """Fast CROWN bounds for Gaussian regression o_m = -0.5 / sigma_y^2 * sum_r (eta_r - y_r)^2."""
    Z_pos = np.maximum(Z, 0.0)
    Z_neg = np.minimum(Z, 0.0)
    eta_th_lo = np.einsum("mrd,kd->kmr", Z_pos, l_th) + np.einsum("mrd,kd->kmr", Z_neg, u_th)
    eta_th_hi = np.einsum("mrd,kd->kmr", Z_pos, u_th) + np.einsum("mrd,kd->kmr", Z_neg, l_th)

    W_pos = np.maximum(W, 0.0)
    W_neg = np.minimum(W, 0.0)
    eta_x_lo = np.einsum("mrk,mjk->mjr", W_pos, l_x) + np.einsum("mrk,mjk->mjr", W_neg, u_x)
    eta_x_hi = np.einsum("mrk,mjk->mjr", W_pos, u_x) + np.einsum("mrk,mjk->mjr", W_neg, l_x)

    eta_lo = eta_th_lo[:, :, None, :] + eta_x_lo[None, :, :, :]
    eta_hi = eta_th_hi[:, :, None, :] + eta_x_hi[None, :, :, :]

    y_b = y[None, :, None, :]
    r_lo = eta_lo - y_b
    r_hi = eta_hi - y_b
    inv_2s2 = -0.5 / (sigma_y * sigma_y)

    r0 = 0.5 * (r_lo + r_hi)
    s_hi = inv_2s2 * (2.0 * r0)
    c_hi = np.sum(inv_2s2 * (-(r0 * r0)) - s_hi * y_b, axis=-1)

    s_lo = inv_2s2 * (r_lo + r_hi)
    c_lo = np.sum(inv_2s2 * (-(r_lo * r_hi)) - s_lo * y_b, axis=-1)

    a_hi = np.einsum("kmjr,mrd->kmjd", s_hi, Z)
    b_hi = np.einsum("kmjr,mrl->kmjl", s_hi, W)
    a_lo = np.einsum("kmjr,mrd->kmjd", s_lo, Z)
    b_lo = np.einsum("kmjr,mrl->kmjl", s_lo, W)
    return {"a_hi": a_hi, "b_hi": b_hi, "c_hi": c_hi, "a_lo": a_lo, "b_lo": b_lo, "c_lo": c_lo}


# =============================================================================
# 3. Certified Outward-Rounded IEEE-754 Factor Bounders
# =============================================================================


def _backproject_ieee754(
    s_pt: np.ndarray,
    c_r: np.ndarray,
    l_th: np.ndarray,
    u_th: np.ndarray,
    l_x: np.ndarray,
    u_x: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    is_upper: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sp_e = s_pt[..., None]
    Z_e = Z[None, :, None, :, :]
    W_e = W[None, :, None, :, :]

    pZ_lo, pZ_hi = cert.ia_mul(sp_e, sp_e, Z_e, Z_e)
    a_int_lo, a_int_hi = cert.ia_sum(pZ_lo, pZ_hi, axis=-2)
    a_pt = 0.5 * (a_int_lo + a_int_hi)
    da_lo, da_hi = cert.ia_sub(a_int_lo, a_int_hi, a_pt, a_pt)
    ea_lo, ea_hi = cert.ia_mul(da_lo, da_hi, l_th[:, None, None, :], u_th[:, None, None, :])
    sum_ea_lo, sum_ea_hi = cert.ia_sum(ea_lo, ea_hi, axis=-1)

    pW_lo, pW_hi = cert.ia_mul(sp_e, sp_e, W_e, W_e)
    b_int_lo, b_int_hi = cert.ia_sum(pW_lo, pW_hi, axis=-2)
    b_pt = 0.5 * (b_int_lo + b_int_hi)
    db_lo, db_hi = cert.ia_sub(b_int_lo, b_int_hi, b_pt, b_pt)
    eb_lo, eb_hi = cert.ia_mul(db_lo, db_hi, l_x[None, :, :, :], u_x[None, :, :, :])
    sum_eb_lo, sum_eb_hi = cert.ia_sum(eb_lo, eb_hi, axis=-1)

    c_sum_lo, c_sum_hi = cert.ia_sum(c_r, c_r, axis=-1)
    if is_upper:
        _, c1 = cert.ia_add(c_sum_lo, c_sum_hi, sum_ea_lo, sum_ea_hi)
        _, c_out = cert.ia_add(c1, c1, sum_eb_lo, sum_eb_hi)
    else:
        c1, _ = cert.ia_add(c_sum_lo, c_sum_hi, sum_ea_lo, sum_ea_hi)
        c_out, _ = cert.ia_add(c1, c1, sum_eb_lo, sum_eb_hi)
    return a_pt, b_pt, c_out


def _eta_interval_ieee754(
    l_th: np.ndarray,
    u_th: np.ndarray,
    l_x: np.ndarray,
    u_x: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    Zt = Z[None, :, :, :]
    p_th_lo, p_th_hi = cert.ia_mul(Zt, Zt, l_th[:, None, None, :], u_th[:, None, None, :])
    eta_th_lo, eta_th_hi = cert.ia_sum(p_th_lo, p_th_hi, axis=-1)

    Wt = W[:, None, :, :]
    p_x_lo, p_x_hi = cert.ia_mul(Wt, Wt, l_x[:, :, None, :], u_x[:, :, None, :])
    eta_x_lo, eta_x_hi = cert.ia_sum(p_x_lo, p_x_hi, axis=-1)

    return cert.ia_add(
        eta_th_lo[:, :, None, :],
        eta_th_hi[:, :, None, :],
        eta_x_lo[None, :, :, :],
        eta_x_hi[None, :, :, :],
    )


def _logistic_crown_bounds_ieee754(
    l_th: np.ndarray,
    u_th: np.ndarray,
    l_x: np.ndarray,
    u_x: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
) -> dict[str, np.ndarray]:
    eta_lo, eta_hi = _eta_interval_ieee754(l_th, u_th, l_x, u_x, Z, W)
    lb_a, lb_b, ub_a, ub_b = cert._cert_relax_softplus(eta_lo, eta_hi)
    y_b = y[None, :, None, :]

    s_hi_lo, s_hi_hi = cert.ia_sub(y_b, y_b, lb_a, lb_a)
    s_hi_pt = 0.5 * (s_hi_lo + s_hi_hi)
    ds_hi_lo, ds_hi_hi = cert.ia_sub(s_hi_lo, s_hi_hi, s_hi_pt, s_hi_pt)
    _, err_hi = cert.ia_mul(ds_hi_lo, ds_hi_hi, eta_lo, eta_hi)
    _, c_r_hi = cert.ia_add(-lb_b, -lb_b, err_hi, err_hi)

    s_lo_lo, s_lo_hi = cert.ia_sub(y_b, y_b, ub_a, ub_a)
    s_lo_pt = 0.5 * (s_lo_lo + s_lo_hi)
    ds_lo_lo, ds_lo_hi = cert.ia_sub(s_lo_lo, s_lo_hi, s_lo_pt, s_lo_pt)
    err_lo, _ = cert.ia_mul(ds_lo_lo, ds_lo_hi, eta_lo, eta_hi)
    c_r_lo, _ = cert.ia_add(-ub_b, -ub_b, err_lo, err_lo)

    a_hi, b_hi, c_hi = _backproject_ieee754(
        s_hi_pt, c_r_hi, l_th, u_th, l_x, u_x, Z, W, is_upper=True
    )
    a_lo, b_lo, c_lo = _backproject_ieee754(
        s_lo_pt, c_r_lo, l_th, u_th, l_x, u_x, Z, W, is_upper=False
    )
    return {"a_hi": a_hi, "b_hi": b_hi, "c_hi": c_hi, "a_lo": a_lo, "b_lo": b_lo, "c_lo": c_lo}


def _student_t_crown_bounds_ieee754(
    l_th: np.ndarray,
    u_th: np.ndarray,
    l_x: np.ndarray,
    u_x: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
    nu: float = 4.0,
    scale: float = 1.0,
) -> dict[str, np.ndarray]:
    eta_lo, eta_hi = _eta_interval_ieee754(l_th, u_th, l_x, u_x, Z, W)

    y_b = y[None, :, None, :]
    r_lo, r_hi = cert.ia_sub(eta_lo, eta_hi, y_b, y_b)
    r2_lo, r2_hi = cert.ia_sq(r_lo, r_hi)
    denom_lo, denom_hi = cert.ia_mul(
        np.asarray(nu),
        np.asarray(nu),
        *cert.ia_sq(np.asarray(scale), np.asarray(scale)),
    )
    u_lo, u_hi = cert.ia_div(r2_lo, r2_hi, denom_lo, denom_hi)
    u_lo = np.maximum(0.0, u_lo)

    def _ia_log1p(lo, hi):
        return cert.ia_log1p(lo, hi)

    def _ia_dlog1p(lo, hi):
        o_lo, o_hi = cert.ia_add(np.ones_like(lo), np.ones_like(hi), lo, hi)
        return cert.ia_div(np.ones_like(lo), np.ones_like(hi), o_lo, o_hi)

    lb_a, lb_b, ub_a, ub_b = cert._cert_relax_concave(_ia_log1p, _ia_dlog1p, u_lo, u_hi)
    # Enforce nonnegative secant slope BEFORE multiplying by negative weight wt_hi <= 0,
    # recomputing the certified concave lower intercept from both endpoints so the
    # resulting negative-slope interval [k_u_lo, k_u_hi] is never reversed.
    if np.any(lb_a < 0.0):
        lb_a = np.maximum(0.0, lb_a)
        fl_lo, fl_hi = _ia_log1p(u_lo, u_lo)
        fu_lo, fu_hi = _ia_log1p(u_hi, u_hi)
        b_at_l_lo, _ = cert.ia_sub(fl_lo, fl_hi, *cert.ia_mul_const(u_lo, u_lo, lb_a))
        b_at_u_lo, _ = cert.ia_sub(fu_lo, fu_hi, *cert.ia_mul_const(u_hi, u_hi, lb_a))
        lb_b = np.minimum(b_at_l_lo, b_at_u_lo)
    wt_lo, wt_hi = cert.ia_mul_const(
        *cert.ia_add(np.asarray(nu), np.asarray(nu), np.asarray(1.0), np.asarray(1.0)),
        -0.5,
    )
    k_u_lo, k_u_hi = cert.ia_mul(wt_lo, wt_hi, lb_a, lb_a)
    b_u_lo, b_u_hi = cert.ia_mul(wt_lo, wt_hi, lb_b, lb_b)
    k_u_hi = np.minimum(0.0, k_u_hi)

    k_l_lo, k_l_hi = cert.ia_mul(wt_lo, wt_hi, ub_a, ub_a)
    b_l_lo, b_l_hi = cert.ia_mul(wt_lo, wt_hi, ub_b, ub_b)
    k_l_hi = np.minimum(0.0, k_l_hi)

    r0 = 0.5 * (r_lo + r_hi)
    q_al_lo, q_al_hi = cert.ia_mul_const(r0, r0, 2.0)
    r0_sq_lo, r0_sq_hi = cert.ia_sq(r0, r0)
    q_bl_lo, q_bl_hi = -r0_sq_hi, -r0_sq_lo

    q_au_lo, q_au_hi = cert.ia_add(r_lo, r_lo, r_hi, r_hi)
    p_rl_rh_lo, p_rl_rh_hi = cert.ia_mul(r_lo, r_lo, r_hi, r_hi)
    q_bu_lo, q_bu_hi = -p_rl_rh_hi, -p_rl_rh_lo

    u_al_lo, u_al_hi = cert.ia_div(q_al_lo, q_al_hi, denom_lo, denom_hi)
    u_bl_lo, u_bl_hi = cert.ia_div(q_bl_lo, q_bl_hi, denom_lo, denom_hi)
    u_au_lo, u_au_hi = cert.ia_div(q_au_lo, q_au_hi, denom_lo, denom_hi)
    u_bu_lo, u_bu_hi = cert.ia_div(q_bu_lo, q_bu_hi, denom_lo, denom_hi)

    s_hi_lo, s_hi_hi = cert.ia_mul(k_u_lo, k_u_hi, u_al_lo, u_al_hi)
    ku_ubl_lo, ku_ubl_hi = cert.ia_mul(k_u_lo, k_u_hi, u_bl_lo, u_bl_hi)
    cr_base_lo, cr_base_hi = cert.ia_add(ku_ubl_lo, ku_ubl_hi, b_u_lo, b_u_hi)
    sy_hi_lo, sy_hi_hi = cert.ia_mul(s_hi_lo, s_hi_hi, y_b, y_b)
    c_eta_hi_lo, c_eta_hi_hi = cert.ia_sub(cr_base_lo, cr_base_hi, sy_hi_lo, sy_hi_hi)
    s_hi_pt = 0.5 * (s_hi_lo + s_hi_hi)
    ds_hi_lo, ds_hi_hi = cert.ia_sub(s_hi_lo, s_hi_hi, s_hi_pt, s_hi_pt)
    _, err_hi = cert.ia_mul(ds_hi_lo, ds_hi_hi, eta_lo, eta_hi)
    _, c_r_hi = cert.ia_add(c_eta_hi_hi, c_eta_hi_hi, err_hi, err_hi)

    s_lo_lo, s_lo_hi = cert.ia_mul(k_l_lo, k_l_hi, u_au_lo, u_au_hi)
    kl_ubu_lo, kl_ubu_hi = cert.ia_mul(k_l_lo, k_l_hi, u_bu_lo, u_bu_hi)
    crl_base_lo, crl_base_hi = cert.ia_add(kl_ubu_lo, kl_ubu_hi, b_l_lo, b_l_hi)
    sy_lo_lo, sy_lo_hi = cert.ia_mul(s_lo_lo, s_lo_hi, y_b, y_b)
    c_eta_lo_lo, c_eta_lo_hi = cert.ia_sub(crl_base_lo, crl_base_hi, sy_lo_lo, sy_lo_hi)
    s_lo_pt = 0.5 * (s_lo_lo + s_lo_hi)
    ds_lo_lo, ds_lo_hi = cert.ia_sub(s_lo_lo, s_lo_hi, s_lo_pt, s_lo_pt)
    err_lo, _ = cert.ia_mul(ds_lo_lo, ds_lo_hi, eta_lo, eta_hi)
    c_r_lo, _ = cert.ia_add(c_eta_lo_lo, c_eta_lo_lo, err_lo, err_lo)

    a_hi, b_hi, c_hi = _backproject_ieee754(
        s_hi_pt, c_r_hi, l_th, u_th, l_x, u_x, Z, W, is_upper=True
    )
    a_lo, b_lo, c_lo = _backproject_ieee754(
        s_lo_pt, c_r_lo, l_th, u_th, l_x, u_x, Z, W, is_upper=False
    )
    return {"a_hi": a_hi, "b_hi": b_hi, "c_hi": c_hi, "a_lo": a_lo, "b_lo": b_lo, "c_lo": c_lo}


def _gaussian_crown_bounds_ieee754(
    l_th: np.ndarray,
    u_th: np.ndarray,
    l_x: np.ndarray,
    u_x: np.ndarray,
    Z: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
    sigma_y: float = 1.0,
) -> dict[str, np.ndarray]:
    """Outward-rounded IEEE-754 CROWN bounds for Gaussian regression (analytic oracle check)."""
    eta_lo, eta_hi = _eta_interval_ieee754(l_th, u_th, l_x, u_x, Z, W)
    y_b = y[None, :, None, :]
    r_lo, r_hi = cert.ia_sub(eta_lo, eta_hi, y_b, y_b)

    s2_lo, s2_hi = cert.ia_sq(np.asarray(sigma_y), np.asarray(sigma_y))
    denom_lo, denom_hi = cert.ia_mul_const(s2_lo, s2_hi, 2.0)
    wt_lo, wt_hi = cert.ia_div(np.asarray(-1.0), np.asarray(-1.0), denom_lo, denom_hi)

    r0 = 0.5 * (r_lo + r_hi)
    q_al_lo, q_al_hi = cert.ia_mul_const(r0, r0, 2.0)
    r0_sq_lo, r0_sq_hi = cert.ia_sq(r0, r0)
    q_bl_lo, q_bl_hi = -r0_sq_hi, -r0_sq_lo

    q_au_lo, q_au_hi = cert.ia_add(r_lo, r_lo, r_hi, r_hi)
    p_rl_rh_lo, p_rl_rh_hi = cert.ia_mul(r_lo, r_lo, r_hi, r_hi)
    q_bu_lo, q_bu_hi = -p_rl_rh_hi, -p_rl_rh_lo

    s_hi_lo, s_hi_hi = cert.ia_mul(wt_lo, wt_hi, q_al_lo, q_al_hi)
    c_base_hi_lo, c_base_hi_hi = cert.ia_mul(wt_lo, wt_hi, q_bl_lo, q_bl_hi)
    sy_hi_lo, sy_hi_hi = cert.ia_mul(s_hi_lo, s_hi_hi, y_b, y_b)
    _, c_eta_hi_hi = cert.ia_sub(c_base_hi_lo, c_base_hi_hi, sy_hi_lo, sy_hi_hi)
    s_hi_pt = 0.5 * (s_hi_lo + s_hi_hi)
    ds_hi_lo, ds_hi_hi = cert.ia_sub(s_hi_lo, s_hi_hi, s_hi_pt, s_hi_pt)
    _, err_hi = cert.ia_mul(ds_hi_lo, ds_hi_hi, eta_lo, eta_hi)
    _, c_r_hi = cert.ia_add(c_eta_hi_hi, c_eta_hi_hi, err_hi, err_hi)

    s_lo_lo, s_lo_hi = cert.ia_mul(wt_lo, wt_hi, q_au_lo, q_au_hi)
    c_base_lo_lo, c_base_lo_hi = cert.ia_mul(wt_lo, wt_hi, q_bu_lo, q_bu_hi)
    sy_lo_lo, sy_lo_hi = cert.ia_mul(s_lo_lo, s_lo_hi, y_b, y_b)
    c_eta_lo_lo, _ = cert.ia_sub(c_base_lo_lo, c_base_lo_hi, sy_lo_lo, sy_lo_hi)
    s_lo_pt = 0.5 * (s_lo_lo + s_lo_hi)
    ds_lo_lo, ds_lo_hi = cert.ia_sub(s_lo_lo, s_lo_hi, s_lo_pt, s_lo_pt)
    err_lo, _ = cert.ia_mul(ds_lo_lo, ds_lo_hi, eta_lo, eta_hi)
    c_r_lo, _ = cert.ia_add(c_eta_lo_lo, c_eta_lo_lo, err_lo, err_lo)

    a_hi, b_hi, c_hi = _backproject_ieee754(
        s_hi_pt, c_r_hi, l_th, u_th, l_x, u_x, Z, W, is_upper=True
    )
    a_lo, b_lo, c_lo = _backproject_ieee754(
        s_lo_pt, c_r_lo, l_th, u_th, l_x, u_x, Z, W, is_upper=False
    )
    return {"a_hi": a_hi, "b_hi": b_hi, "c_hi": c_hi, "a_lo": a_lo, "b_lo": b_lo, "c_lo": c_lo}


# =============================================================================
# 4. Partition Geometry & Evaluators (Fast Float64 + Chunked IEEE-754)
# =============================================================================


def make_core_shell_boxes(
    L0: np.ndarray, U0: np.ndarray, core_l: np.ndarray, core_u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact guillotine core-shell decomposition of [L0, U0] around [core_l, core_u]."""
    d_g = L0.shape[0]
    ls = [core_l.copy()]
    us = [core_u.copy()]
    for r in range(d_g):
        if core_l[r] > L0[r]:
            sl, su = L0.copy(), U0.copy()
            sl[:r], su[:r], su[r] = core_l[:r], core_u[:r], core_l[r]
            ls.append(sl)
            us.append(su)
        if core_u[r] < U0[r]:
            sl, su = L0.copy(), U0.copy()
            sl[:r], su[:r], sl[r] = core_l[:r], core_u[:r], core_u[r]
            ls.append(sl)
            us.append(su)
    return np.stack(ls, axis=0), np.stack(us, axis=0)


def make_geometric_shells(
    L0_g: np.ndarray,
    U0_g: np.ndarray,
    th_hat: np.ndarray,
    th_sd: np.ndarray,
    radii: tuple[float, ...] = (4.5, 10.0, 25.0, 60.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Nested geometric core-shell guillotine partition of [L0_g, U0_g]."""
    curr_l, curr_u = L0_g.copy(), U0_g.copy()
    shells_l: list[np.ndarray] = []
    shells_u: list[np.ndarray] = []
    for mult in reversed(radii):
        in_l = np.maximum(curr_l + 1e-3, th_hat - mult * th_sd)
        in_u = np.minimum(curr_u - 1e-3, th_hat + mult * th_sd)
        if np.all(in_l < in_u):
            ls, us = make_core_shell_boxes(curr_l, curr_u, in_l, in_u)
            if ls.shape[0] > 1:
                shells_l.append(ls[1:])
                shells_u.append(us[1:])
            curr_l, curr_u = in_l, in_u
    l_th = np.concatenate([[curr_l]] + shells_l, axis=0)
    u_th = np.concatenate([[curr_u]] + shells_u, axis=0)
    return l_th, u_th


def make_local_1d_grid(
    mu_m: np.ndarray, sigma_m: np.ndarray, R_loc: float, K_loc: int
) -> tuple[np.ndarray, np.ndarray]:
    """Non-uniform 1D local box grid covering [-R_loc, R_loc] in standardized units."""
    if K_loc >= 8 and R_loc > 8.0:
        n_inner = K_loc - 6
        inner_knots = np.linspace(-3.5, 3.5, n_inner + 1)
        knots = np.concatenate([[-R_loc, -7.5, -5.0], inner_knots, [5.0, 7.5, R_loc]])
    else:
        n_inner = max(2, K_loc - 4)
        inner_knots = np.linspace(-3.5, 3.5, n_inner + 1)
        knots = np.concatenate([[-R_loc, -5.0], inner_knots, [5.0, R_loc]])
    l_std, u_std = knots[:-1], knots[1:]
    l_x = mu_m[:, None, :] + sigma_m[:, None, :] * l_std[None, :, None]
    u_x = mu_m[:, None, :] + sigma_m[:, None, :] * u_std[None, :, None]
    return l_x, u_x


def evaluate_global_boxes_fast(
    l_th: np.ndarray,
    u_th: np.ndarray,
    l_x: np.ndarray,
    u_x: np.ndarray,
    mu_g: np.ndarray,
    sigma_g: np.ndarray,
    mu_m: np.ndarray,
    sigma_m: np.ndarray,
    m_local: np.ndarray,
    log_p_loc_tail: np.ndarray | float,
    factor_bounder_fast,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast float64 evaluation of (log_U_box, log_L_box, use_zero_tilt) for greedy splitting."""
    K_g, _ = l_th.shape
    M, K_loc, d_loc = l_x.shape

    mu_loc_b = np.asarray(mu_m, dtype=np.float64)
    sigma_loc_b = np.asarray(sigma_m, dtype=np.float64)
    if mu_loc_b.ndim == 2:
        mu_loc_b = mu_loc_b[None, :, None, :]
        sigma_loc_b = sigma_loc_b[None, :, None, :]
    log_p_loc_tail_arr = np.broadcast_to(np.asarray(log_p_loc_tail, dtype=np.float64), (M,))

    fb = factor_bounder_fast(l_th, u_th, l_x, u_x)
    a_hi, b_hi, c_hi = fb["a_hi"], fb["b_hi"], fb["c_hi"]
    a_lo, b_lo, c_lo = fb["a_lo"], fb["b_lo"], fb["c_lo"]
    th_mid = 0.5 * (l_th + u_th)

    lx_b = np.broadcast_to(l_x[None, ...], (K_g, M, K_loc, d_loc))
    ux_b = np.broadcast_to(u_x[None, ...], (K_g, M, K_loc, d_loc))

    c_mid_hi = c_hi + np.einsum("kmjd,kd->kmj", a_hi, th_mid)
    lm_mid_hi = fast_tilted_gaussian_box_log_mass(lx_b, ux_b, b_hi, c_mid_hi, mu_loc_b, sigma_loc_b)
    w_hi = np.exp(lm_mid_hi - np.max(lm_mid_hi, axis=-1, keepdims=True))
    w_hi /= np.sum(w_hi, axis=-1, keepdims=True)
    a_shared_hi = np.einsum("kmj,kmjd->kmd", w_hi, a_hi)

    c_mid_lo = c_lo + np.einsum("kmjd,kd->kmj", a_lo, th_mid)
    lm_mid_lo = fast_tilted_gaussian_box_log_mass(lx_b, ux_b, b_lo, c_mid_lo, mu_loc_b, sigma_loc_b)
    w_lo = np.exp(lm_mid_lo - np.max(lm_mid_lo, axis=-1, keepdims=True))
    w_lo /= np.sum(w_lo, axis=-1, keepdims=True)
    a_shared_lo = np.einsum("kmj,kmjd->kmd", w_lo, a_lo)

    # Upper (factorized CROWN)
    da_hi = a_hi - a_shared_hi[:, :, None, :]
    delta_hi = np.sum(
        np.maximum(da_hi * l_th[:, None, None, :], da_hi * u_th[:, None, None, :]), axis=-1
    )
    lm_loc_int_hi = fast_tilted_gaussian_box_log_mass(
        lx_b, ux_b, b_hi, c_hi + delta_hi, mu_loc_b, sigma_loc_b
    )
    neg_a = -a_shared_hi
    delta_tail = np.sum(
        np.maximum(neg_a * l_th[:, None, :], neg_a * u_th[:, None, :]), axis=-1
    )
    lm_loc_tail_hi = m_local[None, :] + delta_tail + log_p_loc_tail_arr[None, :]
    lm_loc_all_hi = np.concatenate([lm_loc_int_hi, lm_loc_tail_hi[:, :, None]], axis=-1)
    sum_log_Z_loc_hi = np.sum(_fast_logsumexp(lm_loc_all_hi, axis=-1), axis=-1)
    A_hi = np.sum(a_shared_hi, axis=1)
    log_Z_th_hi = fast_tilted_gaussian_box_log_mass(
        l_th, u_th, A_hi, np.zeros(K_g), mu_g, sigma_g
    )
    log_U_crown = log_Z_th_hi + sum_log_Z_loc_hi

    # Zero-tilt global ceiling bound: o(theta, x) <= M_tot = sum(m_local)
    M_tot = float(np.sum(m_local))
    log_U_zero = fast_tilted_gaussian_box_log_mass(
        l_th, u_th, np.zeros_like(l_th), np.full(K_g, M_tot), mu_g, sigma_g
    )
    use_zero_tilt = log_U_zero < log_U_crown
    log_U = np.where(use_zero_tilt, log_U_zero, log_U_crown)

    # Lower
    da_lo = a_lo - a_shared_lo[:, :, None, :]
    delta_lo = np.sum(
        np.minimum(da_lo * l_th[:, None, None, :], da_lo * u_th[:, None, None, :]), axis=-1
    )
    lm_loc_int_lo = fast_tilted_gaussian_box_log_mass(
        lx_b, ux_b, b_lo, c_lo + delta_lo, mu_loc_b, sigma_loc_b
    )
    sum_log_Z_loc_lo = np.sum(_fast_logsumexp(lm_loc_int_lo, axis=-1), axis=-1)
    A_lo = np.sum(a_shared_lo, axis=1)
    log_Z_th_lo = fast_tilted_gaussian_box_log_mass(
        l_th, u_th, A_lo, np.zeros(K_g), mu_g, sigma_g
    )
    log_L = log_Z_th_lo + sum_log_Z_loc_lo
    return log_U, log_L, use_zero_tilt


def evaluate_global_boxes_ieee754(
    l_th: np.ndarray,
    u_th: np.ndarray,
    l_x: np.ndarray,
    u_x: np.ndarray,
    L_loc: np.ndarray,
    U_loc: np.ndarray,
    mu_g: np.ndarray,
    sigma_g: np.ndarray,
    mu_m: np.ndarray,
    sigma_m: np.ndarray,
    m_local: np.ndarray,
    factor_bounder_cert,
    use_zero_tilt_hint: np.ndarray | None = None,
    chunk_size: int = 16,
) -> dict[str, np.ndarray]:
    """
    Full outward-rounded IEEE-754 certification on the final K_g global boxes,
    evaluated in chunks over K_g to keep peak memory small even at d = 502.
    Integrates each local block m under its own (mu_m[m], sigma_m[m]) and
    local exterior bounds (L_loc[m], U_loc[m]).
    """
    K_g, d_g = l_th.shape
    M, K_loc, d_loc = l_x.shape
    mu_m = np.asarray(mu_m, dtype=np.float64)
    sigma_m = np.asarray(sigma_m, dtype=np.float64)
    mu_loc_b = mu_m[None, :, None, :]
    sigma_loc_b = sigma_m[None, :, None, :]
    same_local_prior = bool(np.all(mu_m == mu_m[0]) and np.all(sigma_m == sigma_m[0]))
    same_local_ext = same_local_prior and bool(
        np.all(L_loc == L_loc[0]) and np.all(U_loc == U_loc[0])
    )

    # Certified global ceiling sum(m_local)
    _, M_tot_hi_arr = cert.ia_sum(m_local, m_local, axis=0)
    M_tot_hi = float(M_tot_hi_arr)

    # Certified zero-tilt upper bound for every global box
    _, log_U_zero_hi = cert.certified_tilted_gaussian_box_log_mass(
        l_th,
        u_th,
        np.zeros_like(l_th),
        np.full(K_g, M_tot_hi, dtype=np.float64),
        mu_g,
        sigma_g,
    )

    # Certified local tail log-mass per block m
    if same_local_ext:
        lt_lo_single, lt_hi_single = cert.certified_tail_log_mass(
            L_loc[0], U_loc[0], mu_m[0], sigma_m[0], 0.0
        )
        log_p_loc_tail_lo = np.full(M, lt_lo_single, dtype=np.float64)
        log_p_loc_tail_hi = np.full(M, lt_hi_single, dtype=np.float64)
    else:
        log_p_loc_tail_lo = np.empty(M, dtype=np.float64)
        log_p_loc_tail_hi = np.empty(M, dtype=np.float64)
        for m in range(M):
            lt_lo_m, lt_hi_m = cert.certified_tail_log_mass(
                L_loc[m], U_loc[m], mu_m[m], sigma_m[m], 0.0
            )
            log_p_loc_tail_lo[m] = lt_lo_m
            log_p_loc_tail_hi[m] = lt_hi_m

    # Allocate output arrays
    log_U_box_hi = log_U_zero_hi.copy()
    log_L_box_lo = np.full(K_g, -np.inf, dtype=np.float64)
    use_zero_tilt = np.ones(K_g, dtype=bool)

    A_hi_pt = np.zeros((K_g, d_g), dtype=np.float64)
    c0_err_hi = np.full(K_g, M_tot_hi, dtype=np.float64)
    A_lo_pt = np.zeros((K_g, d_g), dtype=np.float64)
    c0_err_lo = np.zeros(K_g, dtype=np.float64)

    a_shared_hi = np.zeros((K_g, M, d_g), dtype=np.float64)
    b_hi = np.zeros((K_g, M, K_loc, d_loc), dtype=np.float64)
    c_tilde_hi = np.zeros((K_g, M, K_loc), dtype=np.float64)
    M_tilde_tail = np.zeros((K_g, M), dtype=np.float64)
    lm_loc_all_hi = np.full((K_g, M, K_loc + 1), -np.inf, dtype=np.float64)

    a_shared_lo = np.zeros((K_g, M, d_g), dtype=np.float64)
    b_lo = np.zeros((K_g, M, K_loc, d_loc), dtype=np.float64)
    c_tilde_lo = np.zeros((K_g, M, K_loc), dtype=np.float64)

    if use_zero_tilt_hint is not None:
        active_indices = np.where(~use_zero_tilt_hint)[0]
    else:
        active_indices = np.arange(K_g, dtype=np.int64)

    for start in range(0, active_indices.shape[0], chunk_size):
        idx = active_indices[start : start + chunk_size]
        kc = idx.shape[0]
        lt = l_th[idx]
        ut = u_th[idx]

        fb = factor_bounder_cert(lt, ut, l_x, u_x)
        ah, bh, ch = fb["a_hi"], fb["b_hi"], fb["c_hi"]
        al, bl, cl = fb["a_lo"], fb["b_lo"], fb["c_lo"]
        th_mid = 0.5 * (lt + ut)

        lx_b = np.broadcast_to(l_x[None, ...], (kc, M, K_loc, d_loc))
        ux_b = np.broadcast_to(u_x[None, ...], (kc, M, K_loc, d_loc))

        # Shared slope selection in float64 (any slope vector is 100% sound)
        c_mid_hi = ch + np.einsum("kmjd,kd->kmj", ah, th_mid)
        lm_mid_hi = fast_tilted_gaussian_box_log_mass(lx_b, ux_b, bh, c_mid_hi, mu_loc_b, sigma_loc_b)
        w_hi = np.exp(lm_mid_hi - np.max(lm_mid_hi, axis=-1, keepdims=True))
        w_hi /= np.sum(w_hi, axis=-1, keepdims=True)
        ash = np.einsum("kmj,kmjd->kmd", w_hi, ah)

        c_mid_lo = cl + np.einsum("kmjd,kd->kmj", al, th_mid)
        lm_mid_lo = fast_tilted_gaussian_box_log_mass(lx_b, ux_b, bl, c_mid_lo, mu_loc_b, sigma_loc_b)
        w_lo = np.exp(lm_mid_lo - np.max(lm_mid_lo, axis=-1, keepdims=True))
        w_lo /= np.sum(w_lo, axis=-1, keepdims=True)
        asl = np.einsum("kmj,kmjd->kmd", w_lo, al)

        # --- UPPER (IEEE-754 outward-rounded) ---
        da_hi_lo, da_hi_hi = cert.ia_sub(ah, ah, ash[:, :, None, :], ash[:, :, None, :])
        _, prod_hi = cert.ia_mul(da_hi_lo, da_hi_hi, lt[:, None, None, :], ut[:, None, None, :])
        _, delta_hi = cert.ia_sum(prod_hi, prod_hi, axis=-1)
        _, cth = cert.ia_add(ch, ch, delta_hi, delta_hi)

        if same_local_prior:
            _, lm_loc_int_hi = cert.certified_tilted_gaussian_box_log_mass(
                lx_b, ux_b, bh, cth, mu_m[0], sigma_m[0]
            )
        else:
            lm_loc_int_hi = np.empty((kc, M, K_loc), dtype=np.float64)
            for m in range(M):
                _, lm_loc_int_hi[:, m, :] = cert.certified_tilted_gaussian_box_log_mass(
                    lx_b[:, m, :, :], ux_b[:, m, :, :], bh[:, m, :, :], cth[:, m, :], mu_m[m], sigma_m[m]
                )

        neg_a = -ash
        _, prod_tail = cert.ia_mul(neg_a, neg_a, lt[:, None, :], ut[:, None, :])
        _, delta_tail = cert.ia_sum(prod_tail, prod_tail, axis=-1)
        _, mtt = cert.ia_add(m_local[None, :], m_local[None, :], delta_tail, delta_tail)
        _, lm_loc_tail_hi = cert.ia_add(
            mtt, mtt, log_p_loc_tail_hi[None, :], log_p_loc_tail_hi[None, :]
        )

        lm_all_h = np.concatenate([lm_loc_int_hi, lm_loc_tail_hi[:, :, None]], axis=-1)
        _, log_Z_loc_hi = cert.ia_logsumexp(lm_all_h, lm_all_h, axis=-1)
        _, sum_log_Z_loc_hi = cert.ia_sum(log_Z_loc_hi, log_Z_loc_hi, axis=-1)

        A_hi_lo, A_hi_hi = cert.ia_sum(ash, ash, axis=1)
        Ah_pt = 0.5 * (A_hi_lo + A_hi_hi)
        dA_hi_lo, dA_hi_hi = cert.ia_sub(A_hi_lo, A_hi_hi, Ah_pt, Ah_pt)
        _, err_A_hi_p = cert.ia_mul(dA_hi_lo, dA_hi_hi, lt, ut)
        _, c0h = cert.ia_sum(err_A_hi_p, err_A_hi_p, axis=-1)

        _, log_Z_th_hi = cert.certified_tilted_gaussian_box_log_mass(
            lt, ut, Ah_pt, c0h, mu_g, sigma_g
        )
        _, lu_crown = cert.ia_add(log_Z_th_hi, log_Z_th_hi, sum_log_Z_loc_hi, sum_log_Z_loc_hi)

        # --- LOWER (IEEE-754 outward-rounded) ---
        da_lo_lo, da_lo_hi = cert.ia_sub(al, al, asl[:, :, None, :], asl[:, :, None, :])
        prod_lo, _ = cert.ia_mul(da_lo_lo, da_lo_hi, lt[:, None, None, :], ut[:, None, None, :])
        delta_lo, _ = cert.ia_sum(prod_lo, prod_lo, axis=-1)
        ctl, _ = cert.ia_add(cl, cl, delta_lo, delta_lo)

        if same_local_prior:
            lm_loc_int_lo, _ = cert.certified_tilted_gaussian_box_log_mass(
                lx_b, ux_b, bl, ctl, mu_m[0], sigma_m[0]
            )
        else:
            lm_loc_int_lo = np.empty((kc, M, K_loc), dtype=np.float64)
            for m in range(M):
                lm_loc_int_lo[:, m, :], _ = cert.certified_tilted_gaussian_box_log_mass(
                    lx_b[:, m, :, :], ux_b[:, m, :, :], bl[:, m, :, :], ctl[:, m, :], mu_m[m], sigma_m[m]
                )
        log_Z_loc_lo, _ = cert.ia_logsumexp(lm_loc_int_lo, lm_loc_int_lo, axis=-1)
        sum_log_Z_loc_lo, _ = cert.ia_sum(log_Z_loc_lo, log_Z_loc_lo, axis=-1)

        A_lo_lo, A_lo_hi = cert.ia_sum(asl, asl, axis=1)
        Al_pt = 0.5 * (A_lo_lo + A_lo_hi)
        dA_lo_lo, dA_lo_hi = cert.ia_sub(A_lo_lo, A_lo_hi, Al_pt, Al_pt)
        err_A_lo_p, _ = cert.ia_mul(dA_lo_lo, dA_lo_hi, lt, ut)
        c0l, _ = cert.ia_sum(err_A_lo_p, err_A_lo_p, axis=-1)

        log_Z_th_lo, _ = cert.certified_tilted_gaussian_box_log_mass(
            lt, ut, Al_pt, c0l, mu_g, sigma_g
        )
        ll_crown, _ = cert.ia_add(log_Z_th_lo, log_Z_th_lo, sum_log_Z_loc_lo, sum_log_Z_loc_lo)

        # Pick tighter of certified CROWN vs certified zero-tilt global ceiling
        better_crown = lu_crown < log_U_zero_hi[idx]
        log_U_box_hi[idx] = np.where(better_crown, lu_crown, log_U_zero_hi[idx])
        log_L_box_lo[idx] = ll_crown
        use_zero_tilt[idx] = ~better_crown

        A_hi_pt[idx] = np.where(better_crown[:, None], Ah_pt, 0.0)
        c0_err_hi[idx] = np.where(better_crown, c0h, M_tot_hi)
        A_lo_pt[idx] = Al_pt
        c0_err_lo[idx] = c0l

        a_shared_hi[idx] = ash
        b_hi[idx] = bh
        c_tilde_hi[idx] = cth
        M_tilde_tail[idx] = mtt
        lm_loc_all_hi[idx] = lm_all_h

        a_shared_lo[idx] = asl
        b_lo[idx] = bl
        c_tilde_lo[idx] = ctl

    return {
        "log_U_box_hi": log_U_box_hi,
        "log_L_box_lo": log_L_box_lo,
        "use_zero_tilt": use_zero_tilt,
        "M_tot_hi": M_tot_hi,
        "A_hi_pt": A_hi_pt,
        "c0_err_hi": c0_err_hi,
        "A_lo_pt": A_lo_pt,
        "c0_err_lo": c0_err_lo,
        "a_shared_hi": a_shared_hi,
        "b_hi": b_hi,
        "c_tilde_hi": c_tilde_hi,
        "M_tilde_tail": M_tilde_tail,
        "lm_loc_all_hi": lm_loc_all_hi,
        "log_p_loc_tail_lo": log_p_loc_tail_lo,
        "log_p_loc_tail_hi": log_p_loc_tail_hi,
        "a_shared_lo": a_shared_lo,
        "b_lo": b_lo,
        "c_tilde_lo": c_tilde_lo,
    }


# =============================================================================
# 5. Analytic Exact-Truth Oracle for Hierarchical Linear-Gaussian Model
# =============================================================================


def exact_log_z_hierarchical_gaussian(
    Z: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
    mu_g: np.ndarray,
    sigma_g: np.ndarray,
    mu_m: np.ndarray,
    sigma_m: np.ndarray,
    sigma_y: float = 1.0,
) -> float:
    """
    Exact marginal log-evidence log int p_0(theta) prod_m p_0(x_m) exp(-0.5/s_y^2 ||Z_m theta + W_m x_m - y_m||^2)
    computed analytically via block-Woodbury / marginal Gaussian covariance.
    """
    M, n_m, d_g = Z.shape
    N_tot = M * n_m
    # Marginal covariance of y = Z_flat theta + W_blk x + eps:
    # For each block m, C_m = sigma_y^2 I + W_m diag(sigma_m[m]^2) W_m^T
    # Mean: mu_y_m = Z_m mu_g + W_m mu_m[m]
    # Marginal over x_m first, then over theta via d_g x d_g Woodbury!
    prec_th = np.diag(1.0 / (sigma_g ** 2))
    rhs_th = np.zeros(d_g, dtype=np.float64)
    quad_const = 0.0
    logdet_x = 0.0

    for m in range(M):
        Zm = Z[m]
        Wm = W[m]
        ym = y[m]
        rm = ym - Zm @ mu_g - Wm @ mu_m[m]
        Cm = (sigma_y ** 2) * np.eye(n_m) + (Wm * (sigma_m[m] ** 2)) @ Wm.T
        Lm = np.linalg.cholesky(Cm)
        # log|Cm| - n_m * log(sigma_y^2)
        logdet_x += 2.0 * np.sum(np.log(np.diag(Lm))) - n_m * math.log(sigma_y ** 2)
        Cm_inv_Z = np.linalg.solve(Lm.T, np.linalg.solve(Lm, Zm))
        Cm_inv_r = np.linalg.solve(Lm.T, np.linalg.solve(Lm, rm))
        prec_th += Zm.T @ Cm_inv_Z
        rhs_th += Zm.T @ Cm_inv_r
        quad_const += float(rm @ Cm_inv_r)

    L_th = np.linalg.cholesky(prec_th)
    logdet_th = 2.0 * np.sum(np.log(np.diag(L_th))) + np.sum(np.log(sigma_g ** 2))
    sol = np.linalg.solve(L_th, rhs_th)
    quad_total = quad_const - float(sol @ sol)
    return float(-0.5 * (logdet_x + logdet_th + quad_total))


# =============================================================================
# 6. End-to-End Sparse Hub Build + IEEE-754 Certification + Exact Sampling
# =============================================================================


def sample_sparse_hub_rejection(
    ev: dict[str, np.ndarray],
    all_u_hi: np.ndarray,
    tail_g_lo: float,
    tail_g_hi: float,
    l_th: np.ndarray,
    u_th: np.ndarray,
    L0_g: np.ndarray,
    U0_g: np.ndarray,
    l_x: np.ndarray,
    u_x: np.ndarray,
    L_loc: np.ndarray,
    U_loc: np.ndarray,
    mu_g: np.ndarray,
    sigma_g: np.ndarray,
    mu_m: np.ndarray,
    sigma_m: np.ndarray,
    eval_exact_ll,
    n_proposals: int,
    rng: np.random.Generator,
    local_chunk_size: int = 256,
) -> dict[str, np.ndarray | int]:
    """
    Hierarchical rejection sampler with:
      1. Log-space Gumbel-max categorical draws for global and local components
         (no float64 2^-53 cumulative-sum distortion of tiny tail masses).
      2. Exact proposal-denominator alignment: subtracts the nonnegative
         proposal excess log R_prop = (log W_k - log Z_{th,k}^{act} - sum_m log S_{k,m})
         + sum_m (log w_{k,m,j_m} - log z_{k,m,j_m}^{act}) >= 0 in the log-acceptance
         ratio so any outward-rounding slack w_j / z_j cancels identically across cells.
      3. Per-block local prior (mu_m[m], sigma_m[m]) for all local interior and tail draws.
    """
    K_g, d_g = l_th.shape
    M, K_loc, d_loc = l_x.shape
    M_tot_hi = float(ev["M_tot_hi"])
    mu_m = np.asarray(mu_m, dtype=np.float64)
    sigma_m = np.asarray(sigma_m, dtype=np.float64)

    comp_g = gumbel_max_categorical(all_u_hi, rng, size=n_proposals)

    th_prop = np.empty((n_proposals, d_g), dtype=np.float64)
    x_prop = np.empty((n_proposals, M, d_loc), dtype=np.float64)
    j_ids_all = np.full((n_proposals, M), -1, dtype=np.int64)
    upper_vals = np.empty(n_proposals, dtype=np.float64)
    lower_vals = np.full(n_proposals, -np.inf, dtype=np.float64)
    log_prop_excess = np.zeros(n_proposals, dtype=np.float64)
    in_core_mask = np.zeros(n_proposals, dtype=bool)

    use_zt = ev["use_zero_tilt"]
    is_int = comp_g < K_g
    is_crown = is_int & (~use_zt[np.minimum(comp_g, K_g - 1)])
    is_zt_box = is_int & use_zt[np.minimum(comp_g, K_g - 1)]

    if np.any(is_crown):
        idx_c = np.where(is_crown)[0]
        g_ids = comp_g[idx_c]
        n_c = idx_c.shape[0]

        th_c = cos._sample_tilted_boxes_batch_np(
            l_th[g_ids], u_th[g_ids], ev["A_hi_pt"][g_ids], mu_g, sigma_g, rng
        )
        th_prop[idx_c] = th_c

        lm_loc = ev["lm_loc_all_hi"]
        log_S_loc = _fast_logsumexp(lm_loc, axis=-1)
        sum_log_S_loc = np.sum(log_S_loc, axis=-1)

        # Chunked log-space Gumbel-max categorical draws for local cells
        j_ids = np.empty((n_c, M), dtype=np.int64)
        for s0 in range(0, n_c, local_chunk_size):
            s1 = min(n_c, s0 + local_chunk_size)
            j_ids[s0:s1] = gumbel_max_categorical(lm_loc[g_ids[s0:s1]], rng)
        j_ids_all[idx_c] = j_ids

        loc_is_int = j_ids < K_loc
        x_c = np.empty((n_c, M, d_loc), dtype=np.float64)
        u_loc_val = np.empty((n_c, M), dtype=np.float64)
        l_loc_val = np.full((n_c, M), -np.inf, dtype=np.float64)
        log_z_loc_act = np.empty((n_c, M), dtype=np.float64)

        if np.any(loc_is_int):
            ni_idx, m_idx = np.where(loc_is_int)
            gi_idx = g_ids[ni_idx]
            ji_idx = j_ids[ni_idx, m_idx]
            lx_sel = l_x[m_idx, ji_idx]
            ux_sel = u_x[m_idx, ji_idx]
            b_sel = ev["b_hi"][gi_idx, m_idx, ji_idx]
            c_sel = ev["c_tilde_hi"][gi_idx, m_idx, ji_idx]
            mu_sel = mu_m[m_idx]
            sig_sel = sigma_m[m_idx]

            # Standardize per-block local boxes so arbitrary (mu_m[m], sigma_m[m]) are exact
            z_drawn = cos._sample_tilted_boxes_batch_np(
                (lx_sel - mu_sel) / sig_sel,
                (ux_sel - mu_sel) / sig_sel,
                b_sel * sig_sel,
                np.zeros(d_loc, dtype=np.float64),
                np.ones(d_loc, dtype=np.float64),
                rng,
            )
            x_drawn = np.clip(mu_sel + sig_sel * z_drawn, lx_sel, ux_sel)
            x_c[ni_idx, m_idx] = x_drawn
            u_loc_val[ni_idx, m_idx] = np.einsum("nk,nk->n", b_sel, x_drawn) + c_sel
            l_loc_val[ni_idx, m_idx] = (
                np.einsum("nk,nk->n", ev["b_lo"][gi_idx, m_idx, ji_idx], x_drawn)
                + ev["c_tilde_lo"][gi_idx, m_idx, ji_idx]
            )
            log_z_loc_act[ni_idx, m_idx] = fast_tilted_gaussian_box_log_mass(
                lx_sel, ux_sel, b_sel, c_sel, mu_sel, sig_sel
            )

        if np.any(~loc_is_int):
            nt_idx, mt_idx = np.where(~loc_is_int)
            gt_idx = g_ids[nt_idx]
            log_p_loc_tail_act = 0.5 * (ev["log_p_loc_tail_lo"] + ev["log_p_loc_tail_hi"])
            for k_t in range(nt_idx.shape[0]):
                mm = int(mt_idx[k_t])
                x_c[nt_idx[k_t], mm] = cos._sample_exact_tail_slabs_batch_np(
                    1, L_loc[mm], U_loc[mm], mu_m[mm], sigma_m[mm], rng
                )[0]
            u_loc_val[nt_idx, mt_idx] = ev["M_tilde_tail"][gt_idx, mt_idx]
            log_z_loc_act[nt_idx, mt_idx] = (
                ev["M_tilde_tail"][gt_idx, mt_idx] + log_p_loc_tail_act[mt_idx]
            )

        log_z_th_act = fast_tilted_gaussian_box_log_mass(
            l_th[g_ids], u_th[g_ids], ev["A_hi_pt"][g_ids], ev["c0_err_hi"][g_ids], mu_g, sigma_g
        )
        log_w_drawn = lm_loc[g_ids[:, None], np.arange(M)[None, :], j_ids]
        global_excess = all_u_hi[g_ids] - log_z_th_act - sum_log_S_loc[g_ids]
        local_excess = np.sum(log_w_drawn - log_z_loc_act, axis=1)
        log_prop_excess[idx_c] = np.maximum(0.0, global_excess + local_excess)

        x_prop[idx_c] = x_c
        upper_vals[idx_c] = (
            np.einsum("nd,nd->n", ev["A_hi_pt"][g_ids], th_c)
            + ev["c0_err_hi"][g_ids]
            + np.sum(u_loc_val, axis=1)
        )
        all_loc_int = np.all(loc_is_int, axis=1)
        in_core_mask[idx_c] = all_loc_int
        lower_vals[idx_c] = np.where(
            all_loc_int,
            np.einsum("nd,nd->n", ev["A_lo_pt"][g_ids], th_c)
            + ev["c0_err_lo"][g_ids]
            + np.sum(l_loc_val, axis=1),
            -np.inf,
        )

    if np.any(is_zt_box):
        idx_z = np.where(is_zt_box)[0]
        g_ids_z = comp_g[idx_z]
        zeros_z = np.zeros((idx_z.shape[0], d_g), dtype=np.float64)
        th_prop[idx_z] = cos._sample_tilted_boxes_batch_np(
            l_th[g_ids_z], u_th[g_ids_z], zeros_z, mu_g, sigma_g, rng
        )
        x_prop[idx_z] = rng.normal(
            mu_m[None, :, :], sigma_m[None, :, :], size=(idx_z.shape[0], M, d_loc)
        )
        upper_vals[idx_z] = M_tot_hi
        log_z_zt_act = fast_tilted_gaussian_box_log_mass(
            l_th[g_ids_z],
            u_th[g_ids_z],
            zeros_z,
            np.full(idx_z.shape[0], M_tot_hi, dtype=np.float64),
            mu_g,
            sigma_g,
        )
        log_prop_excess[idx_z] = np.maximum(0.0, all_u_hi[g_ids_z] - log_z_zt_act)

    if np.any(~is_int):
        idx_ext = np.where(~is_int)[0]
        th_prop[idx_ext] = cos._sample_exact_tail_slabs_batch_np(
            idx_ext.shape[0], L0_g, U0_g, mu_g, sigma_g, rng
        )
        x_prop[idx_ext] = rng.normal(
            mu_m[None, :, :], sigma_m[None, :, :], size=(idx_ext.shape[0], M, d_loc)
        )
        upper_vals[idx_ext] = M_tot_hi
        log_z_ext_act = 0.5 * (float(tail_g_lo) + float(tail_g_hi))
        log_prop_excess[idx_ext] = max(0.0, float(all_u_hi[K_g]) - log_z_ext_act)

    ll_vals = eval_exact_ll(th_prop, x_prop)
    diff_hi = ll_vals - upper_vals
    n_upper_viol = int(np.sum(diff_hi > 0.0))
    n_lower_viol = int(np.sum((ll_vals < lower_vals) & in_core_mask))

    log_accept_ratio = diff_hi - log_prop_excess
    log_u_rand = -rng.standard_exponential(n_proposals)
    accepted = log_u_rand <= np.minimum(0.0, log_accept_ratio)
    n_accepted = int(np.sum(accepted))
    return {
        "th_prop": th_prop,
        "x_prop": x_prop,
        "comp_g": comp_g,
        "j_ids": j_ids_all,
        "accepted": accepted,
        "n_accepted": n_accepted,
        "n_upper_viol": n_upper_viol,
        "n_lower_viol": n_lower_viol,
        "log_prop_excess": log_prop_excess,
    }


def build_and_certify_sparse_hub(
    label: str,
    model_type: str,
    M: int,
    d_g: int = 2,
    n_m: int = 4,
    K_g: int = 128,
    K_loc: int = 32,
    n_proposals: int = 4096,
    seed: int = 0,
    nu: float = 4.0,
    scale: float = 1.0,
    sigma_y: float = 1.0,
    verbose: bool = True,
) -> dict:
    """
    Build a Lossless Global-Hub + Local-Block Sparse CROWN-OS* partition, certify
    [log L, log U] with outward-rounded IEEE-754 binary64 interval arithmetic,
    and draw exact i.i.d. rejection samples.
    """
    rng = np.random.default_rng(seed)
    d_loc = 1
    d_total = d_g + M * d_loc

    mu_g = np.zeros(d_g, dtype=np.float64)
    sigma_g = np.full(d_g, 1.5, dtype=np.float64)
    mu_m = np.zeros((M, d_loc), dtype=np.float64)
    sigma_m = np.full((M, d_loc), 0.5, dtype=np.float64)

    Z = rng.normal(0.0, 1.0 / math.sqrt(d_g), size=(M, n_m, d_g))
    W = np.ones((M, n_m, d_loc), dtype=np.float64)
    theta_true = rng.normal(0.0, 0.7, size=(d_g,))
    x_true = rng.normal(0.0, 0.5, size=(M, d_loc))
    eta_true = np.einsum("mrd,d->mr", Z, theta_true) + np.einsum("mrk,mk->mr", W, x_true)
    m_local = np.zeros(M, dtype=np.float64)

    exact_log_z = float("nan")
    if model_type == "logistic":
        p_true = 1.0 / (1.0 + np.exp(-eta_true))
        y = rng.binomial(1, p_true).astype(np.float64)

        def fb_fast(l_th, u_th, l_x, u_x):
            return _logistic_crown_bounds_fast(l_th, u_th, l_x, u_x, Z, W, y)

        def fb_cert(l_th, u_th, l_x, u_x):
            return _logistic_crown_bounds_ieee754(l_th, u_th, l_x, u_x, Z, W, y)

        def eval_exact_ll(th_b, x_b):
            eta = np.einsum("nd,mrd->nmr", th_b, Z) + np.einsum("nmk,mrk->nmr", x_b, W)
            sp = np.where(eta > 0, eta + np.log1p(np.exp(-eta)), np.log1p(np.exp(eta)))
            return np.sum(y[None, :, :] * eta - sp, axis=(1, 2))

    elif model_type == "student_t":
        y = eta_true + rng.standard_t(df=nu, size=(M, n_m)) * scale
        out_mask = rng.random((M, n_m)) < 0.05
        y = np.where(out_mask, y + rng.choice([-6.0, 6.0], size=(M, n_m)), y)

        def fb_fast(l_th, u_th, l_x, u_x):
            return _student_t_crown_bounds_fast(
                l_th, u_th, l_x, u_x, Z, W, y, nu=nu, scale=scale
            )

        def fb_cert(l_th, u_th, l_x, u_x):
            return _student_t_crown_bounds_ieee754(
                l_th, u_th, l_x, u_x, Z, W, y, nu=nu, scale=scale
            )

        def eval_exact_ll(th_b, x_b):
            eta = np.einsum("nd,mrd->nmr", th_b, Z) + np.einsum("nmk,mrk->nmr", x_b, W)
            r2 = (eta - y[None, :, :]) ** 2
            return -0.5 * (nu + 1.0) * np.sum(
                np.log1p(r2 / (nu * scale * scale)), axis=(1, 2)
            )

    elif model_type == "gaussian":
        y = eta_true + rng.normal(0.0, sigma_y, size=(M, n_m))
        exact_log_z = exact_log_z_hierarchical_gaussian(
            Z, W, y, mu_g, sigma_g, mu_m, sigma_m, sigma_y=sigma_y
        )

        def fb_fast(l_th, u_th, l_x, u_x):
            return _gaussian_crown_bounds_fast(
                l_th, u_th, l_x, u_x, Z, W, y, sigma_y=sigma_y
            )

        def fb_cert(l_th, u_th, l_x, u_x):
            return _gaussian_crown_bounds_ieee754(
                l_th, u_th, l_x, u_x, Z, W, y, sigma_y=sigma_y
            )

        def eval_exact_ll(th_b, x_b):
            eta = np.einsum("nd,mrd->nmr", th_b, Z) + np.einsum("nmk,mrk->nmr", x_b, W)
            r2 = (eta - y[None, :, :]) ** 2
            return (-0.5 / (sigma_y * sigma_y)) * np.sum(r2, axis=(1, 2))
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # --- Phase 1: Fast Float64 Partition Build ---
    t0 = time.perf_counter()
    th_hat = np.zeros(d_g, dtype=np.float64)
    for _ in range(15):
        eta0 = np.einsum("mrd,d->mr", Z, th_hat)
        if model_type == "logistic":
            p0 = 1.0 / (1.0 + np.exp(-eta0))
            grad = -th_hat / (sigma_g ** 2) + np.einsum("mr,mrd->d", y - p0, Z)
            w_h = p0 * (1.0 - p0)
            H = np.diag(1.0 / (sigma_g ** 2)) + np.einsum("mr,mrd,mre->de", w_h, Z, Z)
        elif model_type == "student_t":
            r0 = eta0 - y
            denom = nu * scale * scale + r0 * r0
            grad = -th_hat / (sigma_g ** 2) - (nu + 1.0) * np.einsum("mr,mrd->d", r0 / denom, Z)
            w_h = (nu + 1.0) * np.maximum(
                0.05, (nu * scale * scale - r0 * r0) / (denom * denom)
            )
            H = np.diag(1.0 / (sigma_g ** 2)) + np.einsum("mr,mrd,mre->de", w_h, Z, Z)
        else:
            r0 = eta0 - y
            inv_s2 = 1.0 / (sigma_y * sigma_y)
            grad = -th_hat / (sigma_g ** 2) - inv_s2 * np.einsum("mr,mrd->d", r0, Z)
            H = np.diag(1.0 / (sigma_g ** 2)) + inv_s2 * np.einsum("mrd,mre->de", Z, Z)
        step = np.linalg.solve(H, grad)
        th_hat = th_hat + step
        if np.linalg.norm(step) < 1e-6:
            break
    th_sd = np.sqrt(np.diag(np.linalg.inv(H)))

    ll_mode = float(eval_exact_ll(th_hat[None, :], np.zeros((1, M, d_loc)))[0])
    R_g = max(
        10.0,
        math.sqrt(2.0 * (abs(ll_mode) + 40.0)) + float(np.max(np.abs(th_hat) / sigma_g)),
    )
    R_loc = 14.0

    L0_g = mu_g - R_g * sigma_g
    U0_g = mu_g + R_g * sigma_g
    l_x, u_x = make_local_1d_grid(mu_m, sigma_m, R_loc=R_loc, K_loc=K_loc)
    L_loc = mu_m - R_loc * sigma_m
    U_loc = mu_m + R_loc * sigma_m
    _, log_p_loc_tail_0 = cert.certified_tail_log_mass(L_loc[0], U_loc[0], mu_m[0], sigma_m[0], 0.0)
    log_p_loc_tail = np.full(M, log_p_loc_tail_0, dtype=np.float64)

    l_th, u_th = make_geometric_shells(L0_g, U0_g, th_hat, th_sd)

    logU_init, logL_init, zt_init = evaluate_global_boxes_fast(
        l_th, u_th, l_x, u_x, mu_g, sigma_g, mu_m, sigma_m, m_local, log_p_loc_tail, fb_fast
    )
    boxes_l = list(l_th)
    boxes_u = list(u_th)
    box_logU = list(logU_init)
    box_logL = list(logL_init)
    box_zt = list(zt_init)

    while len(boxes_l) < K_g:
        lu_arr = np.array(box_logU)
        ll_arr = np.array(box_logL)
        gap_log = lu_arr + np.log(
            np.maximum(1e-15, -np.expm1(np.minimum(0.0, ll_arr - lu_arr)))
        )
        idx = int(np.argmax(gap_log))

        bl = boxes_l.pop(idx)
        bu = boxes_u.pop(idx)
        box_logU.pop(idx)
        box_logL.pop(idx)
        box_zt.pop(idx)

        widths = (bu - bl) / np.maximum(th_sd, 1e-6)
        dim_s = int(np.argmax(widths))
        mid = 0.5 * (bl[dim_s] + bu[dim_s])
        c1_l, c1_u = bl.copy(), bu.copy()
        c2_l, c2_u = bl.copy(), bu.copy()
        c1_u[dim_s] = mid
        c2_l[dim_s] = mid

        lu_c, ll_c, zt_c = evaluate_global_boxes_fast(
            np.stack([c1_l, c2_l]),
            np.stack([c1_u, c2_u]),
            l_x,
            u_x,
            mu_g,
            sigma_g,
            mu_m,
            sigma_m,
            m_local,
            log_p_loc_tail,
            fb_fast,
        )
        boxes_l.extend([c1_l, c2_l])
        boxes_u.extend([c1_u, c2_u])
        box_logU.extend(list(lu_c))
        box_logL.extend(list(ll_c))
        box_zt.extend(list(zt_c))

    l_th = np.stack(boxes_l, axis=0)
    u_th = np.stack(boxes_u, axis=0)
    zt_hint = np.array(box_zt, dtype=bool)
    log_z_hi_fp64 = float(_fast_logsumexp(np.array(box_logU)))
    log_z_lo_fp64 = float(_fast_logsumexp(np.array(box_logL)))
    t_build = time.perf_counter() - t0

    # --- Phase 2: One-Shot Outward-Rounded IEEE-754 Certification ---
    t_c0 = time.perf_counter()
    ev = evaluate_global_boxes_ieee754(
        l_th,
        u_th,
        l_x,
        u_x,
        L_loc,
        U_loc,
        mu_g,
        sigma_g,
        mu_m,
        sigma_m,
        m_local,
        fb_cert,
        use_zero_tilt_hint=zt_hint,
        chunk_size=16,
    )
    M_tot_hi = ev["M_tot_hi"]
    tail_g_lo, tail_g_hi = cert.certified_tail_log_mass(L0_g, U0_g, mu_g, sigma_g, M_tot_hi)

    log_z_lo_cert_arr, _ = cert.ia_logsumexp(ev["log_L_box_lo"], ev["log_L_box_lo"], axis=0)
    all_u_hi = np.concatenate([ev["log_U_box_hi"], np.array([tail_g_hi], dtype=np.float64)])
    _, log_z_hi_cert_arr = cert.ia_logsumexp(all_u_hi, all_u_hi, axis=0)
    log_z_lo_cert = float(log_z_lo_cert_arr)
    log_z_hi_cert = float(log_z_hi_cert_arr)
    t_cert = time.perf_counter() - t_c0

    # --- Phase 3: Hierarchical Rejection Sampling (Gumbel-max + Exact Proposal Alignment) ---
    t_s0 = time.perf_counter()
    samp = sample_sparse_hub_rejection(
        ev=ev,
        all_u_hi=all_u_hi,
        tail_g_lo=tail_g_lo,
        tail_g_hi=tail_g_hi,
        l_th=l_th,
        u_th=u_th,
        L0_g=L0_g,
        U0_g=U0_g,
        l_x=l_x,
        u_x=u_x,
        L_loc=L_loc,
        U_loc=U_loc,
        mu_g=mu_g,
        sigma_g=sigma_g,
        mu_m=mu_m,
        sigma_m=sigma_m,
        eval_exact_ll=eval_exact_ll,
        n_proposals=n_proposals,
        rng=rng,
    )
    n_upper_viol = samp["n_upper_viol"]
    n_lower_viol = samp["n_lower_viol"]
    n_accepted = samp["n_accepted"]
    acc_rate = float(n_accepted / n_proposals)
    t_sample = time.perf_counter() - t_s0
    exact_draws_per_sec = float(n_accepted / max(t_sample, 1e-9))

    width_cert = float(log_z_hi_cert - log_z_lo_cert)
    width_fp64 = float(log_z_hi_fp64 - log_z_lo_fp64)
    delta_width = float(width_cert - width_fp64)
    n_zt = int(np.sum(ev["use_zero_tilt"]))

    res = {
        "label": label,
        "model_type": model_type,
        "M": M,
        "d_g": d_g,
        "d_loc": d_loc,
        "d_total": d_total,
        "n_m": n_m,
        "K_g": K_g,
        "K_loc": K_loc,
        "R_g": round(R_g, 2),
        "R_loc": R_loc,
        "n_proposals": n_proposals,
        "n_accepted": n_accepted,
        "accept_rate": acc_rate,
        "exact_draws_per_sec": exact_draws_per_sec,
        "log_z_lower_cert": log_z_lo_cert,
        "log_z_upper_cert": log_z_hi_cert,
        "width_cert": width_cert,
        "log_z_lower_fp64": log_z_lo_fp64,
        "log_z_upper_fp64": log_z_hi_fp64,
        "width_fp64": width_fp64,
        "delta_width": delta_width,
        "exact_log_z": exact_log_z,
        "t_build_s": t_build,
        "t_cert_s": t_cert,
        "t_sample_s": t_sample,
        "t_total_s": t_build + t_cert + t_sample,
        "n_upper_viol": n_upper_viol,
        "n_lower_viol": n_lower_viol,
        "n_zero_tilt_boxes": n_zt,
    }

    if verbose:
        print(
            f"{label:24s} | d={d_total:3d} (M={M:3d}) | Kg={K_g:3d} Kloc={K_loc:2d} | "
            f"acc={100*acc_rate:5.1f}% | [{log_z_lo_cert:9.3f}, {log_z_hi_cert:9.3f}] "
            f"w={width_cert:5.2f} | bld={t_build:5.2f}s cert={t_cert:5.2f}s smp={t_sample:4.2f}s | "
            f"viol={n_upper_viol}/{n_lower_viol}"
        )
    return res


def run_full_benchmark() -> list[dict]:
    """Run full d = 52 -> 502 sparse-hub benchmark and archive CSV + JSON."""
    configs = [
        # Hierarchical Logistic Regression (d = 52, 102, 202, 502)
        ("Hier. LogReg (M=50)", "logistic", 50, 128, 32, 4096),
        ("Hier. LogReg (M=100)", "logistic", 100, 128, 32, 4096),
        ("Hier. LogReg (M=200)", "logistic", 200, 192, 40, 4096),
        ("Hier. LogReg (M=500)", "logistic", 500, 256, 48, 4096),
        # Hierarchical Student-t Regression (nu=4, 5% outliers; d = 52, 102, 202, 502)
        ("Hier. Student-t (M=50)", "student_t", 50, 128, 32, 4096),
        ("Hier. Student-t (M=100)", "student_t", 100, 160, 32, 4096),
        ("Hier. Student-t (M=200)", "student_t", 200, 192, 40, 4096),
        ("Hier. Student-t (M=500)", "student_t", 500, 256, 48, 4096),
    ]

    print("=== Lossless Global-Hub + Local-Block Sparse CROWN-OS* (d = 52 to 502) ===")
    rows: list[dict] = []
    for label, mtype, M, Kg, Kloc, n_prop in configs:
        row = build_and_certify_sparse_hub(
            label=label,
            model_type=mtype,
            M=M,
            d_g=2,
            n_m=4,
            K_g=Kg,
            K_loc=Kloc,
            n_proposals=n_prop,
            seed=0,
            verbose=True,
        )
        rows.append(row)

    results_dir = PAPER_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "sparse_hub_results.csv"
    fieldnames = [k for k in rows[0].keys() if k != "exact_log_z"]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    json_path = results_dir / "sparse_hub_results.json"
    with json_path.open("w") as f:
        json.dump(
            {
                "description": (
                    "Lossless Global-Hub + Local-Block Sparse CROWN-OS* with "
                    "Outward-Rounded IEEE-754 Binary64 Certification (d = 52 to 502)"
                ),
                "rows": [
                    {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}
                    for r in rows
                ],
            },
            f,
            indent=2,
        )

    print(f"\nArchived {len(rows)} rows to {csv_path} and {json_path}")
    return rows


if __name__ == "__main__":
    run_full_benchmark()
