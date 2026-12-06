"""
True Outward-Rounding IEEE-754 Certification for CROWN-OS*.

Produces machine-certified IEEE-754 binary64 log-evidence enclosures [log_z_lower, log_z_upper]
with ZERO heuristic SOUND_EPS, using:
  1. Pure IEEE-754 outward-rounded interval arithmetic via np.nextafter (+, -, *, /, sqrt)
     and Higham/Rump rigorous summation & dot-product error bounds (order-independent).
  2. Documented glibc libm / libmvec conservative ULP margins for exp (4 ULP), log (4 ULP),
     log1p (4 ULP), tanh (4 ULP). erfcx(z) uses NO external erfc kernel: positive Kummer
     series with rigorous geometric remainder on [0, 2) and exact alternating Laplace
     continued fractions on [2, inf); J(lam, w) uses exact alternating Taylor series (degree 16)
     when lam*w + 0.5*w^2 < 0.5.
  3. Double-double (error-free TwoProd + TwoSum) peak cancellation in tilted_gaussian_box_log_mass
     so extreme tilts/shifts (e.g., M = 2^34) cancel without catastrophic ULP inflation.
  4. Outward-rounded Forward IBP (with interval affine fusion) + Backward CROWN over the
     exact JAXPR of o_fn, propagating interval cotangents [lam_lo, lam_hi] and absorbing
     ULP slope uncertainty into the intercept at the input box [l_box, u_box].

All operations are vectorized over all K boxes simultaneously in NumPy (zero JIT overhead,
no FPU fesetround state mutation, no XLA algebraic reassociation).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import custom_derivatives

import crown_os_star as cos

# =============================================================================
# 1. IEEE-754 Binary64 Constants & Outward ULP Primitives
# =============================================================================

_U_MACH = 2.0 ** (-53)  # IEEE-754 binary64 unit roundoff
_ETA_MIN = float(np.nextafter(0.0, 1.0))  # 2^-1074, smallest positive subnormal

# Conservative ULP margins strictly exceeding glibc x86_64 libm & SIMD libmvec worst-case bounds:
#   glibc x86_64 libm: exp/log/log1p <= 1 ULP, tanh <= 2 ULP; libmvec SIMD <= 4 ULP.
#   erfc is NOT called (erfcx uses Kummer series + exact Laplace continued fractions).
_ULP_EXP = 4
_ULP_LOG = 4
_ULP_LOG1P = 4
_ULP_TANH = 4


def down(x: np.ndarray | float, k: int = 1) -> np.ndarray:
    """Round array strictly downward by k IEEE-754 ULPs."""
    out = np.asarray(x, dtype=np.float64)
    for _ in range(k):
        out = np.nextafter(out, -np.inf)
    return out


def up(x: np.ndarray | float, k: int = 1) -> np.ndarray:
    """Round array strictly upward by k IEEE-754 ULPs."""
    out = np.asarray(x, dtype=np.float64)
    for _ in range(k):
        out = np.nextafter(out, np.inf)
    return out


def _higham_gamma_up(n: int) -> float:
    """Rigorous upper bound on (n * u) / (1 - 2 * n * u) for Higham summation/dot bounds."""
    if n <= 0:
        return 0.0
    num = float(up(float(n) * _U_MACH, 1))
    den = float(down(1.0 - float(up(2.0 * float(n) * _U_MACH, 1)), 1))
    if den <= 0.0:
        raise OverflowError(f"Reduction length n={n} too large for Higham bound.")
    return float(up(num / den, 1))


# Precomputed certified constants (enclosing exact mathematical constants)
_INV_SQRT2_LO = float(down(1.0 / math.sqrt(2.0), 2))
_INV_SQRT2_HI = float(up(1.0 / math.sqrt(2.0), 2))
_INV_SQRT_PI_LO = float(down(1.0 / math.sqrt(math.pi), 2))
_INV_SQRT_PI_HI = float(up(1.0 / math.sqrt(math.pi), 2))
_HALF_LOG_2PI_LO = float(down(0.5 * math.log(2.0 * math.pi), 2))
_HALF_LOG_2PI_HI = float(up(0.5 * math.log(2.0 * math.pi), 2))
_HALF_LOG_HALF_PI_LO = float(down(0.5 * math.log(0.5 * math.pi), 2))
_HALF_LOG_HALF_PI_HI = float(up(0.5 * math.log(0.5 * math.pi), 2))


# =============================================================================
# 2. Vectorized Outward-Rounded Interval Arithmetic (NumPy float64)
# =============================================================================


def ia_add(
    l1: np.ndarray, u1: np.ndarray, l2: np.ndarray, u2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return down(l1 + l2, 1), up(u1 + u2, 1)


def ia_sub(
    l1: np.ndarray, u1: np.ndarray, l2: np.ndarray, u2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return down(l1 - u2, 1), up(u1 - l2, 1)


def ia_neg(l1: np.ndarray, u1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return -u1, -l1


def ia_mul(
    l1: np.ndarray, u1: np.ndarray, l2: np.ndarray, u2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p1 = l1 * l2
    p2 = l1 * u2
    p3 = u1 * l2
    p4 = u1 * u2
    lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
    return down(lo, 1), up(hi, 1)


def ia_mul_const(
    l1: np.ndarray, u1: np.ndarray, c: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    c_arr = np.asarray(c, dtype=np.float64)
    p1 = l1 * c_arr
    p2 = u1 * c_arr
    return down(np.minimum(p1, p2), 1), up(np.maximum(p1, p2), 1)


def ia_div(
    l1: np.ndarray, u1: np.ndarray, l2: np.ndarray, u2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    valid = (l2 > 0.0) | (u2 < 0.0)
    sl2 = np.where(valid, l2, 1.0)
    su2 = np.where(valid, u2, 1.0)
    q1 = l1 / sl2
    q2 = l1 / su2
    q3 = u1 / sl2
    q4 = u1 / su2
    lo = down(np.minimum(np.minimum(q1, q2), np.minimum(q3, q4)), 1)
    hi = up(np.maximum(np.maximum(q1, q2), np.maximum(q3, q4)), 1)
    return np.where(valid, lo, np.nan), np.where(valid, hi, np.nan)


def ia_sq(l1: np.ndarray, u1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    crosses = (l1 < 0.0) & (u1 > 0.0)
    l2 = l1 * l1
    u2 = u1 * u1
    lo = np.where(crosses, 0.0, np.maximum(0.0, down(np.minimum(l2, u2), 1)))
    hi = up(np.maximum(l2, u2), 1)
    return lo, hi


def ia_sqrt(l1: np.ndarray, u1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = l1 >= 0.0
    sl = np.where(valid, l1, 1.0)
    su = np.where(valid, u1, 1.0)
    lo = np.maximum(0.0, down(np.sqrt(sl), 1))
    hi = up(np.sqrt(su), 1)
    return np.where(valid, lo, np.nan), np.where(valid, hi, np.nan)


def ia_exp(l1: np.ndarray, u1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.maximum(0.0, down(np.exp(l1), _ULP_EXP))
    hi = up(np.exp(u1), _ULP_EXP)
    return lo, hi


def ia_log(l1: np.ndarray, u1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = l1 > 0.0
    sl = np.where(valid, l1, 1.0)
    su = np.where(valid, u1, 1.0)
    lo = down(np.log(sl), _ULP_LOG)
    hi = up(np.log(su), _ULP_LOG)
    return np.where(valid, lo, np.nan), np.where(valid, hi, np.nan)


def ia_log1p(l1: np.ndarray, u1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = l1 > -1.0
    sl = np.where(valid, l1, 0.0)
    su = np.where(valid, u1, 0.0)
    lo = down(np.log1p(sl), _ULP_LOG1P)
    hi = up(np.log1p(su), _ULP_LOG1P)
    return np.where(valid, lo, np.nan), np.where(valid, hi, np.nan)


_LIBM_TANH_UFUNC = np.frompyfunc(math.tanh, 1, 1)


def _libm_tanh(x: np.ndarray) -> np.ndarray:
    """Invoke scalar C libm tanh directly (bypassing NumPy SIMD DOUBLE_tanh_X86_V3)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        return np.asarray(math.tanh(float(arr)), dtype=np.float64)
    return _LIBM_TANH_UFUNC(arr).astype(np.float64)


def ia_tanh(l1: np.ndarray, u1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.maximum(-1.0, down(_libm_tanh(l1), _ULP_TANH))
    hi = np.minimum(1.0, up(_libm_tanh(u1), _ULP_TANH))
    return lo, hi


def ia_logaddexp_pt(
    a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Certified enclosure of log(exp(a) + exp(b)) for point arrays a, b."""
    m = np.maximum(a, b)
    both_neginf = np.isneginf(a) & np.isneginf(b)
    sa = np.where(both_neginf, 0.0, a)
    sb = np.where(both_neginf, 0.0, b)
    d_raw = np.abs(sa - sb)
    d_lo = np.maximum(0.0, down(d_raw, 1))
    d_hi = up(d_raw, 1)
    # exp(-d) is decreasing in d
    e_lo, e_hi = ia_exp(-d_hi, -d_lo)
    lp_lo, lp_hi = ia_log1p(e_lo, e_hi)
    res_lo, res_hi = ia_add(m, m, lp_lo, lp_hi)
    return np.where(both_neginf, -np.inf, res_lo), np.where(both_neginf, -np.inf, res_hi)


def ia_logaddexp(
    l1: np.ndarray, u1: np.ndarray, l2: np.ndarray, u2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Monotonicity of logaddexp: lower at (l1, l2), upper at (u1, u2)."""
    lo, _ = ia_logaddexp_pt(l1, l2)
    _, hi = ia_logaddexp_pt(u1, u2)
    return lo, hi


def ia_sum(
    l: np.ndarray,
    u: np.ndarray,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Order-independent Higham outward-rounded summation."""
    l_arr = np.asarray(l, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    if axis is None:
        n = int(l_arr.size)
    elif isinstance(axis, int):
        n = int(l_arr.shape[axis])
    else:
        n = int(math.prod(l_arr.shape[ax] for ax in axis))

    s_l = np.sum(l_arr, axis=axis, keepdims=keepdims)
    s_u = np.sum(u_arr, axis=axis, keepdims=keepdims)
    if n <= 1:
        return np.asarray(s_l, dtype=np.float64), np.asarray(s_u, dtype=np.float64)

    cn = _higham_gamma_up(n - 1)
    abs_l = np.sum(np.abs(l_arr), axis=axis, keepdims=keepdims)
    abs_u = np.sum(np.abs(u_arr), axis=axis, keepdims=keepdims)
    err_l = up(cn * abs_l, 1)
    err_u = up(cn * abs_u, 1)
    return down(s_l - err_l, 1), up(s_u + err_u, 1)


def ia_sum_upper(
    u: np.ndarray,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> np.ndarray:
    """Upper endpoint of Higham outward-rounded summation."""
    _, hi = ia_sum(u, u, axis=axis, keepdims=keepdims)
    return hi


def ia_logsumexp(
    l: np.ndarray, u: np.ndarray, axis: int = -1
) -> tuple[np.ndarray, np.ndarray]:
    """Certified outward-rounded logsumexp along axis."""
    l_arr = np.asarray(l, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    # Lower bound from l_arr
    m_l = np.max(l_arr, axis=axis, keepdims=True)
    m_l_safe = np.where(np.isfinite(m_l), m_l, 0.0)
    dl_lo, _ = ia_sub(l_arr, l_arr, m_l_safe, m_l_safe)
    el_lo, _ = ia_exp(dl_lo, dl_lo)
    sum_l_lo, _ = ia_sum(el_lo, el_lo, axis=axis, keepdims=False)
    log_sl_lo, _ = ia_log(sum_l_lo, sum_l_lo)
    m_l_sq = np.squeeze(m_l, axis=axis)
    res_lo = np.where(
        np.isfinite(m_l_sq),
        down(m_l_sq + log_sl_lo, 1),
        m_l_sq,
    )

    # Upper bound from u_arr
    m_u = np.max(u_arr, axis=axis, keepdims=True)
    m_u_safe = np.where(np.isfinite(m_u), m_u, 0.0)
    _, du_hi = ia_sub(u_arr, u_arr, m_u_safe, m_u_safe)
    _, eu_hi = ia_exp(du_hi, du_hi)
    _, sum_u_hi = ia_sum(eu_hi, eu_hi, axis=axis, keepdims=False)
    _, log_su_hi = ia_log(sum_u_hi, sum_u_hi)
    m_u_sq = np.squeeze(m_u, axis=axis)
    res_hi = np.where(
        np.isfinite(m_u_sq),
        up(m_u_sq + log_su_hi, 1),
        m_u_sq,
    )
    return res_lo, res_hi


def _np_dot_general_batched(
    a: np.ndarray,
    b: np.ndarray,
    dimension_numbers: Any,
    a_batched: bool,
    b_batched: bool,
) -> np.ndarray:
    """
    Execute JAX dot_general semantics in NumPy with optional leading batch axis (K, ...).
    """
    (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
    if lhs_b or rhs_b:
        raise NotImplementedError("Batched dot_general dimension_numbers not yet implemented.")
    off_a = 1 if a_batched else 0
    off_b = 1 if b_batched else 0
    a_c = tuple(ax + off_a for ax in lhs_c)
    b_c = tuple(ax + off_b for ax in rhs_c)
    if not a_batched and not b_batched:
        return np.tensordot(a, b, axes=(a_c, b_c))
    if a_batched and not b_batched:
        return np.tensordot(a, b, axes=(a_c, b_c))
    if not a_batched and b_batched:
        res = np.tensordot(a, b, axes=(a_c, b_c))
        # Move K (which is at axis len(a.shape) - len(lhs_c)) to axis 0
        k_axis = a.ndim - len(lhs_c)
        return np.moveaxis(res, k_axis, 0)
    # Both batched along axis 0: use einsum
    # Build einsum subscripts
    letters = "bcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    idx = 0
    a_subs = ["a"] + [""] * (a.ndim - 1)
    b_subs = ["a"] + [""] * (b.ndim - 1)
    out_subs = ["a"]
    c_letters = []
    for _ in lhs_c:
        c_letters.append(letters[idx])
        idx += 1
    for i, ax in enumerate(lhs_c):
        a_subs[ax + 1] = c_letters[i]
    for i, ax in enumerate(rhs_c):
        b_subs[ax + 1] = c_letters[i]
    for i in range(1, a.ndim):
        if a_subs[i] == "":
            a_subs[i] = letters[idx]
            out_subs.append(letters[idx])
            idx += 1
    for i in range(1, b.ndim):
        if b_subs[i] == "":
            b_subs[i] = letters[idx]
            out_subs.append(letters[idx])
            idx += 1
    spec = f"{''.join(a_subs)},{''.join(b_subs)}->{''.join(out_subs)}"
    return np.einsum(spec, a, b)


def ia_dot_general_batched(
    l1: np.ndarray,
    u1: np.ndarray,
    l2: np.ndarray,
    u2: np.ndarray,
    dimension_numbers: Any,
    a_batched: bool,
    b_batched: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rump (1999) + Higham outward-rounded interval dot_general at BLAS speed.
    """
    (lhs_c, _), _ = dimension_numbers
    off_a = 1 if a_batched else 0
    n = int(math.prod(l1.shape[ax + off_a] for ax in lhs_c)) if lhs_c else 1

    m1 = 0.5 * (l1 + u1)
    r1 = np.maximum(up(u1 - m1, 1), up(m1 - l1, 1))
    m2 = 0.5 * (l2 + u2)
    r2 = np.maximum(up(u2 - m2, 1), up(m2 - l2, 1))

    p_mid = _np_dot_general_batched(m1, m2, dimension_numbers, a_batched, b_batched)
    abs_m1 = np.abs(m1)
    abs_m2 = np.abs(m2)
    abs_p = _np_dot_general_batched(abs_m1, abs_m2, dimension_numbers, a_batched, b_batched)

    cn = _higham_gamma_up(n)
    scale_up = float(up(1.0 + cn, 1))
    subnorm_pad = float(up(float(n) * _ETA_MIN, 1))

    err_mid = up(up(cn * abs_p, 1) + subnorm_pad, 1)

    has_r1 = bool(np.any(r1 > 0.0))
    has_r2 = bool(np.any(r2 > 0.0))
    rad = err_mid
    if has_r1:
        t1 = _np_dot_general_batched(r1, abs_m2, dimension_numbers, a_batched, b_batched)
        t1_hi = up(up(scale_up * t1, 1) + subnorm_pad, 1)
        rad = up(rad + t1_hi, 1)
    if has_r2:
        t2 = _np_dot_general_batched(abs_m1, r2, dimension_numbers, a_batched, b_batched)
        t2_hi = up(up(scale_up * t2, 1) + subnorm_pad, 1)
        rad = up(rad + t2_hi, 1)
    if has_r1 and has_r2:
        t3 = _np_dot_general_batched(r1, r2, dimension_numbers, a_batched, b_batched)
        t3_hi = up(up(scale_up * t3, 1) + subnorm_pad, 1)
        rad = up(rad + t3_hi, 1)

    return down(p_mid - rad, 1), up(p_mid + rad, 1)


# =============================================================================
# 3. Double-Double Error-Free Transformations (Cancellation-Free Peak Sum)
# =============================================================================

_VELTKAMP_SPLIT = float(2**27 + 1)


def _two_sum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Knuth TwoSum: exact a + b = s + e in IEEE-754 RNE."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _two_prod(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dekker-Veltkamp TwoProd: exact a * b = p + e (no overflow when |a|,|b| < 1e146)."""
    p = a * b
    ca = _VELTKAMP_SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _VELTKAMP_SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _dd_add(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Double-double addition (ah + al) + (bh + bl) -> (sh, sl, err_bound)
    with rigorous upper bound err_bound >= |(ah+al+bh+bl) - (sh+sl)|.
    """
    s1, e1 = _two_sum(ah, bh)
    s2, e2 = _two_sum(al, bl)
    t1, e3 = _two_sum(s1, s2)
    t2 = e1 + e2 + e3
    sh, sl = _two_sum(t1, t2)
    # Conservative 106-bit truncation error bound: 4 * u^2 * (|ah| + |bh|) + 8 * u * (|e1| + |e2| + |e3|)
    mag = up(np.abs(ah) + np.abs(bh), 1)
    emag = up(up(np.abs(e1) + np.abs(e2), 1) + np.abs(e3), 1)
    err = up(
        up(4.0 * (_U_MACH * _U_MACH) * mag, 1) + up(8.0 * _U_MACH * emag, 1) + _ETA_MIN,
        1,
    )
    return sh, sl, err


def _dd_div(
    ah: np.ndarray, al: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Double-double divided by float64 b -> (qh, ql, err_bound)."""
    qh = ah / b
    ph, pl = _two_prod(qh, b)
    # Remainder r = (ah - ph) + (al - pl)
    dh, dl = _two_sum(ah, -ph)
    rem = (dh + (dl + al - pl))
    ql = rem / b
    rh, rl = _two_sum(qh, ql)
    err = up(8.0 * (_U_MACH * _U_MACH) * np.abs(rh) + _ETA_MIN, 1)
    return rh, rl, err


def _dd_sq(
    ah: np.ndarray, al: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Double-double square (ah + al)^2 -> (ph, pl, err_bound)."""
    p1, e1 = _two_prod(ah, ah)
    p2 = 2.0 * ah * al
    p3 = al * al
    t1, e2 = _two_sum(p1, e1 + p2 + p3)
    err = up(
        16.0 * (_U_MACH * _U_MACH) * np.abs(t1)
        + 4.0 * _U_MACH * (np.abs(e1) + np.abs(p2) + np.abs(p3))
        + _ETA_MIN,
        1,
    )
    return t1, e2, err


def certified_peak_at_star(
    x_star: np.ndarray,
    a_tilt: np.ndarray,
    c_tilt: np.ndarray,
    mu0: np.ndarray,
    sigma0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Cancellation-free certified enclosure of:
        peak = c_tilt + sum_{j=1}^d (a_tilt_j * x_star_j - 0.5 * ((x_star_j - mu0_j) / sigma0_j)^2)
    using double-double arithmetic so extreme tilts/shifts (e.g., M = 2^34) cancel accurately.
    Shapes: x_star, a_tilt: (..., d); c_tilt: (...); mu0, sigma0: (d,).
    """
    d = x_star.shape[-1]
    batch_shape = x_star.shape[:-1]
    acc_h = np.asarray(c_tilt, dtype=np.float64).copy()
    acc_l = np.zeros(batch_shape, dtype=np.float64)
    acc_err = np.zeros(batch_shape, dtype=np.float64)
    fb_lo = np.zeros(batch_shape, dtype=np.float64)
    fb_hi = np.zeros(batch_shape, dtype=np.float64)

    for j in range(d):
        xj = x_star[..., j]
        aj = a_tilt[..., j]
        m0 = mu0[j]
        s0 = sigma0[j]

        # Term 1: a_j * x_j (exact TwoProd when no Veltkamp overflow, else pure IA fallback)
        safe_vp = (np.abs(aj) < 1e140) & (np.abs(xj) < 1e140)
        p1h, p1l = _two_prod(np.where(safe_vp, aj, 0.0), np.where(safe_vp, xj, 0.0))
        acc_h, acc_l, e1 = _dd_add(acc_h, acc_l, p1h, p1l)
        acc_err = up(acc_err + e1, 1)
        if not np.all(safe_vp):
            p1_lo, p1_hi = ia_mul(aj, aj, xj, xj)
            fb_lo, fb_hi = ia_add(
                fb_lo, fb_hi, np.where(safe_vp, 0.0, p1_lo), np.where(safe_vp, 0.0, p1_hi)
            )

        # Term 2: -0.5 * ((x_j - mu0_j) / sigma0_j)^2
        dh, dl = _two_sum(xj, -m0)
        if float(s0) == 1.0:
            yh, yl, ey = dh, dl, np.zeros(batch_shape, dtype=np.float64)
        else:
            yh, yl, ey = _dd_div(dh, dl, s0)
        safe_y = np.isfinite(yh) & np.isfinite(yl) & np.isfinite(ey) & (np.abs(yh) < 1e140)
        q_h, q_l, eq = _dd_sq(np.where(safe_y, yh, 0.0), np.where(safe_y, yl, 0.0))
        # Multiply by -0.5 (exact exponent shift in IEEE-754)
        mh, ml = -0.5 * q_h, -0.5 * q_l
        # Propagate ey into square only for safe_y elements
        yh_safe = np.where(safe_y, np.abs(yh), 0.0)
        ey_safe = np.where(safe_y, ey, 0.0)
        e_y_prop = up(up(yh_safe * ey_safe, 1) + up(0.5 * ey_safe * ey_safe, 1), 1)
        acc_h, acc_l, e2 = _dd_add(acc_h, acc_l, mh, ml)
        acc_err = up(acc_err + up(up(e2 + 0.5 * eq, 1) + e_y_prop, 1), 1)
        if not np.all(safe_y):
            # Sound outward-rounded IA fallback for large |y| (never substitutes 0)
            y_sub_l, y_sub_u = ia_sub(xj, xj, m0, m0)
            if float(s0) == 1.0:
                y_fb_l, y_fb_u = y_sub_l, y_sub_u
            else:
                y_fb_l, y_fb_u = ia_div(y_sub_l, y_sub_u, s0, s0)
            y2_lo, y2_hi = ia_sq(y_fb_l, y_fb_u)
            m2_lo = -0.5 * y2_hi  # exact exponent shift; -inf if y2_hi = +inf
            m2_hi = -0.5 * y2_lo  # exact exponent shift; finite <= -0.5*DBL_MAX if y2_lo = DBL_MAX
            fb_lo, fb_hi = ia_add(
                fb_lo, fb_hi, np.where(safe_y, 0.0, m2_lo), np.where(safe_y, 0.0, m2_hi)
            )

    dd_lo = down(down(acc_h + acc_l, 1) - acc_err, 1)
    dd_hi = up(up(acc_h + acc_l, 1) + acc_err, 1)
    lo, hi = ia_add(dd_lo, dd_hi, fb_lo, fb_hi)
    return lo, hi


# =============================================================================
# 4. Certified erfcx, J(lam, w), Tilted Gaussian Box Mass & Tail Mass
# =============================================================================

# Precompute alternating Taylor coefficients for J(lam, w) / w when lam*w + 0.5*w^2 < 0.5:
# J(lam, w)/w = sum_{k=0}^inf ((-1)^k / k!) * I_k(a, b),  a = lam*w, b = 0.5*w^2
# I_k(a, b) = sum_{j=0}^k C(k, j) / (k + j + 1) * a^{k-j} * b^j
_TAYLOR_M = 16  # even upper bound degree 16, odd lower bound degree 15 => truncation < 7.3e-19
_TAYLOR_COEFF_LO: list[list[float]] = []
_TAYLOR_COEFF_HI: list[list[float]] = []
for _k in range(_TAYLOR_M + 1):
    _fact = math.factorial(_k)
    _row_lo = []
    _row_hi = []
    for _j in range(_k + 1):
        _num = math.comb(_k, _j)
        _den = _fact * (_k + _j + 1)
        _val = _num / _den
        _row_lo.append(float(down(_val, 1)))
        _row_hi.append(float(up(_val, 1)))
    _TAYLOR_COEFF_LO.append(_row_lo)
    _TAYLOR_COEFF_HI.append(_row_hi)


# Precompute certified enclosures of 1 / (2k+1)!! for Kummer erfcx series on [0, 2)
_KUMMER_K = 36
_KUMMER_INV_DF_LO: list[float] = []
_KUMMER_INV_DF_HI: list[float] = []
_df_int = 1
for _k in range(_KUMMER_K + 1):
    if _k > 0:
        _df_int *= (2 * _k + 1)
    _val = 1.0 / float(_df_int)
    _KUMMER_INV_DF_LO.append(float(down(_val, 2)))
    _KUMMER_INV_DF_HI.append(float(up(_val, 2)))
_TWO_OVER_SQRT_PI_LO = 2.0 * _INV_SQRT_PI_LO
_TWO_OVER_SQRT_PI_HI = 2.0 * _INV_SQRT_PI_HI


def _ia_erfcx_laplace_cf(zl: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact alternating Laplace continued fraction C_depth(z) in outward IA."""
    dl, du = zl.copy(), zl.copy()
    for k in range(depth - 1, 0, -1):
        c_k = 0.5 * float(k)  # exact in binary64
        c_arr = np.full_like(zl, c_k)
        ql, qu = ia_div(c_arr, c_arr, dl, du)
        dl, du = ia_add(zl, zl, ql, qu)
    return ia_div(
        np.full_like(zl, _INV_SQRT_PI_LO),
        np.full_like(zl, _INV_SQRT_PI_HI),
        dl,
        du,
    )


def ia_erfcx_pt(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Certified outward-rounded enclosure of erfcx(z) for non-negative point array z >= 0,
    with ZERO calls to external erfc kernels:
      - 0 <= z < 2:   positive Kummer series erfcx(z) = exp(z^2) - (2/sqrt(pi))*z*S(2z^2)
                      with rigorous geometric remainder bound (K=36)
      - 2 <= z < 4:   exact alternating Laplace continued fraction C_60 < erfcx(z) < C_61
      - 4 <= z < 26:  exact alternating Laplace continued fraction C_24 < erfcx(z) < C_25
      - z >= 26:      exact alternating Laplace continued fraction C_12 < erfcx(z) < C_13
    """
    z_arr = np.asarray(z, dtype=np.float64)
    out_lo = np.empty_like(z_arr, dtype=np.float64)
    out_hi = np.empty_like(z_arr, dtype=np.float64)

    m_small = z_arr < 2.0
    m_med1 = (z_arr >= 2.0) & (z_arr < 4.0)
    m_med2 = (z_arr >= 4.0) & (z_arr < 26.0)
    m_large = z_arr >= 26.0

    if np.any(m_small):
        zs = z_arr[m_small]
        z2_lo, z2_hi = ia_sq(zs, zs)
        ez_lo, ez_hi = ia_exp(z2_lo, z2_hi)
        t_lo, t_hi = 2.0 * z2_lo, 2.0 * z2_hi  # exact exponent shift
        s_lo = np.zeros_like(zs)
        s_hi = np.zeros_like(zs)
        tk_lo = np.ones_like(zs)
        tk_hi = np.ones_like(zs)
        for k in range(_KUMMER_K):
            term_lo, term_hi = ia_mul(
                tk_lo, tk_hi,
                np.full_like(zs, _KUMMER_INV_DF_LO[k]),
                np.full_like(zs, _KUMMER_INV_DF_HI[k]),
            )
            s_lo, s_hi = ia_add(s_lo, s_hi, term_lo, term_hi)
            tk_lo, tk_hi = ia_mul(tk_lo, tk_hi, t_lo, t_hi)
        # Rigorous geometric tail remainder: sum_{k=K}^inf t^k/(2k+1)!! <= t^K / ((2K+1)!! * (1 - t/(2K+3)))
        _, num_hi = ia_mul(
            tk_lo, tk_hi,
            np.full_like(zs, _KUMMER_INV_DF_LO[_KUMMER_K]),
            np.full_like(zs, _KUMMER_INV_DF_HI[_KUMMER_K]),
        )
        den_c = float(2 * _KUMMER_K + 3)
        _, ratio_hi = ia_div(t_lo, t_hi, np.full_like(zs, den_c), np.full_like(zs, den_c))
        one_s = np.ones_like(zs)
        omr_lo, omr_hi = ia_sub(one_s, one_s, ratio_hi, ratio_hi)
        _, rem_hi = ia_div(num_hi, num_hi, omr_lo, omr_hi)
        s_hi = up(s_hi + rem_hi, 1)

        cz_lo, cz_hi = ia_mul(
            zs, zs,
            np.full_like(zs, _TWO_OVER_SQRT_PI_LO),
            np.full_like(zs, _TWO_OVER_SQRT_PI_HI),
        )
        prod_lo, prod_hi = ia_mul(cz_lo, cz_hi, s_lo, s_hi)
        a_lo, a_hi = ia_sub(ez_lo, ez_hi, prod_lo, prod_hi)
        out_lo[m_small] = np.maximum(0.0, a_lo)
        out_hi[m_small] = a_hi

    for mask, depth in ((m_med1, 60), (m_med2, 24), (m_large, 12)):
        if np.any(mask):
            zl = z_arr[mask]
            b_lo, _ = _ia_erfcx_laplace_cf(zl, depth)
            _, b_hi = _ia_erfcx_laplace_cf(zl, depth + 1)
            out_lo[mask] = np.maximum(0.0, b_lo)
            out_hi[mask] = b_hi

    return out_lo, out_hi


def ia_erfcx(z_lo: np.ndarray, z_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Certified enclosure of erfcx([z_lo, z_hi]) for 0 <= z_lo <= z_hi (monotone decreasing)."""
    lo, _ = ia_erfcx_pt(z_hi)
    _, hi = ia_erfcx_pt(z_lo)
    return lo, hi


def _ia_log_j_pt(lam: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Certified enclosure of log J(lam, w) = log(int_0^w exp(-lam*t - 0.5*t^2) dt)
    for point arrays lam >= 0, w > 0 (including w = +inf).
    Uses masked dispatch so Taylor and erfcx branches only evaluate active elements.
    """
    lam = np.asarray(lam, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    out_lo = np.full(np.broadcast_shapes(lam.shape, w.shape), -np.inf, dtype=np.float64)
    out_hi = np.full(out_lo.shape, -np.inf, dtype=np.float64)
    lam = np.broadcast_to(lam, out_lo.shape)
    w = np.broadcast_to(w, out_lo.shape)

    is_pos_w = w > 0.0
    if not np.any(is_pos_w):
        return out_lo, out_hi

    is_inf_w = np.isposinf(w)
    w_fin = np.where(is_inf_w | (~is_pos_w), 1.0, w)

    # Certified decay interval = lam * w + 0.5 * w^2
    lw_lo, lw_hi = ia_mul(lam, lam, w_fin, w_fin)
    w2_lo, w2_hi = ia_sq(w_fin, w_fin)
    hw2_lo, hw2_hi = 0.5 * w2_lo, 0.5 * w2_hi
    dec_lo, dec_hi = ia_add(lw_lo, lw_hi, hw2_lo, hw2_hi)

    use_taylor = is_pos_w & (~is_inf_w) & (dec_hi < 0.5)
    use_erfcx = is_pos_w & (~use_taylor)

    # Branch 1: Exact alternating Taylor series (degree 15 lower, degree 16 upper)
    if np.any(use_taylor):
        a_lo = lw_lo[use_taylor]
        a_hi = lw_hi[use_taylor]
        b_lo = hw2_lo[use_taylor]
        b_hi = hw2_hi[use_taylor]
        wt = w_fin[use_taylor]

        a_pows_l = [np.ones_like(a_lo)]
        a_pows_u = [np.ones_like(a_hi)]
        b_pows_l = [np.ones_like(b_lo)]
        b_pows_u = [np.ones_like(b_hi)]
        for _ in range(_TAYLOR_M):
            al, au = ia_mul(a_pows_l[-1], a_pows_u[-1], a_lo, a_hi)
            bl, bu = ia_mul(b_pows_l[-1], b_pows_u[-1], b_lo, b_hi)
            a_pows_l.append(al)
            a_pows_u.append(au)
            b_pows_l.append(bl)
            b_pows_u.append(bu)

        sum_lo = np.ones_like(a_lo)
        sum_hi = np.ones_like(a_hi)
        for k in range(1, _TAYLOR_M + 1):
            tk_l = np.zeros_like(a_lo)
            tk_u = np.zeros_like(a_hi)
            for j in range(k + 1):
                pl, pu = ia_mul(a_pows_l[k - j], a_pows_u[k - j], b_pows_l[j], b_pows_u[j])
                cl = np.full_like(a_lo, _TAYLOR_COEFF_LO[k][j])
                cu = np.full_like(a_hi, _TAYLOR_COEFF_HI[k][j])
                tl, tu = ia_mul(cl, cu, pl, pu)
                tk_l, tk_u = ia_add(tk_l, tk_u, tl, tu)
            if k % 2 == 1:
                sum_lo, sum_hi = ia_sub(sum_lo, sum_hi, tk_l, tk_u)
            else:
                if k < _TAYLOR_M:
                    sum_lo, sum_hi = ia_add(sum_lo, sum_hi, tk_l, tk_u)
                else:
                    _, sum_hi = ia_add(sum_hi, sum_hi, tk_l, tk_u)

        log_w_lo, log_w_hi = ia_log(wt, wt)
        log_q_lo, log_q_hi = ia_log(sum_lo, sum_hi)
        t_lo, t_hi = ia_add(log_w_lo, log_w_hi, log_q_lo, log_q_hi)
        out_lo[use_taylor] = t_lo
        out_hi[use_taylor] = t_hi

    # Branch 2: erfcx difference
    if np.any(use_erfcx):
        lam_e = lam[use_erfcx]
        w_e = w_fin[use_erfcx]
        inf_e = is_inf_w[use_erfcx]
        dec_e_lo = dec_lo[use_erfcx]
        dec_e_hi = dec_hi[use_erfcx]

        z1_lo, z1_hi = ia_mul(
            lam_e, lam_e, np.full_like(lam_e, _INV_SQRT2_LO), np.full_like(lam_e, _INV_SQRT2_HI)
        )
        e1_lo, e1_hi = ia_erfcx(z1_lo, z1_hi)

        lw_sum_lo, lw_sum_hi = ia_add(lam_e, lam_e, w_e, w_e)
        z2_lo, z2_hi = ia_mul(
            lw_sum_lo,
            lw_sum_hi,
            np.full_like(lam_e, _INV_SQRT2_LO),
            np.full_like(lam_e, _INV_SQRT2_HI),
        )
        e2_erfcx_lo, e2_erfcx_hi = ia_erfcx(z2_lo, z2_hi)
        exp_neg_lo, exp_neg_hi = ia_exp(-dec_e_hi, -dec_e_lo)
        e2_lo, e2_hi = ia_mul(exp_neg_lo, exp_neg_hi, e2_erfcx_lo, e2_erfcx_hi)
        e2_lo = np.where(inf_e, 0.0, e2_lo)
        e2_hi = np.where(inf_e, 0.0, e2_hi)

        diff_lo, diff_hi = ia_sub(e1_lo, e1_hi, e2_lo, e2_hi)
        log_d_lo, log_d_hi = ia_log(diff_lo, diff_hi)
        out_lo[use_erfcx] = down(_HALF_LOG_HALF_PI_LO + log_d_lo, 1)
        out_hi[use_erfcx] = up(_HALF_LOG_HALF_PI_HI + log_d_hi, 1)

    return out_lo, out_hi


def ia_log_int_exp_quad(
    lam_lo: np.ndarray, lam_hi: np.ndarray, w_lo: np.ndarray, w_hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Certified enclosure of log J(lam, w) over lam in [lam_lo, lam_hi] >= 0, w in [w_lo, w_hi] >= 0.
    Uses monotonicity: decreasing in lam, increasing in w.
    """
    lo, _ = _ia_log_j_pt(lam_hi, w_lo)
    _, hi = _ia_log_j_pt(lam_lo, w_hi)
    return lo, hi


def certified_log_std_normal_interval_prob(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Certified enclosure of log(Phi(b) - Phi(a)) for a in [a_lo, a_hi], b in [b_lo, b_hi].
    Since Phi(b) - Phi(a) is decreasing in a and increasing in b:
      lower bound at (a_hi, b_lo), upper bound at (a_lo, b_hi).
    """
    def _pt(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        valid = b > a
        both_pos = a >= 0.0
        both_neg = b <= 0.0

        # Right side (a >= 0)
        a_r = np.where(both_pos, a, 0.0)
        w_r_lo, w_r_hi = ia_sub(
            np.where(both_pos, b, 1.0),
            np.where(both_pos, b, 1.0),
            a_r,
            a_r,
        )
        w_r_lo = np.where(np.isposinf(b) & both_pos, np.inf, np.maximum(0.0, w_r_lo))
        w_r_hi = np.where(np.isposinf(b) & both_pos, np.inf, w_r_hi)
        j_r_lo, j_r_hi = ia_log_int_exp_quad(a_r, a_r, w_r_lo, w_r_hi)
        a2_lo, a2_hi = ia_sq(a_r, a_r)
        p_r_lo, p_r_hi = ia_sub(j_r_lo, j_r_hi, 0.5 * a2_lo, 0.5 * a2_hi)
        p_r_lo = down(p_r_lo - _HALF_LOG_2PI_HI, 1)
        p_r_hi = up(p_r_hi - _HALF_LOG_2PI_LO, 1)

        # Left side (b <= 0)
        b_l = np.where(both_neg, -b, 0.0)
        w_l_lo, w_l_hi = ia_sub(
            np.where(both_neg, b, 1.0),
            np.where(both_neg, b, 1.0),
            np.where(both_neg, a, 0.0),
            np.where(both_neg, a, 0.0),
        )
        w_l_lo = np.where(np.isneginf(a) & both_neg, np.inf, np.maximum(0.0, w_l_lo))
        w_l_hi = np.where(np.isneginf(a) & both_neg, np.inf, w_l_hi)
        j_l_lo, j_l_hi = ia_log_int_exp_quad(b_l, b_l, w_l_lo, w_l_hi)
        b2_lo, b2_hi = ia_sq(b_l, b_l)
        p_l_lo, p_l_hi = ia_sub(j_l_lo, j_l_hi, 0.5 * b2_lo, 0.5 * b2_hi)
        p_l_lo = down(p_l_lo - _HALF_LOG_2PI_HI, 1)
        p_l_hi = up(p_l_hi - _HALF_LOG_2PI_LO, 1)

        # Straddling 0 (a < 0 < b)
        strad = (~both_pos) & (~both_neg)
        wm1 = np.where(strad, -a, 1.0)
        wm2 = np.where(strad, b, 1.0)
        z0 = np.zeros_like(wm1)
        j1_lo, j1_hi = _ia_log_j_pt(z0, wm1)
        j2_lo, j2_hi = _ia_log_j_pt(z0, wm2)
        lae_lo, lae_hi = ia_logaddexp(j1_lo, j1_hi, j2_lo, j2_hi)
        p_m_lo = down(lae_lo - _HALF_LOG_2PI_HI, 1)
        p_m_hi = up(lae_hi - _HALF_LOG_2PI_LO, 1)

        out_lo = np.where(both_pos, p_r_lo, np.where(both_neg, p_l_lo, p_m_lo))
        out_hi = np.where(both_pos, p_r_hi, np.where(both_neg, p_l_hi, p_m_hi))
        return np.where(valid, out_lo, -np.inf), np.where(valid, out_hi, -np.inf)

    lo, _ = _pt(a_hi, b_lo)
    _, hi = _pt(a_lo, b_hi)
    return lo, hi


def certified_tilted_gaussian_box_log_mass(
    l: np.ndarray,
    u: np.ndarray,
    a_tilt: np.ndarray,
    c_tilt: np.ndarray,
    mu0: np.ndarray,
    sigma0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Certified outward-rounded enclosure [log_m_lo, log_m_hi] of the exact real integral:
        log int_{[l, u]} exp(a_tilt^T x + c_tilt) N(x | mu0, diag(sigma0^2)) dx
    Shapes: l, u, a_tilt: (..., d); c_tilt: (...); mu0, sigma0: (d,).
    """
    l = np.asarray(l, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    a_tilt = np.asarray(a_tilt, dtype=np.float64)
    c_tilt = np.asarray(c_tilt, dtype=np.float64)
    mu0 = np.asarray(mu0, dtype=np.float64)
    sigma0 = np.asarray(sigma0, dtype=np.float64)

    # Intervals for yl, yu, w, g
    dl_lo, dl_hi = ia_sub(l, l, mu0, mu0)
    yl_lo, yl_hi = ia_div(dl_lo, dl_hi, sigma0, sigma0)
    du_lo, du_hi = ia_sub(u, u, mu0, mu0)
    yu_lo, yu_hi = ia_div(du_lo, du_hi, sigma0, sigma0)
    dw_lo, dw_hi = ia_sub(u, u, l, l)
    w_lo, w_hi = ia_div(dw_lo, dw_hi, sigma0, sigma0)
    w_lo = np.maximum(0.0, w_lo)
    g_lo, g_hi = ia_mul(sigma0, sigma0, a_tilt, a_tilt)

    # Certified regime classification
    left_of_box = g_hi <= yl_lo
    right_of_box = g_lo >= yu_hi
    in_box = (~left_of_box) & (~right_of_box)

    # Choose exact float64 anchor x_star in [l, u]
    x_mode_approx = np.clip(mu0 + (sigma0 * sigma0) * a_tilt, l, u)
    x_star = np.where(left_of_box, l, np.where(right_of_box, u, x_mode_approx))

    log_j_lo = np.empty_like(w_lo, dtype=np.float64)
    log_j_hi = np.empty_like(w_hi, dtype=np.float64)

    # Case 1: left_of_box (x_star == l, lam = yl - g >= 0)
    if np.any(left_of_box):
        lam_l_lo, lam_l_hi = ia_sub(
            yl_lo[left_of_box], yl_hi[left_of_box], g_lo[left_of_box], g_hi[left_of_box]
        )
        lam_l_lo = np.maximum(0.0, lam_l_lo)
        lam_l_hi = np.maximum(0.0, lam_l_hi)
        jl_lo, jl_hi = ia_log_int_exp_quad(
            lam_l_lo, lam_l_hi, w_lo[left_of_box], w_hi[left_of_box]
        )
        log_j_lo[left_of_box] = jl_lo
        log_j_hi[left_of_box] = jl_hi

    # Case 2: right_of_box (x_star == u, lam = g - yu >= 0)
    if np.any(right_of_box):
        lam_r_lo, lam_r_hi = ia_sub(
            g_lo[right_of_box], g_hi[right_of_box], yu_lo[right_of_box], yu_hi[right_of_box]
        )
        lam_r_lo = np.maximum(0.0, lam_r_lo)
        lam_r_hi = np.maximum(0.0, lam_r_hi)
        jr_lo, jr_hi = ia_log_int_exp_quad(
            lam_r_lo, lam_r_hi, w_lo[right_of_box], w_hi[right_of_box]
        )
        log_j_lo[right_of_box] = jr_lo
        log_j_hi[right_of_box] = jr_hi

    # Case 3: in_box (split at float64 x_star in [l, u])
    if np.any(in_box):
        xs_in = x_star[in_box]
        l_in = l[in_box]
        u_in = u[in_box]
        mu_b = np.broadcast_to(mu0, l.shape)[in_box]
        sig_b = np.broadcast_to(sigma0, l.shape)[in_box]
        dx_lo, dx_hi = ia_sub(xs_in, xs_in, mu_b, mu_b)
        ys_lo, ys_hi = ia_div(dx_lo, dx_hi, sig_b, sig_b)
        delta_lo, delta_hi = ia_sub(g_lo[in_box], g_hi[in_box], ys_lo, ys_hi)

        d1_lo, d1_hi = -delta_hi, -delta_lo
        dw1_lo, dw1_hi = ia_sub(xs_in, xs_in, l_in, l_in)
        w1_lo, w1_hi = ia_div(dw1_lo, dw1_hi, sig_b, sig_b)
        w1_lo = np.maximum(0.0, w1_lo)
        w1_hi = np.maximum(0.0, w1_hi)

        d2_lo, d2_hi = delta_lo, delta_hi
        dw2_lo, dw2_hi = ia_sub(u_in, u_in, xs_in, xs_in)
        w2_lo, w2_hi = ia_div(dw2_lo, dw2_hi, sig_b, sig_b)
        w2_lo = np.maximum(0.0, w2_lo)
        w2_hi = np.maximum(0.0, w2_hi)

        def _half_integral(
            d_lo: np.ndarray, d_hi: np.ndarray, hw_lo: np.ndarray, hw_hi: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            lam_for_lo = np.where(d_lo < 0.0, -d_lo, 0.0)
            h_lo, _ = _ia_log_j_pt(lam_for_lo, hw_lo)
            lam_for_hi = np.where(d_hi <= 0.0, -d_hi, 0.0)
            _, j_hi_base = _ia_log_j_pt(lam_for_hi, hw_hi)
            pos_boost = np.where(d_hi > 0.0, up(d_hi * hw_hi, 1), 0.0)
            h_hi = up(j_hi_base + pos_boost, 1)
            return h_lo, h_hi

        j1_lo, j1_hi = _half_integral(d1_lo, d1_hi, w1_lo, w1_hi)
        j2_lo, j2_hi = _half_integral(d2_lo, d2_hi, w2_lo, w2_hi)
        jm_lo, jm_hi = ia_logaddexp(j1_lo, j1_hi, j2_lo, j2_hi)
        log_j_lo[in_box] = jm_lo
        log_j_hi[in_box] = jm_hi

    # Subtract 0.5*log(2*pi) per coordinate and sum over coordinates
    term_lo = down(log_j_lo - _HALF_LOG_2PI_HI, 1)
    term_hi = up(log_j_hi - _HALF_LOG_2PI_LO, 1)
    sum_j_lo, sum_j_hi = ia_sum(term_lo, term_hi, axis=-1)

    # Cancellation-free peak_at_star via double-double
    peak_lo, peak_hi = certified_peak_at_star(x_star, a_tilt, c_tilt, mu0, sigma0)
    return ia_add(peak_lo, peak_hi, sum_j_lo, sum_j_hi)


def certified_tail_log_mass(
    L0: np.ndarray,
    U0: np.ndarray,
    mu0: np.ndarray,
    sigma0: np.ndarray,
    m_global: float,
) -> tuple[float, float]:
    """
    Certified outward-rounded enclosure of:
        m_global + log P_{N(mu0, diag(sigma0^2))}(X not in [L0, U0]).
    """
    L0 = np.asarray(L0, dtype=np.float64)
    U0 = np.asarray(U0, dtype=np.float64)
    mu0 = np.asarray(mu0, dtype=np.float64)
    sigma0 = np.asarray(sigma0, dtype=np.float64)
    d = L0.shape[0]

    da_lo, da_hi = ia_sub(L0, L0, mu0, mu0)
    a0_lo, a0_hi = ia_div(da_lo, da_hi, sigma0, sigma0)
    db_lo, db_hi = ia_sub(U0, U0, mu0, mu0)
    b0_lo, b0_hi = ia_div(db_lo, db_hi, sigma0, sigma0)

    log_in_lo, log_in_hi = certified_log_std_normal_interval_prob(a0_lo, a0_hi, b0_lo, b0_hi)

    neginf = np.full(d, -np.inf, dtype=np.float64)
    posinf = np.full(d, np.inf, dtype=np.float64)
    log_left_lo, log_left_hi = certified_log_std_normal_interval_prob(neginf, neginf, a0_lo, a0_hi)
    log_right_lo, log_right_hi = certified_log_std_normal_interval_prob(b0_lo, b0_hi, posinf, posinf)
    log_out_lo, log_out_hi = ia_logaddexp(log_left_lo, log_left_hi, log_right_lo, log_right_hi)

    # Prefix sums of log_in
    pref_lo = np.zeros(d, dtype=np.float64)
    pref_hi = np.zeros(d, dtype=np.float64)
    for j in range(1, d):
        pref_lo[j], pref_hi[j] = ia_sum(log_in_lo[:j], log_in_hi[:j])

    slab_lo, slab_hi = ia_add(pref_lo, pref_hi, log_out_lo, log_out_hi)
    lse_lo, lse_hi = ia_logsumexp(slab_lo, slab_hi, axis=0)
    mg = np.asarray(float(m_global), dtype=np.float64)
    tot_lo, tot_hi = ia_add(mg, mg, lse_lo, lse_hi)
    return float(tot_lo), float(tot_hi)


# =============================================================================
# 5. Certified Elementwise Linear Relaxations (Zero SOUND_EPS)
# =============================================================================


def _cert_relax_convex(
    ia_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    ia_dfn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    l: np.ndarray,
    u: np.ndarray,
    alpha: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Certified linear relaxation for convex f on [l, u]:
      lb_a * z + lb_b <= f(z) <= ub_a * z + ub_b  for all real z in [l, u].
    lb_a, ub_a are exact float64 slopes; lb_b (lower) and ub_b (upper) are outward-rounded.
    """
    m = 0.5 * (l + u)
    if alpha is None:
        d_star = np.clip(m, l, u)
    else:
        sig = 1.0 / (1.0 + np.exp(-np.clip(alpha, -500.0, 500.0)))
        d_star = np.clip(l + sig * (u - l), l, u)

    fl_lo, fl_hi = ia_fn(l, l)
    fu_lo, fu_hi = ia_fn(u, u)
    fd_lo, _ = ia_fn(d_star, d_star)

    # Upper bound (secant): for ANY float64 slope ub_a, f(z) - ub_a*z is convex => max at {l, u}!
    width = u - l
    dm_lo, dm_hi = ia_dfn(m, m)
    ub_a = np.where(width > 1e-12, (fu_hi - fl_lo) / np.maximum(width, 1e-12), 0.5 * (dm_lo + dm_hi))
    _, b_at_l_hi = ia_sub(fl_lo, fl_hi, *ia_mul_const(l, l, ub_a))
    _, b_at_u_hi = ia_sub(fu_lo, fu_hi, *ia_mul_const(u, u, ub_a))
    ub_b = np.maximum(b_at_l_hi, b_at_u_hi)

    # Lower bound (tangent at d_star):
    # f(z) - lb_a*z >= f(d*) - lb_a*d* + (f'(d*) - lb_a) * (z - d*)
    da_lo, da_hi = ia_dfn(d_star, d_star)
    lb_a = 0.5 * (da_lo + da_hi)
    # Derivative slope error interval: [da_lo - lb_a, da_hi - lb_a]
    ed_lo, ed_hi = ia_sub(da_lo, da_hi, lb_a, lb_a)
    dz_lo, dz_hi = ia_sub(l, u, d_star, d_star)
    rem_lo, _ = ia_mul(ed_lo, ed_hi, dz_lo, dz_hi)
    base_lo, _ = ia_sub(fd_lo, fd_lo, *ia_mul_const(d_star, d_star, lb_a))
    lb_b, _ = ia_add(base_lo, base_lo, rem_lo, rem_lo)
    return lb_a, lb_b, ub_a, ub_b


def _cert_relax_concave(
    ia_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    ia_dfn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    l: np.ndarray,
    u: np.ndarray,
    alpha: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Certified linear relaxation for concave f on [l, u]:
      lb_a * z + lb_b <= f(z) <= ub_a * z + ub_b  for all real z in [l, u].
    """
    m = 0.5 * (l + u)
    if alpha is None:
        d_star = np.clip(m, l, u)
    else:
        sig = 1.0 / (1.0 + np.exp(-np.clip(alpha, -500.0, 500.0)))
        d_star = np.clip(l + sig * (u - l), l, u)

    fl_lo, fl_hi = ia_fn(l, l)
    fu_lo, fu_hi = ia_fn(u, u)
    _, fd_hi = ia_fn(d_star, d_star)

    # Lower bound (secant): f(z) - lb_a*z is concave => min at {l, u}!
    width = u - l
    dm_lo, dm_hi = ia_dfn(m, m)
    lb_a = np.where(width > 1e-12, (fu_lo - fl_hi) / np.maximum(width, 1e-12), 0.5 * (dm_lo + dm_hi))
    b_at_l_lo, _ = ia_sub(fl_lo, fl_hi, *ia_mul_const(l, l, lb_a))
    b_at_u_lo, _ = ia_sub(fu_lo, fu_hi, *ia_mul_const(u, u, lb_a))
    lb_b = np.minimum(b_at_l_lo, b_at_u_lo)

    # Upper bound (tangent at d_star):
    # f(z) - ub_a*z <= f(d*) - ub_a*d* + (f'(d*) - ub_a) * (z - d*)
    da_lo, da_hi = ia_dfn(d_star, d_star)
    ub_a = 0.5 * (da_lo + da_hi)
    ed_lo, ed_hi = ia_sub(da_lo, da_hi, ub_a, ub_a)
    dz_lo, dz_hi = ia_sub(l, u, d_star, d_star)
    _, rem_hi = ia_mul(ed_lo, ed_hi, dz_lo, dz_hi)
    _, base_hi = ia_sub(fd_hi, fd_hi, *ia_mul_const(d_star, d_star, ub_a))
    _, ub_b = ia_add(base_hi, base_hi, rem_hi, rem_hi)
    return lb_a, lb_b, ub_a, ub_b


def _cert_relax_relu(
    l: np.ndarray, u: np.ndarray, alpha: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Certified ReLU relaxation: max(z, 0) is convex."""
    width = u - l
    ub_a = np.where(u <= 0.0, 0.0, np.where(l >= 0.0, 1.0, np.clip(u / np.maximum(width, 1e-12), 0.0, 1.0)))
    # Convex => max of (relu(z) - ub_a*z) on [l, u] is at {l, u}
    fl = np.maximum(l, 0.0)
    fu = np.maximum(u, 0.0)
    _, bl_hi = ia_sub(fl, fl, *ia_mul_const(l, l, ub_a))
    _, bu_hi = ia_sub(fu, fu, *ia_mul_const(u, u, ub_a))
    ub_b = np.maximum(np.maximum(bl_hi, bu_hi), 0.0)
    ub_b = np.where((u <= 0.0) | (l >= 0.0), 0.0, ub_b)

    if alpha is None:
        cross_slope = np.where(u > -l, 1.0, 0.0)
    else:
        cross_slope = np.clip(1.0 / (1.0 + np.exp(-np.clip(alpha, -500.0, 500.0))), 0.0, 1.0)
    lb_a = np.where(u <= 0.0, 0.0, np.where(l >= 0.0, 1.0, cross_slope))
    lb_b = np.zeros_like(l)
    return lb_a, lb_b, ub_a, ub_b


def _cert_relax_softplus(
    l: np.ndarray, u: np.ndarray, alpha: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Certified convex relaxation for softplus(z) = logaddexp(0, z), derivative = sigmoid(z)."""
    def ia_sp(zl: np.ndarray, zu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z0 = np.zeros_like(zl)
        return ia_logaddexp(z0, z0, zl, zu)

    def ia_sig(zl: np.ndarray, zu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # sigmoid(z) = 1/(1 + exp(-z)) for z >= 0, exp(z)/(1 + exp(z)) for z < 0
        def _pt(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            pos = z >= 0.0
            zp = np.where(pos, z, 0.0)
            zn = np.where(pos, 0.0, z)
            # z >= 0: 1 / (1 + exp(-z))
            em_lo, em_hi = ia_exp(-zp, -zp)
            d1_lo, d1_hi = ia_add(np.ones_like(zp), np.ones_like(zp), em_lo, em_hi)
            sp_lo, sp_hi = ia_div(np.ones_like(zp), np.ones_like(zp), d1_lo, d1_hi)
            # z < 0: exp(z) / (1 + exp(z))
            ep_lo, ep_hi = ia_exp(zn, zn)
            d2_lo, d2_hi = ia_add(np.ones_like(zn), np.ones_like(zn), ep_lo, ep_hi)
            sn_lo, sn_hi = ia_div(ep_lo, ep_hi, d2_lo, d2_hi)
            return np.where(pos, sp_lo, sn_lo), np.where(pos, sp_hi, sn_hi)

        lo, _ = _pt(zl)
        _, hi = _pt(zu)
        return np.maximum(0.0, lo), np.minimum(1.0, hi)

    return _cert_relax_convex(ia_sp, ia_sig, l, u, alpha=alpha)


def _cert_relax_tanh(
    l: np.ndarray, u: np.ndarray, alpha: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Certified S-shaped relaxation for tanh(z) on [l, u].
    Uses exact analytic critical-point enclosure z* = arctanh(sqrt(1 - a)) so soundness
    holds unconditionally for ANY float64 slopes (lb_a, ub_a) in [0, 1]!
    """
    def ia_dtanh(zl: np.ndarray, zu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tl, tu = ia_tanh(zl, zu)
        t2l, t2u = ia_sq(tl, tu)
        lo, hi = ia_sub(np.ones_like(zl), np.ones_like(zl), t2l, t2u)
        return np.maximum(0.0, lo), np.minimum(1.0, hi)

    # Purely concave (l >= 0) and purely convex (u <= 0)
    cc_la, cc_lb, cc_ua, cc_ub = _cert_relax_concave(
        ia_tanh, ia_dtanh, np.maximum(l, 0.0), np.maximum(u, 0.0), alpha=alpha
    )
    cv_la, cv_lb, cv_ua, cv_ub = _cert_relax_convex(
        ia_tanh, ia_dtanh, np.minimum(l, 0.0), np.minimum(u, 0.0), alpha=alpha
    )

    # Crossing case (l < 0 < u): compute heuristic slopes via 20-step bisection, then CERTIFY intercepts!
    fl_pt = np.tanh(l)
    fu_pt = np.tanh(u)
    width = u - l
    sec = np.where(width > 1e-12, (fu_pt - fl_pt) / np.maximum(width, 1e-12), 1.0 - np.tanh(0.5 * (l + u)) ** 2)

    a_u, b_u = np.zeros_like(u), np.maximum(u, 0.0)
    for _ in range(20):
        mid = 0.5 * (a_u + b_u)
        val = np.tanh(mid) - fl_pt - (1.0 - np.tanh(mid) ** 2) * (mid - l)
        a_u = np.where(val <= 0.0, mid, a_u)
        b_u = np.where(val <= 0.0, b_u, mid)
    t_u = 0.5 * (a_u + b_u)

    a_l, b_l = np.minimum(l, 0.0), np.zeros_like(l)
    for _ in range(20):
        mid = 0.5 * (a_l + b_l)
        val = fu_pt - np.tanh(mid) - (1.0 - np.tanh(mid) ** 2) * (u - mid)
        a_l = np.where(val > 0.0, mid, a_l)
        b_l = np.where(val > 0.0, b_l, mid)
    t_l = 0.5 * (a_l + b_l)

    dfu = 1.0 - fu_pt * fu_pt
    dfl = 1.0 - fl_pt * fl_pt
    cr_ua = np.clip(np.where(dfu >= sec, sec, 1.0 - np.tanh(t_u) ** 2), 0.0, 1.0)
    cr_la = np.clip(np.where(dfl >= sec, sec, 1.0 - np.tanh(t_l) ** 2), 0.0, 1.0)

    def _cert_crossing_intercept(slope: np.ndarray, upper: bool) -> np.ndarray:
        # Critical point of g(z) = tanh(z) - slope*z on z >= 0 (upper) or z <= 0 (lower):
        # tanh(z*) = s = sqrt(1 - slope) => z* = atanh(s) = log(1 + s) - 0.5 * log(slope)
        # Cancellation-free for all slope in (0, 1]; if slope <= 0, g'(z) > 0 everywhere so z* = +inf.
        one = np.ones_like(slope)
        has_pos_slope = slope > 0.0
        slope_pos = np.where(has_pos_slope, slope, 1.0)
        om_lo, om_hi = ia_sub(one, one, slope_pos, slope_pos)
        om_lo = np.maximum(0.0, om_lo)
        s_lo, s_hi = ia_sqrt(om_lo, om_hi)
        ops_lo, ops_hi = ia_add(one, one, s_lo, s_hi)
        l1_lo, l1_hi = ia_log(ops_lo, ops_hi)
        ls_lo, ls_hi = ia_log(slope_pos, slope_pos)
        # 0.5 * ls is exact exponent shift in IEEE-754
        zs_pos_lo, zs_pos_hi = ia_sub(l1_lo, l1_hi, 0.5 * ls_lo, 0.5 * ls_hi)
        zs_lo = np.where(has_pos_slope, np.maximum(0.0, zs_pos_lo), np.inf)
        zs_hi = np.where(has_pos_slope, np.maximum(0.0, zs_pos_hi), np.inf)

        fl_lo, fl_hi = ia_tanh(l, l)
        fu_lo, fu_hi = ia_tanh(u, u)
        if upper:
            # Max of tanh(z) - slope*z on [l, u] is at {l, u} or z* in [0, u]
            z_lo = np.clip(zs_lo, 0.0, np.maximum(u, 0.0))
            z_hi = np.clip(zs_hi, 0.0, np.maximum(u, 0.0))
            tz_lo, tz_hi = ia_tanh(z_lo, z_hi)
            _, g_z_hi = ia_sub(tz_lo, tz_hi, *ia_mul_const(z_lo, z_hi, slope))
            _, g_l_hi = ia_sub(fl_lo, fl_hi, *ia_mul_const(l, l, slope))
            _, g_u_hi = ia_sub(fu_lo, fu_hi, *ia_mul_const(u, u, slope))
            return np.maximum(np.maximum(g_l_hi, g_u_hi), g_z_hi)
        else:
            # Min of tanh(z) - slope*z on [l, u] is at {l, u} or -z* in [l, 0]
            z_lo = np.clip(-zs_hi, np.minimum(l, 0.0), 0.0)
            z_hi = np.clip(-zs_lo, np.minimum(l, 0.0), 0.0)
            tz_lo, tz_hi = ia_tanh(z_lo, z_hi)
            g_z_lo, _ = ia_sub(tz_lo, tz_hi, *ia_mul_const(z_lo, z_hi, slope))
            g_l_lo, _ = ia_sub(fl_lo, fl_hi, *ia_mul_const(l, l, slope))
            g_u_lo, _ = ia_sub(fu_lo, fu_hi, *ia_mul_const(u, u, slope))
            return np.minimum(np.minimum(g_l_lo, g_u_lo), g_z_lo)

    cr_ub = _cert_crossing_intercept(cr_ua, upper=True)
    cr_lb = _cert_crossing_intercept(cr_la, upper=False)

    is_cc = l >= 0.0
    is_cv = u <= 0.0
    lb_a = np.where(is_cc, cc_la, np.where(is_cv, cv_la, cr_la))
    lb_b = np.where(is_cc, cc_lb, np.where(is_cv, cv_lb, cr_lb))
    ub_a = np.where(is_cc, cc_ua, np.where(is_cv, cv_ua, cr_ua))
    ub_b = np.where(is_cc, cc_ub, np.where(is_cv, cv_ub, cr_ub))
    return lb_a, lb_b, ub_a, ub_b


# =============================================================================
# 6. Batched Outward-Rounded Forward IBP + Backward CROWN over JAXPR
# =============================================================================


def _reduce_cotangent_batched(
    dl: np.ndarray, du: np.ndarray, target_shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Sum broadcasted cotangent axes back to (K, *target_shape) using Higham ia_sum."""
    K = dl.shape[0]
    full_target = (K,) + target_shape
    if dl.shape == full_target:
        return dl, du
    # Batch axis is axis 0; compare trailing shapes
    ndiff = (dl.ndim - 1) - len(target_shape)
    if ndiff < 0:
        raise ValueError(f"Cannot reduce batched cotangent {dl.shape} to {full_target}.")
    axes: list[int] = list(range(1, 1 + ndiff))
    for i, tdim in enumerate(target_shape):
        if tdim == 1 and dl.shape[1 + ndiff + i] != 1:
            axes.append(1 + ndiff + i)
    if axes:
        dl, du = ia_sum(dl, du, axis=tuple(axes), keepdims=False)
    return dl.reshape(full_target), du.reshape(full_target)


def _apply_shape_prim_batched(
    prim: str, params: dict[str, Any], args: list[np.ndarray], batched: list[bool], K: int
) -> np.ndarray:
    """Apply shape-preserving JAX primitive in NumPy with optional leading batch axis K."""
    any_b = any(batched)
    if prim == "convert_element_type":
        return np.asarray(args[0], dtype=np.float64)
    if prim == "reshape":
        new_sizes = params["new_sizes"]
        dims = params.get("dimensions", None)
        x = args[0]
        if dims is not None:
            perm = (0,) + tuple(d + 1 for d in dims) if batched[0] else dims
            x = np.transpose(x, perm)
        target = ((K,) + tuple(new_sizes)) if batched[0] else tuple(new_sizes)
        return np.reshape(x, target)
    if prim == "squeeze":
        dims = params["dimensions"]
        ax = tuple(d + 1 for d in dims) if batched[0] else dims
        return np.squeeze(args[0], axis=ax)
    if prim == "transpose":
        perm = params["permutation"]
        full_perm = (0,) + tuple(d + 1 for d in perm) if batched[0] else perm
        return np.transpose(args[0], full_perm)
    if prim == "slice":
        starts = params["start_indices"]
        limits = params["limit_indices"]
        strides = params["strides"] or (1,) * len(starts)
        sl = tuple(slice(s, e, st) for s, e, st in zip(starts, limits, strides))
        if batched[0]:
            sl = (slice(None),) + sl
        return args[0][sl]
    if prim == "broadcast_in_dim":
        bshape = tuple(params["shape"])
        bdims = tuple(params["broadcast_dimensions"])
        x = args[0]
        if batched[0]:
            # Insert size-1 dims so x aligns with (K, *bshape)
            new_shape = [K] + [1] * len(bshape)
            for i, d_out in enumerate(bdims):
                new_shape[1 + d_out] = x.shape[1 + i]
            return np.broadcast_to(x.reshape(new_shape), (K,) + bshape)
        else:
            new_shape = [1] * len(bshape)
            for i, d_out in enumerate(bdims):
                new_shape[d_out] = x.shape[i]
            return np.broadcast_to(x.reshape(new_shape), bshape)
    if prim == "concatenate":
        dim = int(params["dimension"])
        if any_b:
            b_args = [
                a if b else np.broadcast_to(a[None, ...], (K,) + a.shape)
                for a, b in zip(args, batched)
            ]
            return np.concatenate(b_args, axis=dim + 1)
        return np.concatenate(args, axis=dim)
    raise NotImplementedError(f"Unsupported shape prim: {prim}")


def _vjp_shape_prim_batched(
    prim: str,
    params: dict[str, Any],
    lam_l: np.ndarray,
    lam_u: np.ndarray,
    in_shapes: list[tuple[int, ...]],
    var_indices: list[int],
    K: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Exact VJP for shape/linear primitives on batched interval cotangents (K, ...)."""
    if prim == "convert_element_type":
        return [(lam_l, lam_u)]
    if prim == "reshape":
        dims = params.get("dimensions", None)
        tshape = (K,) + in_shapes[0]
        if dims is not None:
            # Forward did transpose(dims) then reshape -> backward does reshape then inv_transpose
            trans_shape = (K,) + tuple(in_shapes[0][d] for d in dims)
            inv_perm = [0] * len(dims)
            for i, d in enumerate(dims):
                inv_perm[d] = i
            full_inv = (0,) + tuple(p + 1 for p in inv_perm)
            return [(
                np.transpose(lam_l.reshape(trans_shape), full_inv),
                np.transpose(lam_u.reshape(trans_shape), full_inv),
            )]
        return [(lam_l.reshape(tshape), lam_u.reshape(tshape))]
    if prim == "squeeze":
        return [(lam_l.reshape((K,) + in_shapes[0]), lam_u.reshape((K,) + in_shapes[0]))]
    if prim == "transpose":
        perm = params["permutation"]
        inv_perm = [0] * len(perm)
        for i, d in enumerate(perm):
            inv_perm[d] = i
        full_inv = (0,) + tuple(p + 1 for p in inv_perm)
        return [(np.transpose(lam_l, full_inv), np.transpose(lam_u, full_inv))]
    if prim == "slice":
        starts = params["start_indices"]
        limits = params["limit_indices"]
        strides = params["strides"] or (1,) * len(starts)
        sl = (slice(None),) + tuple(slice(s, e, st) for s, e, st in zip(starts, limits, strides))
        out_l = np.zeros((K,) + in_shapes[0], dtype=np.float64)
        out_u = np.zeros((K,) + in_shapes[0], dtype=np.float64)
        out_l[sl] = lam_l
        out_u[sl] = lam_u
        return [(out_l, out_u)]
    if prim == "broadcast_in_dim":
        bdims = tuple(params["broadcast_dimensions"])
        out_ndim = len(params["shape"])
        # Sum over axes not in bdims, plus axes in bdims where input dim == 1 and output dim > 1
        in_sh = in_shapes[0]
        sum_axes = []
        for ax in range(out_ndim):
            if ax not in bdims:
                sum_axes.append(ax + 1)
            else:
                in_i = bdims.index(ax)
                if in_sh[in_i] == 1 and lam_l.shape[ax + 1] != 1:
                    sum_axes.append(ax + 1)
        if sum_axes:
            rl, ru = ia_sum(lam_l, lam_u, axis=tuple(sum_axes), keepdims=False)
        else:
            rl, ru = lam_l, lam_u
        return [(rl.reshape((K,) + in_sh), ru.reshape((K,) + in_sh))]
    if prim == "concatenate":
        dim = int(params["dimension"])
        # Slice lam along dim + 1 according to each input's size along dim
        offsets = [0]
        for sh in in_shapes:
            offsets.append(offsets[-1] + sh[dim])
        out = []
        for idx in var_indices:
            sl = [slice(None)] * lam_l.ndim
            sl[dim + 1] = slice(offsets[idx], offsets[idx + 1])
            out.append((lam_l[tuple(sl)], lam_u[tuple(sl)]))
        return out
    raise NotImplementedError(f"Unsupported shape prim VJP: {prim}")


def _vjp_dot_general_batched(
    lam_l: np.ndarray,
    lam_u: np.ndarray,
    other_c: np.ndarray,
    dimension_numbers: Any,
    var_idx: int,
    var_shape: tuple[int, ...],
    other_batched: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Outward-rounded VJP of dot_general(A, B) with respect to operand var_idx (0 or 1),
    where the other operand `other_c` is a point float64 array (possibly batched).
    """
    (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
    if lhs_b or rhs_b:
        raise NotImplementedError("Batched dot_general VJP not supported.")
    # Standard dot_general:
    # A has free dims lhs_f and contract dims lhs_c; B has free dims rhs_f and contract dims rhs_c.
    # Output has shape (*lhs_f_shape, *rhs_f_shape).
    # VJP w.r.t. A: contract output's rhs_f axes with B's rhs_f axes, then transpose to A's axis order.
    # VJP w.r.t. B: contract output's lhs_f axes with A's lhs_f axes, then transpose to B's axis order.
    other_ndim = other_c.ndim - (1 if other_batched else 0)
    if var_idx == 0:
        a_ndim = len(var_shape)
        b_ndim = other_ndim
        lhs_f = [i for i in range(a_ndim) if i not in lhs_c]
        rhs_f = [i for i in range(b_ndim) if i not in rhs_c]
        out_c_axes = tuple(range(len(lhs_f), len(lhs_f) + len(rhs_f)))
        b_c_axes = tuple(rhs_f)
        # Contract lam (K, *lhs_f, *rhs_f) with B (..., *rhs_f, *rhs_c)
        # Surviving axes of B come out in physical ascending order (sorted(rhs_c)),
        # so map each surviving B axis b_ax to its paired lhs_c axis!
        res_l, res_u = ia_dot_general_batched(
            lam_l, lam_u, other_c, other_c, ((out_c_axes, b_c_axes), ((), ())), True, other_batched
        )
        rhs_c_to_lhs_c = {int(rc): int(lc) for lc, rc in zip(lhs_c, rhs_c)}
        b_surv = [i for i in range(b_ndim) if i not in rhs_f]
        cur_order = lhs_f + [rhs_c_to_lhs_c[b_ax] for b_ax in b_surv]
        inv_perm = [0] * a_ndim
        for pos, orig_ax in enumerate(cur_order):
            inv_perm[orig_ax] = pos
        full_perm = (0,) + tuple(p + 1 for p in inv_perm)
        return np.transpose(res_l, full_perm), np.transpose(res_u, full_perm)
    else:
        a_ndim = other_ndim
        b_ndim = len(var_shape)
        lhs_f = [i for i in range(a_ndim) if i not in lhs_c]
        rhs_f = [i for i in range(b_ndim) if i not in rhs_c]
        out_c_axes = tuple(range(len(lhs_f)))
        a_c_axes = tuple(lhs_f)
        # Contract A with lam -> surviving axes of A come out in physical ascending order (sorted(lhs_c))
        res_l, res_u = ia_dot_general_batched(
            other_c, other_c, lam_l, lam_u, ((a_c_axes, out_c_axes), ((), ())), other_batched, True
        )
        lhs_c_to_rhs_c = {int(lc): int(rc) for lc, rc in zip(lhs_c, rhs_c)}
        a_surv = [i for i in range(a_ndim) if i not in lhs_f]
        cur_order = [lhs_c_to_rhs_c[a_ax] for a_ax in a_surv] + rhs_f
        inv_perm = [0] * b_ndim
        for pos, orig_ax in enumerate(cur_order):
            inv_perm[orig_ax] = pos
        full_perm = (0,) + tuple(p + 1 for p in inv_perm)
        return np.transpose(res_l, full_perm), np.transpose(res_u, full_perm)


class CertifiedCrownVerifier:
    """
    Batched outward-rounded IEEE-754 Forward IBP + Backward CROWN verifier for a JAX target o_fn.
    """

    def __init__(self, o_fn: Callable[[jax.Array], jax.Array], dim: int) -> None:
        self.o_fn = o_fn
        self.dim = int(dim)
        closed = jax.make_jaxpr(o_fn)(jnp.zeros((dim,), dtype=jnp.float64))
        self.jaxpr = closed.jaxpr
        if len(self.jaxpr.invars) != 1 or len(self.jaxpr.outvars) != 1:
            raise ValueError("o_fn must map a single 1D array to a scalar.")
        self.eqns = list(self.jaxpr.eqns)
        self.constvar_set = set(self.jaxpr.constvars)
        self.const_map_jax = {
            cv: jnp.asarray(cval, dtype=jnp.float64)
            for cv, cval in zip(self.jaxpr.constvars, closed.consts)
        }
        cos._validate_jaxpr_eqns(self.eqns, self.constvar_set, self.const_map_jax, allow_variable_div=False)
        self.const_map_np = {
            cv: np.asarray(cval, dtype=np.float64)
            for cv, cval in zip(self.jaxpr.constvars, closed.consts)
        }

        # Pre-index alpha slices (matching crown_os_star.py ordering)
        self.alpha_slices: dict[int, tuple[int, int, tuple[int, ...]]] = {}
        offset = 0
        for idx_eqn, eqn in enumerate(self.eqns):
            prim = eqn.primitive.name
            params = eqn.params
            var_indices = [i for i, v in enumerate(eqn.invars) if not self._is_const(v)]
            is_lae, _ = cos._classify_logaddexp_eqn(eqn, self._is_const)
            out_shape = tuple(eqn.outvars[0].aval.shape)
            has_alpha = False
            if var_indices:
                if is_lae:
                    has_alpha = True
                elif prim == "max" and len(var_indices) == 1:
                    has_alpha = True
                elif prim in {"exp", "log", "log1p", "sqrt", "tanh"} or (
                    prim == "integer_pow" and params["y"] == 2
                ):
                    has_alpha = True
            if has_alpha:
                size = int(math.prod(out_shape)) if out_shape else 1
                self.alpha_slices[idx_eqn] = (offset, offset + size, out_shape)
                offset += size
        self.n_alpha = offset

    def _is_const(self, v: Any) -> bool:
        return cos._is_literal(v) or (v in self.constvar_set)

    def _const_val(self, v: Any) -> np.ndarray:
        if cos._is_literal(v):
            return np.asarray(v.val, dtype=np.float64)
        return self.const_map_np[v]

    def bound_boxes(
        self,
        ls: np.ndarray,
        us: np.ndarray,
        sign: float = 1.0,
        alpha_flat: np.ndarray | None = None,
        use_ibp_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute certified outward-rounded bounds for K boxes simultaneously:
            sign * o(x) <= a_crown[k]^T x + c_crown[k]   (exact in R for all x in [ls[k], us[k]])
            sign * o(x) <= c_ibp[k]                       (exact in R for all x in [ls[k], us[k]])
        Returns (a_crown (K, d), c_crown (K,), c_ibp (K,)).
        """
        ls = np.asarray(ls, dtype=np.float64)
        us = np.asarray(us, dtype=np.float64)
        K, d = ls.shape
        assert d == self.dim

        # ---------------------------------------------------------------------
        # 1. Forward Certified IBP + Certified Interval Affine Fusion
        # ---------------------------------------------------------------------
        env_l: dict[Any, np.ndarray] = {}
        env_u: dict[Any, np.ndarray] = {}
        env_batched: dict[Any, bool] = {}
        # Certified affine representation: v(x) in [A_l, A_u] x + [b_l, b_u]
        # A has shape (*v_shape, d) (unbatched across K since affine weights don't depend on box!)
        env_aff: dict[Any, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        for cv, arr in self.const_map_np.items():
            env_l[cv], env_u[cv] = arr, arr
            env_batched[cv] = False

        in_v = self.jaxpr.invars[0]
        env_l[in_v], env_u[in_v] = ls, us
        env_batched[in_v] = True
        eye_d = np.eye(d, dtype=np.float64)
        zero_d = np.zeros((d,), dtype=np.float64)
        env_aff[in_v] = (eye_d, eye_d, zero_d, zero_d)

        def get_lu_b(v: Any) -> tuple[np.ndarray, np.ndarray, bool]:
            if cos._is_literal(v):
                arr = np.asarray(v.val, dtype=np.float64)
                return arr, arr, False
            return env_l[v], env_u[v], env_batched[v]

        def ensure_batched(lo: np.ndarray, hi: np.ndarray, is_b: bool) -> tuple[np.ndarray, np.ndarray]:
            if is_b:
                return lo, hi
            return (
                np.broadcast_to(lo[None, ...], (K,) + lo.shape),
                np.broadcast_to(hi[None, ...], (K,) + hi.shape),
            )

        for eqn in self.eqns:
            prim = eqn.primitive.name
            params = eqn.params
            out_v = eqn.outvars[0]
            var_indices = [i for i, v in enumerate(eqn.invars) if not self._is_const(v)]

            # Try certified affine fusion for purely affine subgraphs
            fused = False
            if (not use_ibp_only) and var_indices and all(eqn.invars[i] in env_aff for i in var_indices):
                aff_res = self._try_affine_fusion(eqn, var_indices, env_aff)
                if aff_res is not None:
                    Al, Au, bl, bu = aff_res
                    env_aff[out_v] = (Al, Au, bl, bu)
                    # Evaluate [Al, Au] @ [ls, us] + [bl, bu] via certified dot_general
                    # Al: (*v_shape, d), ls: (K, d) -> contract last axis of Al with axis 1 of ls
                    a_c_ax = Al.ndim - 1
                    pl, pu = ia_dot_general_batched(
                        Al, Au, ls, us, (((a_c_ax,), (0,)), ((), ())), False, True
                    )
                    # pl has shape (K, *v_shape)
                    lo_f, hi_f = ia_add(pl, pu, bl[None, ...], bu[None, ...])
                    env_l[out_v], env_u[out_v] = lo_f, hi_f
                    env_batched[out_v] = True
                    fused = True

            if not fused:
                lo_f, hi_f, is_b = self._forward_ibp_eqn(eqn, get_lu_b, K)
                env_l[out_v], env_u[out_v] = lo_f, hi_f
                env_batched[out_v] = is_b

        out_v0 = self.jaxpr.outvars[0]
        out_l, out_u, out_b = get_lu_b(out_v0)
        out_l, out_u = ensure_batched(out_l, out_u, out_b)
        c_ibp = out_u.copy() if sign > 0.0 else (-out_l).copy()

        if use_ibp_only:
            return np.zeros((K, d), dtype=np.float64), c_ibp, c_ibp

        # ---------------------------------------------------------------------
        # 2. Backward Certified CROWN Pass:
        #    sign * o(x) <= sum_v <lam[v], v(x)> + c_acc_hi
        #    with lam[v] maintained as certified interval (lam_l[v], lam_u[v])!
        # ---------------------------------------------------------------------
        lam_l: dict[Any, np.ndarray] = {}
        lam_u: dict[Any, np.ndarray] = {}
        c_acc_hi = np.zeros((K,), dtype=np.float64)

        def add_lam(var: Any, dl: np.ndarray, du: np.ndarray) -> None:
            nonlocal c_acc_hi
            if self._is_const(var):
                cval = self._const_val(var)
                _, ph = ia_mul_const(dl, du, cval)
                if ph.ndim > 1:
                    s_hi = ia_sum_upper(ph, axis=tuple(range(1, ph.ndim)))
                else:
                    s_hi = ph
                c_acc_hi = up(c_acc_hi + s_hi, 1)
                return
            tshape = tuple(var.aval.shape)
            dl_r, du_r = _reduce_cotangent_batched(dl, du, tshape)
            if var not in lam_l:
                lam_l[var], lam_u[var] = dl_r, du_r
            else:
                lam_l[var], lam_u[var] = ia_add(lam_l[var], lam_u[var], dl_r, du_r)

        init_s = np.full((K,), float(sign), dtype=np.float64)
        add_lam(out_v0, init_s, init_s)

        def get_alpha_eqn(idx_eqn: int) -> np.ndarray | None:
            if alpha_flat is None or idx_eqn not in self.alpha_slices:
                return None
            lo_i, hi_i, sh = self.alpha_slices[idx_eqn]
            return alpha_flat[:, lo_i:hi_i].reshape((K,) + sh)

        for idx_eqn in range(len(self.eqns) - 1, -1, -1):
            eqn = self.eqns[idx_eqn]
            out_v = eqn.outvars[0]
            if out_v not in lam_l:
                continue
            ll = lam_l.pop(out_v)
            lu = lam_u.pop(out_v)
            prim = eqn.primitive.name
            params = eqn.params
            var_indices = [i for i, v in enumerate(eqn.invars) if not self._is_const(v)]

            # Constant-only eqn: fold via certified forward IBP enclosure
            if not var_indices:
                vl, vu, vb = get_lu_b(out_v)
                vl, vu = ensure_batched(vl, vu, vb)
                _, ph = ia_mul(ll, lu, vl, vu)
                s_hi = ia_sum_upper(ph, axis=tuple(range(1, ph.ndim))) if ph.ndim > 1 else ph
                c_acc_hi = up(c_acc_hi + s_hi, 1)
                continue

            # Case A: Linear/affine primitives
            if prim == "neg":
                add_lam(eqn.invars[0], -lu, -ll)
                continue
            if prim == "add":
                add_lam(eqn.invars[0], ll, lu)
                add_lam(eqn.invars[1], ll, lu)
                continue
            if prim == "sub":
                add_lam(eqn.invars[0], ll, lu)
                add_lam(eqn.invars[1], -lu, -ll)
                continue
            if prim == "reduce_sum":
                axes = params["axes"]
                in_sh = tuple(eqn.invars[0].aval.shape)
                # Expand reduced axes and broadcast to (K, *in_sh)
                exp_shape = [K] + list(in_sh)
                for ax in axes:
                    exp_shape[1 + ax] = 1
                bl = np.broadcast_to(ll.reshape(exp_shape), (K,) + in_sh)
                bu = np.broadcast_to(lu.reshape(exp_shape), (K,) + in_sh)
                add_lam(eqn.invars[0], bl, bu)
                continue
            if prim in {
                "broadcast_in_dim",
                "reshape",
                "squeeze",
                "transpose",
                "slice",
                "concatenate",
                "convert_element_type",
            }:
                in_shapes = [
                    tuple(v.aval.shape) if not self._is_const(v) else self._const_val(v).shape
                    for v in eqn.invars
                ]
                vjps = _vjp_shape_prim_batched(prim, params, ll, lu, in_shapes, var_indices, K)
                if prim == "concatenate":
                    # Also fold constant chunks into c_acc_hi!
                    dim_c = int(params["dimension"])
                    offsets = [0]
                    for sh in in_shapes:
                        offsets.append(offsets[-1] + sh[dim_c])
                    for idx_in, v_in in enumerate(eqn.invars):
                        if self._is_const(v_in):
                            sl = [slice(None)] * ll.ndim
                            sl[dim_c + 1] = slice(offsets[idx_in], offsets[idx_in + 1])
                            add_lam(v_in, ll[tuple(sl)], lu[tuple(sl)])
                for idx_in, (dl, du) in zip(var_indices, vjps):
                    add_lam(eqn.invars[idx_in], dl, du)
                continue
            if prim == "mul" and len(var_indices) == 1:
                v_i = var_indices[0]
                cval = self._const_val(eqn.invars[1 - v_i])
                dl, du = ia_mul_const(ll, lu, cval)
                add_lam(eqn.invars[v_i], dl, du)
                continue
            if prim == "div" and len(var_indices) == 1 and var_indices[0] == 0:
                cval = self._const_val(eqn.invars[1])
                dl, du = ia_div(ll, lu, cval, cval)
                add_lam(eqn.invars[0], dl, du)
                continue
            if prim == "dot_general" and len(var_indices) == 1:
                v_i = var_indices[0]
                cval = self._const_val(eqn.invars[1 - v_i])
                v_sh = tuple(eqn.invars[v_i].aval.shape)
                dl, du = _vjp_dot_general_batched(
                    ll, lu, cval, params["dimension_numbers"], v_i, v_sh, False
                )
                add_lam(eqn.invars[v_i], dl, du)
                continue

            # Case B1: Bilinear elementwise mul(v1, v2) -> certified midpoint McCormick
            if prim == "mul":
                v1, v2 = eqn.invars[0], eqn.invars[1]
                l1, u1, b1 = get_lu_b(v1)
                l2, u2, b2 = get_lu_b(v2)
                l1, u1 = ensure_batched(l1, u1, b1)
                l2, u2 = ensure_batched(l2, u2, b2)
                m1 = 0.5 * (l1 + u1)
                r1 = np.maximum(up(u1 - m1, 1), up(m1 - l1, 1))
                m2 = 0.5 * (l2 + u2)
                r2 = np.maximum(up(u2 - m2, 1), up(m2 - l2, 1))
                dl1, du1 = ia_mul(ll, lu, m2, m2)
                dl2, du2 = ia_mul(ll, lu, m1, m1)
                add_lam(v1, dl1, du1)
                add_lam(v2, dl2, du2)
                # c_acc += sup(-lam * (m1*m2) + |lam| * (r1*r2))
                m12_l, m12_u = ia_mul(m1, m1, m2, m2)
                _, t1_hi = ia_mul(-lu, -ll, m12_l, m12_u)
                lam_abs_hi = np.maximum(np.abs(ll), np.abs(lu))
                _, r12_hi = ia_mul(r1, r1, r2, r2)
                _, t2_hi = ia_mul(lam_abs_hi, lam_abs_hi, r12_hi, r12_hi)
                term_hi = up(t1_hi + t2_hi, 1)
                s_hi = ia_sum_upper(term_hi, axis=tuple(range(1, term_hi.ndim))) if term_hi.ndim > 1 else term_hi
                c_acc_hi = up(c_acc_hi + s_hi, 1)
                continue

            # Case B2: Bilinear dot_general(v1, v2)
            if prim == "dot_general":
                v1, v2 = eqn.invars[0], eqn.invars[1]
                l1, u1, b1 = get_lu_b(v1)
                l2, u2, b2 = get_lu_b(v2)
                l1, u1 = ensure_batched(l1, u1, b1)
                l2, u2 = ensure_batched(l2, u2, b2)
                m1 = 0.5 * (l1 + u1)
                r1 = np.maximum(up(u1 - m1, 1), up(m1 - l1, 1))
                m2 = 0.5 * (l2 + u2)
                r2 = np.maximum(up(u2 - m2, 1), up(m2 - l2, 1))
                dnums = params["dimension_numbers"]
                dl1, du1 = _vjp_dot_general_batched(ll, lu, m2, dnums, 0, tuple(v1.aval.shape), True)
                dl2, du2 = _vjp_dot_general_batched(ll, lu, m1, dnums, 1, tuple(v2.aval.shape), True)
                add_lam(v1, dl1, du1)
                add_lam(v2, dl2, du2)
                m12_l, m12_u = ia_dot_general_batched(m1, m1, m2, m2, dnums, True, True)
                _, r12_u = ia_dot_general_batched(r1, r1, r2, r2, dnums, True, True)
                _, t1_hi = ia_mul(-lu, -ll, m12_l, m12_u)
                lam_abs_hi = np.maximum(np.abs(ll), np.abs(lu))
                _, t2_hi = ia_mul(lam_abs_hi, lam_abs_hi, r12_u, r12_u)
                term_hi = up(t1_hi + t2_hi, 1)
                s_hi = ia_sum_upper(term_hi, axis=tuple(range(1, term_hi.ndim))) if term_hi.ndim > 1 else term_hi
                c_acc_hi = up(c_acc_hi + s_hi, 1)
                continue

            # Split interval cotangent into non-negative & non-positive parts (handles 0-straddling!)
            lp_l, lp_u = np.maximum(ll, 0.0), np.maximum(lu, 0.0)
            ln_l, ln_u = np.minimum(ll, 0.0), np.minimum(lu, 0.0)
            a_eqn = get_alpha_eqn(idx_eqn)

            def _apply_unary_relax(
                v_in: Any,
                lb_a: np.ndarray,
                lb_b: np.ndarray,
                ub_a: np.ndarray,
                ub_b: np.ndarray,
            ) -> None:
                nonlocal c_acc_hi
                p_al, p_au = ia_mul_const(lp_l, lp_u, ub_a)
                n_al, n_au = ia_mul_const(ln_l, ln_u, lb_a)
                dl, du = ia_add(p_al, p_au, n_al, n_au)
                add_lam(v_in, dl, du)
                _, p_bh = ia_mul_const(lp_l, lp_u, ub_b)
                _, n_bh = ia_mul_const(ln_l, ln_u, lb_b)
                bh = up(p_bh + n_bh, 1)
                s_hi = ia_sum_upper(bh, axis=tuple(range(1, bh.ndim))) if bh.ndim > 1 else bh
                c_acc_hi = up(c_acc_hi + s_hi, 1)

            # Case C0: exact jnp.logaddexp(a, b)
            is_lae, sp_idx = cos._classify_logaddexp_eqn(eqn, self._is_const)
            if is_lae:
                if sp_idx >= 0:
                    v_in = eqn.invars[sp_idx]
                    c_shift = self._const_val(eqn.invars[1 - sp_idx])
                    li, ui, bi = get_lu_b(v_in)
                    li, ui = ensure_batched(li, ui, bi)
                    ls_i, us_i = ia_sub(li, ui, c_shift, c_shift)
                    lb_a, lb_bs, ub_a, ub_bs = _cert_relax_softplus(ls_i, us_i, alpha=a_eqn)
                    # c_shift + lb_bs - lb_a * c_shift
                    lb_b, _ = ia_sub(*ia_add(c_shift, c_shift, lb_bs, lb_bs), *ia_mul_const(c_shift, c_shift, lb_a))
                    _, ub_b = ia_sub(*ia_add(c_shift, c_shift, ub_bs, ub_bs), *ia_mul_const(c_shift, c_shift, ub_a))
                    _apply_unary_relax(v_in, lb_a, lb_b, ub_a, ub_b)
                else:
                    v_u, v_v = eqn.invars[0], eqn.invars[1]
                    lu_i, uu_i, bu_i = get_lu_b(v_u)
                    lv_i, uv_i, bv_i = get_lu_b(v_v)
                    lu_i, uu_i = ensure_batched(lu_i, uu_i, bu_i)
                    lv_i, uv_i = ensure_batched(lv_i, uv_i, bv_i)
                    l_d, u_d = ia_sub(lv_i, uv_i, lu_i, uu_i)
                    lb_a, lb_b, ub_a, ub_b = _cert_relax_softplus(l_d, u_d, alpha=a_eqn)
                    # v_u gets (1 - a), v_v gets a
                    om_ua_l, om_ua_u = ia_sub(np.ones_like(ub_a), np.ones_like(ub_a), ub_a, ub_a)
                    om_la_l, om_la_u = ia_sub(np.ones_like(lb_a), np.ones_like(lb_a), lb_a, lb_a)
                    pu_l, pu_u = ia_mul(lp_l, lp_u, om_ua_l, om_ua_u)
                    nu_l, nu_u = ia_mul(ln_l, ln_u, om_la_l, om_la_u)
                    add_lam(v_u, *ia_add(pu_l, pu_u, nu_l, nu_u))
                    pv_l, pv_u = ia_mul_const(lp_l, lp_u, ub_a)
                    nv_l, nv_u = ia_mul_const(ln_l, ln_u, lb_a)
                    add_lam(v_v, *ia_add(pv_l, pv_u, nv_l, nv_u))
                    _, p_bh = ia_mul_const(lp_l, lp_u, ub_b)
                    _, n_bh = ia_mul_const(ln_l, ln_u, lb_b)
                    bh = up(p_bh + n_bh, 1)
                    s_hi = ia_sum_upper(bh, axis=tuple(range(1, bh.ndim))) if bh.ndim > 1 else bh
                    c_acc_hi = up(c_acc_hi + s_hi, 1)
                continue

            # Case C1: max(var, const) -> shifted ReLU
            if prim == "max" and len(var_indices) == 1:
                v_idx = var_indices[0]
                v_in = eqn.invars[v_idx]
                c_val = self._const_val(eqn.invars[1 - v_idx])
                li, ui, bi = get_lu_b(v_in)
                li, ui = ensure_batched(li, ui, bi)
                ls_i, us_i = ia_sub(li, ui, c_val, c_val)
                lb_a, lb_bs, ub_a, ub_bs = _cert_relax_relu(ls_i, us_i, alpha=a_eqn)
                lb_b, _ = ia_sub(*ia_add(c_val, c_val, lb_bs, lb_bs), *ia_mul_const(c_val, c_val, lb_a))
                _, ub_b = ia_sub(*ia_add(c_val, c_val, ub_bs, ub_bs), *ia_mul_const(c_val, c_val, ub_a))
                _apply_unary_relax(v_in, lb_a, lb_b, ub_a, ub_b)
                continue

            # Case C2: Unary nonlinear primitives
            v_in = eqn.invars[0]
            li, ui, bi = get_lu_b(v_in)
            li, ui = ensure_batched(li, ui, bi)
            if prim == "exp":
                lb_a, lb_b, ub_a, ub_b = _cert_relax_convex(ia_exp, ia_exp, li, ui, alpha=a_eqn)
            elif prim == "integer_pow" and params["y"] == 2:
                lb_a, lb_b, ub_a, ub_b = _cert_relax_convex(
                    ia_sq, lambda zl, zu: (2.0 * zl, 2.0 * zu), li, ui, alpha=a_eqn
                )
            elif prim == "log":
                valid = li > 0.0
                sl = np.where(valid, li, 1.0)
                su = np.where(valid, ui, 1.0)
                lb_a, lb_b, ub_a, ub_b = _cert_relax_concave(
                    ia_log, lambda zl, zu: ia_div(np.ones_like(zl), np.ones_like(zl), zl, zu), sl, su, alpha=a_eqn
                )
                lb_b = np.where(valid, lb_b, np.nan)
                ub_b = np.where(valid, ub_b, np.nan)
            elif prim == "log1p":
                valid = li > -1.0
                sl = np.where(valid, li, 0.0)
                su = np.where(valid, ui, 0.0)
                lb_a, lb_b, ub_a, ub_b = _cert_relax_concave(
                    ia_log1p,
                    lambda zl, zu: ia_div(
                        np.ones_like(zl), np.ones_like(zl), *ia_add(np.ones_like(zl), np.ones_like(zl), zl, zu)
                    ),
                    sl,
                    su,
                    alpha=a_eqn,
                )
                lb_b = np.where(valid, lb_b, np.nan)
                ub_b = np.where(valid, ub_b, np.nan)
            elif prim == "sqrt":
                valid = li > 0.0
                sl = np.where(valid, li, 1.0)
                su = np.where(valid, ui, 1.0)
                lb_a, lb_b, ub_a, ub_b = _cert_relax_concave(
                    ia_sqrt,
                    lambda zl, zu: ia_div(
                        np.full_like(zl, 0.5), np.full_like(zl, 0.5), *ia_sqrt(zl, zu)
                    ),
                    sl,
                    su,
                    alpha=a_eqn,
                )
                lb_b = np.where(valid, lb_b, np.nan)
                ub_b = np.where(valid, ub_b, np.nan)
            elif prim == "tanh":
                lb_a, lb_b, ub_a, ub_b = _cert_relax_tanh(li, ui, alpha=a_eqn)
            else:
                raise NotImplementedError(f"Unsupported CROWN primitive: {prim}")

            _apply_unary_relax(v_in, lb_a, lb_b, ub_a, ub_b)

        # Collapse interval slope [ax_l, ax_u] at input x into exact float64 a_hat,
        # absorbing ((ax - a_hat)^T x) over x in [ls, us] into c_acc_hi!
        if in_v in lam_l:
            ax_l, ax_u = lam_l[in_v], lam_u[in_v]
            a_hat = 0.5 * (ax_l + ax_u)
            da_l, da_u = ia_sub(ax_l, ax_u, a_hat, a_hat)
            _, prod_hi = ia_mul(da_l, da_u, ls, us)
            absorb_hi = ia_sum_upper(prod_hi, axis=-1)
            c_final = up(c_acc_hi + absorb_hi, 1)
        else:
            a_hat = np.zeros((K, d), dtype=np.float64)
            c_final = c_acc_hi

        return a_hat, c_final, c_ibp

    def _try_affine_fusion(
        self,
        eqn: Any,
        var_indices: list[int],
        env_aff: dict[Any, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Certified interval affine fusion for common affine ops (A: (*shape, d), b: (*shape,))."""
        prim = eqn.primitive.name
        params = eqn.params
        d = self.dim

        if prim == "neg":
            Al, Au, bl, bu = env_aff[eqn.invars[0]]
            return -Au, -Al, -bu, -bl

        if prim in {"add", "sub"}:
            v0, v1 = eqn.invars[0], eqn.invars[1]
            c0, c1 = self._is_const(v0), self._is_const(v1)
            if not c0 and not c1:
                A0l, A0u, b0l, b0u = env_aff[v0]
                A1l, A1u, b1l, b1u = env_aff[v1]
                # Broadcast trailing shapes before dim axis
                bsh = np.broadcast_shapes(b0l.shape, b1l.shape)
                A0l = np.broadcast_to(A0l, bsh + (d,))
                A0u = np.broadcast_to(A0u, bsh + (d,))
                A1l = np.broadcast_to(A1l, bsh + (d,))
                A1u = np.broadcast_to(A1u, bsh + (d,))
                if prim == "add":
                    return (*ia_add(A0l, A0u, A1l, A1u), *ia_add(b0l, b0u, b1l, b1u))
                return (*ia_sub(A0l, A0u, A1l, A1u), *ia_sub(b0l, b0u, b1l, b1u))
            if not c0 and c1:
                A0l, A0u, b0l, b0u = env_aff[v0]
                cv = self._const_val(v1)
                bsh = np.broadcast_shapes(b0l.shape, cv.shape)
                A0l = np.broadcast_to(A0l, bsh + (d,))
                A0u = np.broadcast_to(A0u, bsh + (d,))
                if prim == "add":
                    return A0l, A0u, *ia_add(b0l, b0u, cv, cv)
                return A0l, A0u, *ia_sub(b0l, b0u, cv, cv)
            if c0 and not c1:
                cv = self._const_val(v0)
                A1l, A1u, b1l, b1u = env_aff[v1]
                bsh = np.broadcast_shapes(cv.shape, b1l.shape)
                A1l = np.broadcast_to(A1l, bsh + (d,))
                A1u = np.broadcast_to(A1u, bsh + (d,))
                if prim == "add":
                    return A1l, A1u, *ia_add(cv, cv, b1l, b1u)
                return -A1u, -A1l, *ia_sub(cv, cv, b1l, b1u)

        if prim == "mul" and len(var_indices) == 1:
            vi = var_indices[0]
            Al, Au, bl, bu = env_aff[eqn.invars[vi]]
            cv = self._const_val(eqn.invars[1 - vi])
            bsh = np.broadcast_shapes(bl.shape, cv.shape)
            Al = np.broadcast_to(Al, bsh + (d,))
            Au = np.broadcast_to(Au, bsh + (d,))
            cv_e = np.broadcast_to(cv, bsh)[..., None]
            return (*ia_mul_const(Al, Au, cv_e), *ia_mul_const(bl, bu, cv))

        if prim == "div" and len(var_indices) == 1 and var_indices[0] == 0:
            Al, Au, bl, bu = env_aff[eqn.invars[0]]
            cv = self._const_val(eqn.invars[1])
            bsh = np.broadcast_shapes(bl.shape, cv.shape)
            Al = np.broadcast_to(Al, bsh + (d,))
            Au = np.broadcast_to(Au, bsh + (d,))
            cv_e = np.broadcast_to(cv, bsh)[..., None]
            return (*ia_div(Al, Au, cv_e, cv_e), *ia_div(bl, bu, cv, cv))

        if prim == "dot_general" and len(var_indices) == 1:
            vi = var_indices[0]
            Al, Au, bl, bu = env_aff[eqn.invars[vi]]
            cv = self._const_val(eqn.invars[1 - vi])
            dnums = params["dimension_numbers"]
            (lhs_c, rhs_c), (lhs_b, rhs_b) = dnums
            if lhs_b or rhs_b:
                return None
            if vi == 0:
                # A: (*v_shape, d), cv: (*c_shape) -> contract lhs_c of A with rhs_c of cv
                # Result has d at position len(lhs_f), need to move it to last axis!
                Al_out, Au_out = ia_dot_general_batched(Al, Au, cv, cv, dnums, False, False)
                n_lhs_f = bl.ndim - len(lhs_c)
                Al_out = np.moveaxis(Al_out, n_lhs_f, -1)
                Au_out = np.moveaxis(Au_out, n_lhs_f, -1)
                bl_out, bu_out = ia_dot_general_batched(bl, bu, cv, cv, dnums, False, False)
                return Al_out, Au_out, bl_out, bu_out
            else:
                # cv: (*c_shape), A: (*v_shape, d) -> d stays at last axis!
                Al_out, Au_out = ia_dot_general_batched(cv, cv, Al, Au, dnums, False, False)
                bl_out, bu_out = ia_dot_general_batched(cv, cv, bl, bu, dnums, False, False)
                return Al_out, Au_out, bl_out, bu_out

        if prim == "slice":
            Al, Au, bl, bu = env_aff[eqn.invars[0]]
            starts = params["start_indices"]
            limits = params["limit_indices"]
            strides = params["strides"] or (1,) * len(starts)
            sl = tuple(slice(s, e, st) for s, e, st in zip(starts, limits, strides))
            return Al[sl + (slice(None),)], Au[sl + (slice(None),)], bl[sl], bu[sl]

        if prim == "squeeze":
            Al, Au, bl, bu = env_aff[eqn.invars[0]]
            dims = params["dimensions"]
            return (
                np.squeeze(Al, axis=dims),
                np.squeeze(Au, axis=dims),
                np.squeeze(bl, axis=dims),
                np.squeeze(bu, axis=dims),
            )

        if prim == "reduce_sum":
            Al, Au, bl, bu = env_aff[eqn.invars[0]]
            axes = params["axes"]
            return (*ia_sum(Al, Au, axis=axes), *ia_sum(bl, bu, axis=axes))

        return None

    def _forward_ibp_eqn(
        self,
        eqn: Any,
        get_lu_b: Callable[[Any], tuple[np.ndarray, np.ndarray, bool]],
        K: int,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        prim = eqn.primitive.name
        params = eqn.params

        if prim in {
            "broadcast_in_dim",
            "reshape",
            "squeeze",
            "transpose",
            "slice",
            "concatenate",
            "convert_element_type",
        }:
            triples = [get_lu_b(v) for v in eqn.invars]
            ls_a = [t[0] for t in triples]
            us_a = [t[1] for t in triples]
            bs_a = [t[2] for t in triples]
            return (
                _apply_shape_prim_batched(prim, params, ls_a, bs_a, K),
                _apply_shape_prim_batched(prim, params, us_a, bs_a, K),
                any(bs_a),
            )

        if prim == "reduce_sum":
            l1, u1, b1 = get_lu_b(eqn.invars[0])
            axes = tuple(ax + 1 for ax in params["axes"]) if b1 else params["axes"]
            lo, hi = ia_sum(l1, u1, axis=axes)
            return lo, hi, b1

        if prim == "neg":
            l1, u1, b1 = get_lu_b(eqn.invars[0])
            return -u1, -l1, b1

        if prim in {"add", "sub", "mul", "div", "max", "custom_jvp_call"}:
            l1, u1, b1 = get_lu_b(eqn.invars[0])
            l2, u2, b2 = get_lu_b(eqn.invars[1])
            any_b = b1 or b2
            if any_b:
                if not b1:
                    l1 = np.broadcast_to(l1[None, ...], (K,) + l1.shape)
                    u1 = np.broadcast_to(u1[None, ...], (K,) + u1.shape)
                if not b2:
                    l2 = np.broadcast_to(l2[None, ...], (K,) + l2.shape)
                    u2 = np.broadcast_to(u2[None, ...], (K,) + u2.shape)
                # Align trailing ranks while preserving leading batch axis 0
                if l1.ndim < l2.ndim:
                    pad_sh = (K,) + (1,) * (l2.ndim - l1.ndim) + l1.shape[1:]
                    l1, u1 = l1.reshape(pad_sh), u1.reshape(pad_sh)
                elif l2.ndim < l1.ndim:
                    pad_sh = (K,) + (1,) * (l1.ndim - l2.ndim) + l2.shape[1:]
                    l2, u2 = l2.reshape(pad_sh), u2.reshape(pad_sh)
            if prim == "add":
                return (*ia_add(l1, u1, l2, u2), any_b)
            if prim == "sub":
                return (*ia_sub(l1, u1, l2, u2), any_b)
            if prim == "mul":
                return (*ia_mul(l1, u1, l2, u2), any_b)
            if prim == "div":
                return (*ia_div(l1, u1, l2, u2), any_b)
            if prim == "max":
                return np.maximum(l1, l2), np.maximum(u1, u2), any_b
            if prim == "custom_jvp_call":
                if not cos._is_exact_logaddexp_custom_jvp(eqn):
                    raise NotImplementedError("Unsupported custom_jvp_call.")
                return (*ia_logaddexp(l1, u1, l2, u2), any_b)

        if prim == "dot_general":
            l1, u1, b1 = get_lu_b(eqn.invars[0])
            l2, u2, b2 = get_lu_b(eqn.invars[1])
            lo, hi = ia_dot_general_batched(l1, u1, l2, u2, params["dimension_numbers"], b1, b2)
            return lo, hi, (b1 or b2)

        l1, u1, b1 = get_lu_b(eqn.invars[0])
        if prim == "exp":
            return (*ia_exp(l1, u1), b1)
        if prim == "tanh":
            return (*ia_tanh(l1, u1), b1)
        if prim == "log":
            return (*ia_log(l1, u1), b1)
        if prim == "log1p":
            return (*ia_log1p(l1, u1), b1)
        if prim == "sqrt":
            return (*ia_sqrt(l1, u1), b1)
        if prim == "integer_pow" and params["y"] == 2:
            return (*ia_sq(l1, u1), b1)

        raise NotImplementedError(f"Unsupported IBP primitive: {prim}")


# =============================================================================
# 7. Public Machine-Certified IEEE-754 Evidence Enclosure Entry Point
# =============================================================================


def certify_partition_evidence_ieee754(
    o_fn: Callable[[jax.Array], jax.Array],
    part: cos.TiltedPartition,
    use_global_ceiling_interior: bool = True,
) -> dict[str, float]:
    """
    Produce machine-certified IEEE-754 binary64 [log_z_lower_cert, log_z_upper_cert]
    for a TiltedPartition with ZERO heuristic SOUND_EPS!

    Re-certifies:
      1. Partition geometry (exact float64 disjointness/coverage sanity via _validate_partition)
      2. Upper affine planes (sign=+1) & IBP bounds & global ceiling on every box
      3. Lower affine planes (sign=-1) & IBP bounds on every box
      4. Tilted Gaussian box log-masses (outward-rounded + double-double peak cancellation)
      5. Exterior tail mass (outward-rounded slab sum)
      6. Final logsumexp reductions (outward-rounded)
    """
    cos._validate_partition(part)
    cos._validate_target_match(o_fn, part)

    ls = np.asarray(part.ls, dtype=np.float64)
    us = np.asarray(part.us, dtype=np.float64)
    L0 = np.asarray(part.L0, dtype=np.float64)
    U0 = np.asarray(part.U0, dtype=np.float64)
    mu0 = np.asarray(part.mu0, dtype=np.float64)
    sigma0 = np.asarray(part.sigma0, dtype=np.float64)
    m_global = float(part.m_global)
    K, d = ls.shape
    zeros_kd = np.zeros((K, d), dtype=np.float64)

    verifier = CertifiedCrownVerifier(o_fn, d)
    ibp_only = bool(part.use_ibp_only)

    # 1. Certified Upper Bounds (sign = +1.0) on leaf boxes
    a_u_cr, c_u_cr, c_u_ibp = verifier.bound_boxes(ls, us, sign=1.0, use_ibp_only=ibp_only)
    _, lm_u_cr_hi = certified_tilted_gaussian_box_log_mass(ls, us, a_u_cr, c_u_cr, mu0, sigma0)
    _, lm_u_ibp_hi = certified_tilted_gaussian_box_log_mass(ls, us, zeros_kd, c_u_ibp, mu0, sigma0)
    lm_u_hi = np.where(np.isfinite(lm_u_cr_hi) & (lm_u_cr_hi <= lm_u_ibp_hi), lm_u_cr_hi, lm_u_ibp_hi)

    # 1b. Inherited ancestor-box provenance (B_src >= B_k => upper plane on B_src is valid on B_k)
    if part.src_ls is not None and part.src_us is not None:
        src_ls = np.asarray(part.src_ls, dtype=np.float64)
        src_us = np.asarray(part.src_us, dtype=np.float64)
        if src_ls.shape == ls.shape and src_us.shape == us.shape:
            if not (np.all(np.isfinite(src_ls)) and np.all(np.isfinite(src_us))):
                raise ValueError("Partition ancestor provenance src_ls, src_us must be finite.")
            if not (np.all(src_ls <= ls) and np.all(src_us >= us)):
                raise ValueError(
                    "Invalid ancestor provenance: every B_src must contain its leaf box B_k (src_ls <= ls and src_us >= us)."
                )
            anc_mask = np.any((src_ls < ls) | (src_us > us), axis=1)
            if np.any(anc_mask):
                a_anc, c_anc, c_anc_ibp = verifier.bound_boxes(
                    src_ls[anc_mask], src_us[anc_mask], sign=1.0, use_ibp_only=ibp_only
                )
                _, lm_anc_cr_hi = certified_tilted_gaussian_box_log_mass(
                    ls[anc_mask], us[anc_mask], a_anc, c_anc, mu0, sigma0
                )
                _, lm_anc_ibp_hi = certified_tilted_gaussian_box_log_mass(
                    ls[anc_mask], us[anc_mask], np.zeros_like(a_anc), c_anc_ibp, mu0, sigma0
                )
                lm_anc_hi = np.where(
                    np.isfinite(lm_anc_cr_hi) & (lm_anc_cr_hi <= lm_anc_ibp_hi),
                    lm_anc_cr_hi,
                    lm_anc_ibp_hi,
                )
                lm_u_hi[anc_mask] = np.where(
                    np.isfinite(lm_anc_hi) & (lm_anc_hi < lm_u_hi[anc_mask]),
                    lm_anc_hi,
                    lm_u_hi[anc_mask],
                )

    if use_global_ceiling_interior:
        mg_arr = np.full((K,), m_global, dtype=np.float64)
        _, lm_u_glob_hi = certified_tilted_gaussian_box_log_mass(ls, us, zeros_kd, mg_arr, mu0, sigma0)
        lm_u_hi = np.where((~np.isfinite(lm_u_hi)) | (lm_u_glob_hi < lm_u_hi), lm_u_glob_hi, lm_u_hi)

    # 2. Certified Lower Bounds (sign = -1.0 => -o(x) <= a_neg^T x + c_neg => o(x) >= (-a_neg)^T x + (-c_neg))
    a_neg, c_neg, c_neg_ibp = verifier.bound_boxes(ls, us, sign=-1.0, use_ibp_only=ibp_only)
    lm_l_cr_lo, _ = certified_tilted_gaussian_box_log_mass(ls, us, -a_neg, -c_neg, mu0, sigma0)
    lm_l_ibp_lo, _ = certified_tilted_gaussian_box_log_mass(ls, us, zeros_kd, -c_neg_ibp, mu0, sigma0)
    lm_l_lo = np.where(np.isfinite(lm_l_cr_lo) & (lm_l_cr_lo >= lm_l_ibp_lo), lm_l_cr_lo, lm_l_ibp_lo)

    if not (np.all(np.isfinite(lm_u_hi)) and np.all(np.isfinite(lm_l_lo))):
        raise RuntimeError("Non-finite certified box log-mass encountered.")

    # 3. Certified Exterior Tail Mass
    _, tail_hi = certified_tail_log_mass(L0, U0, mu0, sigma0, m_global)

    # 4. Certified LogSumExp
    log_z_lower_cert, _ = ia_logsumexp(lm_l_lo, lm_l_lo, axis=0)
    all_u_hi = np.concatenate([lm_u_hi, np.array([tail_hi], dtype=np.float64)])
    _, log_z_upper_cert = ia_logsumexp(all_u_hi, all_u_hi, axis=0)

    lo_val = float(log_z_lower_cert)
    hi_val = float(log_z_upper_cert)
    if not (math.isfinite(lo_val) and math.isfinite(hi_val)):
        raise RuntimeError(f"Non-finite certified evidence bounds: [{lo_val}, {hi_val}]")
    if lo_val > hi_val:
        raise RuntimeError(f"Invalid certified enclosure order: {lo_val} > {hi_val}")

    return {
        "log_z_lower_cert": lo_val,
        "log_z_upper_cert": hi_val,
        "enclosure_width_cert": hi_val - lo_val,
        "tail_log_mass_upper_cert": tail_hi,
    }


# =============================================================================
# 8. End-to-End IEEE-754 Machine Certification for High-d Active-Subspace CROWN-OS*
# =============================================================================


def ia_frob_norm_upper(Al: np.ndarray, Au: np.ndarray) -> float:
    """Rigorous IEEE-754 upper bound on ||A||_F (and hence ||A||_2) for A in [Al, Au]."""
    mag = np.maximum(np.abs(Al), np.abs(Au))
    sq_hi = up(mag * mag, 1)
    sum_hi = float(ia_sum_upper(sq_hi, axis=None))
    return float(up(math.sqrt(sum_hi), 1)) if sum_hi > 0.0 else 0.0


def ia_row_l2_norms_upper(Al: np.ndarray, Au: np.ndarray) -> np.ndarray:
    """Rigorous IEEE-754 upper bound on ||A[i, :]||_2 for each row i."""
    mag = np.maximum(np.abs(Al), np.abs(Au))
    sq_hi = up(mag * mag, 1)
    sum_hi = ia_sum_upper(sq_hi, axis=-1)
    return np.where(sum_hi > 0.0, up(np.sqrt(sum_hi), 1), 0.0)


def ia_vec_l2_norm_upper(vl: np.ndarray, vu: np.ndarray) -> np.ndarray:
    """Rigorous IEEE-754 upper bound on ||v||_2 along last axis."""
    return ia_row_l2_norms_upper(vl, vu)


def ia_matmul(
    Al: np.ndarray, Au: np.ndarray, Bl: np.ndarray, Bu: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Certified outward-rounded matrix multiplication A @ B."""
    return ia_dot_general_batched(
        Al, Au, Bl, Bu, (((1,), (0,)), ((), ())), False, False
    )


def ia_matvec(
    Al: np.ndarray, Au: np.ndarray, xl: np.ndarray, xu: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Certified outward-rounded matrix-vector multiplication A @ x."""
    return ia_dot_general_batched(
        Al, Au, xl, xu, (((1,), (0,)), ((), ())), False, False
    )


def certify_polar_defect(Q_hat: np.ndarray) -> tuple[float, float]:
    """
    Given approximate orthonormal Q_hat in R^{d x r} (d >= r), certify:
      eps_Q >= ||Q_hat^T Q_hat - I_r||_F >= ||Q_hat^T Q_hat - I_r||_2
      delta_Q >= ||Q* - Q_hat||_2
    where Q* = Q_hat (Q_hat^T Q_hat)^{-1/2} is the exact mathematical polar factor
    with Q*^T Q* = I_r and col(Q*) = col(Q_hat).
    """
    Q_hat = np.asarray(Q_hat, dtype=np.float64)
    r = Q_hat.shape[1]
    Gl, Gu = ia_matmul(Q_hat.T, Q_hat.T, Q_hat, Q_hat)
    I_r = np.eye(r, dtype=np.float64)
    Dl, Du = ia_sub(Gl, Gu, I_r, I_r)
    eps_Q = ia_frob_norm_upper(Dl, Du)
    if not (math.isfinite(eps_Q) and eps_Q < 0.5):
        raise RuntimeError(f"Q_hat failed orthogonality certification: eps_Q={eps_Q}")
    # ||Q* - Q_hat||_2 <= 1 - sqrt(1 - eps_Q) = eps_Q / (1 + sqrt(1 - eps_Q))
    one_m_eps_lo = float(down(1.0 - eps_Q, 1))
    sqrt_lo = float(down(math.sqrt(one_m_eps_lo), 1))
    denom_lo = float(down(1.0 + sqrt_lo, 1))
    delta_Q = float(up(eps_Q / denom_lo, 1))
    return eps_Q, delta_Q


def certify_sym_eig_weyl(
    M_lo: np.ndarray, M_hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """
    Certified outward-rounded eigenvalue enclosures [lam_lo, lam_hi] for every
    symmetric matrix M in [M_lo, M_hi] via Weyl's perturbation theorem + polar defect:
      ||M - V* diag(lam_hat) V*^T||_2 <= rho_M + rho_eig + delta_V (||M_mid||_F + max|lam_hat|) =: tau.
    """
    M_mid_raw = 0.5 * (M_lo + M_hi)
    M_mid = 0.5 * (M_mid_raw + M_mid_raw.T)
    R_M = np.maximum(up(M_hi - M_mid, 1), up(M_mid - M_lo, 1))
    rho_M = ia_frob_norm_upper(-R_M, R_M)

    lam_hat, V_hat = np.linalg.eigh(M_mid)
    eps_V, delta_V = certify_polar_defect(V_hat)

    # Certified residual R_eig = M_mid @ V_hat - V_hat @ diag(lam_hat)
    MV_l, MV_u = ia_matmul(M_mid, M_mid, V_hat, V_hat)
    VL_l, VL_u = ia_mul_const(V_hat, V_hat, lam_hat[None, :])
    Reig_l, Reig_u = ia_sub(MV_l, MV_u, VL_l, VL_u)
    rho_eig = ia_frob_norm_upper(Reig_l, Reig_u)

    m_frob_hi = ia_frob_norm_upper(M_mid, M_mid)
    lam_max = float(np.max(np.abs(lam_hat)))
    sum_norm_hi = float(up(m_frob_hi + lam_max, 1))
    term_v_hi = float(up(delta_V * sum_norm_hi, 1))
    tau = float(up(float(up(rho_M + rho_eig, 1)) + term_v_hi, 1))

    lam_lo = down(lam_hat - tau, 1)
    lam_hi = up(lam_hat + tau, 1)
    diag = {
        "weyl_tau": tau,
        "rho_M": rho_M,
        "rho_eig": rho_eig,
        "eps_V": eps_V,
        "delta_V": delta_V,
    }
    return lam_lo, lam_hi, diag


def ia_sigmoid_via_tanh(eta_l: np.ndarray, eta_u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Certified outward-rounded enclosure of sigmoid(eta) = 0.5 + 0.5 * tanh(0.5 * eta)."""
    half_l, half_u = ia_mul_const(eta_l, eta_u, 0.5)
    th_l, th_u = ia_tanh(half_l, half_u)
    s_l, s_u = ia_mul_const(th_l, th_u, 0.5)
    sig_l, sig_u = ia_add(s_l, s_u, np.full_like(s_l, 0.5), np.full_like(s_u, 0.5))
    return np.maximum(0.0, sig_l), np.minimum(1.0, sig_u)


def ia_logistic_loglik(
    eta_l: np.ndarray, eta_u: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Certified outward-rounded enclosure of sum_i (y_i * eta_i - logaddexp(0, eta_i))."""
    ye_l, ye_u = ia_mul_const(eta_l, eta_u, y)
    zeros = np.zeros_like(eta_l)
    lae_l, lae_u = ia_logaddexp(zeros, zeros, eta_l, eta_u)
    term_l, term_u = ia_sub(ye_l, ye_u, lae_l, lae_u)
    return ia_sum(term_l, term_u, axis=-1)


def build_and_certify_active_subspace_ieee754(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    mu0: np.ndarray,
    L0: np.ndarray,
    rank_r: int = 4,
    max_boxes: int = 256,
    n_proposals: int = 8192,
    box_radius_sigma: float = 6.5,
    basis_mode: str = "hessian",
    n_tangent_iter: int = 5,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Build the Active-Subspace Joint-Concave partition in R^r, then perform
    end-to-end IEEE-754 outward-rounded machine certification in R^d:
      - Exact polar factor Q_r* (zero orthogonality error)
      - Certified upper log Z via box-tangent concavity + exact projection ||b_k*||_2^2
      - Certified lower log Z via Loewner domination + Weyl certified spectral/SVD bounds on Q_perp
        + CertifiedCrownVerifier in R^r with Lipschitz perturbation margin
      - Full-d exact OS* sampling with 0 float64 and 0 outward-rounded IEEE-754 violations.
    """
    import time
    import active_subspace_crown as asc

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu0 = np.asarray(mu0, dtype=np.float64)
    L0 = np.asarray(L0, dtype=np.float64)
    n_obs, dim = X.shape

    # --- Phase A: Uncertified Construction ---
    t_pre0 = time.perf_counter()
    eta0_hat = X @ mu0
    X_tilde_hat = X @ L0
    eta0_j = jnp.asarray(eta0_hat, dtype=jnp.float64)
    X_tilde_j = jnp.asarray(X_tilde_hat, dtype=jnp.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)

    def o_y_fn(y_vec: jax.Array) -> jax.Array:
        eta = eta0_j + X_tilde_j @ y_vec
        return jnp.sum(y_j * eta - jnp.logaddexp(0.0, eta))

    y_map, H_lik = asc._find_map_newton(o_y_fn, dim, n_steps=35)
    Q_r, A_r, U_E, s_E, V_E_amb = asc._compute_active_basis_glm(
        X_tilde_hat,
        rank_r=rank_r,
        basis_mode=basis_mode,
        H_lik=H_lik,
        o_y_fn=o_y_fn,
        prewhiten_active=True,
    )
    r = Q_r.shape[1]
    k_E = int(s_E.shape[0])
    w_map_E = V_E_amb.T @ y_map if k_E > 0 else np.zeros((0,), dtype=np.float64)
    eta_w_map = U_E @ (s_E * w_map_E) if k_E > 0 else np.zeros((n_obs,), dtype=np.float64)
    t_pre = time.perf_counter() - t_pre0

    t_build0 = time.perf_counter()
    L0_r = np.full((r,), -box_radius_sigma, dtype=np.float64)
    U0_r = np.full((r,), box_radius_sigma, dtype=np.float64)
    mu0_r_j = jnp.zeros((r,), dtype=jnp.float64)
    sig0_r_j = jnp.ones((r,), dtype=jnp.float64)

    z_map = Q_r.T @ y_map
    eta_init_0 = eta0_hat + A_r @ np.clip(z_map, L0_r, U0_r) + eta_w_map
    a0, b0, c0, lm0, ez0, varz0, eta_bar0 = asc._optimize_box_tangent_logistic(
        L0_r, U0_r, eta_init_0, eta0_hat, A_r, U_E, s_E, y, n_iter=n_tangent_iter
    )
    lm0_ceil = float(
        cos.tilted_gaussian_box_log_mass(
            jnp.asarray(L0_r), jnp.asarray(U0_r),
            jnp.zeros((r,)), jnp.asarray(0.0), mu0_r_j, sig0_r_j,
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
        l_p, u_p = ls_list[idx], us_list[idx]
        a_p, b_p, c_p = a_list[idx], b_list[idx], c_list[idx]
        ez_p, varz_p, eta_p = ez_list[idx], varz_list[idx], eta_list[idx]

        sig_p = 1.0 / (1.0 + np.exp(-np.clip(eta_p, -500.0, 500.0)))
        w_curv = sig_p * (1.0 - sig_p)
        diag_H_r = np.sum((A_r ** 2) * w_curv[:, None], axis=0)
        widths = u_p - l_p
        scores = np.where(widths > 1e-9, varz_p * np.maximum(diag_H_r, 1e-12), -1.0)
        j_split = int(np.argmax(scores))

        mid = float(
            np.clip(
                ez_p[j_split],
                l_p[j_split] + 0.2 * widths[j_split],
                l_p[j_split] + 0.8 * widths[j_split],
            )
        )
        l_L, u_L = l_p.copy(), u_p.copy()
        u_L[j_split] = mid
        l_R, u_R = l_p.copy(), u_p.copy()
        l_R[j_split] = mid

        children = []
        for l_c, u_c in [(l_L, u_L), (l_R, u_R)]:
            z_center = 0.5 * (l_c + u_c)
            eta_init_c = eta0_hat + A_r @ z_center + (U_E @ (s_E * b_p) if k_E > 0 else 0.0)
            a_c, b_c, c_c, lm_c, ez_c, varz_c, eta_c = asc._optimize_box_tangent_logistic(
                l_c, u_c, eta_init_c, eta0_hat, A_r, U_E, s_E, y, n_iter=n_tangent_iter
            )
            lm_inh_z = float(
                cos.tilted_gaussian_box_log_mass(
                    jnp.asarray(l_c), jnp.asarray(u_c),
                    jnp.asarray(a_p), jnp.asarray(c_p), mu0_r_j, sig0_r_j,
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

        (
            ls_list[idx], us_list[idx], a_list[idx], b_list[idx], c_list[idx],
            lm_list[idx], ez_list[idx], varz_list[idx], eta_list[idx],
        ) = children[0]
        l_rc, u_rc, a_rc, b_rc, c_rc, lm_rc, ez_rc, varz_rc, eta_rc = children[1]
        ls_list.append(l_rc); us_list.append(u_rc); a_list.append(a_rc)
        b_list.append(b_rc); c_list.append(c_rc); lm_list.append(lm_rc)
        ez_list.append(ez_rc); varz_list.append(varz_rc); eta_list.append(eta_rc)

    ls_arr = np.stack(ls_list, axis=0)      # (K, r)
    us_arr = np.stack(us_list, axis=0)      # (K, r)
    eta_bars = np.stack(eta_list, axis=0)   # (K, N)
    lm_fp64_arr = np.asarray(lm_list, dtype=np.float64)
    K = ls_arr.shape[0]
    t_build = time.perf_counter() - t_build0

    # Baseline fp64 bounds for comparison (disjoint log-slab tail avoids underflow at R=11.5, 13.5)
    tail_fp64 = cos.gaussian_tail_log_mass(L0_r, U0_r, mu0_r_j, sig0_r_j, m_global=0.0)
    all_u_fp64 = np.concatenate([lm_fp64_arr, np.array([tail_fp64])])
    m_u_fp64 = float(np.max(all_u_fp64))
    log_z_upper_fp64 = m_u_fp64 + math.log(float(np.sum(np.exp(all_u_fp64 - m_u_fp64))))

    half_logdet_fp64 = 0.5 * float(np.sum(np.log1p(0.25 * (s_E ** 2)))) if k_E > 0 else 0.0
    y_perp0_hat = y_map - Q_r @ (Q_r.T @ y_map)
    const_lb_fp64 = -0.5 * float(np.sum(y_perp0_hat ** 2)) - half_logdet_fp64
    eta_lb_base_hat = eta0_hat + X_tilde_hat @ y_perp0_hat

    # --- Phase B: End-to-End IEEE-754 Machine Certification in R^d ---
    t_cert0 = time.perf_counter()

    # Step B1: Validate partition geometry in R^r
    zeros_r = np.zeros((r,), dtype=np.float64)
    ones_r = np.ones((r,), dtype=np.float64)
    dummy_part = cos.TiltedPartition(
        ls=jnp.asarray(ls_arr), us=jnp.asarray(us_arr),
        a_tilts=jnp.zeros((K, r)), c_tilts=jnp.zeros((K,)),
        log_masses=jnp.zeros((K,)), log_mass_tail=tail_fp64,
        L0=jnp.asarray(L0_r), U0=jnp.asarray(U0_r),
        mu0=mu0_r_j, sigma0=sig0_r_j, m_global=0.0,
    )
    cos._validate_partition(dummy_part)

    # Step B2: Certify input standardization eta0 = X @ mu0, X_tilde = X @ L0, and polar defect of Q_r
    eta0_l, eta0_u = ia_matvec(X, X, mu0, mu0)
    X_tilde_l, X_tilde_u = ia_matmul(X, X, L0, L0)
    eps_Q, delta_Q = certify_polar_defect(Q_r)

    # Step B3: Certified Upper Bounds on all K boxes via Global Concavity + Exact Projection
    sig_l, sig_u = ia_sigmoid_via_tanh(eta_bars, eta_bars)         # (K, N)
    r_l, r_u = ia_sub(y[None, :], y[None, :], sig_l, sig_u)        # (K, N)
    phi_l, phi_u = ia_logistic_loglik(eta_bars, eta_bars, y[None, :])  # (K,)
    d_eta_l, d_eta_u = ia_sub(eta0_l[None, :], eta0_u[None, :], eta_bars, eta_bars)
    _, r_deta_hi = ia_mul(r_l, r_u, d_eta_l, d_eta_u)
    r_deta_sum_hi = ia_sum_upper(r_deta_hi, axis=-1)               # (K,)
    c_k_hi = up(phi_u + r_deta_sum_hi, 1)                          # (K,)

    # v_k = X_tilde^T @ r_k (shape (K, d))
    v_l, v_u = ia_matmul(r_l, r_u, X_tilde_l, X_tilde_u)           # (K, d)
    v_norm_hi = ia_vec_l2_norm_upper(v_l, v_u)                     # (K,)

    # a_hat_k = Q_r^T @ v_k (shape (K, r))
    ah_l, ah_u = ia_matmul(v_l, v_u, Q_r, Q_r)                     # (K, r)

    # Exact polar-factor slope enclosure: a_k* = Q_r*^T v_k in [ah_l - delta_Q ||v_k||_2, ah_u + delta_Q ||v_k||_2]
    da_polar = up(delta_Q * v_norm_hi, 1)[:, None]                 # (K, 1)
    astar_l = down(ah_l - da_polar, 1)
    astar_u = up(ah_u + da_polar, 1)

    # Collapse interval slope [astar_l, astar_u] to float64 midpoint a_tilde
    a_tilde = 0.5 * (astar_l + astar_u)                            # (K, r)
    da_l, da_u = ia_sub(astar_l, astar_u, a_tilde, a_tilde)
    _, da_z_hi = ia_mul(da_l, da_u, ls_arr, us_arr)
    absorb_hi = ia_sum_upper(da_z_hi, axis=-1)                     # (K,)
    c_after_absorb_hi = up(c_k_hi + absorb_hi, 1)

    # Exact orthogonal-projection upper bound on ||b_k*||_2^2 <= ||v_k - Q_r a_tilde||_2^2
    Qa_l, Qa_u = ia_matmul(a_tilde, a_tilde, Q_r.T, Q_r.T)         # (K, d)
    b_amb_l, b_amb_u = ia_sub(v_l, v_u, Qa_l, Qa_u)                # (K, d)
    _, b_amb_sq_u = ia_sq(b_amb_l, b_amb_u)
    b_norm_sq_hi = ia_sum_upper(b_amb_sq_u, axis=-1)               # (K,)
    half_b2_hi = up(0.5 * b_norm_sq_hi, 1)
    c_tot_hi = up(c_after_absorb_hi + half_b2_hi, 1)               # (K,)

    # Certified tilted-Gaussian box log-masses in R^r
    _, lm_u_tan_hi = certified_tilted_gaussian_box_log_mass(
        ls_arr, us_arr, a_tilde, c_tot_hi, zeros_r, ones_r
    )
    zeros_kr = np.zeros((K, r), dtype=np.float64)
    zeros_k = np.zeros((K,), dtype=np.float64)
    _, lm_u_ceil_hi = certified_tilted_gaussian_box_log_mass(
        ls_arr, us_arr, zeros_kr, zeros_k, zeros_r, ones_r
    )
    use_ceil = (~np.isfinite(lm_u_tan_hi)) | (lm_u_ceil_hi < lm_u_tan_hi)
    lm_u_hi = np.where(use_ceil, lm_u_ceil_hi, lm_u_tan_hi)

    # Certified exterior tail log-mass in R^r (m_global = 0.0)
    _, tail_hi = certified_tail_log_mass(L0_r, U0_r, zeros_r, ones_r, m_global=0.0)
    all_u_hi = np.concatenate([lm_u_hi, np.array([tail_hi], dtype=np.float64)])
    _, log_z_upper_cert = ia_logsumexp(all_u_hi, all_u_hi, axis=0)
    log_z_upper_cert = float(log_z_upper_cert)

    # Step B4: Certified Spectral/SVD Residual Bounds for Q_perp & Lower Bound on log Z
    AQ_l, AQ_u = ia_dot_general_batched(
        A_r, A_r, Q_r, Q_r, (((1,), (1,)), ((), ())), False, False
    )  # (N, d)
    E_amb_l, E_amb_u = ia_sub(X_tilde_l, X_tilde_u, AQ_l, AQ_u)
    GE_l, GE_u = ia_dot_general_batched(
        E_amb_l, E_amb_u, E_amb_l, E_amb_u, (((1,), (1,)), ((), ())), False, False
    )  # (N, N)
    res_frob_sq_hi = float(ia_sum_upper(np.diag(GE_u), axis=0))

    # M = I_N + 0.25 * GE
    qGE_l, qGE_u = ia_mul_const(GE_l, GE_u, 0.25)
    I_N = np.eye(n_obs, dtype=np.float64)
    M_l, M_u = ia_add(I_N, I_N, qGE_l, qGE_u)
    lam_lo, lam_hi, weyl_diag = certify_sym_eig_weyl(M_l, M_u)

    max_lam_m1_hi = max(0.0, float(up(float(np.max(lam_hi)) - 1.0, 1)))
    sigma_r_plus_1_hi = float(up(math.sqrt(float(up(4.0 * max_lam_m1_hi, 1))), 1))

    _, log_lam_hi = ia_log(np.maximum(1.0, lam_hi), np.maximum(1.0, lam_hi))
    sum_log_lam_hi = float(ia_sum_upper(log_lam_hi, axis=0))
    half_logdet_hi = float(up(0.5 * sum_log_lam_hi, 1))

    _, yp_sq_u = ia_sq(y_perp0_hat, y_perp0_hat)
    yp_norm_sq_hi = float(ia_sum_upper(yp_sq_u, axis=0))
    yp_norm_hi = float(up(math.sqrt(yp_norm_sq_hi), 1)) if yp_norm_sq_hi > 0.0 else 0.0
    half_yp2_hi = float(up(0.5 * yp_norm_sq_hi, 1))

    const_lb_mag_hi = float(up(half_yp2_hi + half_logdet_hi, 1))
    const_lb_cert_lo = -const_lb_mag_hi

    # Certified Lipschitz perturbation delta_phi_k >= |phi(eta*(z)) - phi(eta_hat(z))| on each box B_k
    Qy_l, Qy_u = ia_matvec(Q_r.T, Q_r.T, y_perp0_hat, y_perp0_hat)
    Qy_norm_hi = float(ia_vec_l2_norm_upper(Qy_l, Qy_u))
    delta_perp0 = float(up(Qy_norm_hi + float(up(delta_Q * yp_norm_hi, 1)), 1))

    X_row_l2_hi = ia_row_l2_norms_upper(X_tilde_l, X_tilde_u)      # (N,)
    Xyp_l, Xyp_u = ia_matvec(X_tilde_l, X_tilde_u, y_perp0_hat, y_perp0_hat)
    base_l, base_u = ia_add(eta0_l, eta0_u, Xyp_l, Xyp_u)
    dbase_l, dbase_u = ia_sub(base_l, base_u, eta_lb_base_hat, eta_lb_base_hat)
    base_err_i = np.maximum(np.abs(dbase_l), np.abs(dbase_u))
    perp_err_i = up(X_row_l2_hi * delta_perp0, 1)
    const_eta_err_sum = float(ia_sum_upper(up(base_err_i + perp_err_i, 1), axis=0))

    XQ_l, XQ_u = ia_matmul(X_tilde_l, X_tilde_u, Q_r, Q_r)
    dA_l, dA_u = ia_sub(XQ_l, XQ_u, A_r, A_r)
    dA_mag = np.maximum(np.abs(dA_l), np.abs(dA_u))                # (N, r)
    dA_col_l1 = ia_sum_upper(dA_mag, axis=0)                       # (r,)
    z_abs_max = np.maximum(np.abs(ls_arr), np.abs(us_arr))         # (K, r)
    mat_err_k = ia_sum_upper(up(z_abs_max * dA_col_l1[None, :], 1), axis=-1)  # (K,)

    X_row_l2_sum_hi = float(ia_sum_upper(X_row_l2_hi, axis=0))
    z_sq_hi = up(z_abs_max * z_abs_max, 1)
    R_k_hi = up(np.sqrt(ia_sum_upper(z_sq_hi, axis=-1)), 1)        # (K,)
    polar_err_k = up(float(up(X_row_l2_sum_hi * delta_Q, 1)) * R_k_hi, 1)

    delta_phi_k = up(up(const_eta_err_sum + mat_err_k, 1) + polar_err_k, 1)  # (K,)

    # Run CertifiedCrownVerifier on the r-dimensional float64 function psi_low_hat(z)
    eta_lb_base_j = jnp.asarray(eta_lb_base_hat, dtype=jnp.float64)
    A_r_j = jnp.asarray(A_r, dtype=jnp.float64)

    def psi_low_hat(z: jax.Array) -> jax.Array:
        eta = eta_lb_base_j + A_r_j @ z
        return jnp.sum(y_j * eta - jnp.logaddexp(0.0, eta)) + const_lb_cert_lo

    verifier = CertifiedCrownVerifier(psi_low_hat, r)
    a_neg, c_neg, c_neg_ibp = verifier.bound_boxes(ls_arr, us_arr, sign=-1.0)
    c_low_cr = down(-c_neg - delta_phi_k, 1)
    c_low_ibp = down(-c_neg_ibp - delta_phi_k, 1)

    lm_l_cr_lo, _ = certified_tilted_gaussian_box_log_mass(
        ls_arr, us_arr, -a_neg, c_low_cr, zeros_r, ones_r
    )
    lm_l_ibp_lo, _ = certified_tilted_gaussian_box_log_mass(
        ls_arr, us_arr, zeros_kr, c_low_ibp, zeros_r, ones_r
    )
    lm_l_lo = np.where(np.isfinite(lm_l_cr_lo) & (lm_l_cr_lo >= lm_l_ibp_lo), lm_l_cr_lo, lm_l_ibp_lo)
    log_z_lower_cert, _ = ia_logsumexp(lm_l_lo, lm_l_lo, axis=0)
    log_z_lower_cert = float(log_z_lower_cert)

    t_cert = time.perf_counter() - t_cert0

    if not (math.isfinite(log_z_lower_cert) and math.isfinite(log_z_upper_cert)):
        raise RuntimeError(f"[{name}] Non-finite certified bounds: [{log_z_lower_cert}, {log_z_upper_cert}]")
    if log_z_lower_cert > log_z_upper_cert:
        raise RuntimeError(f"[{name}] Invalid enclosure order: {log_z_lower_cert} > {log_z_upper_cert}")

    # Baseline fp64 lower bound for delta_width comparison
    log_z_lower_fp64, _, _ = asc._compute_lower_bound_for_fn(
        lambda z: jnp.sum(y_j * (eta_lb_base_j + A_r_j @ z) - jnp.logaddexp(0.0, eta_lb_base_j + A_r_j @ z)) + const_lb_fp64,
        dummy_part, alpha_top_m=0, alpha_steps=0,
    )

    # --- Phase C: Full-d fp64 Rejection Sampling using Certified Active-Subspace Proposal ---
    # Note: Phase B above produces the machine-certified IEEE-754 evidence enclosure.
    # Phase C runs empirical float64 rejection sampling with categorical weights equal to
    # the exact fp64 box/tail masses U_k of the sampled proposal planes (a_samp, c_samp),
    # ensuring exact mixture-weight / acceptance-ratio consistency (H_k / U_k == 1).
    t_samp0 = time.perf_counter()
    a_samp = np.where(use_ceil[:, None], 0.0, a_tilde)
    c_samp = np.where(use_ceil, 0.0, c_tot_hi)
    b_amb_mid = np.where(use_ceil[:, None], 0.0, 0.5 * (b_amb_l + b_amb_u))  # (K, d)
    b_amb_mid = b_amb_mid - (b_amb_mid @ Q_r) @ Q_r.T

    # Exact fp64 box masses U_k and exterior tail mass U_tail for the sampled planes
    lm_u_samp_fp64 = np.asarray(
        jax.vmap(
            lambda l_b, u_b, a_b, c_b: cos.tilted_gaussian_box_log_mass(
                l_b, u_b, a_b, c_b, mu0_r_j, sig0_r_j
            )
        )(
            jnp.asarray(ls_arr), jnp.asarray(us_arr), jnp.asarray(a_samp), jnp.asarray(c_samp)
        ),
        dtype=np.float64,
    )
    tail_samp_fp64 = cos.gaussian_tail_log_mass(L0_r, U0_r, mu0_r_j, sig0_r_j, m_global=0.0)
    all_u_samp = np.concatenate([lm_u_samp_fp64, np.array([tail_samp_fp64], dtype=np.float64)])
    m_u_samp = float(np.max(all_u_samp))
    log_z_upper_samp_fp64 = m_u_samp + math.log(float(np.sum(np.exp(all_u_samp - m_u_samp))))

    rng_key = jax.random.PRNGKey(30000 + 97 * seed + dim)
    zs, log_env_z_plus_halfb2, u_acc, box_ids, is_interior = cos._sample_proposals_batch_impl(
        jnp.asarray(ls_arr), jnp.asarray(us_arr),
        jnp.asarray(a_samp), jnp.asarray(c_samp),
        jnp.asarray(lm_u_samp_fp64), float(tail_samp_fp64),
        jnp.asarray(L0_r), jnp.asarray(U0_r),
        mu0_r_j, sig0_r_j, n_proposals, 0.0, rng_key,
    )
    zs_np = np.asarray(zs, dtype=np.float64)
    log_env_z_np = np.asarray(log_env_z_plus_halfb2, dtype=np.float64)
    u_acc_np = np.asarray(u_acc, dtype=np.float64)
    box_ids_np = np.asarray(box_ids, dtype=np.int32)
    is_interior_np = np.asarray(is_interior, dtype=bool)

    np_rng = np.random.default_rng(40000 + 97 * seed + dim)
    xi = np_rng.standard_normal(size=(n_proposals, dim))
    w_amb_std = xi - (xi @ Q_r) @ Q_r.T

    b_prop = np.zeros((n_proposals, dim), dtype=np.float64)
    if np.any(is_interior_np):
        b_prop[is_interior_np] = b_amb_mid[box_ids_np[is_interior_np]]
    w_amb = w_amb_std + b_prop

    log_w_ratio = np.sum(b_prop * w_amb, axis=-1) - 0.5 * np.sum(b_prop ** 2, axis=-1)
    log_env_total = log_env_z_np + log_w_ratio

    y_full = zs_np @ Q_r.T + w_amb
    theta_full = mu0[None, :] + y_full @ L0.T
    eta_true = theta_full @ X.T
    log_true_o = np.sum(y[None, :] * eta_true - np.logaddexp(0.0, eta_true), axis=-1)

    gap = log_true_o - log_env_total
    n_viol_fp64 = int(np.sum((~np.isfinite(gap)) | (gap > 0.0)))
    max_gap = float(np.max(gap))

    # Strict-zero outward-rounded IEEE-754 pointwise check on all proposals (no +1e-9 slack)
    eta_prop_l, eta_prop_u = ia_matmul(theta_full, theta_full, X.T, X.T)
    _, log_true_o_hi = ia_logistic_loglik(eta_prop_l, eta_prop_u, y[None, :])
    safe_ids = np.where(is_interior_np, box_ids_np, 0)
    az_l, _ = ia_mul(a_samp[safe_ids], a_samp[safe_ids], zs_np, zs_np)
    az_sum_lo, _ = ia_sum(az_l, az_l, axis=-1)
    bw_l, _ = ia_mul(b_prop, b_prop, w_amb, w_amb)
    bw_sum_lo, _ = ia_sum(bw_l, bw_l, axis=-1)
    c_int_lo = np.where(use_ceil[safe_ids], 0.0, c_after_absorb_hi[safe_ids])
    env_int_lo = down(down(c_int_lo + az_sum_lo, 1) + bw_sum_lo, 1)
    env_cert_lo = np.where(is_interior_np, env_int_lo, 0.0)
    n_viol_cert_strict = int(np.sum((~np.isfinite(log_true_o_hi)) | (log_true_o_hi > env_cert_lo)))
    max_cert_gap = float(np.max(log_true_o_hi - env_cert_lo))

    accepted_mask = (gap <= 0.0) & (np.log(u_acc_np) <= gap)
    n_acc = int(np.sum(accepted_mask))
    acc_rate = float(n_acc / n_proposals)
    t_samp = time.perf_counter() - t_samp0
    log_z_hat = float("-inf") if n_acc == 0 else float(log_z_upper_samp_fp64 + math.log(acc_rate))
    draws_per_sec = float(n_acc / t_samp) if t_samp > 0 else 0.0

    assert n_viol_fp64 == 0, f"[{name}] {n_viol_fp64} float64 soundness violations (max_gap={max_gap:.3e})!"
    assert n_viol_cert_strict == 0, f"[{name}] {n_viol_cert_strict} cert soundness violations (max={max_cert_gap:.3e})!"

    w_cert = log_z_upper_cert - log_z_lower_cert
    w_fp64 = log_z_upper_fp64 - log_z_lower_fp64
    dw = w_cert - w_fp64

    row = {
        "name": name,
        "dim": dim,
        "n_obs": n_obs,
        "rank_r": r,
        "k_residual": k_E,
        "max_boxes": K,
        "box_radius_sigma": box_radius_sigma,
        "eps_Q": eps_Q,
        "delta_Q": delta_Q,
        "weyl_tau": weyl_diag["weyl_tau"],
        "sigma_r_plus_1_hi": sigma_r_plus_1_hi,
        "res_frob_sq_hi": res_frob_sq_hi,
        "half_logdet_fp64": half_logdet_fp64,
        "half_logdet_cert_hi": half_logdet_hi,
        "max_delta_phi_k": float(np.max(delta_phi_k)),
        "t_pre_s": t_pre,
        "t_build_s": t_build,
        "t_cert_ms": t_cert * 1e3,
        "t_samp_s": t_samp,
        "cert_overhead_pct": 100.0 * t_cert / max(t_pre + t_build, 1e-9),
        "cert_overhead_build_pct": 100.0 * t_cert / max(t_build, 1e-9),
        "log_z_lower_fp64": log_z_lower_fp64,
        "log_z_upper_fp64": log_z_upper_fp64,
        "log_z_upper_samp_fp64": log_z_upper_samp_fp64,
        "width_fp64": w_fp64,
        "log_z_lower_cert": log_z_lower_cert,
        "log_z_upper_cert": log_z_upper_cert,
        "width_cert": w_cert,
        "delta_width": dw,
        "log_z_hat": log_z_hat,
        "n_proposals": n_proposals,
        "n_exact_draws": n_acc,
        "accept_rate": acc_rate,
        "exact_draws_per_sec": draws_per_sec,
        "n_viol_fp64_strict0": n_viol_fp64,
        "max_gap_fp64": max_gap,
        "n_viol_cert": n_viol_cert_strict,
        "max_cert_gap": max_cert_gap,
        "n_tail_draws": int(np.sum(~is_interior_np)),
    }
    if verbose:
        print(
            f"[CERT-100D {name:24s}] d={dim:3d} N={n_obs:3d} r={r} K={K:3d} | "
            f"cert=[{log_z_lower_cert:.4f}, {log_z_upper_cert:.4f}] w={w_cert:.4f} (dw={dw:+.2e}) | "
            f"logZ_hat={log_z_hat:.4f} acc={100*acc_rate:5.1f}% | "
            f"t_cert={t_cert*1e3:5.1f}ms ({row['cert_overhead_pct']:.2f}%) | "
            f"dQ={delta_Q:.1e} tau={weyl_diag['weyl_tau']:.1e} | viol={n_viol_fp64}/{n_viol_cert_strict}"
        )
    return row
