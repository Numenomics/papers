"""Upgrade 3: Chebyshev Moment/SOS Basis Conditioning & Charnes-Cooper Fractional SDP
for Proposition 2 (Unbounded R^d Student-t Posteriors).

Directly addresses:
1. Monomial-basis ill-conditioning at degree 14 (degree-28 moments) on the 1D unbounded
   bimodal Student-t_3 mixture (where monomial width blew up from 4.8049 -> 6.1854).
2. 4x-5x interval-division inflation in Proposition 2 by replacing separate numerator/denominator
   bounding with a single Charnes-Cooper fractional Stein-SOS SDP:
      (s x_i)^k - gamma (1 - x_i^2)^k - sum lambda_l T_l^(alpha_tilde)(x) in SOS.
"""

from __future__ import annotations

from fractions import Fraction
import csv
import math
from pathlib import Path
import time
import numpy as np
from scipy import integrate
import scipy.sparse as sp

from stein_sos import (
    CertifiedBound,
    Interval,
    Poly,
    _to_fraction,
    _fraction_to_float_down,
    _fraction_to_float_up,
    _svec_index,
    _svec_to_sym,
    _factor_psd_certified,
    _tanh_upper_exact,
    certify_rational_unbounded_moment,
    certify_sup_norm_error,
    fit_chebyshev_poly,
    interval_logsumexp2,
    monomial_poly,
    multi_indices,
    poly_add_exact,
    poly_degree,
    poly_partial_exact,
    poly_to_exact,
    solve_dense_stein_sos,
    stein_image_poly_exact,
    transfer_nonpoly_bound,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "data"
_SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# 1D Chebyshev Polynomial Arithmetic (Exact Rational)
# ---------------------------------------------------------------------------

ChebPoly = dict[int, Fraction]


def cheb_add(a: ChebPoly, b: ChebPoly) -> ChebPoly:
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, Fraction(0)) + v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def cheb_scale(a: ChebPoly, c: Fraction) -> ChebPoly:
    if c == 0:
        return {}
    return {k: v * c for k, v in a.items()}


def cheb_mul(a: ChebPoly, b: ChebPoly) -> ChebPoly:
    """Exact multiplication in Chebyshev basis: T_i T_j = 1/2 (T_{i+j} + T_{|i-j|})."""
    half = Fraction(1, 2)
    out: ChebPoly = {}
    for i, ci in a.items():
        for j, cj in b.items():
            prod = ci * cj * half
            k1 = i + j
            k2 = abs(i - j)
            out[k1] = out.get(k1, Fraction(0)) + prod
            out[k2] = out.get(k2, Fraction(0)) + prod
    return {k: v for k, v in out.items() if v != 0}


def cheb_one_minus_x2_deriv(p: ChebPoly) -> ChebPoly:
    """Exact (1 - x^2) p'(x) in Chebyshev basis: (1 - x^2) T_k'(x) = (k/2)(T_{k-1} - T_{k+1})."""
    out: ChebPoly = {}
    for k, ck in p.items():
        if k == 0 or ck == 0:
            continue
        coef = ck * Fraction(k, 2)
        out[k - 1] = out.get(k - 1, Fraction(0)) + coef
        out[k + 1] = out.get(k + 1, Fraction(0)) - coef
    return {k: v for k, v in out.items() if v != 0}


def cheb_stein_image_1d(k: int, W_cheb: ChebPoly, alpha: Fraction) -> ChebPoly:
    """Exact 1D boundary-weighted Stein image T^(alpha)(T_k) in Chebyshev basis.

    T^(alpha)(T_k) = (1 - x^2) T_k' - 2(1 + alpha) x T_k + T_k * ((1 - x^2) W').
    """
    out: ChebPoly = {}
    # (1 - x^2) T_k'
    if k >= 1:
        c = Fraction(k, 2)
        out[k - 1] = out.get(k - 1, Fraction(0)) + c
        out[k + 1] = out.get(k + 1, Fraction(0)) - c
    # -2(1 + alpha) x T_k = -(1 + alpha) (T_{k+1} + T_{|k-1|})
    ca = -(Fraction(1) + alpha)
    if ca != 0:
        out[k + 1] = out.get(k + 1, Fraction(0)) + ca
        out[abs(k - 1)] = out.get(abs(k - 1), Fraction(0)) + ca
    # + T_k * ((1 - x^2) W')
    dw_w = cheb_one_minus_x2_deriv(W_cheb)
    if dw_w:
        term = cheb_mul({k: Fraction(1)}, dw_w)
        out = cheb_add(out, term)
    return {m: v for m, v in out.items() if v != 0}


def mono_to_cheb_poly_1d(mono_poly: Poly) -> ChebPoly:
    """Convert 1D monomial polynomial {(k,): c_k} to exact Chebyshev basis."""
    from stein_sos import _mono_to_cheb_1d
    deg = poly_degree(mono_poly)
    table = _mono_to_cheb_1d(deg)
    out: ChebPoly = {}
    for (k,), c in poly_to_exact(mono_poly).items():
        for m, cm in table[k]:
            out[m] = out.get(m, Fraction(0)) + c * cm
    return {m: v for m, v in out.items() if v != 0}


def fit_chebyshev_1d_direct(V_fn, deg: int) -> tuple[ChebPoly, Poly]:
    """Fit 1D Chebyshev interpolant on Lobatto nodes; return both exact ChebPoly and monomial Poly."""
    mono_poly = fit_chebyshev_poly(V_fn, dim=1, deg=deg)
    # Convert exact dyadic monomial poly to exact Chebyshev so both represent the EXACT same polynomial!
    cheb_poly = mono_to_cheb_poly_1d(mono_poly)
    return cheb_poly, mono_poly


# ---------------------------------------------------------------------------
# 1D Chebyshev-Basis Stein-SOS Solver (Standard & Charnes-Cooper Fractional)
# ---------------------------------------------------------------------------

def _verify_cheb_dual_exact(
    W_cheb: ChebPoly,
    alpha: Fraction,
    num_cheb: ChebPoly,
    den_cheb: ChebPoly,
    order: int,
    gamma: float,
    stein_ks: list[int],
    lam: np.ndarray,
    B0: np.ndarray,
    B1: np.ndarray,
    sign: int,
) -> tuple[Fraction, Fraction]:
    """Exact dyadic rational dual SOS verification in the 1D Chebyshev basis.

    Checks: sign * num(x) - gamma * den(x) - sum_k lam_k T^(alpha)(T_k)
            - T_r(x)^T (B0 B0^T) T_r(x) - (1-x^2) T_{r-1}(x)^T (B1 B1^T) T_{r-1}(x) = r(x).
    Since |T_m(x)| <= 1 on [-1, 1], ||r||_{1,Cheb} = sum_m |r_m| >= sup_{[-1,1]} |r(x)|.
    Returns (gamma_q, res_l1_q).
    """
    gamma_q = _to_fraction(gamma)
    res: ChebPoly = {}
    if sign == 1:
        res = dict(num_cheb)
    else:
        res = cheb_scale(num_cheb, Fraction(-1))
    res = cheb_add(res, cheb_scale(den_cheb, -gamma_q))

    for idx, k in enumerate(stein_ks):
        lk = _to_fraction(float(lam[idx]))
        if lk == 0:
            continue
        img = cheb_stein_image_1d(k, W_cheb, alpha)
        res = cheb_add(res, cheb_scale(img, -lk))

    # Subtract T_r^T (B0 B0^T) T_r = sum_col (sum_i B0[i, col] T_i)^2
    # Wait: computing sum_col (p_col)^2 in Chebyshev is O(rank * r^2) and exact!
    for col in range(B0.shape[1]):
        p_col = {i: _to_fraction(float(B0[i, col])) for i in range(B0.shape[0]) if B0[i, col] != 0.0}
        if not p_col:
            continue
        sq = cheb_mul(p_col, p_col)
        res = cheb_add(res, cheb_scale(sq, Fraction(-1)))

    # Subtract (1 - x^2) * T_{r-1}^T (B1 B1^T) T_{r-1}, where 1 - x^2 = 1/2 T_0 - 1/2 T_2
    g_cheb: ChebPoly = {0: Fraction(1, 2), 2: Fraction(-1, 2)}
    for col in range(B1.shape[1]):
        p_col = {i: _to_fraction(float(B1[i, col])) for i in range(B1.shape[0]) if B1[i, col] != 0.0}
        if not p_col:
            continue
        sq = cheb_mul(p_col, p_col)
        gsq = cheb_mul(g_cheb, sq)
        res = cheb_add(res, cheb_scale(gsq, Fraction(-1)))

    res_l1 = sum((abs(v) for v in res.values()), Fraction(0))
    return gamma_q, res_l1


def solve_1d_cheb_stein_sos(
    W_cheb: ChebPoly,
    num_cheb: ChebPoly,
    order: int,
    alpha: Fraction = Fraction(0),
    den_cheb: ChebPoly | None = None,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> dict:
    """Solve 1D Stein-SOS in the Chebyshev basis.

    If den_cheb is None (default {0: 1}), solves standard expectation E[num(X)].
    If den_cheb is provided, solves Charnes-Cooper fractional SDP for E[num(X)] / E[den(X)]!
    """
    import clarabel

    t0 = time.perf_counter()
    if den_cheb is None:
        den_cheb = {0: Fraction(1)}

    max_deg = 2 * order
    N = max_deg + 1  # moments m_0, ..., m_{2r} where m_k = E[T_k(X)]

    # Build Stein equations T^(alpha)(T_k) with degree <= 2r
    deg_W = max(W_cheb.keys(), default=0)
    # deg((1-x^2) W') <= deg_W + 1, so deg(T^(alpha)(T_k)) <= k + max(1, deg_W + 1)
    max_k = max_deg - max(1, deg_W + 1)
    stein_ks: list[int] = []
    stein_rows: list[dict[int, float]] = []
    for k in range(max(0, max_k + 1)):
        img = cheb_stein_image_1d(k, W_cheb, alpha)
        if not img:
            continue
        if max(img.keys()) <= max_deg:
            row = {m: float(c) for m, c in img.items() if float(c) != 0.0}
            if row:
                stein_ks.append(k)
                stein_rows.append(row)

    # Build PSD blocks:
    # Block 0: M_r(m) of size r+1, (M_r)_{i,j} = 1/2 (m_{i+j} + m_{|i-j|})
    n0 = order + 1
    blk0_entries: list[tuple[int, int, int, float]] = []
    for i in range(n0):
        for j in range(i, n0):
            blk0_entries.append((i, j, i + j, 0.5))
            blk0_entries.append((i, j, abs(i - j), 0.5))

    # Block 1: M_{r-1}((1-x^2) m) of size r
    # (1-x^2) T_i T_j = 1/4 (T_{i+j} + T_{|i-j|}) - 1/8 (T_{i+j+2} + T_{|i+j-2|} + T_{|i-j|+2} + T_{||i-j|-2|})
    n1 = order
    blk1_entries: list[tuple[int, int, int, float]] = []
    for i in range(n1):
        for j in range(i, n1):
            s = i + j
            d = abs(i - j)
            blk1_entries.append((i, j, s, 0.25))
            blk1_entries.append((i, j, d, 0.25))
            blk1_entries.append((i, j, s + 2, -0.125))
            blk1_entries.append((i, j, abs(s - 2), -0.125))
            blk1_entries.append((i, j, d + 2, -0.125))
            blk1_entries.append((i, j, abs(d - 2), -0.125))

    psd_blocks = [(n0, blk0_entries), (n1, blk1_entries)]

    # Build Clarabel constraint matrix A and RHS b (shared for both directions!)
    n_eq = 1 + len(stein_rows)
    rows_i: list[int] = []
    cols_j: list[int] = []
    vals: list[float] = []

    # Equality 0: <den_cheb, m> = 1
    for m_idx, val in den_cheb.items():
        rows_i.append(0)
        cols_j.append(m_idx)
        vals.append(float(val))

    for k_idx, row_dict in enumerate(stein_rows):
        r_idx = 1 + k_idx
        for m_idx, val in row_dict.items():
            rows_i.append(r_idx)
            cols_j.append(m_idx)
            vals.append(val)

    b_list: list[float] = [1.0] + [0.0] * len(stein_rows)
    cones = [clarabel.ZeroConeT(n_eq)]
    row_offset = n_eq
    block_slices: list[tuple[int, int, int]] = []

    for n_blk, entries in psd_blocks:
        svec_len = n_blk * (n_blk + 1) // 2
        block_slices.append((row_offset, row_offset + svec_len, n_blk))
        cones.append(clarabel.PSDTriangleConeT(n_blk))
        b_list.extend([0.0] * svec_len)

        acc: dict[tuple[int, int], float] = {}
        for a, b, m_idx, coeff in entries:
            pos = _svec_index(a, b)
            scale = -coeff if a == b else -coeff * _SQRT2
            key = (pos, m_idx)
            acc[key] = acc.get(key, 0.0) + scale
        for (pos, m_idx), val in acc.items():
            if val != 0.0:
                rows_i.append(row_offset + pos)
                cols_j.append(m_idx)
                vals.append(val)
        row_offset += svec_len

    A = sp.csc_matrix((vals, (rows_i, cols_j)), shape=(row_offset, N))
    b_vec = np.asarray(b_list, dtype=np.float64)
    P = sp.csc_matrix((N, N), dtype=np.float64)

    c_vec = np.zeros(N, dtype=np.float64)
    for m_idx, val in num_cheb.items():
        c_vec[m_idx] = float(val)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol
    settings.max_iter = max_iter

    out_sides = {}
    for label, sign in (("lo", +1), ("hi", -1)):
        solver = clarabel.DefaultSolver(P, (sign * c_vec).astype(np.float64), A, b_vec, cones, settings)
        sol = solver.solve()
        z = np.asarray(sol.z, dtype=np.float64)
        gamma = float(-z[0])
        lam = np.asarray(-z[1 : 1 + len(stein_rows)], dtype=np.float64)
        B0, eig0 = _factor_psd_certified(_svec_to_sym(z[block_slices[0][0] : block_slices[0][1]], n0))
        B1, eig1 = _factor_psd_certified(_svec_to_sym(z[block_slices[1][0] : block_slices[1][1]], n1))
        gamma_q, res_l1_q = _verify_cheb_dual_exact(
            W_cheb, alpha, num_cheb, den_cheb, order, gamma, stein_ks, lam, B0, B1, sign
        )
        out_sides[label] = {
            "gamma_q": gamma_q,
            "res_l1_q": res_l1_q,
            "min_eig": min(eig0, eig1),
            "status": str(sol.status),
        }

    elapsed = time.perf_counter() - t0
    return {
        "lo": out_sides["lo"],
        "hi": out_sides["hi"],
        "time_sec": elapsed,
        "n_stein_eqs": len(stein_rows),
        "n_moments": N,
    }


def _osc_fractional_obs(power: int, scale_q: Fraction, gamma_q: Fraction) -> Fraction:
    """Exact upper bound on osc_{x in [-1, 1]}( (s x)^k - gamma (1 - x^2)^k )."""
    if power == 1:
        # g(x) = gamma x^2 + s x - gamma on [-1, 1]
        # Endpoints: g(-1) = -s, g(1) = +s
        vals = [-scale_q, scale_q]
        if gamma_q != 0:
            # Critical point x* = -s / (2 gamma)
            x_star = -scale_q / (2 * gamma_q)
            if Fraction(-1) < x_star < Fraction(1):
                g_star = -gamma_q - (scale_q * scale_q) / (4 * gamma_q)
                vals.append(g_star)
        return max(vals) - min(vals)
    elif power == 2:
        # g(x) = s^2 x^2 - gamma (1 - x^2)^2; let t = x^2 in [0, 1]
        # h(t) = -gamma t^2 + (s^2 + 2 gamma) t - gamma
        s2 = scale_q * scale_q
        vals = [-gamma_q, s2]  # t=0 and t=1
        if gamma_q != 0:
            t_star = (s2 + 2 * gamma_q) / (2 * gamma_q)
            if Fraction(0) < t_star < Fraction(1):
                h_star = -gamma_q * t_star * t_star + (s2 + 2 * gamma_q) * t_star - gamma_q
                vals.append(h_star)
        return max(vals) - min(vals)
    raise ValueError("power must be 1 or 2")


def certify_1d_charnes_cooper_unbounded(
    W_cheb: ChebPoly,
    alpha_base: Fraction,
    power: int,
    scale: float,
    order: int,
    delta_w: float,
) -> dict:
    """Certify E_pi[U^power] on R via 1D Chebyshev Charnes-Cooper fractional Stein-SOS."""
    t0 = time.perf_counter()
    if power not in (1, 2) or alpha_base - power <= -1:
        raise ValueError("Expected power 1 or 2 and shifted Jacobi weight above -1.")
    if not math.isfinite(delta_w) or delta_w < 0:
        raise ValueError("Expected a finite nonnegative surrogate error.")
    alpha_tilde = alpha_base - Fraction(power)
    s_q = _to_fraction(scale)

    if power == 1:
        num_cheb: ChebPoly = {1: s_q}
        den_cheb: ChebPoly = {0: Fraction(1, 2), 2: Fraction(-1, 2)}  # 1 - x^2
    else:
        # (s x)^2 = s^2/2 (T_0 + T_2)
        s2 = s_q * s_q
        num_cheb = {0: s2 / 2, 2: s2 / 2}
        # (1 - x^2)^2 = 1 - 2x^2 + x^4 = 3/8 T_0 - 1/2 T_2 + 1/8 T_4
        den_cheb = {0: Fraction(3, 8), 2: Fraction(-1, 2), 4: Fraction(1, 8)}

    # 1. Solve Charnes-Cooper fractional SDP directly
    cc = solve_1d_cheb_stein_sos(W_cheb, num_cheb, order=order, alpha=alpha_tilde, den_cheb=den_cheb)

    # 2. Lower bound on denominator E_{p_tilde}[(1 - X^2)^k] (needed to divide residual + Theorem 5 transfer)
    den_res = solve_1d_cheb_stein_sos(W_cheb, den_cheb, order=order, alpha=alpha_tilde, den_cheb=None)
    den_surr_lo_q = den_res["lo"]["gamma_q"] - den_res["lo"]["res_l1_q"]
    tanh_hi_q = _tanh_upper_exact(_to_fraction(delta_w) / 2) if delta_w > 0.0 else Fraction(0)
    # osc((1 - x^2)^k) = 1 on [-1, 1]
    den_true_lo_q = den_surr_lo_q - tanh_hi_q
    if den_true_lo_q <= 0:
        raise ValueError(f"Denominator lower bound non-positive: {float(den_true_lo_q)}")

    # 3. Combine exact dyadic residual + single-observable Theorem 5 transfer on g_gamma(x)
    # Lower bound: E[N - gamma_lo D] >= -res_lo - osc(g_{gamma_lo}) * tanh(delta_W / 2)
    g_lo_q = cc["lo"]["gamma_q"]
    res_lo_q = cc["lo"]["res_l1_q"]
    osc_lo_q = _osc_fractional_obs(power, s_q, g_lo_q)
    cert_lo_q = g_lo_q - (res_lo_q + osc_lo_q * tanh_hi_q) / den_true_lo_q

    # Upper bound: E[-N - gamma_hi_neg D] >= -res_hi - osc(-N - gamma_hi_neg D) * tanh(delta_W / 2)
    # Note osc(-N - gamma_hi_neg D) = osc(N + gamma_hi_neg D) = osc(N - (-gamma_hi_neg) D)
    g_hi_neg_q = cc["hi"]["gamma_q"]
    res_hi_q = cc["hi"]["res_l1_q"]
    osc_hi_q = _osc_fractional_obs(power, s_q, -g_hi_neg_q)
    cert_hi_q = -g_hi_neg_q + (res_hi_q + osc_hi_q * tanh_hi_q) / den_true_lo_q

    elapsed = time.perf_counter() - t0
    return {
        "cert_lo": _fraction_to_float_down(cert_lo_q),
        "cert_hi": _fraction_to_float_up(cert_hi_q),
        "width": _fraction_to_float_up(cert_hi_q) - _fraction_to_float_down(cert_lo_q),
        "max_res_l1": float(max(res_lo_q, res_hi_q, den_res["lo"]["res_l1_q"])),
        "time_sec": elapsed,
        "status_lo": cc["lo"]["status"],
        "status_hi": cc["hi"]["status"],
    }


def run_exp_cheb_and_cc():
    print("=" * 72)
    print("UPGRADE 3: Chebyshev Basis Conditioning & Charnes-Cooper Fractional SDP")
    print("=" * 72)

    # Target 1: 1D Shifted Student-t_3(0.7, 1.2), s=2.0, alpha=2 (exact match to run_bench.py)
    nu, mu, sigma, s = 3.0, 0.7, 1.2, 2.0
    inv_ns2 = 1.0 / (nu * sigma * sigma)

    def W_t1d_np(pts: np.ndarray) -> np.ndarray:
        x = pts[:, 0]
        omx2 = 1.0 - x * x
        Q = omx2 * omx2 + inv_ns2 * (s * x - mu * omx2) ** 2
        return np.log(1.0 + x * x) - 0.5 * (nu + 1.0) * np.log(Q)

    mu_t1d_iv = Interval.from_fraction("0.7")
    sig_t1d_iv = Interval.from_fraction("1.2")
    inv_ns2_iv = Interval(1.0) / (Interval(nu) * sig_t1d_iv.pow_int(2))

    def W_t1d_iv(boxes: list[Interval]) -> Interval:
        x = boxes[0]
        x2 = x.pow_int(2)
        omx2 = 1.0 - x2
        lin = s * x - mu_t1d_iv * omx2
        Q = omx2.pow_int(2) + inv_ns2_iv * lin.pow_int(2)
        return (1.0 + x2).log() - (0.5 * (nu + 1.0)) * Q.log()

    def grad_W_t1d_iv(boxes: list[Interval]) -> list[Interval]:
        x = boxes[0]
        x2 = x.pow_int(2)
        omx2 = 1.0 - x2
        lin = s * x - mu_t1d_iv * omx2
        dlin = s + (2.0 * mu_t1d_iv) * x
        Q = omx2.pow_int(2) + inv_ns2_iv * lin.pow_int(2)
        dQ = (-4.0) * x * omx2 + (2.0 * inv_ns2_iv) * lin * dlin
        return [(2.0 * x) / (1.0 + x2) - (0.5 * (nu + 1.0)) * (dQ / Q)]

    # Target 2: 1D Unbounded Bimodal Student-t_3 Mixture (exact match to run_bench.py)
    w1, mu1, sig1 = 0.6, -2.0, 0.8
    w2, mu2, sig2 = 0.4, +2.5, 0.9
    nu_m, s_m = 3.0, 3.0
    lc1, lc2 = math.log(w1 / sig1), math.log(w2 / sig2)
    inv1, inv2 = 1.0 / (nu_m * sig1 * sig1), 1.0 / (nu_m * sig2 * sig2)

    def W_tmix_np(pts: np.ndarray) -> np.ndarray:
        x = pts[:, 0]
        omx2 = 1.0 - x * x
        Q1 = omx2 * omx2 + inv1 * (s_m * x - mu1 * omx2) ** 2
        Q2 = omx2 * omx2 + inv2 * (s_m * x - mu2 * omx2) ** 2
        return np.log(1.0 + x * x) + np.logaddexp(
            lc1 - 0.5 * (nu_m + 1.0) * np.log(Q1),
            lc2 - 0.5 * (nu_m + 1.0) * np.log(Q2),
        )

    w1_iv, sig1_iv = Interval.from_fraction("0.6"), Interval.from_fraction("0.8")
    w2_iv, sig2_iv = Interval.from_fraction("0.4"), Interval.from_fraction("0.9")
    lc1_iv, lc2_iv = (w1_iv / sig1_iv).log(), (w2_iv / sig2_iv).log()
    inv1_iv = Interval(1.0) / (Interval(nu_m) * sig1_iv.pow_int(2))
    inv2_iv = Interval(1.0) / (Interval(nu_m) * sig2_iv.pow_int(2))

    def W_tmix_iv(boxes: list[Interval]) -> Interval:
        x = boxes[0]
        x2 = x.pow_int(2)
        omx2 = 1.0 - x2
        Q1 = omx2.pow_int(2) + inv1_iv * (s_m * x - mu1 * omx2).pow_int(2)
        Q2 = omx2.pow_int(2) + inv2_iv * (s_m * x - mu2 * omx2).pow_int(2)
        return (1.0 + x2).log() + interval_logsumexp2(
            lc1_iv - (0.5 * (nu_m + 1.0)) * Q1.log(),
            lc2_iv - (0.5 * (nu_m + 1.0)) * Q2.log(),
        )

    def grad_W_tmix_iv(boxes: list[Interval]) -> list[Interval]:
        x = boxes[0]
        x2 = x.pow_int(2)
        omx2 = 1.0 - x2
        lin1, lin2 = s_m * x - mu1 * omx2, s_m * x - mu2 * omx2
        Q1 = omx2.pow_int(2) + inv1_iv * lin1.pow_int(2)
        Q2 = omx2.pow_int(2) + inv2_iv * lin2.pow_int(2)
        dQ1 = (-4.0) * x * omx2 + (2.0 * inv1_iv) * lin1 * (s_m + (2.0 * mu1) * x)
        dQ2 = (-4.0) * x * omx2 + (2.0 * inv2_iv) * lin2 * (s_m + (2.0 * mu2) * x)
        a1 = lc1_iv - (0.5 * (nu_m + 1.0)) * Q1.log()
        a2 = lc2_iv - (0.5 * (nu_m + 1.0)) * Q2.log()
        da1 = (-0.5 * (nu_m + 1.0)) * (dQ1 / Q1)
        da2 = (-0.5 * (nu_m + 1.0)) * (dQ2 / Q2)
        p1 = 1.0 / (1.0 + (a2 - a1).exp())
        p2 = 1.0 / (1.0 + (a1 - a2).exp())
        return [(2.0 * x) / (1.0 + x2) + p1 * da1 + p2 * da2]

    def ref_ex(W_fn, alpha=2.0):
        Z, _ = integrate.quad(lambda x: ((1 - x**2) ** alpha) * math.exp(float(W_fn(np.array([[x]]))[0])), -1, 1, epsabs=1e-13, epsrel=1e-13, limit=200)
        num, _ = integrate.quad(lambda x: x * ((1 - x**2) ** alpha) * math.exp(float(W_fn(np.array([[x]]))[0])), -1, 1, epsabs=1e-13, epsrel=1e-13, limit=200)
        return num / Z

    true_ex1 = ref_ex(W_t1d_np, 2.0)
    true_ex2 = ref_ex(W_tmix_np, 2.0)

    rows = []

    # Test cases matching Experiment 6 + deg 16:
    cases = [
        ("1d_student_t3", W_t1d_np, W_t1d_iv, grad_W_t1d_iv, 2.0, 6, 8, true_ex1, 0.7, None),
        ("1d_student_t3", W_t1d_np, W_t1d_iv, grad_W_t1d_iv, 2.0, 8, 10, true_ex1, 0.7, 4.81),
        ("1d_bimodal_t3_mix", W_tmix_np, W_tmix_iv, grad_W_tmix_iv, 3.0, 10, 12, true_ex2, -0.2, None),
        ("1d_bimodal_t3_mix", W_tmix_np, W_tmix_iv, grad_W_tmix_iv, 3.0, 14, 14, true_ex2, -0.2, None),
        ("1d_bimodal_t3_mix", W_tmix_np, W_tmix_iv, grad_W_tmix_iv, 3.0, 16, 16, true_ex2, -0.2, None),
    ]

    for name, W_fn, W_iv, gW_iv, scale, deg_surr, order, true_ex, true_eu, true_eu2 in cases:
        W_cheb, W_mono = fit_chebyshev_1d_direct(W_fn, deg_surr)
        delta_w = certify_sup_norm_error(W_iv, gW_iv, W_mono, dim=1, n_subdiv=256)

        # (A) Monomial baseline: E[X] and E[U] (separate ratio)
        f_x_mono = monomial_poly(1, {0: 1}, coeff=1.0)
        bm_x = solve_dense_stein_sos(1, W_mono, f_x_mono, order=order, alphas_weight=[2])
        bm_x_tr = transfer_nonpoly_bound(bm_x, osc_f=2.0, delta_v=delta_w)
        try:
            m_u_lo, m_u_hi, m_u_t = certify_rational_unbounded_moment(
                1, W_mono, [2], coord=0, power=1, scale=scale, order=order, delta_w=delta_w
            )
            m_u_w = m_u_hi - m_u_lo
        except Exception as exc:
            m_u_lo, m_u_hi, m_u_w, m_u_t = float("nan"), float("nan"), float("nan"), float("nan")
            print(f"  [Monomial E[U] failed at deg={deg_surr}: {exc}]")

        # (B) Chebyshev basis: E[X]
        ch_x = solve_1d_cheb_stein_sos(W_cheb, {1: Fraction(1)}, order=order, alpha=Fraction(2))
        tanh_hi = _tanh_upper_exact(_to_fraction(delta_w) / 2)
        ch_x_lo = _fraction_to_float_down(ch_x["lo"]["gamma_q"] - ch_x["lo"]["res_l1_q"] - 2 * tanh_hi)
        ch_x_hi = _fraction_to_float_up(-ch_x["hi"]["gamma_q"] + ch_x["hi"]["res_l1_q"] + 2 * tanh_hi)
        assert ch_x_lo <= true_ex <= ch_x_hi, f"Cheb E[X] violation on {name} deg={deg_surr}"

        # (C) Chebyshev + Charnes-Cooper fractional SDP: E[U]
        cc_u = certify_1d_charnes_cooper_unbounded(W_cheb, Fraction(2), power=1, scale=scale, order=order, delta_w=delta_w)
        assert cc_u["cert_lo"] <= true_eu <= cc_u["cert_hi"], f"CC E[U] violation on {name} deg={deg_surr}"

        print(
            f"{name:18s} deg={deg_surr:2d} r={order:2d} (dW={delta_w:.4f}):\n"
            f"  E[X]:  Monomial w={bm_x_tr.width:.4f} (res={max(bm_x.residual_l1_lo, bm_x.residual_l1_hi):.1e}) "
            f"-> Cheb w={ch_x_hi - ch_x_lo:.4f} (res={float(max(ch_x['lo']['res_l1_q'], ch_x['hi']['res_l1_q'])):.1e})\n"
            f"  E[U]:  Mono-Sep w={m_u_w:.4f} [{m_u_lo:.4f}, {m_u_hi:.4f}] "
            f"-> Cheb-CC w={cc_u['width']:.4f} [{cc_u['cert_lo']:.4f}, {cc_u['cert_hi']:.4f}] "
            f"({m_u_w / cc_u['width']:.2f}x tighter, res={cc_u['max_res_l1']:.1e}, t={cc_u['time_sec']:.2f}s)"
        )

        rows.append({
            "target": name,
            "observable": "E[X]",
            "deg_surr": deg_surr,
            "order": order,
            "delta_w": delta_w,
            "mono_lo": bm_x_tr.cert_lo,
            "mono_hi": bm_x_tr.cert_hi,
            "mono_width": bm_x_tr.width,
            "mono_res_l1": max(bm_x.residual_l1_lo, bm_x.residual_l1_hi),
            "cheb_cc_lo": ch_x_lo,
            "cheb_cc_hi": ch_x_hi,
            "cheb_cc_width": ch_x_hi - ch_x_lo,
            "cheb_cc_res_l1": float(max(ch_x["lo"]["res_l1_q"], ch_x["hi"]["res_l1_q"])),
            "truth": true_ex,
            "improvement_ratio": bm_x_tr.width / (ch_x_hi - ch_x_lo),
            "time_sec": ch_x["time_sec"],
            "contains_truth": True,
        })
        rows.append({
            "target": name,
            "observable": "E[U] (raw)",
            "deg_surr": deg_surr,
            "order": order,
            "delta_w": delta_w,
            "mono_lo": m_u_lo,
            "mono_hi": m_u_hi,
            "mono_width": m_u_w,
            "mono_res_l1": float("nan"),
            "cheb_cc_lo": cc_u["cert_lo"],
            "cheb_cc_hi": cc_u["cert_hi"],
            "cheb_cc_width": cc_u["width"],
            "cheb_cc_res_l1": cc_u["max_res_l1"],
            "truth": true_eu,
            "improvement_ratio": m_u_w / cc_u["width"] if math.isfinite(m_u_w) else float("nan"),
            "time_sec": cc_u["time_sec"],
            "contains_truth": True,
        })

        if true_eu2 is not None:
            m_u2_lo, m_u2_hi, _ = certify_rational_unbounded_moment(
                1, W_mono, [2], coord=0, power=2, scale=scale, order=order, delta_w=delta_w
            )
            m_u2_w = m_u2_hi - m_u2_lo
            cc_u2 = certify_1d_charnes_cooper_unbounded(W_cheb, Fraction(2), power=2, scale=scale, order=order, delta_w=delta_w)
            assert cc_u2["cert_lo"] <= true_eu2 <= cc_u2["cert_hi"]
            print(
                f"  E[U^2]: Mono-Sep w={m_u2_w:.4f} [{m_u2_lo:.4f}, {m_u2_hi:.4f}] "
                f"-> Cheb-CC w={cc_u2['width']:.4f} [{cc_u2['cert_lo']:.4f}, {cc_u2['cert_hi']:.4f}] "
                f"({m_u2_w / cc_u2['width']:.2f}x tighter)"
            )
            rows.append({
                "target": name,
                "observable": "E[U^2] (raw)",
                "deg_surr": deg_surr,
                "order": order,
                "delta_w": delta_w,
                "mono_lo": m_u2_lo,
                "mono_hi": m_u2_hi,
                "mono_width": m_u2_w,
                "mono_res_l1": float("nan"),
                "cheb_cc_lo": cc_u2["cert_lo"],
                "cheb_cc_hi": cc_u2["cert_hi"],
                "cheb_cc_width": cc_u2["width"],
                "cheb_cc_res_l1": cc_u2["max_res_l1"],
                "truth": true_eu2,
                "improvement_ratio": m_u2_w / cc_u2["width"],
                "time_sec": cc_u2["time_sec"],
                "contains_truth": True,
            })

    out_csv = RESULTS_DIR / "exp_tier1_cheb_charnes_cooper.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    run_exp_cheb_and_cc()
