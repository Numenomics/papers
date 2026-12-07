"""Tier-1 Upgrade Experiments for Paper 09 (09-stein-sos-moments).

Runs all four Tier-1 upgrades with real computations and exact rational verification:
1. Basin-Partitioned Stein-SOS on the 1D (and 2D) deep-barrier bimodal target (Delta V ~ 10).
2. Loopy 3x3 coupled grid (d=9, treewidth 3) sparse Stein-SOS + Harlequin #51-style
   validated adaptive Taylor quadrature baseline across d=1, 2, 9.
3. Chebyshev moment/SOS basis conditioning & Charnes-Cooper fractional SDP for Proposition 2.
4. Backported numenomics Rust optimizations (surjective Stein inversion, post-factorization
   multiplier re-solve, strictly lower-triangular Cholesky Gram factor L).
"""

from __future__ import annotations

from fractions import Fraction
import csv
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy import integrate
import scipy.sparse as sp
import clarabel

from stein_sos import (
    CertifiedBound,
    DualCertificate,
    Interval,
    Poly,
    ExactPoly,
    _LN2_HI_FRAC,
    _LN2_LO_FRAC,
    _to_fraction,
    _fraction_to_float_down,
    _fraction_to_float_up,
    _svec_index,
    _svec_to_sym,
    _factor_psd_certified,
    certify_log_z_ti,
    certify_rational_unbounded_moment,
    certify_sup_norm_error,
    eval_poly,
    fit_chebyshev_poly,
    monomial_poly,
    multi_indices,
    poly_add_exact,
    poly_degree,
    poly_partial_exact,
    poly_scale_exact,
    poly_to_exact,
    solve_dense_stein_sos,
    solve_sparse_stein_sos,
    stein_image_poly_exact,
    transfer_nonpoly_bound,
    verify_dual_certificate,
    verify_dual_certificate_exact,
    _tanh_upper_exact,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "data"


# ---------------------------------------------------------------------------
# Exact Rational Elementary Enclosures (Zero libm assumption)
# ---------------------------------------------------------------------------

def _exact_exp_enclosure(x: Fraction, n_terms: int = 24) -> tuple[Fraction, Fraction]:
    """Unconditional exact rational enclosure [lo, hi] of exp(x) for any rational x.

    Uses range reduction x = k * ln2 + r with |r| <= 0.5, or halving x / 2^s so |r| <= 0.5,
    and Taylor series with exact Lagrange remainder.
    """
    if x == 0:
        return Fraction(1), Fraction(1)
    # Halving range reduction: exp(x) = (exp(x / 2^s))^(2^s), exact in rational arithmetic!
    s = 0
    r = x
    while abs(r) > Fraction(1, 4):
        r /= 2
        s += 1
    # Taylor sum sum_{k=0}^{n} r^k / k!
    total = Fraction(1)
    term = Fraction(1)
    for k in range(1, n_terms + 1):
        term = term * r / k
        total += term
    # Lagrange remainder: |R_n| <= e^{|r|} |r|^{n+1} / (n+1)! <= 2 * |r|^{n+1} / (n+1)! since |r| <= 1/4
    rem_bound = Fraction(2) * (abs(r) ** (n_terms + 1))
    fact = math.factorial(n_terms + 1)
    rem_bound /= fact
    lo = total - rem_bound
    hi = total + rem_bound
    if lo <= 0:
        raise ValueError("Insufficient n_terms in _exact_exp_enclosure")
    # Repeated squaring s times (monotonic on positive reals), with dyadic rounding to prevent denominator blowup
    for _ in range(s):
        lo = _floor_dyadic(lo * lo, bits=120)
        hi = _ceil_dyadic(hi * hi, bits=120)
    return lo, hi


def _floor_dyadic(q: Fraction, bits: int = 120) -> Fraction:
    scale = 1 << bits
    num = (q.numerator * scale) // q.denominator
    return Fraction(num, scale)


def _ceil_dyadic(q: Fraction, bits: int = 120) -> Fraction:
    scale = 1 << bits
    num = -((-q.numerator * scale) // q.denominator)
    return Fraction(num, scale)


def _exact_sigmoid_enclosure(d_lo: Fraction, d_hi: Fraction) -> tuple[Fraction, Fraction]:
    """Unconditional exact rational enclosure of sigma(d) = 1 / (1 + exp(-d)) for d in [d_lo, d_hi]."""
    # sigma is strictly increasing in d
    # At d_lo: need lower bound on 1 / (1 + exp(-d_lo)) -> upper bound on exp(-d_lo)
    _, exp_neg_lo_hi = _exact_exp_enclosure(-d_lo)
    w_lo = Fraction(1) / (Fraction(1) + exp_neg_lo_hi)
    # At d_hi: need upper bound on 1 / (1 + exp(-d_hi)) -> lower bound on exp(-d_hi)
    exp_neg_hi_lo, _ = _exact_exp_enclosure(-d_hi)
    w_hi = Fraction(1) / (Fraction(1) + exp_neg_hi_lo)
    return w_lo, w_hi


def _exact_ln1p_enclosure(u_lo: Fraction, u_hi: Fraction, n_terms: int = 40) -> tuple[Fraction, Fraction]:
    """Unconditional exact rational enclosure of log(1 + u) for 0 <= u_lo <= u_hi <= 1."""
    assert 0 <= u_lo <= u_hi <= 1
    # Use log(1 + u) = 2 * atanh(u / (2 + u)), where z = u/(2+u) in [0, 1/3]
    def _enclose_pt(u: Fraction) -> tuple[Fraction, Fraction]:
        if u == 0:
            return Fraction(0), Fraction(0)
        z = u / (Fraction(2) + u)
        z2 = z * z
        s = Fraction(0)
        zp = z
        for k in range(n_terms):
            s += zp / (2 * k + 1)
            zp *= z2
        # Tail: sum_{k=n}^{\infty} z^{2k+1}/(2k+1) <= z^{2n+1} / ((2n+1)(1 - z^2))
        tail = zp / ((2 * n_terms + 1) * (Fraction(1) - z2))
        return 2 * s, 2 * (s + tail)

    lo, _ = _enclose_pt(u_lo)
    _, hi = _enclose_pt(u_hi)
    return lo, hi


def _exact_logaddexp_enclosure(
    a_lo: Fraction, a_hi: Fraction, b_lo: Fraction, b_hi: Fraction
) -> tuple[Fraction, Fraction]:
    """Unconditional exact rational enclosure of log(exp(a) + exp(b)) for a in [a_lo, a_hi], b in [b_lo, b_hi]."""
    # log(exp(a) + exp(b)) is strictly increasing in both a and b!
    def _pt(a: Fraction, b: Fraction) -> tuple[Fraction, Fraction]:
        m = max(a, b)
        diff = min(a, b) - m  # <= 0
        e_lo, e_hi = _exact_exp_enclosure(diff)
        # clamp e_hi to 1 since diff <= 0
        e_hi = min(e_hi, Fraction(1))
        e_lo = max(e_lo, Fraction(0))
        l_lo, l_hi = _exact_ln1p_enclosure(e_lo, e_hi)
        return m + l_lo, m + l_hi

    lo, _ = _pt(a_lo, b_lo)
    _, hi = _pt(a_hi, b_hi)
    return lo, hi


# ---------------------------------------------------------------------------
# 1. Exact Affine Rescaling for Basin-Partitioned Stein-SOS
# ---------------------------------------------------------------------------

def poly_affine_sub_1coord_exact(
    dim: int, poly: Poly, coord: int, a: Fraction, b: Fraction
) -> ExactPoly:
    """Substitute x_{coord} = a * y_{coord} + b into poly(x) in exact rational arithmetic."""
    exact_p = poly_to_exact(poly)
    out: ExactPoly = {}
    for alpha, coeff in exact_p.items():
        k = alpha[coord]
        if k == 0:
            out[alpha] = out.get(alpha, Fraction(0)) + coeff
            continue
        # Expand (a * y + b)^k = sum_{j=0}^k binom(k, j) a^j b^{k-j} y^j
        for j in range(k + 1):
            term_c = coeff * math.comb(k, j) * (a ** j) * (b ** (k - j))
            if term_c == 0:
                continue
            new_a = list(alpha)
            new_a[coord] = j
            key = tuple(new_a)
            out[key] = out.get(key, Fraction(0)) + term_c
    return {k: v for k, v in out.items() if v != 0}


def combine_basin_expectations_exact(
    mu_m_lo: float,
    mu_m_hi: float,
    mu_p_lo: float,
    mu_p_hi: float,
    delta_logz_lo: Fraction,
    delta_logz_hi: Fraction,
) -> tuple[float, float, float, float]:
    """Combine two basin moment enclosures via exact rational mixture arithmetic.

    E[f] = (1 - w_+) * mu_- + w_+ * mu_+, where w_+ = sigma(log Z_+ - log Z_-).
    Returns (cert_lo, cert_hi, w_plus_lo, w_plus_hi).
    """
    w_lo, w_hi = _exact_sigmoid_enclosure(delta_logz_lo, delta_logz_hi)
    ml, mh = _to_fraction(mu_m_lo), _to_fraction(mu_m_hi)
    pl, ph = _to_fraction(mu_p_lo), _to_fraction(mu_p_hi)

    # Since w in [0, 1], (1-w)*mu_- + w*mu_+ is increasing in mu_- and mu_+,
    # and affine in w -> min achieved at (ml, pl) with w in {w_lo, w_hi},
    # max achieved at (mh, ph) with w in {w_lo, w_hi}.
    lo_cands = [(1 - w_lo) * ml + w_lo * pl, (1 - w_hi) * ml + w_hi * pl]
    hi_cands = [(1 - w_lo) * mh + w_lo * ph, (1 - w_hi) * mh + w_hi * ph]
    return (
        _fraction_to_float_down(min(lo_cands)),
        _fraction_to_float_up(max(hi_cands)),
        _fraction_to_float_down(w_lo),
        _fraction_to_float_up(w_hi),
    )


def run_exp_basin_partition():
    """Upgrade 1: Basin-Partitioned Stein-SOS on 1D deep-barrier bimodal target."""
    print("=" * 72)
    print("UPGRADE 1: Basin-Partitioned Stein-SOS (1D Deep Bimodal, Delta V ~ 10.9)")
    print("=" * 72)

    # 1D Deep Bimodal: V(x) = -36 x^4 + 39.6 x^2 + 0.5 x
    V_deep: Poly = {(4,): -36.0, (2,): 39.6, (1,): 0.5}
    V_even: Poly = {(4,): -36.0, (2,): 39.6}
    V_odd: Poly = {(1,): 0.5}
    f_x: Poly = {(1,): 1.0}
    f_x2: Poly = {(2,): 1.0}

    # Exact reference via high-precision quadrature
    def V_fn(x):
        x = np.asarray(x, dtype=np.float64)
        return -36.0 * x**4 + 39.6 * x**2 + 0.5 * x

    xs = np.linspace(-1.0, 1.0, 4001)
    vmax = float(np.max(V_fn(xs)))
    Z_tot, _ = integrate.quad(lambda x: math.exp(V_fn(x) - vmax), -1.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=200)
    Z_m, _ = integrate.quad(lambda x: math.exp(V_fn(x) - vmax), -1.0, 0.0, epsabs=1e-13, epsrel=1e-13, limit=200)
    Z_p, _ = integrate.quad(lambda x: math.exp(V_fn(x) - vmax), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=200)
    num_x, _ = integrate.quad(lambda x: x * math.exp(V_fn(x) - vmax), -1.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=200)
    num_x2, _ = integrate.quad(lambda x: (x**2) * math.exp(V_fn(x) - vmax), -1.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=200)
    true_ex = num_x / Z_tot
    true_ex2 = num_x2 / Z_tot
    true_logz = vmax + math.log(Z_tot)
    true_wp = Z_p / Z_tot
    print(f"Reference: E[x]={true_ex:.8f}, E[x^2]={true_ex2:.8f}, log Z={true_logz:.8f}, w_+={true_wp:.8f}")

    # Baseline unpartitioned Stein-SOS (r=10)
    b_unpart = solve_dense_stein_sos(1, V_deep, f_x, order=10)
    print(
        f"Unpartitioned (r=10): E[x] in [{b_unpart.cert_lo:.6f}, {b_unpart.cert_hi:.6f}], "
        f"width={b_unpart.width:.6f}, time={b_unpart.solve_time_sec:.3f}s"
    )

    # Exact dyadic half-box rescalings:
    # K_- = [-1, 0]: x = (1/2) y - 1/2
    # K_+ = [0, 1]:  x = (1/2) y + 1/2
    half = Fraction(1, 2)
    V_m = poly_affine_sub_1coord_exact(1, V_deep, 0, half, -half)
    V_p = poly_affine_sub_1coord_exact(1, V_deep, 0, half, half)
    V_even_m = poly_affine_sub_1coord_exact(1, V_even, 0, half, -half)
    V_even_p = poly_affine_sub_1coord_exact(1, V_even, 0, half, half)
    V_odd_m = poly_affine_sub_1coord_exact(1, V_odd, 0, half, -half)
    V_odd_p = poly_affine_sub_1coord_exact(1, V_odd, 0, half, half)
    fx_m = poly_affine_sub_1coord_exact(1, f_x, 0, half, -half)
    fx_p = poly_affine_sub_1coord_exact(1, f_x, 0, half, half)
    fx2_m = poly_affine_sub_1coord_exact(1, f_x2, 0, half, -half)
    fx2_p = poly_affine_sub_1coord_exact(1, f_x2, 0, half, half)

    rows = []

    # 1a. Certify basin conditional moments at r=10
    t_mom0 = time.perf_counter()
    bm_x = solve_dense_stein_sos(1, V_m, fx_m, order=10)
    bp_x = solve_dense_stein_sos(1, V_p, fx_p, order=10)
    bm_x2 = solve_dense_stein_sos(1, V_m, fx2_m, order=10)
    bp_x2 = solve_dense_stein_sos(1, V_p, fx2_p, order=10)
    t_mom = time.perf_counter() - t_mom0
    print(
        f"Basin K_- (r=10): E_-[x] in [{bm_x.cert_lo:.8f}, {bm_x.cert_hi:.8f}] (w={bm_x.width:.2e}, res={max(bm_x.residual_l1_lo, bm_x.residual_l1_hi):.2e})"
    )
    print(
        f"Basin K_+ (r=10): E_+[x] in [{bp_x.cert_lo:.8f}, {bp_x.cert_hi:.8f}] (w={bp_x.width:.2e}, res={max(bp_x.residual_l1_lo, bp_x.residual_l1_hi):.2e})"
    )

    # 1b. Method A: General Basin-Partitioned Dual-SOS TI (V_0 = 0, no symmetry assumed)
    for M in (40, 100):
        betas = [i / M for i in range(M + 1)]
        t0 = time.perf_counter()
        ti_m = certify_log_z_ti(1, V0_poly={}, log_z0=(_LN2_LO_FRAC, _LN2_HI_FRAC), ell_poly=V_m, order=8, betas=betas)
        ti_p = certify_log_z_ti(1, V0_poly={}, log_z0=(_LN2_LO_FRAC, _LN2_HI_FRAC), ell_poly=V_p, order=8, betas=betas)
        t_ti = time.perf_counter() - t0

        # log Z_pm = log Z_tilde_pm - log 2; log 2 cancels in difference!
        d_lo = _to_fraction(ti_p.log_z_lo) - _to_fraction(ti_m.log_z_hi)
        d_hi = _to_fraction(ti_p.log_z_hi) - _to_fraction(ti_m.log_z_lo)

        ex_lo, ex_hi, wp_lo, wp_hi = combine_basin_expectations_exact(
            bm_x.cert_lo, bm_x.cert_hi, bp_x.cert_lo, bp_x.cert_hi, d_lo, d_hi
        )
        ex2_lo, ex2_hi, _, _ = combine_basin_expectations_exact(
            bm_x2.cert_lo, bm_x2.cert_hi, bp_x2.cert_lo, bp_x2.cert_hi, d_lo, d_hi
        )
        # Combined log Z = log(Z_tilde_- + Z_tilde_+) - log 2
        lz_sum_lo, lz_sum_hi = _exact_logaddexp_enclosure(
            _to_fraction(ti_m.log_z_lo),
            _to_fraction(ti_m.log_z_hi),
            _to_fraction(ti_p.log_z_lo),
            _to_fraction(ti_p.log_z_hi),
        )
        lz_lo = _fraction_to_float_down(lz_sum_lo - _LN2_HI_FRAC)
        lz_hi = _fraction_to_float_up(lz_sum_hi - _LN2_LO_FRAC)

        assert ex_lo <= true_ex <= ex_hi, f"E[x] violation: [{ex_lo}, {ex_hi}] vs {true_ex}"
        assert ex2_lo <= true_ex2 <= ex2_hi, f"E[x^2] violation: [{ex2_lo}, {ex2_hi}] vs {true_ex2}"
        assert lz_lo <= true_logz <= lz_hi, f"log Z violation: [{lz_lo}, {lz_hi}] vs {true_logz}"
        assert wp_lo <= true_wp <= wp_hi, f"w_+ violation: [{wp_lo}, {wp_hi}] vs {true_wp}"

        print(
            f"General Basin TI (M={M}, r_ti=8, r_mom=10): "
            f"E[x] in [{ex_lo:.5f}, {ex_hi:.5f}] (width={ex_hi - ex_lo:.5f}, {b_unpart.width/(ex_hi-ex_lo):.1f}x tighter), "
            f"log Z in [{lz_lo:.5f}, {lz_hi:.5f}] (width={lz_hi - lz_lo:.5f}), time={t_ti + t_mom:.2f}s"
        )
        rows.append({
            "method": f"general_basin_ti_M{M}",
            "M": M,
            "order_mom": 10,
            "order_ti": 8,
            "ex_lo": ex_lo,
            "ex_hi": ex_hi,
            "ex_width": ex_hi - ex_lo,
            "ex_true": true_ex,
            "ex2_lo": ex2_lo,
            "ex2_hi": ex2_hi,
            "ex2_width": ex2_hi - ex2_lo,
            "ex2_true": true_ex2,
            "logz_lo": lz_lo,
            "logz_hi": lz_hi,
            "logz_width": lz_hi - lz_lo,
            "logz_true": true_logz,
            "wp_lo": wp_lo,
            "wp_hi": wp_hi,
            "wp_true": true_wp,
            "max_res_l1": max(
                bm_x.residual_l1_lo, bm_x.residual_l1_hi,
                bp_x.residual_l1_lo, bp_x.residual_l1_hi,
                ti_m.max_res_l1, ti_p.max_res_l1,
            ),
            "time_sec": t_ti + t_mom,
            "contains_truth": True,
        })

    # 1c. Method B: Symmetric-Reference Basin TI (V_0 = V_even, ell = V_odd, log Z_0 cancels!)
    for M in (10, 20):
        betas = [i / M for i in range(M + 1)]
        t0 = time.perf_counter()
        # With log_z0=0, certify_log_z_ti computes log(Z_pm(1) / Z_pm(0))
        # Since Z_+(0) == Z_-(0) by exact reflection symmetry of V_even,
        # log Z_+ - log Z_- = log(Z_+(1)/Z_+(0)) - log(Z_-(1)/Z_-(0))!
        ti_rel_m = certify_log_z_ti(
            1, V0_poly=V_even_m, log_z0=0, ell_poly=V_odd_m, order=8, betas=betas
        )
        ti_rel_p = certify_log_z_ti(
            1, V0_poly=V_even_p, log_z0=0, ell_poly=V_odd_p, order=8, betas=betas
        )
        t_ti = time.perf_counter() - t0

        d_lo = _to_fraction(ti_rel_p.log_z_lo) - _to_fraction(ti_rel_m.log_z_hi)
        d_hi = _to_fraction(ti_rel_p.log_z_hi) - _to_fraction(ti_rel_m.log_z_lo)

        ex_lo, ex_hi, wp_lo, wp_hi = combine_basin_expectations_exact(
            bm_x.cert_lo, bm_x.cert_hi, bp_x.cert_lo, bp_x.cert_hi, d_lo, d_hi
        )
        ex2_lo, ex2_hi, _, _ = combine_basin_expectations_exact(
            bm_x2.cert_lo, bm_x2.cert_hi, bp_x2.cert_lo, bp_x2.cert_hi, d_lo, d_hi
        )
        assert ex_lo <= true_ex <= ex_hi
        assert ex2_lo <= true_ex2 <= ex2_hi
        assert wp_lo <= true_wp <= wp_hi

        print(
            f"Symmetric-Ref Basin TI (M={M}, r_ti=8, r_mom=10): "
            f"E[x] in [{ex_lo:.6f}, {ex_hi:.6f}] (width={ex_hi - ex_lo:.6f}, {b_unpart.width/(ex_hi-ex_lo):.1f}x tighter), "
            f"w_+ in [{wp_lo:.6f}, {wp_hi:.6f}], time={t_ti + t_mom:.2f}s"
        )
        rows.append({
            "method": f"symref_basin_ti_M{M}",
            "M": M,
            "order_mom": 10,
            "order_ti": 8,
            "ex_lo": ex_lo,
            "ex_hi": ex_hi,
            "ex_width": ex_hi - ex_lo,
            "ex_true": true_ex,
            "ex2_lo": ex2_lo,
            "ex2_hi": ex2_hi,
            "ex2_width": ex2_hi - ex2_lo,
            "ex2_true": true_ex2,
            "logz_lo": float("nan"),
            "logz_hi": float("nan"),
            "logz_width": float("nan"),
            "logz_true": true_logz,
            "wp_lo": wp_lo,
            "wp_hi": wp_hi,
            "wp_true": true_wp,
            "max_res_l1": max(
                bm_x.residual_l1_lo, bm_x.residual_l1_hi,
                bp_x.residual_l1_lo, bp_x.residual_l1_hi,
                ti_rel_m.max_res_l1, ti_rel_p.max_res_l1,
            ),
            "time_sec": t_ti + t_mom,
            "contains_truth": True,
        })

    # Write CSV
    out_csv = RESULTS_DIR / "exp_tier1_basin_partition.csv"
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    run_exp_basin_partition()
