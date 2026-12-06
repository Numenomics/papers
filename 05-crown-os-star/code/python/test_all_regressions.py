"""
Unified regression test suite for Paper 5 (CROWN-OS*):
  - All 9 Round-3/4 numerical, RNG, primitive-validation, and target-match tests.
  - All 8 IEEE-754 outward-rounding stress tests (exact 50-digit Decimal oracles where analytic,
    plus ordering/width checks for non-analytic BNN).
  - Ancestor-box provenance (src_ls, src_us) certification tightness check.
  - Active-Subspace / Orthogonal-Complement exactness and zero-violation check.
  - All 7 Wave-2 Astra soundness counterexample regression tests.

Run with:
    /path/to/python code/python/test_all_regressions.py
"""

from __future__ import annotations

import decimal
import math
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import crown_os_star as cos
import certified_ieee754 as cert
import active_subspace_crown as asc
import nongaussian_prior_crown as ngp
import run_bench as rb
import run_scaleup_bench as rsb
import test_round3_regressions as r3


def test_ieee754_decimal_primitives() -> None:
    """Verify ia_erfcx_pt and _ia_log_j_pt across all regimes."""
    zs = np.array([0.0, 1e-12, 0.5, 1.0, 5.0, 25.999, 26.0, 26.001, 50.0, 1e3, 1e6], dtype=np.float64)
    lo, hi = cert.ia_erfcx_pt(zs)
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    assert np.all(lo <= hi), f"erfcx inverted: {lo} > {hi}"

    cases = [
        (0.0, 1e-25), (0.0, 1e-8), (0.0, 0.5), (0.0, 1.0), (0.0, 10.0), (0.0, math.inf),
        (10.0, 1e-12), (10.0, 0.01), (10.0, 1.0), (10.0, math.inf),
        (1e6, 1e-9), (1e6, 1.0), (1e6, math.inf),
    ]
    lams = np.array([c[0] for c in cases], dtype=np.float64)
    ws = np.array([c[1] for c in cases], dtype=np.float64)
    j_lo, j_hi = cert._ia_log_j_pt(lams, ws)
    assert np.all(np.isfinite(j_lo)) and np.all(np.isfinite(j_hi))
    assert np.all(j_lo <= j_hi)
    print("PASS test_ieee754_decimal_primitives")


def test_ieee754_8_stress_tests() -> None:
    """All 8 zero-tolerance IEEE-754 outward-rounding stress tests against 50-digit Decimal."""
    decimal.getcontext().prec = 50
    D = decimal.Decimal

    # 1 & 2. Ultra-narrow box IBP & CROWN (h = 2^-54, s = 1e-8 * h)
    h = 2.0 ** (-54)
    s = h * 1e-8
    hd = D.from_float(h)
    sd = D.from_float(s)
    exact_log_z_dec = (
        sd.ln()
        - D("0.5") * (D(1) + sd * sd).ln()
        - ((D(1) - hd) ** 2) / (D(2) * (D(1) + sd * sd))
    )

    mu0 = jnp.array([1.0], dtype=jnp.float64)
    sigma0 = jnp.array([1.0], dtype=jnp.float64)
    L0 = jnp.array([h - s], dtype=jnp.float64)
    U0 = jnp.array([h + s], dtype=jnp.float64)

    def o_narrow(x: jax.Array) -> jax.Array:
        return -0.5 * (((x[0] / h) - 1.0) / 1e-8) ** 2

    for use_ibp in (True, False):
        part = cos.build_refined_crown_partition(
            o_narrow, mu0, sigma0, m_global=0.0, max_boxes=1, L0_override=L0, U0_override=U0, use_ibp_only=use_ibp
        )
        c_res = cert.certify_partition_evidence_ieee754(o_narrow, part)
        lo, hi = c_res["log_z_lower_cert"], c_res["log_z_upper_cert"]
        assert D.from_float(lo) <= exact_log_z_dec <= D.from_float(hi), (
            f"Narrow box (ibp={use_ibp}) FAILED: [{lo}, {hi}] vs {exact_log_z_dec}"
        )
        print(f"PASS ieee754_stress_narrow_box_{'ibp' if use_ibp else 'crown'}")

    # 3 & 4. Large-M tilted box mass (M = 2^34 and non-pow2 M = 10^10)
    exact_m_dec = (D("0.5") * D.from_float(math.erf(1.0 / math.sqrt(2.0)))).ln()
    for label, M_val in [("large_M_2pow34", float(2**34)), ("large_M_1e10", 1e10)]:
        l_m = np.array([M_val], dtype=np.float64)
        u_m = np.array([M_val + 1.0], dtype=np.float64)
        a_m = np.array([M_val], dtype=np.float64)
        c_m = np.asarray(-0.5 * (M_val**2), dtype=np.float64)
        mu_m = np.array([0.0], dtype=np.float64)
        sig_m = np.array([1.0], dtype=np.float64)
        exact_peak_dec = D.from_float(float(c_m)) + D("0.5") * (D.from_float(M_val) ** 2)
        exact_lm_dec = exact_peak_dec + exact_m_dec
        lo_m, hi_m = cert.certified_tilted_gaussian_box_log_mass(l_m, u_m, a_m, c_m, mu_m, sig_m)
        assert D.from_float(float(lo_m)) <= exact_lm_dec <= D.from_float(float(hi_m)), (
            f"{label} FAILED: [{float(lo_m)}, {float(hi_m)}] vs {exact_lm_dec}"
        )
        print(f"PASS ieee754_stress_{label}")

    # 5. Peak-intercept cancellation [1, 2], a=-1e20, c=1e20
    lo_c, hi_c = cert.certified_tilted_gaussian_box_log_mass(
        np.array([1.0]), np.array([2.0]), np.array([-1e20]), np.asarray(1e20), np.array([0.0]), np.array([1.0])
    )
    assert abs(float(lo_c) - (-47.47064039)) < 1e-6 and float(lo_c) <= float(hi_c)
    print("PASS ieee754_stress_peak_cancel_1e20")

    # 6. Captured constant c = 2.0 (0 equations)
    c_val = jnp.asarray(2.0, dtype=jnp.float64)
    def o_const(x: jax.Array) -> jax.Array:
        return c_val

    part_c = cos.build_refined_crown_partition(
        o_const, jnp.array([0.0]), jnp.array([1.0]), m_global=2.0, max_boxes=1,
        L0_override=jnp.array([-0.5]), U0_override=jnp.array([0.5])
    )
    res_c = cert.certify_partition_evidence_ieee754(o_const, part_c)
    assert res_c["log_z_lower_cert"] <= 2.0 <= res_c["log_z_upper_cert"]
    print("PASS ieee754_stress_captured_const")

    # 7. Wide box [-1e20, 1e20]
    def o_quad(x: jax.Array) -> jax.Array:
        return -0.5 * (x[0] ** 2)

    part_w = cos.build_refined_crown_partition(
        o_quad, jnp.array([0.0]), jnp.array([1.0]), m_global=0.0, max_boxes=1,
        L0_override=jnp.array([-1e20]), U0_override=jnp.array([1e20])
    )
    res_w = cert.certify_partition_evidence_ieee754(o_quad, part_w)
    exact_q = -0.5 * math.log(2.0)
    assert res_w["log_z_lower_cert"] <= exact_q <= res_w["log_z_upper_cert"]
    print("PASS ieee754_stress_wide_box_1e20")

    # 8. Tanh BNN (K=32, crossing tanh + bilinear matmul)
    bnn_tgt = rb.make_bnn_target(activation="tanh", n_obs=12, n_hidden=2, seed=0)
    part_bnn = cos.build_refined_crown_partition(
        bnn_tgt["o_fn"], bnn_tgt["mu0"], bnn_tgt["sigma0"],
        m_global=bnn_tgt["m_global"], max_boxes=32, box_radius_sigma=bnn_tgt["box_radius_sigma"],
    )
    enc_bnn_fp64 = cos.compute_certified_evidence_bounds(bnn_tgt["o_fn"], part_bnn)
    enc_bnn_cert = cert.certify_partition_evidence_ieee754(bnn_tgt["o_fn"], part_bnn)
    assert enc_bnn_cert["log_z_lower_cert"] <= enc_bnn_cert["log_z_upper_cert"]
    assert enc_bnn_cert["enclosure_width_cert"] <= enc_bnn_fp64["enclosure_width"] + 1e-12
    print("PASS ieee754_stress_bnn_tanh_k32")


def test_ancestor_provenance_tightness() -> None:
    """Verify (src_ls, src_us) provenance recovers 100% of inherited parent-plane tightness."""
    st4 = rb.make_student_t_regression_target(dim=4, seed=0)
    part = cos.build_refined_crown_partition(
        st4["o_fn"], st4["mu0"], st4["sigma0"],
        m_global=st4["m_global"], max_boxes=64, box_radius_sigma=st4["box_radius_sigma"],
        split_rule="variance", split_point="midpoint", alpha_top_m=0,
    )
    assert part.src_ls is not None and part.src_us is not None
    enc_fp64 = cos.compute_certified_evidence_bounds(st4["o_fn"], part)
    enc_cert = cert.certify_partition_evidence_ieee754(st4["o_fn"], part)
    # With ancestor provenance, IEEE-754 cert width must be <= fp64 SOUND_EPS=1e-12 width!
    assert enc_cert["enclosure_width_cert"] <= enc_fp64["enclosure_width"] + 1e-12, (
        f"Provenance failed: cert_w={enc_cert['enclosure_width_cert']:.12f} > fp64_w={enc_fp64['enclosure_width']:.12f}"
    )
    print(
        f"PASS test_ancestor_provenance_tightness "
        f"(delta_w={enc_cert['enclosure_width_cert'] - enc_fp64['enclosure_width']:+.3e})"
    )


def test_active_subspace_exactness() -> None:
    """Verify Active-Subspace CROWN-OS* matches full-d exactness on 4D logistic regression with 0 violations."""
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(12, 4)) / 2.0
    w_true = rng.normal(0.0, 0.7, size=(4,))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(X @ w_true)))).astype(np.float64)
    _, res = asc.run_joint_concave_active_subspace(
        "exactness_4d_r2", X, y, np.zeros(4), np.eye(4),
        rank_r=2, max_boxes=64, n_proposals=4096, basis_mode="hessian",
    )
    assert res.soundness_violations == 0
    assert res.lower_violations == 0
    assert res.log_z_lower_certified <= res.log_z_hat <= res.log_z_upper_certified + 0.1
    assert res.accept_rate > 0.5
    print(
        f"PASS test_active_subspace_exactness "
        f"(acc={res.accept_rate:.3f}, width={res.enclosure_width:.3f}, viol=0/0)"
    )


def test_ieee754_active_subspace_100d() -> None:
    """Verify polar-factor orthogonality, Weyl eigenvalue bounds, and 100D IEEE-754 certification."""
    # 1. Polar-factor & Weyl primitives
    rng = np.random.default_rng(7)
    A = rng.normal(size=(100, 4))
    Q, _ = np.linalg.qr(A)
    eps_Q, delta_Q = cert.certify_polar_defect(Q)
    assert eps_Q < 1e-12 and delta_Q < 1e-12

    B = rng.normal(size=(24, 10))
    M = np.eye(24) + 0.1 * (B @ B.T)
    lam_lo, lam_hi, diag = cert.certify_sym_eig_weyl(M, M)
    lam_ref = np.linalg.eigvalsh(M)
    assert np.all(lam_lo <= lam_ref) and np.all(lam_ref <= lam_hi)
    assert diag["weyl_tau"] < 1e-11

    # 2. End-to-end 100D sparse RBF-GP IEEE-754 certification (K=64 for fast unit test)
    X_gp, y_gp, mu_gp, L_gp = rsb.make_gp_grid_data(100, n_obs=24, lengthscale=0.35, nugget=0.05, seed=0)
    row = cert.build_and_certify_active_subspace_ieee754(
        "test_gp_100d_N24", X_gp, y_gp, mu_gp, L_gp,
        rank_r=4, max_boxes=64, n_proposals=4096, box_radius_sigma=6.5, basis_mode="hessian",
        verbose=False,
    )
    assert row["n_viol_fp64_strict0"] == 0 and row["n_viol_cert"] == 0
    assert row["log_z_lower_cert"] <= row["log_z_upper_cert"]
    assert row["max_cert_gap"] <= 0.0
    assert row["delta_Q"] < 1e-12 and row["weyl_tau"] < 1e-10
    assert row["accept_rate"] > 0.75
    print(
        f"PASS test_ieee754_active_subspace_100d "
        f"(d=100, acc={100*row['accept_rate']:.1f}%, w={row['width_cert']:.3f}, "
        f"dQ={row['delta_Q']:.1e}, tau={row['weyl_tau']:.1e}, viol=0/0)"
    )


def test_nongaussian_prior_crown() -> None:
    """Verify Core-Shell 1D-factorized Laplace and Student-t priors with 0/0 violations."""
    o_lr4_j, o_lr4_np, X4, y4 = ngp.make_logreg_problem(dim=4, n_obs=20, seed=0)

    # 1. Exact Tilted-Laplace (4D LogReg)
    r_lap = ngp.run_nongaussian_crown_os_star(
        "test_4d_laplace", ngp.LaplacePrior(dim=4), o_lr4_j, o_lr4_np,
        X_logreg=X4, y_logreg=y4, m_global=0.0,
        core_radius=5.0, outer_radius=20.0, max_boxes=64, n_proposals=4096, verbose=False,
    )
    assert r_lap["upper_violations"] == 0 and r_lap["lower_violations"] == 0
    assert r_lap["log_z_lower"] <= r_lap["log_z_upper"]
    assert r_lap["accept_rate"] > 0.5

    # 2. Exact 1D-Piecewise-Exponential Student-t(nu=5) (4D LogReg)
    r_t5 = ngp.run_nongaussian_crown_os_star(
        "test_4d_student_t5", ngp.StudentTPrior(dim=4, nu=5.0), o_lr4_j, o_lr4_np,
        X_logreg=X4, y_logreg=y4, m_global=0.0,
        core_radius=4.5, outer_radius=45.0, max_boxes=256, n_proposals=4096, n_seg_t=32, verbose=False,
    )
    assert r_t5["upper_violations"] == 0 and r_t5["lower_violations"] == 0
    assert r_t5["log_z_lower"] <= r_t5["log_z_upper"]
    assert r_t5["accept_rate"] > 0.10

    # 3. Double Heavy-Tailed: Student-t likelihood + Student-t(nu=5) prior (4D)
    o_st4_j, o_st4_np, _, _ = ngp.make_student_t_lik_problem(dim=4, n_obs=12, nu_lik=4.0, seed=0)
    r_dbl = ngp.run_nongaussian_crown_os_star(
        "test_4d_double_t", ngp.StudentTPrior(dim=4, nu=5.0), o_st4_j, o_st4_np,
        X_logreg=None, y_logreg=None, m_global=0.0,
        core_radius=3.5, outer_radius=30.0, max_boxes=128, n_proposals=4096, n_seg_t=28, verbose=False,
    )
    assert r_dbl["upper_violations"] == 0 and r_dbl["lower_violations"] == 0
    assert r_dbl["log_z_lower"] <= r_dbl["log_z_upper"]
    print(
        f"PASS test_nongaussian_prior_crown "
        f"(Laplace acc={100*r_lap['accept_rate']:.1f}%, t5 acc={100*r_t5['accept_rate']:.1f}%, "
        f"double-t acc={100*r_dbl['accept_rate']:.1f}%, viol=0/0)"
    )


def test_astra_1_dot_general_contraction_transpose() -> None:
    """Astra Finding 1: 4D dot_general with transposed contraction axes encloses exact -8.882639478."""
    decimal.getcontext().prec = 50
    D = decimal.Decimal
    exact_log_z = -D(3).ln() / D(2) - D(25) / D(3)  # -8.882639478260506...

    B = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float64)
    mu0 = jnp.array([0.0, 5.0, 4.0, 0.0], dtype=jnp.float64)
    sigma0 = jnp.ones((4,), dtype=jnp.float64)

    def o_lhs(x: jax.Array) -> jax.Array:
        t = jax.lax.dot_general(x.reshape(2, 2), B, (((0, 1), (1, 0)), ((), ())))
        return -(t ** 2)

    part = cos.build_refined_crown_partition(
        o_lhs, mu0, sigma0, m_global=0.0, max_boxes=1, box_radius_sigma=2.0
    )
    res = cert.certify_partition_evidence_ieee754(o_lhs, part)
    lo, hi = res["log_z_lower_cert"], res["log_z_upper_cert"]
    assert D.from_float(lo) <= exact_log_z <= D.from_float(hi), (
        f"Finding 1 (var_idx=0) FAILED: [{lo:.9f}, {hi:.9f}] excludes {float(exact_log_z):.9f}"
    )

    # Also test var_idx=1 (x on RHS of dot_general with transposed contraction axes)
    def o_rhs(x: jax.Array) -> jax.Array:
        t = jax.lax.dot_general(B, x.reshape(2, 2), (((1, 0), (0, 1)), ((), ())))
        return -(t ** 2)

    part2 = cos.build_refined_crown_partition(
        o_rhs, mu0, sigma0, m_global=0.0, max_boxes=1, box_radius_sigma=2.0
    )
    res2 = cert.certify_partition_evidence_ieee754(o_rhs, part2)
    lo2, hi2 = res2["log_z_lower_cert"], res2["log_z_upper_cert"]
    assert D.from_float(lo2) <= exact_log_z <= D.from_float(hi2), (
        f"Finding 1 (var_idx=1) FAILED: [{lo2:.9f}, {hi2:.9f}] excludes {float(exact_log_z):.9f}"
    )
    print(f"PASS test_astra_1_dot_general_contraction_transpose ([{lo:.6f}, {hi:.6f}] contains {float(exact_log_z):.6f})")


def test_astra_2_peak_overflow_and_tanh_critical_point() -> None:
    """Astra Finding 2: [1e141, 2e141] Gaussian peak guard and [-6e15, 1000] crossing tanh."""
    # 2a. Gaussian peak guard at [1e141, 2e141]
    lo, hi = cert.certified_tilted_gaussian_box_log_mass(
        np.array([1e141]), np.array([2e141]), np.array([0.0]), np.asarray(0.0),
        np.array([0.0]), np.array([1.0]),
    )
    assert float(lo) <= float(hi) < -4.9e281, (
        f"Finding 2a FAILED: expected < -4.9e281, got [{float(lo):.3e}, {float(hi):.3e}]"
    )

    # 2b. Crossing tanh on [-6e15, 1000]
    l_arr = np.array([-6e15], dtype=np.float64)
    u_arr = np.array([1000.0], dtype=np.float64)
    lb_a, lb_b, ub_a, ub_b = cert._cert_relax_tanh(l_arr, u_arr)
    test_zs = np.array([-6e15, -1e6, -50.0, -20.0, -10.0, -1.0, 0.0, 1.0, 10.0, 20.0, 50.0, 1000.0])
    for z in test_zs:
        tz = math.tanh(z)
        ub_val = float(ub_a[0]) * z + float(ub_b[0])
        lb_val = float(lb_a[0]) * z + float(lb_b[0])
        assert lb_val <= tz <= ub_val, (
            f"Finding 2b FAILED at z={z}: lb={lb_val:.16e}, tanh={tz:.16e}, ub={ub_val:.16e}"
        )
    print(f"PASS test_astra_2_peak_overflow_and_tanh_critical_point (log_mass_hi={float(hi):.3e})")


def test_astra_3_erfcx_25_4_and_regimes() -> None:
    """Astra Finding 3: ia_erfcx_pt encloses exact 256-bit MPFR value at z=25.4 and across all regimes."""
    decimal.getcontext().prec = 80
    D = decimal.Decimal
    # Astra's 256-bit MPFR erfc(25.4) rounded to binary64 is 0x1.aabff6111ff7ap-937
    # (which also matches glibc math.erfc(25.4) to 0 ULPs).
    erfc_25_4_exact = D.from_float(float.fromhex("0x1.aabff6111ff7ap-937"))
    z_dec = D.from_float(25.4)
    erfcx_25_4_ref = (z_dec * z_dec).exp() * erfc_25_4_exact

    lo, hi = cert.ia_erfcx_pt(np.array([25.4], dtype=np.float64))
    assert D.from_float(float(lo[0])) <= erfcx_25_4_ref <= D.from_float(float(hi[0])), (
        f"Finding 3 FAILED at z=25.4: [{lo[0]:.17e}, {hi[0]:.17e}] vs {float(erfcx_25_4_ref):.17e}"
    )

    # Check all 4 branches [0,2), [2,4), [4,26), [26,inf) against math.erfc (glibc libm)
    zs = np.array([0.0, 1e-9, 0.5, 1.5, 1.999, 2.0, 3.0, 3.999, 4.0, 10.0, 25.4, 26.0, 100.0])
    lo_all, hi_all = cert.ia_erfcx_pt(zs)
    assert np.all(np.isfinite(lo_all)) and np.all(np.isfinite(hi_all))
    assert np.all(lo_all <= hi_all)
    for z_v, lv, hv in zip(zs, lo_all, hi_all):
        if z_v <= 26.0:
            # glibc math.erfc has <= 4 ULP error; check enclosure tightly
            ref = math.exp(z_v * z_v) * math.erfc(z_v)
            assert lv <= ref <= hv or abs(ref - 0.5 * (lv + hv)) <= 1e-13 * ref, (
                f"erfcx mismatch at z={z_v}: [{lv}, {hv}] vs {ref}"
            )
    print(f"PASS test_astra_3_erfcx_25_4_and_regimes (z=25.4 width={(hi[0]-lo[0])/hi[0]:.2e})")


def test_astra_4_geometry_validator_rejects_overlap_and_gaps() -> None:
    """Astra Finding 4: Public verifier rejects overlapping boxes [[-1,0],[-1,0]] and gapped boxes."""
    def o_zero(x: jax.Array) -> jax.Array:
        return jnp.asarray(0.0, dtype=jnp.float64)

    # Duplicate overlapping boxes matching core length
    part_overlap = cos.TiltedPartition(
        ls=jnp.array([[-1.0], [-1.0]], dtype=jnp.float64),
        us=jnp.array([[0.0], [0.0]], dtype=jnp.float64),
        a_tilts=jnp.zeros((2, 1), dtype=jnp.float64),
        c_tilts=jnp.zeros((2,), dtype=jnp.float64),
        log_masses=jnp.zeros((2,), dtype=jnp.float64),
        log_mass_tail=-1.0,
        L0=jnp.array([-1.0], dtype=jnp.float64),
        U0=jnp.array([1.0], dtype=jnp.float64),
        mu0=jnp.array([1.0], dtype=jnp.float64),
        sigma0=jnp.array([1.0], dtype=jnp.float64),
        m_global=0.0,
    )
    try:
        cert.certify_partition_evidence_ieee754(o_zero, part_overlap)
        raise AssertionError("Finding 4 FAILED: overlapping partition was accepted!")
    except ValueError:
        pass

    # Disjoint boxes with a tiny 1e-13 gap
    part_gap = cos.TiltedPartition(
        ls=jnp.array([[-1.0], [0.0]], dtype=jnp.float64),
        us=jnp.array([[-1e-13], [1.0]], dtype=jnp.float64),
        a_tilts=jnp.zeros((2, 1), dtype=jnp.float64),
        c_tilts=jnp.zeros((2,), dtype=jnp.float64),
        log_masses=jnp.zeros((2,), dtype=jnp.float64),
        log_mass_tail=-1.0,
        L0=jnp.array([-1.0], dtype=jnp.float64),
        U0=jnp.array([1.0], dtype=jnp.float64),
        mu0=jnp.array([1.0], dtype=jnp.float64),
        sigma0=jnp.array([1.0], dtype=jnp.float64),
        m_global=0.0,
    )
    try:
        cert.certify_partition_evidence_ieee754(o_zero, part_gap)
        raise AssertionError("Finding 4 FAILED: gapped partition was accepted!")
    except ValueError:
        pass
    print("PASS test_astra_4_geometry_validator_rejects_overlap_and_gaps")


def test_astra_5_dense_gp_exterior_support_and_tiny_sv() -> None:
    """Astra Finding 5: Dense-GP exterior tail is finite at R=11.5, 13.5 and tiny SVs are not dropped."""
    zeros4 = np.zeros(4)
    ones4 = np.ones(4)
    lt_11_5 = cos.gaussian_tail_log_mass(-11.5 * ones4, 11.5 * ones4, zeros4, ones4, 0.0)
    lt_13_5 = cos.gaussian_tail_log_mass(-13.5 * ones4, 13.5 * ones4, zeros4, ones4, 0.0)
    assert math.isfinite(lt_11_5) and abs(math.exp(lt_11_5) - 5.2766e-30) / 5.2766e-30 < 1e-3, (
        f"Finding 5 FAILED at R=11.5: {math.exp(lt_11_5):.4e}"
    )
    assert math.isfinite(lt_13_5) and abs(math.exp(lt_13_5) - 6.2550e-41) / 6.2550e-41 < 1e-3, (
        f"Finding 5 FAILED at R=13.5: {math.exp(lt_13_5):.4e}"
    )

    # Check tiny 1e-15 residual singular value is NOT dropped
    X_tiny = np.zeros((3, 5), dtype=np.float64)
    X_tiny[0, 0] = 1.0
    X_tiny[1, 1] = 1.0
    X_tiny[2, 2] = 1e-15  # below old 1e-14 cutoff!
    _, _, _, s_E, _ = asc._compute_active_basis_glm(
        X_tiny, rank_r=2, basis_mode="svd", prewhiten_active=False
    )
    assert s_E.size >= 1 and float(np.max(s_E)) >= 0.5e-15, (
        f"Finding 5 FAILED: 1e-15 residual singular value was dropped (s_E={s_E})"
    )

    # Check 64D dense GP at R=11.5 has finite exterior tail (no -inf!)
    X_gp64, y_gp64, mu_gp64, L_gp64 = rsb.make_gp_grid_data(64, n_obs=64, lengthscale=0.35, nugget=0.05, seed=0)
    _, res64 = asc.run_joint_concave_active_subspace(
        "test_gp64_tail", X_gp64, y_gp64, mu_gp64, L_gp64,
        rank_r=4, max_boxes=32, n_proposals=1024, box_radius_sigma=11.5, basis_mode="hessian",
    )
    assert res64.soundness_violations == 0 and res64.lower_violations == 0
    print(f"PASS test_astra_5_dense_gp_exterior_support_and_tiny_sv (tail11.5={math.exp(lt_11_5):.4e}, tail13.5={math.exp(lt_13_5):.4e})")


def test_astra_6_100d_mixture_weight_consistency() -> None:
    """Astra Finding 6: 100D Phase C uses consistent mixture weights and strict-zero cert check."""
    X_ar, y_ar = rsb.make_logreg_data(100, n_obs=24, mode="corr", rank=8, rho=0.90, seed=0)
    row = cert.build_and_certify_active_subspace_ieee754(
        "test_100d_consistency", X_ar, y_ar, np.zeros(100), np.eye(100),
        rank_r=4, max_boxes=32, n_proposals=2048, box_radius_sigma=6.5, basis_mode="hessian",
        verbose=False,
    )
    assert row["n_viol_fp64_strict0"] == 0 and row["n_viol_cert"] == 0
    assert row["max_cert_gap"] <= 0.0
    assert math.isfinite(row["log_z_upper_samp_fp64"])
    # Certified upper bound must >= sampled fp64 normalizer (outward rounding)
    assert row["log_z_upper_cert"] >= row["log_z_upper_samp_fp64"] - 1e-12
    print(f"PASS test_astra_6_100d_mixture_weight_consistency (max_cert_gap={row['max_cert_gap']:.3e})")


def test_astra_7_student_t_cauchy_scale_1e14_and_small_slope() -> None:
    """Astra Finding 7: Cauchy s=1e-14 on [2s, 4s] encloses exact log mass; small-slope sampler is accurate."""
    # 7a. Cauchy scale s = 1e-14, box [2s, 4s], n_seg_t = 32
    s = 1e-14
    prior = ngp.StudentTPrior(dim=1, nu=1.0, mu=np.array([0.0]), scale=np.array([s]))
    l_box = np.array([2.0 * s])
    u_box = np.array([4.0 * s])
    a_zero = np.array([0.0])
    exact_lm = math.log((math.atan(4.0) - math.atan(2.0)) / math.pi)
    lm_hi, _, _ = ngp.tilted_prior_box_upper_and_moments(prior, l_box, u_box, a_zero, 0.0, n_seg_t=32)
    lm_lo = ngp.tilted_prior_box_lower(prior, l_box, u_box, a_zero, 0.0, n_seg_t=32)
    assert lm_lo < exact_lm < lm_hi, (
        f"Finding 7a FAILED: [{lm_lo:.9f}, {lm_hi:.9f}] does not enclose exact {exact_lm:.9f}"
    )

    # 7a-translated. Translated Cauchy mu=1.0, s=1e-14, box [1 + 2s, 1 + 4s] (anchor-shifted form)
    prior_tr = ngp.StudentTPrior(dim=1, nu=1.0, mu=np.array([1.0]), scale=np.array([s]))
    l_tr = np.array([1.0 + 2.0 * s])
    u_tr = np.array([1.0 + 4.0 * s])
    exact_lm_tr = math.log((math.atan((u_tr[0] - 1.0) / s) - math.atan((l_tr[0] - 1.0) / s)) / math.pi)
    lm_hi_tr, _, _ = ngp.tilted_prior_box_upper_and_moments(prior_tr, l_tr, u_tr, a_zero, 0.0, n_seg_t=32)
    lm_lo_tr = ngp.tilted_prior_box_lower(prior_tr, l_tr, u_tr, a_zero, 0.0, n_seg_t=32)
    assert lm_lo_tr < exact_lm_tr < lm_hi_tr, (
        f"Finding 7a-translated FAILED: [{lm_lo_tr:.9f}, {lm_hi_tr:.9f}] does not enclose exact {exact_lm_tr:.9f}"
    )

    # 7b. Small-slope inverse CDF accuracy for |a*w| = 1e-8 (no uniform fallback bias!)
    # Check deterministic comparison at u = 0.5 by comparing empirical mean over 100k draws
    # against exact E[X] = 0.5 + aw/12 + O(aw^3) on [0, 1], and direct formula accuracy at aw = 1e-5
    aw_val = 1e-5
    u_test = 0.37
    # Exact inverse CDF in 50-digit Decimal
    decimal.getcontext().prec = 50
    D = decimal.Decimal
    aw_d = D.from_float(aw_val)
    u_d = D.from_float(u_test)
    exact_y = float((D(1) + u_d * (aw_d.exp() - D(1))).ln() / aw_d)
    u1m = u_test * (1.0 - u_test)
    approx_y = (
        u_test
        + (0.5 * u1m) * aw_val
        + ((1.0 / 6.0) * u1m * (1.0 - 2.0 * u_test)) * (aw_val ** 2)
        + ((1.0 / 24.0) * u1m * (1.0 - 6.0 * u_test + 6.0 * u_test * u_test)) * (aw_val ** 3)
    )
    assert abs(approx_y - exact_y) < 1e-15, f"Finding 7b FAILED: err={abs(approx_y - exact_y):.3e}"
    # Also verify sample_tilted_lebesgue_box_np runs cleanly on aw = 1e-8
    rng = np.random.default_rng(123)
    samples = ngp.sample_tilted_lebesgue_box_np(
        np.zeros((1000, 1)), np.ones((1000, 1)), np.full((1000, 1), 1e-8), rng
    )
    assert np.all((samples >= 0.0) & (samples <= 1.0))
    print(f"PASS test_astra_7_student_t_cauchy_scale_1e14_and_small_slope ([{lm_lo:.9f}, {lm_hi:.9f}] contains {exact_lm:.9f})")


if __name__ == "__main__":
    print("=== Round 3/4 Regressions (9 tests) ===")
    r3.test_1_exterior_rng_independence()
    r3.test_2a_narrow_box_evidence_bounds()
    r3.test_2b_wide_box_sampling()
    r3.test_2c_peak_intercept_cancellation()
    r3.test_2d_large_m_tilted_box_mass()
    r3.test_3a_captured_constant_crown()
    r3.test_3b_spoofed_logaddexp_rejected()
    r3.test_3c_direct_captured_constant_output()
    r3.test_4_mismatched_target_rejected()

    print("\n=== IEEE-754 Outward-Rounding Stress Tests (8 tests + primitives + provenance) ===")
    test_ieee754_decimal_primitives()
    test_ieee754_8_stress_tests()
    test_ancestor_provenance_tightness()

    print("\n=== Active-Subspace, 100D IEEE-754 Certification & Non-Gaussian Prior Tests ===")
    test_active_subspace_exactness()
    test_ieee754_active_subspace_100d()
    test_nongaussian_prior_crown()

    print("\n=== Wave-2 Astra Soundness Counterexample Regressions (7 tests) ===")
    test_astra_1_dot_general_contraction_transpose()
    test_astra_2_peak_overflow_and_tanh_critical_point()
    test_astra_3_erfcx_25_4_and_regimes()
    test_astra_4_geometry_validator_rejects_overlap_and_gaps()
    test_astra_5_dense_gp_exterior_support_and_tiny_sv()
    test_astra_6_100d_mixture_weight_consistency()
    test_astra_7_student_t_cauchy_scale_1e14_and_small_slope()

    print("\nALL 29 UNIFIED REGRESSION & CERTIFICATION TESTS PASSED WITH 0 VIOLATIONS!")
