"""Rigorous verification test suite for Stein-Constrained Lasserre Moment-SOS.

Verifies Theorems 1-5 against exact high-precision quadrature (scipy.integrate.quad,
tensor-product Gauss-Legendre, and exact transfer-matrix integration for sparse
chains in d=6, 8, 10) with zero containment violations.
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import subprocess
import numpy as np
from scipy import integrate

from stein_sos import (
    CertifiedBound,
    DualCertificate,
    Interval,
    Poly,
    _LN2_HI_FRAC,
    _LN2_LO_FRAC,
    _is_exact_psd_rational,
    _mono_to_cheb_1d,
    _project_psd_certified,
    _tanh_upper_exact,
    certified_log_z0_uniform,
    certify_log_z_ti,
    certify_rational_unbounded_moment,
    certify_sup_norm_error,
    eval_poly,
    eval_poly_exact,
    eval_poly_interval,
    exact_uniform_expectation_poly,
    exact_uniform_expectation_poly_exact,
    fit_chebyshev_poly,
    interval_logsumexp2,
    monomial_poly,
    poly_partial,
    poly_partial_exact,
    solve_dense_stein_sos,
    solve_sparse_stein_sos,
    stein_image_poly,
    stein_image_poly_exact,
    transfer_nonpoly_bound,
    verify_dual_certificate,
    verify_dual_certificate_exact,
)


def exact_1d_expectation(V_fn, f_fn) -> float:
    """Exact 1D expectation on [-1, 1] via adaptive quadrature with log-shift."""
    xs = np.linspace(-1.0, 1.0, 2001)
    v_max = float(np.max(V_fn(xs)))
    Z, _ = integrate.quad(
        lambda x: math.exp(float(np.asarray(V_fn(x)).ravel()[0]) - v_max),
        -1.0,
        1.0,
        epsabs=1e-13,
        epsrel=1e-13,
        limit=200,
    )
    num, _ = integrate.quad(
        lambda x: float(np.asarray(f_fn(x)).ravel()[0])
        * math.exp(float(np.asarray(V_fn(x)).ravel()[0]) - v_max),
        -1.0,
        1.0,
        epsabs=1e-13,
        epsrel=1e-13,
        limit=200,
    )
    return num / Z


def exact_2d_expectation(V_fn, f_fn, n_gl: int = 80) -> float:
    """Exact 2D expectation on [-1, 1]^2 via high-order Gauss-Legendre quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    X, Y = np.meshgrid(nodes, nodes, indexing="ij")
    W = np.outer(weights, weights)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    V_vals = V_fn(pts)
    V_max = float(np.max(V_vals))
    p_unnorm = np.exp(V_vals - V_max) * W.ravel()
    Z = float(np.sum(p_unnorm))
    f_vals = f_fn(pts)
    return float(np.sum(f_vals * p_unnorm) / Z)


def exact_log_z_1d(V_fn) -> float:
    """High-precision log int_{-1}^1 exp(V(x)) dx using log-sum-exp shift."""
    xs = np.linspace(-1.0, 1.0, 2001)
    vmax = float(np.max(V_fn(xs)))
    val, _ = integrate.quad(
        lambda x: math.exp(float(np.asarray(V_fn(x)).ravel()[0]) - vmax),
        -1.0,
        1.0,
        epsabs=1e-13,
        epsrel=1e-13,
        limit=200,
    )
    return vmax + math.log(val)


def exact_log_z_2d(V_fn, n_gl: int = 80) -> float:
    """High-precision log int_{[-1,1]^2} exp(V(x)) dx via tensor Gauss-Legendre."""
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    X, Y = np.meshgrid(nodes, nodes, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel()])
    w2 = np.outer(weights, weights).ravel()
    vals = V_fn(pts)
    vmax = float(np.max(vals))
    integral = float(np.sum(w2 * np.exp(vals - vmax)))
    return vmax + math.log(integral)


def exact_chain_marginals(
    dim: int,
    node_V_fn,
    edge_V_fn,
    n_gl: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1D marginal E[x_i] and E[x_i^2] for a chain posterior on [-1, 1]^dim.

    Uses forward-backward transfer-matrix integration on Gauss-Legendre nodes
    (exact to ~1e-13 for smooth polynomial potentials).
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    # Unary log-potentials u[i, a] = node_V_fn(i, nodes[a])
    u = np.array([[node_V_fn(i, x) for x in nodes] for i in range(dim)], dtype=np.float64)
    # Pairwise log-potentials w[i, a, b] = edge_V_fn(i, nodes[a], nodes[b])
    X, Y = np.meshgrid(nodes, nodes, indexing="ij")
    w = [edge_V_fn(i, X, Y) for i in range(dim - 1)]

    # Forward messages in log-space (including quadrature weights)
    log_w = np.log(weights)
    fwd = np.zeros((dim, n_gl), dtype=np.float64)
    fwd[0] = u[0] + log_w
    for i in range(dim - 1):
        # log sum_a exp(fwd[i, a] + w[i][a, b])
        M = fwd[i][:, None] + w[i]
        m_max = np.max(M, axis=0)
        fwd[i + 1] = u[i + 1] + log_w + m_max + np.log(np.sum(np.exp(M - m_max[None, :]), axis=0))

    # Backward messages in log-space
    bwd = np.zeros((dim, n_gl), dtype=np.float64)
    bwd[-1] = 0.0
    for i in range(dim - 2, -1, -1):
        M = w[i] + (u[i + 1] + log_w + bwd[i + 1])[None, :]
        m_max = np.max(M, axis=1)
        bwd[i] = m_max + np.log(np.sum(np.exp(M - m_max[:, None]), axis=1))

    means = np.zeros(dim, dtype=np.float64)
    m2s = np.zeros(dim, dtype=np.float64)
    for i in range(dim):
        log_marg = fwd[i] + bwd[i]
        log_marg -= np.max(log_marg)
        p_marg = np.exp(log_marg)
        p_marg /= np.sum(p_marg)
        means[i] = float(np.sum(p_marg * nodes))
        m2s[i] = float(np.sum(p_marg * (nodes ** 2)))
    return means, m2s


def test_theorem1_stein_identities() -> None:
    """Verify E_p[T_i(x^beta)] = 0 to machine precision on a 1D asymmetric double-well."""
    # V(x) = -8 (x^2 - 0.55)^2 + 0.6 x = -8 x^4 + 8.8 x^2 + 0.6 x - 2.42
    V_poly: Poly = {(4,): -8.0, (2,): 8.8, (1,): 0.6}
    V_fn = lambda x: eval_poly(np.atleast_2d(x).T, V_poly)
    dV_0 = poly_partial(V_poly, 0)

    for b in range(6):
        img = stein_image_poly(1, 0, (b,), dV_0)
        val = exact_1d_expectation(V_fn, lambda x, p=img: eval_poly(np.atleast_2d(x).T, p))
        assert abs(val) < 1e-12, f"Stein identity beta={b} failed: {val}"
    print("[PASS] Theorem 1: boundary-vanishing Stein identities vanish to < 1e-12.")


def test_theorem2_3_dense_1d_and_2d() -> None:
    """Verify monotonicity, PSD certificates, and 0 containment violations in 1D & 2D."""
    # 1D asymmetric double-well
    V1: Poly = {(4,): -10.0, (2,): 11.0, (1,): 0.8}
    V1_fn = lambda x: eval_poly(np.atleast_2d(x).T, V1)
    true_m1 = exact_1d_expectation(V1_fn, lambda x: x)
    true_m2 = exact_1d_expectation(V1_fn, lambda x: x ** 2)

    prev_lo, prev_hi = -1e9, 1e9
    for r in [3, 4, 5, 6]:
        b1 = solve_dense_stein_sos(1, V1, monomial_poly(1, {0: 1}), order=r)
        b2 = solve_dense_stein_sos(1, V1, monomial_poly(1, {0: 2}), order=r)
        assert b1.contains(true_m1), f"1D E[x] r={r} violation: {b1.cert_lo}, {b1.cert_hi} vs {true_m1}"
        assert b2.contains(true_m2), f"1D E[x^2] r={r} violation: {b2.cert_lo}, {b2.cert_hi} vs {true_m2}"
        assert b1.min_eig_lo >= 0.0 and b1.min_eig_hi >= 0.0
        assert b1.primal_lo >= prev_lo - 1e-7 and b1.primal_hi <= prev_hi + 1e-7
        prev_lo, prev_hi = b1.primal_lo, b1.primal_hi
    print(f"[PASS] Theorems 2-3 (1D double-well): r=6 certified width={b1.width:.2e}, res={b1.residual_l1_lo:.2e}")

    # 2D coupled bimodal quartic posterior
    V2: Poly = {
        (4, 0): -6.0,
        (2, 0): 6.5,
        (1, 0): 0.5,
        (0, 4): -6.0,
        (0, 2): 6.5,
        (0, 1): -0.4,
        (1, 1): 2.0,
    }
    V2_fn = lambda pts: eval_poly(pts, V2)
    true_x1 = exact_2d_expectation(V2_fn, lambda pts: pts[:, 0])
    true_x1x2 = exact_2d_expectation(V2_fn, lambda pts: pts[:, 0] * pts[:, 1])

    for r in [3, 4, 5]:
        bx1 = solve_dense_stein_sos(2, V2, monomial_poly(2, {0: 1}), order=r)
        bx12 = solve_dense_stein_sos(2, V2, monomial_poly(2, {0: 1, 1: 1}), order=r)
        assert bx1.contains(true_x1), f"2D E[x1] r={r} violation: {bx1.cert_lo}, {bx1.cert_hi} vs {true_x1}"
        assert bx12.contains(true_x1x2), f"2D E[x1 x2] r={r} violation: {bx12.cert_lo}, {bx12.cert_hi} vs {true_x1x2}"
        assert bx1.min_eig_lo >= 0.0 and bx1.min_eig_hi >= 0.0
    print(f"[PASS] Theorems 2-3 (2D coupled quartic): r=5 certified E[x1] width={bx1.width:.2e}, E[x1 x2] width={bx12.width:.2e}")


def test_theorem4_chordal_chain() -> None:
    """Verify chordal-clique sparsity in d=6 and d=10 against exact transfer-matrix integration."""
    for d in [6, 10]:
        V_chain: Poly = {}
        for i in range(d):
            bias = 0.4 if i % 2 == 0 else -0.35
            V_chain[tuple(4 if j == i else 0 for j in range(d))] = -4.0
            V_chain[tuple(2 if j == i else 0 for j in range(d))] = 4.2
            V_chain[tuple(1 if j == i else 0 for j in range(d))] = bias
        for i in range(d - 1):
            idx = [0] * d
            idx[i] = 1
            idx[i + 1] = 1
            V_chain[tuple(idx)] = 1.2

        node_V = lambda i, x: -4.0 * x**4 + 4.2 * x**2 + (0.4 if i % 2 == 0 else -0.35) * x
        edge_V = lambda i, x, y: 1.2 * x * y
        true_means, true_m2s = exact_chain_marginals(d, node_V, edge_V)

        for coord in [0, d // 2, d - 1]:
            b1 = solve_sparse_stein_sos(d, V_chain, monomial_poly(d, {coord: 1}), order=4)
            b2 = solve_sparse_stein_sos(d, V_chain, monomial_poly(d, {coord: 2}), order=4)
            assert b1.contains(true_means[coord]), (
                f"Chain d={d} E[x_{coord}] violation: [{b1.cert_lo}, {b1.cert_hi}] vs {true_means[coord]}"
            )
            assert b2.contains(true_m2s[coord]), (
                f"Chain d={d} E[x_{coord}^2] violation: [{b2.cert_lo}, {b2.cert_hi}] vs {true_m2s[coord]}"
            )
        print(
            f"[PASS] Theorem 4 (chain d={d}, r=4): max_blk={b1.max_block_size}, "
            f"moments={b1.n_moments}, E[x_{d//2}] width={b1.width:.3e}, time={b1.solve_time_sec:.2f}s"
        )


def test_theorem5_nonpoly_transfer() -> None:
    """Verify interval-certified non-polynomial transfer on 2D Bayesian logistic regression."""
    # Fixed synthetic dataset (n=8)
    W = np.array([
        [1.2, 0.5],
        [-0.8, 1.1],
        [0.9, -0.7],
        [-1.3, -0.4],
        [0.4, 1.4],
        [-0.6, -1.2],
        [1.5, -0.2],
        [-0.3, 0.9],
    ], dtype=np.float64)
    y = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0], dtype=np.float64)

    def V_np(pts: np.ndarray) -> np.ndarray:
        x1, x2 = pts[:, 0], pts[:, 1]
        out = -0.5 * (x1**2 + x2**2)
        for j in range(len(y)):
            eta = -y[j] * (W[j, 0] * x1 + W[j, 1] * x2)
            out = out - np.log1p(np.exp(eta))
        return out

    def V_iv(boxes: list[Interval]) -> Interval:
        x1, x2 = boxes[0], boxes[1]
        out = -0.5 * (x1.pow_int(2) + x2.pow_int(2))
        for j in range(len(y)):
            eta = (-y[j] * W[j, 0]) * x1 + (-y[j] * W[j, 1]) * x2
            out = out - (1.0 + eta.exp()).log()
        return out

    def grad_V_iv(boxes: list[Interval]) -> list[Interval]:
        x1, x2 = boxes[0], boxes[1]
        g1 = -1.0 * x1
        g2 = -1.0 * x2
        for j in range(len(y)):
            eta = (-y[j] * W[j, 0]) * x1 + (-y[j] * W[j, 1]) * x2
            # d/d(eta) [-log(1 + exp(eta))] = -1 / (1 + exp(-eta))
            sig = 1.0 / (1.0 + (-eta).exp())
            g1 = g1 + (y[j] * W[j, 0]) * sig
            g2 = g2 + (y[j] * W[j, 1]) * sig
        return [g1, g2]

    V_hat = fit_chebyshev_poly(V_np, dim=2, deg=4)
    delta_v = certify_sup_norm_error(V_iv, grad_V_iv, V_hat, dim=2, n_subdiv=48)

    true_x1 = exact_2d_expectation(V_np, lambda pts: pts[:, 0])
    true_x2 = exact_2d_expectation(V_np, lambda pts: pts[:, 1])
    true_x1sq = exact_2d_expectation(V_np, lambda pts: pts[:, 0] ** 2)

    for f_poly, osc, truth, label in [
        (monomial_poly(2, {0: 1}), 2.0, true_x1, "E[x1]"),
        (monomial_poly(2, {1: 1}), 2.0, true_x2, "E[x2]"),
        (monomial_poly(2, {0: 2}), 1.0, true_x1sq, "E[x1^2]"),
    ]:
        surr = solve_dense_stein_sos(2, V_hat, f_poly, order=4)
        cert = transfer_nonpoly_bound(surr, osc_f=osc, delta_v=delta_v)
        assert cert.contains(truth), f"Logistic {label} violation: [{cert.cert_lo}, {cert.cert_hi}] vs {truth}"
    print(f"[PASS] Theorem 5 (2D Bayesian logistic, deg=4): delta_V={delta_v:.3e}, E[x1] width={cert.width:.3e}")


def test_chebyshev_interval_wrapping_fix() -> None:
    """Verify Chebyshev-basis eval_poly_interval is sound and eliminates high-degree wrapping."""
    # Fit a degree-12 polynomial to a smooth function with large alternating monomial coeffs
    f_np = lambda pts: np.log(1.0 + 4.0 * pts[:, 0] ** 2) - 0.5 * np.cos(2.5 * pts[:, 0])
    p_hat = fit_chebyshev_poly(f_np, dim=1, deg=12)
    dp_hat = poly_partial(p_hat, 0)

    # Check soundness on 64 subintervals against exact rational point evaluations (zero slack)
    dp_hat_exact = poly_partial_exact(p_hat, 0)
    edges = np.linspace(-1.0, 1.0, 65)
    boxes = [Interval(edges[:-1], edges[1:])]
    iv_p = eval_poly_interval(boxes, p_hat)
    iv_dp = eval_poly_interval(boxes, dp_hat_exact)

    for k in range(64):
        xs = np.linspace(edges[k], edges[k + 1], 25)
        for x in xs:
            val_q = eval_poly_exact([float(x)], p_hat)
            dval_q = eval_poly_exact([float(x)], dp_hat_exact)
            assert Fraction(float(iv_p.lo[k])) <= val_q <= Fraction(float(iv_p.hi[k]))
            assert Fraction(float(iv_dp.lo[k])) <= dval_q <= Fraction(float(iv_dp.hi[k]))

    max_dp_width = float(np.max(iv_dp.hi - iv_dp.lo))
    assert max_dp_width < 2.0, f"Expected tight derivative enclosure without wrapping, got {max_dp_width}"
    print(f"[PASS] Chebyshev interval evaluation (deg=12): sound on 64 boxes, max dp width={max_dp_width:.3e}")


def test_frontier1_certified_log_z() -> None:
    """Verify Dual-SOS Thermodynamic Integration log Z bounds (polynomial & non-polynomial)."""
    # 1D Skewed Quartic
    V_skew: Poly = {(4,): -2.0, (3,): -1.5, (2,): 0.5, (1,): 1.2}
    lz_true_1d = exact_log_z_1d(lambda x: eval_poly(np.atleast_2d(x).T, V_skew))
    res1 = certify_log_z_ti(
        dim=1,
        V0_poly={},
        log_z0=certified_log_z0_uniform(1),
        ell_poly=V_skew,
        order=8,
        betas=list(np.linspace(0.0, 1.0, 21)),
    )
    assert res1.contains(lz_true_1d), f"1D log Z violation: [{res1.log_z_lo}, {res1.log_z_hi}] vs {lz_true_1d}"
    assert res1.width < 0.02

    # 2D Coupled Quartic
    V_2d: Poly = {
        (4, 0): -3.0, (2, 0): 2.5, (1, 0): 0.6,
        (0, 4): -3.0, (0, 2): 2.5, (0, 1): -0.5,
        (1, 1): 1.5,
    }
    lz_true_2d = exact_log_z_2d(lambda pts: eval_poly(pts, V_2d))
    res2 = certify_log_z_ti(
        dim=2,
        V0_poly={},
        log_z0=certified_log_z0_uniform(2),
        ell_poly=V_2d,
        order=5,
        betas=[0.0, 0.25, 0.5, 0.75, 1.0],
        adaptive_refine_steps=8,
    )
    assert res2.contains(lz_true_2d), f"2D log Z violation: [{res2.log_z_lo}, {res2.log_z_hi}] vs {lz_true_2d}"

    # 2D Non-Polynomial Bayesian Logistic Regression (+/- delta_V transfer)
    W = np.array([
        [1.2, 0.5], [-0.8, 1.1], [0.9, -0.7], [-1.3, -0.4],
        [0.4, 1.4], [-0.6, -1.2], [1.5, -0.2], [-0.3, 0.9],
    ], dtype=np.float64)
    y = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0], dtype=np.float64)

    def V_np(pts: np.ndarray) -> np.ndarray:
        x1, x2 = pts[:, 0], pts[:, 1]
        out = -0.5 * (x1**2 + x2**2)
        for j in range(len(y)):
            eta = -y[j] * (W[j, 0] * x1 + W[j, 1] * x2)
            out = out - np.log1p(np.exp(eta))
        return out

    def V_iv(boxes: list[Interval]) -> Interval:
        x1, x2 = boxes[0], boxes[1]
        out = -0.5 * (x1.pow_int(2) + x2.pow_int(2))
        for j in range(len(y)):
            eta = (-y[j] * W[j, 0]) * x1 + (-y[j] * W[j, 1]) * x2
            out = out - (1.0 + eta.exp()).log()
        return out

    def grad_V_iv(boxes: list[Interval]) -> list[Interval]:
        x1, x2 = boxes[0], boxes[1]
        g1, g2 = -1.0 * x1, -1.0 * x2
        for j in range(len(y)):
            eta = (-y[j] * W[j, 0]) * x1 + (-y[j] * W[j, 1]) * x2
            sig = 1.0 / (1.0 + (-eta).exp())
            g1 = g1 + (y[j] * W[j, 0]) * sig
            g2 = g2 + (y[j] * W[j, 1]) * sig
        return [g1, g2]

    lz_true_lr = exact_log_z_2d(V_np)
    V_hat = fit_chebyshev_poly(V_np, dim=2, deg=4)
    delta_v = certify_sup_norm_error(V_iv, grad_V_iv, V_hat, dim=2, n_subdiv=48)
    res_lr = certify_log_z_ti(
        dim=2,
        V0_poly={},
        log_z0=certified_log_z0_uniform(2),
        ell_poly=V_hat,
        order=4,
        betas=[0.0, 0.25, 0.5, 0.75, 1.0],
        delta_v=delta_v,
        adaptive_refine_steps=8,
    )
    assert res_lr.contains(lz_true_lr), f"Logistic log Z violation: [{res_lr.log_z_lo}, {res_lr.log_z_hi}] vs {lz_true_lr}"
    print(
        f"[PASS] Frontier 1 (Certified log Z TI): 1D width={res1.width:.4f}, "
        f"2D width={res2.width:.4f}, 2D Logistic width={res_lr.width:.4f}"
    )


def test_frontier2a_unbounded_rational() -> None:
    """Verify boundary-weighted Stein identities and zero-truncation Student-t moments on R^d."""
    # 1. Verify weighted Stein identity E_{p^{(alpha)}}[T^{(alpha)}(x^beta)] = 0 to < 1e-12
    W_poly: Poly = {(2,): -1.2, (1,): 0.7}
    alpha = 2.0
    dW_0 = poly_partial(W_poly, 0)

    def exact_weighted_1d(fn) -> float:
        Z, _ = integrate.quad(
            lambda x: ((1.0 - x * x) ** alpha) * math.exp(float(eval_poly(np.array([[x]]), W_poly)[0])),
            -1.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=200,
        )
        N, _ = integrate.quad(
            lambda x: fn(x) * ((1.0 - x * x) ** alpha) * math.exp(float(eval_poly(np.array([[x]]), W_poly)[0])),
            -1.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=200,
        )
        return N / Z

    for b in range(5):
        img = stein_image_poly(1, 0, (b,), dW_0, alpha_i=alpha)
        val = exact_weighted_1d(lambda x, p=img: float(eval_poly(np.array([[x]]), p)[0]))
        assert abs(val) < 1e-12, f"Weighted Stein identity beta={b} failed: {val}"

    # 2. 1D Unbounded Student-t3(0.7, 1.2) on all of R with zero truncation
    nu, mu, sigma, s = 3.0, 0.7, 1.2, 2.0
    inv_ns2 = 1.0 / (nu * sigma * sigma)

    def W_t1d_np(pts: np.ndarray) -> np.ndarray:
        x = pts[:, 0]
        omx2 = 1.0 - x * x
        Q = omx2 * omx2 + inv_ns2 * (s * x - mu * omx2) ** 2
        return np.log(1.0 + x * x) - 0.5 * (nu + 1.0) * np.log(Q)

    def W_t1d_iv(boxes: list[Interval]) -> Interval:
        x = boxes[0]
        x2 = x.pow_int(2)
        omx2 = 1.0 - x2
        mu_iv = Interval.from_fraction("0.7")
        sig_iv = Interval.from_fraction("1.2")
        inv_ns2_iv = Interval(1.0) / (Interval(nu) * sig_iv.pow_int(2))
        lin = s * x - mu_iv * omx2
        Q = omx2.pow_int(2) + inv_ns2_iv * lin.pow_int(2)
        return (1.0 + x2).log() - (0.5 * (nu + 1.0)) * Q.log()

    def grad_W_t1d_iv(boxes: list[Interval]) -> list[Interval]:
        x = boxes[0]
        x2 = x.pow_int(2)
        omx2 = 1.0 - x2
        mu_iv = Interval.from_fraction("0.7")
        sig_iv = Interval.from_fraction("1.2")
        inv_ns2_iv = Interval(1.0) / (Interval(nu) * sig_iv.pow_int(2))
        lin = s * x - mu_iv * omx2
        dlin = s + (2.0 * mu_iv) * x
        Q = omx2.pow_int(2) + inv_ns2_iv * lin.pow_int(2)
        dQ = (-4.0) * x * omx2 + (2.0 * inv_ns2_iv) * lin * dlin
        return [(2.0 * x) / (1.0 + x2) - (0.5 * (nu + 1.0)) * (dQ / Q)]

    W_hat = fit_chebyshev_poly(W_t1d_np, dim=1, deg=8)
    delta_w = certify_sup_norm_error(W_t1d_iv, grad_W_t1d_iv, W_hat, dim=1, n_subdiv=128)
    truth_u = mu
    truth_u2 = mu * mu + (nu / (nu - 2.0)) * sigma * sigma

    u_lo, u_hi, _ = certify_rational_unbounded_moment(
        1, W_hat, [nu - 1.0], coord=0, power=1, scale=s, order=10, delta_w=delta_w
    )
    u2_lo, u2_hi, _ = certify_rational_unbounded_moment(
        1, W_hat, [nu - 1.0], coord=0, power=2, scale=s, order=10, delta_w=delta_w
    )
    assert u_lo <= truth_u <= u_hi, f"Unbounded E[U] violation: [{u_lo}, {u_hi}] vs {truth_u}"
    assert u2_lo <= truth_u2 <= u2_hi, f"Unbounded E[U^2] violation: [{u2_lo}, {u2_hi}] vs {truth_u2}"
    print(
        f"[PASS] Frontier 2A (Unbounded Student-t3 on R): delta_W={delta_w:.4f}, "
        f"E[U] in [{u_lo:.4f}, {u_hi:.4f}], E[U^2] in [{u2_lo:.4f}, {u2_hi:.4f}]"
    )


def test_astra_round1_regressions() -> None:
    """Regression suite reproducing every counterexample from review_astra_round1.md."""
    # 1a. Must-Fix 1: Uniform target + large-offset quadratic observable
    b_unif = solve_dense_stein_sos(1, {}, {(0,): 1e10, (2,): 1.0}, order=2)
    exact_truth = Fraction(10**10) + Fraction(1, 3)
    assert Fraction(b_unif.cert_lo) <= exact_truth <= Fraction(b_unif.cert_hi), (
        f"Must-Fix 1a violation: [{Fraction(b_unif.cert_lo)}, {Fraction(b_unif.cert_hi)}] vs {exact_truth}"
    )
    # Independently replay persisted dual certificates
    assert b_unif.cert_lo_data is not None and b_unif.cert_hi_data is not None
    re_lo, _ = verify_dual_certificate(1, {}, {(0,): 1e10, (2,): 1.0}, b_unif.cert_lo_data)
    re_hi_neg, _ = verify_dual_certificate(1, {}, {(0,): 1e10, (2,): 1.0}, b_unif.cert_hi_data)
    assert re_lo == b_unif.cert_lo and -re_hi_neg == b_unif.cert_hi

    # 1b. Must-Fix 1: Tiny score term V = 2^{-51} x must not be pruned in Stein rows
    eps = 2.0 ** (-51)
    V_tiny: Poly = {(1,): eps}
    img_tiny = stein_image_poly_exact(1, 0, (0,), poly_partial_exact(V_tiny, 0))
    assert (0,) in img_tiny and (2,) in img_tiny, f"Score terms pruned: {img_tiny}"
    assert img_tiny[(0,)] == Fraction(1, 2**51) and img_tiny[(2,)] == -Fraction(1, 2**51)
    b_tiny = solve_dense_stein_sos(1, V_tiny, {(1,): 1.0}, order=2)
    # Exact E[X] under exp(eps*x) on [-1,1] is coth(eps) - 1/eps = eps/3 - eps^3/45 + ...
    # Bounded tightly by [eps/3 - eps^3/40, eps/3]
    eps_q = Fraction(1, 2**51)
    assert Fraction(b_tiny.cert_lo) <= eps_q / 3 and Fraction(b_tiny.cert_hi) >= eps_q / 3 - (eps_q**3) / 40

    # 2. Must-Fix 2: PSD projection on rank-1 matrix [[9, 12], [12, 16]]
    Q_rank1 = np.array([[9.0, 12.0], [12.0, 16.0]], dtype=np.float64)
    Q_psd, min_eig = _project_psd_certified(Q_rank1)
    det_exact = Fraction(float(Q_psd[0, 0])) * Fraction(float(Q_psd[1, 1])) - Fraction(float(Q_psd[0, 1])) ** 2
    assert det_exact >= 0, f"Must-Fix 2 violation: negative exact det={det_exact}"
    assert _is_exact_psd_rational(Q_psd), "Must-Fix 2 violation: not exact PSD"
    assert min_eig >= 0.0

    # 3a. Must-Fix 3: Cancellation in interval_logsumexp2
    a = Interval(-math.log(2.0))
    delta_lse = certify_sup_norm_error(
        lambda B: interval_logsumexp2(a, a),
        lambda B: [Interval(np.zeros_like(B[0].lo), np.zeros_like(B[0].hi))],
        {},
        dim=1,
        n_subdiv=1,
    )
    # Exact ln(2) = 0.693147180559945309417232121458176568...
    ln2_exact = Fraction(693147180559945309417232121458176568, 10**36)
    exact_err = abs(ln2_exact + Fraction(-math.log(2.0)))
    assert Fraction(delta_lse) >= exact_err, (
        f"Must-Fix 3a violation: delta_v={delta_lse} < exact_err={float(exact_err)}"
    )

    # 3b. Must-Fix 3: Large-argument Interval.sin() containing 2*pi*1000000002 + pi/2
    s_iv = Interval(6283185321.316753, 6283185321.316754).sin()
    assert float(s_iv.hi) == 1.0, f"Must-Fix 3b violation: sin.hi={s_iv.hi}"

    # 3c. Must-Fix 3: Exact rational Chebyshev conversion for comb(57, 25)
    m2c_57 = dict(_mono_to_cheb_1d(57)[57])
    assert m2c_57[7] == Fraction(math.comb(57, 25), 1 << 56), "Must-Fix 3c violation: comb(57, 25) rounded"

    # 4. Must-Fix 4: Theorem 5 transfer shift must not vanish at C = 2^54
    C = float(2**54)
    f_big: Poly = {(0,): C, (1,): 1.0}
    surr_big = solve_dense_stein_sos(1, {}, f_big, order=2)
    trans_big = transfer_nonpoly_bound(surr_big, osc_f=2.0, delta_v=0.25)
    # True mean under V = x/4 is C + coth(1/4) - 4 ≈ C + 0.08298806...
    true_shift_q = Fraction(8298807, 10**8)
    assert Fraction(trans_big.cert_lo) <= Fraction(2**54) + true_shift_q <= Fraction(trans_big.cert_hi), (
        f"Must-Fix 4 violation: [{trans_big.cert_lo}, {trans_big.cert_hi}]"
    )
    # Also test direct transfer from exact point interval [C, C]
    dummy_surr = CertifiedBound(
        primal_lo=C, primal_hi=C, cert_lo=C, cert_hi=C,
        residual_l1_lo=0.0, residual_l1_hi=0.0, min_eig_lo=0.0, min_eig_hi=0.0,
        status_lo="Solved", status_hi="Solved", solve_time_sec=0.0,
        n_moments=3, n_stein_eqs=1, n_psd_blocks=2, max_block_size=2, order=2, dim=1,
    )
    trans_direct = transfer_nonpoly_bound(dummy_surr, osc_f=2.0, delta_v=0.25)
    assert Fraction(trans_direct.cert_lo) < Fraction(2**54)
    assert Fraction(trans_direct.cert_hi) > Fraction(2**54) + true_shift_q

    # 5a. Must-Fix 5: Constant-potential log Z at 1e16 over 100 intervals
    res_big_lz = certify_log_z_ti(
        1, {}, certified_log_z0_uniform(1), {(0,): 1e16}, 1, np.linspace(0.0, 1.0, 101)
    )
    exact_big_lz = Fraction(10**16) + ln2_exact
    assert Fraction(res_big_lz.log_z_lo) <= exact_big_lz <= Fraction(res_big_lz.log_z_hi), (
        f"Must-Fix 5a violation: [{res_big_lz.log_z_lo}, {res_big_lz.log_z_hi}] vs 1e16+ln(2)"
    )

    # 5b. Must-Fix 5: Exact uniform expectation with catastrophic cancellation
    ell_cancel: Poly = {(0,): float(2**54), (2,): 3.0, (4,): -5.0 * float(2**54)}
    assert exact_uniform_expectation_poly_exact(1, ell_cancel) == Fraction(1, 1)
    assert exact_uniform_expectation_poly(1, ell_cancel) == 1.0

    print("[PASS] Astra Round 1 Regressions: all 9 counterexamples certified with 0 violations.")


def test_astra_round2_regressions() -> None:
    """Regression suite reproducing all 4 blocking items from review_astra_round2.md."""
    # 1. Invalid Stein indices in verify_dual_certificate_exact (Astra M1 counterexample)
    invalid_stein_cases = [
        ([(0, (-1,))], np.array([1.0])),   # negative exponent (Astra counterexample)
        ([(0, (-1,))], np.array([0.0])),   # invalid even with zero multiplier
        ([(1, (0,))], np.array([1.0])),    # coord out of range
        ([(-1, (0,))], np.array([1.0])),   # negative coord
        ([(0, (0, 0))], np.array([1.0])),  # wrong beta length
        ([(0, (0.5,))], np.array([1.0])),  # non-int exponent
        ([(True, (0,))], np.array([1.0])), # bool coord
        ([(0, (True,))], np.array([1.0])), # bool exponent
    ]
    for bad_betas, lam in invalid_stein_cases:
        bad_cert = DualCertificate(
            dim=1,
            order=1,
            cliques=[[0]],
            sign=1,
            gamma=1.0,
            stein_betas=bad_betas,  # type: ignore[arg-type]
            lam=lam,
            gram_factors=[np.zeros((2, 2)), np.zeros((1, 1))],
        )
        raised = False
        try:
            verify_dual_certificate_exact(1, {}, {}, bad_cert)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid stein_betas={bad_betas!r}"

    # 2. Invalid delta_w in certify_rational_unbounded_moment + exact rational tanh/ln2
    for bad_dw in [-0.1, float("nan"), float("inf"), float("-inf")]:
        raised = False
        try:
            certify_rational_unbounded_moment(
                1, {}, [2.0], coord=0, power=1, scale=1.0, order=2, delta_w=bad_dw
            )
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for delta_w={bad_dw!r}"

    ln2_ref = Fraction(693147180559945309417232121458176568, 10**36)
    assert _LN2_LO_FRAC < ln2_ref < _LN2_HI_FRAC
    # True tanh(1/8) = 0.124353001771596208046005...
    tanh_ref = Fraction(124353001771596208046005, 10**24)
    t_hi = _tanh_upper_exact(Fraction(1, 8))
    assert tanh_ref < t_hi < tanh_ref + Fraction(1, 10**18)

    # 3. TI must reject bare float log_z0 scalar (Astra M5 dim=11 counterexample)
    raised = False
    try:
        certify_log_z_ti(
            11, {}, 11 * math.log(2.0), {}, 1, [0.0, 1.0], cliques=[[i] for i in range(11)]
        )
    except TypeError:
        raised = True
    assert raised, "Expected TypeError when passing bare float scalar as log_z0"

    res_unif11 = certify_log_z_ti(
        11, {}, certified_log_z0_uniform(11), {}, 1, [0.0, 1.0], cliques=[[i] for i in range(11)]
    )
    assert Fraction(res_unif11.log_z_lo) <= 11 * ln2_ref <= Fraction(res_unif11.log_z_hi), (
        f"dim=11 uniform log Z failed exact enclosure: [{res_unif11.log_z_lo}, {res_unif11.log_z_hi}]"
    )
    # Exact Fraction point certificate is accepted when exact equality is asserted
    res_exact_pt = certify_log_z_ti(1, {}, Fraction(0), {}, 1, [0.0, 1.0])
    assert res_exact_pt.log_z_lo <= 0.0 <= res_exact_pt.log_z_hi and res_exact_pt.width < 1e-8

    # 4. R exact-rational outward-rounding check (Astra M6 0.1 counterexample)
    analyze_r = Path(__file__).resolve().parent.parent / "R" / "analyze.R"
    r_code = f"""
    lines <- readLines({str(analyze_r)!r})
    cut <- grep("^data_dir", lines)[1] - 1L
    eval(parse(text = lines[seq_len(cut)]))
    stopifnot(cmp_decimal_str_to_double("0.1000", 0.1) == -1L)
    stopifnot(fmt_interval_outward(0.1, 0.1, digits = 4) == "[0.1000, 0.1001]")
    stopifnot(fmt_interval_outward(-0.1, -0.1, digits = 4) == "[-0.1001, -0.1000]")
    stopifnot(fmt_interval_outward(0.5, 0.5, digits = 4) == "[0.5000, 0.5000]")
    cat("R_OUTWARD_OK\\n")
    """
    proc = subprocess.run(
        ["Rscript", "-e", r_code],
        cwd=str(analyze_r.parent.parent.parent),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "R_OUTWARD_OK" in proc.stdout, f"R outward check failed: {proc.stdout} {proc.stderr}"

    print("[PASS] Astra Round 2 Regressions: all 4 blocking items verified with 0 violations.")


if __name__ == "__main__":
    test_theorem1_stein_identities()
    test_theorem2_3_dense_1d_and_2d()
    test_theorem4_chordal_chain()
    test_theorem5_nonpoly_transfer()
    test_chebyshev_interval_wrapping_fix()
    test_frontier1_certified_log_z()
    test_frontier2a_unbounded_rational()
    test_astra_round1_regressions()
    test_astra_round2_regressions()
    print("ALL VERIFICATION TESTS PASSED WITH 0 CONTAINMENT VIOLATIONS.")
