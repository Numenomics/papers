"""Upgrade 4: Backport and Empirical Verification of numenomics Rust Optimizations
(from numenomics/crates/numenomics-algo/src/stein_sos.rs):

1. Surjective Stein-inversion fast path (Q = 0, bypassing SDP via triangular back-substitution).
2. Post-factorization dual multiplier (lambda) re-solve against realized L L^T before exact dyadic verification.
3. Strictly lower-triangular zero-pivot Cholesky Gram factor L halving factor entries and cutting dyadic
   rational Gram reconstruction ops by ~3x (m(m+1)(m+2)/6 vs m^2(m+1)/2).
"""

from __future__ import annotations

from fractions import Fraction
import csv
import math
from pathlib import Path
import time
import numpy as np

from stein_sos import (
    DualCertificate,
    Poly,
    _to_fraction,
    _fraction_to_float_down,
    _fraction_to_float_up,
    _build_clique_blocks_monomials,
    monomial_poly,
    multi_indices,
    poly_add_exact,
    poly_partial_exact,
    poly_scale_exact,
    poly_to_exact,
    solve_dense_stein_sos,
    stein_image_poly_exact,
    verify_dual_certificate_exact,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "data"


# ---------------------------------------------------------------------------
# Optimization (a): Surjective Stein-Inversion Fast Path (Q = 0)
# ---------------------------------------------------------------------------

def try_exact_stein_solve_1d(
    p0: list[float], p1: list[float], target_poly: list[float]
) -> tuple[list[float], float, float, float] | None:
    """Exact top-down back-substitution for (A g)(x) = p1(x) g'(x) + p0(x) g(x) = h(x) - c.

    Directly mirrors `try_exact_stein_solve` in `stein_sos.rs`.
    Returns (g_coeffs, c_val, exact_res_l1, elapsed_sec) if surjective on non-constant part.
    """
    t0 = time.perf_counter()
    deg_h = len(target_poly) - 1
    while deg_h > 0 and target_poly[deg_h] == 0.0:
        deg_h -= 1
    if deg_h == 0:
        return [0.0], target_poly[0], 0.0, time.perf_counter() - t0

    deg_p0 = len(p0) - 1
    while deg_p0 > 0 and p0[deg_p0] == 0.0:
        deg_p0 -= 1
    deg_p1 = len(p1) - 1
    while deg_p1 > 0 and p1[deg_p1] == 0.0:
        deg_p1 -= 1
    shift = max(deg_p0, max(0, deg_p1 - 1))
    if shift == 0 or deg_p0 != shift or deg_p1 > shift or p0[shift] == 0.0 or deg_h < shift:
        return None

    out_len = deg_h + 1
    g_len = deg_h - shift + 1
    g = [0.0] * g_len
    rem = [target_poly[k] if k < len(target_poly) else 0.0 for k in range(out_len)]

    def apply_mon(j: int) -> list[float]:
        col = [0.0] * out_len
        for k, c in enumerate(p0):
            if c != 0.0 and k + j < out_len:
                col[k + j] += c
        if j > 0:
            for k, c in enumerate(p1):
                if c != 0.0 and k + j - 1 < out_len:
                    col[k + j - 1] += j * c
        return col

    for j in range(g_len - 1, -1, -1):
        deg_idx = j + shift
        col = apply_mon(j)
        pivot = col[deg_idx]
        if pivot != 0.0:
            gj = rem[deg_idx] / pivot
            g[j] = gj
            for k in range(out_len):
                rem[k] -= gj * col[k]

    max_res = max((abs(v) for v in rem[1:]), default=0.0)
    if max_res > 1e-12:
        return None

    # Exact dyadic verification of c_val and non-constant residual
    p0_q = [_to_fraction(v) for v in p0]
    p1_q = [_to_fraction(v) for v in p1]
    g_q = [_to_fraction(v) for v in g]
    h_q = [_to_fraction(v) for v in target_poly]
    ag_q = [Fraction(0)] * (out_len + shift)
    for j, gj in enumerate(g_q):
        if gj == 0:
            continue
        for k, c in enumerate(p0_q):
            ag_q[k + j] += gj * c
        if j > 0:
            for k, c in enumerate(p1_q):
                ag_q[k + j - 1] += gj * j * c
    c_q = h_q[0] - ag_q[0]
    res_l1_q = Fraction(0)
    for k in range(1, max(len(h_q), len(ag_q))):
        hk = h_q[k] if k < len(h_q) else Fraction(0)
        agk = ag_q[k] if k < len(ag_q) else Fraction(0)
        res_l1_q += abs(hk - agk)

    elapsed = time.perf_counter() - t0
    return g, float(c_q), float(res_l1_q), elapsed


# ---------------------------------------------------------------------------
# Optimization (c): Strictly Lower-Triangular Zero-Pivot Cholesky Factor L
# ---------------------------------------------------------------------------

def psd_cholesky_lower(Q_raw: np.ndarray) -> np.ndarray:
    """Zero-pivot Cholesky-Banachiewicz on symmetrized PSD-projected matrix Q."""
    Q_sym = 0.5 * (Q_raw + Q_raw.T)
    eigvals, eigvecs = np.linalg.eigh(Q_sym)
    Q_psd = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
    Q_psd = 0.5 * (Q_psd + Q_psd.T)

    m = Q_psd.shape[0]
    L = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1):
            s = Q_psd[i, j] - float(np.dot(L[i, :j], L[j, :j]))
            if i == j:
                L[i, i] = math.sqrt(s) if s > 0.0 else 0.0
            else:
                diag = L[j, j]
                L[i, j] = (s / diag) if diag > 1e-14 else 0.0
    return L


def verify_exact_lower_triangular(
    dim: int,
    V_poly: Poly,
    f_poly: Poly,
    cert: DualCertificate,
    L_factors: list[np.ndarray],
    lam_override: np.ndarray | None = None,
    gamma_override: float | None = None,
) -> tuple[float, float, int, float]:
    """Exact dyadic verification exploiting strictly lower-triangular L (k <= min(i, j)).

    Returns (cert_bound, res_l1, mul_add_ops, elapsed_sec).
    """
    t0 = time.perf_counter()
    V_exact = poly_to_exact(V_poly)
    f_exact = poly_to_exact(f_poly)
    dV_exact = [poly_partial_exact(V_exact, i) for i in range(dim)]

    gamma_q = _to_fraction(cert.gamma if gamma_override is None else gamma_override)
    lam_arr = cert.lam if lam_override is None else lam_override

    res = poly_scale_exact(f_exact, Fraction(cert.sign))
    zero = (0,) * dim
    res[zero] = res.get(zero, Fraction(0)) - gamma_q

    for (coord, beta), lam_val in zip(cert.stein_betas, lam_arr):
        lq = _to_fraction(float(lam_val))
        if lq == 0:
            continue
        img = stein_image_poly_exact(dim, coord, beta, dV_exact[coord])
        for a, c in img.items():
            res[a] = res.get(a, Fraction(0)) - lq * c

    block_defs = _build_clique_blocks_monomials(dim, cert.cliques, cert.order)
    mul_ops = 0
    for (m, entries), L in zip(block_defs, L_factors):
        # Convert only lower triangle of L to exact Fraction
        L_q = [[_to_fraction(float(L[i, k])) for k in range(i + 1)] for i in range(m)]
        # Precompute exact upper triangle of Q = L L^T exploiting k <= min(i, j) = i (for i <= j)
        Q_q: dict[tuple[int, int], Fraction] = {}
        for i in range(m):
            li = L_q[i]
            for j in range(i, m):
                lj = L_q[j]
                q_ij = Fraction(0)
                for k in range(i + 1):
                    mul_ops += 1
                    if li[k] != 0 and lj[k] != 0:
                        q_ij += li[k] * lj[k]
                if q_ij != 0:
                    Q_q[(i, j)] = q_ij
        for a, b, s_idx, coeff in entries:
            q_ab = Q_q.get((a, b))
            if q_ab is None:
                continue
            mult = q_ab if a == b else 2 * q_ab
            res[s_idx] = res.get(s_idx, Fraction(0)) - mult * coeff

    res_l1 = sum((abs(v) for v in res.values()), Fraction(0))
    cert_bound_q = gamma_q - res_l1
    elapsed = time.perf_counter() - t0
    return _fraction_to_float_down(cert_bound_q), float(res_l1), mul_ops, elapsed


# ---------------------------------------------------------------------------
# Optimization (b): Post-Factorization Dual Multiplier (lambda) Re-Solve
# ---------------------------------------------------------------------------

def post_factor_resolve_lambda(
    dim: int,
    V_poly: Poly,
    f_poly: Poly,
    cert: DualCertificate,
    L_factors: list[np.ndarray],
) -> tuple[float, np.ndarray]:
    """Re-solve least squares for lambda against realized SOS polynomial s(x) = sum g_l v^T (L_l L_l^T) v."""
    dV_exact = [poly_partial_exact(poly_to_exact(V_poly), i) for i in range(dim)]
    block_defs = _build_clique_blocks_monomials(dim, cert.cliques, cert.order)

    # Reconstruct realized s(x) in float64
    s_poly: dict[tuple[int, ...], float] = {}
    for (m, entries), L in zip(block_defs, L_factors):
        Q = L @ L.T
        for a, b, s_idx, coeff in entries:
            q_ab = float(Q[a, b])
            if q_ab == 0.0:
                continue
            mult = q_ab if a == b else 2.0 * q_ab
            s_poly[s_idx] = s_poly.get(s_idx, 0.0) + mult * coeff

    # Build rem(x) = sign * f(x) - s(x)
    rem: dict[tuple[int, ...], float] = {}
    for a, c in f_poly.items():
        rem[a] = rem.get(a, 0.0) + cert.sign * float(c)
    for a, c in s_poly.items():
        rem[a] = rem.get(a, 0.0) - c

    # Collect all non-constant monomials across rem and Stein images
    stein_imgs = [
        stein_image_poly_exact(dim, coord, beta, dV_exact[coord])
        for coord, beta in cert.stein_betas
    ]
    zero = (0,) * dim
    mon_set = set(rem.keys())
    for img in stein_imgs:
        mon_set.update(img.keys())
    mon_set.discard(zero)
    nonconst_mons = sorted(mon_set)
    mon_to_row = {a: idx for idx, a in enumerate(nonconst_mons)}

    n_rows = len(nonconst_mons)
    n_cols = len(stein_imgs)
    if n_cols == 0 or n_rows == 0:
        return rem.get(zero, 0.0), cert.lam.copy()

    A_mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    for j, img in enumerate(stein_imgs):
        for a, c in img.items():
            if a != zero:
                A_mat[mon_to_row[a], j] = float(c)
    b_vec = np.array([rem.get(a, 0.0) for a in nonconst_mons], dtype=np.float64)

    lam_new, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
    # Recompute constant term gamma_new = rem[0] - sum_j lam_new[j] * img_j[0]
    gamma_new = rem.get(zero, 0.0)
    for j, img in enumerate(stein_imgs):
        if zero in img:
            gamma_new -= float(lam_new[j]) * float(img[zero])
    return gamma_new, lam_new


def run_exp_rust_backport():
    print("=" * 72)
    print("UPGRADE 4: numenomics Rust Optimization Backport Verification")
    print("=" * 72)

    # (a) Surjective Stein-inversion fast path on 1D Gaussian N(mu=0.7, sigma=1.2)
    # Stein operator: (A g)(x) = g'(x) + ((mu - x)/sigma^2) g(x), so p1=[1], p0=[mu/sigma^2, -1/sigma^2]
    mu, sig = 0.7, 1.2
    p1 = [1.0]
    p0 = [mu / (sig * sig), -1.0 / (sig * sig)]
    print("\n--- (a) Surjective Stein-Inversion Fast Path (Q = 0, bypassing SDP) ---")
    for label, h_poly, truth in [
        ("E[X] under N(0.7, 1.2^2)", [0.0, 1.0], 0.7),
        ("E[X^2] under N(0.7, 1.2^2)", [0.0, 0.0, 1.0], 0.7**2 + 1.2**2),
        ("E[X^4] under N(0.7, 1.2^2)", [0.0, 0.0, 0.0, 0.0, 1.0], 0.7**4 + 6 * (0.7**2) * (1.2**2) + 3 * (1.2**4)),
    ]:
        res = try_exact_stein_solve_1d(p0, p1, h_poly)
        assert res is not None
        g, c_val, res_l1, dt = res
        assert abs(c_val - truth) < 1e-13
        print(f"  {label:30s}: c={c_val:.12f} (truth={truth:.12f}), res_l1={res_l1:.2e}, time={dt*1e3:.3f}ms")

    # (b) & (c) Post-factorization lambda re-solve & lower-triangular Cholesky L on Paper 09 targets
    print("\n--- (b) & (c) Lower-Triangular Cholesky L + Post-Factorization Lambda Re-Solve ---")
    targets = [
        ("1d_skewed_quartic_r10", 1, {(4,): -2.0, (3,): -1.5, (2,): 0.5, (1,): 1.2}, {(1,): 1.0}, 10),
        ("1d_bimodal_mod_r10", 1, {(4,): -6.0, (2,): 6.5, (1,): 0.8}, {(1,): 1.0}, 10),
        ("1d_bimodal_deep_r10", 1, {(4,): -36.0, (2,): 39.6, (1,): 0.5}, {(1,): 1.0}, 10),
        ("2d_coupled_quartic_r6", 2, {
            (4, 0): -3.0, (2, 0): 2.5, (1, 0): 0.6,
            (0, 4): -3.0, (0, 2): 2.5, (0, 1): -0.5,
            (1, 1): 1.5,
        }, {(1, 0): 1.0}, 6),
    ]

    rows = []
    for name, dim, V_p, f_p, order in targets:
        b = solve_dense_stein_sos(dim, V_p, f_p, order=order)
        cert = b.cert_lo_data
        assert cert is not None

        # Baseline exact dyadic verification with dense eigendecomposition factors B
        t0 = time.perf_counter()
        bound_dense_q, res_dense_q = verify_dual_certificate_exact(dim, V_p, f_p, cert)
        t_dense = time.perf_counter() - t0
        dense_entries = sum(B.size for B in cert.gram_factors)
        dense_ops = sum(B.shape[0] * (B.shape[0] + 1) // 2 * B.shape[1] for B in cert.gram_factors)

        # Lower-triangular Cholesky L (reconstructed from Q = B B^T)
        L_factors = [psd_cholesky_lower(B @ B.T) for B in cert.gram_factors]
        tri_entries = sum(L.shape[0] * (L.shape[0] + 1) // 2 for L in L_factors)

        # Verify with lower-triangular L (raw lambda)
        bound_tri, res_tri, tri_ops, t_tri = verify_exact_lower_triangular(dim, V_p, f_p, cert, L_factors)

        # Post-factorization lambda re-solve + lower-triangular L
        gamma_new, lam_new = post_factor_resolve_lambda(dim, V_p, f_p, cert, L_factors)
        bound_ref, res_ref, _, t_ref = verify_exact_lower_triangular(
            dim, V_p, f_p, cert, L_factors, lam_override=lam_new, gamma_override=gamma_new
        )

        print(
            f"  {name:22s}: entries {dense_entries:4d}->{tri_entries:4d} ({dense_entries/tri_entries:.2f}x), "
            f"ops {dense_ops:5d}->{tri_ops:5d} ({dense_ops/tri_ops:.2f}x), "
            f"t_ver {t_dense*1e3:.1f}ms->{t_tri*1e3:.1f}ms ({t_dense/t_tri:.2f}x), "
            f"res_l1 {float(res_dense_q):.2e} -> chol {res_tri:.2e} -> resolve {res_ref:.2e}"
        )
        rows.append({
            "target": name,
            "dim": dim,
            "order": order,
            "dense_factor_entries": dense_entries,
            "chol_factor_entries": tri_entries,
            "entry_reduction": dense_entries / tri_entries,
            "dense_dyadic_ops": dense_ops,
            "chol_dyadic_ops": tri_ops,
            "op_reduction": dense_ops / tri_ops,
            "verify_time_dense_ms": t_dense * 1e3,
            "verify_time_chol_ms": t_tri * 1e3,
            "verify_speedup": t_dense / t_tri,
            "res_l1_dense": float(res_dense_q),
            "res_l1_chol": res_tri,
            "res_l1_resolve": res_ref,
            "bound_dense": _fraction_to_float_down(bound_dense_q),
            "bound_resolve": bound_ref,
        })

    out_csv = RESULTS_DIR / "exp_tier1_rust_backport.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    run_exp_rust_backport()
