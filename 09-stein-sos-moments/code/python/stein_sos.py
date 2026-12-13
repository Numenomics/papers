"""Stein-Constrained Lasserre Moment-SOS Hierarchy for Certified Posterior Inference.

Implements the theoretical components of:
"Sampling-Free Certified Global Posterior Inference via Stein-Constrained
Lasserre Moment-SOS Hierarchies":

1. Boundary-vanishing first-order Stein moment equations on K = [-1, 1]^d,
   including Jacobi boundary-weighted densities prod_i (1 - x_i^2)^{alpha_i} exp(W(x))
   for zero-truncation rational compactification of heavy-tailed posteriors on R^d
   (Theorem 1 & Proposition 2).
2. Primal-dual Lasserre Moment-SOS SDP hierarchy solved via Clarabel
   (Theorem 2).
3. A posteriori verified dual SOS certificates with exact dyadic rational
   verification of Q_ell = B_ell B_ell^T >= 0, exact monomial l1 residual
   accounting against the original polynomial (no coefficient pruning), and
   outward binary64 rounding (Theorem 3).
4. Correlative sparsity and chordal clique decomposition for higher-dimensional
   sparse posteriors (Theorem 4).
5. Interval-certified sup-norm enclosures delta_V (using exact rational
   Chebyshev-basis conversion and outward-rounded interval evaluation) and sharp
   Radon-Nikodym expectation transfer osc(f) * tanh(delta_V / 2) with directed
   outward rounding for non-polynomial smooth log-densities (Theorem 5).
6. Sampling-free certified log normalizing constants log Z via Dual-SOS
   Thermodynamic Integration with exact rational uniform moments, exact rational
   Riemann sum assembly, outward rounding, and +/- delta_V transfer (Proposition 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import math
import sys
import time
from typing import Callable, Sequence

import numpy as np


PolyCoeff = float | int | Fraction
Poly = dict[tuple[int, ...], PolyCoeff]
ExactPoly = dict[tuple[int, ...], Fraction]


# ---------------------------------------------------------------------------
# Exact dyadic / rational conversion & outward IEEE-754 rounding helpers
# ---------------------------------------------------------------------------

def _to_fraction(val: PolyCoeff) -> Fraction:
    """Convert a finite float, int, or Fraction to an exact Fraction."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val))
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite value cannot be converted to Fraction: {val}")
    return Fraction(fval)


def _fraction_to_float_down(q: Fraction) -> float:
    """Convert exact Fraction q to the largest binary64 float <= q."""
    f = float(q)
    if math.isnan(f):
        return f
    if math.isinf(f):
        return f if f < 0 else sys.float_info.max
    while Fraction(f) > q:
        f = float(np.nextafter(f, -np.inf))
    return f


def _fraction_to_float_up(q: Fraction) -> float:
    """Convert exact Fraction q to the smallest binary64 float >= q."""
    f = float(q)
    if math.isnan(f):
        return f
    if math.isinf(f):
        return f if f > 0 else -sys.float_info.max
    while Fraction(f) < q:
        f = float(np.nextafter(f, np.inf))
    return f


def _down(x: np.ndarray | float) -> np.ndarray:
    return np.nextafter(np.asarray(x, dtype=np.float64), -np.inf)


def _up(x: np.ndarray | float) -> np.ndarray:
    return np.nextafter(np.asarray(x, dtype=np.float64), np.inf)


def _down2(x: np.ndarray | float) -> np.ndarray:
    """Step down by 2 ULPs to safely enclose libm elementary functions."""
    return np.nextafter(_down(x), -np.inf)


def _up2(x: np.ndarray | float) -> np.ndarray:
    """Step up by 2 ULPs to safely enclose libm elementary functions."""
    return np.nextafter(_up(x), np.inf)


@dataclass(frozen=True)
class DualCertificate:
    """Independently verifiable dual SOS certificate for min sign * E_p[f(X)].

    Each PSD Gram matrix is defined as the exact product Q_ell = B_ell B_ell^T
    from the stored binary64 factor matrix B_ell, guaranteeing Q_ell >= 0
    unconditionally in exact arithmetic.
    """

    dim: int
    order: int
    cliques: list[list[int]]
    gamma: float
    stein_betas: list[tuple[int, tuple[int, ...]]]
    lam: np.ndarray
    gram_factors: list[np.ndarray]
    sign: int = 1  # +1 for lower bound on f, -1 for lower bound on -f


@dataclass(frozen=True)
class CertifiedBound:
    """Certified lower and upper enclosure for E_p[f(X)]."""

    primal_lo: float
    primal_hi: float
    cert_lo: float
    cert_hi: float
    residual_l1_lo: float
    residual_l1_hi: float
    min_eig_lo: float
    min_eig_hi: float
    status_lo: str
    status_hi: str
    solve_time_sec: float
    n_moments: int
    n_stein_eqs: int
    n_psd_blocks: int
    max_block_size: int
    order: int
    dim: int
    delta_v: float = 0.0
    osc_f: float = 0.0
    cert_lo_data: DualCertificate | None = None
    cert_hi_data: DualCertificate | None = None

    @property
    def width(self) -> float:
        return self.cert_hi - self.cert_lo

    @property
    def primal_width(self) -> float:
        return self.primal_hi - self.primal_lo

    @property
    def midpoint(self) -> float:
        return 0.5 * (self.cert_lo + self.cert_hi)

    def contains(self, truth: float | Fraction) -> bool:
        t = _to_fraction(truth)
        return _to_fraction(self.cert_lo) <= t <= _to_fraction(self.cert_hi)


@dataclass(frozen=True)
class CertifiedLogZ:
    """Certified lower and upper enclosure for log Z = log int_K exp(V(x)) dx."""

    log_z_lo: float
    log_z_hi: float
    discretization_gap: float
    sdp_gap: float
    delta_v: float
    max_res_l1: float
    min_eig: float
    n_grid: int
    order: int
    dim: int
    solve_time_sec: float

    @property
    def width(self) -> float:
        return self.log_z_hi - self.log_z_lo

    @property
    def midpoint(self) -> float:
        return 0.5 * (self.log_z_lo + self.log_z_hi)

    def contains(self, truth: float | Fraction) -> bool:
        t = _to_fraction(truth)
        return _to_fraction(self.log_z_lo) <= t <= _to_fraction(self.log_z_hi)


# ---------------------------------------------------------------------------
# Multi-index & polynomial utilities (float and exact rational)
# ---------------------------------------------------------------------------

def multi_indices(dim: int, max_deg: int) -> list[tuple[int, ...]]:
    """All d-dimensional multi-indices with total degree <= max_deg."""
    if max_deg < 0:
        return []
    out: list[tuple[int, ...]] = []
    for deg in range(max_deg + 1):
        _gen_degree(dim, deg, [], out)
    return out


def _gen_degree(
    dim: int, rem_deg: int, prefix: list[int], out: list[tuple[int, ...]]
) -> None:
    if dim == 1:
        out.append(tuple(prefix + [rem_deg]))
        return
    for k in range(rem_deg + 1):
        prefix.append(k)
        _gen_degree(dim - 1, rem_deg - k, prefix, out)
        prefix.pop()


def poly_degree(poly: Poly) -> int:
    return max((sum(a) for a, c in poly.items() if c != 0), default=0)


def poly_to_exact(poly: Poly) -> ExactPoly:
    """Convert a polynomial to exact Fraction coefficients without pruning."""
    out: ExactPoly = {}
    for a, c in poly.items():
        q = _to_fraction(c)
        if q != 0:
            out[a] = out.get(a, Fraction(0)) + q
    return {a: q for a, q in out.items() if q != 0}


def poly_partial_exact(poly: Poly, coord: int) -> ExactPoly:
    """Exact partial derivative d/dx_{coord} of a multivariate polynomial."""
    out: ExactPoly = {}
    for a, c in poly.items():
        if a[coord] > 0 and c != 0:
            a2 = list(a)
            a2[coord] -= 1
            t2 = tuple(a2)
            out[t2] = out.get(t2, Fraction(0)) + _to_fraction(c) * a[coord]
    return {a: q for a, q in out.items() if q != 0}


def poly_partial(poly: Poly, coord: int) -> dict[tuple[int, ...], float]:
    """Partial derivative d/dx_{coord} of a multivariate polynomial (float64)."""
    exact = poly_partial_exact(poly, coord)
    return {a: float(q) for a, q in exact.items() if float(q) != 0.0}


def eval_poly(pts: np.ndarray, poly: Poly) -> np.ndarray:
    """Evaluate a multivariate polynomial at pts of shape (M, d)."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    out = np.zeros(pts.shape[0], dtype=np.float64)
    for a, c in poly.items():
        cf = float(c)
        if cf == 0.0:
            continue
        term = np.full(pts.shape[0], cf, dtype=np.float64)
        for j, power in enumerate(a):
            if power > 0:
                term *= pts[:, j] ** power
        out += term
    return out


def eval_poly_exact(pt: Sequence[PolyCoeff], poly: Poly) -> Fraction:
    """Evaluate a multivariate polynomial at a single point in exact Fraction arithmetic."""
    x = [_to_fraction(v) for v in pt]
    total = Fraction(0)
    for a, c in poly.items():
        q = _to_fraction(c)
        if q == 0:
            continue
        term = q
        for j, power in enumerate(a):
            if power > 0:
                term *= x[j] ** power
        total += term
    return total


def monomial_poly(dim: int, powers: dict[int, int], coeff: PolyCoeff = 1.0) -> Poly:
    """Construct a single-term polynomial coeff * prod_j x_j^{powers[j]}."""
    a = [0] * dim
    for j, p in powers.items():
        a[j] = p
    return {tuple(a): coeff if isinstance(coeff, Fraction) else float(coeff)}


def poly_scale_exact(poly: Poly, c: PolyCoeff) -> ExactPoly:
    """Scale a multivariate polynomial by exact scalar c without pruning."""
    qc = _to_fraction(c)
    if qc == 0:
        return {}
    out: ExactPoly = {}
    for a, v in poly.items():
        val = _to_fraction(v) * qc
        if val != 0:
            out[a] = val
    return out


def poly_scale(poly: Poly, c: float) -> dict[tuple[int, ...], float]:
    """Scale a multivariate polynomial by scalar c without nonzero pruning."""
    exact = poly_scale_exact(poly, c)
    return {a: float(v) for a, v in exact.items() if float(v) != 0.0}


def poly_add_exact(p1: Poly, p2: Poly) -> ExactPoly:
    """Add two multivariate polynomials in exact Fraction arithmetic."""
    out = poly_to_exact(p1)
    for a, v in p2.items():
        q = _to_fraction(v)
        if q != 0:
            out[a] = out.get(a, Fraction(0)) + q
    return {a: v for a, v in out.items() if v != 0}


def poly_add(p1: Poly, p2: Poly) -> dict[tuple[int, ...], float]:
    """Add two multivariate polynomials without nonzero pruning."""
    exact = poly_add_exact(p1, p2)
    return {a: float(v) for a, v in exact.items() if float(v) != 0.0}


def exact_uniform_expectation_poly_exact(dim: int, poly: Poly) -> Fraction:
    """Exact rational E_{Unif([-1, 1]^dim)}[poly(X)] = 2^{-dim} int_{[-1, 1]^dim} poly(x) dx."""
    total = Fraction(0)
    for a, c in poly.items():
        if any(p % 2 == 1 for p in a):
            continue
        denom = 1
        for p in a:
            denom *= p + 1
        total += _to_fraction(c) / denom
    return total


def exact_uniform_expectation_poly(dim: int, poly: Poly) -> float:
    """Exact E_{Unif([-1, 1]^dim)}[poly(X)] computed in exact rational arithmetic."""
    return float(exact_uniform_expectation_poly_exact(dim, poly))


def _validate_stein_index(dim: int, coord: object, beta: object) -> tuple[int, tuple[int, ...]]:
    """Validate Stein coordinate index and multi-index (coord in [0, dim), beta in N_0^dim)."""
    if isinstance(coord, bool) or not isinstance(coord, (int, np.integer)):
        raise ValueError(f"Stein coordinate must be an integer, got {coord!r}.")
    c_int = int(coord)
    if c_int < 0 or c_int >= dim:
        raise ValueError(f"Stein coordinate {c_int} out of range [0, {dim}).")
    if not isinstance(beta, tuple) or len(beta) != dim:
        raise ValueError(f"Stein multi-index beta must be a tuple of length {dim}, got {beta!r}.")
    clean_beta: list[int] = []
    for b in beta:
        if isinstance(b, bool) or not isinstance(b, (int, np.integer)):
            raise ValueError(f"Stein multi-index exponents must be integers, got {beta!r}.")
        b_int = int(b)
        if b_int < 0:
            raise ValueError(f"Stein multi-index exponents must be nonnegative, got {beta!r}.")
        clean_beta.append(b_int)
    return c_int, tuple(clean_beta)


def stein_image_poly_exact(
    dim: int,
    coord: int,
    beta: tuple[int, ...],
    dV_i: ExactPoly,
    alpha_i: Fraction = Fraction(0),
) -> ExactPoly:
    """Exact rational boundary-weighted first-order Stein image T_i^{(alpha)}(x^beta).

    For p(x) prop prod_j (1 - x_j^2)^{alpha_j} exp(V(x)) with alpha_j > -1:
        T_i^{(alpha)}(x^beta) = beta_i x^{beta - e_i}
                                - (beta_i + 2 + 2 * alpha_i) x^{beta + e_i}
                                + (1 - x_i^2) x^beta d_i V(x).
    Performs zero pruning of nonzero terms.
    """
    coord, beta = _validate_stein_index(dim, coord, beta)
    res: ExactPoly = {}
    if beta[coord] > 0:
        b_m = list(beta)
        b_m[coord] -= 1
        t_m = tuple(b_m)
        res[t_m] = res.get(t_m, Fraction(0)) + Fraction(beta[coord])
    b_p = list(beta)
    b_p[coord] += 1
    t_p = tuple(b_p)
    res[t_p] = res.get(t_p, Fraction(0)) - (Fraction(beta[coord] + 2) + 2 * alpha_i)

    for g, cg in dV_i.items():
        if cg == 0:
            continue
        a1 = tuple(beta[k] + g[k] for k in range(dim))
        a2_list = list(a1)
        a2_list[coord] += 2
        a2 = tuple(a2_list)
        res[a1] = res.get(a1, Fraction(0)) + cg
        res[a2] = res.get(a2, Fraction(0)) - cg

    return {a: c for a, c in res.items() if c != 0}


def stein_image_poly(
    dim: int,
    coord: int,
    beta: tuple[int, ...],
    dV_i: Poly,
    alpha_i: PolyCoeff = 0.0,
) -> dict[tuple[int, ...], float]:
    """Compute boundary-weighted first-order Stein image T_i^{(alpha)}(x^beta) without pruning."""
    exact = stein_image_poly_exact(
        dim, coord, beta, poly_to_exact(dV_i), _to_fraction(alpha_i)
    )
    return {a: float(c) for a, c in exact.items() if float(c) != 0.0}


# ---------------------------------------------------------------------------
# Clarabel svec / PSD helpers & exact PSD certification
# ---------------------------------------------------------------------------

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2 = 1.0 / _SQRT2


def _svec_index(i: int, j: int) -> int:
    """Column-major upper-triangle index for i <= j."""
    if i > j:
        i, j = j, i
    return j * (j + 1) // 2 + i


def _svec_to_sym(z_block: np.ndarray, n: int) -> np.ndarray:
    """Unpack Clarabel PSDTriangleConeT svec into an n x n symmetric matrix."""
    Q = np.zeros((n, n), dtype=np.float64)
    idx = 0
    for j in range(n):
        for i in range(j + 1):
            val = z_block[idx]
            if i == j:
                Q[i, i] = val
            else:
                v = val * _INV_SQRT2
                Q[i, j] = v
                Q[j, i] = v
            idx += 1
    return Q


def _is_exact_psd_rational(Q: np.ndarray) -> bool:
    """Exact rational positive-semidefiniteness check via symmetric Gaussian elimination."""
    n = Q.shape[0]
    if n == 0:
        return True
    A = [[_to_fraction(float(Q[i, j])) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False

    active = list(range(n))
    while active:
        best = max(active, key=lambda idx: A[idx][idx])
        piv = A[best][best]
        if piv < 0:
            return False
        if piv == 0:
            for i in active:
                for j in active:
                    if A[i][j] != 0:
                        return False
            return True
        active.remove(best)
        for i in active:
            ai = A[i][best]
            if ai == 0:
                continue
            factor = ai / piv
            for j in active:
                if j >= i:
                    val = A[i][j] - factor * A[best][j]
                    A[i][j] = val
                    A[j][i] = val
    return True


def _factor_psd_certified(Q: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute a float64 factor B such that exact Q_exact = B @ B.T is unconditionally PSD.

    Returns (B, min_eig_est) where min_eig_est >= 0.0 is the minimum clipped
    eigenvalue of Q_sym. Because Q_exact = B B^T is evaluated in exact dyadic
    arithmetic during certificate verification, v^T Q_exact v = ||B^T v||_2^2 >= 0
    holds identically for every real vector v.
    """
    Q_sym = 0.5 * (Q + Q.T)
    eigvals, eigvecs = np.linalg.eigh(Q_sym)
    eigvals_pos = np.maximum(eigvals, 0.0)
    B = np.asarray(eigvecs * np.sqrt(eigvals_pos), dtype=np.float64)
    return B, float(np.min(eigvals_pos))


def _project_psd_certified(Q: np.ndarray) -> tuple[np.ndarray, float]:
    """Project symmetric matrix Q onto the PSD cone and certify PSD in exact arithmetic.

    Verifies positive semidefiniteness of the returned binary64 matrix using
    exact rational symmetric Gaussian elimination (adding a minimal diagonal
    shift only if IEEE-754 reconstruction introduces a negative minor).
    """
    Q_sym = 0.5 * (Q + Q.T)
    eigvals, eigvecs = np.linalg.eigh(Q_sym)
    eigvals_pos = np.maximum(eigvals, 0.0)
    Q_psd = (eigvecs * eigvals_pos) @ eigvecs.T
    Q_psd = 0.5 * (Q_psd + Q_psd.T)

    scale = max(1.0, float(np.max(eigvals_pos))) if eigvals_pos.size > 0 else 1.0
    min_eig = float(np.linalg.eigvalsh(Q_psd)[0]) if Q_psd.size > 0 else 0.0

    shift = max(0.0, -min_eig) + 1e-15 * scale
    while min_eig < 0.0 or not _is_exact_psd_rational(Q_psd):
        Q_psd = Q_psd.copy()
        Q_psd[np.diag_indices_from(Q_psd)] += shift
        min_eig = float(np.linalg.eigvalsh(Q_psd)[0])
        shift *= 2.0

    return Q_psd, max(0.0, min_eig)


def _exact_gram_from_factor(B: np.ndarray) -> list[list[Fraction]]:
    """Compute exact upper-triangular entries of Q = B @ B.T in exact dyadic arithmetic.

    Uses exact scaled integer arithmetic when exponent spread is moderate (fast,
    zero GCD overhead) and falls back to exact Fraction arithmetic otherwise.
    """
    n = B.shape[0]
    m = B.shape[1]
    max_k = 0
    ratios: list[list[tuple[int, int]]] = []
    for i in range(n):
        row_r: list[tuple[int, int]] = []
        for j in range(m):
            val = float(B[i, j])
            if not math.isfinite(val):
                raise ValueError("Non-finite entry in Gram factor matrix.")
            if val == 0.0:
                row_r.append((0, 0))
            else:
                num, den = val.as_integer_ratio()
                k = den.bit_length() - 1
                if k > max_k:
                    max_k = k
                row_r.append((num, k))
        ratios.append(row_r)

    Q_exact: list[list[Fraction]] = [[Fraction(0)] * n for _ in range(n)]
    if max_k <= 4000:
        M_int = [
            [num << (max_k - k) if num != 0 else 0 for num, k in row_r]
            for row_r in ratios
        ]
        denom = 1 << (2 * max_k)
        for a in range(n):
            ra = M_int[a]
            for b in range(a, n):
                rb = M_int[b]
                dot = 0
                for j in range(m):
                    dot += ra[j] * rb[j]
                if dot != 0:
                    Q_exact[a][b] = Fraction(dot, denom)
    else:
        B_frac = [
            [Fraction(num, 1 << k) if num != 0 else Fraction(0) for num, k in row_r]
            for row_r in ratios
        ]
        for a in range(n):
            ra = B_frac[a]
            for b in range(a, n):
                rb = B_frac[b]
                s = Fraction(0)
                for j in range(m):
                    s += ra[j] * rb[j]
                Q_exact[a][b] = s
    return Q_exact


# ---------------------------------------------------------------------------
# Standalone Independent Exact Dual Certificate Verifier (Theorem 3)
# ---------------------------------------------------------------------------

def _build_clique_blocks_monomials(
    dim: int,
    cliques: list[list[int]],
    order: int,
) -> list[tuple[int, list[tuple[int, int, tuple[int, ...], int]]]]:
    """Build moment and localizing PSD block definitions keyed by exact multi-indices."""
    psd_blocks: list[tuple[int, list[tuple[int, int, tuple[int, ...], int]]]] = []
    for clique in cliques:
        k = len(clique)
        local_r = multi_indices(k, order)
        lifted_r: list[tuple[int, ...]] = []
        for la in local_r:
            ga = [0] * dim
            for pos, var in enumerate(clique):
                ga[var] = la[pos]
            lifted_r.append(tuple(ga))

        n0 = len(lifted_r)
        m_entries: list[tuple[int, int, tuple[int, ...], int]] = []
        for a in range(n0):
            aa = lifted_r[a]
            for b in range(a, n0):
                ab = lifted_r[b]
                s_idx = tuple(aa[j] + ab[j] for j in range(dim))
                m_entries.append((a, b, s_idx, 1))
        psd_blocks.append((n0, m_entries))

        if order >= 1:
            local_rm1 = multi_indices(k, order - 1)
            lifted_rm1: list[tuple[int, ...]] = []
            for la in local_rm1:
                ga = [0] * dim
                for pos, var in enumerate(clique):
                    ga[var] = la[pos]
                lifted_rm1.append(tuple(ga))
            n1 = len(lifted_rm1)
            for var in clique:
                loc_entries: list[tuple[int, int, tuple[int, ...], int]] = []
                for a in range(n1):
                    aa = lifted_rm1[a]
                    for b in range(a, n1):
                        ab = lifted_rm1[b]
                        s_idx = [aa[j] + ab[j] for j in range(dim)]
                        t1 = tuple(s_idx)
                        s_idx[var] += 2
                        t2 = tuple(s_idx)
                        loc_entries.append((a, b, t1, 1))
                        loc_entries.append((a, b, t2, -1))
                psd_blocks.append((n1, loc_entries))
    return psd_blocks


def verify_dual_certificate_exact(
    dim: int,
    V_poly: Poly,
    f_poly: Poly,
    cert: DualCertificate,
    alphas_weight: Sequence[PolyCoeff] | None = None,
) -> tuple[Fraction, Fraction]:
    """Independently verify a DualCertificate in exact rational arithmetic.

    Reconstructs every Stein identity T_i^{(alpha)}(x^beta) directly from the
    original (V_poly, alphas_weight) with zero coefficient pruning, forms every
    Gram matrix as the exact PSD product Q_ell = B_ell B_ell^T, and computes
    the exact monomial-basis residual polynomial:
        r(x) = sign * f(x) - gamma - sum_k lam_k T_k(x) - sum_ell <B_ell B_ell^T, M_ell(x)>.
    Returns (exact_lower_bound, exact_residual_l1) where
        exact_lower_bound = Fraction(gamma) - exact_residual_l1 <= E_p[sign * f(X)].
    """
    if cert.dim != dim:
        raise ValueError(f"Certificate dim {cert.dim} != problem dim {dim}.")
    if cert.sign not in (1, -1):
        raise ValueError(f"Certificate sign must be +1 or -1, got {cert.sign}.")

    if alphas_weight is None:
        w_alphas = [Fraction(0)] * dim
    else:
        if len(alphas_weight) != dim:
            raise ValueError(f"Expected {dim} boundary weights, got {len(alphas_weight)}.")
        w_alphas = [_to_fraction(a) for a in alphas_weight]
        if any(a <= -1 for a in w_alphas):
            raise ValueError("All Jacobi boundary weights alpha_i must satisfy alpha_i > -1.")

    res: ExactPoly = {}
    sign_q = Fraction(cert.sign)
    for a, c in f_poly.items():
        q = sign_q * _to_fraction(c)
        if q != 0:
            res[a] = res.get(a, Fraction(0)) + q

    zero_mon = (0,) * dim
    gamma_q = _to_fraction(cert.gamma)
    res[zero_mon] = res.get(zero_mon, Fraction(0)) - gamma_q

    dV_exact = [poly_partial_exact(V_poly, i) for i in range(dim)]
    if len(cert.stein_betas) != len(cert.lam):
        raise ValueError("Mismatch between stein_betas and lam length.")
    for entry, lk_raw in zip(cert.stein_betas, cert.lam):
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"Each stein_betas entry must be a (coord, beta) pair, got {entry!r}.")
        coord, beta = _validate_stein_index(dim, entry[0], entry[1])
        lk = _to_fraction(float(lk_raw))
        if lk == 0:
            continue
        img = stein_image_poly_exact(dim, coord, beta, dV_exact[coord], alpha_i=w_alphas[coord])
        for mon, coeff in img.items():
            res[mon] = res.get(mon, Fraction(0)) - lk * coeff

    psd_blocks = _build_clique_blocks_monomials(dim, cert.cliques, cert.order)
    if len(psd_blocks) != len(cert.gram_factors):
        raise ValueError("Mismatch between clique PSD block count and gram_factors.")

    for (n_blk, entries), B in zip(psd_blocks, cert.gram_factors):
        if B.shape[0] != n_blk:
            raise ValueError(f"Gram factor row dimension {B.shape[0]} != block size {n_blk}.")
        Q_exact = _exact_gram_from_factor(B)
        for a, b, mon, coeff in entries:
            q_ab = Q_exact[a][b]
            if q_ab == 0:
                continue
            mult = coeff if a == b else 2 * coeff
            res[mon] = res.get(mon, Fraction(0)) - mult * q_ab

    res_l1 = sum((abs(v) for v in res.values()), Fraction(0))
    return gamma_q - res_l1, res_l1


def verify_dual_certificate(
    dim: int,
    V_poly: Poly,
    f_poly: Poly,
    cert: DualCertificate,
    alphas_weight: Sequence[PolyCoeff] | None = None,
) -> tuple[float, float]:
    """Independently verify a DualCertificate and return outward-rounded (cert_bound, res_l1)."""
    bound_q, res_l1_q = verify_dual_certificate_exact(
        dim=dim, V_poly=V_poly, f_poly=f_poly, cert=cert, alphas_weight=alphas_weight
    )
    return _fraction_to_float_down(bound_q), _fraction_to_float_up(res_l1_q)


# ---------------------------------------------------------------------------
# Generic Clique-Structured (and Dense) Stein-Lasserre SDP Builder & Verifier
# ---------------------------------------------------------------------------

def _solve_one_direction(
    dim: int,
    order: int,
    cliques: list[list[int]],
    V_poly: Poly,
    f_poly: Poly,
    alphas_weight: Sequence[PolyCoeff] | None,
    sign: int,
    alphas: list[tuple[int, ...]],
    alpha_to_idx: dict[tuple[int, ...], int],
    stein_betas: list[tuple[int, tuple[int, ...]]],
    stein_rows: list[dict[int, float]],
    psd_blocks: list[tuple[int, list[tuple[int, int, int, float]]]],
    c_vec: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> tuple[float, float, float, float, str, DualCertificate]:
    """Solve min c^T m and compute an exact a posteriori verified dual SOS lower bound."""
    import clarabel
    import scipy.sparse as sp

    N = len(alphas)
    n_stein = len(stein_rows)
    n_eq = 1 + n_stein

    rows_i: list[int] = []
    cols_j: list[int] = []
    vals: list[float] = []

    # Equality 0: m_0 = 1
    rows_i.append(0)
    cols_j.append(alpha_to_idx[(0,) * dim])
    vals.append(1.0)

    # Equality 1..n_stein: A_stein m = 0
    for k, row_dict in enumerate(stein_rows):
        r_idx = 1 + k
        for m_idx, val in row_dict.items():
            rows_i.append(r_idx)
            cols_j.append(m_idx)
            vals.append(val)

    b_list: list[float] = [1.0] + [0.0] * n_stein
    cones: list = [clarabel.ZeroConeT(n_eq)]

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
    b = np.asarray(b_list, dtype=np.float64)
    P = sp.csc_matrix((N, N), dtype=np.float64)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol
    settings.max_iter = max_iter

    solver = clarabel.DefaultSolver(P, c_vec.astype(np.float64), A, b, cones, settings)
    sol = solver.solve()

    primal_obj = float(c_vec @ np.asarray(sol.x, dtype=np.float64))
    z = np.asarray(sol.z, dtype=np.float64)

    gamma = float(-z[0])
    lam = np.asarray(-z[1 : 1 + n_stein], dtype=np.float64)

    gram_factors: list[np.ndarray] = []
    min_eig_all = float("inf")
    for start, end, n_blk in block_slices:
        Q_raw = _svec_to_sym(z[start:end], n_blk)
        B, min_eig = _factor_psd_certified(Q_raw)
        gram_factors.append(B)
        if min_eig < min_eig_all:
            min_eig_all = min_eig

    if not math.isfinite(min_eig_all):
        min_eig_all = 0.0

    cert = DualCertificate(
        dim=dim,
        order=order,
        cliques=[list(c) for c in cliques],
        gamma=gamma,
        stein_betas=list(stein_betas),
        lam=lam,
        gram_factors=gram_factors,
        sign=sign,
    )
    cert_bound, residual_l1 = verify_dual_certificate(
        dim=dim,
        V_poly=V_poly,
        f_poly=f_poly,
        cert=cert,
        alphas_weight=alphas_weight,
    )
    return primal_obj, cert_bound, residual_l1, min_eig_all, str(sol.status), cert


def _build_clique_blocks(
    dim: int,
    cliques: list[list[int]],
    order: int,
    alpha_to_idx: dict[tuple[int, ...], int],
) -> list[tuple[int, list[tuple[int, int, int, float]]]]:
    """Build moment and localizing PSD blocks for a list of variable cliques."""
    raw_blocks = _build_clique_blocks_monomials(dim, cliques, order)
    psd_blocks: list[tuple[int, list[tuple[int, int, int, float]]]] = []
    for n_blk, entries in raw_blocks:
        psd_blocks.append(
            (n_blk, [(a, b, alpha_to_idx[mon], float(coeff)) for a, b, mon, coeff in entries])
        )
    return psd_blocks


def solve_dense_stein_sos(
    dim: int,
    V_poly: Poly,
    f_poly: Poly,
    order: int,
    tol: float = 1e-10,
    alphas_weight: Sequence[PolyCoeff] | None = None,
) -> CertifiedBound:
    """Solve dense Stein-Constrained Lasserre Moment-SOS SDP on [-1, 1]^dim."""
    return solve_sparse_stein_sos(
        dim=dim,
        V_poly=V_poly,
        f_poly=f_poly,
        order=order,
        cliques=[list(range(dim))],
        tol=tol,
        alphas_weight=alphas_weight,
    )


def correlative_sparsity_graph(dim: int, V_poly: Poly) -> list[set[int]]:
    """Adjacency list of the correlative sparsity graph G_V."""
    adj: list[set[int]] = [set() for _ in range(dim)]
    for a, c in V_poly.items():
        if c == 0:
            continue
        active = [j for j in range(dim) if a[j] > 0]
        for idx_u in range(len(active)):
            for idx_v in range(idx_u + 1, len(active)):
                u, v = active[idx_u], active[idx_v]
                adj[u].add(v)
                adj[v].add(u)
    return adj


def connected_components(dim: int, V_poly: Poly) -> list[list[int]]:
    """Connected components of the correlative sparsity graph G_V."""
    adj = correlative_sparsity_graph(dim, V_poly)
    visited = [False] * dim
    comps: list[list[int]] = []
    for s in range(dim):
        if visited[s]:
            continue
        comp: list[int] = []
        stack = [s]
        visited[s] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comps.append(sorted(comp))
    return comps


def chordal_cliques_from_graph(dim: int, adj: list[set[int]]) -> list[list[int]]:
    """Compute maximal cliques via minimum-degree elimination (chordal completion)."""
    rem = set(range(dim))
    fill_adj = [set(nbrs) for nbrs in adj]
    raw_cliques: list[set[int]] = []

    while rem:
        v = min(rem, key=lambda u: (len(fill_adj[u] & rem), u))
        nbrs = fill_adj[v] & rem
        clique = {v} | nbrs
        raw_cliques.append(clique)
        nbr_list = list(nbrs)
        for i in range(len(nbr_list)):
            for j in range(i + 1, len(nbr_list)):
                u1, u2 = nbr_list[i], nbr_list[j]
                fill_adj[u1].add(u2)
                fill_adj[u2].add(u1)
        rem.remove(v)

    maximal: list[list[int]] = []
    for c in raw_cliques:
        if not any(c < other for other in raw_cliques):
            cs = sorted(c)
            if cs not in maximal:
                maximal.append(cs)
    return maximal


def solve_sparse_stein_sos(
    dim: int,
    V_poly: Poly,
    f_poly: Poly,
    order: int,
    cliques: list[list[int]] | None = None,
    tol: float = 1e-10,
    alphas_weight: Sequence[PolyCoeff] | None = None,
) -> CertifiedBound:
    """Solve chordal-clique sparse Stein-Lasserre Moment-SOS SDP on [-1, 1]^dim.

    Every clique I_k gets its own moment matrix M_r(m; I_k) >= 0 and localizing
    matrices M_{r-1}((1 - x_i^2) m; I_k) >= 0. All Stein identities T_i^{(alpha)}(x^beta)
    whose monomials lie completely within the union of clique moment spaces are
    enforced, and the dual SOS certificate is verified in exact rational arithmetic
    against the original (V_poly, f_poly, alphas_weight).
    """
    t0 = time.perf_counter()
    if alphas_weight is None:
        w_alphas_exact = [Fraction(0)] * dim
    else:
        if len(alphas_weight) != dim:
            raise ValueError(f"Expected {dim} boundary weights, got {len(alphas_weight)}.")
        w_alphas_exact = [_to_fraction(a) for a in alphas_weight]
        if any(a <= -1 for a in w_alphas_exact):
            raise ValueError("All Jacobi boundary weights alpha_i must satisfy alpha_i > -1.")

    if cliques is None:
        adj = correlative_sparsity_graph(dim, V_poly)
        cliques = chordal_cliques_from_graph(dim, adj)

    max_deg = 2 * order

    alpha_set: set[tuple[int, ...]] = set()
    for clique in cliques:
        k = len(clique)
        for la in multi_indices(k, max_deg):
            ga = [0] * dim
            for pos, var in enumerate(clique):
                ga[var] = la[pos]
            alpha_set.add(tuple(ga))
    for a in f_poly:
        if sum(a) > max_deg:
            raise ValueError(
                f"Observable degree {sum(a)} exceeds 2*order={max_deg}."
            )
        if a not in alpha_set:
            raise ValueError(
                f"Observable monomial {a} is not supported on any clique {cliques}."
            )

    alphas = sorted(alpha_set, key=lambda a: (sum(a), a))
    alpha_to_idx = {a: idx for idx, a in enumerate(alphas)}

    dV_exact = [poly_partial_exact(V_poly, i) for i in range(dim)]

    stein_betas: list[tuple[int, tuple[int, ...]]] = []
    stein_rows: list[dict[int, float]] = []
    seen_betas: set[tuple[int, tuple[int, ...]]] = set()

    for i in range(dim):
        dV_i = dV_exact[i]
        deg_dVi = poly_degree(dV_i)
        max_b = max_deg - 2 - deg_dVi
        if max_b < 0:
            continue

        cand_cliques = [c for c in cliques if i in c]
        for clique in cand_cliques:
            k = len(clique)
            for la in multi_indices(k, max_b):
                ga = [0] * dim
                for pos, var in enumerate(clique):
                    ga[var] = la[pos]
                beta = tuple(ga)
                if (i, beta) in seen_betas:
                    continue
                seen_betas.add((i, beta))

                img = stein_image_poly_exact(dim, i, beta, dV_i, alpha_i=w_alphas_exact[i])
                if not img:
                    continue
                if all(a in alpha_to_idx for a in img):
                    row = {alpha_to_idx[a]: float(c) for a, c in img.items() if float(c) != 0.0}
                    if row:
                        stein_betas.append((i, beta))
                        stein_rows.append(row)

    psd_blocks = _build_clique_blocks(dim, cliques, order, alpha_to_idx)

    c_vec = np.zeros(len(alphas), dtype=np.float64)
    for a, c in f_poly.items():
        c_vec[alpha_to_idx[a]] += float(c)

    p_lo, cert_lo, res_lo, eig_lo, st_lo, cert_lo_data = _solve_one_direction(
        dim, order, cliques, V_poly, f_poly, alphas_weight, +1,
        alphas, alpha_to_idx, stein_betas, stein_rows, psd_blocks, c_vec, tol=tol
    )
    p_hi_neg, cert_hi_neg, res_hi, eig_hi, st_hi, cert_hi_data = _solve_one_direction(
        dim, order, cliques, V_poly, f_poly, alphas_weight, -1,
        alphas, alpha_to_idx, stein_betas, stein_rows, psd_blocks, -c_vec, tol=tol
    )

    elapsed = time.perf_counter() - t0
    max_blk = max((n_blk for n_blk, _ in psd_blocks), default=0)

    return CertifiedBound(
        primal_lo=p_lo,
        primal_hi=-p_hi_neg,
        cert_lo=cert_lo,
        cert_hi=-cert_hi_neg,
        residual_l1_lo=res_lo,
        residual_l1_hi=res_hi,
        min_eig_lo=eig_lo,
        min_eig_hi=eig_hi,
        status_lo=st_lo,
        status_hi=st_hi,
        solve_time_sec=elapsed,
        n_moments=len(alphas),
        n_stein_eqs=len(stein_rows),
        n_psd_blocks=len(psd_blocks),
        max_block_size=max_blk,
        order=order,
        dim=dim,
        cert_lo_data=cert_lo_data,
        cert_hi_data=cert_hi_data,
    )


# ---------------------------------------------------------------------------
# Certified Interval Arithmetic & Non-Polynomial Potential Transfer (Thm 5)
# ---------------------------------------------------------------------------

_PI_FRAC = Fraction(31415926535897932384626433832795028841971693993751, 10**49)


class Interval:
    """Vectorized IEEE-754 outward-rounded interval arithmetic [lo, hi]."""

    def __init__(self, lo: np.ndarray | float, hi: np.ndarray | float | None = None):
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = self.lo.copy() if hi is None else np.asarray(hi, dtype=np.float64)
        if np.any(np.isnan(self.lo)) or np.any(np.isnan(self.hi)):
            raise ValueError("Interval endpoints cannot be NaN.")
        if np.any(self.lo > self.hi):
            raise ValueError("Invalid interval with lo > hi.")

    @classmethod
    def from_fraction(cls, q: Fraction | str | int | float) -> Interval:
        """Construct the tightest binary64 interval enclosing exact rational q."""
        qf = Fraction(q) if isinstance(q, str) else _to_fraction(q)
        return cls(_fraction_to_float_down(qf), _fraction_to_float_up(qf))

    def __add__(self, other: Interval | float) -> Interval:
        if not isinstance(other, Interval):
            other = Interval(other)
        return Interval(_down(self.lo + other.lo), _up(self.hi + other.hi))

    def __radd__(self, other: float) -> Interval:
        return self.__add__(other)

    def __sub__(self, other: Interval | float) -> Interval:
        if not isinstance(other, Interval):
            other = Interval(other)
        return Interval(_down(self.lo - other.hi), _up(self.hi - other.lo))

    def __rsub__(self, other: float) -> Interval:
        return Interval(other).__sub__(self)

    def __neg__(self) -> Interval:
        return Interval(-self.hi, -self.lo)

    def __mul__(self, other: Interval | float) -> Interval:
        if not isinstance(other, Interval):
            other = Interval(other)
        p1 = self.lo * other.lo
        p2 = self.lo * other.hi
        p3 = self.hi * other.lo
        p4 = self.hi * other.hi
        lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
        hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
        return Interval(_down(lo), _up(hi))

    def __rmul__(self, other: float) -> Interval:
        return self.__mul__(other)

    def __truediv__(self, other: Interval | float) -> Interval:
        if not isinstance(other, Interval):
            other = Interval(other)
        if np.any((other.lo <= 0.0) & (other.hi >= 0.0)):
            raise ZeroDivisionError("Interval division by interval containing zero.")
        inv = Interval(_down(1.0 / other.hi), _up(1.0 / other.lo))
        return self * inv

    def __rtruediv__(self, other: float) -> Interval:
        return Interval(other).__truediv__(self)

    def pow_int(self, n: int) -> Interval:
        if n < 0:
            return Interval(1.0) / self.pow_int(-n)
        if n == 0:
            return Interval(np.ones_like(self.lo), np.ones_like(self.hi))
        if n == 1:
            return self
        if n == 2:
            contains_zero = (self.lo <= 0.0) & (self.hi >= 0.0)
            p_lo = self.lo * self.lo
            p_hi = self.hi * self.hi
            lo = np.where(contains_zero, 0.0, _down(np.minimum(p_lo, p_hi)))
            hi = _up(np.maximum(p_lo, p_hi))
            return Interval(lo, hi)

        # Repeated squaring using outward-rounded interval multiplication
        def _pow_pos(iv: Interval, exp_n: int) -> Interval:
            res = Interval(np.ones_like(iv.lo), np.ones_like(iv.hi))
            base = iv
            k = exp_n
            while k > 0:
                if k & 1:
                    res = res * base
                k >>= 1
                if k > 0:
                    base = base.pow_int(2)
            return res

        if n % 2 == 1:
            lo_iv = _pow_pos(Interval(self.lo, self.lo), n)
            hi_iv = _pow_pos(Interval(self.hi, self.hi), n)
            return Interval(lo_iv.lo, hi_iv.hi)
        # Even power
        contains_zero = (self.lo <= 0.0) & (self.hi >= 0.0)
        lo_iv = _pow_pos(Interval(self.lo, self.lo), n)
        hi_iv = _pow_pos(Interval(self.hi, self.hi), n)
        lo = np.where(contains_zero, 0.0, np.minimum(lo_iv.lo, hi_iv.lo))
        hi = np.maximum(lo_iv.hi, hi_iv.hi)
        return Interval(lo, hi)

    def exp(self) -> Interval:
        lo = np.maximum(0.0, _down2(np.exp(self.lo)))
        hi = _up2(np.exp(self.hi))
        return Interval(lo, hi)

    def log(self) -> Interval:
        if np.any(self.lo <= 0.0):
            raise ValueError("Interval log of non-positive interval.")
        return Interval(_down2(np.log(self.lo)), _up2(np.log(self.hi)))

    def sin(self) -> Interval:
        """Rigorous enclosure of sin([lo, hi]) with outward interval range reduction."""
        half_pi = Interval.from_fraction(_PI_FRAC / 2)
        two_pi = Interval.from_fraction(_PI_FRAC * 2)

        w = _up(self.hi - self.lo)
        full = w >= two_pi.lo

        s_lo_raw = np.minimum(_down2(np.sin(self.lo)), _down2(np.sin(self.hi)))
        s_hi_raw = np.maximum(_up2(np.sin(self.lo)), _up2(np.sin(self.hi)))

        # Check if there exists integer k such that pi/2 + 2*pi*k in [lo, hi]
        q_max = (self - half_pi) / two_pi
        has_max = np.ceil(q_max.lo) <= np.floor(q_max.hi)

        # Check if there exists integer k such that -pi/2 + 2*pi*k in [lo, hi]
        q_min = (self + half_pi) / two_pi
        has_min = np.ceil(q_min.lo) <= np.floor(q_min.hi)

        lo = np.where(full | has_min, -1.0, np.maximum(-1.0, s_lo_raw))
        hi = np.where(full | has_max, 1.0, np.minimum(1.0, s_hi_raw))
        return Interval(lo, hi)

    def cos(self) -> Interval:
        half_pi = Interval.from_fraction(_PI_FRAC / 2)
        return (self + half_pi).sin()

    def sqrt(self) -> Interval:
        if np.any(self.lo < 0.0):
            raise ValueError("Interval sqrt of negative interval.")
        lo = np.where(self.lo == 0.0, 0.0, _down(np.sqrt(self.lo)))
        hi = _up(np.sqrt(self.hi))
        return Interval(lo, hi)

    def arccos(self) -> Interval:
        if np.any((self.lo < -1.0) | (self.hi > 1.0)):
            raise ValueError("Interval arccos outside [-1, 1].")
        pi_hi = _fraction_to_float_up(_PI_FRAC)
        lo = np.where(self.hi >= 1.0, 0.0, np.maximum(0.0, _down2(np.arccos(self.hi))))
        hi = np.where(
            self.lo <= -1.0,
            pi_hi,
            np.minimum(pi_hi, _up2(np.arccos(self.lo))),
        )
        return Interval(lo, hi)

    def atanh(self) -> Interval:
        if np.any((self.lo <= -1.0) | (self.hi >= 1.0)):
            raise ValueError("Interval atanh outside (-1, 1).")
        return Interval(_down2(np.arctanh(self.lo)), _up2(np.arctanh(self.hi)))


def interval_logsumexp2(a: Interval, b: Interval) -> Interval:
    """Outward-rounded interval enclosure of log(exp(a) + exp(b)) without cancellation loss."""
    m = np.maximum(a.hi, b.hi)
    m_iv = Interval(m, m)
    # log(exp(x) + exp(y)) is monotonically increasing in both arguments:
    # evaluate lower corner (a.lo, b.lo) and upper corner (a.hi, b.hi) using
    # full outward-rounded interval arithmetic so cancellation is enclosed.
    a_lo_s = Interval(a.lo, a.lo) - m_iv
    b_lo_s = Interval(b.lo, b.lo) - m_iv
    lo_iv = m_iv + (a_lo_s.exp() + b_lo_s.exp()).log()

    a_hi_s = Interval(a.hi, a.hi) - m_iv
    b_hi_s = Interval(b.hi, b.hi) - m_iv
    hi_iv = m_iv + (a_hi_s.exp() + b_hi_s.exp()).log()
    return Interval(lo_iv.lo, hi_iv.hi)


def _mono_to_cheb_1d(max_deg: int) -> list[list[tuple[int, Fraction]]]:
    """Exact rational dyadic expansion x^n = sum_m C[n, m] T_m(x) for 0 <= n <= max_deg."""
    table: list[list[tuple[int, Fraction]]] = []
    for n in range(max_deg + 1):
        if n == 0:
            table.append([(0, Fraction(1))])
            continue
        denom = 1 << (n - 1)
        terms: list[tuple[int, Fraction]] = []
        for k in range(n // 2 + 1):
            m = n - 2 * k
            coeff = Fraction(math.comb(n, k), denom)
            if m == 0:
                coeff /= 2
            terms.append((m, coeff))
        table.append(terms)
    return table


def _eval_cheb_basis_1d(box: Interval, max_deg: int) -> list[Interval]:
    """Outward-rounded enclosures of Chebyshev T_0(box), ..., T_{max_deg}(box) on [-1, 1]."""
    ones = Interval(np.ones_like(box.lo), np.ones_like(box.hi))
    basis: list[Interval] = [ones]
    if max_deg >= 1:
        basis.append(box)
    if max_deg >= 2:
        t2 = 2.0 * box.pow_int(2) - 1.0
        basis.append(Interval(np.maximum(-1.0, t2.lo), np.minimum(1.0, t2.hi)))
    if max_deg >= 3:
        theta = box.arccos()
        for m in range(3, max_deg + 1):
            tm = (Interval.from_fraction(m) * theta).cos()
            basis.append(Interval(np.maximum(-1.0, tm.lo), np.minimum(1.0, tm.hi)))
    return basis


def eval_poly_interval(boxes: list[Interval], poly: Poly) -> Interval:
    """Evaluate a multivariate polynomial over a list of coordinate Intervals.

    Accepts exact Fraction or float64 polynomial coefficients. When all coordinate
    boxes lie in [-1, 1] and degree >= 3, converts the polynomial into the
    Chebyshev basis in exact rational arithmetic and outward-rounds the resulting
    Chebyshev coefficients, mitigating monomial-basis interval wrapping.
    """
    if not poly:
        return Interval(np.zeros_like(boxes[0].lo), np.zeros_like(boxes[0].hi))

    dim = len(boxes)
    in_unit_box = all(
        bool(np.all((b.lo >= -1.0) & (b.hi <= 1.0))) for b in boxes
    )
    max_deg = max((max(a) for a in poly), default=0)

    if in_unit_box and max_deg >= 3:
        m2c = _mono_to_cheb_1d(max_deg)
        cheb_coeffs_exact: dict[tuple[int, ...], Fraction] = {}
        for a, c in poly.items():
            qc = _to_fraction(c)
            if qc == 0:
                continue
            factors_1d = [m2c[a[j]] for j in range(dim)]
            for combo in product(*factors_1d):
                m_idx = tuple(item[0] for item in combo)
                val_q = qc
                for item in combo:
                    if item[1] != 1:
                        val_q *= item[1]
                cheb_coeffs_exact[m_idx] = cheb_coeffs_exact.get(m_idx, Fraction(0)) + val_q

        cheb_coeffs_exact = {k: v for k, v in cheb_coeffs_exact.items() if v != 0}
        if not cheb_coeffs_exact:
            return Interval(np.zeros_like(boxes[0].lo), np.zeros_like(boxes[0].hi))

        cheb_1d = [
            _eval_cheb_basis_1d(boxes[j], max((m[j] for m in cheb_coeffs_exact), default=0))
            for j in range(dim)
        ]

        out = Interval(np.zeros_like(boxes[0].lo), np.zeros_like(boxes[0].hi))
        for m_idx, c_q in cheb_coeffs_exact.items():
            c_lo = _fraction_to_float_down(c_q)
            c_hi = _fraction_to_float_up(c_q)
            term = Interval(
                np.full_like(boxes[0].lo, c_lo),
                np.full_like(boxes[0].hi, c_hi),
            )
            for j, deg_j in enumerate(m_idx):
                if deg_j > 0:
                    term = term * cheb_1d[j][deg_j]
            out = out + term
        return out

    # Direct monomial evaluation with outward-rounded coefficients
    out = Interval(np.zeros_like(boxes[0].lo), np.zeros_like(boxes[0].hi))
    for a, c in poly.items():
        qc = _to_fraction(c)
        if qc == 0:
            continue
        term = Interval.from_fraction(qc)
        for j, power in enumerate(a):
            if power > 0:
                term = term * boxes[j].pow_int(power)
        out = out + term
    return out


def fit_chebyshev_poly(
    V_fn: Callable[[np.ndarray], np.ndarray], dim: int, deg: int
) -> dict[tuple[int, ...], float]:
    """Fit a degree-`deg` polynomial surrogate on [-1, 1]^dim via Chebyshev-Lobatto nodes."""
    from numpy.polynomial.legendre import legval

    n_axis = deg + 2
    k = np.arange(n_axis, dtype=np.float64)
    nodes_1d = np.cos(math.pi * k / (n_axis - 1))
    grid = np.array(list(product(nodes_1d, repeat=dim)), dtype=np.float64)
    y = np.asarray(V_fn(grid), dtype=np.float64).ravel()

    alphas = multi_indices(dim, deg)
    eye = np.eye(deg + 1, dtype=np.float64)
    p1d = np.empty((dim, deg + 1, len(grid)), dtype=np.float64)
    for d in range(dim):
        for m in range(deg + 1):
            p1d[d, m] = legval(grid[:, d], eye[m])
    Phi = np.ones((len(grid), len(alphas)), dtype=np.float64)
    for col, a in enumerate(alphas):
        for d in range(dim):
            if a[d] > 0:
                Phi[:, col] *= p1d[d, a[d]]

    leg_coeffs, _, _, _ = np.linalg.lstsq(Phi, y, rcond=None)

    T = np.zeros((deg + 1, deg + 1), dtype=np.float64)
    T[0, 0] = 1.0
    if deg >= 1:
        T[1, 1] = 1.0
    for m in range(2, deg + 1):
        T[m, 1:] += ((2 * m - 1) / m) * T[m - 1, :-1]
        T[m, :] -= ((m - 1) / m) * T[m - 2, :]

    mono: dict[tuple[int, ...], float] = {}
    for c_leg, a in zip(leg_coeffs, alphas):
        if abs(c_leg) < 1e-15:
            continue
        terms_1d = [
            [(j, T[a[d], j]) for j in range(a[d] + 1) if abs(T[a[d], j]) > 0.0]
            for d in range(dim)
        ]
        for combo in product(*terms_1d):
            m_idx = tuple(item[0] for item in combo)
            m_val = float(c_leg)
            for item in combo:
                m_val *= float(item[1])
            mono[m_idx] = mono.get(m_idx, 0.0) + m_val

    return {a: c for a, c in mono.items() if abs(c) > 1e-14}


def certify_sup_norm_error(
    V_interval_fn: Callable[[list[Interval]], Interval],
    grad_V_interval_fn: Callable[[list[Interval]], list[Interval]],
    V_hat_poly: Poly,
    dim: int,
    n_subdiv: int = 64,
) -> float:
    """Certify delta_V >= sup_{x in [-1, 1]^dim} |V(x) - V_hat(x)| via mean-value form.

    Subdivides [-1, 1]^dim into n_subdiv^dim boxes B with centers c and half-widths h.
    Uses exact rational partial derivatives of V_hat_poly and outward-rounded
    interval arithmetic throughout.
    """
    edges = np.linspace(-1.0, 1.0, n_subdiv + 1)
    lo_1d = edges[:-1]
    hi_1d = edges[1:]
    lo_1d = np.where(lo_1d == -1.0, -1.0, _down(lo_1d))
    hi_1d = np.where(hi_1d == 1.0, 1.0, _up(hi_1d))

    grids_lo = np.meshgrid(*([lo_1d] * dim), indexing="ij")
    grids_hi = np.meshgrid(*([hi_1d] * dim), indexing="ij")
    boxes = [
        Interval(grids_lo[d].ravel(), grids_hi[d].ravel()) for d in range(dim)
    ]
    centers = [
        Interval(0.5 * (b.lo + b.hi), 0.5 * (b.lo + b.hi)) for b in boxes
    ]
    half_widths = [
        Interval(
            _down(b.lo - c.hi),
            _up(b.hi - c.lo),
        )
        for b, c in zip(boxes, centers)
    ]

    e_center = V_interval_fn(centers) - eval_poly_interval(centers, V_hat_poly)

    grad_V = grad_V_interval_fn(boxes)
    e_box = e_center
    for d in range(dim):
        dV_hat_exact = poly_partial_exact(V_hat_poly, d)
        de_d = grad_V[d] - eval_poly_interval(boxes, dV_hat_exact)
        e_box = e_box + de_d * half_widths[d]

    delta_v = float(np.max(np.maximum(np.abs(e_box.lo), np.abs(e_box.hi))))
    if not math.isfinite(delta_v) or delta_v < 0.0:
        raise ValueError(f"Invalid certified sup-norm error: {delta_v}")
    return float(_up(delta_v))


def _ceil_dyadic(q: Fraction, bits: int = 100) -> Fraction:
    """Smallest dyadic rational k / 2^bits >= q (exact upward rounding)."""
    num = q.numerator << bits
    den = q.denominator
    k = -(-num // den)
    return Fraction(k, 1 << bits)


def _exact_ln2_enclosure(n_terms: int = 25) -> tuple[Fraction, Fraction]:
    """Provable rational enclosure [lo, hi] for ln(2) via 2 * atanh(1/3).

    Uses ln(2) = 2 * sum_{k=0}^{n-1} 1 / ((2k+1) 3^{2k+1}) + R_n with exact
    positive geometric remainder 0 < R_n < (9/4) / ((2n+1) 3^{2n+1}).
    """
    lo = Fraction(0)
    pow3 = 3
    for k in range(n_terms):
        lo += Fraction(2, (2 * k + 1) * pow3)
        pow3 *= 9
    rem_hi = Fraction(9, 4 * (2 * n_terms + 1) * pow3)
    return lo, lo + rem_hi


_LN2_LO_FRAC, _LN2_HI_FRAC = _exact_ln2_enclosure()


def _tanh_upper_exact(z_q: Fraction) -> Fraction:
    """Provable exact rational upper bound on tanh(z_q) for z_q >= 0 (zero libm dependency).

    Uses tanh(z) = (exp(2z) - 1) / (exp(2z) + 1) with range reduction 2z = 2^m s
    (s <= 1/16), degree-12 Taylor polynomial + Lagrange remainder 2 s^13 / 13!
    (valid since exp(1/16) < 2), and upward-rounded dyadic squaring.
    """
    if z_q < 0:
        raise ValueError(f"Expected z_q >= 0, got {z_q}")
    if z_q == 0:
        return Fraction(0)
    if z_q >= 20:
        return Fraction(1)

    t = 2 * z_q
    m = 0
    s = t
    while s > Fraction(1, 16):
        s /= 2
        m += 1

    # exp(s) <= sum_{k=0}^{12} s^k / k! + 2 * s^13 / 13! on [0, 1/16]
    e_hi = Fraction(1)
    term = Fraction(1)
    for k in range(1, 13):
        term = term * s / k
        e_hi += term
    rem = 2 * (term * s / 13)
    e_hi = _ceil_dyadic(e_hi + rem, bits=100)

    for _ in range(m):
        e_hi = _ceil_dyadic(e_hi * e_hi, bits=100)

    return (e_hi - 1) / (e_hi + 1)


def transfer_nonpoly_bound(
    surrogate_bound: CertifiedBound,
    osc_f: float,
    delta_v: float,
) -> CertifiedBound:
    """Apply Theorem 5 certified expectation transfer with exact rational tanh enclosure.

    Computes a provable rational upper bound on shift = osc(f) * tanh(delta_V / 2)
    without relying on libm rounding guarantees, and rounds cert_lo strictly downward
    and cert_hi strictly upward in exact arithmetic so large-magnitude endpoints
    cannot absorb the transfer shift.
    """
    osc_f = float(osc_f)
    delta_v = float(delta_v)
    if not math.isfinite(osc_f) or osc_f < 0.0:
        raise ValueError(f"osc_f must be finite and nonnegative, got {osc_f}")
    if not math.isfinite(delta_v) or delta_v < 0.0:
        raise ValueError(f"delta_v must be finite and nonnegative, got {delta_v}")
    if not (math.isfinite(surrogate_bound.cert_lo) and math.isfinite(surrogate_bound.cert_hi)):
        raise ValueError("Surrogate certified endpoints must be finite.")
    if surrogate_bound.cert_lo > surrogate_bound.cert_hi:
        raise ValueError("Surrogate certified interval is crossed (cert_lo > cert_hi).")

    if osc_f == 0.0 or delta_v == 0.0:
        shift_q = Fraction(0)
        shift = 0.0
    else:
        tanh_hi_q = _tanh_upper_exact(_to_fraction(delta_v) / 2)
        shift_q = _to_fraction(osc_f) * tanh_hi_q
        shift = _fraction_to_float_up(shift_q)

    cert_lo = _fraction_to_float_down(_to_fraction(surrogate_bound.cert_lo) - shift_q)
    cert_hi = _fraction_to_float_up(_to_fraction(surrogate_bound.cert_hi) + shift_q)

    return CertifiedBound(
        primal_lo=surrogate_bound.primal_lo - shift,
        primal_hi=surrogate_bound.primal_hi + shift,
        cert_lo=cert_lo,
        cert_hi=cert_hi,
        residual_l1_lo=surrogate_bound.residual_l1_lo,
        residual_l1_hi=surrogate_bound.residual_l1_hi,
        min_eig_lo=surrogate_bound.min_eig_lo,
        min_eig_hi=surrogate_bound.min_eig_hi,
        status_lo=surrogate_bound.status_lo,
        status_hi=surrogate_bound.status_hi,
        solve_time_sec=surrogate_bound.solve_time_sec,
        n_moments=surrogate_bound.n_moments,
        n_stein_eqs=surrogate_bound.n_stein_eqs,
        n_psd_blocks=surrogate_bound.n_psd_blocks,
        max_block_size=surrogate_bound.max_block_size,
        order=surrogate_bound.order,
        dim=surrogate_bound.dim,
        delta_v=delta_v,
        osc_f=osc_f,
        cert_lo_data=surrogate_bound.cert_lo_data,
        cert_hi_data=surrogate_bound.cert_hi_data,
    )


# ---------------------------------------------------------------------------
# Frontier 1: Sampling-Free Certified log Z via Dual-SOS Thermodynamic Integration
# ---------------------------------------------------------------------------

def certified_log_z0_uniform(dim: int) -> tuple[float, float]:
    """Provable outward-rounded enclosure for log Z(0) = dim * log(2) on [-1, 1]^dim."""
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or int(dim) < 0:
        raise ValueError(f"dim must be a nonnegative integer, got {dim!r}.")
    d_q = Fraction(int(dim))
    return _fraction_to_float_down(d_q * _LN2_LO_FRAC), _fraction_to_float_up(d_q * _LN2_HI_FRAC)


def certify_log_z_ti(
    dim: int,
    V0_poly: Poly,
    log_z0: tuple[PolyCoeff, PolyCoeff] | Interval | Fraction | int,
    ell_poly: Poly,
    order: int,
    betas: Sequence[float],
    delta_v: float = 0.0,
    adaptive_refine_steps: int = 0,
    tol: float = 1e-10,
    cliques: list[list[int]] | None = None,
) -> CertifiedLogZ:
    """Compute unconditionally certified [log Z_lo, log Z_hi] via monotone Riemann TI.

    Uses exact rational arithmetic for V_beta = V0 + beta * ell, exact rational
    uniform moments at beta = 0, and exact rational Riemann sum assembly with
    outward binary64 rounding.

    Requires ``log_z0`` to be a rigorous ``(lo, hi)`` enclosure tuple, a scalar
    ``Interval``, or an exact ``Fraction`` / ``int`` asserting exact equality.
    Bare ``float`` scalars are rejected so rounded approximations cannot silently
    masquerade as exact point certificates (use ``certified_log_z0_uniform(dim)``
    when ``V0_poly`` is empty).
    """
    t0 = time.perf_counter()
    delta_v = float(delta_v)
    if not math.isfinite(delta_v) or delta_v < 0.0:
        raise ValueError(f"delta_v must be finite and nonnegative, got {delta_v}")

    if isinstance(log_z0, Interval):
        if log_z0.lo.size != 1 or log_z0.hi.size != 1:
            raise ValueError("log_z0 Interval must be scalar.")
        lz0_lo_q = _to_fraction(float(log_z0.lo))
        lz0_hi_q = _to_fraction(float(log_z0.hi))
    elif isinstance(log_z0, tuple):
        if len(log_z0) != 2:
            raise ValueError(f"log_z0 tuple must have length 2, got {len(log_z0)}.")
        if isinstance(log_z0[0], bool) or isinstance(log_z0[1], bool):
            raise TypeError("log_z0 tuple endpoints cannot be booleans.")
        lz0_lo_q = _to_fraction(log_z0[0])
        lz0_hi_q = _to_fraction(log_z0[1])
    elif isinstance(log_z0, Fraction) or (
        isinstance(log_z0, (int, np.integer)) and not isinstance(log_z0, bool)
    ):
        lz0_lo_q = lz0_hi_q = Fraction(log_z0)
    else:
        raise TypeError(
            "log_z0 must be a rigorous (lo, hi) tuple, scalar Interval, or exact Fraction/int "
            "(bare float scalars are rejected; use certified_log_z0_uniform(dim) for V0=0)."
        )
    if lz0_lo_q > lz0_hi_q:
        raise ValueError(f"Invalid base log Z0 enclosure: [{lz0_lo_q}, {lz0_hi_q}]")

    V0_exact = poly_to_exact(V0_poly)
    ell_exact = poly_to_exact(ell_poly)

    # cache[b] = (lo, hi, res_l1, min_eig_or_none)
    cache: dict[float, tuple[float, float, float, float | None]] = {}

    def eval_beta(b: float) -> tuple[float, float, float, float | None]:
        if b in cache:
            return cache[b]
        if b == 0.0 and not V0_exact:
            exact_mu0 = exact_uniform_expectation_poly_exact(dim, ell_exact)
            lo = _fraction_to_float_down(exact_mu0)
            hi = _fraction_to_float_up(exact_mu0)
            cache[b] = (lo, hi, 0.0, None)
            return cache[b]
        V_beta_exact = poly_add_exact(V0_exact, poly_scale_exact(ell_exact, b))
        if cliques is None:
            bnd = solve_dense_stein_sos(
                dim=dim, V_poly=V_beta_exact, f_poly=ell_exact, order=order, tol=tol
            )
        else:
            bnd = solve_sparse_stein_sos(
                dim=dim, V_poly=V_beta_exact, f_poly=ell_exact, order=order, cliques=cliques, tol=tol
            )
        if not (math.isfinite(bnd.cert_lo) and math.isfinite(bnd.cert_hi)):
            raise ValueError(f"Non-finite SDP enclosure at beta={b}: [{bnd.cert_lo}, {bnd.cert_hi}]")
        if bnd.cert_lo > bnd.cert_hi:
            raise ValueError(f"Crossed SDP enclosure at beta={b}: [{bnd.cert_lo}, {bnd.cert_hi}]")
        res = max(bnd.residual_l1_lo, bnd.residual_l1_hi)
        meig = min(bnd.min_eig_lo, bnd.min_eig_hi)
        cache[b] = (bnd.cert_lo, bnd.cert_hi, res, meig)
        return cache[b]

    grid = sorted(set(float(b) for b in betas))
    if not grid or grid[0] != 0.0 or grid[-1] != 1.0:
        raise ValueError("betas must start at 0.0 and end at 1.0.")
    if any(not math.isfinite(b) for b in grid):
        raise ValueError("All beta grid nodes must be finite.")
    for b in grid:
        eval_beta(b)

    def assemble(g: list[float]) -> tuple[Fraction, Fraction, list[float], list[float], float, float]:
        mono_lo = [cache[b][0] for b in g]
        for j in range(1, len(g)):
            if mono_lo[j] < mono_lo[j - 1]:
                mono_lo[j] = mono_lo[j - 1]
        mono_hi = [cache[b][1] for b in g]
        for j in range(len(g) - 2, -1, -1):
            if mono_hi[j] > mono_hi[j + 1]:
                mono_hi[j] = mono_hi[j + 1]

        for j in range(len(g)):
            if mono_lo[j] > mono_hi[j]:
                raise ValueError(
                    f"Crossed monotone envelope at beta={g[j]}: [{mono_lo[j]}, {mono_hi[j]}]"
                )

        sum_lo_q = Fraction(0)
        sum_hi_q = Fraction(0)
        disc_part = 0.0
        sdp_part = 0.0
        for j in range(len(g) - 1):
            db_q = _to_fraction(g[j + 1]) - _to_fraction(g[j])
            sum_lo_q += db_q * _to_fraction(mono_lo[j])
            sum_hi_q += db_q * _to_fraction(mono_hi[j + 1])
            db = g[j + 1] - g[j]
            mid_j = 0.5 * (mono_lo[j] + mono_hi[j])
            mid_jp1 = 0.5 * (mono_lo[j + 1] + mono_hi[j + 1])
            disc_part += db * max(0.0, mid_jp1 - mid_j)
            sdp_part += db * (
                0.5 * (mono_hi[j + 1] - mono_lo[j + 1])
                + 0.5 * (mono_hi[j] - mono_lo[j])
            )
        return (
            lz0_lo_q + sum_lo_q,
            lz0_hi_q + sum_hi_q,
            mono_lo,
            mono_hi,
            disc_part,
            sdp_part,
        )

    for _ in range(adaptive_refine_steps):
        _, _, mono_lo, mono_hi, _, _ = assemble(grid)
        best_j = max(
            range(len(grid) - 1),
            key=lambda j: (grid[j + 1] - grid[j]) * (mono_hi[j + 1] - mono_lo[j]),
        )
        b_mid = 0.5 * (grid[best_j] + grid[best_j + 1])
        eval_beta(b_mid)
        grid.append(b_mid)
        grid.sort()

    lz_lo_q, lz_hi_q, _, _, disc_part, sdp_part = assemble(grid)
    dv_q = _to_fraction(delta_v)
    lz_lo = _fraction_to_float_down(lz_lo_q - dv_q)
    lz_hi = _fraction_to_float_up(lz_hi_q + dv_q)
    if not (math.isfinite(lz_lo) and math.isfinite(lz_hi)) or lz_lo > lz_hi:
        raise ValueError(f"Invalid final certified log Z interval: [{lz_lo}, {lz_hi}]")

    elapsed = time.perf_counter() - t0
    max_res = max(cache[b][2] for b in grid)
    sdp_eigs = [cache[b][3] for b in grid if cache[b][3] is not None]
    min_eig = min(sdp_eigs) if sdp_eigs else 0.0

    return CertifiedLogZ(
        log_z_lo=lz_lo,
        log_z_hi=lz_hi,
        discretization_gap=disc_part,
        sdp_gap=sdp_part,
        delta_v=delta_v,
        max_res_l1=max_res,
        min_eig=min_eig,
        n_grid=len(grid),
        order=order,
        dim=dim,
        solve_time_sec=elapsed,
    )


# ---------------------------------------------------------------------------
# Frontier 2A: Zero-Truncation Unbounded R^d Rational Compactification Helpers
# ---------------------------------------------------------------------------

def certified_ratio(
    num_lo: float, num_hi: float, den_lo: float, den_hi: float
) -> tuple[float, float]:
    """Outward-rounded exact rational interval division [num_lo, num_hi] / [den_lo, den_hi]."""
    for name, val in [("num_lo", num_lo), ("num_hi", num_hi), ("den_lo", den_lo), ("den_hi", den_hi)]:
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val}")
    if num_lo > num_hi:
        raise ValueError(f"Crossed numerator interval [{num_lo}, {num_hi}].")
    if den_lo > den_hi:
        raise ValueError(f"Crossed denominator interval [{den_lo}, {den_hi}].")
    if den_lo <= 0.0:
        raise ValueError(
            f"Denominator interval must be strictly positive, got [{den_lo}, {den_hi}]."
        )
    nl, nh = _to_fraction(num_lo), _to_fraction(num_hi)
    dl, dh = _to_fraction(den_lo), _to_fraction(den_hi)
    cands = [nl / dl, nl / dh, nh / dl, nh / dh]
    return _fraction_to_float_down(min(cands)), _fraction_to_float_up(max(cands))


def certify_rational_unbounded_moment(
    dim: int,
    W_hat: Poly,
    alphas_base: Sequence[PolyCoeff],
    coord: int,
    power: int,
    scale: float,
    order: int,
    delta_w: float = 0.0,
    tol: float = 1e-10,
) -> tuple[float, float, float]:
    """Certify raw unbounded moment E_pi[U_{coord}^{power}] on all of R^d with zero truncation."""
    if isinstance(delta_w, bool):
        raise TypeError("delta_w must be a finite nonnegative float, not bool.")
    delta_w = float(delta_w)
    if not math.isfinite(delta_w) or delta_w < 0.0:
        raise ValueError(f"delta_w must be finite and nonnegative, got {delta_w}")
    if power not in (1, 2):
        raise ValueError("power must be 1 or 2.")
    shifted_alphas = [_to_fraction(a) for a in alphas_base]
    shifted_alphas[coord] -= Fraction(power)
    if shifted_alphas[coord] <= -1:
        raise ValueError(
            f"Shifted boundary weight alpha_{coord} - {power} = {shifted_alphas[coord]} <= -1."
        )

    t0 = time.perf_counter()
    scale_q = _to_fraction(scale)
    if power == 1:
        num_poly: ExactPoly = monomial_poly(dim, {coord: 1}, coeff=scale_q)
        osc_num = _fraction_to_float_up(2 * abs(scale_q))
        den_poly: ExactPoly = poly_add_exact(
            monomial_poly(dim, {}, coeff=Fraction(1)),
            monomial_poly(dim, {coord: 2}, coeff=Fraction(-1)),
        )
        osc_den = 1.0
    else:
        num_poly = monomial_poly(dim, {coord: 2}, coeff=scale_q * scale_q)
        osc_num = _fraction_to_float_up(scale_q * scale_q)
        den_poly = poly_add_exact(
            poly_add_exact(
                monomial_poly(dim, {}, coeff=Fraction(1)),
                monomial_poly(dim, {coord: 2}, coeff=Fraction(-2)),
            ),
            monomial_poly(dim, {coord: 4}, coeff=Fraction(1)),
        )
        osc_den = 1.0

    b_num = solve_dense_stein_sos(
        dim, W_hat, num_poly, order=order, tol=tol, alphas_weight=shifted_alphas
    )
    b_den = solve_dense_stein_sos(
        dim, W_hat, den_poly, order=order, tol=tol, alphas_weight=shifted_alphas
    )
    if delta_w > 0.0:
        b_num = transfer_nonpoly_bound(b_num, osc_f=osc_num, delta_v=delta_w)
        b_den = transfer_nonpoly_bound(b_den, osc_f=osc_den, delta_v=delta_w)

    lo, hi = certified_ratio(b_num.cert_lo, b_num.cert_hi, b_den.cert_lo, b_den.cert_hi)
    elapsed = time.perf_counter() - t0
    return lo, hi, elapsed
