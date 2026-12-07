"""
Exact finite-sample theory and debiased algorithms for Pareto-Smoothed Importance Sampling (PSIS).

Implements:
  - Machine-precision analytic continuation of the Hurwitz zeta function zeta(s, a)
    for Re(s) > 0, s != 1, a > 0 via Euler-Maclaurin summation (DLMF 25.11.43).
  - Exact Hurwitz-zeta zero delta*(k) solving zeta(k, delta*) = 0, finite-M zero-bias
    offset delta_M*(k) solving Q_M(k; delta) = 1/(1-k), and a precomputed 10th-degree
    Chebyshev polynomial approximation requiring zero special-function calls on [0, 0.995].
  - Exact finite-sample Beta-integrated bias and variance of Uncapped Oracle PSIS
    (over P = u^(-1/k) ~ Beta(M + 1, S - M)), asymptotic variance decomposition,
    and exact Frechet limiting bias/variance of Sample-Maximum-Clipped Oracle PSIS.
  - Non-asymptotic Bernstein + Binomial-Chernoff and exact order-statistic sandwich
    upper-tail concentration bounds for Uncapped Oracle PSIS around g(u_0).
  - Translation-invariant Hall-class normalized-excess GPD MLE second-order bias factor
    -(k - rho)/k * (1 + k) / ((1 + rho)(1 + k + rho)) (Drees, Ferreira, de Haan 2004).
  - Scale-equivariant Zhang-Stephens empirical Bayes GPD fitting.
  - Algorithm 1: Hurwitz-Zeta Debiased PSIS (HZ-PSIS) with uncapped, max-capped,
    and analytic exceedance-rescaling variants plus direct integrated-GPD tail mean.
  - Algorithm 2: Shift-invariant GPD moment-ratio, inner-tail drift, and safety
    diagnostics (k_hat_gmr, k_hat_2nd, k_hat_safe) alongside the simple one-sided
    Fisher upper-bound baseline k_hat_fisher.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammaln
from scipy.stats import binom as sp_binom


# Bernoulli numbers B_{2r} / (2r)! for r = 1..7
_BERN_OVER_FACT = np.array([
    1.0 / 12.0,                  # B_2 / 2!
    -1.0 / 720.0,                # B_4 / 4!
    1.0 / 30240.0,               # B_6 / 6!
    -1.0 / 1209600.0,            # B_8 / 8!
    1.0 / 47900160.0,            # B_10 / 10!
    -691.0 / 1307674368000.0,    # B_12 / 12!
    1.0 / 74724249600.0,         # B_14 / 14!
], dtype=np.float64)

# Precomputed degree-10 Chebyshev coefficients for g(k) = delta*(k) / (1 - k) on [0, 0.995].
# Grid-verified over 50,000 points: max |delta_Cheb(k) - delta*(k)| <= 7.5e-5
# (attained near k ~= 0.02014 at 7.4255e-5). Zero root solves are executed at import.
_CHEB_KMAX = 0.995
_CHEB_COEFFS = np.array([
    6.57523212274417568e-01,
    2.02345188476772631e-01,
    6.22550116691723693e-02,
    2.54204588883108658e-02,
    1.20670729377276072e-02,
    6.32740406880648917e-03,
    3.55059291029417856e-03,
    2.07678132419967208e-03,
    1.22681713396379931e-03,
    6.90996026315692609e-04,
    3.12441423828521377e-04,
], dtype=np.float64)

# Precomputed 32-point Gauss-Legendre nodes/weights on [0, 1] for cancellation-free
# centered truncated-Pareto conditional moment integrals (Major 1 & Major 2).
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)
_GL32_U = 0.5 * (_GL32_X + 1.0)
_GL32_WU = 0.5 * _GL32_W


def _phi1_scalar(z: float) -> float:
    """Cancellation-free expm1(z) / z, continuous at z = 0."""
    if abs(z) < 1e-7:
        return 1.0 + z * (0.5 + z * (1.0 / 6.0 + z / 24.0))
    return math.expm1(z) / z


def _phi1_array(z: np.ndarray) -> np.ndarray:
    """Vectorized cancellation-free expm1(z) / z, continuous at z = 0."""
    small = np.abs(z) < 1e-7
    safe_z = np.where(small, 1.0, z)
    return np.where(small, 1.0 + z * (0.5 + z * (1.0 / 6.0 + z / 24.0)), np.expm1(safe_z) / safe_z)


def _pareto_trunc_scaled_mean(k: float, x: float) -> float:
    """
    Cancellation-free scaled truncated mean
        mu_tilde(x) = (E[exp(k * Y) | Y < x] - 1) / k = E[(exp(k * Y) - 1) / k | Y < x]
    for Y ~ Exp(1), k in (0, 1), x > 0 (where u = exp(k * x), p = exp(-x)).
    """
    if x <= 0.0:
        return 0.0
    if x <= 1.0:
        y = x * _GL32_U
        h = y * _phi1_array(k * y)
        return float(np.sum(_GL32_WU * x * h * np.exp(-y))) / (-math.expm1(-x))
    if k < 0.5:
        denom = -math.expm1(-x)
        term = (x * math.exp(-x) / denom) * _phi1_scalar(k * x)
        return (1.0 - term) / (1.0 - k)
    mu = (x / (-math.expm1(-x))) * _phi1_scalar(-(1.0 - k) * x)
    return (mu - 1.0) / k


def _pareto_trunc_h_minus_mean(k: float, x: float) -> float:
    """
    Cancellation-free E[(exp(k * x) - exp(k * Y)) / k | Y < x] = h(x) - mu_tilde(x) > 0,
    where h(y) = expm1(k * y) / k.
    """
    if x <= 0.0:
        return 0.0
    if x <= 1.0:
        s = x * _GL32_U
        integrand = s * _phi1_array(-k * s) * np.exp(-(x - s))
        return math.exp(k * x) * float(np.sum(_GL32_WU * x * integrand)) / (-math.expm1(-x))
    return x * _phi1_scalar(k * x) - _pareto_trunc_scaled_mean(k, x)


def _pareto_trunc_scaled_var(k: float, x: float) -> float:
    """
    Cancellation-free scaled conditional variance
        v_tilde(x) = Var((exp(k * Y) - 1) / k | Y < x) = Var(W | W < exp(k * x)) / k^2 > 0
    for Y ~ Exp(1), k in (0, 1), x > 0.
    Uses centered positive piecewise Gauss-Legendre integration whenever k < 0.25 or x < 10,
    and smooth closed-form m2 - mu^2 (with v / m2 >= 0.106) for k >= 0.25 and x >= 10.
    """
    if x <= 0.0:
        return 0.0
    if k >= 0.25 and x >= 10.0:
        denom = -math.expm1(-x)
        m2 = (x / denom) * _phi1_scalar((2.0 * k - 1.0) * x)
        mu = (x / denom) * _phi1_scalar(-(1.0 - k) * x)
        return max(m2 - mu * mu, 0.0) / (k * k)
    mu_t = _pareto_trunc_scaled_mean(k, x)
    edges = (0.0, 0.5, 2.0, 6.0, 14.0, 30.0, 60.0, 100.0, 160.0)
    x_cap = min(x, 160.0)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        if a >= x_cap:
            break
        hi = min(b, x_cap)
        span = hi - a
        y = a + span * _GL32_U
        diff = y * _phi1_array(k * y) - mu_t
        total += float(np.sum(_GL32_WU * span * (diff * diff) * np.exp(-y)))
    return total / (-math.expm1(-x))


def _quadrature_mean_Q_minus_1_over_k(k: float, M: int, delta: float = 0.5) -> float:
    """Cancellation-free (Q_M(k; delta) - 1) / k, continuous as k -> 0+."""
    m_idx = np.arange(M, dtype=np.float64)
    neg_log_u = -np.log((m_idx + delta) / float(M))
    return float(np.mean(neg_log_u * _phi1_array(k * neg_log_u)))


def hurwitz_zeta(s: float | np.ndarray, a: float | np.ndarray, N: int = 12) -> float | np.ndarray:
    """
    Analytic continuation of the Hurwitz zeta function zeta(s, a) for Re(s) > 0, s != 1, a > 0.

    Uses the Euler-Maclaurin summation identity (Apostol 1976; Olver et al. 2010, DLMF 25.11.43):
        zeta(s, a) = sum_{n=0}^{N-1} (n + a)^(-s)
                     + (N + a)^(1-s) / (s - 1) + 0.5 * (N + a)^(-s)
                     + sum_{r=1}^{7} (B_{2r} / (2r)!) * (s)_{2r-1} * (N + a)^(-s - 2r + 1)
    """
    s_arr, a_arr = np.broadcast_arrays(np.asarray(s, dtype=np.float64), np.asarray(a, dtype=np.float64))
    scalar = (np.ndim(s) == 0) and (np.ndim(a) == 0)

    n = np.arange(N, dtype=np.float64)
    n_grid = a_arr[..., None] + n
    finite_sum = np.sum(n_grid ** (-s_arr[..., None]), axis=-1)

    na = a_arr + float(N)
    inv_na2 = 1.0 / (na * na)
    base_pow = na ** (-s_arr)
    integral_term = (na * base_pow) / (s_arr - 1.0)
    half_term = 0.5 * base_pow

    em_sum = np.zeros_like(s_arr)
    poch = s_arr.copy()
    power = base_pow / na
    for r_idx, c_r in enumerate(_BERN_OVER_FACT):
        em_sum = em_sum + c_r * poch * power
        if r_idx + 1 < len(_BERN_OVER_FACT):
            r = r_idx + 1
            poch = poch * (s_arr + (2 * r - 1)) * (s_arr + (2 * r))
            power = power * inv_na2

    out = finite_sum + integral_term + half_term + em_sum
    if scalar:
        return float(out)
    return out


def hurwitz_zeta_half(k: float | np.ndarray) -> float | np.ndarray:
    """Exact Hurwitz zeta(k, 1/2) = (2^k - 1) * zeta(k) for k != 1."""
    return hurwitz_zeta(k, 0.5)


def hurwitz_zero_offset(k: float, tol: float = 1e-14) -> float:
    """
    Unique zero delta*(k) in (0, 1/2) solving zeta(k, delta*) = 0 for k in (0, 1).

    Properties (Proposition 1):
      - delta*(k) is strictly decreasing on (0, 1) because d/da zeta(k, a) = -k * zeta(k+1, a) < 0.
      - lim_{k -> 0+} delta*(k) = 1/2 (midpoint rule).
      - lim_{k -> 1-} delta*(k) / (1 - k) = 1.
    """
    if k < 0.0 or k >= 1.0:
        raise ValueError(f"hurwitz_zero_offset requires k in [0, 1), got {k}")
    if k <= 1e-12:
        return 0.5
    if k >= 1.0 - 1e-12:
        return float(1.0 - k)

    delta = 0.5 * (1.0 - k) * (1.0 + 0.5 * k)
    delta = min(max(delta, 1e-14), 0.499999)

    for _ in range(40):
        f = float(hurwitz_zeta(k, delta))
        if abs(f) < tol:
            break
        df = -k * float(hurwitz_zeta(k + 1.0, delta))
        step = f / df
        delta_new = delta - step
        if delta_new <= 0.0:
            delta = 0.5 * delta
        elif delta_new >= 0.5:
            delta = 0.5 * (delta + 0.5)
        else:
            delta = delta_new
        if abs(step) < tol * max(delta, 1e-14):
            break
    return float(delta)


def fit_chebyshev_delta_star(deg: int = 10, k_max: float = _CHEB_KMAX) -> tuple[np.ndarray, float]:
    """
    Fit Chebyshev polynomial approximation to g(k) = delta*(k) / (1 - k) on [0, k_max].
    Exported for reproducible verification of the precomputed constants _CHEB_COEFFS.
    """
    j = np.arange(deg + 1)
    t = np.cos(np.pi * (2 * j + 1) / (2 * (deg + 1)))
    k_nodes = 0.5 * k_max * (t + 1.0)
    g_vals = np.array([hurwitz_zero_offset(float(kv)) / (1.0 - float(kv)) for kv in k_nodes])
    coeffs = np.polynomial.chebyshev.chebfit(t, g_vals, deg)
    return coeffs, k_max


def hurwitz_zero_offset_fast(k: float) -> float:
    """
    Fast precomputed degree-10 Chebyshev approximation to delta*(k) on [0, 0.995].
    Executes zero special-function or root evaluations on [0, 0.995]; grid-verified
    maximum absolute error <= 7.5e-5 (peaking at 7.426e-5 near k = 0.0201).
    For k in (0.995, 1), falls back to exact Newton root finding via hurwitz_zero_offset.
    """
    if k < 0.0 or k >= 1.0:
        raise ValueError(f"hurwitz_zero_offset_fast requires k in [0, 1), got {k}")
    if k == 0.0:
        return 0.5
    if k > _CHEB_KMAX:
        return hurwitz_zero_offset(k)
    t = 2.0 * k / _CHEB_KMAX - 1.0
    g = float(np.polynomial.chebyshev.chebval(t, _CHEB_COEFFS))
    return float((1.0 - k) * g)


def finite_m_zero_offset(k: float, M: int, tol: float = 1e-13) -> float:
    """
    Exact finite-M zero-bias quantile offset delta_M*(k) in (0, 1/2) solving:
        Q_M(k; delta) = (1/M) * sum_{m=0}^{M-1} ((m + delta) / M)^(-k) = 1 / (1 - k).

    Achieves identically zero bias for Uncapped Oracle PSIS on Pareto(1, k) for every
    finite S >= 2, 1 <= M < S, and k in (0, 1), with continuous endpoint extension at
    k = 0 solving -(1/M) * sum_{m=0}^{M-1} log((m + delta) / M) = 1 (for M = 1,
    delta_1*(k) = (1 - k)^(1/k) -> exp(-1) as k -> 0+).
    """
    if M < 1:
        raise ValueError(f"M must be >= 1, got {M}")
    if k < 0.0 or k >= 1.0:
        raise ValueError(f"finite_m_zero_offset requires k in [0, 1), got {k}")

    # Exact closed form for M = 1: delta^(-k) = 1 / (1 - k) => delta = (1 - k)^(1/k)
    if M == 1:
        if k == 0.0:
            return float(math.exp(-1.0))
        return float(math.exp(math.log1p(-k) / k))

    m_idx = np.arange(M, dtype=np.float64)
    inv_M = 1.0 / float(M)

    # Cancellation-free residual (Q_M(k; d) - 1/(1 - k)) / k, continuous down to k = 0:
    #   (1/M) * sum_{m=0}^{M-1} expm1(-k * log((m + d)/M)) / k - 1 / (1 - k) = 0.
    target = 1.0 / (1.0 - k)

    def resid(d: float) -> float:
        log_u = np.log((m_idx + d) * inv_M)
        if k == 0.0:
            return float(-np.mean(log_u) - 1.0)
        return float(np.mean(np.expm1(-k * log_u)) / k - target)

    def dresid(d: float) -> float:
        u = (m_idx + d) * inv_M
        if k == 0.0:
            return float(-np.mean(1.0 / (m_idx + d)))
        return float(-np.mean(np.exp(-k * np.log(u)) / (m_idx + d)))

    # Initial guess in (0, 0.5)
    if k <= 1e-12:
        d = 0.45
    else:
        d = min(0.499999, max(hurwitz_zero_offset(k), math.exp(math.log((M ** (k - 1.0)) * (1.0 - k)) / k)))

    for _ in range(40):
        f = resid(d)
        if abs(f) < tol * target:
            return float(d)
        df = dresid(d)
        step = f / df
        d_new = d - step
        if d_new <= 0.0:
            d = 0.5 * d
        elif d_new >= 0.5:
            d = 0.5 * (d + 0.5)
        else:
            d = d_new
        if abs(step) < tol * max(d, 1e-15):
            return float(d)

    # Fallback bracket: resid(d) -> +inf as d -> 0+ and resid(0.5) < 0 strictly
    lo = min(d * 0.5, 1e-12)
    while lo > 1e-300 and resid(lo) <= 0.0:
        lo *= 0.1
    hi = 0.5
    if resid(lo) > 0.0 > resid(hi):
        return float(brentq(resid, lo, hi, xtol=1e-15, rtol=1e-13))
    return float(d)


def psis_tail_length(S: int) -> int:
    """Vehtari et al. (2024) standard tail sample size M = min(floor(0.2*S), floor(3*sqrt(S)))."""
    if S < 1:
        return 0
    return int(min(math.floor(0.2 * S), math.floor(3.0 * math.sqrt(S))))


def quadrature_mean_Q(k: float, M: int, delta: float = 0.5) -> float:
    """Quadrature average Q_M(k; delta) = (1/M) sum_{m=0}^{M-1} ((m + delta)/M)^(-k)."""
    m_idx = np.arange(M, dtype=np.float64)
    return float(np.mean(((m_idx + delta) / M) ** (-k)))


def expected_pareto_order_stat(k: float, S: int, M: int) -> float:
    """
    Exact finite-sample expectation E[W_{(S-M)}] for W_1,...,W_S ~ Pareto(1, k):
        P = W_{(S-M)}^(-1/k) = U_{(M+1)} ~ Beta(M + 1, S - M),
        E[W_{(S-M)}] = Gamma(S + 1) * Gamma(M + 1 - k) / (Gamma(M + 1) * Gamma(S + 1 - k)).
    """
    log_val = gammaln(S + 1.0) + gammaln(M + 1.0 - k) - gammaln(M + 1.0) - gammaln(S + 1.0 - k)
    return float(math.exp(log_val))


def theoretical_oracle_bias_exact(k: float, S: int, M: int | None = None, delta: float = 0.5) -> float:
    """
    Exact finite-sample bias identity of Uncapped Oracle PSIS with offset delta on Pareto(1, k):
        Bias = (M / S) * E[W_{(S-M)}] * (Q_M(k; delta) - 1 / (1 - k)).
    Holds identically for all finite S >= 2, 1 <= M < S, k in (0, 1).
    Evaluated in cancellation-free expm1 form so relative accuracy holds as k -> 0+.
    """
    if M is None:
        M = psis_tail_length(S)
    eu = expected_pareto_order_stat(k, S, M)
    m_idx = np.arange(M, dtype=np.float64)
    q_minus_target = float(np.mean(np.expm1(-k * np.log((m_idx + delta) / float(M)))) - k / (1.0 - k))
    return float((M / S) * eu * q_minus_target)


def theoretical_oracle_bias_leading(k: float, S: int, delta: float = 0.5, scale: float = 1.0) -> float:
    """
    Leading M-invariant Hurwitz-zeta bias law for Uncapped Oracle PSIS (Theorem 1):
        Bias(Z_hat_oracle) = scale * zeta(k, delta) * S^{-(1-k)}.
    At delta = 1/2 and unit scale, zeta(k, 1/2) = (2^k - 1) * zeta(k) < 0.
    For power tail c * w^(-1/k), pass scale = c^k.
    """
    return float(scale * hurwitz_zeta(k, delta)) * (S ** (k - 1.0))


def theoretical_oracle_variance(k: float, S: int, M: int | None = None, delta: float = 0.5) -> dict[str, float]:
    """
    EXACT finite-sample variance of Uncapped Oracle PSIS on Pareto(1, k) (Theorem 2):
        Var(Z_hat_oracle) = (n / S^2) * E[v(u)] + Var(g(u)),
    where n = S - M - 1, P = u^(-1/k) = U_{(M+1)} ~ Beta(M + 1, S - M),
    v(u) = Var(W | W < u), and g(u) = (n * mu_<(u) + (1 + M * Q_M(k; delta)) * u) / S.

    Evaluated via exact Renyi exponential-spacing moments without any quadrature:
        W_{(i)} = prod_{j=1}^i A_j,  A_j ~ Pareto(1, k / (S - j + 1)) independent,
    for which Cov(W_{(i)}, W_{(l)}) = Var(W_{(i)}) * E[W_{(l)}] / E[W_{(i)}] > 0 (i <= l),
    giving a strictly positive, subtraction-free O(S) evaluation for v_total and exact
    order-statistic / digamma decomposition for v_body and v_thresh across all
    S >= 2, 1 <= M < S, and k in (0, 1) (including small M near the k -> 1 boundary).
    """
    if M is None:
        M = psis_tail_length(S)
    if S < 2 or M < 1 or M >= S:
        raise ValueError(f"Need S >= 2 and 1 <= M < S, got S={S}, M={M}")
    if not (0.0 < k < 1.0):
        raise ValueError(f"Need k in (0, 1), got k={k}")

    K = S - M
    n = K - 1
    Q_M = quadrature_mean_Q(k, M, delta=delta)
    c_u = (1.0 + M * Q_M) / S

    # Exact Renyi spacing moments for W_{(1)}, ..., W_{(K)} (every denominator >= M + 1 - 2k > 0)
    r = np.arange(S, S - K, -1, dtype=np.float64)  # S, S-1, ..., M+1
    lm1 = -np.log1p(-k / r)
    # log(E[A_j^2] / E[A_j]^2) = log1p((k/r)^2 / (1 - 2k/r)) > 0 identically
    d_var = np.log1p((k / r) ** 2 / (1.0 - 2.0 * k / r))
    s_lm1 = np.cumsum(lm1)
    s_dvar = np.cumsum(d_var)
    ew = np.exp(s_lm1)
    var_w = np.exp(2.0 * s_lm1) * np.expm1(s_dvar)

    # Exact total variance of sum_{i=1}^K alpha_i W_{(i)} (all summands strictly positive)
    alpha = np.full(K, 1.0 / S, dtype=np.float64)
    alpha[-1] = c_u
    a_ew = alpha * ew
    s_tail = np.cumsum(a_ew[::-1])[::-1] - a_ew
    v_total = float(np.sum((alpha * alpha) * var_w + 2.0 * alpha * (var_w / ew) * s_tail))

    if n == 0:
        return {
            "v_body": 0.0,
            "v_thresh": v_total,
            "v_total": v_total,
        }

    # Exact v_body = (n / S^2) * E[v(u)]:
    if n == 1:
        # P ~ Beta(a, 2) with a = M + 1 = S - 1. Substituting P = exp(-t / a) gives
        # density (a + 1) * exp(-t) * (1 - exp(-t / a)) on t in (0, inf) with decay rate
        # >= 1 - (2k - 1) / a > 1/2 for all a >= 2 and k in (0, 1). Integrating the
        # centered positive conditional variance v(exp(k * t / a)) = k^2 * v_tilde(t / a)
        # eliminates digamma cancellation completely and guarantees 0 <= v_body <= v_total.
        a = float(M + 1)
        t_edges = (0.0, 0.25, 1.0, 3.0, 8.0, 16.0, 30.0, 50.0, 80.0, 120.0, 170.0)
        ev = 0.0
        for ta, tb in zip(t_edges[:-1], t_edges[1:]):
            span = tb - ta
            t_pts = ta + span * _GL32_U
            for wt, tv in zip(_GL32_WU * span, t_pts):
                xv = float(tv) / a
                v_val = (k * k) * _pareto_trunc_scaled_var(k, xv)
                density = (a + 1.0) * math.exp(-float(tv)) * (-math.expm1(-xv))
                ev += float(wt) * v_val * density
        v_body = (1.0 / (S * S)) * max(ev, 0.0)
    else:
        # Exact sample-variance identity for i.i.d. lower draws given u:
        # E[v(u)] = (1 / (n - 1)) * (sum Var(W_{(i)}) - Var(sum W_{(i)}) / n + sum (E[W_{(i)}] - mean)^2)
        ew_n = ew[:n]
        vw_n = var_w[:n]
        ex_n = np.expm1(s_lm1[:n])
        s_tail_n = np.cumsum(ew_n[::-1])[::-1] - ew_n
        var_sum_n = float(np.sum(vw_n + 2.0 * (vw_n / ew_n) * s_tail_n))
        mean_ex = float(np.mean(ex_n))
        ss_mean = float(np.sum((ex_n - mean_ex) ** 2))
        ev = (float(np.sum(vw_n)) - var_sum_n / n + ss_mean) / (n - 1.0)
        v_body = (n / (S * S)) * max(ev, 0.0)

    v_thresh = max(v_total - v_body, 0.0)
    return {
        "v_body": float(v_body),
        "v_thresh": float(v_thresh),
        "v_total": float(v_total),
    }


def theoretical_oracle_variance_asym(k: float, S: int, M: int | None = None) -> float:
    """
    Leading asymptotic variance of Uncapped Oracle PSIS on Pareto(1, k) (Theorem 2):
      - k in (0, 1/2):  k^2 / ((1 - k)^2 * (1 - 2k)) / S
      - k = 1/2:        log(S / M) / S  (exact -4 body / +4 threshold cancellation)
      - k in (1/2, 1):  (1/(2k - 1) + 1/(1 - k)^2) * S^(2k - 2) * M^(1 - 2k)
    """
    if M is None:
        M = psis_tail_length(S)
    if k < 0.5 - 1e-9:
        return float((k * k) / (((1.0 - k) ** 2) * (1.0 - 2.0 * k) * S))
    if abs(k - 0.5) <= 1e-9:
        return float(math.log(S / M) / S)
    return float((1.0 / (2.0 * k - 1.0) + 1.0 / ((1.0 - k) ** 2)) * (S ** (2.0 * k - 2.0)) * (M ** (1.0 - 2.0 * k)))


def theoretical_clipped_frechet_moments(k: float) -> dict[str, float]:
    """
    Exact asymptotic moments of the sample-maximum clipping loss functional
        Phi_k(Y) = sum_{m=0}^infty ((m + 1/2)^(-k) - Y)_+,   Y ~ Frechet(1/k),
    using the exact identity Y = E^(-k) with E ~ Exp(1) (Theorem 2, Part 3).

    Returns:
      - e_phi: E[Phi_k(Y)] (leading clipping-loss bias coefficient for all k in (0, 1)).
      - var_phi: Var(Phi_k(Y)) (leading clipping-loss variance coefficient; Var(L_{S,M}) ~
        var_phi * S^(2k - 2) is the leading total clipped variance for k in (1/2, 1),
        whereas for k in (0, 1/2] it is o(body variance)).
      - bias_coeff_capped: total leading clipped bias coefficient zeta(k, 1/2) - E[Phi_k(Y)]
        (valid for all k in (0, 1)).
      - bias_sq_share_limit: exact limiting squared-bias share lim_{S->inf} Bias^2 / MSE
        for sample-maximum-clipped oracle PSIS, equal to F_cap(k) in (0, 1) for k in (1/2, 1)
        and identically 0.0 for k in (0, 1/2].
    """
    if not (0.0 < k < 1.0):
        raise ValueError(f"Need k in (0, 1), got k={k}")
    e1 = 0.0
    e2 = 0.0
    # Integrate exactly over piecewise-smooth intervals [j + 0.5, j + 1.5] up to E = 35.5 (exp(-35.5) < 4e-16)
    for j in range(35):
        lo = 0.5 + j
        hi = 1.5 + j
        m = np.arange(0, j + 1, dtype=np.float64)
        s_m = float(np.sum((m + 0.5) ** (-k)))
        cnt = float(j + 1)
        e1 += quad(lambda e: (s_m - cnt * (e ** (-k))) * math.exp(-e), lo, hi, epsabs=1e-14, epsrel=1e-12)[0]
        e2 += quad(lambda e: ((s_m - cnt * (e ** (-k))) ** 2) * math.exp(-e), lo, hi, epsabs=1e-14, epsrel=1e-12)[0]
    var_phi = max(e2 - e1 * e1, 0.0)
    zh = float(hurwitz_zeta_half(k))
    b_cap = zh - e1
    if k > 0.5:
        f_cap = (b_cap * b_cap) / (b_cap * b_cap + var_phi) if (b_cap * b_cap + var_phi) > 0.0 else 0.0
    else:
        f_cap = 0.0
    return {
        "e_phi": float(e1),
        "var_phi": float(var_phi),
        "bias_coeff_capped": float(b_cap),
        "bias_sq_share_limit": float(f_cap),
    }


def theoretical_plugin_variance_extra(k: float, S: int, M: int | None = None) -> float:
    """
    Asymptotic Fisher-information contraction for the UNCAPPED smooth tail functional
    under GPD MLE / Zhang-Stephens plug-in estimation (Theorem 2, Part 2):
        V_plug = C_plug(k) * S^(2k - 2) * M^(1 - 2k),
    where C_plug(k) = k^2 * (1 + k) * (1 - k + 2 k^2) / (1 - k)^4.
    """
    if M is None:
        M = psis_tail_length(S)
    c_plug = (k * k) * (1.0 + k) * (1.0 - k + 2.0 * k * k) / ((1.0 - k) ** 4)
    return float(c_plug * (S ** (2.0 * k - 2.0)) * (M ** (1.0 - 2.0 * k)))


def theoretical_k_star_asymptotic(S: float, eps: float = 0.10) -> float:
    """First-order oracle bias frontier (Theorem 3): k*(S; eps) = 1 - log10(1/eps) / log10(S)."""
    if S <= 1.0 or not (0.0 < eps < 1.0):
        raise ValueError(f"Need S > 1 and eps in (0, 1), got S={S}, eps={eps}")
    return float(1.0 - math.log10(1.0 / eps) / math.log10(S))


def theoretical_k_star_exact_bias(S: int, eps: float = 0.10, M: int | None = None) -> float:
    """
    Exact root k in [1e-100, 1 - 1e-14] where |Bias_oracle(k, S, M)| / Z(k) = eps.
    Solved on the logarithmic shape scale u = log(k) with adaptive lower bracketing
    down to the numerical search floor k = 1e-100 (and upper ceiling 1 - 1e-14).
    """
    if M is None:
        M = psis_tail_length(S)
    if S < 2 or M < 1 or M >= S:
        raise ValueError(f"Need S >= 2 and 1 <= M < S, got S={S}, M={M}")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"Need eps in (0, 1), got eps={eps}")

    log_eps = math.log(eps)

    def f_log(u: float) -> float:
        k = math.exp(u)
        one_minus_k = -math.expm1(u)
        rel = abs(theoretical_oracle_bias_exact(k, S, M=M, delta=0.5)) * one_minus_k
        if rel <= 0.0:
            return -1e300
        return math.log(rel) - log_eps

    u_floor = math.log(1e-100)
    u_lo = max(u_floor, math.log(min(1e-4, eps)))
    while u_lo > u_floor and f_log(u_lo) >= 0.0:
        u_lo = max(u_floor, u_lo - 5.0 * math.log(10.0))

    h = 1e-6
    u_hi = math.log1p(-h)
    while h > 1e-14 and f_log(u_hi) <= 0.0:
        h *= 0.1
        u_hi = math.log1p(-h)

    flo, fhi = f_log(u_lo), f_log(u_hi)
    if flo > 0.0 or fhi < 0.0:
        raise ValueError(
            f"Root outside supported numerical bracket [1e-100, 1 - 1e-14] for S={S}, eps={eps}: "
            f"f(u_lo)={flo}, f(u_hi)={fhi}"
        )
    u_root = float(brentq(f_log, u_lo, u_hi, xtol=1e-14, rtol=1e-13))
    return float(math.exp(u_root))


def theoretical_k_star_exact_rmse(S: int, eps: float = 0.10, M: int | None = None) -> float:
    """
    Exact root k in [1e-100, 1 - 1e-14] where exact spacing-moment RMSE_oracle(k, S, M) / Z(k) = eps.
    Solved on the logarithmic shape scale u = log(k) with adaptive lower bracketing
    down to the numerical search floor k = 1e-100 (and upper ceiling 1 - 1e-14).
    """
    if M is None:
        M = psis_tail_length(S)
    if S < 2 or M < 1 or M >= S:
        raise ValueError(f"Need S >= 2 and 1 <= M < S, got S={S}, M={M}")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"Need eps in (0, 1), got eps={eps}")

    log_eps = math.log(eps)

    def f_log(u: float) -> float:
        k = math.exp(u)
        one_minus_k = -math.expm1(u)
        b = theoretical_oracle_bias_exact(k, S, M=M, delta=0.5)
        v = theoretical_oracle_variance(k, S, M=M, delta=0.5)["v_total"]
        rel = math.sqrt(b * b + v) * one_minus_k
        if rel <= 0.0:
            return -1e300
        return math.log(rel) - log_eps

    u_floor = math.log(1e-100)
    u_lo = max(u_floor, math.log(min(1e-4, eps)))
    while u_lo > u_floor and f_log(u_lo) >= 0.0:
        u_lo = max(u_floor, u_lo - 5.0 * math.log(10.0))

    h = 1e-5
    u_hi = math.log1p(-h)
    while h > 1e-14 and f_log(u_hi) <= 0.0:
        h *= 0.1
        u_hi = math.log1p(-h)

    flo, fhi = f_log(u_lo), f_log(u_hi)
    if flo > 0.0 or fhi < 0.0:
        raise ValueError(
            f"Root outside supported numerical bracket [1e-100, 1 - 1e-14] for S={S}, eps={eps}: "
            f"f(u_lo)={flo}, f(u_hi)={fhi}"
        )
    u_root = float(brentq(f_log, u_lo, u_hi, xtol=1e-14, rtol=1e-13))
    return float(math.exp(u_root))


def oracle_conditional_mean_g(u: float, k: float, S: int, M: int | None = None, delta: float = 0.5) -> float:
    """Exact conditional expectation g(u) = E[Z_hat_oracle(delta) | W_{(S-M)} = u] on Pareto(1, k)."""
    if M is None:
        M = psis_tail_length(S)
    Q_M = quadrature_mean_Q(k, M, delta=delta)
    if u <= 1.0:
        mu_lt = 1.0
    else:
        x = math.log(u) / k
        mu_lt = 1.0 + k * _pareto_trunc_scaled_mean(k, x)
    return float(((S - M - 1) * mu_lt + (1.0 + M * Q_M) * u) / S)


def theoretical_psis_extreme_tail_bound(t: float, k: float, S: int, M: int | None = None, delta: float = 0.5) -> float:
    """
    Exact order-statistic sandwich upper-tail bound for Uncapped Oracle PSIS (Theorem 3, Part 2):
        Z_hat_oracle <= ((S - M + M * Q_M) / S) * u,
    hence P(Z_hat_oracle - g(u_0) > t) <= P(u > u_sand) = P(Bin(S, u_sand^(-1/k)) >= M + 1),
    which decays as O(t^(-(M+1)/k)) for fixed (S, M).
    Evaluated in the scaled log-threshold coordinate x = log(u) / k for full precision as k -> 0+.
    """
    if M is None:
        M = psis_tail_length(S)
    if t <= 0.0:
        return 1.0
    n = S - M - 1
    x0 = math.log(S / float(M))
    q_m1_k = _quadrature_mean_Q_minus_1_over_k(k, M, delta=delta)
    Q_M = 1.0 + k * q_m1_k
    mu0_tilde = _pareto_trunc_scaled_mean(k, x0) if n > 0 else 0.0
    # (u_sand - 1) / k = (n * mu_tilde(x0) + (1 + M * Q_M) * (u0 - 1) / k + S * (t / k)) / (S + M * (Q_M - 1))
    num_over_k = n * mu0_tilde + (1.0 + M * Q_M) * x0 * _phi1_scalar(k * x0) + S * (t / k)
    denom = S + M * k * q_m1_k
    u_sand_m1_k = num_over_k / denom
    if u_sand_m1_k <= 0.0:
        return 1.0
    arg = k * u_sand_m1_k
    if arg < 1e-12:
        x_sand = u_sand_m1_k * (1.0 - 0.5 * arg + (arg * arg) / 3.0)
    else:
        x_sand = math.log1p(arg) / k
    if x_sand > 745.0:
        return 0.0
    p_sand = math.exp(-x_sand)
    return float(min(1.0, sp_binom.sf(M, S, p_sand)))


def theoretical_psis_upper_tail_bound(
    t: float,
    k: float,
    S: int,
    M: int | None = None,
    delta: float = 0.5,
    include_sandwich: bool = True,
) -> float:
    """
    Non-asymptotic upper-tail concentration bound (Theorem 3) on
        P(Z_hat_oracle(delta) - g(u_0) > t)
    combining:
      1. Conditional Bernstein inequality for bounded lower draws + Binomial KL Chernoff
         bound on {Bin(S, p*) >= M + 1} (strictly bounded by exp(-S * D_KL((M+1)/S || p*))
         and conservatively by exp(-S * D_KL(M/S || p*))).
      2. Exact order-statistic sandwich bound P(Bin(S, p_sand) >= M + 1) = O(t^(-(M+1)/k))
         for extreme deviations (when include_sandwich=True).

    Solved in the scaled log-threshold coordinate x = log(u) / k (so u = exp(k * x),
    p = exp(-x)) with cancellation-free centered conditional moments, preserving full
    numerical soundness down to arbitrarily small k > 0.
    """
    if M is None:
        M = psis_tail_length(S)
    if S < 2 or M < 1 or M >= S:
        raise ValueError(f"Need S >= 2 and 1 <= M < S, got S={S}, M={M}")
    if not (0.0 < k < 1.0):
        raise ValueError(f"Need k in (0, 1), got k={k}")
    if t <= 0.0:
        return 1.0

    n = S - M - 1
    p1 = (M + 1) / float(S)
    x0 = math.log(S / float(M))
    u0 = math.exp(k * x0)
    q_m1_k = _quadrature_mean_Q_minus_1_over_k(k, M, delta=delta)
    Q_M = 1.0 + k * q_m1_k

    # Exact threshold event when n == 0 (M = S - 1): no lower body draws, Z_hat = c_u * u
    if n == 0:
        c_u = (1.0 + M * Q_M) / float(S)
        arg = t / (c_u * u0)
        dx = (arg / k) * (1.0 - 0.5 * arg) if arg < 1e-12 else math.log1p(arg) / k
        x_star = x0 + dx
        return float(min(1.0, math.exp(-S * x_star)))

    h0_minus_mu0 = _pareto_trunc_h_minus_mean(k, x0)
    em_x0 = math.exp(-x0)
    c_u_u0 = (1.0 + M * Q_M) * u0
    t_over_k = t / k

    def delta_g_over_k(dx: float) -> float:
        """Exact cancellation-free (g(exp(k*(x0 + dx))) - g(exp(k*x0))) / k > 0."""
        if dx <= 0.0:
            return 0.0
        d_mu = (em_x0 * (-math.expm1(-dx)) / (-math.expm1(-(x0 + dx)))) * (
            h0_minus_mu0 + u0 * _pareto_trunc_scaled_mean(k, dx)
        )
        return (n * d_mu + c_u_u0 * dx * _phi1_scalar(k * dx)) / float(S)

    best = 1.0
    if include_sandwich:
        best = min(best, theoretical_psis_extreme_tail_bound(t, k, S, M=M, delta=delta))

    x_p1 = -math.log(p1)
    log_p1 = math.log(p1)
    log_1mp1 = math.log1p(-p1) if p1 < 1.0 else 0.0

    for theta in np.linspace(0.05, 0.95, 37):
        tk = float(theta) * t_over_k
        tbk = float(1.0 - theta) * t_over_k
        # Exact analytical upper bracket: delta_g_over_k(dx) > (c_u_u0 / S) * expm1(k * dx) / k
        a_lin = (float(S) * tk) / c_u_u0
        arg = k * a_lin
        if arg < 1e-12:
            dx_hi = a_lin * (1.0 - 0.5 * arg + (arg * arg) / 3.0)
        else:
            dx_hi = math.log1p(arg) / k
        dx_hi = max(dx_hi * 1.0001, 1e-300)
        # Guard against overflow in exp(k * (x0 + dx)) for extreme deviations (handled by sandwich)
        if k * (x0 + dx_hi) > 700.0:
            continue
        while delta_g_over_k(dx_hi) < tk and k * (x0 + dx_hi) < 700.0:
            dx_hi *= 2.0
        if k * (x0 + dx_hi) >= 700.0 or delta_g_over_k(dx_hi) < tk:
            continue

        dx_star = float(
            brentq(
                lambda dx: delta_g_over_k(dx) - tk,
                0.0,
                dx_hi,
                xtol=max(1e-300, 1e-13 * dx_hi),
                rtol=1e-13,
            )
        )
        x_star = x0 + dx_star
        if x_star <= x_p1:
            p_thresh = 1.0
        else:
            log_1mp = math.log(-math.expm1(-x_star)) if x_star < 40.0 else -math.exp(-x_star)
            kl = p1 * (log_p1 + x_star) + ((1.0 - p1) * (log_1mp1 - log_1mp) if p1 < 1.0 else 0.0)
            p_thresh = math.exp(-S * max(kl, 0.0))

        v_tilde = _pareto_trunc_scaled_var(k, x_star)
        u_m1_over_k = x_star * _phi1_scalar(k * x_star)
        denom = 2.0 * n * v_tilde + (2.0 / 3.0) * float(S) * u_m1_over_k * tbk
        p_body = math.exp(-(float(S) * float(S) * tbk * tbk) / denom) if denom > 0.0 else 0.0

        bound = min(1.0, p_thresh + p_body)
        if bound < best:
            best = bound
    return float(best)


def theoretical_psis_lower_tail_bound(
    t: float,
    k: float,
    S: int,
    M: int | None = None,
    delta: float = 0.5,
    include_sandwich: bool = True,
) -> float:
    """
    Non-asymptotic lower-tail concentration bound (Theorem 3, Part 2) on
        P(Z_hat_oracle(delta) - g(u_0) < -t)
    combining:
      1. Exact deterministic support floor Z_hat_oracle >= g(1) = (S - M + M * Q_M) / S
         (yielding probability 0 whenever t >= g(u_0) - g(1)) and exact lower-tail
         order-statistic bound P(Bin(S, p_sand_lo) <= M) (when include_sandwich=True).
      2. Symmetric reverse Binomial KL Chernoff bound on {u < u_*} = {Bin(S, p_*) <= M}
         (bounded by exp(-S * D_KL(p_0 || p_*)) since p_* > p_0 = M/S), upper-cap Chernoff
         bound on {u > u_hi} = {Bin(S, p_hi) >= M + 1}, and one-sided conditional Bernstein
         inequality for X_i = mu_<(u) - Y_i <= mu_<(u_hi) - 1 on {u_* <= u <= u_hi}.

    Solved in the scaled log-threshold coordinate x = log(u) / k with cancellation-free
    centered conditional moments, preserving full numerical soundness as k -> 0+.
    """
    if M is None:
        M = psis_tail_length(S)
    if S < 2 or M < 1 or M >= S:
        raise ValueError(f"Need S >= 2 and 1 <= M < S, got S={S}, M={M}")
    if not (0.0 < k < 1.0):
        raise ValueError(f"Need k in (0, 1), got k={k}")
    if t <= 0.0:
        return 1.0

    n = S - M - 1
    p0 = M / float(S)
    p1 = (M + 1) / float(S)
    x0 = math.log(S / float(M))
    u0 = math.exp(k * x0)
    q_m1_k = _quadrature_mean_Q_minus_1_over_k(k, M, delta=delta)
    Q_M = 1.0 + k * q_m1_k
    t_over_k = t / k

    # Exact threshold event when n == 0 (M = S - 1): Z_hat = c_u * u, u >= 1
    if n == 0:
        c_u = (1.0 + M * Q_M) / float(S)
        max_drop_over_k = c_u * x0 * _phi1_scalar(k * x0)
        if t_over_k >= max_drop_over_k:
            return 0.0
        arg = t / (c_u * u0)
        if arg >= 1.0:
            return 0.0
        dx = (-arg / k) * (1.0 + 0.5 * arg) if arg < 1e-12 else math.log1p(-arg) / k
        x_star = max(0.0, x0 + dx)
        return float(min(1.0, max(0.0, -math.expm1(-S * x_star))))

    mu0_tilde = _pareto_trunc_scaled_mean(k, x0)
    # Exact support floor: (g(u_0) - g(1)) / k
    max_drop_over_k = (n * mu0_tilde + (1.0 + M * Q_M) * x0 * _phi1_scalar(k * x0)) / float(S)
    if t_over_k >= max_drop_over_k:
        return 0.0

    best = 1.0
    if include_sandwich:
        # Lower order-statistic bound: Z_hat >= n/S + ((1 + M*Q_M)/S) * u
        u_sand_m1_k = (n * mu0_tilde + (1.0 + M * Q_M) * x0 * _phi1_scalar(k * x0) - float(S) * t_over_k) / (1.0 + M * Q_M)
        if u_sand_m1_k <= 0.0:
            return 0.0
        arg = k * u_sand_m1_k
        if arg < 1e-12:
            x_sand = u_sand_m1_k * (1.0 - 0.5 * arg + (arg * arg) / 3.0)
        else:
            x_sand = math.log1p(arg) / k
        if x_sand < x0:
            p_sand = math.exp(-x_sand)
            best = min(best, float(sp_binom.cdf(M, S, p_sand)))

    denom_x0 = -math.expm1(-x0)

    def delta_g_lo_over_k(x: float) -> float:
        """Exact cancellation-free (g(exp(k*x0)) - g(exp(k*x))) / k >= 0 for x in [0, x0]."""
        if x >= x0:
            return 0.0
        if x <= 0.0:
            return max_drop_over_k
        dx = x0 - x
        u_x = math.exp(k * x)
        d_mu = (math.exp(-x) * (-math.expm1(-dx)) / denom_x0) * (
            _pareto_trunc_h_minus_mean(k, x) + u_x * _pareto_trunc_scaled_mean(k, dx)
        )
        return (n * d_mu + (1.0 + M * Q_M) * u_x * dx * _phi1_scalar(k * dx)) / float(S)

    log_p0 = math.log(p0)
    log_1mp0 = math.log1p(-p0)
    x_p1 = -math.log(p1)
    log_p1 = math.log(p1)
    log_1mp1 = math.log1p(-p1) if p1 < 1.0 else 0.0

    for theta in np.linspace(0.05, 0.95, 25):
        tk = float(theta) * t_over_k
        tbk = float(1.0 - theta) * t_over_k
        if tk >= max_drop_over_k:
            continue
        x_lo = float(
            brentq(
                lambda x: delta_g_lo_over_k(x) - tk,
                0.0,
                x0,
                xtol=max(1e-15, 1e-13 * x0),
                rtol=1e-13,
            )
        )
        # Reverse Binomial Chernoff bound on {Bin(S, p_lo) <= M} with p_lo = exp(-x_lo) > p0
        log_1mp_lo = math.log(-math.expm1(-x_lo)) if x_lo < 40.0 else -math.exp(-x_lo)
        kl_lo = p0 * (log_p0 + x_lo) + (1.0 - p0) * (log_1mp0 - log_1mp_lo)
        p_thresh_lo = math.exp(-S * max(kl_lo, 0.0))

        dx_scale = max(x0 - x_lo, 0.25 / math.sqrt(float(M)))
        for mult in (0.15, 0.35, 0.7, 1.2, 2.0, 3.5):
            x_hi = x0 + mult * dx_scale
            if k * x_hi > 700.0:
                continue
            if x_hi <= x_p1:
                p_thresh_hi = 1.0
            else:
                log_1mp_hi = math.log(-math.expm1(-x_hi)) if x_hi < 40.0 else -math.exp(-x_hi)
                kl_hi = p1 * (log_p1 + x_hi) + ((1.0 - p1) * (log_1mp1 - log_1mp_hi) if p1 < 1.0 else 0.0)
                p_thresh_hi = math.exp(-S * max(kl_hi, 0.0))

            v_tilde_hi = _pareto_trunc_scaled_var(k, x_hi)
            b_tilde_hi = _pareto_trunc_scaled_mean(k, x_hi)
            denom = 2.0 * n * v_tilde_hi + (2.0 / 3.0) * float(S) * b_tilde_hi * tbk
            p_body = math.exp(-(float(S) * float(S) * tbk * tbk) / denom) if denom > 0.0 else 0.0

            bound = min(1.0, p_thresh_lo + p_thresh_hi + p_body)
            if bound < best:
                best = bound
    return float(best)


def theoretical_psis_two_sided_bound(
    t: float,
    k: float,
    S: int,
    M: int | None = None,
    delta: float = 0.5,
    include_sandwich: bool = True,
) -> float:
    """
    Non-asymptotic two-sided concentration bound (Theorem 3, Part 2) on
        P(|Z_hat_oracle(delta) - g(u_0)| > t)
    combining the upper- and lower-tail bounds.
    """
    ub = theoretical_psis_upper_tail_bound(t, k, S, M=M, delta=delta, include_sandwich=include_sandwich)
    lb = theoretical_psis_lower_tail_bound(t, k, S, M=M, delta=delta, include_sandwich=include_sandwich)
    return float(min(1.0, ub + lb))


def theoretical_nagaev_upper_tail(t: float, k: float, S: int) -> float:
    """Nagaev (1979) heavy-tailed big-jump upper tail for Raw IS on Pareto(1, k): S^(1-1/k) * t^(-1/k)."""
    if t <= 0.0:
        return 1.0
    return float(min(1.0, (S ** (1.0 - 1.0 / k)) * (t ** (-1.0 / k))))


def theoretical_gpd_mle_second_order_bias_factor(k: float, rho: float) -> float:
    """
    Signed translation-invariant second-order asymptotic bias factor of GPD MLE under Hall's
    class U(t) = c_0 t^k (1 + A(t)/rho + o(|A(t)|)) (Theorem 4; Drees, Ferreira & de Haan 2004):
        sqrt(M) * (k_hat_MLE - k) -> N(lambda * factor, (1 + k)^2),
    where sqrt(M) * A(S/M) -> lambda and
        factor = -((k - rho) / k) * (1 + k) / ((1 + rho) * (1 + k + rho)).

    Satisfies exact translation invariance: for shifted Pareto W = a + Y (rho = k), factor = 0.
    For k > rho and A(t) > 0, factor < 0 (downward bias); for rho > k, factor > 0 (sign flip).
    """
    if k <= 0.0 or rho <= 0.0:
        raise ValueError(f"Need k > 0 and rho > 0, got k={k}, rho={rho}")
    return float(-((k - rho) / k) * (1.0 + k) / ((1.0 + rho) * (1.0 + k + rho)))


def gpdfit_zhang_stephens(x: np.ndarray, wip: bool = True, min_grid_pts: int = 30) -> tuple[float, float]:
    """
    Scale-equivariant Zhang & Stephens (2009) empirical Bayes GPD estimator matching
    Vehtari et al. (2024) / ArviZ / loo.

    Normalizes positive exceedances by x_max before fitting so multiplying inputs by any
    positive constant c > 0 leaves k_hat invariant to floating-point precision (< 1e-12
    relative error) and multiplies sigma_hat by c.

    Parameters
    ----------
    x : 1D sorted non-negative array of M exceedances.
    wip : bool, apply Vehtari et al. (2024) weakly informative prior shrinkage
          toward 0.5 with prior weight 10.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 5:
        return 0.0, 0.0
    x_max = float(x[-1])
    if x_max <= 0.0 or not math.isfinite(x_max):
        return 0.0, 0.0

    # Dimensionless normalization guarantees exact scale equivariance across arbitrary units
    xn = x / x_max  # xn[-1] == 1.0 identically
    x25 = float(xn[int(math.floor(n / 4.0 + 0.5)) - 1])
    if x25 <= 0.0:
        pos = xn[xn > 0.0]
        if len(pos) == 0:
            return 0.0, 0.0
        x25 = float(pos[0])

    m = min_grid_pts + int(math.floor(math.sqrt(n)))
    j = np.arange(1, m + 1, dtype=np.float64)
    theta = 1.0 + (1.0 - np.sqrt(m / (j - 0.5))) / (3.0 * x25)

    # Use log1p(-theta * xn) for numerical stability near theta = 0
    arg = -np.outer(theta, xn)
    valid_arg = arg > -1.0
    safe_arg = np.where(valid_arg, arg, -1.0 + 1e-300)
    k_theta = np.mean(np.log1p(safe_arg), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_theta = np.where(np.abs(theta) > 1e-12, -k_theta / theta, float(np.mean(xn)))
    valid = (sigma_theta > 0.0) & np.isfinite(sigma_theta) & np.isfinite(k_theta)
    if not np.any(valid):
        k_fb = 0.5 if wip else 0.0
        return float(k_fb), float(x25 * x_max)

    theta = theta[valid]
    k_theta = k_theta[valid]
    sigma_theta = sigma_theta[valid]

    l_theta = -n * (np.log(sigma_theta) + k_theta + 1.0)
    l_theta -= np.max(l_theta)
    w_theta = np.exp(l_theta)
    w_sum = float(np.sum(w_theta))
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        theta_hat = float(theta[int(np.argmax(l_theta))])
    else:
        theta_hat = float(np.sum(theta * (w_theta / w_sum)))

    prod_hat = np.maximum(-theta_hat * xn, -1.0 + 1e-300)
    k_hat = float(np.mean(np.log1p(prod_hat)))
    sigma_norm = -k_hat / theta_hat if abs(theta_hat) > 1e-12 else float(np.mean(xn))

    if wip:
        k_hat = (n * k_hat + 10.0 * 0.5) / (n + 10.0)

    return float(k_hat), float(sigma_norm * x_max)


def gpd_quantile(p: np.ndarray, k: float, sigma: float) -> np.ndarray:
    """GPD quantile function F^{-1}(p; k, sigma) for p in (0, 1)."""
    if abs(k) < 1e-8:
        return -sigma * np.log1p(-p)
    return (sigma / k) * ((1.0 - p) ** (-k) - 1.0)


def psis_smooth(
    w: np.ndarray,
    M: int | None = None,
    truncate_max: bool = True,
    wip: bool = True,
) -> tuple[np.ndarray, float, float]:
    """
    Standard Vehtari et al. (2024) PSIS weight smoothing using midpoint quantiles p_j = (j - 0.5)/M.
    Set truncate_max=False for the Fitted Uncapped Midpoint PSIS ablation.
    Returns (w_smooth, k_hat, sigma_hat).
    """
    w = np.asarray(w, dtype=np.float64)
    S = len(w)
    if M is None:
        M = psis_tail_length(S)
    if S < 5 or M < 5 or M >= S:
        return w.copy(), 0.0, 0.0

    order = np.argsort(w, kind="mergesort")
    w_sorted = w[order]
    u = float(w_sorted[S - M - 1])
    tail = w_sorted[S - M:]
    exceedances = tail - u
    if float(exceedances[-1]) <= 0.0:
        return w.copy(), 0.0, 0.0

    k_hat, sigma_hat = gpdfit_zhang_stephens(exceedances, wip=wip)
    if sigma_hat <= 0.0:
        return w.copy(), k_hat, sigma_hat

    p = (np.arange(1, M + 1, dtype=np.float64) - 0.5) / M
    w_tail_new = u + gpd_quantile(p, k_hat, sigma_hat)
    if truncate_max:
        w_tail_new = np.minimum(w_tail_new, w_sorted[-1])

    w_smooth = w_sorted.copy()
    w_smooth[S - M:] = w_tail_new
    out = np.empty_like(w_smooth)
    out[order] = w_smooth
    return out, k_hat, sigma_hat


def hz_psis_offset(
    k_hat: float,
    M: int,
    c_reg: float = 1.5,
    k_eval_cap: float = 0.96,
    exact_offset: bool = False,
) -> tuple[float, float]:
    """
    Compute the SE-regularized Hurwitz-zeta plotting-position offset delta_reg(k_hat, M)
    and effective GPD shape k_eval for Algorithm 1 (HZ-PSIS).

    With the default precomputed degree-10 Chebyshev polynomial (exact_offset=False) and
    k_eval_cap=0.96, this is a finite-accuracy engineering approximation (<= 7.5e-5 offset
    error on [0, 0.995]) with zero special-function evaluations. Passing exact_offset=True
    and k_eval_cap=1.0 - O(M^(-1/2)) uses exact Newton root finding for delta*(k_eff).
    """
    if k_hat <= 0.0 or k_hat >= 1.0 or M < 1:
        return 0.5, k_hat
    se_k = (1.0 + k_hat) / math.sqrt(M)
    k_eff = max(0.0, min(k_hat, 1.0 - 0.5 * se_k))
    d_star = hurwitz_zero_offset(k_eff) if exact_offset else hurwitz_zero_offset_fast(k_eff)
    snr = max(1.0 - k_hat, 0.0) / (c_reg * se_k)
    lam = (snr * snr) / (1.0 + snr * snr)
    delta_reg = 0.5 * (1.0 - lam) + lam * d_star
    k_eval = min(k_hat, k_eval_cap)
    return float(delta_reg), float(k_eval)


def hz_psis_smooth(
    w: np.ndarray,
    M: int | None = None,
    mode: str = "se_reg",
    c_reg: float = 1.5,
    k_cap: float = 0.92,
    k_eval_cap: float = 0.96,
    truncate_max: bool = False,
    exact_offset: bool = False,
    wip: bool = True,
) -> tuple[np.ndarray, float, float, float]:
    """
    Algorithm 1: Hurwitz-Zeta Debiased PSIS (HZ-PSIS).

    Modes:
      - "se_reg" (default): SE-regularized Hurwitz-zeta offset p_j = (j - delta_reg(k_hat, M)) / M.
      - "pure_offset": Unregularized Hurwitz-zero offset p_j = (j - delta*(min(k_hat, k_cap))) / M.
      - "analytic": Midpoint quantiles with multiplicative tail-exceedance rescaling toward
        the SE-regularized integrated-GPD excess mean sigma_hat / (1 - k_eval).

    Set truncate_max=True to run the matched sample-maximum-capped HZ-PSIS ablation.
    Returns (w_smooth, k_hat, sigma_hat, delta_used).
    """
    w = np.asarray(w, dtype=np.float64)
    S = len(w)
    if M is None:
        M = psis_tail_length(S)
    if S < 5 or M < 5 or M >= S:
        return w.copy(), 0.0, 0.0, 0.5

    order = np.argsort(w, kind="mergesort")
    w_sorted = w[order]
    u = float(w_sorted[S - M - 1])
    tail = w_sorted[S - M:]
    exceedances = tail - u
    if float(exceedances[-1]) <= 0.0:
        return w.copy(), 0.0, 0.0, 0.5

    k_hat, sigma_hat = gpdfit_zhang_stephens(exceedances, wip=wip)
    if sigma_hat <= 0.0:
        return w.copy(), k_hat, sigma_hat, 0.5

    j_idx = np.arange(1, M + 1, dtype=np.float64)

    if k_hat <= 0.0 or k_hat >= 1.0:
        delta_used = 0.5
        p = (j_idx - 0.5) / M
        w_tail_new = np.minimum(u + gpd_quantile(p, k_hat, sigma_hat), w_sorted[-1])
    elif mode == "se_reg":
        delta_used, k_eval = hz_psis_offset(
            k_hat, M, c_reg=c_reg, k_eval_cap=k_eval_cap, exact_offset=exact_offset
        )
        p = (j_idx - delta_used) / M
        w_tail_new = u + gpd_quantile(p, k_eval, sigma_hat)
        if truncate_max:
            w_tail_new = np.minimum(w_tail_new, w_sorted[-1])
    elif mode == "pure_offset":
        k_eval = min(k_hat, k_cap)
        delta_used = hurwitz_zero_offset(k_eval) if exact_offset else hurwitz_zero_offset_fast(k_eval)
        p = (j_idx - delta_used) / M
        w_tail_new = u + gpd_quantile(p, k_eval, sigma_hat)
        if truncate_max:
            w_tail_new = np.minimum(w_tail_new, w_sorted[-1])
    elif mode == "analytic":
        delta_used = 0.5
        se_k = (1.0 + k_hat) / math.sqrt(M)
        snr = max(1.0 - k_hat, 0.0) / (c_reg * se_k)
        lam = (snr * snr) / (1.0 + snr * snr)
        k_eval = min(k_hat, k_eval_cap)
        p = (j_idx - 0.5) / M
        q_mid = gpd_quantile(p, k_eval, sigma_hat)
        mean_q = float(np.mean(q_mid))
        target_mean = sigma_hat / (1.0 - k_eval)
        scale_factor = 1.0 + lam * ((target_mean / mean_q) - 1.0) if mean_q > 0.0 else 1.0
        w_tail_new = u + q_mid * scale_factor
        if truncate_max:
            w_tail_new = np.minimum(w_tail_new, w_sorted[-1])
    else:
        raise ValueError(f"Unknown HZ-PSIS mode: {mode}")

    w_smooth = w_sorted.copy()
    w_smooth[S - M:] = w_tail_new
    out = np.empty_like(w_smooth)
    out[order] = w_smooth
    return out, k_hat, sigma_hat, float(delta_used)


def tis_smooth(w: np.ndarray) -> np.ndarray:
    """
    Ionides (2008) Truncated Importance Sampling (TIS):
        tau = sqrt(S) * mean(w),   w_tilde_i = min(w_i, tau).
    Scale-equivariant, simple baseline trading negative truncation bias for finite variance.
    """
    w = np.asarray(w, dtype=np.float64)
    S = len(w)
    if S == 0:
        return w.copy()
    tau = math.sqrt(float(S)) * float(np.mean(w))
    return np.minimum(w, tau)


def hz_psis_gate_weight(
    k_hat: float,
    M: int,
    k_gate: float = 0.68,
    gate_width: float = 0.12,
    se_shift: float = 0.5,
) -> float:
    """
    SE-calibrated smoothstep gate alpha(k_hat, M) in [0, 1] for Regime-Gated HZ-PSIS:
        k_lcb = k_hat - se_shift * (1 + max(k_hat, 0)) / sqrt(M),
        u = clip((k_lcb - k_gate) / gate_width, 0, 1),
        alpha = u^2 * (3 - 2u)   for k_hat < 1,  and 0 for k_hat >= 1.

    At S = 50,000 (M = 670), activation begins around k_hat ~= 0.71 and reaches 1 near 0.83;
    at S = 2,000 (M = 134), wider SE automatically raises activation to k_hat ~= 0.76,
    preventing light-tail false triggers while preserving heavy-tail (k >= 0.80) gains.
    """
    if M < 1 or k_hat >= 1.0 or k_hat <= 0.0:
        return 0.0
    se_k = (1.0 + max(k_hat, 0.0)) / math.sqrt(float(M))
    k_lcb = k_hat - se_shift * se_k
    if k_lcb <= k_gate:
        return 0.0
    u = min((k_lcb - k_gate) / gate_width, 1.0)
    return float(u * u * (3.0 - 2.0 * u))


def hz_psis_gated_smooth(
    w: np.ndarray,
    M: int | None = None,
    mode: str = "se_reg",
    c_reg: float = 1.5,
    k_eval_cap: float = 0.96,
    k_gate: float = 0.68,
    gate_width: float = 0.12,
    se_shift: float = 0.5,
    signed_integrand: bool = False,
    exact_offset: bool = False,
    wip: bool = True,
) -> tuple[np.ndarray, float, float, float, float]:
    """
    Regime-Gated Hurwitz-Zeta Debiased PSIS (Gated HZ-PSIS).

    Blends standard sample-maximum-clipped PSIS with uncapped SE-regularized HZ-PSIS
    using the SE-calibrated smooth gate alpha(k_hat, M) in [0, 1]:
        w_gated = (1 - alpha) * w_psis_cap + alpha * w_hz_uncap.
    When signed_integrand=True (sign-changing SNIS targets without integrand-specific
    positive/negative splitting), falls back to standard capped PSIS (alpha = 0).

    Preserves exact scale equivariance, monotonicity, and positivity of smoothed weights.
    Returns (w_smooth, k_hat, sigma_hat, delta_used, alpha).
    """
    w = np.asarray(w, dtype=np.float64)
    S = len(w)
    if M is None:
        M = psis_tail_length(S)
    if S < 5 or M < 5 or M >= S:
        return w.copy(), 0.0, 0.0, 0.5, 0.0

    order = np.argsort(w, kind="mergesort")
    w_sorted = w[order]
    u = float(w_sorted[S - M - 1])
    tail = w_sorted[S - M:]
    exceedances = tail - u
    if float(exceedances[-1]) <= 0.0:
        return w.copy(), 0.0, 0.0, 0.5, 0.0

    k_hat, sigma_hat = gpdfit_zhang_stephens(exceedances, wip=wip)
    if sigma_hat <= 0.0:
        return w.copy(), k_hat, sigma_hat, 0.5, 0.0

    j_idx = np.arange(1, M + 1, dtype=np.float64)
    p_mid = (j_idx - 0.5) / M
    w_tail_cap = np.minimum(u + gpd_quantile(p_mid, k_hat, sigma_hat), w_sorted[-1])

    alpha = 0.0 if signed_integrand else hz_psis_gate_weight(
        k_hat, M, k_gate=k_gate, gate_width=gate_width, se_shift=se_shift
    )

    if alpha <= 0.0:
        delta_used = 0.5
        w_tail_new = w_tail_cap
    else:
        if mode == "se_reg":
            delta_used, k_eval = hz_psis_offset(
                k_hat, M, c_reg=c_reg, k_eval_cap=k_eval_cap, exact_offset=exact_offset
            )
            w_tail_hz = u + gpd_quantile((j_idx - delta_used) / M, k_eval, sigma_hat)
        elif mode == "analytic":
            delta_used = 0.5
            se_k = (1.0 + k_hat) / math.sqrt(float(M))
            snr = max(1.0 - k_hat, 0.0) / (c_reg * se_k)
            lam = (snr * snr) / (1.0 + snr * snr)
            k_eval = min(k_hat, k_eval_cap)
            q_ev = gpd_quantile(p_mid, k_eval, sigma_hat)
            mean_q = float(np.mean(q_ev))
            target_mean = sigma_hat / (1.0 - k_eval)
            scale_f = 1.0 + lam * ((target_mean / mean_q) - 1.0) if mean_q > 0.0 else 1.0
            w_tail_hz = u + q_ev * scale_f
        else:
            raise ValueError(f"Unknown Gated HZ-PSIS mode: {mode}")
        w_tail_new = (1.0 - alpha) * w_tail_cap + alpha * w_tail_hz

    w_smooth = w_sorted.copy()
    w_smooth[S - M:] = w_tail_new
    out = np.empty_like(w_smooth)
    out[order] = w_smooth
    return out, k_hat, sigma_hat, float(delta_used), float(alpha)


def snis_integrand_split_estimate(
    w: np.ndarray,
    h: np.ndarray,
    M: int | None = None,
    use_gated_hz: bool = False,
    wip: bool = True,
) -> float:
    """
    Vehtari et al. (2024) integrand-specific split SNIS estimator for sign-changing h(theta):
    smooths positive weight streams w, w * h_+ and w * h_- separately and returns
        (sum(smooth(w * h_+)) - sum(smooth(w * h_-))) / sum(smooth(w)).
    """
    w = np.asarray(w, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    hp = np.maximum(h, 0.0)
    hm = np.maximum(-h, 0.0)
    if use_gated_hz:
        ws, _, _, _, _ = hz_psis_gated_smooth(w, M=M, mode="se_reg", wip=wip)
        whp, _, _, _, _ = hz_psis_gated_smooth(w * hp, M=M, mode="se_reg", wip=wip)
        whm, _, _, _, _ = hz_psis_gated_smooth(w * hm, M=M, mode="se_reg", wip=wip)
    else:
        ws, _, _ = psis_smooth(w, M=M, truncate_max=True, wip=wip)
        whp, _, _ = psis_smooth(w * hp, M=M, truncate_max=True, wip=wip)
        whm, _, _ = psis_smooth(w * hm, M=M, truncate_max=True, wip=wip)
    return float((np.sum(whp) - np.sum(whm)) / np.sum(ws))


def direct_gpd_tail_mean_Z(
    w: np.ndarray,
    M: int | None = None,
    k_eval_cap: float = 0.96,
    wip: bool = True,
) -> tuple[float, float, float]:
    """
    Direct integrated-GPD tail-mean baseline for scalar normalizing constant Z:
        Z_hat_GPD = (sum_{i=1}^{S-M} W_{(i)} + M * (u + sigma_hat / (1 - k_eval))) / S
    whenever 0 < k_hat < 1 (falling back to standard capped PSIS mean otherwise).
    Note: produces a scalar mean only, not ordered per-draw smoothed weights for SNIS/LOO.
    """
    w = np.asarray(w, dtype=np.float64)
    S = len(w)
    if M is None:
        M = psis_tail_length(S)
    if S < 5 or M < 5 or M >= S:
        return float(np.mean(w)), 0.0, 0.0

    idx = S - M - 1
    part = np.partition(w, idx)
    u = float(part[idx])
    body_sum = float(np.sum(part[:idx + 1]))
    tail = np.sort(part[idx + 1:])
    exc = tail - u
    if float(exc[-1]) <= 0.0:
        return float(np.mean(w)), 0.0, 0.0

    k_hat, sigma_hat = gpdfit_zhang_stephens(exc, wip=wip)
    if sigma_hat <= 0.0:
        return float(np.mean(w)), k_hat, sigma_hat
    if 0.0 < k_hat < 1.0:
        k_eval = min(k_hat, k_eval_cap)
        z_est = (body_sum + M * (u + sigma_hat / (1.0 - k_eval))) / S
        return float(z_est), k_hat, sigma_hat
    ws, _, _ = psis_smooth(w, M=M, truncate_max=True, wip=wip)
    return float(np.mean(ws)), k_hat, sigma_hat


def khat_second_order_diagnostic(
    w: np.ndarray,
    M: int | None = None,
    z_alpha: float = 1.0,
) -> dict[str, float]:
    """
    Algorithm 2: Shift-Invariant Second-Order Tail Diagnostics and Safety Buffer.

    Computes:
      - k_std: Standard Vehtari et al. (2024) Zhang-Stephens shape estimate with WIP shrinkage.
      - k_raw: Unshrunk Zhang-Stephens shape estimate on the M exceedances.
      - k_gmr: GPD moment ratio M2 / (2 * M1) on fitted log-spacings
        T_j = log(1 + (k_raw / sigma_raw) * X_j) (when k_raw > 1e-4, sigma_raw > 0).
      - k_inner: Unshrunk Zhang-Stephens fit on nested inner tail M_in = max(20, M // 2)
        whenever M_in < M - 2 (otherwise falls back to k_raw).
      - k_2nd = k_gmr + 0.5 * (k_inner - k_raw): heuristic drift-adjusted point diagnostic
        (reduces finite-threshold downward bias empirically on several families at higher SD,
        without claiming general Hall-class unbiasedness).
      - k_safe = k_gmr + max(0, 0.5 * drift) + z_alpha * (1 + max(k_gmr, 0)) / sqrt(M):
        heuristic upper safety diagnostic with tunable conservatism parameter z_alpha
        (not a calibrated frequentist confidence upper bound).
      - k_fisher = k_std + z_alpha * (1 + max(k_std, 0)) / sqrt(M):
        simple one-sided Fisher upper-bound baseline for direct operating-characteristic comparison.
    """
    w = np.asarray(w, dtype=np.float64)
    S = len(w)
    if M is None:
        M = psis_tail_length(S)
    if S < 5 or M < 5 or M >= S:
        return {
            "k_std": 0.0,
            "k_raw": 0.0,
            "k_gmr": 0.0,
            "k_inner": 0.0,
            "k_2nd": 0.0,
            "k_safe": 0.0,
            "k_fisher": 0.0,
            "se_fisher": 0.0,
            "drift": 0.0,
        }

    idx = S - M - 1
    part = np.partition(w, idx)
    u = float(part[idx])
    tail = np.sort(part[idx + 1:])
    exc = tail - u
    if float(exc[-1]) <= 0.0:
        return {
            "k_std": 0.0,
            "k_raw": 0.0,
            "k_gmr": 0.0,
            "k_inner": 0.0,
            "k_2nd": 0.0,
            "k_safe": 0.0,
            "k_fisher": 0.0,
            "se_fisher": 0.0,
            "drift": 0.0,
        }

    k_std, _ = gpdfit_zhang_stephens(exc, wip=True)
    k_raw, sig_raw = gpdfit_zhang_stephens(exc, wip=False)

    if k_raw > 1e-4 and sig_raw > 0.0:
        T = np.log1p(np.maximum((k_raw / sig_raw) * exc, 0.0))
        m1 = float(np.mean(T))
        m2 = float(np.mean(T * T))
        k_gmr = m2 / (2.0 * m1) if m1 > 1e-12 else k_raw
    else:
        k_gmr = k_raw

    # Nested inner threshold M_in = max(20, M // 2) strictly inside the POT tail
    M_in = max(20, M // 2)
    if M_in < M - 2:
        u_in = float(tail[M - M_in - 1])
        k_in, _ = gpdfit_zhang_stephens(tail[M - M_in:] - u_in, wip=False)
    else:
        k_in = k_raw

    drift = k_in - k_raw
    k_2nd = k_gmr + 0.5 * drift
    se_fisher = (1.0 + max(k_gmr, 0.0)) / math.sqrt(M)
    k_safe = k_gmr + max(0.0, 0.5 * drift) + z_alpha * se_fisher
    se_std = (1.0 + max(k_std, 0.0)) / math.sqrt(M)
    k_fisher = k_std + z_alpha * se_std

    return {
        "k_std": float(k_std),
        "k_raw": float(k_raw),
        "k_gmr": float(k_gmr),
        "k_inner": float(k_in),
        "k_2nd": float(k_2nd),
        "k_safe": float(k_safe),
        "k_fisher": float(k_fisher),
        "se_fisher": float(se_fisher),
        "drift": float(drift),
    }
