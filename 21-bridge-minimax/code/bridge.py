"""Shared formulas for Paper 21 (bridge sampling under adaptive allocation).

Notation follows the manuscript. q is the known normalized reference, f = Z p the
unnormalized target, J the overlap int 2pq/(p+q), V = 1 - I with I the supplied
overlap (floor or exact value), and z the asymmetry E_m[v(1-v^2)]/J of the bounded
score v = (p-q)/(p+q) under the mixture m = (p+q)/2.

d_p and d_q are effective prices. For independent target draws d_p = c_p. For a
stationary reversible chain with absolute spectral gap gamma, d_p = c_p (2-gamma)/gamma.
"""
from math import exp, log

from scipy.optimize import brentq


def kappa(gamma):
    """Worst-case integrated autocorrelation factor for absolute spectral gap gamma."""
    return (2.0 - gamma) / gamma


def info_rates(z, I, dp, dq):
    """Fisher information per unit price of a target draw (P) and of a probe (Q).

    Both refer to the exact-overlap path a = I(1+e^-t)/2, b = I(1+e^t)/2 at the
    centre where the target hit probability is a = I/(1-z) and the probe hit
    probability is b = I/(1+z).
    """
    V = 1.0 - I
    P = I * (1 + z) ** 2 / (4 * dp * (V - z))
    Q = I * (1 - z) ** 2 / (4 * dq * (V + z))
    return P, Q


def info_slopes(z, I, dp, dq):
    """Derivatives of P and Q in z."""
    V = 1.0 - I
    P, Q = info_rates(z, I, dp, dq)
    return P * (2 / (1 + z) + 1 / (V - z)), -Q * (2 / (1 - z) + 1 / (V + z))


def floor_design(I, dp, dq):
    """Equal effective counts with balanced weights (the overlap-floor design)."""
    s = dp + dq
    V = 1.0 - I
    return dict(z=V * (dq - dp) / s, w=dp / s, alpha=0.5, K=2 * V * s / I)


def exact_design(I, dp, dq, w=None):
    """Minimax design when the exact overlap is supplied.

    Without w: the intersection z* of P and Q, the spending share w on the target
    that makes w P + (1-w) Q stationary at z*, and K_E = 1/P(z*).
    With a prescribed spending share w: the minimiser z_w of w P + (1-w) Q.
    alpha is the weight on the target score.
    """
    V = 1.0 - I
    lo, hi = -V * (1 - 1e-13), V * (1 - 1e-13)
    if w is None:
        z = brentq(lambda x: info_rates(x, I, dp, dq)[0] - info_rates(x, I, dp, dq)[1],
                   lo, hi, xtol=1e-15, rtol=1e-15, maxiter=500)
        Pp, Qp = info_slopes(z, I, dp, dq)
        w = -Qp / (Pp - Qp)
    else:
        z = brentq(lambda x: w * info_slopes(x, I, dp, dq)[0] + (1 - w) * info_slopes(x, I, dp, dq)[1],
                   lo, hi, xtol=1e-15, rtol=1e-15, maxiter=500)
    P, Q = info_rates(z, I, dp, dq)
    at = w * (1 + z) / (dp * (V - z))
    aq = (1 - w) * (1 - z) / (dq * (V + z))
    return dict(z=z, w=w, alpha=at / (at + aq), K=1 / (w * P + (1 - w) * Q))


def score_efficiency(z, I, dp, dq, w, alpha):
    """D(z)^2 / N(z): inverse of budget times asymptotic variance of the score root.

    Uses the exact moments of the bounded score at overlap J = I and asymmetry z.
    """
    V = 1.0 - I
    beta = 1 - alpha
    D = I / 2 * (alpha * (1 + z) + beta * (1 - z))
    N = I * (alpha ** 2 * dp * (V - z) / w + beta ** 2 * dq * (V + z) / (1 - w))
    return D * D / N


def floor_K_for_share(I, cp, cq, w):
    """Worst case over the floor class of balanced-weight BAR with target share w."""
    return 2 * (1 - I) * max(cp / w, cq / (1 - w)) / I


def kl_bern(p, q):
    out = 0.0
    if p > 0:
        out += p * log(p / q)
    if p < 1:
        out += (1 - p) * log((1 - p) / (1 - q))
    return out


def bar_hat_two_cell(x, y, alpha, I):
    """Root of the centred score in the two-cell instances.

    x and y are hit frequencies of target draws and probes. Returns None if the
    score has no finite root. With alpha = 1/2 this is log(y/x), i.e. balanced BAR.
    """
    num = 2 * (1 - alpha) * y + (2 * alpha - 1) * I
    den = 2 * alpha * x - (2 * alpha - 1) * I
    if num <= 0 or den <= 0:
        return None
    return log(num / den)


def two_cell_probs(z, I):
    """Target and probe hit probabilities with overlap I and asymmetry z."""
    return I / (1 - z), I / (1 + z)


def exact_path(theta, I):
    """Hit probabilities on the exact-overlap path; log(b/a) = theta and 2ab/(a+b) = I."""
    return I * (1 + exp(-theta)) / 2, I * (1 + exp(theta)) / 2


def v_score(c, f, q):
    """Bounded Bennett score at trial log evidence c."""
    return (f - exp(c) * q) / (f + exp(c) * q)

