"""One-spare deletion using exact arithmetic on the supplied log weights.

Integer categorical sampling handles ties and clipping without evaluating an
exponential. The input log weights still need their own accuracy guarantee.
No function below estimates entropy from a realized pool.
"""
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
from random import SystemRandom


def _integer_logs(log_weights):
    """Common denominator of the supplied finite binary or rational logs."""
    vals = [Fraction(x) for x in log_weights]
    n = len(vals)
    if n < 2:
        raise ValueError("one spare requires at least two candidates")
    scale = lcm(*(x.denominator for x in vals))
    raw = [x.numerator * (scale // x.denominator) for x in vals]
    return raw, scale


def _primitive(clipped):
    common = reduce(gcd, clipped)
    if common <= 0:
        raise ArithmeticError("empty deletion law")
    return [v // common for v in clipped]


def masses(log_weights):
    """Proportional clipping in linear arithmetic work, equation (3)."""
    raw, scale = _integer_logs(log_weights)
    center = scale + sum(raw)
    return _primitive([max(0, center - len(raw)*x) for x in raw])


def projected_masses(log_weights):
    """Project negative log weights onto the simplex using integer comparisons.

    If the active prefix has j elements, its threshold is
    (scale + sum(active)) / (scale*j) in log units. The output preserves
    input order. Rational bit lengths depend on the input representation.
    """
    raw, scale = _integer_logs(log_weights)
    ordered = sorted(raw)
    total = scale
    for j, value in enumerate(ordered, 1):
        total += value
        if j == len(raw) or total <= j*ordered[j]:
            return _primitive([max(0, total - j*x) for x in raw])
    raise ArithmeticError("no active prefix")


def omit_index(integer_masses, ticket):
    """Map an integer ticket uniformly drawn from range(sum(masses))."""
    if not isinstance(ticket, int) or ticket < 0:
        raise ValueError("nonnegative integer ticket required")
    for j, v in enumerate(integer_masses):
        if ticket < v:
            return j
        ticket -= v
    raise ValueError("ticket exceeds total mass")


def batch(log_weights, *, spares=1, rng=None):
    """Return shuffled, distinct indices from a fresh iid pool.

    For multiple spares use independent one-spare groups. This attains the
    sharp small-error result when spares/output_size tends to zero. For
    spares>output_size, unused inputs are ignored. Priority sampling has a
    stronger theorem for large spare fractions. This routine intentionally
    uses just the one-spare kernel to avoid rounding uniform scores.
    """
    return _batch(log_weights, spares, rng, masses)


def projected_batch(log_weights, *, spares=1, rng=None):
    """Use the simplex rule, independently per group, then shuffle.

    For the oracle comparison use 1 <= spares <= number of outputs. If the
    number of spares is larger, only one spare per output is used.
    """
    return _batch(log_weights, spares, rng, projected_masses)


def _batch(log_weights, spares, rng, deletion_masses):
    rng = SystemRandom() if rng is None else rng
    n = len(log_weights)
    if not isinstance(spares, int) or not 1 <= spares < n:
        raise ValueError("need a positive number of outputs and spares")
    m = n-spares
    groups = min(m, spares)
    size, extra = divmod(m, groups)
    result = []
    left = 0
    for g in range(groups):
        right = left + size + (g < extra) + 1
        counts = deletion_masses(log_weights[left:right])
        chosen = left + omit_index(counts, rng.randrange(sum(counts)))
        result.extend(i for i in range(left, right) if i != chosen)
        left = right
    rng.shuffle(result)
    return result
