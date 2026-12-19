"""Proportional log weights and an exact draw from the one-protected-index law.

The caller supplies an unbiased randbelow(n) -> 0,...,n-1 as its only source
of randomness. Converting binary floats to Fraction preserves those particular
inputs, not the underlying real log likelihoods that produced them.
"""
from fractions import Fraction


def eligible(log_weights, outputs):
    """Membership by a fourth power comparison, including boundary ties."""
    scores = tuple(map(Fraction, log_weights))
    if type(outputs) is not int or outputs < 1 or outputs >= len(scores):
        raise ValueError("the number of outputs must lie strictly inside the pool size")
    extra = len(scores) - outputs
    top = max(scores)
    return tuple(i for i, x in enumerate(scores) if outputs * (top - x)**4 <= extra)


def select(log_weights, outputs, randbelow):
    """Ordered indices, uniformly shuffled, with one uniformly protected index."""
    n = len(log_weights)
    pool = eligible(log_weights, outputs)
    active = list(range(n))
    fixed = pool[randbelow(len(pool))]
    # Sample m-1 other indices by the first m-1 steps of a shuffle.
    active[0], active[fixed] = active[fixed], active[0]
    for i in range(1, outputs):
        j = i + randbelow(n - i)
        active[i], active[j] = active[j], active[i]
    # The m-1 entries are already in uniform order. Randomize the protected slot.
    slot = randbelow(outputs)
    active[0], active[slot] = active[slot], active[0]
    return tuple(active[:outputs])
