"""Finite-budget check of the coordinate-to-coin reduction (Lemma 2 in the manuscript).

Two instances with the same overlap I = 1/2 and opposite log evidence +-log(5/3):
(a, b) = (2/3, 2/5) and its swap. The reference q is uniform on [0, 1). The kernel f is 1 on
m1 = bL of the L first-half cells (length 1/L) and L on m2 = L(Z - b) of the L^2 second-half
cells (length 1/L^2); cells are uniformly permuted within each half. Every occupied cell
carries target mass 1/(LZ), so a target draw lands in a uniformly chosen occupied cell.

We compute, in exact rational arithmetic, the smallest Bayes probability of a wrong sign
over ALL adaptive strategies with n = 12 equal-price calls that see exact coordinates and
may probe anywhere (backward induction), and compare it with the coin experiment in which
a probe is a Bernoulli(b) bit and a target draw a Bernoulli(a) bit.

Writes results/coin_vs_coordinate.csv and results/coin_vs_coordinate.json.
"""
import csv
import json
import os
import sys
from fractions import Fraction as Fr
from functools import lru_cache
from math import comb

N_CALLS = 12
HYP = ((Fr(2, 3), Fr(2, 5)), (Fr(2, 5), Fr(2, 3)))  # (a, b); sign of log(b/a) differs


def coin_risks(n):
    """Adaptive and fixed-design Bayes risks in the coin experiment."""
    def terminal(i, u, j, v):
        return min(a ** u * (1 - a) ** (i - u) * b ** v * (1 - b) ** (j - v) for a, b in HYP) / 2

    @lru_cache(maxsize=None)
    def risk(i, u, j, v):
        if i + j == n:
            return terminal(i, u, j, v)
        return min(risk(i + 1, u + 1, j, v) + risk(i + 1, u, j, v),
                   risk(i, u, j + 1, v + 1) + risk(i, u, j + 1, v))

    fixed = [sum(comb(i, u) * comb(n - i, v) * terminal(i, u, n - i, v)
                 for u in range(i + 1) for v in range(n - i + 1)) for i in range(n + 1)]
    best = min(fixed)
    return dict(adaptive=risk(0, 0, 0, 0), balanced=fixed[n // 2], best_fixed=best,
                best_fixed_target_counts=[i for i, r in enumerate(fixed) if r == best])


def coordinate_risk(n, L):
    """Exact Bayes risk over all adaptive coordinate-aware strategies (n < L, 15 | L)."""
    if L % 15 or n >= L:
        raise ValueError("L must be a multiple of 15 and exceed the horizon")
    hyps = []
    for a, b in HYP:
        m1 = b * L
        m2 = L * (b / a - b)
        assert m1.denominator == 1 and m2.denominator == 1
        hyps.append((int(m1), int(m2)))

    def falling(x, k):
        out = 1
        for t in range(k):
            out *= x - t
        return out

    def weight(m1, m2, k, u, v, r, s):
        # hypothesis-dependent part of the transcript probability
        return Fr(falling(m1, u) * falling(L - m1, v) * falling(m2, r) * falling(L * L - m2, s),
                  (m1 + m2) ** k)

    @lru_cache(maxsize=None)
    def risk(left, k, u, v, r, s):
        ws = [weight(m1, m2, k, u, v, r, s) for m1, m2 in hyps]
        if min(ws) == 0:
            return Fr(0)  # this transcript is impossible under one hypothesis: no error
        if left == 0:
            return min(ws) / 2
        nl = left - 1
        # probe a fresh first-half cell: occupied or empty
        first = (risk(nl, k, u + 1, v, r, s) + risk(nl, k, u, v + 1, r, s)) / (L - u - v)
        # probe a fresh second-half cell
        second = (risk(nl, k, u, v, r + 1, s) + risk(nl, k, u, v, r, s + 1)) / (L * L - r - s)
        # target draw: fresh first-half cell, fresh second-half cell, or a known occupied cell
        target = risk(nl, k + 1, u + 1, v, r, s) + risk(nl, k + 1, u, v, r + 1, s)
        if u + r:
            target += (u + r) * risk(nl, k + 1, u, v, r, s)
        # probing a known cell or a second-half point after a known cell wastes a call
        return min(first, second, target)

    val = risk(n, 0, 0, 0, 0, 0)
    states = risk.cache_info().currsize
    risk.cache_clear()
    return val, states


def main():
    coins = coin_risks(N_CALLS)
    rows = []
    for L in (15, 30, 60, 150, 300, 1500, 15000, 150000, 1500000):
        val, states = coordinate_risk(N_CALLS, L)
        diff = coins["adaptive"] - val
        rows.append(dict(L=L, coordinate_risk=float(val), coin_adaptive_risk=float(coins["adaptive"]),
                         advantage=float(diff), L_times_advantage=float(L * diff), states=states))
        print(rows[-1], file=sys.stderr)
    # The coordinate experiment contains the coin experiment in the limit; it can only help.
    assert all(r["advantage"] >= -1e-15 for r in rows)
    assert rows[-1]["advantage"] < 3e-6
    os.makedirs("results", exist_ok=True)
    with open("results/coin_vs_coordinate.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summary = dict(horizon=N_CALLS,
                   coin_adaptive=float(coins["adaptive"]), coin_balanced=float(coins["balanced"]),
                   coin_best_fixed=float(coins["best_fixed"]),
                   coin_best_fixed_target_counts=coins["best_fixed_target_counts"],
                   coordinate=rows)
    with open("results/coin_vs_coordinate.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "coordinate"}, indent=2))


if __name__ == "__main__":
    main()
