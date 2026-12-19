"""Finite-n lower bounds and balanced Bennett risk on the hard local family (Theorem 1).

Equal prices, n target draws plus n probes (B = 2n). Radius r_n = h sqrt(2V/(nI)).
The local family is the exact-overlap path a = I(1+e^-t)/2, b = I(1+e^t)/2 on an M-point grid
centred at t = 0 with spacing 2(h+eta) r_n / h, so the tolerance intervals are disjoint.

For each n we compute
  * the exact Bayes risk of M-ary classification under a uniform prior, minimised over
    ALL adaptive allocations of the 2n calls (backward induction; M = 2, n <= 256);
  * the same Bayes risk for the fixed balanced design (n of each; up to n = 10^5);
  * the largest tail probability P(|log(y/x) - t_j| > r_n) of balanced Bennett over the grid.
By Lemma 2 the first two are lower bounds on the minimax risk for estimators that see
coordinates (up to an error that vanishes as the cell count L grows at fixed n).
The local minimax limit is 2 Phi(-h); the M-point Bayes risk tends to 2 (M-1)/M Phi(-h-eta).
A grid is used only when every grid point keeps both hit probabilities inside (0, 1); at
small n the M-point grid is too wide for the exact-overlap path, so the curves start at n = 128.

Writes results/minimax_curve.csv and results/minimax_curve.json.
"""
import csv
import json
import os
import sys
from math import exp, log, sqrt

import numpy as np
from scipy.stats import binom, norm

H, ETA = 1.0, 1e-3
M_VALUES = (2, 32)
I_VALUES = (0.5, 0.2)
N_ADAPTIVE = (2, 4, 8, 16, 32, 64, 128, 256)
N_ALL = tuple(2 ** k for k in range(1, 17))


def valid(n, I, M):
    """All grid points keep the hit probabilities inside (0, 1)."""
    _, a, b, _ = grid(n, I, M)
    return bool(np.all((a > 0) & (a < 1) & (b > 0) & (b < 1)))


def grid(n, I, M):
    V = 1 - I
    r = H * sqrt(2 * V / (n * I))
    step = 2 * (H + ETA) / H * r
    t = (np.arange(M) - (M - 1) / 2) * step
    a = I * (1 + np.exp(-t)) / 2
    b = I * (1 + np.exp(t)) / 2
    return t, a, b, r


def adaptive_bayes(n, I, M):
    """Minimal M-ary Bayes error over all adaptive allocations of 2n unit-price calls."""
    _, a, b, _ = grid(n, I, M)
    T = 2 * n
    la, l1a, lb, l1b = (np.log(x)[:, None, None] for x in (a, 1 - a, b, 1 - b))
    layer = []
    for i in range(T + 1):
        j = T - i
        u = np.arange(i + 1)[None, :, None]
        v = np.arange(j + 1)[None, None, :]
        loglik = u * la + (i - u) * l1a + v * lb + (j - v) * l1b  # shape (M, i+1, j+1)
        lik = np.exp(loglik)
        layer.append((lik.sum(0) - lik.max(0)) / M)
    for t in range(T - 1, -1, -1):
        new = []
        for i in range(t + 1):
            nxt_target = layer[i + 1]  # (i+2, t-i+1)
            nxt_probe = layer[i]       # (i+1, t-i+2)
            r_target = nxt_target[1:, :] + nxt_target[:-1, :]
            r_probe = nxt_probe[:, 1:] + nxt_probe[:, :-1]
            new.append(np.minimum(r_target, r_probe))
        layer = new
    return float(layer[0][0, 0])


def _ranges(n, probs, width=12.0):
    lo = max(0, int(n * probs.min() - width * sqrt(n * .25) - 2))
    hi = min(n, int(n * probs.max() + width * sqrt(n * .25) + 2))
    return np.arange(lo, hi + 1)


def fixed_bayes(n, I, M):
    """M-ary Bayes error of the fixed balanced design (n draws, n probes)."""
    _, a, b, _ = grid(n, I, M)
    us, vs = _ranges(n, a), _ranges(n, b)
    lu = binom.logpmf(us[None, :], n, a[:, None])  # (M, U)
    lv = binom.logpmf(vs[None, :], n, b[:, None])  # (M, W)
    correct = 0.0
    for k in range(len(us)):
        correct += np.exp(lu[:, k][:, None] + lv).max(0).sum()
    return 1.0 - correct / M


def bar_worst(n, I, M):
    """Largest tail probability of balanced Bennett, log(y/x), over the grid points."""
    t, a, b, r = grid(n, I, M)
    worst = 0.0
    u = np.arange(1, n + 1)
    for tj, aj, bj in zip(t, a, b):
        lo = np.ceil(u * np.exp(tj - r) - 1e-9)
        hi = np.floor(u * np.exp(tj + r) + 1e-9)
        lo = np.maximum(lo, 1)
        hi = np.minimum(hi, n)
        inside = np.where(hi >= lo, binom.cdf(hi, n, bj) - binom.cdf(lo - 1, n, bj), 0.0)
        ok = np.sum(binom.pmf(u, n, aj) * inside)
        worst = max(worst, 1.0 - ok)
    return worst


def main():
    rows = []
    for I in I_VALUES:
        for M in M_VALUES:
            for n in N_ALL:
                if not valid(n, I, M):
                    continue
                rows.append(dict(I=I, M=M, n=n, series="fixed_balanced_bayes", value=fixed_bayes(n, I, M)))
                if M == 2:
                    rows.append(dict(I=I, M=M, n=n, series="bennett_worst_grid", value=bar_worst(n, I, M)))
                if M == 2 and n in N_ADAPTIVE:
                    rows.append(dict(I=I, M=M, n=n, series="adaptive_bayes", value=adaptive_bayes(n, I, M)))
                print(rows[-1], file=sys.stderr)
    # adaptive allocation can only lower the Bayes risk; all values are probabilities
    for r in rows:
        assert 0 <= r["value"] <= 1 and np.isfinite(r["value"])
        if r["series"] == "adaptive_bayes":
            fx = next(q["value"] for q in rows if q["I"] == r["I"] and q["M"] == r["M"]
                      and q["n"] == r["n"] and q["series"] == "fixed_balanced_bayes")
            assert r["value"] <= fx + 1e-12
    os.makedirs("results", exist_ok=True)
    with open("results/minimax_curve.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["I", "M", "n", "series", "value"])
        wr.writeheader()
        wr.writerows(rows)
    limits = dict(h=H, eta=ETA, two_phi=2 * norm.cdf(-H),
                  grid_limits={str(M): 2 * (M - 1) / M * norm.cdf(-H - ETA) for M in M_VALUES})
    with open("results/minimax_curve.json", "w") as fh:
        json.dump(dict(limits=limits, rows=rows), fh, indent=2)
    print(json.dumps(limits, indent=2))


if __name__ == "__main__":
    main()
