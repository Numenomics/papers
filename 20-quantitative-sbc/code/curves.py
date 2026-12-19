"""Data for Figures 1 and 2 of the manuscript. Deterministic; no simulation.

Writes
  results/fig_table_points.csv  exact (D, g) for the two hidden tables of Theorem 2
  results/fig_rate_curves.csv   bounds and exact excess of U on the hard family of Theorem 3

Run:  python3 -B -W error code/curves.py
Needs NumPy and SciPy (binomial probabilities). The exact rational checks of the
same quantities are in check_exact.py; this script only tabulates them.
"""
import csv
from fractions import Fraction as F
from math import exp, factorial
from pathlib import Path

import numpy as np
from scipy.stats import binom

OUT = Path(__file__).resolve().parent.parent / "results"


# ------------------------------------------------------------------ hidden tables

def table(d, H, s):
    """Exact mean posterior TV D and mean expected two-item score g for one table.

    s = 1 is the bijection table A; s > 1 the balanced s-to-1 table B.
    Q equals the prior: mass c = 1 - d on the common label and d/H on each special label.
    """
    c = 1 - d
    rows = [(H // s, s), (H - H // s, 0)] if s > 1 else [(H, 1)]
    D = g = F(0)
    for count, k in rows:
        z = c + k * d
        pred = z / H                          # predictive mass of one such row
        # Values of W = dP/dQ and their Q masses on this row.
        vals = [(F(1) / z, c), (H / z, k * d / H), (F(0), (H - k) * d / H)]
        vals = [(w, q) for w, q in vals if q > 0]
        tv = sum(q * max(F(0), 1 - w) for w, q in vals)
        gini = sum(q1 * q2 * abs(w1 - w2) for i, (w1, q1) in enumerate(vals)
                   for (w2, q2) in vals[i + 1:])
        D += count * pred * tv
        g += count * pred * gini
    return D, g


def table_points():
    rows = []
    for d in (F(1, 5), F(7, 20), F(1, 2), F(13, 20), F(4, 5)):
        for s in (4, 16, 64):
            H = s ** 3
            DA, gA = table(d, H, 1)
            DB, gB = table(d, H, s)
            assert DA == d * (1 - F(1, H))
            assert DB == d * ((1 - d) * (1 - F(1, s)) + 1 - (1 - d + s * d) / H)
            assert DA <= gA <= 2 * DA - DA * DA and DB <= gB <= 2 * DB - DB * DB
            for name, D, g in (("A (bijection)", DA, gA), ("B (s-to-one)", DB, gB)):
                rows.append(dict(d=float(d), s=s, H=H, table=name, D=float(D), g=float(g)))
    with open(OUT / "fig_table_points.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["d"] == 0.5:
            print("table", r)


# ------------------------------------------------------------------ moment rates

def hard_instance(S, H, y):
    """Three-point weight law of the lower-bound family (M -> infinity), at bits p = y/(S-1+y)."""
    d = H / (S + H)
    p = y / (S - 1 + y)
    Z = (1 - d) * (1 + H * p)
    w = np.array([0.0, 1 / Z, (1 + H) / Z])
    q = np.array([d, (1 - d) * (1 - p), (1 - d) * p])
    return d, Z, w, q


def expected_U(S, w, q):
    """E(W_0 - mean of S iid copies)_+ for a three-point law, summing over counts."""
    total = 0.0
    k2 = np.arange(S + 1)
    p2 = binom.pmf(k2, S, q[2])
    keep = p2 > 1e-17
    q1 = q[1] / (1 - q[2]) if q[2] < 1 else 0.0
    for j, pj in zip(k2[keep], p2[keep]):
        k1 = np.arange(S - j + 1)
        p1 = binom.pmf(k1, S - j, q1)
        mean = (k1 * w[1] + j * w[2]) / S
        for v, qv in zip(w, q):
            total += qv * pj * float(np.sum(p1 * np.maximum(v - mean, 0.0)))
    return total


def certificate_bound(S, H):
    """Finite-S value of the positive-monomial certificate (Theorem 3, proof)."""
    y = [F(0), F(3, 5), F(1), F(7, 5), F(2)]
    w = [884, -3875, 5082, -2375, 284]
    value, price = [], []
    for t in y:
        d, Z, _, q = hard_instance(S, H, float(t))
        p = float(t) / (S - 1 + float(t))
        ztv = max(d * Z, (1 - d) * p * (1 + H - Z))
        mult = (1 + float(t) / (S - 1)) ** (S + 1)
        value.append(mult * ztv)
        price.append(mult * Z)
    return -sum(a * v for a, v in zip(w, value)) / sum(a * pz for a, pz in zip(w, price) if a > 0)


def moment(S, H, y, r):
    d, Z, w, q = hard_instance(S, H, y)
    return float(np.sum(q * w ** r))


def rate_curves():
    C, c = 2.0, 0.5
    rows = []
    for r in (1.5, 2.0):
        beta = (r - 1) / r
        for e in range(3, 13):
            S = 2 ** e
            H = c * S ** (1 / r)
            grid = np.linspace(0.0, 2.5, 51)
            for y in grid:
                assert moment(S, H, y, r) <= C, (S, r, y)
            excess = max(expected_U(S, *hard_instance(S, H, y)[2:]) -
                         (lambda d, Z, w, q: float(np.sum(q * np.maximum(1 - w, 0))))(*hard_instance(S, H, y))
                         for y in grid)
            lower = certificate_bound(S, H)
            upper = (4 * C) ** (1 / r) / 2 * S ** (-beta)
            assert 0 < lower <= excess <= upper, (r, S, lower, excess, upper)
            for series, value in (("Upper bound for U (von Bahr-Esseen)", upper),
                                  ("Excess of U on the hard family", excess),
                                  ("Lower bound for any nonnegative score", lower)):
                rows.append(dict(r=r, S=S, series=series, value=value))
            print(f"r={r} S={S:5d}  lower {lower:.5f}  U-excess {excess:.5f}  upper {upper:.5f}"
                  f"  slope ref S^-beta={S ** (-beta):.5f}")
    with open(OUT / "fig_rate_curves.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O so that assertions are active")
    OUT.mkdir(exist_ok=True)
    table_points()
    rate_curves()
