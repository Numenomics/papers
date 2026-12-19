"""Unequal prices: floor versus exact overlap (Theorems 3 and 4), and dependent draws (Theorem 5).

Three parts.
 1. Constants against the price ratio rho = c_p/c_q: worst-case squared scale K for equal
    counts, equal spending and the exact-overlap designs, and the implied probes per draw.
 2. Exact finite-budget tail probabilities (no Monte Carlo error) in the two-cell instances,
    with independent target draws or a stationary two-state chain, at B = 1000 and 4000.
 3. A Monte Carlo check of the score variance formula N(z)/D(z)^2 on Gaussian instances,
    where the score takes a continuum of values.

Writes results/cost_constants.csv, results/tail_probabilities.csv,
results/gaussian_check.csv and results/unequal_cost.json.
"""
import csv
import json
import os
import sys
from math import exp, log, sqrt

import numpy as np
from scipy import integrate
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge import (exact_design, floor_design, floor_K_for_share, kappa,  # noqa: E402
                    two_cell_probs)

Z95 = 1.96  # the tolerance multiplier h used in the tables


# ------------------------------------------------------------------ part 1
def cost_constants():
    rows = []
    for I in (0.2, 0.5, 0.8):
        for rho in np.geomspace(1 / 30, 30, 121):
            cp, cq = float(rho), 1.0
            KF = floor_design(I, cp, cq)["K"]
            ex = exact_design(I, cp, cq)
            half = exact_design(I, cp, cq, w=0.5)
            ratio_exact = (1 - ex["w"]) / cq / (ex["w"] / cp)
            base = dict(I=I, rho=float(rho), K_floor=KF)
            rows += [
                dict(base, design="Equal counts", K=KF, probes_per_draw=1.0),
                dict(base, design="Equal spending", K=floor_K_for_share(I, cp, cq, .5), probes_per_draw=cp / cq),
                dict(base, design="Exact overlap, optimal", K=ex["K"], probes_per_draw=ratio_exact),
                dict(base, design="Exact overlap, equal spending", K=half["K"], probes_per_draw=cp / cq),
            ]
    return rows


# ------------------------------------------------------------------ part 2
def binomial_pmf(n, a):
    return binom.pmf(np.arange(n + 1), n, a)


def chain_occupation(n, a, r):
    """Law of the number of visits to state 1 in n steps of a stationary two-state chain.

    Switching probabilities u = r a (0 -> 1) and l = r (1 - a) (1 -> 0); eigenvalue 1 - r.
    """
    if r == 1:
        return binomial_pmf(n, a)
    u, l = r * a, r * (1 - a)
    zero = np.zeros(n + 1)
    one = np.zeros(n + 1)
    zero[0], one[1] = 1 - a, a
    for _ in range(1, n):
        z2 = (1 - u) * zero + l * one
        o2 = np.zeros(n + 1)
        o2[1:] = u * zero[:-1] + (1 - l) * one[:-1]
        zero, one = z2, o2
    p = zero + one
    assert abs(p.sum() - 1) < 1e-10
    return p


def tail_probability(px, py, alpha, supplied, theta, t):
    """P(no finite root or |theta_hat - theta| > t) for the centred two-cell score root.

    theta_hat = log[(2 beta y + (alpha - beta) I) / (2 alpha x - (alpha - beta) I)] with x, y the
    hit frequencies of target draws and probes; supplied is the overlap used for centring.
    """
    beta = 1 - alpha
    nx, ny = len(px) - 1, len(py) - 1
    cdf = np.concatenate([[0.0], np.cumsum(py)])
    c = (alpha - beta) * supplied
    ok = 0.0
    for X, pX in enumerate(px):
        if pX < 1e-300:
            continue
        den = 2 * alpha * X / nx - c
        if den <= 0:
            continue
        # need num = 2 beta y + c in [den e^{theta-t}, den e^{theta+t}] and num > 0
        lo_num = max(den * exp(theta - t), 1e-300)
        hi_num = den * exp(theta + t)
        lo_y = (lo_num - c) / (2 * beta) * ny
        hi_y = (hi_num - c) / (2 * beta) * ny
        lo = max(0, int(np.ceil(lo_y - 1e-9)))
        hi = min(ny, int(np.floor(hi_y + 1e-9)))
        # exclude y where num <= 0
        while lo <= hi and 2 * beta * lo / ny + c <= 0:
            lo += 1
        if hi >= lo:
            ok += pX * (cdf[hi + 1] - cdf[lo])
    return 1.0 - ok


def tail_table():
    """Exact tails at I = 1/2 and effective prices d_p:d_q = 9:1, tolerance 1.96 sqrt(K/B).

    Independent draws use actual prices 9:1. The chain uses actual prices 1:1 and gap 0.2,
    so kappa = 9 and the effective prices are again 9:1. A design with budget share w on
    the target buys n_p = floor(w B / c_p) draws in both cases. Hard centres: z = -0.4 for
    the floor rows and z = z* for the exact rows.
    """
    I, dp, dq = 0.5, 9.0, 1.0
    rows = []
    for gamma in (1.0, 0.2):
        cp, cq = dp / kappa(gamma), 1.0
        fl = floor_design(I, dp, dq)
        ex = exact_design(I, dp, dq)
        half = exact_design(I, dp, dq, w=0.5)
        for B in (1000, 4000):
            for mode, cfg in (("floor", fl), ("exact", ex)):
                a, b = two_cell_probs(cfg["z"], I)
                theta = log(b / a)
                t = Z95 * sqrt(cfg["K"] / B)

                def run(name, w, alpha, supplied=I, tol=t):
                    n_p = int(B * w / cp + 1e-9)
                    n_q = int((B - cp * n_p) / cq + 1e-9)
                    assert n_p * cp + n_q * cq <= B + 1e-9
                    px = chain_occupation(n_p, a, gamma)
                    py = binomial_pmf(n_q, b)
                    rows.append(dict(sampling="independent" if gamma == 1 else "stationary chain",
                                     gamma=gamma, B=B, overlap_info=mode, z=cfg["z"], tolerance=tol,
                                     rule=name, n_p=n_p, n_q=n_q,
                                     tail=tail_probability(px, py, alpha, supplied, theta, tol)))

                run("Equal effective counts, BAR", fl["w"], 0.5)
                run("Equal spending, BAR", 0.5, 0.5)
                if mode == "exact":
                    run("Exact overlap, optimal split", ex["w"], ex["alpha"])
                    run("Exact overlap, equal spending", 0.5, half["alpha"])
                    run("Exact weights, wrong overlap 0.55", ex["w"], ex["alpha"], supplied=0.55)
                if gamma != 1 and mode == "floor":
                    iid_t = Z95 * sqrt(2 * (1 - I) * (cp + cq) / (I * B))
                    run("Equal spending, independent tolerance", 0.5, 0.5, tol=iid_t)
    return rows


# ------------------------------------------------------------------ part 3
def gaussian_instance(mu, sigma):
    """q = N(0,1), p = N(mu, sigma^2). Return J, z by quadrature."""
    def lp(x):
        return -0.5 * ((x - mu) / sigma) ** 2 - log(sigma) - 0.5 * log(2 * np.pi)

    def lq(x):
        return -0.5 * x * x - 0.5 * log(2 * np.pi)

    def jint(x):
        p, q = exp(lp(x)), exp(lq(x))
        return 2 * p * q / (p + q) if p + q > 0 else 0.0

    def zint(x):
        p, q = exp(lp(x)), exp(lq(x))
        if p + q == 0:
            return 0.0
        v = (p - q) / (p + q)
        return (p + q) / 2 * v * (1 - v * v)

    lim = 12 * max(1, sigma) + abs(mu)
    J = integrate.quad(jint, -lim, lim, limit=400, epsabs=1e-13)[0]
    zn = integrate.quad(zint, -lim, lim, limit=400, epsabs=1e-13)[0]
    return J, zn / J


def simulate_root(lp_minus_lq_p, lp_minus_lq_q, alpha, I_supplied, theta):
    """Vectorised bisection for the root of the centred score in c (log evidence)."""
    V = 1 - I_supplied
    beta = 1 - alpha
    lo = np.full(lp_minus_lq_p.shape[0], theta - 12.0)
    hi = np.full(lp_minus_lq_p.shape[0], theta + 12.0)
    lf_p = lp_minus_lq_p + theta  # log f - log q at target draws
    lf_q = lp_minus_lq_q + theta  # log f - log q at probe points
    for _ in range(60):
        mid = (lo + hi) / 2
        S = alpha * (np.tanh((lf_p - mid[:, None]) / 2).mean(1) - V) + \
            beta * (np.tanh((lf_q - mid[:, None]) / 2).mean(1) + V)
        lo = np.where(S > 0, mid, lo)
        hi = np.where(S > 0, hi, mid)
    return (lo + hi) / 2


def gaussian_check(reps=4000, B=4000, seed=20261218):
    rng = np.random.default_rng(seed)
    cp, cq = 9.0, 1.0
    theta = 0.7  # log evidence; irrelevant to the variance by scale invariance
    rows = []
    for mu, sigma in ((0.0, 0.35), (1.0, 1.0), (0.0, 3.0), (1.5, 0.6)):
        J, z = gaussian_instance(mu, sigma)
        fl = floor_design(J, cp, cq)
        ex = exact_design(J, cp, cq)
        designs = (("Equal counts, BAR", fl["w"], 0.5),
                   ("Equal spending, BAR", 0.5, 0.5),
                   ("Exact overlap, optimal split", ex["w"], ex["alpha"]))
        for name, w, alpha in designs:
            n_p = int(B * w / cp)
            n_q = int((B - cp * n_p) / cq)
            xp = rng.normal(mu, sigma, size=(reps, n_p))
            xq = rng.normal(0.0, 1.0, size=(reps, n_q))

            def ldiff(x):
                return (-0.5 * ((x - mu) / sigma) ** 2 - log(sigma)) + 0.5 * x * x
            est = simulate_root(ldiff(xp), ldiff(xq), alpha, J, theta)
            err = est - theta
            beta = 1 - alpha
            D = J / 2 * (alpha * (1 + z) + beta * (1 - z))
            pred = B * (alpha ** 2 * J * (1 - J - z) / n_p + beta ** 2 * J * (1 - J + z) / n_q) / D ** 2
            rows.append(dict(mu=mu, sigma=sigma, J=J, z=z, rule=name, n_p=n_p, n_q=n_q,
                             budget_times_mse=float(B * np.mean(err ** 2)),
                             budget_times_mse_se=float(B * np.std(err ** 2) / sqrt(reps)),
                             predicted=pred,
                             worst_case_K=(floor_K_for_share(J, cp, cq, w) if alpha == 0.5 else ex["K"]),
                             mean_error=float(np.mean(err))))
            print(rows[-1], file=sys.stderr)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    os.makedirs("results", exist_ok=True)
    const = cost_constants()
    write_csv("results/cost_constants.csv", const)
    tails = tail_table()
    write_csv("results/tail_probabilities.csv", tails)
    for r in tails:
        print(r["sampling"], r["B"], r["overlap_info"], r["rule"], r["n_p"], r["n_q"], round(r["tail"], 5), file=sys.stderr)
    gauss = gaussian_check()
    write_csv("results/gaussian_check.csv", gauss)
    with open("results/unequal_cost.json", "w") as fh:
        json.dump(dict(tails=tails, gaussian=gauss), fh, indent=2)


if __name__ == "__main__":
    main()
