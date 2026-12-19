"""Numerical companion to Theorems 1-4 and 8 and Propositions 1 and 3 of paper 19.

The script does three things.

1. It evaluates the extremal curve T_m(c) of Theorem 1, its Poisson limit V(c)
   and the first-order correction, and writes the data behind Figures 1 and 2.
2. It runs consistency checks in floating point: the m = 1 case against the
   parametrization of Fedotov, Harremoes and Topsoe (2003), the binary optimum
   against a direct search over binary pairs, strict monotonicity in m, the
   O(1/m) expansion, and the expansion of B_{m,k}(c) in the spare fraction.
3. It runs a falsification search over random pairs on three and four letters.
   A pair with TV above T_m(c) at its own budget would refute Theorem 1.

None of these checks is a proof. The exact certificates live in code/checks/.
Direction convention: Q is the proposal, P the target, and the budget is
m * KL(Q || P) <= c.

Usage (from the paper directory):
    uv run -q --with numpy --with scipy python code/python/curves.py
"""
from __future__ import annotations

import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
LOG: list[str] = []


def say(line: str) -> None:
    print(line)
    LOG.append(line)


def need(ok: bool, message: str) -> None:
    if not ok:
        say("FAIL " + message)
        sys.exit(1)
    say("PASS " + message)


# ---------------------------------------------------------------- Theorem 1

def M_of(y: float) -> float:
    return y / -math.expm1(-y)


def candidate(y: float, m: float) -> dict:
    """Binary candidate of Theorem 1 at log odds y. m = math.inf gives the limit."""
    M = M_of(y)
    D = math.log(M)
    if math.isinf(m):
        A = D * math.exp(-y) / -math.expm1(-y)
        B = D / -math.expm1(-y)
        return dict(y=y, M=M, D=D, a=A, b=B, cost=D - A * y,
                    tv=math.exp(-A) - math.exp(-B), p=math.exp(-A), q=math.exp(-B))
    # a = (e^{D/m} - 1)/(e^y - 1), written to avoid overflow at large y.
    a = math.expm1(D / m) * math.exp(-y) / -math.expm1(-y)
    b = math.expm1(D / m) * math.exp(-D / m) / -math.expm1(-y)
    p = math.exp(m * math.log1p(-a))
    q = math.exp(m * math.log1p(-b))
    return dict(y=y, M=M, D=D, a=a, b=b, cost=D - m * a * y, tv=p - q, p=p, q=q)


def solve_y(c: float, m: float) -> float:
    lo, hi = 1e-9, 1.0
    while candidate(hi, m)["cost"] < c:
        hi *= 2.0
    return brentq(lambda y: candidate(y, m)["cost"] - c, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=500)


def T(m: float, c: float) -> float:
    return candidate(solve_y(c, m), m)["tv"]


def kl_bin(a: float, b: float) -> float:
    out = 0.0
    if a > 0:
        out += a * math.log(a / b)
    if a < 1:
        out += (1 - a) * math.log((1 - a) / (1 - b))
    return out


def tv_binomial(m: int, a: float, b: float) -> float:
    j = np.arange(m + 1)
    logc = np.array([math.lgamma(m + 1) - math.lgamma(k + 1) - math.lgamma(m - k + 1) for k in j])
    pa = np.exp(logc + j * math.log(a) + (m - j) * math.log1p(-a))
    pb = np.exp(logc + j * math.log(b) + (m - j) * math.log1p(-b))
    return 0.5 * float(np.abs(pa - pb).sum())


def best_binary(m: int, c: float) -> float:
    """Direct search: for each a put b > a on the budget boundary, then optimize a."""
    def b_of(a: float) -> float:
        hi = 1 - 1e-15
        if m * kl_bin(a, hi) <= c:
            return hi
        return brentq(lambda b: m * kl_bin(a, b) - c, a, hi, xtol=1e-16)

    grid = np.concatenate([np.logspace(-8, -0.31, 400), np.linspace(0.5, 0.999, 100)])
    vals = [tv_binomial(m, a, b_of(a)) for a in grid]
    i = int(np.argmax(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(lambda a: -tv_binomial(m, a, b_of(a)), bounds=(lo, hi),
                          method="bounded", options=dict(xatol=1e-14))
    return max(max(vals), -res.fun)


# ---------------------------------------------------------- falsification

def multinomial_tv(m: int, q: np.ndarray, p: np.ndarray) -> float:
    total = 0.0
    K = len(q)
    lq, lp = np.log(q), np.log(p)
    lm = math.lgamma(m + 1)
    for counts in itertools.product(range(m + 1), repeat=K - 1):
        s = sum(counts)
        if s > m:
            continue
        n = counts + (m - s,)
        lc = lm - sum(math.lgamma(x + 1) for x in n)
        total += abs(math.exp(lc + float(np.dot(n, lq))) - math.exp(lc + float(np.dot(n, lp))))
    return 0.5 * total


def kl(q: np.ndarray, p: np.ndarray) -> float:
    return float(np.sum(q * np.log(q / p)))


def scaled_pair(theta: np.ndarray, K: int, m: int, c: float):
    q = np.exp(theta[:K]); q /= q.sum()
    p = np.exp(theta[K:]); p /= p.sum()
    if m * kl(q, p) <= c:
        return q, p
    lam = brentq(lambda t: m * kl(q, (1 - t) * q + t * p) - c, 0.0, 1.0, xtol=1e-14)
    return q, (1 - lam) * q + lam * p


def falsify(m: int, c: float, K: int, starts: int, rng: np.random.Generator) -> float:
    target = T(m, c)
    best = -1.0
    for _ in range(starts):
        theta0 = rng.normal(scale=2.0, size=2 * K)
        f = lambda th: -multinomial_tv(m, *scaled_pair(th, K, m, c))
        res = minimize(f, theta0, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-9, fatol=1e-12))
        best = max(best, -res.fun)
    return best - target


# ------------------------------------------------------- B_{m,k}(c), eq. (12)

def B_binary(m: int, rho: float, c: float) -> float:
    """max over r < s with m kl(r,s) <= c of (1-r)^{m(1+rho)} - (1-s)^m."""
    def s_of(r: float) -> float:
        return brentq(lambda s: m * kl_bin(r, s) - c, r, 1 - 1e-15, xtol=1e-16)

    def obj(r: float) -> float:
        return math.exp(m * (1 + rho) * math.log1p(-r)) - math.exp(m * math.log1p(-s_of(r)))

    a0 = candidate(solve_y(c, m), m)["a"]
    res = minimize_scalar(lambda r: -obj(r), bounds=(a0 * 0.2, a0 * 1.5), method="bounded",
                          options=dict(xatol=1e-15))
    return -res.fun


def B_expansion(m: int, rho: float, c: float) -> tuple[float, float, float]:
    cand = candidate(solve_y(c, m), m)
    z, y, a, b = 1.0 / m, cand["y"], cand["a"], cand["b"]
    x0 = -m * math.log1p(-a)
    s0 = -m * math.log1p(-b)
    M = cand["M"]
    dM = (1 - math.exp(-y) - y * math.exp(-y)) / (1 - math.exp(-y)) ** 2
    Yp = z * (M / b - 1 / a)
    K0 = math.exp(-x0) * (M - 1) - math.exp(-s0) * dM * Yp
    first = cand["tv"] - rho * x0 * math.exp(-x0)
    second = first + rho ** 2 / 2 * (x0 ** 2 * math.exp(-x0) + math.exp(-2 * x0) * (1 - x0) ** 2 / K0)
    return first, second, K0


# --------------------------------------------------------- transition, Sec 9

def F_transition(r: float, s: float) -> float:
    res = minimize_scalar(lambda l: -math.exp(-l) * (s * math.sqrt(2 * l) - r * l),
                          bounds=(0.0, 0.5), method="bounded", options=dict(xatol=1e-14))
    return -res.fun


def U_transition(r: float, s: float) -> float:
    return (math.sqrt(r * r + 2 * s * s) - r) / 2


# --------------------------------------------------------------------- main

def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    # (a) m = 1 against Fedotov, Harremoes and Topsoe (2003), with y = 2t.
    worst = 0.0
    for t in [0.05, 0.25, 0.5, 1.0, 2.0, 4.0]:
        L1 = t * (1 - (1 / math.tanh(t) - 1 / t) ** 2)
        Lk = math.log(t / math.sinh(t)) + t / math.tanh(t) - t * t / math.sinh(t) ** 2
        cand = candidate(2 * t, 1)
        worst = max(worst, abs(cand["cost"] - Lk), abs(cand["tv"] - L1 / 2))
    need(worst < 1e-12, f"m = 1 matches the FHT parametric curve (max abs diff {worst:.1e})")
    cand = candidate(0.5, 1)
    say(f"     at t = 0.25: v_1 = {cand['tv']:.8f}, c = {cand['cost']:.8f}")

    # (b) identities of the candidate: q = p/M and the cost equals m kl(a, b).
    worst = 0.0
    for m in [1, 2, 3, 7, 50, 1000]:
        for y in [0.01, 0.3, 1.0, 3.0, 10.0]:
            cand = candidate(y, m)
            worst = max(worst, abs(cand["q"] - cand["p"] / cand["M"]) / cand["p"],
                        abs(cand["cost"] - m * kl_bin(cand["a"], cand["b"])) / cand["cost"])
    # At y = 0.01 and m = 1000 the cost is about 2.5e-5 while the two terms of
    # kl(a, b) are of order a*y, so double precision loses about eight digits.
    need(worst < 1e-7, f"q_* = p_*/M and c = m kl(a, b) at 30 grid points (rel. err {worst:.1e})")

    # (c) binary optimum equals the closed form.
    worst = 0.0
    for m in [1, 2, 3, 5, 10, 25]:
        for c in [0.02, 0.2, 1.0, 3.0]:
            worst = max(worst, best_binary(m, c) - T(m, c))
    need(worst < 1e-9, f"no binary pair beats T_m(c) on 24 (m, c) cells (max excess {worst:.1e})")

    # (d) strict decrease in m and the limit.
    ok = True
    # At c = 8 the optimal log odds are large, the upper cell is rare and all
    # ranks agree with the Poisson limit to double precision, so we stop at c = 2.
    for c in [0.05, 0.5, 2.0]:
        vals = [T(m, c) for m in [1, 2, 3, 4, 8, 16, 64, 256, 1024]] + [T(math.inf, c)]
        ok &= all(u > v for u, v in zip(vals, vals[1:]))
    need(ok, "T_m(c) strictly decreases in m and stays above V(c) (3 budgets, 9 ranks)")

    # (e) first-order correction  m (T_m - V) -> c A V'(c) / 2.
    rows = []
    for c in [0.1, 0.5, 2.0]:
        Y = solve_y(c, math.inf)
        lim = candidate(Y, math.inf)
        A = lim["a"]
        dV = math.exp(-A) / Y
        h = 1e-6
        dV_fd = (T(math.inf, c + h) - T(math.inf, c - h)) / (2 * h)
        coef = c * A * dV / 2
        m = 4000
        scaled = m * (T(m, c) - T(math.inf, c))
        rows.append((c, coef, scaled, abs(dV - dV_fd)))
    need(all(abs(s - k) / k < 2e-3 and e < 1e-6 for _, k, s, e in rows),
         "V'(c) = exp(-A)/Y and m (T_m - V) -> c A V'(c)/2 (m = 4000, 3 budgets)")
    for c, k, s, _ in rows:
        say(f"     c = {c}: c A V'/2 = {k:.6f}, 4000 (T_4000 - V) = {s:.6f}")

    # (e') small-budget limit of Proposition 1(iii):
    #      T_m(c)/sqrt(c) -> (1 - 1/(2m))^(m - 1/2), and V(c)/sqrt(c) -> e^(-1/2).
    rows = []
    for m in [1, 2, 4, 16, 256, math.inf]:
        lim = math.exp(-0.5) if math.isinf(m) else (1 - 1 / (2 * m)) ** (m - 0.5)
        errs = [abs(T(m, c) / math.sqrt(c) / lim - 1) for c in (1e-4, 1e-6)]
        rows.append((m, lim, errs))
    need(all(e[1] < 2e-3 and e[1] < e[0] for _, _, e in rows),
         "T_m(c)/sqrt(c) -> (1 - 1/(2m))^(m - 1/2) as c -> 0 (6 ranks incl. the limit)")
    for m, lim, e in rows:
        say(f"     m = {m}: limit {lim:.6f}, rel. err at c = 1e-4, 1e-6: {e[0]:.1e}, {e[1]:.1e}")

    # (f) expansion (12) of B_{m,k}(c) in rho = k/m.
    worst2 = 0.0
    lines = []
    for c in [0.3, 1.0]:
        for m in [200, 2000]:
            for rho in [0.01, 0.02, 0.04]:
                exact = B_binary(m, rho, c)
                first, second, K0 = B_expansion(m, rho, c)
                worst2 = max(worst2, abs(exact - second) / rho ** 3)
                lines.append(f"     c = {c}, m = {m}, rho = {rho}: B = {exact:.10f}, "
                             f"2nd-order = {second:.10f}, |diff|/rho^3 = {abs(exact - second) / rho ** 3:.3f}, K0 = {K0:.4f}")
    need(worst2 < 5.0, f"expansion (12) of B_(m,k)(c) has O(rho^3) error (max |diff|/rho^3 = {worst2:.3f})")
    for line in lines[:4]:
        say(line)

    # (g) transition: F <= U <= sqrt(e/2) F.
    ok = True
    for rho in np.logspace(-3, 3, 61):
        F, U = F_transition(rho, 1.0), U_transition(rho, 1.0)
        ok &= F <= U * (1 + 1e-9) and U <= math.sqrt(math.e / 2) * F * (1 + 1e-9)
    need(ok, "F(r, s) <= U(r, s) <= sqrt(e/2) F(r, s) on 61 ratios r/s in [1e-3, 1e3]")

    # (h) falsification search on three and four letters.
    rng = np.random.default_rng(20261218)
    worst = -1.0
    cells = []
    for m, c, K, starts in [(2, 0.3, 3, 25), (2, 1.5, 3, 25), (3, 0.5, 3, 20), (4, 1.0, 3, 15),
                            (6, 0.4, 3, 10), (2, 0.8, 4, 15), (3, 2.0, 4, 10)]:
        gap = falsify(m, c, K, starts, rng)
        cells.append(f"(m={m}, c={c}, K={K}): best TV - T_m(c) = {gap:.2e}")
        worst = max(worst, gap)
    need(worst < 1e-7, f"random search on 3 and 4 letters finds no pair above T_m(c) (max {worst:.1e})")
    for line in cells:
        say("     " + line)

    # ------------------------------------------------------ figure data
    cs = np.concatenate([np.linspace(0.002, 0.1, 50), np.linspace(0.1, 6.0, 120)[1:]])
    with open(RESULTS / "curve_tv_vs_c.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["c", "series", "tv"])
        for c in cs:
            for m in [1, 2, 4, 16]:
                w.writerow([f"{c:.6g}", f"m = {m}", f"{T(m, c):.10g}"])
            w.writerow([f"{c:.6g}", "Poisson limit", f"{T(math.inf, c):.10g}"])
            w.writerow([f"{c:.6g}", "Pinsker", f"{min(1.0, math.sqrt(c / 2)):.10g}"])
            w.writerow([f"{c:.6g}", "Bretagnolle-Huber", f"{math.sqrt(1 - math.exp(-c)):.10g}"])

    ms = sorted(set(int(round(x)) for x in np.logspace(0, 3, 80)) | {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000})
    with open(RESULTS / "curve_tv_vs_m.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["c", "m", "exact", "limit", "first_order"])
        for c in [0.1, 0.5, 2.0]:
            Y = solve_y(c, math.inf)
            A = candidate(Y, math.inf)["a"]
            V = T(math.inf, c)
            coef = c * A * math.exp(-A) / Y / 2
            for m in ms:
                w.writerow([c, m, f"{T(m, c):.12g}", f"{V:.12g}", f"{V + coef / m:.12g}"])

    with open(RESULTS / "transition.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ratio", "series", "value"])
        for rho in np.logspace(-2, 2, 121):
            w.writerow([f"{rho:.6g}", "F (sharp)", f"{F_transition(rho, 1.0):.10g}"])
            w.writerow([f"{rho:.6g}", "U (direct)", f"{U_transition(rho, 1.0):.10g}"])
            w.writerow([f"{rho:.6g}", "s/(2r)", f"{1 / (2 * rho):.10g}"])
            w.writerow([f"{rho:.6g}", "1/sqrt(e)", f"{1 / math.sqrt(math.e):.10g}"])

    (RESULTS / "curves_log.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
