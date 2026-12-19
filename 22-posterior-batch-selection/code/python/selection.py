"""Exact joint error of one-spare selectors on a two-cell experiment (Figure 1).

Setting. The proposal Q puts mass p on a "high" cell and 1 - p on a "low" cell.
The target P has likelihood ratio H = 1 + d on the high cell and B = 1 - a on
the low cell, with a = p d / (1 - p) so that E_Q W = 1. Inside each cell the two
laws have the same conditional distribution. A pool holds n = m + 1 fresh draws
from Q, a selector deletes one index and the survivors are shuffled.

For label-based selectors and identical within-cell laws, the joint total
variation between the output law and P^m equals the total variation between the
laws of the number of high outputs. That number is J - 1{a high is deleted},
with J ~ Bin(n, p), while the target count is Bin(m, pH). We therefore compute
every error exactly, up to the working precision of mpmath (60 digits). No
sampling is involved.

Selectors (delta_j is the probability of deleting a high item when the pool
holds j highs):

  projected     Simplex projection, deletion probability (t - log w_i)_+.
  proportional  Proportional clipping, deletion proportional to (a_i)_+.
  power VAROPT  VAROPT deletion on weights raised to 1/(1 - 1/n).
  priority      Keep the m largest W_i / U_i (Duffield, Lund and Thorup).
  VAROPT        Inclusion probabilities min(1, tau w_i) summing to m.
  product wt.   Distinct product-weight resampling: delete proportional to 1/w_i.
  informed      Best label-based selector that knows both laws. We compute the
                CDF-matching rule (an upper bound on the informed optimum) and
                the cut lower bound; the script checks that they coincide here.

Direction convention: D = KL(Q || P), proposal first.

Usage (from the paper directory):
    uv run -q --with mpmath python code/python/selection.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import mpmath as mp

mp.mp.dps = 60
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


def binom_pmf(n: int, p) -> list:
    return [mp.binomial(n, j) * p**j * (1 - p) ** (n - j) for j in range(n + 1)]


# ----------------------------------------------------------- deletion rules

def delta_projected(n, j, H, B):
    if j == 0:
        return mp.mpf(0)
    if j == n:
        return mp.mpf(1)
    lH, lB = mp.log(H), mp.log(B)
    t = lB + mp.mpf(1) / (n - j)          # only the low items active
    if t <= lH:
        return mp.mpf(0)
    t = (1 + (n - j) * lB + j * lH) / n   # all items active
    return j * max(t - lH, 0)


def delta_proportional(n, j, H, B):
    if j == 0:
        return mp.mpf(0)
    if j == n:
        return mp.mpf(1)
    lH, lB = mp.log(H), mp.log(B)
    s = j * lH + (n - j) * lB
    aH = max(1 + s - n * lH, 0)
    aB = max(1 + s - n * lB, 0)
    return j * aH / (j * aH + (n - j) * aB)


def delta_priority(n, j, H, B):
    # A given high item has the smallest score W/U with probability (B/H)^(n-j)/n.
    return j * (B / H) ** (n - j) / n


def delta_varopt(n, j, H, B):
    m = n - 1
    if j == 0:
        return mp.mpf(0)
    if j == n:
        return mp.mpf(1)
    tau = m / (j * H + (n - j) * B)
    return j * max(1 - tau * H, 0)


def delta_product(n, j, H, B):
    return (j / H) / (j / H + (n - j) / B)


def delta_power(n, j, H, B):
    if j == 0:
        return mp.mpf(0)
    if j == n:
        return mp.mpf(1)
    b = 1 - mp.mpf(1) / n
    h, l = H ** (1 / b), B ** (1 / b)
    c = (n - 1) / (j * h + (n - j) * l)    # both types active
    if 1 - c * h >= 0:
        return j * (1 - c * h)
    return mp.mpf(0)                       # only lows active


RULES = {
    "Projected deletion": delta_projected,
    "Proportional clipping": delta_proportional,
    "Power-adjusted VAROPT": delta_power,
    "Priority": delta_priority,
    "VAROPT": delta_varopt,
    "Product-weight resampling": delta_product,
}


# --------------------------------------------------------------- joint error

def output_law(n, pool, delta):
    out = [mp.mpf(0)] * n
    for j in range(n + 1):
        dj = delta(j)
        if j < n:
            out[j] += pool[j] * (1 - dj)
        if j > 0:
            out[j - 1] += pool[j] * dj
    return out


def tv(u, v):
    return sum(abs(x - y) for x, y in zip(u, v)) / 2


def informed(n, pool, target):
    """CDF-matching rule and the cut lower bound for the informed selector."""
    m = n - 1
    Fp = mp.mpf(0)
    G = mp.mpf(0)
    excess = []
    deltas = [mp.mpf(0)] * (n + 1)
    for i in range(m):                     # cuts between i and i + 1
        Fp += pool[i]
        G += target[i]
        nxt = pool[i + 1]
        want = (G - Fp) / nxt
        deltas[i + 1] = min(max(want, 0), 1)
        excess.append(Fp + nxt * deltas[i + 1] - G)
    deltas[n] = mp.mpf(1)
    out = output_law(n, pool, lambda j: deltas[j])
    return tv(out, target), max(abs(e) for e in excess)


def experiment(m, lam, d):
    n = m + 1
    p = mp.mpf(lam) / n
    d = mp.mpf(d)
    a = p * d / (1 - p)
    H, B = 1 + d, 1 - a
    D = -(p * mp.log(H) + (1 - p) * mp.log(B))
    pool = binom_pmf(n, p)
    target = binom_pmf(m, p * H)
    row = {"D": D}
    for name, rule in RULES.items():
        row[name] = tv(output_law(n, pool, lambda j: rule(n, j, H, B)), target)
    upper, lower = informed(n, pool, target)
    row["Informed optimum"] = upper
    row["_informed_lower"] = lower
    row["_bound"] = (m + 1) * (m + 2) * D / 2
    return row


def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    # Proposition 1 numbers at m = 256, p = 1/2048, d = 1/1024.
    m, n = 256, 257
    p, d = mp.mpf(1) / 2048, mp.mpf(1) / 1024
    a = p * d / (1 - p)
    H, B = 1 + d, 1 - a
    eps0 = mp.mpf(2097151) / mp.mpf(9002796913262592)
    D = -(p * mp.log(H) + (1 - p) * mp.log(B))
    need(D <= eps0, f"m = 256 pair has D = {mp.nstr(D, 12)} <= eps_0 = {mp.nstr(eps0, 12)}")
    pool = binom_pmf(n, p)
    target = binom_pmf(m, p * H)
    res = {name: tv(output_law(n, pool, lambda j, r=rule: r(n, j, H, B)), target)
           for name, rule in RULES.items()}
    bound = (m + 1) * (m + 2) * eps0 / 2
    need(res["Projected deletion"] <= m * D,
         f"projected deletion on this pair: TV = {mp.nstr(res['Projected deletion'], 6)} <= m D "
         f"= {mp.nstr(m * D, 6)}")
    need(res["Priority"] > mp.mpf("0.00001245609"),
         f"priority on this pair: TV = {mp.nstr(res['Priority'], 8)} > 0.00001245609")
    need(res["Priority"] > mp.mpf("1.6128") * bound,
         f"priority TV exceeds 1.6128 times the worst-case projected bound {mp.nstr(bound, 8)}")
    for name in RULES:
        say(f"     {name:28s} TV = {mp.nstr(res[name], 10)}   TV/(m D) = {mp.nstr(res[name] / (m * D), 6)}")

    # Sweep for Figure 1.
    rows = []
    worst_gap = mp.mpf(0)
    ok_bound = True
    for m in [16, 128]:
        for lam in [0.5]:
            for e in [x / 8 for x in range(-40, 1)]:
                d = mp.mpf(10) ** e
                row = experiment(m, lam, d)
                ok_bound &= row["Projected deletion"] <= row["_bound"]
                ok_bound &= row["Proportional clipping"] <= row["_bound"]
                worst_gap = max(worst_gap, abs(row["Informed optimum"] - row["_informed_lower"]))
                rows.append((m, lam, d, row))
    need(ok_bound, "projected and proportional deletion stay below (m+1)(m+2)D/2 on the sweep")
    need(worst_gap < mp.mpf(10) ** -40,
         "informed CDF-matching rule attains the cut lower bound on the sweep (single binding cut)")

    # Slopes on log-log scale over the last decade of D (small d).
    def slope(m, name):
        pts = [(mp.log(r["D"]), mp.log(r[name])) for mm, _, d, r in rows if mm == m and d <= mp.mpf(10) ** -3]
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        return (y1 - y0) / (x1 - x0)

    for m in [16, 128]:
        line = ", ".join(f"{name}: {mp.nstr(slope(m, name), 3)}"
                         for name in list(RULES) + ["Informed optimum"])
        say(f"     log-log slope in D for d <= 1e-3, m = {m}: {line}")
    for m in [16, 128]:
        need(abs(slope(m, "Projected deletion") - 1) < 0.02 and abs(slope(m, "VAROPT") - 0.5) < 0.02
             and abs(slope(m, "Product-weight resampling") - 0.5) < 0.02 and abs(slope(m, "Priority") - 1) < 0.02,
             f"m = {m}: projection and priority scale like D, VAROPT and product weights like sqrt(D)")

    with open(RESULTS / "selection_exact.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["m", "lambda", "d", "D", "series", "tv"])
        for m, lam, d, row in rows:
            for name in list(RULES) + ["Informed optimum"]:
                w.writerow([m, lam, mp.nstr(d, 12), mp.nstr(row["D"], 15), name, mp.nstr(row[name], 15)])
            w.writerow([m, lam, mp.nstr(d, 12), mp.nstr(row["D"], 15), "Bound (m+1)(m+2)D/2",
                        mp.nstr(row["_bound"], 15)])

    (RESULTS / "selection_log.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
