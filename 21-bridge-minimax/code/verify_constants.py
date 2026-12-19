"""Re-derive and check every closed-form constant used in the manuscript.

Writes results/constants.json. Every check is an assertion; the script fails loudly.
Run from the paper directory: python3 code/verify_constants.py
"""
import json
import os
import sys
from math import exp, log, sinh, sqrt

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge import (exact_design, floor_design, floor_K_for_share, info_rates,  # noqa: E402
                    kl_bern, kappa, score_efficiency)

out = {}

# ---------------------------------------------------------------- equal prices
# Floor and exact designs coincide at equal effective prices; K = 4V/I per unit price,
# so with B = 2n unit-price actions the radius is h sqrt(2V/(nI)).
for I in (0.1, 0.5, 0.9):
    f, e = floor_design(I, 1.0, 1.0), exact_design(I, 1.0, 1.0)
    assert abs(f["K"] - 4 * (1 - I) / I) < 1e-12
    assert abs(e["K"] - f["K"]) < 1e-9 and abs(e["z"]) < 1e-9 and abs(e["w"] - .5) < 1e-9
out["equal_price_K_over_V_div_I"] = 4.0

# ---------------------------------------------------------------- 9:1 example
I, cp, cq = 0.5, 9.0, 1.0
fl = floor_design(I, cp, cq)
ex = exact_design(I, cp, cq)
half = exact_design(I, cp, cq, w=0.5)
ratio = (1 - ex["w"]) / cq / (ex["w"] / cp)  # probes per target draw
example = dict(
    I=I, cp=cp, cq=cq,
    K_floor_equal_counts=fl["K"],
    K_floor_equal_spending=floor_K_for_share(I, cp, cq, 0.5),
    K_exact=ex["K"], z_star=ex["z"], w_star=ex["w"], alpha_star=ex["alpha"],
    probes_per_target_draw=ratio,
    K_exact_equal_spending_calibrated=half["K"], z_half=half["z"], alpha_half=half["alpha"],
    K_exact_share_0p1=exact_design(I, cp, cq, w=0.1)["K"],
    K_exact_share_0p9=exact_design(I, cp, cq, w=0.9)["K"],
)
assert abs(example["K_floor_equal_counts"] - 20) < 1e-12
assert abs(example["K_floor_equal_spending"] - 36) < 1e-12
assert abs(example["K_exact"] - 11.01244) < 5e-6
assert abs(example["w_star"] - 0.4123445) < 5e-7
assert abs(example["alpha_star"] - 0.292737) < 5e-6
assert abs(example["z_star"] - 0.257961) < 5e-6
assert abs(ratio - 12.83) < 5e-3
assert abs(example["K_exact_equal_spending_calibrated"] - 11.15248) < 5e-6
assert abs(example["K_exact_share_0p9"] - 20) < 1e-6  # w = d_p/s recovers the floor design
out["example_9_to_1"] = example

# ---------------------------------------------------------------- envelope (Cauchy-Schwarz)
# For the exact design, min_z D^2/N = P(z*); D^2/N <= wP + (1-w)Q everywhere; and every
# other (w, alpha) has min_z D^2/N <= P(z*).
rng = np.random.default_rng(20261218)
env_cases = 0
for I in (0.05, 0.3, 0.5, 0.8, 0.97):
    for cp in (0.2, 1.0, 3.0, 9.0):
        e = exact_design(I, cp, 1.0)
        V = 1 - I
        zz = np.linspace(-V, V, 4001)[1:-1]
        eff = np.array([score_efficiency(z, I, cp, 1.0, e["w"], e["alpha"]) for z in zz])
        Pz = info_rates(e["z"], I, cp, 1.0)[0]
        upper = np.array([e["w"] * info_rates(z, I, cp, 1.0)[0] + (1 - e["w"]) * info_rates(z, I, cp, 1.0)[1] for z in zz])
        assert np.all(eff <= upper * (1 + 1e-12))
        assert eff.min() >= Pz * (1 - 1e-6) and abs(1 / Pz - e["K"]) < 1e-9 * e["K"]
        for _ in range(200):
            w, alpha = rng.uniform(.01, .99, 2)
            other = min(score_efficiency(z, I, cp, 1.0, w, alpha) for z in zz[::20])
            assert other <= Pz * (1 + 1e-9)
        # uniformity: z*/V stays inside (-1, 1) as V moves
        env_cases += 1
zratios = []
for cp in (1 / 9, 1.0, 9.0):
    for I in np.concatenate([np.geomspace(1e-6, .5, 30), 1 - np.geomspace(1e-6, .5, 30)]):
        e = exact_design(float(I), cp, 1.0)
        zratios.append(e["z"] / (1 - I))
out["envelope_cases_checked"] = env_cases
out["z_star_over_V_range_9to1_and_1to9"] = [min(zratios), max(zratios)]
assert -0.999 < min(zratios) and max(zratios) < 0.999

# ---------------------------------------------------------------- moment table
# Random discrete pairs (p, q): E_p v = V_J, E_q v = -V_J, Var_p v = J(V_J - z),
# Var_q v = J(V_J + z), E_p[(1-v^2)/2] = J(1+z)/2, E_q[(1-v^2)/2] = J(1-z)/2.
worst = 0.0
for _ in range(2000):
    k = rng.integers(2, 12)
    p = rng.random(k) ** 2 * (rng.random(k) > .2)
    q = rng.random(k) ** 2 * (rng.random(k) > .2)
    if p.sum() == 0 or q.sum() == 0:
        continue
    p, q = p / p.sum(), q / q.sum()
    s = p + q
    v = np.where(s > 0, (p - q) / np.where(s > 0, s, 1), 0)
    m = s / 2
    J = np.sum(np.where(s > 0, 2 * p * q / np.where(s > 0, s, 1), 0))
    if J <= 1e-9:
        continue
    VJ = 1 - J
    z = np.sum(m * v * (1 - v ** 2)) / J
    checks = [
        np.sum(p * v) - VJ, np.sum(q * v) + VJ,
        np.sum(p * v ** 2) - np.sum(p * v) ** 2 - J * (VJ - z),
        np.sum(q * v ** 2) - np.sum(q * v) ** 2 - J * (VJ + z),
        np.sum(p * (1 - v ** 2) / 2) - J * (1 + z) / 2,
        np.sum(q * (1 - v ** 2) / 2) - J * (1 - z) / 2,
    ]
    assert abs(z) <= VJ + 1e-12
    worst = max(worst, max(abs(c) for c in checks))
assert worst < 1e-12
out["moment_table_max_abs_error"] = worst

# ---------------------------------------------------------------- two-state chain information
# u = r a, l = r (1-a); odds product held fixed. Information per stationary transition is
# r/(2-r) times the independent-draw information a'^2/(a(1-a)). Cauchy-Schwarz minimality.
def chain_info(a_fun, r_fun, t, h=1e-6):
    def ul(t):
        a, r = a_fun(t), r_fun(t)
        return r * a, r * (1 - a)
    (u0, l0), (u1, l1), (um, lm) = ul(t), ul(t + h), ul(t - h)
    du, dl = (u1 - um) / (2 * h), (l1 - lm) / (2 * h)
    a = a_fun(t)
    return (1 - a) * du ** 2 / (u0 * (1 - u0)) + a * dl ** 2 / (l0 * (1 - l0))


worst_ratio, cs_viol = 0.0, 0
for _ in range(300):
    a0, r0, slope = rng.uniform(.05, .95), rng.uniform(.05, 1), rng.uniform(-2, 2)
    a_fun = lambda t, a0=a0, slope=slope: a0 * exp(slope * t) / (1 - a0 + a0 * exp(slope * t))
    # r(t) solving u/(1-u) * l/(1-l) = const along a(t)
    target = (r0 * a0 / (1 - r0 * a0)) * (r0 * (1 - a0) / (1 - r0 * (1 - a0)))

    def r_fun(t, a_fun=a_fun, target=target):
        a = a_fun(t)
        lo, hi = 1e-12, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            val = (mid * a / (1 - mid * a)) * (mid * (1 - a) / (1 - mid * (1 - a)))
            lo, hi = (mid, hi) if val < target else (lo, mid)
        return (lo + hi) / 2
    a = a0
    da = slope * a * (1 - a)
    iid = da ** 2 / (a * (1 - a))
    got = chain_info(a_fun, r_fun, 0.0)
    worst_ratio = max(worst_ratio, abs(got / (iid * r0 / (2 - r0)) - 1))
    # any other (du, dl) satisfying (1-a) du - a dl = r da carries at least as much information
    u, l = r0 * a, r0 * (1 - a)
    for _ in range(50):
        dl = rng.normal() * 3 * abs(da)
        du = (r0 * da + a * dl) / (1 - a)
        info = (1 - a) * du ** 2 / (u * (1 - u)) + a * dl ** 2 / (l * (1 - l))
        if info < iid * r0 / (2 - r0) * (1 - 1e-9):
            cs_viol += 1
assert worst_ratio < 1e-5 and cs_viol == 0
out["chain_information_identity_max_rel_error"] = worst_ratio

# Variance inflation of a centred function of the two-state chain is exactly (2-r)/r in the limit.
for r in (0.2, 0.5, 1.0):
    lim = 1 + 2 * sum((1 - r) ** k for k in range(1, 20000))
    assert abs(lim - kappa(r)) < 1e-9
out["kappa_at_gamma_0p2"] = kappa(0.2)

# ---------------------------------------------------------------- finite-confidence constant
# For I <= 1/2 and d <= 1/2 the per-action divergence on the exact path is at most 5 I d^2.
worst = 0.0
for I in np.linspace(1e-4, .5, 400):
    for d in np.linspace(1e-4, .5, 400):
        A, C = I * (1 + exp(-d)) / 2, I * (1 + exp(d)) / 2
        assert abs((C - A) - I * sinh(d)) < 1e-12
        worst = max(worst, max(kl_bern(A, C), kl_bern(C, A)) / (I * d * d))
assert worst <= 5
out["finite_confidence_max_kl_over_I_d2"] = worst

# ---------------------------------------------------------------- multi-model identity (known; remark)
# (P^T c)^T F^+ (P^T c) = c^T H^+ c - c^T D^{-1} c for zero-sum c, connected overlap.
worst, count = 0.0, 0
for _ in range(480):
    k, m = rng.integers(2, 7), rng.integers(2, 9)
    P = rng.random((k, m)) + .05
    P /= P.sum(1, keepdims=True)
    w = rng.random(k) + .05
    w /= w.sum()
    D = np.diag(w)
    M = np.diag(P.T @ w)
    F = M - P.T @ D @ P
    H = D - D @ P @ np.linalg.inv(M) @ P.T @ D
    assert np.linalg.matrix_rank(H, 1e-10) == k - 1
    c = rng.normal(size=k)
    c -= c.mean()
    lhs = (P.T @ c) @ np.linalg.pinv(F) @ (P.T @ c)
    rhs = c @ np.linalg.pinv(H) @ c - c @ np.linalg.inv(D) @ c
    worst = max(worst, abs(lhs - rhs) / max(1, abs(rhs)))
    count += 1
assert worst < 1e-8
out["overlap_laplacian_identity"] = dict(instances=count, max_rel_error=worst)

os.makedirs("results", exist_ok=True)
with open("results/constants.json", "w") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out, indent=2))
