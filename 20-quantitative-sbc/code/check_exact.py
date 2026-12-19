"""Exact-arithmetic checks for Paper 20 (quantitative SBC with one simulated truth).

Written independently of the research bundle's check.py. Standard library only.
Every assertion uses fractions.Fraction, except where a float is printed for display.

Sections
  1. Bag identities: index law, E U = E(W - M_n)_+, E L <= TV <= E U, score ordering,
     Gini-Hoover interval and the AUC identity at n = 1.
  2. Hidden-table construction: D_A and D_B by brute force, collision hazards of the
     full-image oracle by enumeration of balanced maps.
  3. Positive-monomial certificate for the nonnegative rate lower bound.
  4. CDF risk identity, the rank form of the single-truth score, the tangent lower
     score L_theta, the bound |S| <= 1/3, and the paired-branch identity on a finite
     invariant Markov chain, with the antithetic counterexample.
  5. Known-normalizer score, pointwise rank form of L_theta, certificate base case.

Run:  python3 -B -W error code/check_exact.py
"""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, factorial
import random

if not __debug__:
    raise SystemExit("run without -O so that assertions are active")

rng = random.Random(20261218)


def pos(x):
    return x if x > 0 else F(0)


# ---------------------------------------------------------------- 1. bag identities

def random_law(k, zeros=1):
    """Random rational proposal law q and unnormalized ratio f on k states."""
    q = [F(rng.randint(1, 9)) for _ in range(k)]
    s = sum(q)
    q = [x / s for x in q]
    f = [F(rng.randint(1, 12), rng.randint(1, 5)) for _ in range(k)]
    for j in range(zeros):
        f[j] = F(0)
    return q, f


def bag_scores(w):
    """U, L and G for one bag of unnormalized weights (first entry need not be the truth)."""
    N = len(w)
    tot = sum(w)
    pi = [x / tot for x in w]
    U = F(N, N - 1) * sum(pos(p - F(1, N)) for p in pi)
    G = sum(abs(pi[i] - pi[j]) for i in range(N) for j in range(i + 1, N)) / (N - 1)
    L = F(0)
    if N >= 3:
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                t = (tot - w[i] - w[j]) / (N - 2)
                if w[i] > t >= w[j]:
                    L += (pi[i] - pi[j]) / (N - 1)
    return U, L, G, pi


def check_bags():
    cases = 0
    for trial in range(6):
        k = 3 + trial % 2
        q, f = random_law(k, zeros=1 + trial % 2)
        Z = sum(a * b for a, b in zip(q, f))
        W = [x / Z for x in f]
        p = [a * b for a, b in zip(q, W)]          # posterior probabilities
        tv = sum(pos(a - b) for a, b in zip(p, q))
        assert tv == sum(b * pos(1 - x) for b, x in zip(q, W))
        for n in range(1, 4):
            N = n + 1
            EU = EL = EG = F(0)
            EB = [F(0)] * k                       # E B_N(1{state = j})
            # Shuffled experiment: truth at a uniform position, proposals elsewhere.
            for z in product(range(k), repeat=N):
                qprod = F(1)
                for s in z:
                    qprod *= q[s]
                dens = sum(W[s] for s in z) / N   # density of the bag relative to Q^N
                prob = qprod * dens
                if prob == 0:
                    continue
                U, L, G, pi = bag_scores([f[s] for s in z])
                assert 0 <= L <= U <= G <= 1
                # Conditional index law: Pr(I = i | bag) = W_i / sum W = pi_i.
                for i, s in enumerate(z):
                    joint = qprod * W[s] / N
                    assert joint / prob == pi[i]
                EU += prob * U
                EL += prob * L
                EG += prob * G
                for j in range(k):
                    EB[j] += prob * F(N, N - 1) * sum((pi[i] - F(1, N)) * (z[i] == j) for i in range(N))
                cases += 1
            # E B_N(g) = Pg - Qg for indicators g.
            assert EB == [a - b for a, b in zip(p, q)]
            # E U = E(W - M_n)_+ with independent proposal weights.
            rhs = F(0)
            for z in product(range(k), repeat=N):
                pr = F(1)
                for s in z:
                    pr *= q[s]
                rhs += pr * pos(W[z[0]] - sum(W[s] for s in z[1:]) / n)
            assert EU == rhs, (EU, rhs)
            assert EL <= tv <= EU
            if N >= 3:
                # E L = E[(W - 1) 1{W > M_{N-2}}].
                rl = F(0)
                for z in product(range(k), repeat=N - 1):
                    pr = F(1)
                    for s in z:
                        pr *= q[s]
                    m = sum(W[s] for s in z[1:]) / (N - 2)
                    rl += pr * (W[z[0]] - 1) * (W[z[0]] > m)
                assert EL == rl
            if n == 1:
                # Gini-Hoover interval and the AUC identity.
                assert tv <= EU <= 2 * tv - tv * tv
                auc = sum(p[a] * q[b] * (F(1) if W[a] > W[b] else F(1, 2) if W[a] == W[b] else F(0))
                          for a in range(k) for b in range(k))
                assert EU == 2 * auc - 1
                gini = sum(q[a] * q[b] * abs(W[a] - W[b]) for a in range(k) for b in range(k)) / 2
                assert EU == gini == EG
    # A two-valued weight law gives E U = TV for every n (shows the N/(N-1) factor matters).
    q, f = [F(1, 3), F(2, 3)], [F(0), F(3, 2)]
    Z = sum(a * b for a, b in zip(q, f))
    W = [x / Z for x in f]
    tv = sum(b * pos(1 - x) for b, x in zip(q, W))
    for n in range(1, 6):
        rhs = F(0)
        for z in product(range(2), repeat=n + 1):
            pr = F(1)
            for s in z:
                pr *= q[s]
            rhs += pr * pos(W[z[0]] - sum(W[s] for s in z[1:]) / n)
        assert rhs == tv
    print("bag identities: exact cases", cases, "| TV of two-valued law", tv, "= E U for n = 1..5")


# ---------------------------------------------------------------- 2. hidden table

def table_tv(c, H, fmap):
    """Mean posterior TV over rows of one block. fmap[j] = row of special label j."""
    d = 1 - c
    tv = F(0)
    for r in range(H):
        k = sum(1 for x in fmap if x == r)
        pred = (c + k * d) / H                    # predictive mass of row r within the block
        post_c = c / (c + k * d)
        post_s = d / (c + k * d)
        # Prior: c on the common label, d/H on each special label. TV is half the L1 distance.
        row_tv = (abs(post_c - c) + k * abs(post_s - d / H) + (H - k) * (d / H)) / 2
        tv += pred * row_tv
    return tv


def check_table():
    for c in (F(1, 2), F(1, 3), F(3, 5)):
        d = 1 - c
        for H, s in ((6, 2), (6, 3), (8, 4), (12, 3)):
            bij = list(range(H))
            rng.shuffle(bij)
            assert table_tv(c, H, bij) == d * (1 - F(1, H))
            rows = rng.sample(range(H), H // s)
            bal = [rows[j // s] for j in range(H)]
            rng.shuffle(bal)
            z = c + s * d
            assert table_tv(c, H, bal) == d * (c * (1 - F(1, s)) + 1 - z / H)
    # Full-image oracle: with j distinct known images, a fresh label collides with
    # probability j(s-1)/(H-j) under a uniform balanced map. Enumerate all maps.
    for H, s in ((6, 2), (6, 3), (8, 2)):
        maps = set()
        for rows in combinations(range(H), H // s):
            for perm in set(permutations([r for r in rows for _ in range(s)])):
                maps.add(perm)
        maps = list(maps)
        # j distinct known images need j <= H/s rows in the image set.
        for j in range(1, min(3, H // s) + 1):
            nohit_prev = [m for m in maps if len({m[i] for i in range(j)}) == j]
            hit = sum(1 for m in nohit_prev if m[j] in {m[i] for i in range(j)})
            assert F(hit, len(nohit_prev)) == F(j * (s - 1), H - j)
            # Conditional on no hit the new image is uniform over unused rows.
            counts = {}
            for m in nohit_prev:
                if m[j] not in {m[i] for i in range(j)}:
                    key = (tuple(m[:j]), m[j])
                    counts[key] = counts.get(key, 0) + 1
            per_prefix = {}
            for (pre, r), v in counts.items():
                per_prefix.setdefault(pre, set()).add(v)
            assert all(len(v) == 1 for v in per_prefix.values())
        # Point probes: Pr(F(i) = r | one known assignment F(i') = r') <= s/(H-1).
        for r in range(H):
            known = [m for m in maps if m[0] == 0]
            pr = F(sum(1 for m in known if m[1] == r), len(known))
            assert pr <= F(s, H - 1)
    # Numerical collision curve for H = 65536, s = 16 (full-image oracle, one block).
    H, s = 65536, 16
    out = []
    for J in (32, 64, 128, 256):
        nohit = F(1)
        for j in range(1, J):
            nohit *= 1 - F(j * (s - 1), H - j)
        out.append((J, float(1 - nohit)))
        assert 1 - nohit <= F(J * (J - 1) * (s - 1), 2 * (H - J))
    print("hidden table: D_A, D_B formulas and collision hazards verified;",
          "detection probability in one untouched block", [(J, round(v, 5)) for J, v in out])


# ---------------------------------------------------------------- 3. positive-monomial certificate

def exp_bounds(x, terms=30):
    lo = sum(x ** k / factorial(k) for k in range(terms))
    hi = lo + x ** terms / factorial(terms) / (1 - x / (terms + 1))
    return lo, hi


def check_cone():
    y = [F(0), F(3, 5), F(1), F(7, 5), F(2)]
    w = [884, -3875, 5082, -2375, 284]
    mom = [sum(a * b ** j for a, b in zip(w, y)) for j in range(8)]
    assert mom[:5] == [0, 0, 168, 0, 0] and mom[5] > 0
    # From degree 6 on, the last node dominates both negative nodes.
    for j in range(6, 80):
        assert w[4] * y[4] ** j > -w[1] * y[1] ** j - w[3] * y[3] ** j
    # Rigorous lower bound for -sum w e^y max(1,y) / sum_{w>0} w e^y.
    num = F(0)
    den = F(0)
    for a, b in zip(w, y):
        lo, hi = exp_bounds(b)
        num -= a * max(1, b) * (hi if a > 0 else lo)
        if a > 0:
            den += a * hi
    ratio = num / den
    assert ratio > F(9817096, 10 ** 8)
    print("certificate: moments", mom[:6], "| asymptotic excess/d >", f"{float(ratio):.9f}")
    # Finite-n version of the limit (J -> infinity first), r = 2, C = 2, H = sqrt(n)/2.
    for n, H in ((64, 4), (256, 8), (1024, 16), (4096, 32)):
        d = F(H, n + H)
        G = []
        price = []
        for t in y:
            p = t / (n - 1 + t)
            Z = (1 - d) * (1 + H * p)
            second = (1 - d) * ((1 - p) + p * (1 + H) ** 2) / Z ** 2
            assert second < 2                      # the input lies in {E_Q W^2 <= 2}
            ztv = max(d * Z, (1 - d) * p * (1 + H - Z))
            S = (1 + t / (n - 1)) ** (n + 1)
            G.append(S * ztv)
            price.append(S * Z)
        e = -sum(a * g for a, g in zip(w, G)) / sum(a * pz for a, pz in zip(w, price) if a > 0)
        assert e > 0
        print(f"  n = {n:5d}, H = {H:3d}: worst honest excess >= {float(e):.6f}"
              f" = {float(e / d):.5f} d = {float(e) * n ** 0.5:.5f} / sqrt(n)")


# ---------------------------------------------------------------- 4. CDF audit

def cdf_risk(u, N):
    """Exact integral of (G - F)^2 dF given cut values u_i = F(x_i) (sorted, ties allowed)."""
    v = [F(0)] + list(u) + [F(1)]
    return sum(((v[j + 1] - F(j, N)) ** 3 - (v[j] - F(j, N)) ** 3) / 3 for j in range(N + 1))


def check_cdf():
    count = 0
    for N in range(1, 6):
        a = [F(2 * i - 1, 2 * N) for i in range(1, N + 1)]
        cN = F(1, 12 * N * N)
        for u in product([F(i, 5) for i in range(6)], repeat=N):
            if list(u) != sorted(u):
                continue
            R = cdf_risk(u, N)
            assert R == cN + sum((x - y) ** 2 for x, y in zip(u, a)) / N
            # Expected single-truth score: E S_1 = R + mean p(1-p).
            ES1 = cN + sum((x - y) ** 2 + x * (1 - x) for x, y in zip(u, a)) / N
            # Rank form: truth with j outputs strictly below gives S_1 = 1/12 + (j/N - 1/2)^2.
            for j in range(N + 1):
                H = [F(0)] * j + [F(1)] * (N - j)
                S1 = cN + sum((h - y) ** 2 for h, y in zip(H, a)) / N
                assert S1 == F(1, 12) + (F(j, N) - F(1, 2)) ** 2
            # Distribution of j under the posterior: Pr(j) = u_{j+1} - u_j (u_0 = 0, u_{N+1} = 1).
            v = [F(0)] + list(u) + [F(1)]
            ES1_rank = sum((v[j + 1] - v[j]) * (F(1, 12) + (F(j, N) - F(1, 2)) ** 2) for j in range(N + 1))
            assert ES1_rank == ES1
            for th in (F(-1, 2), F(1, 6), F(1, 2), F(1)):
                EL = th * (ES1 - (2 + th) / 12) + (1 - th) ** 2 * cN
                resid = sum((x - y - th * (F(1, 2) - y)) ** 2 for x, y in zip(u, a)) / N
                assert R - EL == resid >= 0
                if th >= 0:
                    assert th * (F(1, 12) - (2 + th) / 12) + (1 - th) ** 2 * cN >= -th * (1 + th) / 12
                count += 1
    # |S| <= 1/3 for nondecreasing branch CDF vectors in [0, 1].
    for _ in range(3000):
        N = rng.randint(1, 8)
        a = [F(2 * i - 1, 2 * N) for i in range(1, N + 1)]
        A = sorted(F(rng.randint(0, 10), 10) for _ in range(N))
        B = sorted(F(rng.randint(0, 10), 10) for _ in range(N))
        S = F(1, 12 * N * N) + sum((x - z) * (y - z) for x, y, z in zip(A, B, a)) / N
        assert abs(S) <= F(1, 3)
    print("CDF audit: exact decompositions", count, "| |S| <= 1/3 on 3000 random monotone pairs")


def check_branches():
    """Paired branches from the truth on a reversible 3-state Metropolis chain."""
    p = [F(1, 2), F(1, 3), F(1, 6)]
    # Metropolis kernel with uniform proposal over the other two states.
    K = [[F(0)] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            if i != j:
                K[i][j] = F(1, 2) * min(F(1), p[j] / p[i])
        K[i][i] = 1 - sum(K[i])
    for j in range(3):
        assert sum(p[i] * K[i][j] for i in range(3)) == p[j]
    h = [F(1), F(0), F(0)]
    mu = sum(a * b for a, b in zip(p, h))
    for t in range(0, 5):
        # m(x) = E[h(X_t) | X_0 = x]; branches A, B independent given X_0 = truth ~ p.
        Kt = [[F(int(i == j)) for j in range(3)] for i in range(3)]
        for _ in range(t):
            Kt = [[sum(Kt[i][l] * K[l][j] for l in range(3)) for j in range(3)] for i in range(3)]
        m = [sum(Kt[i][j] * h[j] for j in range(3)) for i in range(3)]
        for a in (F(0), F(1, 3), F(1, 2), F(9, 10)):
            lhs = sum(p[x] * (m[x] - a) ** 2 for x in range(3))       # E[(A-a)(B-a)]
            var = sum(p[x] * (m[x] - mu) ** 2 for x in range(3))
            assert lhs == (mu - a) ** 2 + var >= (mu - a) ** 2
            # Pooled square adds half the within-branch variance.
            within = sum(p[x] * sum(Kt[x][j] * (h[j] - m[x]) ** 2 for j in range(3)) for x in range(3))
            pooled = lhs + within / 2
            assert pooled >= lhs
        assert var <= mu * (1 - mu)
    # Antithetic counterexample: fair bit, A = X, B = 1 - X, a = 0: product 0, risk 1/4.
    assert sum(F(1, 2) * x * (1 - x) for x in (0, 1)) == 0
    print("paired branches: identity on a reversible 3-state chain for t = 0..4; antithetic counterexample confirmed")


# ---------------------------------------------------------------- 5. further identities used in the text

def check_more():
    # Known normalizer: (1 - 1/W(truth))_+ is bounded and exactly unbiased for TV.
    for trial in range(20):
        q, f = random_law(4, zeros=trial % 2)
        Z = sum(a * b for a, b in zip(q, f))
        W = [x / Z for x in f]
        tv = sum(b * pos(1 - x) for b, x in zip(q, W))
        est = sum(a * x * (pos(1 - 1 / x) if x > 0 else 0) for a, x in zip(q, W))
        assert est == tv
    # Pointwise: the tangent score with d_i = theta(1/2 - a_i) equals the closed form in S_1,
    # for every truth position j (H_i = 1 for i > j), and L_theta >= -theta(1+theta)/12.
    for N in range(1, 30):
        a = [F(2 * i - 1, 2 * N) for i in range(1, N + 1)]
        cN = F(1, 12 * N * N)
        assert sum(x * (1 - x) for x in a) / N == F(1, 6) + cN
        assert sum((F(1, 2) - x) ** 2 for x in a) / N == F(1, 12) - cN
        for j in range(N + 1):
            H = [F(0)] * j + [F(1)] * (N - j)
            S1 = cN + sum((h - y) ** 2 for h, y in zip(H, a)) / N
            assert F(1, 12) <= S1 <= F(1, 3)
            for th in (F(0), F(1, 6), F(1, 2), F(1), F(-1, 3)):
                tangent = cN + sum(2 * th * (F(1, 2) - y) * (h - y) - (th * (F(1, 2) - y)) ** 2
                                   for h, y in zip(H, a)) / N
                closed = th * (S1 - (2 + th) / 12) + (1 - th) ** 2 * cN
                assert tangent == closed
                if th >= 0:
                    assert closed >= -th * (1 + th) / 12
    # Certificate moments: degree >= 6 is dominated by the node at 2 because both negative
    # nodes are below 7/5 and (7/10)^j, (3/10)^j decrease; check the base case exactly.
    assert 284 * 2 ** 6 > 3875 * F(3, 5) ** 6 + 2375 * F(7, 5) ** 6
    # Le Cam two-point value at d = 1/2: (D_B - D_A)/2 -> (2d - d^2 - d)/2 = 1/8.
    d = F(1, 2)
    assert (2 * d - d * d - d) / 2 == F(1, 8)
    # No-evaluator CDF risk two-point value at N = 1, a_1 = 1/2: risks 1/12 and 1/3, gap/2 = 1/8.
    r1 = cdf_risk([F(1, 2)], 1)
    r2_lo = cdf_risk([F(0)], 1)
    r2_hi = cdf_risk([F(1)], 1)
    assert r1 == F(1, 12) and r2_lo == r2_hi == F(1, 3) and (r2_lo - r1) / 2 == F(1, 8)
    print("known-normalizer score, pointwise rank form of L_theta (N < 30), certificate base case, no-evaluator 1/8: ok")


if __name__ == "__main__":
    check_bags()
    check_table()
    check_cone()
    check_cdf()
    check_branches()
    check_more()
    print("all exact checks passed")
