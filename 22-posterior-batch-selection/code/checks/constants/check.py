"""Small exact certificates for the referee report. No sampling or manuscript imports."""
from fractions import Fraction as F
from itertools import product
from math import comb

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def decimal_floor(x, places=14):
    units = x * 10**places
    whole, part = divmod(units.numerator // units.denominator, 10**places)
    return f"{whole}.{part:0{places}d}"


def separation():
    m = 256
    n = m + 1
    p, d = F(1, 2048), F(1, 1024)
    a = p * d / (1 - p)
    H, B = 1 + d, 1 - a
    assert (1 - p) * B + p * H == 1 and m * (H / B - 1) < 1
    eps = (p * d**2 + (1 - p) * a**2 / B) / 2
    assert eps == F(2097151, 9002796913262592)
    bound = comb(n + 1, 2) * eps
    assert bound < F(772281, 10**11)
    # P(no high in pool) + P(exactly one high) P(drop it) - P_target(no high).
    def loss(q):
        return (1 - p)**n + n * p * (1 - p)**m * q - (1 - p * H)**m

    priority = loss((B / H)**m / n)
    assert priority > F(1245609, 10**11)
    assert priority > F(16128, 10000) * bound
    assert priority > 208 * m * eps
    drpl = loss(B / (B + m * H))
    varopt = loss(max(0, 1 - m * H / (H + m * B)))
    assert drpl > 13 * bound and varopt > 6 * m * eps
    print("§4 budget", eps, "projected upper bound", bound)
    for name, value in (("priority", priority), ("DRPL", drpl), ("VAROPT", varopt)):
        print(f"  {name} all-low excess >= {decimal_floor(value)}, "
              f"ratio to m*budget >= {decimal_floor(value / (m * eps), 5)}")
    print("  priority / global upper >=", decimal_floor(priority / bound, 6))


def cutoff():
    # Entire four-point uniform probability space, including every tied pool.
    support = (F(-1, 4), F(0), F(1, 4), F(1))
    n = 4
    pools = tuple(product(support, repeat=n))

    def avg(values):
        values = tuple(values)
        return sum(values, F(0)) / len(values)

    def variance(values):
        mu = avg(values)
        return avg((x - mu)**2 for x in values)

    def mass(v, y):
        return max(v - y, F(0))

    def u(v):
        return n * avg(mass(v, y) for y in support)

    def total(v, pool):
        return sum(mass(v, y) for y in pool)

    def empirical(pool):
        row = sorted(pool)
        t = min((1 + sum(row[:j])) / j for j in range(1, n + 1))
        assert total(t, pool) == 1
        return t

    theta = F(1, 3)
    assert u(theta) == 1
    varG = variance(tuple(min(theta, y) for y in support))
    varH = variance(tuple(mass(y, theta) for y in support))
    EH = avg(mass(y, theta) for y in support)
    assert variance(support) - varG - varH == 2 * EH / n
    R = {pool: total(theta, pool) - 1 for pool in pools}
    assert avg(R.values()) == 0 and avg(x*x for x in R.values()) == n * varG
    T = {pool: empirical(pool) for pool in pools}
    assert min(T.values()) < theta < max(T.values()) and set(T.values()) & set(support)
    # Compute conditional expectations by partitioning the finite space.
    K = dict.fromkeys(pools, F(0))
    grid = set(T.values()) | set(support[1:]) | {theta}
    for v in grid:
        cdf = avg(y <= v for y in support)
        uv = u(v)
        assert uv > 0
        groups = {}
        for pool in pools:
            key = tuple(None if y <= v else y for y in pool)
            groups.setdefault(key, []).append(pool)
        for group in groups.values():
            conditional = avg(R[pool] for pool in group)
            for pool in group:
                ratio = sum(y <= v for y in pool) / (n * cdf) - 1
                B = total(theta, pool) - total(v, pool) - 1 + uv
                assert conditional == (B + uv * ratio if v <= theta else ratio)
                K[pool] = max(K[pool], abs(conditional))
    assert avg(k*k for k in K.values()) <= 4 * n * varG
    errors, positive, charges = [], [], []
    for row in product(support, repeat=n - 1):
        probs, costs, cuts = [], [], []
        for z in support:
            pool = row + (z,)
            t = T[pool]
            probs.append(mass(t, z))
            costs.append(n * (mass(theta, z) - mass(t, z)) - (1 - u(t)))
            B = R[pool] + u(t) - 1
            cuts.append(B)
            positive.append(max(0, B))
            if t <= theta:
                assert max(0, B) <= K[pool] * abs(R[pool])
        g0 = 1 + sum(min(y, theta) - (theta - F(1, n)) for y in row)
        error = n * avg(probs) - g0
        assert avg(costs) >= 0 and error == avg(cuts) - avg(costs)
        charges.append(avg(costs))
        errors.append(error)
    assert avg(errors) == 0 and max(charges) > 0
    tv = avg(map(abs, errors)) / 2
    assert 0 < tv <= avg(positive) <= 2 * n * varG + EH
    assert 2 * n * varG + EH == 2 * n * variance(support) - 3 * EH - 2 * n * varH
    print(f"§§6–7 all {len(pools)} pools, {len(grid)} cutoffs, "
          f"half-L1 {tv}, mean positive B {avg(positive)}, mean A {avg(charges)}")


def constants():
    a, B, r = F(3, 16), F(32, 15), F(1, 4)
    assert (F(1, 2) - a / 6) * B == 1
    x = B / 16
    mult = (1 + 1 / (1 - x / 2)) / 2
    assert mult == F(29, 28)
    assert 1 / (8 * (1 - x / 3)) <= F(3, 8)**2
    wider_x = B / 12
    wider_mult = (1 + 1 / (1 - wider_x / 2)) / 2
    assert wider_mult == F(43, 41)
    assert 1 / (8 * (1 - wider_x / 3)) <= F(3, 8)**2
    assert F(65, 16) - (F(5, 2)*wider_mult + F(3, 8) + F(17, 16)) == F(1, 328)
    assert 1 / (2*r) + F(3, 2) + F(9, 8) < 12
    for k, c, A in [(1, F(63, 16), F(47, 5)), (2, F(65, 16), F(29, 3))]:
        needed = (2 * (1 + r) + 1 if k == 1 else
                  2 * (1 + r) * mult + F(3, 8) + 1 + r / 4)
        assert needed <= c and 1 + c * B == A
        assert (A - 1) * (a - a*a/2) > 1 and 7 * A / 32 > 2
        margin = 2*a - c*a*a - 24/(11*A)
        assert margin > 0
        # Square only after verifying the positive side.
        assert 11 > A and 8 * (11 - A)**2 > (B * (1 + F(1, k)))**2
        print(f"§8.1 k {'=' if k == 1 else '>='} {k}  c spare {c-needed}, "
              f"square margin {margin}, A {A}, regret < 12t")
    print("  extension to t <= 1/12, multiplier <= 43/41, k >= 2 spare 1/328")
    assert F(29, 3) + F(1, 8) + F(1, 8) == 10 - F(1, 12)
    assert F(1, 2) == avg_squares((-F(1, 2), -F(1, 2), F(1)))
    assert F(13, 24) == avg_squares((-F(3, 4), -F(1, 4), F(1)))
    print("§§9–12 squared limiting ratio 13/12, upper coefficient 119/12")
    # For 0 < h <= 1/4, p/(1-pw) <= h (2h)/(1-4h^2) <= h.
    hmax = F(1, 4)
    assert 2*hmax <= 1-4*hmax**2
    assert (1-hmax)*(1+hmax) < 1
    print("§13 binary converse valid for h <= 1/4")


def avg_squares(values):
    assert sum(values) == 0
    return sum(x*x for x in values) / len(values)


def binomial(n, p, j):
    return comb(n, j) * p**j * (1 - p)**(n - j)


def cut(n, p, j, d):
    # Independent integral evaluation by w = u/(1-pu), a polynomial integral.
    if j == n:
        return F(1)
    end = d / (1 - p*d)
    integral = sum(comb(j-1, i) * (p-1)**i * comb(n-j-1, h) * p**h *
                   end**(i+h+1) / (i+h+1) for i in range(j) for h in range(n-j))
    return (j + j * (n - j) * integral) / n


def regret():
    count = 0
    d = F(1, 256)
    for n in (2, 3, 7, 13):
        for p in (F(1, 4*n), F(1, 2*n), F(3, 4*n)):
            q = p*(1-d)/(1-p*d)
            cdf = F(0)
            for j in range(1, n+1):
                cdf += binomial(n-1, q, j-1) - binomial(n, p, j-1)
                assert cdf == binomial(n, p, j) * cut(n, p, j, d)
                count += 1
    # Uniform certificates use only the analytic bounds at the worst endpoints.
    cap = F(1, 2**15)
    mu = F(1, 2)
    fourth = mu + 7*mu**2 + 6*mu**3 + mu**4
    assert 16 * fourth == 49
    excess = F(3, 512) - 49 * cap - F(1, 256)
    assert excess == F(15, 32768) > F(1, 4096)
    # Alternative proof d^2 = 2 n eps, n/m <= 2, np <= 3/4.
    mu, dmax = F(3, 4), F(1, 64)
    assert 4*cap <= dmax**2 and mu / (1-dmax)**2 < 1
    assert 1 - mu*dmax >= F(3, 4) and F(1, 2) - 3*dmax >= F(1, 3)
    tail = 2 * 3**3 * mu**4 * 4**2
    assert tail == F(2187, 8) < 384
    stronger = F(3, 16) / 4 - tail * cap - F(1, 256) - F(1, 32)
    assert stronger > 0
    print(f"§14 {count} exact CDF cuts, T/256 pre-collision margin {excess} T")
    print(f"  T/32 alternative, oracle <= {tail} T^2, post-collision margin {stronger} T")


if __name__ == "__main__":
    separation()
    cutoff()
    constants()
    regret()
    print("PASS exact arithmetic")
