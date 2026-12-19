"""Independent closed-interval proof of the crossing. Standard Python, exact rationals."""
from collections import namedtuple
from fractions import Fraction as F
from functools import cache
from math import isqrt
from pathlib import Path
import sys

S = 1 << 60
half = F(1, 2)
Point = namedtuple('Point', 'v_lo c_hi k_lo k_hi A_hi neglogq_hi q_lo q_hi D_hi')


def need(test, why):
    if not test:
        raise ArithmeticError(why)


def up(x):
    return F(-(-x * S // 1), S)


def down(x):
    return F(x * S // 1, S)


def sqrt_up(x):
    return F(isqrt(x * S**2 // 1) + 1, S)


@cache
def exp_pos(x):
    # Horner bounds for degree 22 at x/16 with 1 <= tail factor <= 2.
    need(0 <= x <= 16 and (x*S).denominator == 1, ('exp', x))
    X = int(x*S)
    low, high = S, 2*S
    for j in range(22, 0, -1):
        low = S + X*low//(16*S*j)
        high = S - (-X*high//(16*S*j))
    return F(low**16//S**15, S), F(-(-high**16//S**15), S)


def E(x, high):
    if x < 0:
        return 1 / E(-x, not high)
    return exp_pos(up(x) if high else down(x))[high]


@cache
def log_unit(x):
    need(1 <= x <= 2, ('log', x))
    u = (x-1)/(x+1)
    v, w = int(down(u*u)*S), int(up(u*u)*S)
    low, high = 0, S
    for j in range(45, 0, -2):
        low = S//j + v*low//S
        high = -(-S//j) - (-w*high//S)
    return down(2*u*low/S), up(2*u*high/S)


def L(x, high):
    x = F(x)
    need(x > 0, 'log domain')
    if x < 1:
        return -L(1/x, not high)
    n = 0
    while x >= 2:
        x /= 2
        n += 1
    return n*log_unit(F(2))[high] + log_unit(up(x) if high else down(x))[high]


@cache
def angle_coefficient(y):
    # a=t/2 decreases with y. Upper root by one-sided certification.
    target = 2*(y/(1-E(-y, True))-1)/y
    lo, hi = F(0), F(1, 3)
    for _ in range(18):
        a = (lo+hi)/2
        if E(a*y, False)-1 >= a*y*target:
            hi = a
        else:
            lo = a
    return hi


@cache
def rank(z):
    lo = -L(1-z/2, True)/z if z else half
    hi = -L(1-z/2, False)/z if z else half
    return lo, E(-lo, True), down(E(-2*hi, False)/(2-z)), up(E(-2*lo, True)/(2-z))


@cache
def curve(y, z):
    # Enclose -log p, then return only the endpoints the proof needs.
    e, f = E(y, False), E(y, True)
    d, D = L(y*f/(f-1), False), L(y*e/(e-1), True)
    if z:
        A = E(z*D, True)-1
        r, R = (E(z*d, False)-1)/(f-1), A/(e-1)
        n, N = -L(1-r, True)/z, -L(1-R, False)/z
        u = r/z
    else:
        r = R = A = F(0)
        n, N = d/(f-1), D/(e-1)
        u = n
    need(0 <= n <= N and 0 <= r <= R < 1 and d > 0, "curve")
    v = down(E(-N, False)*(1-1/y*(1-1/f)))
    c = up(D-y*u)
    k, K = down((1-R)*(1-1/e)), up((1-r)*(1-1/f))
    return Point(v, c, k, K, A, up(N+D), E(-N-D, False), E(-n-d, True), D)


def kernel(k, A, high):
    need(0 < k <= 1 and A >= 0, 'kernel')
    g = 1 + (1-k)*L(1-k, high)/k if k < 1 else 1
    j = (1+A)*L(1+A, high)/A - 1 if A else 0
    return (g+j)/(k+A)


def relative(d, z, high):
    # F_z(b_* exp(-d))/H^2, evaluated at one rational point.
    h = (E(z*d, high)-1)/z if z else d
    need(1+2*h >= 0, "relative variance sign")
    return E(-2*d, high)*(1+2*h)


def certify(l, r, a, b):
    # z in [a,b], y in [l,r].
    la, lb, ra, rb = curve(l, a), curve(l, b), curve(r, a), curve(r, b)
    v, k, K, A = lb.v_lo, lb.k_lo, ra.k_hi, rb.A_hi
    c, cmax, N = la.c_hi, ra.c_hi, ra.neglogq_hi
    qhi, qlo = la.q_hi, rb.q_lo
    # If w decreases in z, use the same corner for numerator and denominator.
    if rb.D_hi <= 1-E(-l, True):
        qhi, qlo = lb.q_hi, ra.q_lo
    w, W = down(k/qhi), up(K/qlo)
    if (2-b)*E(-r, False) >= b*(1+A):
        A = lb.A_hi   # k_y >= A_y, hence h increases in y
    n, B, h, _ = rank(a)
    H = rank(b)[3]
    need(0 < w <= W and 0 < v < 1 and 0 < h <= H and N >= n, 'box')
    cost = down(relative(N-n, a, False)*kernel(k, A, False))
    need(0 < cost <= 1 and 0 < c <= cmax, 'cost')

    def cap(bmin):
        if B >= bmin:
            return F(1)
        d = min(F(0), L(B/bmin, True))
        return min(F(1), up(relative(d, b, True)))

    # Any failure of the angle bound forces q below a single threshold.
    alpha = angle_coefficient(l)
    beta = up(alpha**2*(6*alpha+(1-3*alpha)*cap(v)/cost))
    u = b*beta*cmax
    if u >= 1:
        return False
    if cost <= beta*(1+u/(6*(1-u))+u/(3*(1-u)**2))**2:
        c = cmax   # use the full cost range without the derivative test
    x = b*beta*c
    q = up(half + 2*sqrt_up(H*beta*c)*(1+x/(6*(1-x))) - v)
    if q <= 0:
        return 'angle'
    if q >= 1:
        return False
    rho = cap(1-q)
    rhs = rho*kernel(min(F(1), up(q*W)), down(a*w*h*rho/q), True)
    return 'cost' if rhs < cost else False


def cover(l, r, a=F(0), b=half, depth=0):
    why = certify(l, r, a, b)
    if why:
        return int(why == 'angle'), int(why == 'cost')
    need(depth < 36, ('unresolved', l, r, a, b))
    if (b-a)*l > r-l:
        mid = (a+b)/2
        left = cover(l, r, a, mid, depth+1)
        right = cover(l, r, mid, b, depth+1)
    else:
        mid = (l+r)/2
        left = cover(l, mid, a, b, depth+1)
        right = cover(mid, r, a, b, depth+1)
    return tuple(i+j for i, j in zip(left, right))


def tails():
    need(E(F(13, 10), False) > F(18, 5), 'tilt cap')
    need(F(9, 16)**2/F(3, 2) < F(46, 100)**2, 'peak')
    need(F(1, 4)-F(1, 25)+F(1, 24)/8 < F(2, 9), 'small delta')
    need(F(9, 16)*(1-F(1, 36)) == F(35, 64), 'small q star')
    need(E(F(1, 32), True) < F(26, 25), 'small A')
    need(F(3, 64)/(6*F(26, 25)) > 2*F(2, 9)**2*F(4, 7)/8, 'small cost')
    need(F(2, 9)*(F(16, 9)/8)**2*half**3 < F(1, 100), 'small angle')
    need(F(2, 9)*(1+F(1, 594))**2 < (half-F(1, 48))**2, 'small margin')
    need(8000*E(F(4), True) < E(F(16), False)-1, 'large p star')
    need(F(999, 1000)*F(15, 16) > F(936, 1000), 'large gap')
    s2 = (F(13, 10)/F(999, 1000))**2 * F(64, 1000)*(1+F(39, 160))
    need(s2/2 < F(9, 100), 'large angle')
    need(4*F(46, 100)**2*s2*(1+F(9, 546))**2 < F(436, 1000)**2, 'large margin')


def main():
    tails()
    lines = ['Analytic tail constants passed.', 'Full reciprocal-rank interval [0, 1/2].']
    l = F(1, 8)
    total = 0
    while l < 16:
        i, j = cover(l, 2*l)
        lines.append(f'[{l}, {2*l}] angle {i}, cost {j}')
        total += i+j
        l *= 2
    need(l == 16, 'cover')
    lines.append(f'PASS. {total} closed boxes, {2*total-7} tests with parents, no q splits.')
    output = '\n'.join(lines) + '\n'
    path = Path(__file__).with_name('checks.txt')
    if sys.argv[1:] == ['--write']:
        path.write_text(output)
    else:
        need(len(sys.argv) == 1, 'use no arguments or --write')
        need(path.read_text() == output, 'saved check differs')
    print(output, end='')


if __name__ == '__main__':
    main()
