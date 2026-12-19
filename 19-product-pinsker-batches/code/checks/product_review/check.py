"""Exact checks for the report. The optional cover reuses the supplied proof."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from runpy import run_path
import sys


def verify(test, message):
    if not test:
        raise ArithmeticError(message)
    print("PASS", message)


# The first inequality of (9) fails without the branch hypothesis.
r, high, low = F(4, 5), F(1001, 1000), F(249, 250)
p, q = 1 - r**2, 1 - (r * high)**2
verify(r*high + (1-r)*low == 1 and low*high < 1 < high and q < p < F(1, 2),
       "The optimal event is the complement of two high observations.")
verify((1-r) + r*(1-r)**2 - F(3, 5)**3 == F(2, 125),
       "The direct second moment misses by 2/125.")
a, b = F(774596, 10**6), F(632456, 10**6)
h, H, l = F(1000249, 10**6), F(1000250, 10**6), F(998998, 10**6)
verify(a**2 < F(3, 5) and b**2 > F(2, 5) and h**4 < high < H**4 and l**4 < low,
       "Directed square and fourth root bounds for t = 1/2.")
rhs = a*(4*h+l)/5 - b*2*(H-l)/5
verify(rhs > 0 and p*q < rhs**8, "Strict violation of unguarded (9).")
verify(1 + F(1, 8)/(1-F(1, 12)) < F(8, 7) and F(2, 249) < F(11, 105),
       "The tilt can occur with budget exceeding the example's cost.")

# (21) after cancelling t, j and the powers of L. Coefficients only.
r, s, m = F(1, 5), F(2, 5), 3
p, q = (1-r)**m, (1-s)**m
inverse_odds = r*(1-s)/(s*(1-r))
slope = (1-r)**(m-1)*(q/p)/(1-inverse_odds)
verify(slope == q*s/(s-r) == F(54, 125) and p*p != 1,
       "Fixed-r cost slope equals 54/125. The printed product fails at p = p_B.")

if sys.argv[1:] == ["--cover"]:
    source = Path(__file__).resolve().parents[1] / "crossing" / "check.py"
    verify(sha256(source.read_bytes()).hexdigest() ==
           "a8fecdb874c15c11bacd3ab3531723731c472352e3e6144c30310041aa2ad174",
           "The supplied checker matches the reviewed version.")
    cert = run_path(str(source))
    unit = cert["S"] // 128
    counts, depths = zip(*(cert["prove"](unit << i, unit << (i+1)) for i in range(11)))
    print("Accepted leaves by strip", counts)
    verify((sum(counts), 2*sum(counts)-11, max(depths)) == (10925, 21839, 22),
           "Supplied cover replayed with 10925 leaves, 21839 tests and depth 22.")
