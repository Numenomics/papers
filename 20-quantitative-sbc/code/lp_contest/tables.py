"""Finite unknown-support experiment. No call to the original evidence code."""
from fractions import Fraction as F
from math import comb

N, J, H = 64, 6400, 4
M = N + 1
L = J + J * H // N
CASES = range(2 * J // N + 1)


def model(k):
    z = J + H*k
    loss = max(F(L-J,L), F(k*(H+1),z) - F(k,L))
    second = F(L*(J+k*(H*H+2*H)), z*z)
    den = comb(J,M)*M*z
    law = [F(comb(k,b)*comb(J-k,M-b)*(M+H*b)*J,den) for b in range(M+1)]
    assert sum(law)==1
    return loss, second, law


def experiment():
    return [model(k) for k in CASES]
