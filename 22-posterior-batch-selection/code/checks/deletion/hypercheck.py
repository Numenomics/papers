"""Exact consequences of the hypergraph argument, separate from the external theorem."""
from fractions import Fraction as Q
from math import comb, factorial
from itertools import combinations


def hypergraphs():
    # Complete finite enumerations validate the normalizations independently.
    # No finite enumeration supplies the large-n theorem used in the proof.
    total = 0
    for d,n in [(2,5),(3,5),(4,6)]:
        edges=list(combinations(range(n),d))
        sizes=len(edges)
        scale=comb(n-1,d-1)
        for mask in range(1<<sizes):
            deg=[0]*n
            for i,edge in enumerate(edges):
                if mask>>i & 1:
                    for x in edge:
                        deg[x]+=1
            q=mask.bit_count()
            assert sum(deg)==d*q
            co=[scale-u for u in deg]
            assert sum(x*x for x in co)==n*scale*scale-2*d*q*scale+sum(x*x for x in deg)
            total+=1
    print('PASS',total,'complete hypergraph degree and complement identities')


def sharp():
    # Exact symbolic parameter pairs on both sides of the old cutoff.
    for y in [Q(3,2),Q(2),Q(3),Q(5),Q(16),Q(1000)]:
        delta = (y-1)*(1+y)**2/(4*y)
        lam = (y-1)/(2*y)
        assert 0<lam<Q(1,2)
        assert lam*(1+y)**2==2*delta
        assert (1+y)*(Q(1,2)-lam)==1-lam
        assert lam*y== (1+y)*lam-lam
        if y==2:
            assert delta==Q(9,8) and lam==Q(1,4)
        if y==5:
            assert delta==Q(36,5) and lam==Q(2,5)
            # Outward interval for Phi=2 exp(-2/5).
            lower=2*sum((-lam)**j/factorial(j) for j in range(16))
            upper=lower+2*lam**16/factorial(16)
            assert Q(134064009207,10**11)< lower < upper < Q(134064009208,10**11)
    print('PASS interior critical points, including delta = 36/5 > 4')
    print('1.34064009207 < Phi(36/5) < 1.34064009208 under (H1)')


def atoms():
    # Symmetric one-label event on a finite product. The log-density projection
    # upper envelope is attained by cliques on a diffuse alphabet.
    count = 0
    for n in range(2,34):
        for r in [Q(1,16),Q(1,4),Q(3,8),Q(1,2)]:
            p = r/(n+r)
            b = (1-p)**n
            assert b>=Q(1,2)
            cond = (1-p)**(n-1)
            var = p*b*b+(1-p)*(cond-b)**2
            assert var == b*b*r/n
            assert b*(1+r/n)**n == 1
            # A pure positive excess jump attains the centered event value.
            x=Q(5,3)
            assert n*p*x < x
            assert sum(comb(n,j)*p**j*(1-p)**(n-j)*max(Q(0),(j-n*p)*x)
                       for j in range(n+1))==n*p*x*b
            count+=1
    print('PASS',count,'exact finite symmetric-event moment identities')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    hypergraphs()
    sharp()
    atoms()
