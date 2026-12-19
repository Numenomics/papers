"""Rational certificates. All comparisons use exact integers, not the display values."""
from fractions import Fraction as Q
from itertools import product
from math import isqrt, comb
from selector import masses, omit_index, batch, projected_masses, projected_batch


def finite():
    m = 256
    p, d = Q(1,8*m), Q(1,4*m)
    a = p*d/(1-p)
    h, l = 1+d, 1-a
    assert h*p + l*(1-p) == 1 and 0 < l < 1 < h
    D = p*d*d/2 + (1-p)*a*a/(2*(1-a))
    assert D == Q(2097151,9002796913262592)
    s = isqrt(m)
    assert s*s == m
    upper = m*D*(2+Q((1+s)**2,2))
    lower = (1-p)**m*(1-p+p*(l/h)**m-l**m)
    # Independent derivation by conditioning on how many high items arrive.
    only_low = (1-p)**(m+1)
    sole_high = comb(m+1,1)*p*(1-p)**m
    assert lower == only_low + sole_high*(l/h)**m/(m+1) - (1-p*h)**m
    assert upper < Q(873635,10**11)
    assert lower > Q(1245609,10**11)
    assert lower > Q(14257,10000)*upper
    improved = Q((m+1)*(m+2), 2)*D
    assert improved < Q(772281,10**11) < upper
    assert lower > Q(16128,10000)*improved
    assert m*(h/l-1) <= 1
    assert lower > 208*m*D
    print('PASS 257 -> 256, reverse KL at most',D)
    print('projected or proportional TV < 0.00000772281, priority TV > 0.00001245609')
    print('worst-case ratio > 1.6128, same-input ratio > 208 using log range')
    assert Q(15,16)*(1-Q(1,8)*Q(16,15)**2)==Q(193,240)>Q(4,5)
    assert 2*Q(1,16)/(1-3*Q(1,16)) < 1


def signed(vals):
    n = len(vals)
    return [(1+sum(vals)-n*t)/n for t in vals]


def tv(a,b):
    return sum(abs(x-y) for x,y in zip(a,b,strict=True))/2


def norm(c):
    return [Q(x,sum(c)) for x in c]


def rows():
    nrows = 0
    for n in range(2,6):
        alphabet = [Q(-5), Q(-1,4), Q(0), Q(1,8), Q(2)]
        for vals in product(alphabet,repeat=n):
            d = signed(vals)
            law = masses(vals)
            p = norm(law)
            assert all(x>=0 for x in p) and sum(p)==sum(d)==1
            assert p == norm([max(Q(0),x) for x in d])
            assert law==masses([x+10**10 for x in vals])
            assert tv(d,p) == sum(-v for v in d if v<0)
            for i,v in enumerate(law):
                if v:
                    assert omit_index(law,sum(law[:i])) == i
                    assert omit_index(law,sum(law[:i+1])-1) == i
            eps = [Q((2*j+1)%5-2,100) for j in range(n)]
            altered = [x+y for x,y in zip(vals,eps)]
            p2 = norm(masses(altered))
            assert tv(p,p2) <= tv(signed(altered),d) <= Q(n,4)*(max(eps)-min(eps))
            row = projected_masses(vals)
            law_proj = norm(row)
            active = [i for i in range(n) if law_proj[i]]
            t = (1 + sum(vals[i] for i in active)) / len(active)
            assert all(law_proj[i]==max(0,t-vals[i]) for i in range(n))
            assert row == projected_masses([x-10**10 for x in vals])
            assert all(y <= max(0,x) for x,y in zip(d,law_proj,strict=True))
            assert tv(d,law_proj) == tv(d,p)
            for i,v in enumerate(row):
                if v:
                    assert omit_index(row,sum(row[:i])) == i
                    assert omit_index(row,sum(row[:i+1])-1) == i
            new = norm(projected_masses(altered))
            assert tv(law_proj, new) <= Q(n,4)*(max(eps)-min(eps))
            assert sum((x-y)**2 for x,y in zip(new,law_proj,strict=True)) <= sum((x-sum(eps)/n)**2 for x in eps)
            nrows+=1
    print('PASS',nrows,'complete finite rows including ties, clipping, zero masses and rounding bounds')


class Endpoint:
    """Force an extreme integer and a fixed order. No random sampling."""
    def __init__(self,last):
        self.last=last

    def randrange(self,n):
        return n-1 if self.last else 0

    def shuffle(self,items):
        if self.last:
            items.reverse()


def block():
    for m in range(1,30):
        for k in range(1,20):
            for r in [Endpoint(False),Endpoint(True)]:
                for choose in (batch, projected_batch):
                    ids=choose([Q(i-4,9) for i in range(m+k)],spares=k,rng=r)
                    assert len(set(ids))==len(ids)==m and min(ids)>=0 and max(ids)<m+k
    print('PASS deterministic group boundaries and distinct counts')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    rows()
    block()
    finite()
    import hypercheck
    hypercheck.hypergraphs()
    hypercheck.sharp()
    hypercheck.atoms()
