"""Finite audit of the selection mechanism, risk identity and failure cases."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product, permutations
from math import comb, factorial, prod

from protect import eligible, select


def law(weights, m):
    """Explore every possible sequence of the supplied integer decisions."""
    n = len(weights)
    possible = eligible(weights, m)
    widths = [len(possible), *range(n-1, n-m, -1), m]
    results = defaultdict(F)
    denom = prod(widths)
    for choices in product(*(range(v) for v in widths)):
        calls = iter(zip(widths, choices, strict=True))
        def below(n):
            required, value = next(calls)
            assert n == required
            return value
        out = select(weights, m, below)
        assert next(calls, None) is None
        assert len(set(out)) == len(out) == m
        results[out] += F(1,denom)
    assert sum(results.values()) == 1
    base = F(factorial(n-m),factorial(n))
    for pick in permutations(range(n),m):
        # For a given subset, a protected point must land within it.
        ratio = F(n,m)*F(len(set(pick).intersection(possible)),len(possible))
        assert results.get(pick,0) == base*ratio
    return results, denom


def count_law(m,k,a):
    # Truth label available. Condition on total highs, then choose the other m-1.
    n=m+k
    states=[F(0)]*(m+1)
    for high in range(n+1):
        pool=comb(n,high)*a**high*(1-a)**(n-high)
        if not high:
            states[0]=pool
        else:
            for j in range(1,m+1):
                states[j]+=pool*F(comb(high-1,j-1)*comb(n-high,m-j),comb(n-1,m-1))
    assert sum(states)==1
    return states


def binom(m,a):
    return [comb(m,j)*a**j*(1-a)**(m-j) for j in range(m+1)]


def tv(q,p):
    return sum(abs(x-y) for x,y in zip(q,p,strict=True))/2


def check():
    cases=paths=0
    for m,k in ((1,1),(2,1),(2,2),(3,1),(3,2),(4,1)):
        for log in product((F(-2),F(1,4),F(1,3)),repeat=m+k):
            assert eligible(log,m)==eligible([x+100 for x in log],m)
            distribution, count=law(log,m)
            paths+=count
            cases+=1
            base=F(factorial(k),factorial(m+k))
            # Include missing tuples at zero probability.
            assert 1-sum(min(base,p) for p in distribution.values())<=F(k,m+k)
            if len(eligible(log,m))==1:
                assert 1-sum(min(base,p) for p in distribution.values())==F(k,m+k)
    assert eligible([1,0,3,3],2)==(2,3)
    assert eligible([0,1,1,1],2)==(0,1,2,3)
    assert eligible([0]+[F(1,2)]*16,16)==tuple(range(17))
    print("PASS",cases,"pools,",paths,"integer-choice paths. All ordered masses and TV bounds.")
    nlaw=nenvelope=0
    for m,k in product(range(2,19),range(1,6)):
        rho=F(k,m)
        for a,b in [(F(1,5*m),F(3,5*m)), (F(1,3),F(1,2)),
                    (F(1,20*m),F(1,19*m)),(F(3,7),F(8,9))]:
            q,p=binom(m,a),binom(m,b)
            g=count_law(m,k,a)
            assert g[0]==(1-a)**(m+k)
            assert all(x<=(1+rho)*y for x,y in zip(g,q,strict=True))
            assert tv(q,g)<=F(k,m+k)
            penalty=1-(1-a)**k
            unsafe=penalty*q[0]*(p[0]>(1-penalty)*q[0])
            unsafe+=rho*sum(x for x,y in zip(q[1:],p[1:],strict=True) if y<(1+rho)*x)
            assert tv(g,p)<=tv(q,p)-q[0]*penalty+unsafe
            assert tv(g,p)>=g[0]-p[0]
            if p[0]<=g[0] and p[1]>=(1+rho)*q[1]:
                assert tv(g,p)==g[0]-p[0]
                nenvelope+=1
            # The sensitivity in (10), after eliminating both exponentials.
            inv_odds=a*(1-b)/(b*(1-a))
            assert (1-a)**(m-1)*((1-b)/(1-a))**m/(1-inv_odds)==(1-b)**m*b/(b-a)
            nlaw+=1
    print("PASS",nlaw,"exact count laws, slope and risk bounds.",nenvelope,"attain the availability gap.")
    # Example with separation log(1.05) < 1/2 = (1/16)^(1/4).
    # At a=1/2 the actual rule is uniform, and protecting a unique maximum on
    # a well-separated two-cell law always yields all available high information.
    assert eligible([0]*16+[F(1,20)],16)==tuple(range(17))
    q,p=binom(16,F(1,2)),binom(16,F(21,41))
    gap=tv(q,p)
    assert F(38,1000)<gap<F(39,1000)
    # Naively preserving an exact maximum with infinitesimal but strict gaps:
    # if the high cell occurs once in expectation, even a tiny tilt moves this event.
    base=F(15,16)**16/F(16)
    assert base>F(22,1000)
    print("PASS adverse inputs. Narrow ratio produces TV in (0.038,0.039). Strict maximum has a nonzero flat-limit error.")


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    check()
