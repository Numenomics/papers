"""Exact certificates for the one-truth TV experiments and the CDF lower score."""
from fractions import Fraction as F
import json
from math import comb, factorial, prod, sqrt
from pathlib import Path
from tables import CASES, H, J, L, M, N, experiment, model

HERE = Path(__file__).resolve().parent


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def cross_check_law(k,law):
    # Directly sample a size-biased truth, and then n distinct remaining labels.
    for b,a in enumerate(law):
        ordinary=(J-k)*comb(k,b)*comb(J-k-1,N-b) if b<=N else 0
        high=(H+1)*k*comb(k-1,b-1)*comb(J-k,N-b+1) if b and k else 0
        assert F(ordinary+high, (J+H*k)*comb(J-1,N))==a


def iid_bag_bias(k):
    # Enumerate proposal counts in E[(W-M_n)_+] minus TV.
    num=0
    z=J+k*H
    for b in range(N+1):
        for a in range(N-b+1):
            c=N-a-b
            ways=comb(N,b)*comb(N-b,a)*k**b*(L-J)**a*(J-k)**c
            sm=b*(H+1)+c
            num+=ways*((J-k)*max(0,N-sm)+k*(N*(H+1)-sm))
    return F(num, (L**N)*N*z)-model(k)[0]


def verify(rows,lo,item):
    # For all scores in the box, optimal worst honest excess >= this dual value.
    w={int(i):v for i,v in item['dual'].items()}
    assert set(w).issubset(CASES)
    adj=[sum(v*rows[i][2][b] for i,v in w.items()) for b in range(M+1)]
    lower=(sum(min(lo*a,a) for a in adj)-sum(v*rows[i][0] for i,v in w.items()))/sum(max(0,v) for v in w.values())
    # Mix the rounded numerical witness with a constant score of one.
    raw=[F(x,10**9) for x in item['score']]
    assert len(raw)==M+1 and all(lo<=x<=1 for x in raw)
    eps=F(1,10**8)
    t=[(1-eps)*x+eps for x in raw]
    biases=[dot(law,t)-loss for loss,_,law in rows]
    upper=max(biases)
    assert min(biases)>=0 and lower<=upper<lower+F(2,10**8)
    loss,_,p=rows[100]
    mu=dot(p,t)
    sd=sqrt(dot(p,[x*x for x in t])-mu*mu)
    print("range",lo,1,"certified bounds (display rounded)",f"{float(lower):.11f} {float(upper):.11f}","SD at 100",f"{sd:.9f}")
    # Show that a false premise can cause under-reporting, within a broader moment class.
    loss,second,p=model(400)
    print("outside count range k=400: TV, E(T), E(W^2)", *(f"{float(x):.9f}" for x in (loss,dot(p,t),second)))
    assert dot(p,t)<loss and second<2
    return lower, upper


def finite():
    rows=experiment()
    for k,(_,_,law) in enumerate(rows):
        cross_check_law(k,law)
    worst=max(r[1] for r in rows)
    print("number of cases, max E(W^2), iid bag excess at k=100",len(rows),worst,f"{float(iid_bag_bias(100)):.9f}")
    assert worst<2
    cert=json.loads((HERE/'certificate.json').read_text())
    lb,ub=verify(rows,0,cert['0'])
    lb2,ub2=verify(rows,-1,cert['-1'])
    assert lb>F(52819,10**7) and ub2<F(40217,10**7) and lb>ub2
    print("signed relative reduction at least", f"{float(1-ub2/lb):.8f}")


def collisions():
    # Conditional on no collision, each fresh query has a deterministic hazard.
    h, arity = 65536, 16
    for j in (32,64,128,256):
        hit=1-prod(F(h-arity*i,h-i) for i in range(1,j))
        assert hit<=F(j*(j-1)*(arity-1),2*(h-j))
        print("image queries and collision probability",j,f"{float(hit):.9f}")
    assert hit>F(999,1000)
    # Exhaust a small asymmetric adaptive rule. Choosing labels by row
    # value and repeating a previous query cannot create extra fresh bits.
    from itertools import combinations, permutations
    h=6
    collisions_seen=total=0
    for active in combinations(range(h),3):
        for f in set(permutations(active*2)):
            labels=[0]
            for _ in range(2):
                unseen=sorted(set(range(h))-set(labels))
                labels.append(unseen[(7*f[labels[-1]]+f[0])%len(unseen)])
            collisions_seen+=len({f[j] for j in labels})<3
            total+=1
    assert F(collisions_seen,total)==1-prod(F(h-2*i,h-i) for i in range(1,3))
    print("small adaptive collision experiment",collisions_seen,total)


def cone():
    x=[F(0),F(3,5),F(1),F(7,5),F(2)]
    w=[884,-3875,5082,-2375,284]
    assert [dot(w,[t**j for t in x]) for j in range(5)]==[0,0,168,0,0]
    assert dot(w,[t**5 for t in x])>0
    assert w[4]*x[4]**6 > -w[1]*x[1]**6-w[3]*x[3]**6
    # Lower bound for -sum_i w_i e^xi max(1,xi) / sum_{w_i>0} w_i e^xi.
    e=[sum(t**k/factorial(k) for k in range(27)) for t in x]
    hi=[a+t**27/factorial(27)/(1-t/28) for a,t in zip(e,x)]
    num=-sum(v*max(1,t)*(b if v>0 else a) for t,v,a,b in zip(x,w,e,hi))
    den=sum(v*b for v,b in zip(w,hi) if v>0)
    assert num/den>F(9817096,10**8)
    print("asymptotic nonnegative excess / d, rigorous lower endpoint (display rounded)",f"{float(num/den):.12f}")
    for n,h in [(64,4),(256,8),(1024,16)]:
        d=F(h,n+h)
        value=[]
        price=[]
        for t in x:
            p=t/(n-1+t)
            q=(1-d)*p
            z=1-d+q*h
            assert (1-d-q+q*(1+h)**2)/z**2 < 2
            g=max(d*z,q*(1+h-z))
            mul=(1+t/(n-1))**(n+1)
            value.append(mul*g)
            price.append(mul*z)
        b=-dot(value,w)/dot(price,[max(v,0) for v in w])
        assert b/d > F(8,100)
        print("n, H, finite lower excess / d",n,h,f"{float(b/d):.9f}")


def cdf():
    # Integrate each possible truth step exactly between successive F cuts.
    from itertools import combinations_with_replacement
    count=0
    for n in range(1,6):
        a=[F(2*i+1,2*n) for i in range(n)]
        for p in combinations_with_replacement([F(i,6) for i in range(7)],n):
            u=(F(0),)+p+(F(1),)
            exact=sum(((u[j+1]-F(j,n))**3-(u[j]-F(j,n))**3)/3 for j in range(n+1))
            mean=sum((u[j+1]-u[j])*((F(j,n)-F(1,2))**2+F(1,12)) for j in range(n+1))
            for t in (F(-1,2),F(1,6),F(1),F(3,2)):
                low=t*(mean-(2+t)/12)+(1-t)**2/(12*n*n)
                residual=sum((y-r-t*(F(1,2)-r))**2 for r,y in zip(a,p))/n
                assert exact-low==residual>=0
                count+=1
    print("exact CDF decompositions with ties",count)
    # Opposite conditional branch means, both marginals nevertheless stationary.
    assert sum(F(x*(1-x),2) for x in (0,1)) == 0 < F(1,4)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active")
    collisions()
    cone()
    finite()
    cdf()
