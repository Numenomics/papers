"""Integer interval proof of the two-variable crossing test in README.md."""
from functools import lru_cache
from math import isqrt, factorial
from fractions import Fraction as F
from pathlib import Path
import sys

# All function arguments are scaled by S unless stated. Lowercase product
# and division round down. The versions with capital initials round up.
S = 2**80


def need(test, message):
    if not test:
        raise AssertionError(message)


def ceil(a, b):
    return -(-a // b)


def mul(a, b):
    return a*b//S


def Mul(a, b):
    return ceil(a*b, S)


def div(a, b):
    return a*S//b


def Div(a, b):
    return ceil(a*S, b)


@lru_cache(12000)
def exp(u):
    need(0 <= u <= 16*S, "exp argument")
    a = b = x = y = S
    for i in range(1, 26):
        a = a*u//(16*i*S)
        b = ceil(b*u, 16*i*S)
        x += a
        y += b
    y += 2*ceil(b*u, 16*26*S)
    for _ in range(4):
        x, y = mul(x, x), Mul(y, y)
    return x, y


@lru_cache(12000)
def log(u):
    need(u >= S, "log argument")
    a = b = u
    for _ in range(5):
        a, b = isqrt(a*S), isqrt(b*S)+1
    a, b = div(a-S, a+S), Div(b-S, b+S)
    need(4*b <= S, "log reduction")
    aa, bb = mul(a, a), Mul(b, b)
    x = y = 0
    for i in range(1, 42, 2):
        x += a//i
        y += ceil(b, i)
        a, b = mul(a, aa), Mul(b, bb)
    return 64*x, 64*(y+2*b)


def neglog(p):
    return log(div(S, p))[0], log(Div(S, p))[1]


@lru_cache(12000)
def h(k, A):
    need(0 < k <= S and A >= 0, "h domain")
    x = y = S
    if k < S:
        lo, hi = neglog(S-k)
        x -= ceil((S-k)*hi, k)
        y -= (S-k)*lo//k
    if A:
        lo, hi = log(S+A)
        x += (S+A)*lo//A-S
        y += ceil((S+A)*hi, A)-S
    return div(x, k+A), Div(y, k+A)


@lru_cache(12000)
def odds(y):
    el, eh = exp(y)
    dl = S-Div(S, el)
    dh = S-div(S, eh)
    ml, mh = div(y, dh), Div(y, dl)
    D0, D1 = log(ml)[0], log(mh)[1]
    # phi(x) = T_exact. A lower Taylor bound above T proves an upper root.
    T = Div(2*(mh-S), y)
    X = ceil(y,3)
    x0 = 0
    for _ in range(17):
        x = (X+x0)//2
        series = S
        for i in range(10,0,-1):
            series = S+x*series//(S*(i+1))
        if series >= T:
            X = x
        else:
            x0 = x
    u = Mul(X, T)
    factor = Div(u, S+u)
    return el, eh, dl, dh, ml, mh, D0, D1, factor


@lru_cache(128)
def peak(z):
    """Lower -log b*, upper b*, lower and upper H squared."""
    if z:
        a, b = neglog(S-z//2)[0], neglog(S-ceil(z,2))[1]
        a, b = div(a,z), Div(b,z)
    else:
        a = b = S//2
    bl, bh = div(S, exp(b)[1]), Div(S, exp(a)[0])
    return a, bh, bl*bl//(2*S-z), ceil(bh*bh, 2*S-z)


@lru_cache(12000)
def star(y, z):
    """Lower v, upper c, lower k*, upper A*, -log p* bounds, upper -log q*."""
    el, eh, dl, dh, ml, mh, D0, D1, _ = odds(y)
    if z:
        A0, A1 = exp(mul(z, D0))[0]-S, exp(Mul(z, D1))[1]-S
        rl, rh = div(A0, eh-S), Div(A1, el-S)
        a, b = div(neglog(S-rl)[0],z), Div(neglog(S-rh)[1],z)
        C = D1-y*rl//z
    else:
        A0 = A1 = rl = rh = 0
        a, b = div(D0, eh-S), Div(D1, el-S)
        C = D1-mul(y, a)
    v = mul(div(S,exp(b)[1]), S-Div(S,ml))
    return v, C, mul(S-rh,dl), A1, a, b, b+D1


def box(l, r, a, b):
    """Try a whole rectangle [l,r] x [a,b] of y and reciprocal rank."""
    v, _, k0, _, _, p1, _ = star(l,b)
    C = star(r,a)[1]
    _, _, _, A1, _, _, q1 = star(r,b)
    low_peak, B, H0, _ = peak(a)
    _, _, _, H1 = peak(b)
    factor = odds(l)[8]
    angle = min(ceil(2*S,9), Div(Mul(factor,factor),l-odds(l)[3]))
    need(0 < angle <= S and C > 0 and k0 > 0, "invalid corner bounds")
    u = Mul(angle,C)
    j = Mul(b,u)
    if j >= S:
        return False
    corr = S+Div(j,6*(S-j))
    Q = S//2-v+Mul(2*(isqrt(H1*u)+1),corr)
    if Q <= 0:
        return True
    wl = mul(l,exp(mul(S-b,star(r,a)[4]))[0])
    wh = Mul(r,exp(Mul(S-a,p1))[1])
    d = max(0, q1-low_peak)
    rel = div(S+2*d+mul(a,mul(d,d)),exp(2*d)[1])
    left = mul(rel,h(k0,A1)[0])
    k = min(S,Mul(wh,Q))
    f = S
    if S-Q > B:
        loss = S-Q-B
        f -= div(mul(loss,loss),H1)
    need(0 < wl <= wh and 0 <= f <= S and 0 < H0 <= H1, "invalid box bounds")
    # First replace the normalized variance by f in both places.
    A = div(mul(mul(a,wl),mul(H0,f)),Q)
    right = Mul(f,h(k,A)[1])
    return right < left


def prove(l, r, m=2, n=None, depth=0):
    a,b = (S//n if n else 0),ceil(S,m)
    need(0 <= a <= b <= S//2, "rank bounds")
    if box(l,r,a,b):
        return 1,depth
    need(depth < 36, ("unproved box",tuple(F(j,S) for j in (l,r,a,b))))
    if m == n or (r-l)*S > (b-a)*l:
        mid = (l+r)//2
        need(l < mid < r, "odds split")
        u,d = prove(l,mid,m,n,depth+1)
        v,e = prove(mid,r,m,n,depth+1)
    else:
        mid = 2*S//(a+b)
        need(m <= mid and (n is None or mid < n), "rank split")
        u,d = prove(l,r,m,mid,depth+1)
        v,e = prove(l,r,mid+1,n,depth+1)
    return u+v,max(d,e)


def controls():
    need(F(1,5)+F(4,5)*F(1,5)**2-F(3,5)**3 == F(2,125), "projection branch")
    need(F(9,16)**2/F(3,2) < F(46,100)**2, "peak")
    need(F(9,16)*(1-F(1,256)) > F(555,1000), "small q star")
    need(exp(S//512)[1] < S*101//100, "small A star")
    need(F(4,100)/(6*F(101,100)) > F(1,256), "small h")
    need(exp(16*S)[0]-S > 8000*exp(4*S)[1], "large mr")
    need(F(999,1000)*F(15,16) > F(936,1000), "large v")
    need(exp(3*S)[0] > 17*S, "log 17")
    for u, margin in [(F(1,18*128**2), F(15,1000)), (F(1,5), F(436,1000))]:
        j = u/2
        need(j < 1 and 4*F(46,100)**2*u*(1+j/(6*(1-j)))**2 < margin**2, "tail crossing")
    need(sum(F(3,4)**i/factorial(i) for i in range(4)) > 2, "concavity margin")
    need(exp(13*S//10)[0]*10 > 36*S and exp(ceil(13*S,10))[1] < 4*S,
         "tilt cap")
    need(2 < F(6,5)**4, "positive comparison bracket")
    # Singular and tie cases of H = alpha - E min(alpha exp(X),1).
    alpha = F(2,3)
    Q = (F(1,2),F(1,4),F(1,4),F(0))
    P = (F(1,8),F(3,8),F(7,16),F(1,16))
    H = sum(max(alpha*p-q,0) for q,p in zip(Q,P))
    need(H == alpha-sum(min(q,alpha*p) for q,p in zip(Q,P)) == F(1,12), "singular test")
    need(H-sum(max(alpha*p-q,0) for q,p in zip(Q,P) if q) == F(1,24), "omitted mass")
    # Identity after cancelling E X in the KL residual. L = exp(zD).
    for E in (F(2),F(4),F(7)):
        for L in (F(11,10),F(6,5),F(5,4)):
            y = L*(1-1/E)/alpha
            r = (L-1)/(E-1)
            s = r*E/L
            need(1-r == L*(1-s) and L-L/E == y*alpha, "formal levels")
            for labels in ((0,0,1,1),(0,1,1,1)):
                u = sum(q*i for q,i in zip(Q,labels))
                b = sum(p*i for p,i in zip(P,labels))
                need(alpha*b-u == H, "threshold tie")
                R = sum(p*L/E**i for p,i in zip(P,labels))-1+y*u
                need(R == y*((alpha*s-r)-H+r), "test remainder")


def main():
    controls()
    results = [prove((S//128)<<i, (S//64)<<i) for i in range(11)]
    counts = [n for n,_ in results]
    total = sum(counts)
    report = (
        "PASS. Projection branch, two tails, concavity and tilt constants.\n"
        "PASS. 18 formal residual identities including a tie and P-only mass.\n"
        "Integer interval arithmetic in units of 2^-80.\n"
        "Cover of y in [1/128,16], reciprocal ranks 1/m (m >= 2) and zero.\n"
        f"Leaves by successive doubling interval: {counts}\n"
        f"{total} leaves, {2*total-11} box tests, maximum depth {max(d for _,d in results)}.\n"
        "PASS. Cost condition implies strict crossing, with q eliminated analytically.\n"
    )
    path = Path(__file__).with_name("checks.txt")
    if sys.argv[1:] == ["--write"]:
        path.write_text(report)
    else:
        need(len(sys.argv)==1, "use no arguments or --write")
        need(report == path.read_text(), "transcript mismatch")
    print(report,end="")


if __name__ == "__main__":
    main()
