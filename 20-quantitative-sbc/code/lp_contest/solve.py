"""Find numerical witnesses, with exact verification left to check.py."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import json
from scipy.optimize import linprog
from tables import CASES, M, experiment


def solve(rows, lo):
    mat, rhs = [], []
    for loss, _, law in rows:
        prob = list(map(float,law))
        mat.extend([prob+[-1], [-p for p in prob]+[0]])
        rhs.extend([float(loss),-float(loss)])
    sol = linprog([0]*(M+1)+[1],A_ub=mat,b_ub=rhs,bounds=[(lo,1)]*(M+1)+[(0,1)],
                  options={'primal_feasibility_tolerance':1e-9, 'dual_feasibility_tolerance':1e-9})
    if not sol.success:
        raise RuntimeError(sol.message)
    w = sol.ineqlin.marginals
    dual = {k: round((w[2*k+1]-w[2*k])*10**9) for k in CASES if abs(w[2*k+1]-w[2*k])>1e-9}
    score = [round(x*10**9) for x in sol.x[:-1]]
    print(lo, sol.fun, dual,score[:15])
    return {'dual':dual,'score':score}

if __name__ == '__main__':
    rows=experiment()
    data={lo:solve(rows,lo) for lo in (0,-1)}
    with open('certificate.json','w') as f:
        json.dump(data, f, indent=2)
        f.write('\n')
