"""Reference LP for interval-valued weak quantiles, conditional on mixture compatibility.
All inputs use one earnings scale. Cells partition the real line (or positive support).
No means, interpolation, or empirical validation is implied. Requires NumPy and SciPy.
"""
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog


def bounds(aggregate, groups, weight_bounds, s, a, positive_support=True):
    """Quantile triples (p, lower, upper); return sharp signed gain endpoints.
    groups: sequence of lists of triples. weight_bounds: (lower, upper) per group.
    Raises ValueError for invalid inputs or an infeasible information set.
    Numerical LP, not exact-arithmetic certification of its optimal values.
    """
    s, a = Fraction(str(s)), Fraction(str(a))
    sets = [aggregate, *groups]
    sets = [[(float(p), Fraction(str(l)), Fraction(str(u))) for p,l,u in q] for q in sets]
    k = len(groups)
    if k < 1 or len(weight_bounds) != k:
        raise ValueError('Group/weight mismatch')
    for q in sets:
        if any(not (0 < p < 1 and l <= u) for p,l,u in q):
            raise ValueError('Invalid quantile triple')
    if any(not (0 <= l <= u <= 1) for l,u in weight_bounds):
        raise ValueError('Invalid weight bounds')
    b = sorted({s,a,*[x for q in sets for _,l,u in q for x in (l,u)], *([Fraction(0)] if positive_support else [])})
    # Odd indices are singleton breakpoints, even indices are open intervals.
    ix = {x: 2*i+1 for i,x in enumerate(b)}
    cells = np.arange(2*len(b)+1)
    if positive_support:
        cells = cells[cells > ix[Fraction(0)]]
    n = len(cells)
    A, B = [], []
    def add(row, rhs):
        A.append(row.reshape(-1)); B.append(rhs)
    for g, (lo, hi) in enumerate(weight_bounds):
        w = np.zeros((k,n)); w[g,:] = 1
        add(w,hi); add(-w,-lo)
    for j,q in enumerate(sets):
        active = np.ones(k) if j == 0 else np.eye(k)[j-1]
        for p,l,u in q:
            # joint mass below l <= p * group mass; joint mass <=u >= p * group mass
            add(active[:,None]*((cells < ix[l]).astype(float)-p),0)
            add(active[:,None]*(p-(cells <= ix[u]).astype(float)),0)
    c = np.tile(((cells < ix[a]).astype(float)-(cells < ix[s]).astype(float)), k)
    args = dict(A_ub=np.asarray(A), b_ub=np.asarray(B), A_eq=np.ones((1,k*n)), b_eq=[1],bounds=(0,None),method='highs')
    lo = linprog(c,**args); hi = linprog(-c,**args)
    if not (lo.success and hi.success):
        raise ValueError(f'LP not solved: {lo.message}; {hi.message}')
    return float(lo.fun),float(-hi.fun)


def demo():
    p = [.1,.25,.5,.75,.9]
    def q(v,eps=Fraction(1,2)):
        return [(pi,Fraction(x)-eps,Fraction(x)+eps) for pi,x in zip(p,v)]
    agg=q([24871,32091,40361,50771,65069])
    male=q([25196,33664,42105,53117,68706])
    female=q([24444,30500,37808,47241,59406])
    s=Fraction(25900-2570)*1000/734
    a=Fraction(30700-2570)*1000/734
    w=153.2/379.9
    w_hi_precision=153.1977/379.9065
    wl,wu=153.15/379.9,153.25/379.9
    print('Gross thresholds',float(s),float(a))
    print('Aggregate only',bounds(agg,[[]],[(1,1)],s,a))
    print('Subgroups only',bounds([], [male,female],[(1-w,1-w),(w,w)],s,a))
    print('Joint fixed displayed weights',bounds(agg,[male,female],[(1-w,1-w),(w,w)],s,a))
    print('Joint fixed higher precision weights',bounds(agg,[male,female],[(1-w_hi_precision,1-w_hi_precision),(w_hi_precision,w_hi_precision)],s,a))
    print('Joint interval weights',bounds(agg,[male,female],[(1-wu,1-wl),(wl,wu)],s,a))
    # Endpoint regression: singleton at lower threshold counted, upper excluded.
    assert np.allclose(bounds([(0.5,10,10)],[[]],[(1,1)],10,10),(0,0))
    # All mass on positive support. A weak median at 10 implies at least half <=10.
    assert np.allclose(bounds([(0.5,10,10)],[[]],[(1,1)],0,11),(.5,1))
    assert np.allclose(bounds([(0.5,10,10)],[[]],[(1,1)],11,0),(-1,-.5))
    assert np.allclose(bounds(agg,[male,female],[(1-w,1-w),(w,w)],s,a)[0],.25*w)
    print('Basic regression tests passed.')

if __name__=='__main__':
    demo()
