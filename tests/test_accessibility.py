import numpy as np
import pytest
from youth_housing.accessibility import access_bounds, access_interp, sharing_gain_bounds
from youth_housing.analysis import evaluate

P=np.array([.1,.25,.5,.75,.9])
Q=np.array([20000,25000,30000,40000,50000])


@pytest.mark.parametrize("x,bounds,point",[(35000,(.25,.5),.375),(55000,(0,.1),None),(15000,(.9,1),None),(30000,(.5,.75),.5)])
def test_examples(x,bounds,point):
    assert access_bounds(x,P,Q) == pytest.approx(bounds)
    if point is None:
        assert np.isnan(access_interp(x,P,Q))
    else:
        assert access_interp(x,P,Q) == pytest.approx(point)


def test_discrete_distribution_independently_contains_atoms_and_gains():
    values=np.array([100,200,300,400,500,600,700])
    mass=np.array([.1,.15,.25,.1,.15,.15,.1])
    cdf=np.cumsum(mass)
    q=values[np.searchsorted(cdf,P,side="left")]
    thresholds=np.r_[50,values,values+1,800]
    for x in thresholds:
        exact=mass[values>=x].sum()
        lo,hi=access_bounds(x,P,q)
        assert lo-1e-12 <= exact <= hi+1e-12
        for y in thresholds:
            delta=mass[values>=y].sum()-exact
            lo,hi=sharing_gain_bounds(x,y,P,q)
            assert lo-1e-12 <= delta <= hi+1e-12


def test_tolerance_duplicate_knots_and_signed_gains():
    for x in np.r_[Q,Q+.5,Q+1]:
        lo,hi=access_bounds(x,P,Q)
        wide_lo,wide_hi=access_bounds(x,P,Q,1)
        assert wide_lo<=lo and wide_hi>=hi
    duplicate=np.array([20000,25000,30000,30000,50000])
    assert np.isnan(access_interp(30000,P,duplicate))
    assert access_bounds(30000,P,duplicate)==pytest.approx((.5,.75))
    assert sharing_gain_bounds(30000,30000,P,Q)==(0,0)
    lo,hi=sharing_gain_bounds(40000,25000,P,Q)
    assert sharing_gain_bounds(25000,40000,P,Q)==(-hi,-lo)


def test_vectorized_matches_scalar_and_monotonicity():
    x=np.arange(10000,60000,123.)
    lo,hi,point=evaluate(x,P,Q,1.)
    for i,threshold in enumerate(x):
        assert (lo[i],hi[i])==pytest.approx(access_bounds(threshold,P,Q,1))
        if np.isfinite(point[i]):
            assert point[i]==pytest.approx(access_interp(threshold,P,Q))
            assert lo[i]-1e-12<=point[i]<=hi[i]+1e-12
    assert np.all(np.diff(lo)<=1e-12)
    assert np.all(np.diff(hi)<=1e-12)


@pytest.mark.parametrize("p,q,eps",[(P,Q[::-1],0),(P,Q,np.nan),([.5,.1],[10,20],0),(P,Q,-1),(P,Q*0,0)])
def test_invalid(p,q,eps):
    with pytest.raises(ValueError):
        access_bounds(30000,p,q,eps)
