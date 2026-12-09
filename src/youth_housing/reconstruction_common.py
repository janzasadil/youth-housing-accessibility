"""Supported payroll inversion and common sharp/model comparison metrics."""
from fractions import Fraction as Q
from types import SimpleNamespace
from functools import lru_cache

import numpy as np

from .decomposition import accessibility
from .panel_payroll import parameters,model_net
from .reconstruction import minimax


@lru_cache(maxsize=7)
def payroll(year):
    rules=parameters().query('year==@year')
    slope=float(sum((r.month_end-r.month_start+1)*r.slope/12 for r in rules.itertuples()))
    credit=float(sum((r.month_end-r.month_start+1)*r.monthly_credit/12 for r in rules.itertuples()))
    lo,hi=float(rules.domain_min.max()),float(rules.domain_max.min())
    return slope,credit,lo,hi,float(model_net(lo,year)),float(model_net(hi,year))


def invert_net(net,year):
    slope,credit,lo,hi,nlo,nhi=payroll(year)
    supported=nlo<=net<=nhi
    if net==nlo:return lo,True
    if net==nhi:return hi,True
    return (net-credit)/slope if supported else np.nan,supported


def sharp(engine,cost,tau,identity=False):
    result=accessibility(engine,cost,tau)
    if identity:result.update(gain_lo=Q(0),gain_hi=Q(0),gain_width=Q(0))
    return result


def sharp_gross(engine,slo,shi,alo,ahi,identity=False):
    return sharp(engine,SimpleNamespace(housing_cost_lo=slo,housing_cost_hi=shi,a_cost_lo=alo,a_cost_hi=ahi),Q(1),identity)


def estimates(model,year,cost,tau,identity=False):
    thresholds=[cost.a_cost_lo/tau,cost.a_cost_hi/tau,cost.housing_cost_lo/tau,cost.housing_cost_hi/tau]
    inverted=[invert_net(x,year) for x in thresholds]
    values=[float(model.cdf(g)) if ok and model is not None else np.nan for g,ok in inverted]
    al,au,sl,su=values
    return dict(a_access_lo=1-au,a_access_hi=1-al,shared_access_lo=1-su,shared_access_hi=1-sl,
        gain_lo=0. if identity else al-su,gain_hi=0. if identity else au-sl,
        a_supported=all(ok for g,ok in inverted[:2]),shared_supported=all(ok for g,ok in inverted[2:]),
        gain_supported=True if identity else all(ok for g,ok in inverted))


def comparison_metrics(lower,upper,estimate_lo,estimate_hi):
    lower,upper=float(lower),float(upper)
    midpoint=(lower+upper)/2;radius=(upper-lower)/2
    result=dict(sharp_lo=lower,sharp_hi=upper,sharp_midpoint=midpoint,sharp_width=upper-lower,
        midpoint_worst_absolute=radius,midpoint_worst_squared=radius**2,
        estimate_lo=estimate_lo,estimate_hi=estimate_hi)
    for label,value in [('lower_action',estimate_lo),('upper_action',estimate_hi)]:
        if np.isfinite(value):
            loss=minimax(lower,upper,value)
            result[label+'_worst_absolute']=loss['worst_absolute'];result[label+'_excess_worst_absolute']=loss['excess_worst_absolute']
        else:result[label+'_worst_absolute']=np.nan;result[label+'_excess_worst_absolute']=np.nan
    result['inside_sharp_interval']=bool(lower-1e-9<=estimate_lo<=estimate_hi<=upper+1e-9) if np.isfinite([estimate_lo,estimate_hi]).all() else None
    return result
