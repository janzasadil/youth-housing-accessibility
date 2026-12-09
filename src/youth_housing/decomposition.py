"""Exact endpoint Shapley arithmetic and additive log-margin accounting."""
from fractions import Fraction as Q
import math

from .subgroup_lp import rational as F

METRICS=['a_access_lo','a_access_hi','a_access_width','shared_access_lo','shared_access_hi',
         'shared_access_width','gain_lo','gain_hi','gain_width']


def shapley(v00,v10,v01,v11):
    v00,v10,v01,v11=map(F,(v00,v10,v01,v11))
    rental=((v10-v00)+(v11-v01))/2
    earnings=((v01-v00)+(v11-v10))/2
    change=v11-v00
    assert rental+earnings==change
    return dict(change=change,rental=rental,earnings=earnings,residual=rental+earnings-change)


def margin_components(k0,r0,k1,r1):
    k0,r0,k1,r1=map(F,(k0,r0,k1,r1))
    rental_ratio=k1/k0;earnings_ratio=r1/r0
    margin_ratio=(k1/r1)/(k0/r0)
    assert margin_ratio==rental_ratio/earnings_ratio
    initial=math.log(float(k0/r0));final=math.log(float(k1/r1))
    rental=math.log(float(rental_ratio));earnings=-math.log(float(earnings_ratio))
    return dict(initial_margin=initial,final_margin=final,margin_change=final-initial,
        rental_component=rental,earnings_information_component=earnings,
        reconciliation_residual=(final-initial)-(rental+earnings),
        rental_ratio_change_exact=str(rental_ratio),critical_ratio_change_exact=str(earnings_ratio),
        margin_ratio_change_exact=str(margin_ratio),exact_multiplicative_identity=True)


def accessibility(engine,cost,tau):
    """Direct existing LP evaluations with the rental and earnings years separated."""
    tau=F(tau)
    def bound(s,a,which):
        found=engine.gain(F(s)/tau,F(a)/tau)
        exact=found[which+'_exact']
        if not exact:
            raise ArithmeticError('Counterfactual bound has no matching rational optimality certificates')
        return F(exact)
    alo=Q(1)+bound(cost.a_cost_hi,0,'lo')
    ahi=Q(1)+bound(cost.a_cost_lo,0,'hi')
    slo=Q(1)+bound(cost.housing_cost_hi,0,'lo')
    shi=Q(1)+bound(cost.housing_cost_lo,0,'hi')
    glo=bound(cost.housing_cost_hi,cost.a_cost_lo,'lo')
    ghi=bound(cost.housing_cost_lo,cost.a_cost_hi,'hi')
    return dict(zip(METRICS,[alo,ahi,ahi-alo,slo,shi,shi-slo,glo,ghi,ghi-glo]))


def comparisons():
    return [('consecutive',y-1,y) for y in range(2020,2026)]+[('cumulative_2019',2019,y) for y in range(2019,2026)]
