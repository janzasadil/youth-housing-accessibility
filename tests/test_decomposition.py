"""Independent exact two-factor accounting and LP endpoint checks."""
from fractions import Fraction as Q
from types import SimpleNamespace

import pytest

from youth_housing.decomposition import accessibility,margin_components,shapley
from youth_housing.subgroup_lp import QuantileMixture


def test_known_shapley_interaction_and_reversal():
    result=shapley(Q(1,10),Q(1,5),Q(3,10),Q(3,5))
    assert result==dict(change=Q(1,2),rental=Q(1,5),earnings=Q(3,10),residual=0)
    reverse=shapley(Q(3,5),Q(3,10),Q(1,5),Q(1,10))
    for field in ['change','rental','earnings']:assert reverse[field]==-result[field]


def test_unchanged_inputs_have_zero_components():
    assert shapley(0,0,Q(2,7),Q(2,7))['rental']==0
    assert shapley(Q(-1,4),Q(1,5),Q(-1,4),Q(1,5))['earnings']==0
    result=shapley(Q(-1,3),Q(-1,3),Q(-1,3),Q(-1,3))
    assert all(v==0 for v in result.values())


def test_cumulative_shapley_components_need_not_sum_along_an_annual_path():
    # F(R,E)=R*E is an accounting example, not a distributional assumption.
    first=shapley(1,2,3,6)
    second=shapley(6,12,8,16)
    cumulative=shapley(1,4,4,16)
    assert first['change']+second['change']==cumulative['change']
    assert first['rental']+second['rental']!=cumulative['rental']
    assert first['earnings']+second['earnings']!=cumulative['earnings']


def test_margin_additive_identity_zero_components_and_reversal():
    result=margin_components(Q(3,2),Q(5,4),Q(7,4),Q(6,5))
    assert abs(result['reconciliation_residual'])<1e-14
    assert Q(result['margin_ratio_change_exact'])==Q(result['rental_ratio_change_exact'])/Q(result['critical_ratio_change_exact'])
    reverse=margin_components(Q(7,4),Q(6,5),Q(3,2),Q(5,4))
    for field in ['margin_change','rental_component','earnings_information_component']:
        assert reverse[field]==pytest.approx(-result[field],abs=1e-14)
    assert margin_components(2,3,2,4)['rental_component']==0
    assert margin_components(2,3,4,3)['earnings_information_component']==0


def test_direct_accessibility_keeps_weak_endpoints_signed_bounds_and_widths():
    engine=QuantileMixture([(.1,10,10),(.9,10,10)],[[]],[(1,1)])
    reverse=SimpleNamespace(a_cost_lo=8,a_cost_hi=8,housing_cost_lo=12,housing_cost_hi=12)
    result=accessibility(engine,reverse,1)
    assert result['gain_lo']==-1 and result['gain_hi']==Q(-4,5)
    assert result['gain_width']==Q(1,5)
    tied=SimpleNamespace(a_cost_lo=10,a_cost_hi=10,housing_cost_lo=10,housing_cost_hi=10)
    t=accessibility(engine,tied,1)
    assert t['gain_lo']==t['gain_hi']==0
    assert t['a_access_lo']==Q(9,10) and t['a_access_hi']==1
    for prefix in ['a_access','shared_access','gain']:
        assert result[prefix+'_width']==result[prefix+'_hi']-result[prefix+'_lo']


def test_four_counterfactuals_use_actual_lp_inputs_not_bound_interpolation():
    e0=QuantileMixture([(.1,10,10),(.9,10,10)],[[]],[(1,1)])
    e1=QuantileMixture([(.1,20,20),(.9,20,20)],[[]],[(1,1)])
    r0=SimpleNamespace(a_cost_lo=12,a_cost_hi=12,housing_cost_lo=8,housing_cost_hi=8)
    r1=SimpleNamespace(a_cost_lo=24,a_cost_hi=24,housing_cost_lo=16,housing_cost_hi=16)
    corners=[accessibility(e,r,1)['gain_lo'] for r,e in [(r0,e0),(r1,e0),(r0,e1),(r1,e1)]]
    assert corners==[Q(4,5),0,0,Q(4,5)]
    assert corners[1]!=(corners[0]+corners[3])/2
    assert shapley(*corners)['change']==0
