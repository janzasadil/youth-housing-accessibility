"""Exact closed-interval and log-rent boundary cases independent of panel data."""
from fractions import Fraction as Q
import math

import pytest

from youth_housing.critical_ratio import CriticalRatio
from youth_housing.subgroup_lp import QuantileMixture


def atomic():
    engine=QuantileMixture([(.1,10,10),(.9,10,10)],[[]],[(1,1)])
    critical=CriticalRatio(engine);critical.evaluate()
    return critical


def test_closed_singletons_differ_from_half_open_gain_and_critical_ratio_one():
    c=atomic()
    assert len(c.intervals)==1 and c.intervals[0,0]['lower_probability_exact']=='4/5'
    assert c.ratio==1 and c.intervals[0,0]['singleton']
    assert c.engine.gain(10,10)['lo_exact']=='0'
    assert not c.positive_gain(10,10) and c.positive_gain(10,11)
    assert not c.global_robustness(10,10)['positive_any_tau']
    assert c.global_robustness(11,10)['positive_any_tau']


def test_aggregate_critical_ratio_matches_adjacent_interval_endpoints():
    e=QuantileMixture([(.25,10,11),(.75,20,21)],[[]],[(1,1)])
    c=CriticalRatio(e);rows=c.evaluate()
    assert len(rows)==10 and sum(r['singleton'] for r in rows)==4
    assert c.ratio==Q(21,10)
    assert all(r['rational_dual_bound']==r['rational_primal_value'] for r in rows)
    assert c.intervals[0,3]['lower_probability_exact']=='1/2'
    assert not c.global_robustness(21,10)['positive_any_tau']
    assert c.global_robustness(Q(21001,1000),10)['positive_any_tau']


def test_fixed_radius_attainment_at_upper_and_lower_endpoint_crossings():
    c=atomic()
    upper=c.fixed_threshold(12,8,1)
    assert upper['critical_multiplier_exact']=='6/5'
    assert upper['adverse_minimum_attained'] and not upper['positive_at_critical_radius']
    assert upper['boundary_lower_exact']=='0'
    lower=c.fixed_threshold(12,9,1)
    assert lower['critical_multiplier_exact']=='10/9'
    assert not lower['adverse_minimum_attained'] and lower['positive_at_critical_radius']
    assert lower['boundary_lower_exact']=='4/5'
    tied=c.fixed_threshold(Q(25,2),8,1)
    assert tied['critical_multiplier_exact']=='5/4' and tied['adverse_minimum_attained']


def test_zero_unattained_radius_is_not_reported_as_an_attained_minimum():
    result=atomic().fixed_threshold(12,10,1)
    assert result['initially_positive'] and result['adverse_radius_infimum']==0
    assert result['critical_multiplier_exact']=='1' and not result['adverse_minimum_attained']
    assert not result['strict_left_neighborhood_exists']
    assert result['before_positive'] is None
    reverse=atomic().fixed_threshold(8,12,1)
    assert not reverse['initially_positive'] and reverse['adverse_minimum_attained']
    assert reverse['adverse_radius_infimum']==0


def test_global_adverse_minimum_and_favourable_unattained_infimum():
    c=atomic();adverse=c.global_robustness(12,8)
    assert adverse['adverse_global_radius']==pytest.approx(math.log(1.5)/2)
    assert adverse['adverse_global_attained']
    k=Q(adverse['cost_ratio_exact']);t2=Q(adverse['adverse_global_squared_multiplier_exact'])
    assert k/t2==c.ratio
    restore=c.global_robustness(8,12)
    assert restore['favourable_restore_infimum']==pytest.approx(math.log(1.5)/2)
    assert not restore['favourable_restore_attained']
    k=Q(restore['cost_ratio_exact']);t2=Q(restore['favourable_restore_squared_multiplier_exact'])
    assert k*t2==c.ratio and k*t2*Q(101,100)>c.ratio
    equality=c.global_robustness(10,10)
    assert equality['favourable_restore_infimum']==0 and not equality['favourable_restore_attained']


def test_incompatible_information_is_not_repaired_and_no_finite_critical_interval():
    bad=QuantileMixture([(.9,1,1),(.1,10,10)],[[]],[(1,1)])
    with pytest.raises(ValueError,match='no relaxation'):CriticalRatio(bad)
    c=CriticalRatio(QuantileMixture([(.5,10,10)],[[]],[(1,1)]));c.evaluate()
    assert c.ratio is None
    assert not c.global_robustness(12,8)['positive_any_tau']
    assert c.global_robustness(12,8)['favourable_restore_infimum'] is None


def test_closed_core_reduction_and_adverse_corner_against_original_lp():
    c=CriticalRatio(QuantileMixture([(.25,10,12),(.75,20,22)],[[]],[(1,1)]));c.evaluate()
    values=[Q(x) for x in [1,10,11,12,15,20,21,22,25]]
    for s in values:
        for a in values:
            if a<s:continue
            core=c.core(s,a);expected=Q(0) if core is None else Q(core['lower_probability_exact'])
            assert Q(c.engine.gain(s,a)['lo_exact'])==expected
    t=Q(6,5);s,a=Q(8),Q(25)
    worst=Q(c.engine.gain(s*t,a/t)['lo_exact'])
    for f1 in [1/t,Q(1),t]:
        for f3 in [1/t,Q(1),t]:
            assert worst<=Q(c.engine.gain(s*f3,a*f1)['lo_exact'])
