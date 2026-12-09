"""Independent endpoint, mixture and compatibility checks for subgroup LPs."""
from fractions import Fraction as Q
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from youth_housing.historical import exact_gain
from youth_housing.subgroup_lp import QuantileMixture, count_weight_bounds, partition
from youth_housing.panel_subgroup import threshold_cells


def test_singleton_cells_and_positive_support():
    points,index,cells=partition([Q(10),Q(20)])
    assert points==[0,10,20]
    assert index[10] in cells and index[20] in cells
    assert index[0] not in cells
    assert cells.tolist()==[2,3,4,5,6]


def test_strict_weak_endpoints_signed_gain_and_identity():
    engine=QuantileMixture([(.1,10,10),(.9,10,10)],[[]],[(1,1)])
    forward=engine.gain(10,11);reverse=engine.gain(11,10)
    assert forward['lo_exact']=='4/5' and forward['hi_exact']=='1'
    assert reverse['lo_exact']=='-1' and reverse['hi_exact']=='-4/5'
    assert engine.gain(10,10)['lo_exact']=='0'
    # Moving the lower threshold above the atom excludes it from the gain.
    assert engine.gain(Q(100001,10000),11)['lo_exact']=='0'
    assert forward['sign']=='positive' and reverse['sign']=='nonpositive'


def test_incompatible_information_is_not_relaxed():
    engine=QuantileMixture([(.5,10,10)], [[(.9,1,1)],[(.9,1,1)]],[(.4,.4),(.6,.6)])
    assert not engine.compatible and engine.compatibility_status==2
    with pytest.raises(ValueError,match='not relaxed'):engine.gain(1,10)
    contradictory=QuantileMixture([(.9,1,1),(.1,10,10)],[[]],[(1,1)])
    assert not contradictory.compatible
    assert not QuantileMixture([(.5,0,0)],[[]],[(1,1)]).compatible
    with pytest.raises(ValueError):QuantileMixture([(.5,11,10)],[[]],[(1,1)])


def test_joint_count_projection_and_infeasible_counts():
    bounds,vertices=count_weight_bounds(6,4,10,Q(1,10))
    assert bounds[1]==(Q(39,100),Q(41,100))
    assert bounds[0]==(Q(59,100),Q(61,100))
    assert all(Q(99,10)<=m+f<=Q(101,10) for m,f in vertices)
    with pytest.raises(ValueError,match='Incompatible'):count_weight_bounds(6,4,11,Q(1,100))
    with pytest.raises(ValueError,match='Invalid'):count_weight_bounds(6,4,10,-1)


def test_uncertain_weights_equal_extrema_of_weighted_component_bounds():
    groups=[[(.25,10,10),(.75,20,20)],[(.25,15,15),(.75,25,25)]]
    weights=[(Q(2,5),Q(3,5)),(Q(2,5),Q(3,5))]
    engine=QuantileMixture([],groups,weights)
    parts=[exact_gain(Q(23),Q(12),[.25,.75],[Q(l) for _,l,u in g],[Q(u) for _,l,u in g]) for g in groups]
    expected_lo=min(float(w)*parts[0][0]+float(1-w)*parts[1][0] for w in [Q(2,5),Q(3,5)])
    expected_hi=max(float(w)*parts[0][1]+float(1-w)*parts[1][1] for w in [Q(2,5),Q(3,5)])
    found=engine.gain(12,23)
    np.testing.assert_allclose([found['lo'],found['hi']],[expected_lo,expected_hi],atol=1e-12,rtol=0)
    assert found['lo_exact'] and found['hi_exact']


def test_weight_uncertainty_can_change_compatibility_only_when_explicit():
    groups=[[(.01,10,10),(.99,10,10)],[(.01,20,20),(.99,20,20)]]
    fixed=QuantileMixture([(.5,10,10)],groups,[(Q(1,5),Q(1,5)),(Q(4,5),Q(4,5))])
    uncertain=QuantileMixture([(.5,10,10)],groups,[(Q(2,5),Q(3,5)),(Q(2,5),Q(3,5))])
    assert not fixed.compatible
    assert uncertain.compatible and uncertain.compatibility_witness is not None
    assert uncertain.gain(10,11)['sign']=='positive'
    # Querying the infeasible fixed set never substitutes the uncertain set.
    with pytest.raises(ValueError):fixed.gain(10,11)


def test_aggregate_lp_matches_independent_formula_including_reversed_order():
    rng=np.random.default_rng(216)
    p=[.1,.25,.5,.75,.9];values=[10,20,35,50,80]
    lower=[Q(x)-Q(1,3) for x in values];upper=[Q(x)+Q(1,3) for x in values]
    engine=QuantileMixture(list(zip(p,lower,upper)),[[]],[(1,1)])
    for s,a in [*[(Q(int(s)),Q(int(a))) for s,a in rng.integers(1,100,size=(30,2))],(lower[2],upper[3]),(upper[3],lower[2])]:
        expected=exact_gain(a,s,p,lower,upper);found=engine.gain(s,a)
        np.testing.assert_allclose([found['lo'],found['hi']],expected,atol=1e-12,rtol=0)
        assert found['sign']!='unresolved_numerical'


def test_reference_hk_example_and_rational_optimality_certificates():
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('reference_subgroup',root/'housing_subgroup_bounds.py')
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    p=[.1,.25,.5,.75,.9]
    q=lambda v:[(pi,Q(x)-Q(1,2),Q(x)+Q(1,2)) for pi,x in zip(p,v)]
    qa=q([24871,32091,40361,50771,65069]);qm=q([25196,33664,42105,53117,68706]);qf=q([24444,30500,37808,47241,59406])
    w=Q('153.2')/Q('379.9');weights=[(1-w,1-w),(w,w)]
    s,a=Q(25900-2570)*1000/734,Q(30700-2570)*1000/734
    engine=QuantileMixture(qa,[qm,qf],weights);found=engine.gain(s,a)
    np.testing.assert_allclose([found['lo'],found['hi']],reference.bounds(qa,[qm,qf],weights,s,a),rtol=0,atol=1e-12)
    assert Q(found['lo_exact'])==w/4
    assert found['lower_certificate']==found['lower_feasible_witness']
    assert engine.compatibility_witness is not None
    assert QuantileMixture(qa,[[]],[(1,1)]).gain(s,a)['lo_exact']=='0'
    assert QuantileMixture([],[qm,qf],weights).gain(s,a)['lo_exact']=='0'


def test_threshold_partition_separates_every_crossing_and_infinite_tail():
    from types import SimpleNamespace
    row=SimpleNamespace(housing_cost_lo=10,housing_cost_hi=12,a_cost_lo=21,a_cost_hi=24)
    endpoints=[Q(10),Q(20)]
    cells=list(threshold_cells(row,endpoints))
    breakpoints={left for kind,left,right,tau in cells if kind=='breakpoint'}
    assert {Q(c)/q for c in [10,12,21,24] for q in endpoints}<=breakpoints
    assert {Q(1,5),Q(3,10),Q(2,5),Q(3,5)}<=breakpoints
    assert cells[0][1]==0 and cells[-1][2] is None
    engine=QuantileMixture([(.5,10,10),(.75,20,20)],[[]],[(1,1)])
    assert engine.gain(10,21)['lo_exact']=='1/4'
    assert engine.gain(Q(10001,1000),Q(210021,10000))['lo_exact']=='0'
    for kind,left,right,tau in cells:
        if kind!='open_interval':continue
        other=(left+tau)/2
        for cost in [10,12,21,24]:
            assert [(Q(cost)/tau<q,Q(cost)/tau==q) for q in endpoints]==[(Q(cost)/other<q,Q(cost)/other==q) for q in endpoints]
