"""Independent distribution, fitting, payroll and decision-loss checks."""
from fractions import Fraction as Q
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import beta
import yaml

from youth_housing.reconstruction import Distribution,fit,compatibility,minimax,lognormal_infeasibility
from youth_housing.reconstruction_common import payroll,invert_net,estimates
from youth_housing.reconstruction_experiment import dgp
from youth_housing.reconstruction_simulation import scenarios
from youth_housing.panel_payroll import model_net

CFG=yaml.safe_load((Path(__file__).resolve().parents[1]/'config/reconstruction_benchmark.yaml').read_text())
P=np.array(CFG['probabilities']);Q5=np.array([25000,32000,40000,51000,65000])


@pytest.mark.parametrize('kind',['linear','pchip'])
def test_monotone_interpolation_limits_knots_and_tail_sensitivity(kind):
    model=Distribution(kind,Q5,P)
    grid=np.r_[0,np.geomspace(1,1e9,300),np.inf]
    values=model.cdf(grid)
    assert values[0]==0 and values[-1]==1 and np.diff(values).min()>=-1e-14
    np.testing.assert_allclose(model.cdf(Q5),P,atol=1e-14,rtol=0)
    np.testing.assert_allclose(model.ppf(P),Q5,atol=1e-8,rtol=0)
    probabilities=np.linspace(.01,.99,45)
    np.testing.assert_allclose(model.cdf(model.ppf(probabilities)),probabilities,atol=1e-11,rtol=0)
    alt=Distribution(kind,Q5,P,(.5,1))
    np.testing.assert_allclose(alt.cdf(Q5),model.cdf(Q5),atol=1e-14,rtol=0)
    assert alt.cdf(10000)!=model.cdf(10000) and alt.cdf(100000)!=model.cdf(100000)
    assert compatibility(model,P,Q5)[0]


def test_gb2_cdf_against_independent_density_integration_and_inverse():
    a,b,p,q=2.5,40000,4.,4.;model=Distribution('gb2',[a,b,p,q])
    density=lambda y:a/beta(p,q)*y**(a*p-1)/(1+y**a)**(p+q)
    for x in [15000,40000,90000]:
        value=quad(density,0,x/b,epsabs=1e-12)[0]
        assert model.cdf(x)==pytest.approx(value,abs=1e-10)
    probabilities=np.linspace(.01,.99,50)
    np.testing.assert_allclose(model.cdf(model.ppf(probabilities)),probabilities,atol=2e-12,rtol=0)
    assert model.cdf(0)==0 and model.cdf(np.inf)==1


def test_correctly_specified_lognormal_recovery():
    truth=Distribution('lognormal',[41000,.37]);quantiles=truth.ppf(P)
    model,diagnostic=fit('lognormal',P,quantiles,CFG)
    np.testing.assert_allclose(model.parameters,truth.parameters,rtol=1e-10,atol=1e-10)
    assert diagnostic['success'] and diagnostic['objective']<1e-20


def test_correctly_specified_gb2_recovery_and_deterministic_multistarts():
    truth=Distribution('gb2',[2.5,40000,4,4]);quantiles=truth.ppf(P)
    model,diagnostic=fit('gb2',P,quantiles,CFG)
    assert diagnostic['success'] and len(diagnostic['starts'])==8
    assert diagnostic['objective']<1e-14
    np.testing.assert_allclose(model.cdf(np.geomspace(20000,100000,15)),truth.cdf(np.geomspace(20000,100000,15)),atol=1e-6,rtol=0)


def test_exact_lognormal_family_infeasibility_certificate():
    proof=lognormal_infeasibility(P,[20000,30000,40000,60000,80000],.5)
    assert proof['proven_infeasible']
    c=proof['exact_rational_certificate'];product=list(map(Q,c['product_interval']));square=list(map(Q,c['median_square_interval']))
    assert product[1]<square[0] or square[1]<product[0]
    model=Distribution('lognormal',[40000,.3])
    assert not lognormal_infeasibility(P,model.ppf(P),.5)['proven_infeasible']


def test_payroll_inverse_restricted_to_each_audited_domain():
    for year in range(2019,2026):
        slope,credit,gl,gh,nl,nh=payroll(year)
        for g in [gl,(gl+gh)/2,gh]:
            found,supported=invert_net(model_net(g,year),year)
            assert supported and found==pytest.approx(g,abs=1e-9)
        assert not invert_net(nl-1,year)[1] and np.isnan(invert_net(nh+1,year)[0])
    result=estimates(Distribution('lognormal',[40000,.3]),2025,
        SimpleNamespace(a_cost_lo=1000,a_cost_hi=1000,housing_cost_lo=500,housing_cost_hi=500),.4)
    assert not result['gain_supported'] and np.isnan(result['gain_lo'])


def test_minimax_absolute_squared_and_excess_losses():
    lower,upper=-.3,.7;grid=np.linspace(lower,upper,501)
    for h in [-1.2,-.3,0,.2,.7,1.3]:
        result=minimax(lower,upper,h)
        assert result['worst_absolute']==pytest.approx(np.max(np.abs(grid-h)))
        assert result['excess_worst_absolute']==pytest.approx(abs(h-.2))
        assert result['midpoint_worst_squared']==pytest.approx(.25)
    assert minimax(lower,upper,.2)['excess_worst_absolute']==pytest.approx(0)


def test_subgroup_mixture_consistency_and_quantile_inversion():
    male=Distribution('lognormal',[46000,.28]);female=Distribution('lognormal',[36000,.25])
    mixed=Distribution('mixture',([.6,.4],[male,female]));grid=np.geomspace(10000,150000,50)
    np.testing.assert_allclose(mixed.cdf(grid),.6*male.cdf(grid)+.4*female.cdf(grid),atol=0,rtol=0)
    np.testing.assert_allclose(mixed.cdf(mixed.ppf(P)),P,atol=1e-12,rtol=0)


def test_prespecified_zero_saving_is_exact_identity_and_deciles_are_nonnested():
    for record in CFG['simulation']['distributions']:
        truth,_=dgp(record)
        for row in scenarios(truth,CFG):
            if row['scenario'].endswith('_0.0') or row['scenario']=='identity':assert row['s']==row['a']
    schemes=CFG['simulation']['additional_quantile_schemes']
    assert set(schemes['five'])<=set(schemes['five_plus_tails'])
    assert set(schemes['five'])<=set(schemes['five_plus_interiors'])
    assert not set(schemes['five'])<=set(schemes['deciles'])
