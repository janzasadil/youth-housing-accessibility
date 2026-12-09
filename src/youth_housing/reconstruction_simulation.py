"""Deterministic population-quantile experiments, rounding and additional information."""
from fractions import Fraction as Q
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .historical import write_table,shape_cost_bounds
from .panel_conditional import tagged
from .subgroup_lp import QuantileMixture,primal_witness,rational as F,partition
from .reconstruction import minimax
from .reconstruction_common import payroll,sharp_gross,estimates
from .reconstruction_experiment import dgp,catalog,clean


def restrictions(probs,quantiles,epsilon=0):
    return [(p,F(q)-F(epsilon),F(q)+F(epsilon)) for p,q in zip(probs,quantiles)]


def simulation_engines(probs,qs,weight=None,epsilon=0):
    aggregate=restrictions(probs,qs['ALL'],epsilon)
    result={'aggregate_only':QuantileMixture(aggregate,[[]],[(1,1)])}
    if weight is not None:
        groups=[restrictions(probs,qs[s],epsilon) for s in ['M','F']]
        ws=[(F(w),F(w)) for w in weight]
        result['subgroups_only']=QuantileMixture([],groups,ws)
        result['combined']=QuantileMixture(aggregate,groups,ws)
    assert all(e.compatible for e in result.values())
    return result


def scenarios(distribution,cfg):
    year=cfg['simulation']['payroll_year'];slope,credit,glo,ghi,_,_=payroll(year)
    rows=[]
    for ga in cfg['simulation']['gross_alone_grid']:
        for saving in cfg['simulation']['proportional_saving_grid']:
            gs=((slope*ga+credit)*(1-saving)-credit)/slope
            if saving==0:gs=float(ga)
            rows.append(dict(scenario=f'grid_{ga}_{saving}',kind='systematic_cost_saving_grid',s=float(gs),a=float(ga)))
    q=distribution.ppf(cfg['probabilities']);q10,q25,q50,q75,q90=q
    cases=[('same_gap',q25+.2*(q50-q25),q25+.8*(q50-q25)),('span_one',(q25+q50)/2,(q50+q75)/2),
        ('span_many',(q10+q25)/2,(q75+q90)/2),('exact_quantiles',q25,q50),('identity',q50,q50),
        ('reversed',q50,q25),('lower_tail',.95*q10,(q10+q25)/2),('both_lower_tail',.92*q10,.97*q10),
        ('upper_tail',(q75+q90)/2,1.1*q90),('both_upper_tail',1.02*q90,1.2*q90)]
    rows.extend(dict(scenario=name,kind=name,s=float(s),a=float(a)) for name,s,a in cases)
    for r in rows:r['payroll_supported']=glo<=r['s']<=ghi and glo<=r['a']<=ghi
    return rows


def evaluated(model,truth,s,a,functional):
    if functional=='gain':return float(model.cdf(a)-model.cdf(s)),float(truth.cdf(a)-truth.cdf(s))
    threshold=a if functional=='a_access' else s
    return float(1-model.cdf(threshold)),float(1-truth.cdf(threshold))


def one_result(key,estimate,true,lo,hi,compatible):
    loss=minimax(float(lo),float(hi),estimate)
    return dict(**key,estimate=estimate,true_value=true,error=estimate-true,absolute_error=abs(estimate-true),
        squared_error=(estimate-true)**2,sharp_lo=float(lo),sharp_hi=float(hi),sharp_width=float(hi-lo),
        sharp_lower_exact=str(lo),sharp_upper_exact=str(hi),truth_in_sharp=float(lo)-1e-9<=true<=float(hi)+1e-9,
        estimate_in_sharp=float(lo)-1e-9<=estimate<=float(hi)+1e-9 if np.isfinite(estimate) else None,distribution_compatible=compatible,
        worst_case_absolute_error=loss['worst_absolute'],midpoint_worst_case_absolute_error=loss['midpoint_worst_absolute'],
        midpoint_worst_case_squared_error=loss['midpoint_worst_squared'],excess_worst_case_error=loss['excess_worst_absolute'],
        incorrect_sign=(0 if abs(estimate)<=1e-9 else np.sign(estimate))!=(0 if abs(true)<=1e-9 else np.sign(true)) if np.isfinite(estimate) else None,
        incorrect_gt5=(estimate>.05+1e-9)!=(true>.05+1e-9) if np.isfinite(estimate) else None,
        incorrect_gt10=(estimate>.10+1e-9)!=(true>.10+1e-9) if np.isfinite(estimate) else None)


def simulate(root,base,cfg):
    rows=[];additional=[];rounding=[];shape_rows=[];diagnostics=[];quantile_errors=[];starts=[];scenario_rows=[]
    for record in cfg['simulation']['distributions']:
        print('Population simulation: '+record['id'],flush=True)
        truth,groups=dgp(record);cases=scenarios(truth,cfg)
        scenario_rows.extend(dict(dgp=record['id'],family=record['family'],**r) for r in cases)
        for scheme,probs in cfg['simulation']['additional_quantile_schemes'].items():
            qs={'ALL':truth.ppf(probs).tolist()}
            if groups is not None and scheme=='five':qs.update({s:d.ppf(probs).tolist() for s,d in zip(['M','F'],groups)})
            weights=record['weights'] if groups is not None and scheme=='five' else None
            model_set,d,qerr,s=catalog(root,base,record['id']+'_'+scheme,probs,qs,weights,cfg,joint=groups is not None and scheme=='five',epsilon=0)
            diagnostics.extend(d);quantile_errors.extend(qerr);starts.extend(s)
            engines=simulation_engines(probs,qs,weights)
            for case in cases:
                for info,engine in engines.items():
                    bounds=sharp_gross(engine,case['s'],case['s'],case['a'],case['a'],case['s']==case['a'])
                    applicable=[(method,model,ok) for (which,method),(model,ok) in model_set.items() if which==info]
                    for functional in ['gain','a_access','shared_access'] if scheme=='five' else ['gain']:
                        lo,hi=bounds[functional+'_lo'],bounds[functional+'_hi']
                        true=float(truth.cdf(case['a'])-truth.cdf(case['s'])) if functional=='gain' else float(1-truth.cdf(case['a'] if functional=='a_access' else case['s']))
                        for method,model,compatible in [*applicable,('sharp_midpoint',None,True)]:
                            key=dict(dgp=record['id'],family=record['family'],scheme=scheme,information_set=info,scenario=case['scenario'],
                                scenario_kind=case['kind'],functional=functional,method=method,payroll_supported=case['payroll_supported'],
                                gross_shared_threshold=case['s'],gross_alone_threshold=case['a'],fit_available=model is not None or method=='sharp_midpoint',
                                specification='decision_benchmark' if method=='sharp_midpoint' else 'correctly_specified' if
                                    (method=='lognormal' and record['family']=='lognormal') or (method=='gb2' and record['family']=='gb2') or
                                    (method.startswith('joint_lognormal') or method=='lognormal') and record['family']=='subgroup_lognormal_mixture' and info!='aggregate_only'
                                    else 'nonparametric_reconstruction' if method in ['linear','pchip'] else 'misspecified')
                            estimate=(float(lo)+float(hi))/2 if method=='sharp_midpoint' else np.nan if model is None else evaluated(model,truth,case['s'],case['a'],functional)[0]
                            # Unsupported payroll scenarios remain present but are not scored.
                            result=one_result(key,estimate,true,lo,hi,compatible)
                            if not case['payroll_supported']:
                                for field in ['estimate','true_value','error','absolute_error','squared_error','worst_case_absolute_error','excess_worst_case_error']:
                                    result[field]=np.nan
                                for field in ['truth_in_sharp','estimate_in_sharp','incorrect_sign','incorrect_gt5','incorrect_gt10']:result[field]=None
                            (rows if scheme=='five' else additional).append(result)
            if scheme=='five':
                rounded={sex:np.floor(np.array(q)+.5).tolist() for sex,q in qs.items()}
                rounded_models,d,qe,st=catalog(root,base,record['id']+'_rounded',probs,{'ALL':rounded['ALL']},None,cfg,epsilon=.5)
                diagnostics.extend(d);quantile_errors.extend(qe);starts.extend(st)
                engine=simulation_engines(probs,{'ALL':rounded['ALL']},epsilon=.5)['aggregate_only']
                for case in cases:
                    if not case['payroll_supported']:continue
                    bounds=sharp_gross(engine,case['s'],case['s'],case['a'],case['a'],case['s']==case['a'])
                    for (info,method),(model,ok) in rounded_models.items():
                        if model is None:continue
                        estimate,true=evaluated(model,truth,case['s'],case['a'],'gain')
                        rounding.append(one_result(dict(dgp=record['id'],family=record['family'],scenario=case['scenario'],method=method,
                            information_set=info,functional='gain',quantile_rounding='nearest integer gross, half-up; +/-0.5 interval'),
                            estimate,true,bounds['gain_lo'],bounds['gain_hi'],ok))
                shape_rows.extend(shape_experiment(record,truth,model_set,engines,cfg))
        # Preserve partial results if a later family exposes a numerical problem.
        write_table(base/'simulation','primary_results',tagged(pd.DataFrame(rows)))
    for name,records in [('additional_quantiles',additional),('rounding_sensitivity',rounding),('rental_uncertainty',shape_rows),
                         ('scenario_grid',scenario_rows),('fit_diagnostics',diagnostics),('quantile_reconstruction_errors',quantile_errors),('optimization_starts',starts)]:
        write_table(base/'simulation',name,tagged(pd.DataFrame(records)))
    inclusion=pd.DataFrame(rows+additional+rounding)
    failures=inclusion[(inclusion.get('payroll_supported',True)!=False)&inclusion.truth_in_sharp.eq(False)]
    write_table(base/'simulation','truth_inclusion_anomalies',tagged(failures))
    if len(failures):raise AssertionError('Known truth outside sharp interval; anomaly file requires investigation')
    observational_equivalence(root,base,cfg)


def shape_experiment(record,truth,models,engines,cfg):
    year=cfg['simulation']['payroll_year'];result=[]
    slope,credit,gl,gh,nl,nh=payroll(year)
    for r1,r3 in cfg['simulation']['shapes_reference_unit_rents']:
        for arr,area in [('S60',60),('S75',75)]:
            al,au=shape_cost_bounds(30,35,r1,1);sl,su=shape_cost_bounds(area,70,r3,2)
            cost=SimpleNamespace(a_cost_lo=al,a_cost_hi=au,housing_cost_lo=sl,housing_cost_hi=su)
            for tau in [.3,.4]:
                oracle=estimates(truth,year,cost,tau)
                if not oracle['gain_supported']:
                    result.append(dict(dgp=record['id'],family=record['family'],r1=r1,r3=r3,arrangement=arr,tau=tau,payroll_supported=False));continue
                for info,engine in engines.items():
                    bounds=sharp_gross(engine,(sl/tau-credit)/slope,(su/tau-credit)/slope,(al/tau-credit)/slope,(au/tau-credit)/slope)
                    for (which,method),(model,ok) in models.items():
                        if which!=info or model is None:continue
                        estimate=estimates(model,year,cost,tau)
                        for side in ['lo','hi']:
                            result.append(one_result(dict(dgp=record['id'],family=record['family'],information_set=info,r1=r1,r3=r3,
                                arrangement=arr,tau=tau,payroll_supported=True,method=method,functional='known_distribution_rental_gain_'+side),
                                estimate['gain_'+side],oracle['gain_'+side],bounds['gain_lo'],bounds['gain_hi'],ok))
    return result


def observational_equivalence(root,base,cfg):
    q=pd.read_parquet(root/'panel_work/subgroup/data/quantile_inputs.parquet')
    q=q[q.year.eq(2025)&q.sex.eq('ALL')].sort_values('p')
    gross=q.gross.to_numpy();p=q.p.to_numpy();engine=QuantileMixture(restrictions(p,gross,.5),[[]],[(1,1)])
    s=Q(25900-2570)*1000/734;a=Q(30700-2570)*1000/734
    A,b,(index,cells,k)=engine._compile([s,a])
    objective=((cells<index[a]).astype(int)-(cells<index[s]).astype(int))
    points,_,_=partition([*engine.endpoints,s,a],True)
    domain=payroll(2025);support=[]
    for cell in cells:
        if cell%2:support.append(points[(cell-1)//2])
        else:
            left=points[cell//2-1] if cell>0 else Q(0)
            right=points[cell//2] if cell<2*len(points) else Q(str(domain[3]))
            left=max(left,Q(str(domain[2])));right=min(right,Q(str(domain[3])))
            assert left<right;support.append((left+right)/2)
    masses=[];outcomes=[]
    for label,sign in [('lower',1),('upper',-1)]:
        optimum=engine._optimize(sign*objective,A,b)
        raw=engine._solve_raw(sign*objective,A,b);witness=primal_witness(A,b,raw.x)
        assert witness is not None and optimum.exact is not None
        true=sum(x*Q(int(c)) for x,c in zip(witness,objective))
        for j,(x,amount) in enumerate(zip(support,witness)):
            if amount:masses.append(dict(extremum=label,cell=int(cells[j]),gross_support=float(x),gross_support_exact=str(x),mass=float(amount),mass_exact=str(amount)))
        outcomes.append(dict(extremum=label,true_gain=float(true),true_gain_exact=str(true),quantile_constraints_verified=True,
            objective_sign=sign,rational_optimum=str(optimum.exact),payroll_supported_support=all(domain[2]<=float(x)<=domain[3] for x,m in zip(support,witness) if m)))
    models,_,_,_=catalog(root,base,'observational_equivalence',p,{'ALL':gross.tolist()},None,cfg,epsilon=.5)
    predictions=[]
    for (info,method),(model,ok) in models.items():
        if model is None:continue
        predicted=float(model.cdf(float(a))-model.cdf(float(s)))
        for out in outcomes:predictions.append(dict(method=method,compatible=ok,predicted_gain=predicted,**out))
    midpoint=(outcomes[0]['true_gain']+outcomes[1]['true_gain'])/2
    predictions.extend(dict(method='sharp_midpoint',compatible=True,predicted_gain=midpoint,**out) for out in outcomes)
    write_table(base/'observational_equivalence','extremal_masses',tagged(pd.DataFrame(masses)))
    write_table(base/'observational_equivalence','predictions_and_truth',tagged(pd.DataFrame(predictions)))
    (base/'observational_equivalence/information.json').write_text(json.dumps(dict(gross_quantiles=gross.tolist(),probabilities=p.tolist(),
        gross_tolerance=.5,shared_threshold_exact=str(s),alone_threshold_exact=str(a),
        explanation='Extremal discrete distributions satisfy identical weak quantile restrictions; their left-inverse population quantiles need not uniquely equal the supplied centers.',
        calibrated_population_family=False,sampling_experiment=False),indent=2)+'\n')
