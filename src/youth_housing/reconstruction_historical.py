"""Historical fit catalog, sharp benchmarks and model-dependent comparisons."""
from fractions import Fraction as Q
import json

import numpy as np
import pandas as pd

from .historical import write_table,digest
from .panel_conditional import tagged
from .panel_subgroup import engines,PRIMARY,INFORMATION
from .reconstruction import Distribution,serialize,deserialize
from .reconstruction_experiment import catalog,clean
from .reconstruction_common import sharp,estimates,comparison_metrics


def historical_fits(root,base,cfg):
    e=pd.read_parquet(root/'panel_work/data/processed/ispv_earnings_annual.parquet')
    e=e[e.sector.eq('MZS')&e.age.eq('20_29')]
    intervals=pd.read_parquet(root/'panel_work/subgroup/audit/weight_bounds.parquet')
    bundles={};diagnostics=[];errors=[];starts=[]
    for year,g in e.groupby('year'):
        print(f'Historical reconstruction fits: {year}',flush=True)
        qs={r.sex:[getattr(r,f'gross_p{k}') for k in [10,25,50,75,90]] for r in g.itertuples()}
        counts=g.set_index('sex').converted_count_thousands;wf=float(counts['F']/(counts['M']+counts['F']))
        weight_interval=intervals[intervals.year.eq(year)&intervals.sex.eq('F')&intervals.weight_mode.eq(PRIMARY)].iloc[0]
        assert Q(weight_interval.weight_lo_exact)<=Q(str(wf))<=Q(weight_interval.weight_hi_exact)
        models,d,err,s=catalog(root,base,f'historical_{year}',cfg['probabilities'],qs,[1-wf,wf],cfg,joint=True)
        for item in d:item.update(point_female_weight=wf,point_weight_in_sharp_envelope=True)
        bundles[str(year)]=[dict(information_set=info,method=method,compatible=bool(ok),model=serialize(model)) for (info,method),(model,ok) in models.items()]
        diagnostics.extend(d);errors.extend(err);starts.extend(s)
        (base/'models_historical.json').write_text(json.dumps(clean(bundles),indent=2)+'\n',encoding='utf-8')
    for name,rows in [('fit_diagnostics',diagnostics),('quantile_reconstruction_errors',errors),('optimization_starts',starts)]:
        write_table(base/'diagnostics',name,tagged(pd.DataFrame(rows)))
    return bundles


def historical_sharp(root,base,cfg):
    e=pd.read_parquet(root/'panel_work/data/processed/ispv_earnings_annual.parquet');e=e[e.sector.eq('MZS')&e.age.eq('20_29')]
    counts=pd.read_parquet(root/'panel_work/subgroup/audit/count_precision_audit.parquet');es,_,_=engines(e,counts)
    costs=pd.read_parquet(root/'panel_work/conditional/data/city_year_results.parquet')
    rows=[]
    for year,g in costs.groupby('year'):
        print(f'Historical sharp benchmark: {year}',flush=True)
        for cost in g.itertuples():
            for info in INFORMATION:
                for t in range(20,61):
                    result=sharp(es[year,PRIMARY,info],cost,Q(t,100),cost.arrangement=='A')
                    record=dict(year=year,city=cost.city,city_id=cost.city_id,arrangement=cost.arrangement,
                        rental_specification=cost.rental_specification,information_set=info,tau=t/100,
                        primary_threshold=t in [30,40],rental_vintage=cost.vintage)
                    for metric,v in result.items():record[metric]=float(v);record[metric+'_exact']=str(v)
                    rows.append(record)
    write_table(base/'historical','sharp_benchmarks',tagged(pd.DataFrame(rows)))


def historical_comparison(root,base,cfg):
    bundles=json.loads((base/'models_historical.json').read_text())
    benchmark=pd.read_parquet(base/'historical/sharp_benchmarks.parquet')
    costs=pd.read_parquet(root/'panel_work/conditional/data/city_year_results.parquet')
    costmap={(r.year,r.city,r.arrangement,r.rental_specification):r for r in costs.itertuples()}
    models={(int(y),r['information_set'],r['method']):(deserialize(r['model']),r['compatible']) for y,rs in bundles.items() for r in rs}
    rows=[];tails=[]
    for year,g in benchmark.groupby('year'):
        print(f'Historical estimator comparisons: {year}',flush=True)
        for b in g.itertuples():
            cost=costmap[year,b.city,b.arrangement,b.rental_specification]
            domain=estimates(None,year,cost,b.tau,b.arrangement=='A')
            key={k:getattr(b,k) for k in ['year','city','city_id','arrangement','rental_specification','information_set','tau','primary_threshold']}
            applicable=[(method,model,ok) for (y,info,method),(model,ok) in models.items() if y==year and info==b.information_set]
            applicable.append(('sharp_midpoint',None,True))
            for method,model,compatible in applicable:
                estimate=None if model is None else estimates(model,year,cost,b.tau,b.arrangement=='A')
                record=dict(**key,method=method,distribution_compatible=compatible,fit_available=model is not None or method=='sharp_midpoint',
                    midpoint_is_functional_specific=method=='sharp_midpoint',requires_payroll_inversion=method!='sharp_midpoint')
                for prefix in ['a_access','shared_access','gain']:
                    lo,hi=getattr(b,prefix+'_lo'),getattr(b,prefix+'_hi')
                    el=eh=(lo+hi)/2 if method=='sharp_midpoint' else np.nan
                    if estimate is not None:el,eh=estimate[prefix+'_lo'],estimate[prefix+'_hi']
                    values=comparison_metrics(lo,hi,el,eh)
                    for field,value in values.items():record[prefix+'_'+field]=value
                    record[prefix+'_payroll_supported']=domain[('a' if prefix=='a_access' else 'shared' if prefix=='shared_access' else 'gain')+'_supported']
                record['gain_sign_identified']='positive' if Q(b.gain_lo_exact)>0 else 'negative' if Q(b.gain_hi_exact)<0 else 'zero' if Q(b.gain_lo_exact)==Q(b.gain_hi_exact)==0 else 'not_identified'
                el,eh=record['gain_estimate_lo'],record['gain_estimate_hi']
                record['model_gain_sign']='unavailable' if not np.isfinite([el,eh]).all() else 'positive' if el>1e-9 else 'negative' if eh< -1e-9 else 'zero' if abs(el)<1e-9 and abs(eh)<1e-9 else 'ambiguous_rental'
                for cutoff in [.05,.10]:
                    label=str(int(cutoff*100))
                    record['gain_gt'+label+'_identified']=Q(b.gain_lo_exact)>Q(str(cutoff))
                    record['gain_gt'+label+'_refuted']=Q(b.gain_hi_exact)<=Q(str(cutoff))
                    record['model_uniform_gain_gt'+label]=bool(record['gain_estimate_lo']>cutoff) if np.isfinite(record['gain_estimate_lo']) else None
                rows.append(record)
                if b.primary_threshold and method in ['linear','pchip'] and model is not None:
                    for tail in cfg['tail_sensitivities']:
                        if model.kind=='mixture':
                            weights,parts=model.parameters
                            alternative=Distribution('mixture',(weights,[Distribution(d.kind,d.parameters,d.probabilities,tuple(tail)) for d in parts]))
                        else:alternative=Distribution(model.kind,model.parameters,model.probabilities,tuple(tail))
                        alt=estimates(alternative,year,cost,b.tau,b.arrangement=='A')
                        tails.append(dict(**key,method=method,lower_tail_power=tail[0],upper_tail_power=tail[1],
                            primary_gain_lo=record['gain_estimate_lo'],primary_gain_hi=record['gain_estimate_hi'],
                            alternative_gain_lo=alt['gain_lo'],alternative_gain_hi=alt['gain_hi'],payroll_supported=alt['gain_supported']))
    frame=pd.DataFrame(rows)
    write_table(base/'historical','estimator_comparison',tagged(frame))
    write_table(base/'historical','tail_sensitivity',tagged(pd.DataFrame(tails)))
    summaries=[]
    keys=['year','city','city_id','arrangement','rental_specification','information_set','tau','primary_threshold']
    for key,g in frame.groupby(keys):
        conventional=g[~g.method.eq('sharp_midpoint')&g.gain_payroll_supported&g.fit_available]
        compatible=conventional[conventional.distribution_compatible]
        record=dict(zip(keys,key),conventional_methods=len(conventional),compatible_methods=len(compatible),
            estimator_dispersion_lower=conventional.gain_estimate_lo.max()-conventional.gain_estimate_lo.min() if len(conventional) else np.nan,
            estimator_dispersion_upper=conventional.gain_estimate_hi.max()-conventional.gain_estimate_hi.min() if len(conventional) else np.nan,
            sharp_lower=g.gain_sharp_lo.iloc[0],sharp_upper=g.gain_sharp_hi.iloc[0],sign_identified=g.gain_sign_identified.iloc[0])
        for label,subset in [('conventional',conventional),('compatible',compatible)]:
            signs=set(subset.model_gain_sign)
            record[label+'_sign_consensus']=next(iter(signs)) if len(signs)==1 else 'disagreement' if signs else 'unavailable'
        for label,cutoff in [('positive',0.),('gt5',.05),('gt10',.1)]:
            all_support=bool(compatible.gain_estimate_lo.gt(cutoff+1e-9).all()) if len(compatible) else None
            record['all_compatible_'+label]=all_support
            record['agreement_without_identification_'+label]=bool(all_support and record['sharp_lower']<=cutoff)
        summaries.append(record)
    write_table(base/'historical','agreement_identification',tagged(pd.DataFrame(summaries)))
