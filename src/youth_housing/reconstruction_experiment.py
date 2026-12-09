"""Frozen experiment design, fit cache and distribution catalog construction."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .historical import digest,write_table
from .panel_conditional import tagged
from .reconstruction import Distribution,fit,joint_fit,serialize,deserialize,compatibility,lognormal_infeasibility

METHODS=['linear','pchip','lognormal','gb2']


def model_checks(model):
    if model is None:return {}
    probs=np.array([.01,.1,.25,.5,.75,.9,.99]);q=model.ppf(probs);finite=q[np.isfinite(q)&(q>0)]
    grid=np.geomspace(max(1e-8,float(finite.min())/10),float(finite.max())*10,300)
    values=model.cdf(grid);limits=model.cdf([0,np.inf])
    return dict(cdf_monotone=bool(np.all(np.diff(values)>=-1e-12)),cdf_valid_limits=bool(limits[0]==0 and limits[1]==1),
        cdf_in_unit_interval=bool(np.isfinite(values).all() and values.min()>=0 and values.max()<=1),
        quantile_inverse_max_error=float(np.max(np.abs(model.cdf(q)-probs))),nonfinite_tail_quantiles=int((~np.isfinite(q)).sum()))


def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def preserve(root,base):
    path=base/'preserved_inputs.json'
    if path.exists():prior=json.loads(path.read_text(encoding='utf-8'))
    else:
        old=root/'panel_work/decomposition'
        prior=json.loads((old/'preserved_inputs.json').read_text(encoding='utf-8'))
        prior.update(json.loads((old/'delivery_manifest.json').read_text(encoding='utf-8'))['sha256'])
        for p in [old/'delivery_manifest.json',root/'output/conditional_historical_decomposition_2026-12-07.zip',root/'output/conditional_historical_decomposition_2026-12-07.receipt.json']:
            prior[p.relative_to(root).as_posix()]=digest(p)
        path.write_text(json.dumps(prior,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for p,h in prior.items():
        if digest(root/p)!=h:raise ValueError('Prior artifact changed: '+p)
    return len(prior)


def dgp(record):
    kind=record['family'];params=record['parameters']
    if kind in ['lognormal','gamma','gb2','shifted_lomax']:return Distribution(kind,params),None
    groups=[Distribution('lognormal',p) for p in params]
    mixture=Distribution('mixture',(record['weights'],groups))
    return mixture,groups if kind=='subgroup_lognormal_mixture' else None


def prespecify(root,base):
    cfg=yaml.safe_load((root/'config/reconstruction_benchmark.yaml').read_text(encoding='utf-8'))
    path=base/'prespecification.json'
    inputs=root/'panel_work/data/processed/ispv_earnings_annual.parquet'
    earnings=pd.read_parquet(inputs);g=earnings[earnings.sector.eq('MZS')&earnings.age.eq('20_29')&earnings.sex.eq('ALL')]
    record=dict(status='conditional_exploratory',configuration=cfg,configuration_sha256=digest(root/'config/reconstruction_benchmark.yaml'),
        calibration_source_sha256=digest(inputs),historical_gross_median_range=[g.gross_p50.min(),g.gross_p50.max()],
        historical_gross_p10_range=[g.gross_p10.min(),g.gross_p10.max()],historical_gross_p90_range=[g.gross_p90.min(),g.gross_p90.max()],
        prespecified_before_estimator_performance=True,sampling_uncertainty=False,
        regular_deciles_are_not_nested_in_five=True,scenario_weighting='equal deterministic configurations and supported scenarios; not a sampling distribution')
    if path.exists():assert json.loads(path.read_text())==clean(record)
    else:path.write_text(json.dumps(clean(record),indent=2)+'\n',encoding='utf-8')
    rows=[]
    for r in cfg['simulation']['distributions']:
        distribution,_=dgp(r)
        for scheme,p in cfg['simulation']['additional_quantile_schemes'].items():
            qs=distribution.ppf(p)
            assert np.all(np.diff(qs)>0)
            assert np.max(np.abs(distribution.cdf(qs)-p))<1e-10
            for prob,q in zip(p,qs):rows.append(dict(dgp=r['id'],family=r['family'],scheme=scheme,p=prob,gross_quantile=q))
    write_table(base/'simulation','prespecified_population_quantiles',tagged(pd.DataFrame(rows)))
    return cfg


def cached(root,base,key,operation):
    signature=dict(key=key,configuration=digest(root/'config/reconstruction_benchmark.yaml'),implementation=digest(root/'src/youth_housing/reconstruction.py'))
    name=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    folder=base/'fit_cache';folder.mkdir(exist_ok=True)
    path=folder/(name+'.json')
    if path.exists():
        record=json.loads(path.read_text());payload=record['payload']
        assert record['sha256']==hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        return deserialize(payload['model']),payload['diagnostics']
    model,diagnostics=operation();payload=clean(dict(signature=signature,model=serialize(model),diagnostics=diagnostics))
    record=dict(payload=payload,sha256=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest())
    path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    return model,payload['diagnostics']


def catalog(root,base,label,probs,quantiles,weights,cfg,joint=False,epsilon=.5):
    """Quantiles keyed ALL/M/F. Returned point weights are fixed, not LP weights."""
    independent={};diagnostics=[];errors=[];starts=[]
    for sex,q in quantiles.items():
        for method in METHODS:
            model,diag=cached(root,base,[label,sex,method,list(probs),list(q)],lambda:fit(method,probs,q,cfg))
            independent[sex,method]=model
            ok,violation=(False,np.nan) if model is None else compatibility(model,probs,q,epsilon,cfg['compatibility_probability_tolerance'])
            diagnostics.append(dict(case=label,scope=sex,method=method,success=diag['success'],fit_status=diag['status'],
                objective=diag.get('objective'),compatible=ok,max_quantile_probability_violation=violation,
                parameters=json.dumps(diag.get('parameters')),boundary=diag.get('boundary',False),
                jacobian_condition=diag.get('jacobian_condition'),weak_parameter_identification=diag.get('weak_parameter_identification',False),**model_checks(model)))
            starts.extend(dict(case=label,scope=sex,method=method,**s) for s in diag.get('starts',[]))
            if model is not None:
                for p,target,fitted in zip(probs,q,model.ppf(probs)):
                    errors.append(dict(case=label,scope=sex,method=method,p=p,target_gross=target,fitted_gross=fitted,
                        gross_error=fitted-target,log_quantile_error=np.log(fitted/target)))
    result={}
    for method in METHODS:
        model=independent['ALL',method];result['aggregate_only',method]=(model,compatibility(model,probs,quantiles['ALL'],epsilon)[0] if model else False)
        if 'M' in quantiles:
            mm,fm=independent['M',method],independent['F',method]
            mixed=None if mm is None or fm is None else Distribution('mixture',(weights,[mm,fm]))
            ok=mixed is not None and all(compatibility(d,probs,quantiles[s],epsilon)[0] for d,s in [(mm,'M'),(fm,'F')])
            result['subgroups_only',method]=(mixed,ok)
    if joint:
        for method in ['lognormal','gb2']:
            for constrained in [False,True]:
                name='joint_'+method+('_constrained' if constrained else '_approximate')
                proof=None
                if method=='lognormal' and constrained and epsilon>0:
                    proofs={s:lognormal_infeasibility(probs,quantiles[s],epsilon) for s in ['M','F']}
                    if any(p['proven_infeasible'] for p in proofs.values()):proof=proofs
                def operation():
                    if proof:return None,dict(success=False,status='proven_component_lognormal_symmetry_contradiction',proven_infeasible=True,certificates=proof,starts=[])
                    return joint_fit(method,probs,quantiles['ALL'],quantiles['M'],quantiles['F'],weights[1],cfg,constrained,
                        [independent['M',method],independent['F',method]],epsilon)
                model,diag=cached(root,base,[label,name],operation)
                if model is None:ok=False;violation=np.nan
                else:
                    components=model.parameters[1]
                    checks=[compatibility(model,probs,quantiles['ALL'],epsilon)]+[compatibility(d,probs,quantiles[s],epsilon) for d,s in zip(components,['M','F'])]
                    ok=all(a for a,b in checks);violation=max(b for a,b in checks)
                result['combined',name]=(model,ok)
                diagnostics.append(dict(case=label,scope='combined',method=name,success=diag['success'],fit_status=diag['status'],
                    objective=diag.get('objective'),compatible=ok,max_quantile_probability_violation=violation,
                    proven_infeasible=diag.get('proven_infeasible',False),certificates=json.dumps(diag.get('certificates')),
                    parameters=json.dumps(diag.get('parameters')),**model_checks(model)))
                starts.extend(dict(case=label,scope='combined',method=name,**s) for s in diag.get('starts',[]))
                if model is not None:
                    for sex,d in [('ALL',model),*zip(['M','F'],model.parameters[1])]:
                        for p,target,fitted in zip(probs,quantiles[sex],d.ppf(probs)):
                            errors.append(dict(case=label,scope=sex,method=name,p=p,target_gross=target,fitted_gross=fitted,
                                gross_error=fitted-target,log_quantile_error=np.log(fitted/target)))
    return result,diagnostics,errors,starts
