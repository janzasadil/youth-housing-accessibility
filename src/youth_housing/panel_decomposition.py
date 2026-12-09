"""Final conditional historical margin and accessibility decompositions."""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .historical import digest,write_table
from .panel_conditional import tagged
from .panel_subgroup import engines,PRIMARY,INFORMATION
from .subgroup_lp import rational as F
from .decomposition import METRICS,accessibility,comparisons,margin_components,shapley
from .panel_decomposition_sources import cpi


def preserve(root,base):
    path=base/'preserved_inputs.json'
    if path.exists():prior=json.loads(path.read_text(encoding='utf-8'))
    else:
        old=root/'panel_work/robustness'
        prior=json.loads((old/'preserved_inputs.json').read_text(encoding='utf-8'))
        prior.update(json.loads((old/'delivery_manifest.json').read_text(encoding='utf-8'))['sha256'])
        for p in [old/'delivery_manifest.json',root/'output/conditional_rental_robustness_2026-12-06.zip',
                  root/'output/conditional_rental_robustness_2026-12-06.receipt.json']:
            prior[p.relative_to(root).as_posix()]=digest(p)
        path.write_text(json.dumps(prior,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for p,h in prior.items():
        if digest(root/p)!=h:raise ValueError('Protected prior artifact changed: '+p)
    return len(prior)


def run(root,acquire_cpi=False):
    base=root/'panel_work/decomposition';base.mkdir(parents=True,exist_ok=True)
    protected=preserve(root,base)
    cfg=yaml.safe_load((root/'config/panel_decomposition.yaml').read_text(encoding='utf-8'))
    assert cfg['reference_years']==list(range(2019,2026)) and cfg['thresholds']==[.3,.4]
    assert cfg['earnings_information_sets']==INFORMATION and cfg['weight_mode']==PRIMARY
    assert cfg['scientifically_validated'] is False and cfg['strict_historical_gate_open'] is False
    spec=dict(specification=cfg,configuration_sha256=digest(root/'config/panel_decomposition.yaml'))
    path=base/'specification.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==spec
    else:path.write_text(json.dumps(spec,indent=2)+'\n',encoding='utf-8')
    deflators=cpi(root,base,acquire=acquire_cpi)
    costs=pd.read_parquet(root/'panel_work/subgroup/data/rental_cost_inputs.parquet')
    costmap={(r.year,r.city,r.arrangement,r.rental_specification):r for r in costs.itertuples()}
    assert len(costs)==364
    earnings=pd.read_parquet(root/'panel_work/data/processed/ispv_earnings_annual.parquet')
    earnings=earnings[earnings.sector.eq('MZS')&earnings.age.eq('20_29')]
    count_data=pd.read_parquet(root/'panel_work/subgroup/audit/count_precision_audit.parquet')
    es,compatibility,_=engines(earnings,count_data)
    write_table(base/'audit','earnings_compatibility',tagged(compatibility[compatibility.weight_mode.eq(PRIMARY)]))
    year_pairs=sorted({pair for kind,y0,y1 in comparisons() for pair in [(y0,y0),(y1,y0),(y0,y1),(y1,y1)]},key=lambda p:(p[1],p[0]))
    counterfactuals={};records=[]
    for rental_year,earnings_year in year_pairs:
        print(f'Direct counterfactual LP: rentals {rental_year}, earnings {earnings_year}',flush=True)
        for cost in costs[costs.year.eq(rental_year)].itertuples():
            for info in INFORMATION:
                engine=es[earnings_year,PRIMARY,info]
                if not engine.compatible:raise ValueError('Counterfactual earnings restrictions incompatible; no relaxation')
                for tau in map(F,cfg['thresholds']):
                    key=(rental_year,earnings_year,cost.city,cost.arrangement,cost.rental_specification,info,tau)
                    result=accessibility(engine,cost,tau);counterfactuals[key]=result
                    record=dict(rental_year=rental_year,earnings_year=earnings_year,city=cost.city,city_id=cost.city_id,
                        arrangement=cost.arrangement,rental_specification=cost.rental_specification,information_set=info,
                        tau=float(tau),tau_exact=str(tau),weight_mode=PRIMARY,rental_vintage=cost.vintage,
                        earnings_source_id=f'ispv_{earnings_year}_MZS_xlsx',a_cost_lo=cost.a_cost_lo,a_cost_hi=cost.a_cost_hi,
                        shared_cost_lo=cost.housing_cost_lo,shared_cost_hi=cost.housing_cost_hi)
                    for metric,value in result.items():record[metric]=float(value);record[metric+'_exact']=str(value)
                    records.append(record)
    write_table(base/'data','counterfactual_evaluations',tagged(pd.DataFrame(records)))
    index=pd.read_parquet(root/'panel_work/robustness/data/city_year_robustness.parquet')
    margins={(r.year,r.city,r.arrangement,r.rental_specification,r.information_set):r for r in index.itertuples()}
    units=sorted({(r.city,r.city_id,r.arrangement,r.rental_specification) for r in costs.itertuples()})
    margin_rows=[];decompositions=[]
    for kind,y0,y1 in comparisons():
        for city,city_id,arr,specification in units:
            for info in INFORMATION:
                key=dict(comparison=kind,initial_year=y0,final_year=y1,city=city,city_id=city_id,
                         arrangement=arr,rental_specification=specification,information_set=info,weight_mode=PRIMARY)
                old,new=[margins[y,city,arr,specification,info] for y in [y0,y1]]
                m=margin_components(old.cost_ratio_exact,old.critical_ratio_exact,new.cost_ratio_exact,new.critical_ratio_exact)
                assert abs(m['reconciliation_residual'])<2e-14
                np.testing.assert_allclose([m['initial_margin'],m['final_margin']],[old.identification_margin,new.identification_margin],rtol=0,atol=2e-14)
                margin_rows.append(dict(**key,**m))
                for tau in map(F,cfg['thresholds']):
                    values=[counterfactuals[ry,ey,city,arr,specification,info,tau] for ry,ey in [(y0,y0),(y1,y0),(y0,y1),(y1,y1)]]
                    for metric in METRICS:
                        v=[d[metric] for d in values];s=shapley(*v);reverse=shapley(v[3],v[2],v[1],v[0])
                        assert s['rental']==-reverse['rental'] and s['earnings']==-reverse['earnings']
                        rental_same=all(getattr(costmap[y0,city,arr,specification],f)==getattr(costmap[y1,city,arr,specification],f)
                            for f in ['a_cost_lo','a_cost_hi','housing_cost_lo','housing_cost_hi'])
                        if rental_same:assert s['rental']==0
                        if y0==y1:assert s['earnings']==0
                        record=dict(**key,tau=float(tau),tau_exact=str(tau),metric=metric,
                            rental_inputs_identical=rental_same,earnings_year_identical=y0==y1,
                            change=float(s['change']),rental_component=float(s['rental']),earnings_component=float(s['earnings']),
                            change_exact=str(s['change']),rental_component_exact=str(s['rental']),earnings_component_exact=str(s['earnings']),
                            reconciliation_residual=0.,reversal_consistent=True)
                        for label,value in zip(['v00','v10','v01','v11'],v):record[label]=float(value);record[label+'_exact']=str(value)
                        decompositions.append(record)
    write_table(base/'data','margin_decomposition',tagged(pd.DataFrame(margin_rows)))
    write_table(base/'data','accessibility_decomposition',tagged(pd.DataFrame(decompositions)))
    prior=pd.read_parquet(root/'panel_work/subgroup/data/selected_thresholds.parquet')
    prior=prior[prior.weight_mode.eq(PRIMARY)]
    reconciliation=[]
    for r in prior.itertuples():
        found=counterfactuals[r.year,r.year,r.city,r.arrangement,r.rental_specification,r.information_set,F(r.tau)]
        expected=dict(a_access_lo=r.a_access_lo,a_access_hi=r.a_access_hi,a_access_width=r.a_access_hi-r.a_access_lo,
            shared_access_lo=r.shared_access_lo,shared_access_hi=r.shared_access_hi,shared_access_width=r.shared_access_hi-r.shared_access_lo,
            gain_lo=r.gain_lo,gain_hi=r.gain_hi,gain_width=r.width)
        error=max(abs(float(found[k])-value) for k,value in expected.items())
        assert error<2e-14 and found['gain_lo']==F(r.lower_exact) and found['gain_hi']==F(r.upper_exact)
        reconciliation.append(dict(year=r.year,city=r.city,arrangement=r.arrangement,rental_specification=r.rental_specification,
            information_set=r.information_set,tau=r.tau,max_absolute_error=error,exact_signed_endpoints_match=True))
    write_table(base/'audit','observed_year_reconciliation',tagged(pd.DataFrame(reconciliation)))
    savings=costs.copy();factors=deflators.set_index('year').factor_to_2025_czk
    savings['cpi_factor_to_2025_czk']=savings.year.map(factors)
    for side in ['lo','hi']:savings['real_2025_saving_'+side]=savings['nominal_saving_'+side]*savings.cpi_factor_to_2025_czk
    savings['real_values_used_in_accessibility']=False
    write_table(base/'data','nominal_real_savings',savings)
    from .panel_decomposition_diagnostics import diagnostics
    diagnostics(root,base)
    stats=[dict(year=y,information_set=i,lp_solves=es[y,PRIMARY,i].solves,max_primal_violation=es[y,PRIMARY,i].max_primal_violation,
        max_rational_dual_gap=es[y,PRIMARY,i].max_certificate_gap,unresolved_signs=es[y,PRIMARY,i].unresolved_signs) for y in range(2019,2026) for i in INFORMATION]
    write_table(base/'audit','solver_diagnostics',tagged(pd.DataFrame(stats)))
    from .panel_decomposition_outputs import outputs
    outputs(root,base)
    manifest=dict(status='conditional_exploratory',scientifically_validated=False,strict_historical_gate_open=False,
        real_time_information_set=False,protected_files_before=protected,protected_files_after=preserve(root,base),
        counterfactual_year_combinations=len(year_pairs),counterfactual_evaluations=len(records),margin_rows=len(margin_rows),
        accessibility_decomposition_rows=len(decompositions),observed_reconciliations=len(reconciliation),
        counterfactual_bounds_interpolated=False,earnings_means_used=False,cpi_used_in_accessibility_or_margin=False)
    (base/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('Historical decomposition complete; all source-validation gates unchanged.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--acquire-cpi',action='store_true')
    args=parser.parse_args();run(Path(__file__).resolve().parents[2],acquire_cpi=args.acquire_cpi)
