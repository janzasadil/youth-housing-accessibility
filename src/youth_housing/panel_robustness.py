"""Conditional generalized critical ratios and independent log-rent robustness."""
from fractions import Fraction as Q
import json
from pathlib import Path
import math

import pandas as pd
import yaml

from .historical import digest, write_table
from .panel_conditional import tagged
from .panel_subgroup import engines, PRIMARY, INFORMATION
from .subgroup_lp import QuantileMixture, rational as F
from .critical_ratio import CriticalRatio


def preserve(root,base):
    path=base/'preserved_inputs.json'
    if path.exists():prior=json.loads(path.read_text(encoding='utf-8'))
    else:
        old=root/'panel_work/subgroup'
        prior=json.loads((old/'preserved_inputs.json').read_text(encoding='utf-8'))
        prior.update(json.loads((old/'delivery_manifest.json').read_text(encoding='utf-8'))['sha256'])
        for p in [old/'delivery_manifest.json',root/'output/conditional_subgroup_analysis_2026-12-06.zip',
                  root/'output/conditional_subgroup_analysis_2026-12-06.receipt.json']:
            prior[p.relative_to(root).as_posix()]=digest(p)
        path.write_text(json.dumps(prior,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for p,h in prior.items():
        if digest(root/p)!=h:raise ValueError('Protected prior artifact changed: '+p)
    return len(prior)


def summary(critical):
    ratio=critical.ratio
    ties=[dict(left_exact=str(u),right_exact=str(v),lower_probability_exact=str(p)) for u,v,p in critical.positive if v/u==ratio]
    return dict(critical_ratio=float(ratio),critical_ratio_exact=str(ratio),
        critical_proportional_saving=float(1-1/ratio),critical_proportional_saving_exact=str(1-1/ratio),
        saving_boundary_attained=False,critical_pairs=json.dumps(ties,sort_keys=True),
        endpoints=len(critical.endpoints),closed_intervals=len(critical.intervals),
        positive_closed_intervals=len(critical.positive),compatible=True,
        critical_pair_minimum_attained=True,positivity_requires_cost_ratio_strictly_greater=True)


def displayed_engines(weights_override=None):
    p=[.1,.25,.5,.75,.9]
    net=lambda v:[(pi,(Q(x)-Q(1,2))*Q('0.734')+2570,(Q(x)+Q(1,2))*Q('0.734')+2570) for pi,x in zip(p,v)]
    a=net([24871,32091,40361,50771,65069]);m=net([25196,33664,42105,53117,68706]);f=net([24444,30500,37808,47241,59406])
    w=Q('153.2')/Q('379.9');weights=weights_override or [(1-w,1-w),(w,w)]
    return dict(zip(INFORMATION,[QuantileMixture(a,[[]],[(1,1)]),QuantileMixture([],[m,f],weights),QuantileMixture(a,[m,f],weights)]))


def run(root):
    base=root/'panel_work/robustness';base.mkdir(parents=True,exist_ok=True)
    protected=preserve(root,base)
    cfg=yaml.safe_load((root/'config/panel_robustness.yaml').read_text(encoding='utf-8'))
    assert cfg['reference_years']==list(range(2019,2026)) and cfg['earnings_information_sets']==INFORMATION
    assert cfg['weight_mode']==PRIMARY and cfg['fixed_thresholds']==[.3,.4]
    assert cfg['scientifically_validated'] is False and cfg['strict_historical_gate_open'] is False
    assert cfg['perturbation']['reference_areas']=='fixed' and cfg['perturbation']['earnings_information']=='fixed'
    assert cfg['perturbation']['domain']=='independent_delta1_delta3_in_closed_minus_rho_plus_rho_box'
    frozen=dict(specification=cfg,configuration_sha256=digest(root/'config/panel_robustness.yaml'))
    spec=base/'specification.json'
    if spec.exists():assert json.loads(spec.read_text(encoding='utf-8'))==frozen
    else:spec.write_text(json.dumps(frozen,indent=2)+'\n',encoding='utf-8')
    earnings=pd.read_parquet(root/'panel_work/data/processed/ispv_earnings_annual.parquet')
    earnings=earnings[earnings.sector.eq('MZS')&earnings.age.eq('20_29')]
    counts=pd.read_parquet(root/'panel_work/subgroup/audit/count_precision_audit.parquet')
    all_engines,compatibility,_=engines(earnings,counts)
    write_table(base/'audit','compatibility',compatibility[compatibility.weight_mode.eq(PRIMARY)].pipe(tagged))
    analyses={};annual=[];intervals=[];endpoints=[];adjacent=[]
    for year in cfg['reference_years']:
        print(f'Certified critical ratios: {year}',flush=True)
        for info in INFORMATION:
            engine=all_engines[year,PRIMARY,info]
            if not engine.compatible:
                annual.append(dict(year=year,information_set=info,weight_mode=PRIMARY,compatible=False))
                continue
            critical=CriticalRatio(engine)
            records=critical.evaluate();analyses[year,info]=critical
            key=dict(year=year,information_set=info,weight_mode=PRIMARY)
            intervals.extend(dict(**key,**r) for r in records)
            endpoints.extend(dict(**key,endpoint_index=i,net_endpoint=float(e),net_endpoint_exact=str(e)) for i,e in enumerate(critical.endpoints))
            annual.append(dict(**key,**summary(critical)))
            if info=='aggregate_only':
                qs=engine.aggregate
                analytical=min(qs[i+1][2]/qs[i][1] for i in range(len(qs)-1))
                assert analytical==critical.ratio
                adjacent.append(dict(year=year,lp_ratio_exact=str(critical.ratio),analytical_ratio_exact=str(analytical),exactly_equal=True))
    write_table(base/'data','closed_interval_bounds',tagged(pd.DataFrame(intervals)))
    write_table(base/'data','ordered_endpoints',tagged(pd.DataFrame(endpoints)))
    write_table(base/'tables','annual_critical_ratios',tagged(pd.DataFrame(annual)))
    write_table(base/'audit','aggregate_adjacent_ratio_reconciliation',tagged(pd.DataFrame(adjacent)))
    display=[]
    for info,engine in displayed_engines().items():
        critical=CriticalRatio(engine);critical.evaluate()
        display.append(dict(input_set='displayed_gross_quantiles_fixed_displayed_counts',year=2025,information_set=info,**summary(critical)))
        assert round(100*(1-1/float(critical.ratio)),2)==dict(aggregate_only=18.86,subgroups_only=17.69,combined=13.56)[info]
        full=analyses[2025,info]
        display.append(dict(input_set='historical_full_precision_coherent_count_envelope',year=2025,information_set=info,**summary(full)))
    weights=all_engines[2025,PRIMARY,'combined'].weights
    for info,engine in displayed_engines(weights).items():
        critical=CriticalRatio(engine);critical.evaluate()
        display.append(dict(input_set='displayed_quantiles_primary_weights',year=2025,information_set=info,**summary(critical)))
    wf=Q('153.2')/Q('379.9');display_weights=[(1-wf,1-wf),(wf,wf)]
    for info in INFORMATION:
        old_engine=all_engines[2025,PRIMARY,info]
        fixed_engine=QuantileMixture(old_engine.aggregate,old_engine.groups,
                                    [(1,1)] if info=='aggregate_only' else display_weights)
        critical=CriticalRatio(fixed_engine);critical.evaluate()
        display.append(dict(input_set='full_precision_quantiles_displayed_weights',year=2025,information_set=info,**summary(critical)))
    write_table(base/'audit','displayed_2025_reconciliation',tagged(pd.DataFrame(display)))
    costs=pd.read_parquet(root/'panel_work/subgroup/data/rental_cost_inputs.parquet')
    assert len(costs)==364 and set(costs.arrangement)==set(cfg['arrangements'])
    assert set(costs.rental_specification)==set(cfg['rental_specifications'])
    previous=pd.read_parquet(root/'panel_work/subgroup/data/threshold_existence.parquet')
    existence={(r.year,r.city,r.rental_specification,r.arrangement,r.information_set):r.positive_lower_any_tau for r in previous.itertuples()}
    city=[];fixed=[];reconcile=[]
    for row in costs.itertuples():
        for info in INFORMATION:
            key=dict(year=row.year,city=row.city,city_id=row.city_id,rental_specification=row.rental_specification,arrangement=row.arrangement,
                vintage=row.vintage,weight_mode=PRIMARY,information_set=info)
            if (row.year,info) not in analyses:
                city.append(dict(**key,compatible=False));continue
            critical=analyses[row.year,info]
            result=critical.global_robustness(row.a_cost_lo,row.housing_cost_hi)
            old=existence[row.year,row.city,row.rental_specification,row.arrangement,info]
            assert result['positive_any_tau']==old
            city.append(dict(**key,compatible=True,a_cost_lower=row.a_cost_lo,shared_cost_upper=row.housing_cost_hi,
                critical_ratio_exact=str(critical.ratio),critical_ratio=float(critical.ratio),**result))
            reconcile.append(dict(**key,ratio_criterion=result['positive_any_tau'],existing_continuum=old,agrees=True))
            for tau in map(F,cfg['fixed_thresholds']):
                fixed.append(dict(**key,tau=float(tau),tau_exact=str(tau),**critical.fixed_threshold(row.a_cost_lo,row.housing_cost_hi,tau)))
    write_table(base/'data','city_year_robustness',tagged(pd.DataFrame(city)))
    write_table(base/'data','fixed_threshold_robustness',tagged(pd.DataFrame(fixed)))
    write_table(base/'audit','continuum_existence_reconciliation',tagged(pd.DataFrame(reconcile)))
    # Independent prior continuum records retain the original LP certificates.
    partition=pd.read_parquet(root/'panel_work/subgroup/data/threshold_partition.parquet')
    costmap={(r.year,r.city,r.rental_specification,r.arrangement):r for r in costs.itertuples()}
    audit=[]
    for (year,info),g in partition.groupby(['year','information_set']):
        critical=analyses[year,info];same_value=0
        for row in g.itertuples():
            c=costmap[year,row.city,row.rental_specification,row.arrangement]
            tau=F(row.representative_tau_exact);s,a=F(c.housing_cost_hi)/tau,F(c.a_cost_lo)/tau
            core=critical.core(s,a)
            found=core is not None and core['certified_positive']
            assert found==(row.positive_lower_status=='positive')
            if s<=a:
                exact=Q(0) if core is None else F(core['lower_probability_exact'])
                assert exact==F(row.lower_exact)
                same_value+=1
        audit.append(dict(year=year,information_set=info,prior_continuum_records=len(g),signs_agree=len(g),
                          exact_closed_core_lower_value_comparisons=same_value))
    write_table(base/'audit','all_continuum_cell_verification',tagged(pd.DataFrame(audit)))
    stats=[dict(year=y,information_set=i,lp_solves=c.engine.solves,max_primal_violation=c.engine.max_primal_violation,
                max_rational_dual_gap=c.engine.max_certificate_gap,unresolved_signs=c.engine.unresolved_signs) for (y,i),c in analyses.items()]
    write_table(base/'audit','solver_diagnostics',tagged(pd.DataFrame(stats)))
    from .panel_robustness_outputs import outputs
    outputs(root,base)
    manifest=dict(status='conditional_exploratory',scientifically_validated=False,strict_historical_gate_open=False,real_time_information_set=False,
        protected_files_before=protected,protected_files_after=preserve(root,base),configuration_sha256=frozen['configuration_sha256'],
        closed_intervals=len(intervals),annual_information_sets=len(annual),city_year_rows=len(city),fixed_threshold_rows=len(fixed),
        prior_continuum_records_verified=len(partition),means_used=False,
        perturbation='independent category-specific closed log-rent box; areas and earnings fixed')
    (base/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('Critical ratios and log-rent robustness complete; source-validation gates unchanged.',flush=True)


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
