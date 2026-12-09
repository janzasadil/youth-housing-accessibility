"""Trace minimizing endpoint restrictions and certify the 2019 combined example."""
from fractions import Fraction as Q
import json

import pandas as pd

from .historical import write_table
from .panel_conditional import tagged
from .subgroup_lp import rational as F


def diagnostics(root,base):
    annual=pd.read_parquet(root/'panel_work/robustness/tables/annual_critical_ratios.parquet')
    quantiles=pd.read_parquet(root/'panel_work/subgroup/data/quantile_inputs.parquet')
    rows=[];origins=[];changes=[]
    previous={}
    for r in annual.sort_values(['information_set','year']).itertuples():
        allowed=['ALL'] if r.information_set=='aggregate_only' else ['M','F'] if r.information_set=='subgroups_only' else ['ALL','M','F']
        q=quantiles[quantiles.year.eq(r.year)&quantiles.sex.isin(allowed)]
        signatures=[];values=[]
        for pair_id,pair in enumerate(json.loads(r.critical_pairs)):
            side_labels={}
            for side,field in [('left','left_exact'),('right','right_exact')]:
                value=F(pair[field]);labels=[]
                for source in q.itertuples():
                    for endpoint,col in [('lower','net_lo'),('upper','net_hi')]:
                        if F(getattr(source,col))==value:
                            label=f'{source.sex}_p{int(source.p*100)}_{endpoint}';labels.append(label)
                            origins.append(dict(year=r.year,information_set=r.information_set,pair_id=pair_id,side=side,
                                net_endpoint=float(value),net_endpoint_exact=str(value),restriction_label=label,
                                sex=source.sex,quantile_probability=source.p,endpoint_side=endpoint,
                                gross_center=source.gross,gross_tolerance_czk=source.gross_tolerance_czk,
                                source_id=source.source_id,source_sha256=source.source_sha256,
                                source_quantile_compatibility_verified=source.source_quantile_compatibility_verified))
                if not labels:raise AssertionError('Minimizing endpoint has no source restriction')
                side_labels[side]=sorted(labels)
            signature=' + '.join(side_labels['left'])+' -> '+' + '.join(side_labels['right'])
            signatures.append(signature);values.append((pair['left_exact'],pair['right_exact']))
            rows.append(dict(year=r.year,information_set=r.information_set,pair_id=pair_id,
                left_endpoint=float(F(pair['left_exact'])),right_endpoint=float(F(pair['right_exact'])),
                left_exact=pair['left_exact'],right_exact=pair['right_exact'],
                left_restrictions=json.dumps(side_labels['left']),right_restrictions=json.dumps(side_labels['right']),
                origin_signature=signature,minimum_probability=float(F(pair['lower_probability_exact'])),
                minimum_probability_exact=pair['lower_probability_exact'],critical_ratio=r.critical_ratio,
                critical_ratio_exact=r.critical_ratio_exact,critical_proportional_saving=r.critical_proportional_saving,
                critical_proportional_saving_exact=r.critical_proportional_saving_exact))
        old=previous.get(r.information_set)
        changes.append(dict(year=r.year,information_set=r.information_set,previous_year=None if old is None else old[0],
            minimizing_origin_signatures=json.dumps(sorted(signatures)),minimizing_endpoint_values=json.dumps(sorted(values)),
            structural_origin_change=False if old is None else sorted(signatures)!=old[1],
            endpoint_value_change=False if old is None else sorted(values)!=old[2],baseline=old is None))
        previous[r.information_set]=(r.year,sorted(signatures),sorted(values))
    pair_frame=pd.DataFrame(rows)
    write_table(base/'diagnostics','critical_minimizing_pairs',tagged(pair_frame))
    write_table(base/'diagnostics','critical_endpoint_origins',tagged(pd.DataFrame(origins)))
    write_table(base/'diagnostics','critical_pair_transitions',tagged(pd.DataFrame(changes)))
    row=pair_frame[pair_frame.year.eq(2019)&pair_frame.information_set.eq('combined')].iloc[0]
    u,v=F(row.left_exact),F(row.right_exact)
    q=quantiles[quantiles.year.eq(2019)]
    pm=max(F(r.p) for r in q[q.sex.eq('M')].itertuples() if F(r.net_hi)<=v)
    pf=max(F(r.p) for r in q[q.sex.eq('F')].itertuples() if F(r.net_hi)<=v)
    pa=min(F(r.p) for r in q[q.sex.eq('ALL')].itertuples() if F(r.net_lo)>=u)
    weights=pd.read_parquet(root/'panel_work/subgroup/audit/weight_bounds.parquet')
    w=weights[weights.year.eq(2019)&weights.sex.eq('F')&weights.weight_mode.eq('stored_4dp_envelope')].iloc[0]
    candidates=[((1-F(wi))*pm+F(wi)*pf-pa,F(wi)) for wi in [w.weight_lo_exact,w.weight_hi_exact]]
    probability,worst_weight=min(candidates)
    assert probability==F(row.minimum_probability_exact)>0
    result=dict(status='conditional_exploratory',scientifically_validated=False,strict_historical_gate_open=False,real_time_information_set=False,
        year=2019,information_set='combined',left_net_exact=str(u),right_net_exact=str(v),
        left_origin=row.left_restrictions,right_origin=row.right_restrictions,
        aggregate_cdf_upper_below_left_exact=str(pa),male_cdf_lower_at_right_exact=str(pm),
        female_cdf_lower_at_right_exact=str(pf),minimizing_female_weight_exact=str(worst_weight),
        certificate_mass_exact=str(probability),lp_minimum_mass_exact=row.minimum_probability_exact,
        critical_ratio_exact=str(v/u),critical_proportional_saving_exact=str(1-u/v),
        explanation='F(v)>=0.75*(1-wF)+0.90*wF; F(u-)<=0.75, hence P([u,v])>=0.15*wF>0. This equals the sharp LP value.',
        economic_explanation_identified=False)
    (base/'diagnostics/combined_2019_certificate.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return pair_frame
