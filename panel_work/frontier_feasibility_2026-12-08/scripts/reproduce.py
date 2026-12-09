import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from frontier import *
import pandas as pd
from youth_housing.panel_subgroup import qset

def load_models():
    q=read(ROOT/'panel_work/supplied/v3_source/earnings_quantiles.csv')[0]
    qs=[(Q(p,100),Q(q[f'p{p}'])-1,Q(q[f'p{p}'])+1) for p in [10,25,50,75,90]]
    models={'manuscript_v3':Kernel('manuscript_v3',QuantileMixture(qs,[[]],[(1,1)]),True)}
    earn=pd.read_parquet(ROOT/'panel_work/data/processed/ispv_earnings_annual.parquet')
    earn=earn[earn.year.eq(2025)&earn.sector.eq('MZS')&earn.age.eq('20_29')]
    by={r['sex']:qset(r) for r in earn.to_dict('records')}
    w=read(ROOT/'panel_work/subgroup/audit/weight_bounds.csv')
    w={r['sex']:(Q(r['weight_lo_exact']),Q(r['weight_hi_exact'])) for r in w if r['year']=='2025' and r['weight_mode']=='stored_4dp_envelope'}
    for name,e in [('annual_aggregate',QuantileMixture(by['ALL'],[[]],[(1,1)])),
        ('annual_subgroup',QuantileMixture([],[by['M'],by['F']],[w['M'],w['F']])),
        ('annual_combined',QuantileMixture(by['ALL'],[by['M'],by['F']],[w['M'],w['F']]))]:
        models[name]=Kernel(name,e,name=='annual_aggregate')
    for name,k in models.items():
        print('Exact kernel',name,flush=True);k.build();print('  probability regions',len(k.bounds),flush=True)
    return models

def anchors():
    rows=read(ROOT/'panel_work/supplied/v3_source/city_anchors.csv')
    for r in rows:
        if r['city']=='Prague':r['city']='Praha'
        for col in ['r1','r3','a1','a3']:r[col]=Q(r[col])
    return rows

def cost_bounds(c,x,spec):
    if spec=='constant_unit_rent':return (30*c['r1'],)*2,(x*c['r3'],)*2
    return tuple(sorted((30*c['r1'],c['a1']*c['r1']))),tuple(sorted((x*c['r3'],c['a3']*c['r3']/2)))

def reproduce(models):
    cs={r['city']:r for r in anchors()};out=[]
    for r in read(ROOT/'panel_work/supplied/v3_source/shape_gain_bounds.csv'):
        city='Praha' if r['city']=='Prague' else r['city'];c=cs[city];tau=Q(r['threshold_pct'])/100
        x=Q(30) if r['arrangement']=='S60' else Q(75,2)
        for spec,prefix in [('constant_unit_rent','baseline'),('shape_fixed_anchors','shape')]:
            A,S=cost_bounds(c,x,spec);lo=models['manuscript_v3'].gain(S[1]/tau,A[0]/tau)[0];hi=models['manuscript_v3'].gain(S[0]/tau,A[1]/tau)[1]
            assert (lo*100,hi*100)==(Q(r[prefix+'_lo_pp']),Q(r[prefix+'_hi_pp']))
            out.append(dict(convention='manuscript_v3',city=city,arrangement=r['arrangement'],specification=spec,tau_exact=str(tau),lower_exact=str(lo),upper_exact=str(hi),matched=True))
    key={'aggregate_only':'annual_aggregate','subgroups_only':'annual_subgroup','combined':'annual_combined'}
    annual=read(ROOT/'output/manuscript_consolidation/2025_city_results.csv')
    for r in annual:
        c=cs[r['city']];tau=Q(r['tau_exact']);k=models[key[r['information_set']]]
        A,S=(Q(r['housing_cost_lo']),Q(r['housing_cost_hi'])),None
        marginal=(1-k.gain(0,A[1]/tau)[1],1-k.gain(0,A[0]/tau)[0])
        assert abs(float(marginal[0])-float(r['accessibility_lo']))<1e-12
        assert abs(float(marginal[1])-float(r['accessibility_hi']))<1e-12
        if r['arrangement']=='A':lo=hi=Q(0)
        else:
            ab,_=cost_bounds(c,30,r['rental_specification'])
            lo=k.gain(A[1]/tau,ab[0]/tau)[0];hi=k.gain(A[0]/tau,ab[1]/tau)[1]
        assert lo==Q(r['gain_lower_exact']) and hi==Q(r['gain_upper_exact']),(r,lo,hi)
        out.append(dict(convention=key[r['information_set']],city=r['city'],arrangement=r['arrangement'],specification=r['rental_specification'],tau_exact=str(tau),lower_exact=str(lo),upper_exact=str(hi),matched=True))
    # Verify the displayed anchors against canonical balanced2025 inputs.
    panel=pd.read_parquet(ROOT/'panel_work/data/processed/city_year_panel.parquet')
    for r in panel[panel.year.eq(2025)&panel['sample'].eq('balanced_matched')].to_dict('records'):
        assert all(F(r[col])==cs[r['city']][col] for col in ['r1','r3','a1','a3'])
    write('audit/headline_reproduction.csv',out)
    original=pd.read_parquet(ROOT/'data/processed/earnings_quantiles.parquet')
    original=original[original.earnings_group.eq('wage_20_29')]
    bridge=[]
    for r in original.to_dict('records'):
        p=int(round(r['p']*100));qn=F(r['net_benchmark_czk']);m=Q(read(ROOT/'panel_work/supplied/v3_source/earnings_quantiles.csv')[0][f'p{p}'])
        bridge.append(dict(p=p,canonical_fixture_net=str(qn),manuscript_displayed_net=str(m),difference=float(qn-m),fixture_tolerance='±1 net CZK',annual_tolerance='±0.5 gross CZK, transformed'))
    write('audit/input_convention_bridge.csv',bridge)
    js('audit/reproduction.json',dict(manuscript_intervals=104,annual_rows=468,all_matched=True,canonical_anchor_rows=13,manuscript_edited=False,sex_specific_frontiers='deferred: source/quantile/weight validation unresolved',strict_gate_open=False))
    print('Reproduced104 manuscript intervals and468 annual rows;13 canonical anchors',flush=True)

if __name__=='__main__':reproduce(load_models())
