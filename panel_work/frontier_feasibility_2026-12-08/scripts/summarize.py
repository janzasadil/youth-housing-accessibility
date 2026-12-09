import sys,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from frontier import *
from reproduce import anchors
import pandas as pd

def main():
    t=pd.read_csv(BASE/'tables/inverse_target_savings.csv')
    a=pd.read_parquet(BASE/'data/joint_area_targets.parquet')
    d=pd.read_csv(BASE/'tables/discrete_arrangements.csv');cmb=pd.read_csv(BASE/'tables/joint_combinations.csv')
    eq=pd.read_csv(BASE/'tables/equal_expenditure_areas.csv')
    summaries=[]
    for (model,scope,tau,g),z in t[t.tau.isin([.3,.4])].groupby(['model','scope','tau','target_pp']):
        gg=z[z.guaranteed_attainable];pp=z[z.possible_attainable]
        summaries.append(dict(model=model,scope=scope,tau=tau,target_pp=g,
            guaranteed_cities=len(gg),guaranteed_city_names='; '.join(gg.city),possible_cities=len(pp),possible_city_names='; '.join(pp.city),
            guaranteed_saving_min=gg.guaranteed_saving_infimum_czk.min() if len(gg) else None,
            guaranteed_saving_max=gg.guaranteed_saving_infimum_czk.max() if len(gg) else None,
            possible_zero_unattained=int(((pp.possible_saving_infimum_czk==0)&~pp.possible_minimum_attained).sum())))
    write('tables/primary_threshold_summary.csv',summaries)
    combinations=[]
    for key,z in cmb[cmb.tau.isin([.3,.4])].groupby(['model','rental_specification','tau']):
        row=dict(model=key[0],rental_specification=key[1],tau=key[2])
        for col in ['equal_area_positive_guaranteed','equal_area_positive_possible','greater_area_positive_guaranteed','greater_area_positive_possible','gain5pp_without_less_area_guaranteed','gain10pp_without_less_area_guaranteed']:
            row[col+'_count']=int(z[col].sum());row[col+'_cities']='; '.join(z.loc[z[col],'city'])
        combinations.append(row)
    write('tables/joint_combination_summary.csv',combinations)
    table=[]
    for (model,city,tau,g),z in t[t.target_pp.isin([5.,10.])].groupby(['model','city','tau','target_pp']):
        rental=d[(d.model==model)&(d.city==city)&(d.tau==tau)&(d.rental_specification=='shape_fixed_anchors')].set_index('arrangement')
        er=eq[(eq.model==model)&(eq.city==city)].iloc[0]
        row=dict(model=model,city=city,tau=tau,target_gain_pp=g,alone_cost_lower=rental.loc['A','alone_cost_lo'],alone_cost_upper=rental.loc['A','alone_cost_hi'],
            s60_savings_lower=rental.loc['S60','saving_lo'],s60_savings_upper=rental.loc['S60','saving_hi'],s75_savings_lower=rental.loc['S75','saving_lo'],s75_savings_upper=rental.loc['S75','saving_hi'],
            constant_equal_expenditure_area=er.constant_equal_expenditure_area,shape_guaranteed_equal_expenditure_area=er.shape_guaranteed_equal_expenditure_area,
            observed_size_domain_verified=False,source_status='conditional identification; annual source gates remain closed')
        for scope,label in [('fixed_reference','fixed'),('linked_baseline_interval','linked_robust')]:
            r=z[z.scope==scope].iloc[0]
            for col in ['guaranteed_saving_infimum_czk','guaranteed_minimum_attained','guaranteed_attainable','possible_saving_infimum_czk','possible_minimum_attained','possible_attainable']:row[label+'_'+col]=r[col]
        ar=a[(a.model==model)&(a.city==city)&(a.tau==tau)&(a.target_pp==g)]
        for spec,label in [('constant_unit_rent','conditional_area'),('shape_fixed_anchors','full_shape_area')]:
            r=ar[ar.rental_specification==spec].iloc[0]
            for col in ['guaranteed_area_sup_m2','guaranteed_maximum_attained','guaranteed_area_status','possible_area_sup_m2','possible_maximum_attained','possible_area_status']:row[label+'_'+col]=r[col]
        table.append(row)
    pd.DataFrame(table).to_csv(BASE/'tables/city_frontier_results.csv',index=False,float_format='%.17g',encoding='utf-8-sig')
    primary=pd.DataFrame(table);primary=primary[(primary.model=='manuscript_v3')&primary.tau.isin([.3,.4])]
    primary.to_csv(BASE/'tables/manuscript_primary_city_table.csv',index=False,float_format='%.17g',encoding='utf-8-sig')
    criteria=[]
    for scope in ['fixed_reference','linked_baseline_interval']:
        for tau,g in itertools.product([.3,.4],[5.,10.]):
            z=t[(t.model=='manuscript_v3')&(t.scope==scope)&(t.tau==tau)&(t.target_pp==g)&t.guaranteed_attainable].copy()
            base={r['city']:float(30*r['r1']) for r in anchors()}
            relative=[r.guaranteed_saving_infimum_czk/base[r.city] for r in z.itertuples()]
            spread=float(z.guaranteed_saving_infimum_czk.max()-z.guaranteed_saving_infimum_czk.min()) if len(z) else 0
            relspread=max(relative)-min(relative) if relative else 0
            for nc,czk,rel in itertools.product([1,3,7],[250,500,1000],[.025,.05,.1]):
                criteria.append(dict(scope=scope,tau=tau,target_pp=g,required_cities=nc,spread_czk_cutoff=czk,spread_proportion_cutoff=rel,
                    finite_guarantee_cities=len(z),actual_spread_czk=spread,actual_spread_proportion=relspread,
                    passes_numeric_screen=len(z)>=nc and(spread>=czk or relspread>=rel),
                    area_support_screen_passes=False))
    write('tables/informativeness_criteria_sensitivity.csv',criteria)
    # Matched-center tolerance diagnostic: isolates rounding, without promoting exact knots.
    from reproduce import load_models
    primaryk=load_models()['manuscript_v3'];q=primaryk.engine.aggregate
    point=Kernel('diagnostic_exact_displayed_knots',QuantileMixture([(p,(l+u)/2,(l+u)/2) for p,l,u in q],[[]],[(1,1)]),True).build()
    rounding=[]
    for c,tau,g in itertools.product(anchors(),[Q(3,10),Q(2,5)],[Q(1,20),Q(1,10)]):
        A=30*c['r1'];lo,hi=sorted((A,c['a1']*c['r1']))
        for scope,ab in [('fixed_reference',(A,A)),('linked_baseline_interval',(lo,hi))]:
            d0,at0=point.inverse(*ab,tau,g,0);d1,at1=primaryk.inverse(*ab,tau,g,0)
            rounding.append(dict(city=c['city'],tau_exact=str(tau),target_pp=float(100*g),scope=scope,exact_knots_saving= numeric(d0),tolerance1_saving=numeric(d1),
                difference_czk=None if d0 is None or d1 is None else float(d1-d0),attainability_changes=(d0 is None)!=(d1 is None),
                exact_knots_preferred=False,scope_note='same displayed centers; tolerance diagnostic only'))
    write('audit/rounding_sensitivity.csv',rounding)
    print('Primary summaries',[(r['scope'],r['tau'],r['target_pp'],r['guaranteed_cities'],r['guaranteed_saving_min'],r['guaranteed_saving_max']) for r in summaries if r['model']=='manuscript_v3' and r['target_pp'] in [5,10]])

if __name__=='__main__':
    from build import numeric
    main()
