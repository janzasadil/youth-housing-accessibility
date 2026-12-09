import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from frontier import *
from reproduce import load_models,reproduce,anchors,cost_bounds
import pandas as pd

TARGETS=[Q(x,100) for x in [1,5,10,15,20]]

def numeric(x):return None if x is None else float(x)
def exact(x):return '' if x is None else str(x)
def inverse_at(rows,g):return next(r for r in rows if r['g_lo']<g<=r['g_hi'])

def area_frontier(k,c,tau,g,spec,kind):
    ab,_=cost_bounds(c,30,spec);A=ab[kind]
    d,att=k.inverse(A,A,tau,g,kind)
    if d is None:return None,False,'unattainable'
    budget=A-d;ref=c['a3']*c['r3']/2
    if spec=='shape_fixed_anchors':
        if kind==0 and (budget<ref or budget==ref and not att):return None,False,'unattainable'
        if kind==1 and (budget>ref or budget==ref and att):return None,False,'unbounded_under_shape_class'
    x=budget/c['r3']
    if x<=0:return None,False,'no_positive_floor_area'
    return x,att,'maximum_attained' if att else 'supremum_unattained'

def improves(value,att,status,strict=False):
    if status=='unbounded_under_shape_class':return True
    return value is not None and (value>30 or not strict and value==30 and att)

def save_large(name,rows):
    f=pd.DataFrame(rows);f.to_parquet(BASE/f'data/{name}.parquet',index=False,compression='zstd')
    return len(f)

def main():
    models=load_models();reproduce(models)
    direct=[];inverse=[];targets=[];areas=[];complete_area=[];discrete=[];combinations=[];checks=[];equal=[]
    for model,k in models.items():
        for c in anchors():
            city=c['city'];A0=30*c['r1'];AL,AU=sorted((A0,c['a1']*c['r1']));r=c['r3'];xref=c['a3']/2
            equal.append(dict(model=model,city=city,baseline_reference_czk=float(A0),alone_cost_lower=float(AL),alone_cost_upper=float(AU),
                reference_area_per_person=30,shared_anchor_area_per_person=float(xref),
                constant_equal_expenditure_area=float(A0/r),constant_area_change=float(c['r1']/r-1),
                shape_guaranteed_equal_expenditure_area=float(AL/r) if xref*r<=AL else None,
                shape_possible_area_status='unbounded_under_shape_class' if xref*r<=AU else 'finite',
                market_size_domain_verified=False,scope='rent_only_accounting_counterfactual'))
            for ti in range(20,61):
                tau=Q(ti,100);key=dict(model=model,city=city,tau=ti/100,tau_exact=str(tau),conditional=True,scientific_source_gate_open=False)
                for scope,bounds in [('fixed_reference',(A0,A0)),('linked_baseline_interval',(AL,AU))]:
                    low=k.inverse_steps(*bounds,tau,0);high=k.inverse_steps(*bounds,tau,1)
                    for kind,rs in [('guaranteed',low),('possible',high)]:
                        for row in rs:
                            inverse.append(dict(**key,scope=scope,bound=kind,target_lower_exclusive=exact(row['g_lo']),target_upper_inclusive=exact(row['g_hi']),
                                saving_infimum_czk=numeric(row['d']),saving_infimum_exact=exact(row['d']),minimum_attained=row['attained'],
                                target_attainable=row['d'] is not None,saving_domain_upper_czk=float(bounds[0])))
                    steps=direct_steps(low,high,bounds[0]);prev=(Q(0),Q(0))
                    for row in steps:
                        assert 0<=row['lower']<=row['upper']<=1
                        assert all(a<=b for a,b in zip(prev,(row['lower'],row['upper'])));prev=(row['lower'],row['upper'])
                        assert row['upper']<=k.gain(0,bounds[1]/tau)[1]
                        assert row['lower']<=k.gain(0,bounds[0]/tau)[0]
                        direct.append(dict(**key,scope=scope,cell=row['cell'],saving_left_exact=exact(row['left']),saving_right_exact=exact(row['right']),
                            saving_left_czk=float(row['left']),saving_right_czk=float(row['right']),lower=float(row['lower']),upper=float(row['upper']),lower_exact=exact(row['lower']),upper_exact=exact(row['upper'])))
                        # Every primary-threshold cell is independently enumerated in A.
                        if ti in [30,40]:
                            other=linked_direct_independent(k,*bounds,tau,row['at'])
                            assert other==(row['lower'],row['upper']),(key,scope,row,other)
                            checks.append(dict(**key,scope=scope,saving_exact=exact(row['at']),matched=True))
                    for g in TARGETS:
                        l,h=inverse_at(low,g),inverse_at(high,g)
                        targets.append(dict(**key,scope=scope,target_pp=float(100*g),
                            guaranteed_saving_infimum_czk=numeric(l['d']),guaranteed_saving_exact=exact(l['d']),guaranteed_minimum_attained=l['attained'],guaranteed_attainable=l['d'] is not None,
                            possible_saving_infimum_czk=numeric(h['d']),possible_saving_exact=exact(h['d']),possible_minimum_attained=h['attained'],possible_attainable=h['d'] is not None))
                for spec in ['constant_unit_rent','shape_fixed_anchors']:
                    ab,_=cost_bounds(c,30,spec)
                    discrete.append(dict(**key,rental_specification=spec,arrangement='A',area_per_person=30.,
                        alone_cost_lo=float(ab[0]),alone_cost_hi=float(ab[1]),shared_cost_lo=float(ab[0]),shared_cost_hi=float(ab[1]),
                        saving_lo=0.,saving_hi=0.,gain_lo=0.,gain_hi=0.,gain_lo_exact='0',gain_hi_exact='0',observed_market_opportunity=False))
                    for arr,x in [('S60',Q(30)),('S75',Q(75,2))]:
                        _,sb=cost_bounds(c,x,spec);lo=k.gain(sb[1]/tau,ab[0]/tau)[0];hi=k.gain(sb[0]/tau,ab[1]/tau)[1]
                        discrete.append(dict(**key,rental_specification=spec,arrangement=arr,area_per_person=float(x),
                            alone_cost_lo=float(ab[0]),alone_cost_hi=float(ab[1]),shared_cost_lo=float(sb[0]),shared_cost_hi=float(sb[1]),
                            saving_lo=float(ab[0]-sb[1]),saving_hi=float(ab[1]-sb[0]),
                            gain_lo=float(lo),gain_hi=float(hi),gain_lo_exact=str(lo),gain_hi_exact=str(hi),
                            observed_market_opportunity=False))
                    for g in TARGETS:
                        record=dict(**key,rental_specification=spec,target_pp=float(100*g))
                        for kind,label in [(0,'guaranteed'),(1,'possible')]:
                            x,att,status=area_frontier(k,c,tau,g,spec,kind)
                            record.update({label+'_area_sup_m2':numeric(x),label+'_area_exact':exact(x),label+'_maximum_attained':att,label+'_area_status':status})
                        areas.append(record)
                    for kind,label in [(0,'guaranteed'),(1,'possible')]:
                        previous=Q(0);local=[]
                        for g in sorted(set(k.levels[kind])|{Q(1)}):
                            x,att,status=area_frontier(k,c,tau,g,spec,kind)
                            if local and (local[-1]['area_sup_exact'],local[-1]['maximum_attained'],local[-1]['status'])==(exact(x),att,status):local[-1]['target_upper_inclusive']=exact(g)
                            else:local.append(dict(**key,rental_specification=spec,bound=label,target_lower_exclusive=exact(previous),target_upper_inclusive=exact(g),area_sup_m2=numeric(x),area_sup_exact=exact(x),maximum_attained=att,status=status))
                            previous=g
                        complete_area.extend(local)
                    posg=min(k.levels[0]);xg,ag,sg=area_frontier(k,c,tau,posg,spec,0)
                    posp=min(k.levels[1]);xp,ap,sp=area_frontier(k,c,tau,posp,spec,1)
                    _,sb=cost_bounds(c,Q(30),spec)
                    eqlo=k.gain(sb[1]/tau,ab[0]/tau)[0];eqhi=k.gain(sb[0]/tau,ab[1]/tau)[1]
                    x5,a5,s5=area_frontier(k,c,tau,Q(1,20),spec,0);x10,a10,s10=area_frontier(k,c,tau,Q(1,10),spec,0)
                    combinations.append(dict(**key,rental_specification=spec,equal_area_positive_guaranteed=eqlo>0,equal_area_positive_possible=eqhi>0,
                        greater_area_positive_guaranteed=improves(xg,ag,sg,True),greater_area_positive_possible=improves(xp,ap,sp,True),
                        gain5pp_without_less_area_guaranteed=improves(x5,a5,s5),gain10pp_without_less_area_guaranteed=improves(x10,a10,s10),
                        market_size_domain_verified=False))
            print('Frontiers',model,city,flush=True)
    counts={n:save_large(n,rs) for n,rs in [('direct_frontier_steps',direct),('complete_inverse_frontier',inverse),('joint_area_targets',areas),('complete_joint_area_frontier',complete_area)]}
    write('tables/inverse_target_savings.csv',targets);write('tables/discrete_arrangements.csv',discrete);write('tables/joint_combinations.csv',combinations);write('tables/equal_expenditure_areas.csv',equal)
    write('audit/independent_breakpoint_checks.csv',checks)
    js('audit/build_summary.json',dict(**counts,target_rows=len(targets),area_rows=len(areas),independent_cost_breakpoint_checks=len(checks),cities=13,thresholds=41,models=list(models),frontiers_sharp_conditional_on_maintained_sets=True,market_area_domain_verified=False))

if __name__=='__main__':main()
