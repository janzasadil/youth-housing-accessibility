"""Explicit conditional/exploratory mode; never opens the strict historical gate."""
import argparse
from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .historical import digest, exact_gain, positivity_ranges, shape_cost_bounds, write_table, existing_method_results

STATUS="conditional_exploratory"
PROBS=[.1,.25,.5,.75,.9]
ARRANGEMENTS={"A":(30,1,1),"S60":(60,3,2),"S75":(75,3,2)}


def tagged(frame):
    frame=frame.copy()
    frame["status"]=STATUS
    frame["scientifically_validated"]=False
    frame["strict_historical_gate_open"]=False
    frame["real_time_information_set"]=False
    return frame


def protect_prior(root,base):
    path=base/"preserved_inputs.json"
    if path.exists():
        prior=json.loads(path.read_text(encoding="utf-8"))
    else:
        manifest=json.loads((root/"panel_work/panel_release_manifest.json").read_text(encoding="utf-8"))
        prior=dict(manifest["sha256"])
        prior.update(manifest["original_canonical_preserved_sha256"])
        prior["panel_work/panel_release_manifest.json"]=digest(root/"panel_work/panel_release_manifest.json")
        prior.update({r["path"]:r["sha256"] for r in json.loads((root/"panel_work/download_manifest.json").read_text(encoding="utf-8")) if r.get("status")=="ok"})
        path.write_text(json.dumps(prior,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for name,value in prior.items():
        if digest(root/name)!=value:raise ValueError("Preserved input changed: "+name)
    return len(prior)


def specification(root,base):
    path=root/"config/panel_conditional.yaml"
    cfg=yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg["reference_years"]==list(range(2019,2026)) and cfg["reference_quarter"]==3
    assert cfg["sample"]=="balanced_matched" and cfg["gross_quantile_tolerance_czk"]==.5
    assert cfg["strict_historical_gate"]=="closed" and cfg["scientifically_validated"] is False
    assert cfg["primary_thresholds"]==[.3,.4]
    assert cfg["arrangements"]=={s:dict(area=a,category=k,occupants=n) for s,(a,k,n) in ARRANGEMENTS.items()}
    frozen=base/"provisional_specification.json"
    value=dict(specification=cfg,configuration_sha256=digest(path),status=STATUS)
    if frozen.exists():
        if json.loads(frozen.read_text(encoding="utf-8"))!=value:raise ValueError("Frozen provisional specification differs")
    else:frozen.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return cfg


def F(value):
    return value if isinstance(value,Q) else Q(str(value))


def marginal(cost_lo,cost_hi,tau,lower,upper):
    """Existing weak-quantile envelopes at the two ordered cost endpoints."""
    xlo,xhi=F(cost_lo)/tau,F(cost_hi)/tau
    cdf_upper=min([1.]+[p for p,l in zip(PROBS,lower) if l>=xhi])
    cdf_lower=max([0.]+[p for p,u in zip(PROBS,upper) if u<xlo])
    return 1-cdf_upper,1-cdf_lower


def evaluate_panel(panel,earnings,taus=None):
    taus=taus or [Q(i,100) for i in range(20,61)]
    annual={}
    for year,g in earnings[(earnings.sector=="MZS")&(earnings.age=="20_29")&(earnings.sex=="ALL")].groupby("year"):
        if len(g)!=1:raise ValueError("Nonunique annual benchmark")
        e=g.iloc[0]
        lower=[F(e[f"net_p{p}_lo"]) for p in [10,25,50,75,90]]
        upper=[F(e[f"net_p{p}_hi"]) for p in [10,25,50,75,90]]
        if not all(0<lower[i]<upper[i]<lower[i+1] for i in range(4)):raise ValueError("Overlapping/invalid earnings intervals")
        rq=min(upper[i+1]/lower[i] for i in range(4))
        annual[year]=(lower,upper,rq)
    summaries=[];points=[]
    for c in panel.itertuples():
        lower,upper,rq=annual[c.year]
        for info in ["constant_unit_rent","shape_fixed_anchors"]:
            a_bounds=shape_cost_bounds(30,c.a1,c.r1,1) if info.startswith("shape") else (30*c.r1,)*2
            al,au=map(F,a_bounds)
            for sid,(area,category,occupants) in ARRANGEMENTS.items():
                rent=getattr(c,f"r{category}");anchor=getattr(c,f"a{category}")
                bounds=shape_cost_bounds(area,anchor,rent,occupants) if info.startswith("shape") else (area*rent/occupants,)*2
                sl,su=map(F,bounds)
                identity=sid=="A"
                saved_lo,saved_hi=(Q(0),Q(0)) if identity else (al-su,au-sl)
                prop_lo,prop_hi=(Q(0),Q(0)) if identity else (1-su/al,1-sl/au)
                ratio=al/su
                any_positive=bool(not identity and ratio>rq)
                intervals=[] if identity else positivity_ranges(al,su,lower,upper)
                key=dict(year=c.year,city=c.city,city_id=c.city_id,reference_date=c.reference_date,
                    vintage=c.vintage,sample=c.sample,arrangement=sid,rental_specification=info,
                    specification_id="conditional-exploratory-2019-2025-v1",earnings_key=c.earnings_key)
                summaries.append(dict(**key,housing_cost_lo=float(sl),housing_cost_hi=float(su),
                    constant_unit_rent_cost=float(F(area)*F(rent)/occupants),a_cost_lo=float(al),a_cost_hi=float(au),
                    nominal_saving_lo=float(saved_lo),nominal_saving_hi=float(saved_hi),
                    proportional_saving_lo=float(prop_lo),proportional_saving_hi=float(prop_hi),
                    break_even_area_constant_price_m2=60*c.r1/c.r3,
                    break_even_area_scope="constant-unit-rent arithmetic; not shape-identified",
                    rq=float(rq),rq_exact=str(rq),minimum_proportional_cost_reduction=float(1-1/rq),
                    guaranteed_cost_ratio=float(ratio),guaranteed_cost_ratio_exact=str(ratio),
                    identification_margin=np.nan if identity else math.log(float(ratio))-math.log(float(rq)),
                    positive_lower_some_positive_tau=any_positive,positive_lower_tau_20_60=bool(intervals),
                    positive_tau_20_60_intervals=json.dumps(intervals,sort_keys=True),territories=c.territories,
                    source1=c.source1,source3=c.source3))
                for tau in taus:
                    alo,ahi=marginal(al,au,tau,lower,upper)
                    slo,shi=marginal(sl,su,tau,lower,upper)
                    gain_lo,gain_hi=(0.,0.) if identity else (
                        exact_gain(al/tau,su/tau,PROBS,lower,upper)[0],
                        exact_gain(au/tau,sl/tau,PROBS,lower,upper)[1])
                    points.append(dict(**key,tau=float(tau),tau_exact=str(tau),primary_threshold=tau in [Q(3,10),Q(2,5)],
                        required_net_lo=float(sl/tau),required_net_hi=float(su/tau),access_lo=slo,access_hi=shi,
                        a_access_lo=alo,a_access_hi=ahi,gain_lo=gain_lo,gain_hi=gain_hi))
    return tagged(pd.DataFrame(summaries)),tagged(pd.DataFrame(points))


def annual_tables(costs,points):
    rows=[]
    for (year,sid,info),g in costs.groupby(["year","arrangement","rental_specification"]):
        margins=g.identification_margin.dropna()
        rows.append(dict(year=year,arrangement=sid,rental_specification=info,cities=len(g),
            median_cost_lo=g.housing_cost_lo.median(),median_cost_hi=g.housing_cost_hi.median(),
            median_saving_lo=g.nominal_saving_lo.median(),median_saving_hi=g.nominal_saving_hi.median(),
            min_saving_lo=g.nominal_saving_lo.min(),max_saving_hi=g.nominal_saving_hi.max(),
            median_proportional_saving_lo=g.proportional_saving_lo.median(),median_proportional_saving_hi=g.proportional_saving_hi.median(),
            positive_guaranteed_saving_cities=int((g.nominal_saving_lo>0).sum()),
            positive_gain_some_tau_cities=int(g.positive_lower_some_positive_tau.sum()),
            positive_gain_tau_20_60_cities=int(g.positive_lower_tau_20_60.sum()),
            median_margin=margins.median() if len(margins) else np.nan,min_margin=margins.min() if len(margins) else np.nan,max_margin=margins.max() if len(margins) else np.nan,
            rq=g.rq.iloc[0],minimum_proportional_cost_reduction=g.minimum_proportional_cost_reduction.iloc[0]))
    access=[]
    for (year,sid,info,tau),g in points[points.primary_threshold].groupby(["year","arrangement","rental_specification","tau"]):
        access.append(dict(year=year,arrangement=sid,rental_specification=info,tau=tau,cities=len(g),
            median_access_lo=g.access_lo.median(),median_access_hi=g.access_hi.median(),
            min_access_lo=g.access_lo.min(),max_access_hi=g.access_hi.max(),
            median_gain_lo=g.gain_lo.median(),median_gain_hi=g.gain_hi.median(),
            positive_gain_lower_cities=int((g.gain_lo>0).sum()),negative_gain_upper_cities=int((g.gain_hi<0).sum())))
    return tagged(pd.DataFrame(rows)),tagged(pd.DataFrame(access))


def build(root):
    base=root/"panel_work/conditional";base.mkdir(parents=True,exist_ok=True)
    protect_prior(root,base);cfg=specification(root,base)
    panel=pd.read_parquet(root/"panel_work/data/processed/city_year_panel.parquet")
    panel=panel[(panel['sample']==cfg["sample"])&panel.year.isin(cfg["reference_years"])&panel.quarter.eq(3)].copy()
    assert len(panel)==91 and not panel.analysis_admissible.any()
    assert panel.groupby('year').territories.sum().eq(400).all()
    earnings=pd.read_parquet(root/"panel_work/data/processed/ispv_earnings_annual.parquet")
    costs,points=evaluate_panel(panel,earnings)
    annual,access=annual_tables(costs,points)
    write_table(base/"data","city_year_inputs",tagged(panel))
    write_table(base/"data","city_year_results",costs)
    write_table(base/"data","accessibility_sensitivity",points)
    write_table(base/"data","primary_accessibility_results",points[points.primary_threshold])
    keys=['year','city','city_id','reference_date','vintage','sample','arrangement','rental_specification','specification_id','earnings_key']
    combined=points.merge(costs.drop(columns=['status','scientifically_validated','strict_historical_gate_open','real_time_information_set']),on=keys,validate='many_to_one')
    write_table(base/'data','conditional_historical_analysis',combined)
    write_table(base/"tables","annual_monetary_margin_summary",annual)
    write_table(base/"tables","annual_accessibility_summary",access)
    # This is an explicitly authorized mode override, never a change to input admissibility.
    established=existing_method_results(panel,earnings,require_gate=False)
    new=points[points.primary_threshold&points.arrangement.isin(["S60","S75"])].merge(established,
        left_on=["year","city","arrangement","tau","rental_specification"],
        right_on=["year","city","arrangement","tau","information_set"],validate="one_to_one",suffixes=("_conditional","_established"))
    for field in ["gain_lo","gain_hi"]:
        np.testing.assert_allclose(new[field+"_conditional"],new[field+"_established"],rtol=0,atol=1e-14)
    write_table(base/"audit","established_method_reconciliation",tagged(new[["year","city","arrangement","tau","rental_specification","gain_lo_conditional","gain_hi_conditional","gain_lo_established","gain_hi_established"]]))
    from .panel_anomalies import investigate
    investigate(root,base)
    from .panel_conditional_figures import figures
    figures(root,base,costs,points,annual)
    if (base/'audit/documentation_manifest.json').exists():
        from .panel_source_audit import audit
        audit(root,base,online=False)
    from .panel_conditional_report import report
    report(root,base)
    protect_prior(root,base)
    print(f"Conditional results: {len(costs)} city-year/specification/arrangement rows; {len(points)} exact pointwise sensitivity rows. Strict gate remains closed.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["all","analysis","anomalies"],default="all")
    args=parser.parse_args();root=Path(__file__).resolve().parents[2]
    if args.stage=="anomalies":
        from .panel_anomalies import investigate
        investigate(root,root/"panel_work/conditional")
    else:build(root)


if __name__=="__main__":main()
