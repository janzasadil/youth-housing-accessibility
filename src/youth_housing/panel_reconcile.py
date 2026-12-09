"""Independent original-source reproduction and explicit manuscript/vintage diffs."""
import json
from fractions import Fraction as Q
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from .historical import digest,extract_workbook,write_table,exact_gain,positivity_ranges,sources


def reproduce(root):
    dest=root/"panel_work/reproduction_2025"
    for folder in ["config","data/processed","audit","results/plot_data","results/figures","results/tables","report"]:
        (dest/folder).mkdir(parents=True,exist_ok=True)
    for name in ["config/study.yaml","config/source_mappings.yaml","config/controlled_sharing.yaml","data/manifest.csv"]:
        shutil.copyfile(root/name,dest/name)
    for rec in pd.read_csv(root/"data/manifest.csv").to_dict("records"):
        target=dest/rec["local_path"];target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(root/rec["local_path"],target)
        assert digest(target)==rec["sha256"]
    for stage in ["clean","analyze"]:
        run=subprocess.run([sys.executable,"-m","youth_housing.pipeline","--config",str(dest/"config/study.yaml"),"--stage",stage],
                           capture_output=True,text=True,encoding="utf-8",cwd=root)
        (dest/(stage+".log")).write_text(run.stdout+run.stderr,encoding="utf-8")
        if run.returncode:raise RuntimeError("Original pipeline failed: "+stage)


def reconcile(root):
    work=root/"panel_work";out=work/"results";out.mkdir(exist_ok=True)
    checks=json.loads((root/"audit/publication_input_checksums.json").read_text(encoding="utf-8"))
    reproduction=[]
    for name,expected in checks.items():
        p=work/"reproduction_2025"/name
        reproduction.append(dict(path=name,expected_sha256=expected,reproduced_sha256=digest(p) if p.exists() else None,
                                 byte_identical=p.exists() and digest(p)==expected))
    write_table(out,"2025_original_reproduction",pd.DataFrame(reproduction))
    if not all(r["byte_identical"] for r in reproduction):raise ValueError("2025 source reproduction differs")
    cfg=yaml.safe_load((root/"config/study.yaml").read_text(encoding="utf-8"))
    path=root/"data/raw/mf/2025-11-15_Cenova-mapa_v02.xlsx"
    original,meta=extract_workbook(path,dict(source_id="mf_2025_original_fixture",sha256=digest(path),url="preserved original manifest"),cfg["cities"])
    anchor=[]
    for city,g in original.groupby("city"):
        r=dict(city=city,territories=g.territory_id.nunique())
        for cat in [1,3]:
            v=g[g.category==cat];r[f"r{cat}"]=v.unit_rent.median();r[f"a{cat}"]=v.reference_area.iloc[0]
        anchor.append(r)
    anchors=pd.DataFrame(anchor)
    v3=work/"supplied/v3_source"
    manuscript=pd.read_csv(v3/"city_anchors.csv");manuscript.city=manuscript.city.replace({"Prague":"Praha"})
    diffs=[]
    for c in anchors.itertuples():
        m=manuscript[manuscript.city==c.city].iloc[0]
        for field in ["territories","r1","r3","a1","a3"]:
            actual=getattr(c,field);reported=m[field]
            diffs.append(dict(city=c.city,field=field,source_value=actual,manuscript_value=reported,difference=actual-reported,
                              reason="raw source extraction versus displayed-input transcription"))
    write_table(out,"2025_original_reconciliation",pd.DataFrame(diffs))
    rawq=pd.read_parquet(root/"data/processed/earnings_quantiles.parquet")
    benchmark=rawq[rawq.earnings_group==cfg["primary_group"]].sort_values("p")
    probs=benchmark.p.tolist();q=benchmark.net_benchmark_czk.tolist()
    expected=pd.read_csv(v3/"shape_gain_bounds.csv");expected.city=expected.city.replace({"Prague":"Praha"})
    gainrows=[];positive=[]
    for c in anchors.itertuples():
        A=(30*c.r1,c.a1*c.r1)
        for sid,shared,base in [("S60",(30*c.r3,c.a3*c.r3/2),30*c.r3),("S75",(c.a3*c.r3/2,37.5*c.r3),37.5*c.r3)]:
            positive.append(dict(city=c.city,arrangement=sid,
                baseline_some_tau_20_60=bool(positivity_ranges(A[0],base,np.array(q)-1,np.array(q)+1)),
                shape_some_positive_tau=A[0]/shared[1]>min((q[i+1]+1)/(q[i]-1) for i in range(4))))
            for tau in [.3,.4]:
                lower,upper=np.array(q)-1,np.array(q)+1
                blo,bhi=exact_gain(Q(str(A[0]))/Q(str(tau)),Q(str(base))/Q(str(tau)),probs,lower,upper)
                slo=exact_gain(Q(str(A[0]))/Q(str(tau)),Q(str(shared[1]))/Q(str(tau)),probs,lower,upper)[0]
                shi=exact_gain(Q(str(A[1]))/Q(str(tau)),Q(str(shared[0]))/Q(str(tau)),probs,lower,upper)[1]
                target=expected[(expected.city==c.city)&(expected.arrangement==sid)&(expected.threshold_pct==round(100*tau))].iloc[0]
                row=dict(city=c.city,tau=tau,arrangement=sid,baseline_lo_pp=100*blo,baseline_hi_pp=100*bhi,
                         shape_lo_pp=100*slo,shape_hi_pp=100*shi)
                for field in ["baseline_lo_pp","baseline_hi_pp","shape_lo_pp","shape_hi_pp"]:
                    row[field+"_v3"]=target[field];row[field+"_diff"]=row[field]-target[field]
                gainrows.append(row)
    write_table(out,"2025_gain_reconciliation",pd.DataFrame(gainrows))
    write_table(out,"2025_continuum_checks",pd.DataFrame(positive))
    new=pd.read_parquet(work/"data/processed/mf_territory_quarter.parquet")
    new=new[(new.year==2025)&(new.quarter==3)]
    merged=original.merge(new,on=["territory_id","category"],suffixes=("_fixture","_retrieved"),how="outer",indicator=True,validate="one_to_one")
    bridge=merged[["territory_id","category","city_fixture","territory_name_fixture","_merge"]].copy()
    bridge["_merge"]=bridge["_merge"].astype(str)
    for field in ["unit_rent","reference_area","prediction_lo","prediction_hi"]:
        bridge[field+"_fixture"]=merged[field+"_fixture"];bridge[field+"_retrieved"]=merged[field+"_retrieved"]
        bridge[field+"_difference"]=merged[field+"_retrieved"]-merged[field+"_fixture"]
    bridge["interpretation"]="retrieval bridge only; original contemporaneous publication vintage not independently authenticated"
    write_table(out,"2025_vintage_bridge",bridge)
    earnings=pd.read_parquet(work/"data/processed/ispv_earnings_annual.parquet")
    precision=[]
    for group,sector,age in [("wage_20_29","MZS","20_29"),("salary_20_29","PLS","20_29"),("wage_30_39","MZS","30_39"),("wage_all","MZS","all")]:
        e=earnings[(earnings.year==2025)&(earnings.sector==sector)&(earnings.age==age)&(earnings.sex=="ALL")].iloc[0]
        for row in rawq[rawq.earnings_group==group].itertuples():
            value=e[f"gross_p{round(100*row.p)}"]
            precision.append(dict(earnings_group=group,p=row.p,original_json_gross=row.gross_czk,new_xlsx_gross=value,
                gross_difference=value-row.gross_czk,original_modelled_net=row.net_benchmark_czk,
                new_xlsx_modelled_net=e[f"net_p{round(100*row.p)}"],
                reason="higher-precision official XLSX versus integer JSON; original fixture not changed"))
    write_table(out,"2025_earnings_precision_bridge",pd.DataFrame(precision))
    territory=original[original.category==1].merge(original[original.category==3],on="territory_id",suffixes=("_a","_s"))
    minsave=30*territory.unit_rent_a-territory.reference_area_s*territory.unit_rent_s/2
    rq=min((q[i+1]+1)/(q[i]-1) for i in range(4))
    rounded=[round(v) for v in q];rq_printed=min((rounded[i+1]+1)/(rounded[i]-1) for i in range(4))
    costs=30*anchors.r1-anchors.a3*anchors.r3/2
    result=dict(reproduced_files=len(reproduction),all_byte_identical=True,matched_territories=len(territory),
        shape_s60_guaranteed_positive_territories=int((minsave>0).sum()),shape_s60_city_min_saving=float(costs.min()),
        shape_s60_city_max_saving=float(costs.max()),max_guaranteed_proportional_saving=float((costs/(30*anchors.r1)).max()),
        rq_original_unrounded=rq,rq_v3_rounded=rq_printed,critical_saving_original=1-1/rq,critical_saving_v3=1-1/rq_printed,
        baseline_s60_positive_tau_20_60=sum(r["baseline_some_tau_20_60"] for r in positive if r["arrangement"]=="S60"),
        shape_s60_positive_some_tau=sum(r["shape_some_positive_tau"] for r in positive if r["arrangement"]=="S60"),
        all_52_gain_intervals_reconcile=bool(np.allclose(pd.DataFrame(gainrows).filter(regex="_diff$").to_numpy(),0,atol=1e-12)),
        rent_bridge_changed_territory_categories=int((bridge.unit_rent_difference!=0).sum()))
    (out/"2025_reconciliation_summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    # Run the supplied verifier in a disposable copy because it writes its own assets.
    dest=work/"v3_verification"
    shutil.copytree(v3,dest,dirs_exist_ok=True)
    run=subprocess.run([sys.executable,"-X","utf8","build_gain_bounds.py"],cwd=dest,capture_output=True,text=True,encoding="utf-8")
    (out/"v3_conditional_verifier.txt").write_text(run.stdout+run.stderr,encoding="utf-8")
    if run.returncode:raise RuntimeError("Supplied displayed-input verifier failed")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    reconcile(Path(__file__).resolve().parents[2])
