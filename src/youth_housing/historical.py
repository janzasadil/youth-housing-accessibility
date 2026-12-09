"""Historical capital panel: source extraction, vintage gates and existing methods.

All outputs are additive under panel_work. No manuscript or frozen output is written.
"""
import argparse
import calendar
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import openpyxl
import pandas as pd
import pymupdf as fitz
import yaml

from .sharing import decomposition
from .panel_payroll import parameters, enrich_earnings

P = [.1,.25,.5,.75,.9]
COHORT = "MF_archive_retrieved_2026-12-06_unclassified_revision"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(base,name,frame):
    base.mkdir(parents=True,exist_ok=True)
    frame.to_csv(base/(name+".csv"),index=False,float_format="%.17g")
    frame.to_parquet(base/(name+".parquet"),index=False)


def sources(root):
    rows = json.loads((root/"panel_work/download_manifest.json").read_text(encoding="utf-8"))
    for row in rows:
        if row["status"]=="ok" and digest(root/row["path"])!=row["sha256"]:
            raise ValueError("Raw source changed: "+row["source_id"])
    return rows


def reference_period(window):
    dates = re.findall(r"(\d{1,2})\.(\d{1,2})\.(\d{4})",window)
    if len(dates)!=2: raise ValueError("Unrecognized estimation window: "+window)
    start,end = [pd.Timestamp(int(y),int(m),int(d)) for d,m,y in dates]
    if end.month not in [3,6,9,12] or end.day!=calendar.monthrange(end.year,end.month)[1]:
        raise ValueError("Reference quarter is not a quarter end")
    return start,end


def extract_workbook(path,record,cities):
    book = openpyxl.load_workbook(path,read_only=True,data_only=True)
    try:
        if len(book.worksheets)!=2: raise ValueError("Unexpected MF sheet count")
        info = list(book.worksheets[0].iter_rows(values_only=True))
        text = str(info[5][2]); start,end = reference_period(text)
        areas = {}
        area_headers=[i for i,row in enumerate(info) if len(row)>6 and row[2:7]==("Kraj","VK1","VK2","VK3","VK4")]
        if len(area_headers)!=1: raise ValueError("Regional area header changed")
        for i,row in enumerate(info,1):
            if area_headers[0]+2<=i<=area_headers[0]+15 and isinstance(row[2],str) and all(isinstance(v,(int,float)) for v in row[3:7]):
                areas[row[2]] = (list(map(float,row[3:7])),i)
        if len(areas)!=14: raise ValueError("Regional reference area table not uniquely recovered")
        sheet = book.worksheets[1]
        headers = next(sheet.iter_rows(values_only=True))
        if len(headers)!=43 or any("Nájemné referenčního bytu za m²" not in str(headers[x]) for x in [5,15,25,35]):
            raise ValueError("MF field schema drift")
        out=[];total=0;levels=defaultdict(int)
        for line,row in enumerate(sheet.iter_rows(min_row=2,values_only=True),2):
            total+=1
            region,cad,city,code = row[:4]
            levels["cadastral" if cad is not None else "municipality"]+=1
            if city not in cities: continue
            if cad is None or region not in areas: raise ValueError("Capital geography/region ambiguity")
            gid = str(int(code)) if isinstance(code,(int,float)) else str(code).strip()
            if not re.fullmatch(r"\d{6}",gid):raise ValueError("Missing or invalid MF territory key")
            values,area_line = areas[region]
            for category,offset in [(1,4),(2,14),(3,24),(4,34)]:
                if row[offset]!=category: raise ValueError("MF category drift")
                rent,lower,upper = row[offset+1:offset+4]
                valid = isinstance(rent,(int,float)) and np.isfinite(rent) and rent>0
                out.append(dict(year=end.year,quarter=end.quarter,reference_date=end.date().isoformat(),
                    vintage=COHORT,workbook_id=str(info[3][6]),city=city,city_id="mf-city-name:"+city,
                    region=region,territory_id=gid,territory_name=cad,geo_level="cadastral",category=category,
                    unit_rent=rent,prediction_lo=lower,prediction_hi=upper,reference_area=values[category-1],
                    data_coverage_band=str(row[offset+8]),eligible=valid,exclusion_reason="" if valid else "missing/nonpositive unit rent",
                    source_id=record["source_id"],source_sha256=record["sha256"],source_row=line,
                    area_source_row=area_line,source_sheet=sheet.title))
        release_name=re.search(r"(\d{4}-\d{2}-\d{2})",record["source_id"])
        meta=dict(source_id=record["source_id"],reference_date=end.date().isoformat(),year=end.year,quarter=end.quarter,
            filename_release_date=release_name.group(1) if release_name else None,
            publication_date_verified=False,vintage=COHORT,revision_date_verified=False,
            workbook_id=str(info[3][6]),window_text=text,window_start=start.date().isoformat(),window_end=end.date().isoformat(),
            window_months=(end.year-start.year)*12+end.month-start.month+1,
            source_localities=total,source_cadastral=levels["cadastral"],source_municipalities=levels["municipality"],
            capital_territories=len(out)//4,capital_missing=sum(not r["eligible"] for r in out),
            schema_sha256=hashlib.sha256(json.dumps(headers,ensure_ascii=False).encode()).hexdigest(),
            core_created=str(book.properties.created),core_modified=str(book.properties.modified),
            source_sha256=record["sha256"],source_url=record["url"])
        return pd.DataFrame(out),meta
    finally: book.close()


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFD",text) if not unicodedata.combining(c))



def extract_earnings_workbook(path,rec,pdf_record,root):
    year=int(rec["source_id"].split("_")[1]);sector=rec["source_id"].split("_")[2]
    table=sector+"-M1";out=[];sex="ALL"
    with fitz.open(root/pdf_record["path"]) as doc:
        cover=doc[0].get_text(sort=True)
    # Some older PDFs lack valid ToUnicode mappings; do not infer dates from filenames.
    date=re.search(r"[Vv]ýsledky ke dni\s*(\d{1,2}\.\s*\d{1,2}\.\s*\d{4})",cover)
    result_date=date.group(1).replace(" ","") if date else "PDF cover requires visual verification"
    notes=yaml.safe_load((root/"config/panel.yaml").read_text(encoding="utf-8"))["manual_source_metadata"]
    if pdf_record["source_id"] in notes: result_date=notes[pdf_record["source_id"]]["report_results_date"]
    book=openpyxl.load_workbook(path,read_only=True,data_only=True)
    try:
        sheet=book[table];rows=list(sheet.iter_rows(values_only=True))
        if f"rok {year}" not in str(rows[0][0]):raise ValueError("ISPV reference year differs from source record")
        expected_sector="mzdová" if sector=="MZS" else "platová"
        if expected_sector not in str(rows[0][0]):raise ValueError("ISPV sector differs from source record")
        if [rows[5][i] for i in [2,4,5,6,7,8]]!=["medián","1. decil","1. kvartil","3. kvartil","9. decil","průměr"]:
            raise ValueError("ISPV column schema changed")
        if rows[7][1]!="tis. osob" or rows[7][2]!="Kč/měs": raise ValueError("ISPV units changed")
        for line,row in enumerate(rows,1):
            label=str(row[0]);n=normalize(label)
            if n.startswith("CELKEM"): sex="ALL";age="all"
            elif n.strip()=="MUZI":sex="M";age="all"
            elif n.strip()=="ZENY":sex="F";age="all"
            elif re.match(r"do 20 let",label):age="under20"
            elif re.match(r"(?:20|30|40|50)\s*[–-]\s*\d+\s+let",label):age=label[:2]+"_"+str(int(label[:2])+9)
            elif re.match(r"60 a vice let",n):age="60plus"
            else:continue
            vals=[row[i] for i in [4,5,2,6,7]]
            if not all(isinstance(v,(int,float)) for v in vals+[row[1],row[8]]):
                raise ValueError("ISPV missing/suppressed earnings cells; requires explicit exclusion")
            if min(vals)<=0 or min(np.diff(vals))<0: raise ValueError("ISPV quantile order invalid")
            out.append(dict(year=year,sector=sector,age=age,sex=sex,**dict(zip(["gross_p10","gross_p25","gross_p50","gross_p75","gross_p90"],vals)),
                gross_mean=row[8],converted_count_thousands=row[1],source_id=rec["source_id"],source_sha256=rec["sha256"],
                table_id=table,source_row=line,source_columns="E,F,C,G,H; mean I; converted count B",source_label=label,
                report_results_date=result_date,report_source_id=pdf_record["source_id"],
                count_rounding="XLSX stored precision retained; publication algorithm unverified",
                quantile_algorithm="unverified",net_mean=np.nan))
        if len(out)!=21:raise ValueError(f"Expected 21 sex-age rows: {rec['source_id']} {len(out)}")
        return pd.DataFrame(out)
    finally:book.close()


def shape_cost_bounds(area,reference_area,rent,occupants):
    if min(area,reference_area,rent,occupants)<=0: raise ValueError("Positive cost anchors required")
    return tuple(sorted([area*rent/occupants,reference_area*rent/occupants]))


def exact_gain(a,s,probs,lower,upper):
    """Existing weak-quantile envelopes with exact per-knot rounding intervals."""
    Q=lambda x:Fraction(str(x))
    a,s=Q(a),Q(s)
    if a==s: return 0.,0.
    if a<s:
        lo,hi=exact_gain(s,a,probs,lower,upper)
        return -hi,-lo
    def cdf(x):
        return (max([0.]+[p for p,u in zip(probs,upper) if Q(u)<x]),
                min([1.]+[p for p,l in zip(probs,lower) if Q(l)>=x]))
    la,ua=cdf(a);ls,us=cdf(s)
    return max(0.,la-us),ua-ls


def positivity_ranges(a,s,lower,upper,restricted=(.2,.6)):
    """Exact half-open threshold intervals; their union is not inferred from a grid."""
    Q=lambda x:Fraction(str(x))
    a,s=Q(a),Q(s)
    if a<=s: return []
    ranges=[]
    for i,li in enumerate(lower):
        for j,uj in enumerate(upper):
            if i>=j or Q(li)<=0: continue
            left,right=s/Q(li),a/Q(uj)
            lo,hi=max(left,Q(restricted[0])),min(right,Q(restricted[1]))
            if lo<hi or (lo==hi and lo>=left and lo<right):
                ranges.append(dict(lower=str(lo),upper=str(hi),lower_closed=True,
                    upper_closed=bool(hi<right),lower_knot=i,upper_knot=j))
    return ranges


def build_inputs(root):
    work=root/"panel_work"; processed=work/"data/processed"; results=work/"results"
    cfg=yaml.safe_load((root/"config/study.yaml").read_text(encoding="utf-8"))
    manifest=sources(root); frames=[];metadata=[];earnings=[]
    for rec in manifest:
        if rec["status"]!="ok": continue
        if rec["source_id"].startswith("mf_") and rec["path"].endswith(".xlsx"):
            cache=work/"cache/mf";cache.mkdir(parents=True,exist_ok=True)
            table=cache/(rec["sha256"]+".parquet");sidecar=table.with_suffix(".json")
            if table.exists() and sidecar.exists():
                frame=pd.read_parquet(table);meta=json.loads(sidecar.read_text(encoding="utf-8"))
                if meta.get("cache_sha256",digest(table))!=digest(table):raise ValueError("Extraction cache changed")
                if "cache_sha256" not in meta:
                    meta["cache_sha256"]=digest(table);sidecar.write_text(json.dumps(meta,ensure_ascii=False),encoding="utf-8")
            else:
                frame,meta=extract_workbook(root/rec["path"],rec,cfg["cities"])
                frame.to_parquet(table,index=False);meta["cache_sha256"]=digest(table)
                sidecar.write_text(json.dumps(meta,ensure_ascii=False),encoding="utf-8")
            frames.append(frame);metadata.append(meta)
            print("MF",meta["reference_date"],len(frame),flush=True)
        elif re.fullmatch(r"ispv_\d{4}_(MZS|PLS)_xlsx",rec["source_id"]):
            pdf=next(x for x in manifest if x["source_id"]==rec["source_id"].removesuffix("_xlsx"))
            earnings.append(extract_earnings_workbook(root/rec["path"],rec,pdf,root))
            with fitz.open(root/pdf["path"]) as doc:text="\n".join(p.get_text(sort=True) for p in doc)
            p=work/"source_text";p.mkdir(exist_ok=True)
            (p/(rec["source_id"]+".txt")).write_text(text,encoding="utf-8")
    rents=pd.concat(frames,ignore_index=True);meta=pd.DataFrame(metadata);earn=enrich_earnings(pd.concat(earnings,ignore_index=True))
    rents["prediction_interval_consistent"]=(rents.prediction_lo<=rents.unit_rent)&(rents.unit_rent<=rents.prediction_hi)&(rents.prediction_lo<=rents.prediction_hi)
    rents["quality_issue"]=np.where(rents.prediction_interval_consistent,"","unit rent outside reported prediction limits")
    meta=meta.merge(rents.groupby("source_id").prediction_interval_consistent.apply(lambda x:int((~x).sum())).rename("capital_inconsistent_intervals"),on="source_id",validate="one_to_one")
    keys=["reference_date","vintage","territory_id","category"]
    if rents.duplicated(keys).any(): raise ValueError("Duplicate quarter/vintage/territory/category")
    if earn.duplicated(["year","sector","age","sex"]).any(): raise ValueError("Duplicate annual earnings group")
    write_table(processed,"mf_territory_quarter",rents)
    write_table(results,"mf_workbook_inventory",meta)
    write_table(results,"mf_interval_quality_issues",rents[~rents.prediction_interval_consistent])
    write_table(processed,"ispv_earnings_annual",earn)
    write_table(processed,"payroll_parameters",parameters())
    return rents,earn,meta


def aggregate_panel(rents,earn,years,quarter=3):
    q3=rents[(rents.quarter==quarter)&rents.year.isin(years)&rents.category.isin([1,3])].copy()
    counts=q3[q3.eligible].groupby(["year","vintage","city","territory_id"]).category.nunique()
    matched=counts[counts==2].reset_index()[["year","vintage","city","territory_id"]]
    q3=q3.merge(matched,on=["year","vintage","city","territory_id"],validate="many_to_one")
    stable={city:set.intersection(*[set(g[g.year==year].territory_id) for year in years]) for city,g in q3.groupby("city")}
    rows=[]
    for (year,vintage,city),g in q3.groupby(["year","vintage","city"]):
        for sample in ["changing_matched","balanced_matched"]:
            eligible=g if sample=="changing_matched" else g[g.territory_id.isin(stable[city])]
            if eligible.empty: continue
            row=dict(year=int(year),quarter=quarter,reference_date=g.reference_date.iloc[0],vintage=vintage,city=city,
                city_id=g.city_id.iloc[0],sample=sample,territories=eligible.territory_id.nunique(),
                coverage_admissible=True,vintage_comparability_verified=False,
                analysis_admissible=False,flagged_territory_category_intervals=int((~eligible.prediction_interval_consistent).sum()),
                gate_reason="MF revision/backcast comparability not documented; historical interval inconsistencies; official quantile algorithm unresolved")
            for cat in [1,3]:
                c=eligible[eligible.category==cat]
                if c.reference_area.nunique()!=1: raise ValueError("Regional area not constant within capital")
                row[f"r{cat}"]=c.unit_rent.median();row[f"a{cat}"]=c.reference_area.iloc[0]
                row[f"source{cat}"]=c.source_id.iloc[0]
            primary=earn[(earn.year==year)&(earn.sector=="MZS")&(earn.sex=="ALL")&(earn.age=="20_29")]
            if len(primary)!=1: raise ValueError("Primary annual earnings not unique")
            e=primary.iloc[0]
            row.update(earnings_key=f"{year}:MZS:20_29:ALL",earnings_source_id=e.source_id,
                earnings_reference_period=f"calendar {year}",earnings_results_date=e.report_results_date,
                gross_mean=e.gross_mean,converted_count_thousands=e.converted_count_thousands)
            for p in [10,25,50,75,90]:
                for prefix in ["gross_p","net_p"]:row[f"{prefix}{p}"]=e[f"{prefix}{p}"]
            rows.append(row)
    return pd.DataFrame(rows),q3,stable


def existing_method_results(panel,earnings,require_gate=True):
    """Apply only the supplied fixed/shape formulas; block scientifically ungated rows."""
    rows=[]
    for c in panel.itertuples():
        if require_gate and not c.analysis_admissible:continue
        e=earnings[(earnings.year==c.year)&(earnings.sector=="MZS")&(earnings.age=="20_29")&(earnings.sex=="ALL")].iloc[0]
        lower=[e[f"net_p{p}_lo"] for p in [10,25,50,75,90]]
        upper=[e[f"net_p{p}_hi"] for p in [10,25,50,75,90]]
        if not np.isfinite(lower+upper).all():continue
        for info in ["constant_unit_rent","shape_fixed_anchors"]:
            ab=shape_cost_bounds(30,c.a1,c.r1,1) if info.startswith("shape") else (30*c.r1,)*2
            for sid,area in [("S60",60),("S75",75)]:
                sb=shape_cost_bounds(area,c.a3,c.r3,2) if info.startswith("shape") else (area*c.r3/2,)*2
                all_positive = bool(ab[0]/sb[1]>min(float(Fraction(str(upper[i+1]))/Fraction(str(lower[i]))) for i in range(4)))
                ranges=positivity_ranges(ab[0],sb[1],lower,upper)
                for tau in [.3,.4]:
                    a0,a1,s0,s1=[Fraction(str(v))/Fraction(str(tau)) for v in [*ab,*sb]]
                    lo=exact_gain(a0,s1,P,lower,upper)[0];hi=exact_gain(a1,s0,P,lower,upper)[1]
                    # Individual accessibility over both earnings and cost uncertainty.
                    def marginal(low_cost,high_cost):
                        lf=max([0.]+[p for p,u in zip(P,upper) if Fraction(str(u))<low_cost])
                        uf=min([1.]+[p for p,l in zip(P,lower) if Fraction(str(l))>=high_cost])
                        return 1-uf,1-lf
                    alo,ahi=marginal(a0,a1);slo,shi=marginal(s0,s1)
                    rows.append(dict(year=c.year,city=c.city,vintage=c.vintage,sample=c.sample,arrangement=sid,tau=tau,
                        information_set=info,a_cost_lo=ab[0],a_cost_hi=ab[1],shared_cost_lo=sb[0],shared_cost_hi=sb[1],
                        a_required_lo=float(a0),a_required_hi=float(a1),shared_required_lo=float(s0),shared_required_hi=float(s1),
                        a_access_lo=alo,a_access_hi=ahi,shared_access_lo=slo,shared_access_hi=shi,
                        gain_lo=lo,gain_hi=hi,positive_lower_some_tau=all_positive,
                        positive_lower_tau_20_60=bool(ranges),positivity_intervals=json.dumps(ranges),
                        assumption_status="conditional weak-quantile and standard-payroll profile"))
    cols=["year","city","vintage","sample","arrangement","tau","information_set","gain_lo","gain_hi"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def cost_outputs(panel):
    rows=[]
    for c in panel.itertuples():
        d={k:float(v) for k,v in decomposition(c.r1,c.r3).items()}
        for sid,area,rent,anchor,n in [("A",30,c.r1,c.a1,1),("S60",60,c.r3,c.a3,2),("S75",75,c.r3,c.a3,2)]:
            lo,hi=shape_cost_bounds(area,anchor,rent,n)
            rows.append(dict(year=c.year,city=c.city,vintage=c.vintage,sample=c.sample,arrangement=sid,
                constant_cost=area*rent/n,shape_cost_lo=lo,shape_cost_hi=hi,
                minimum_saving=shape_cost_bounds(30,c.a1,c.r1,1)[0]-hi if sid!="A" else np.nan,**d,
                interpretation="within-period anchor arithmetic; historical comparability not certified"))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["extract","panel","all"],default="all")
    parser.add_argument("--config",default="config/panel.yaml")
    parser.add_argument("--acquire",action="store_true",help="Fetch missing pinned official sources; network access required")
    parser.add_argument("--reproduce-2025",action="store_true",help="Rerun the functioning original pipeline in the isolated copy")
    args=parser.parse_args();root=Path(__file__).resolve().parents[2];work=root/"panel_work"
    config=yaml.safe_load((root/args.config).read_text(encoding="utf-8"))
    if config["vintage_cohort"]!=COHORT:raise ValueError("A new vintage requires an independently audited source manifest")
    if config["primary_sample"] is not None or config["historical_analysis_gate"]!="closed":
        raise ValueError("Primary-sample/vintage decisions require review before opening the historical analysis gate")
    if args.acquire:
        from .panel_acquire import acquire
        acquire(root)
    if args.reproduce_2025:
        from .panel_reconcile import reproduce
        reproduce(root)
    if args.stage in ["extract","all"]: rents,earn,meta=build_inputs(root)
    else:
        rents=pd.read_parquet(work/"data/processed/mf_territory_quarter.parquet")
        earn=pd.read_parquet(work/"data/processed/ispv_earnings_annual.parquet")
    if args.stage in ["panel","all"]:
        panel,matched,stable=aggregate_panel(rents,earn,config["candidate_years"],config["primary_quarter_proposed"])
        write_table(work/"data/processed","city_year_panel",panel)
        write_table(work/"results","panel_costs_conditional",cost_outputs(panel))
        write_table(work/"results","historical_existing_methods",existing_method_results(panel,earn,require_gate=True))
        write_table(work/"results","panel_coverage",panel[["year","city","vintage","sample","territories","analysis_admissible","gate_reason"]])
        cross=rents[["city_id","city","region","territory_id","territory_name","reference_date","vintage"]].drop_duplicates()
        write_table(work/"data/processed","geographic_crosswalk",cross)
        write_table(work/"results","exclusions",rents[~rents.eligible])
        print("Candidate panel rows",len(panel),"admissible",int(panel.analysis_admissible.sum()))
        from .panel_reconcile import reconcile
        reconcile(root)


if __name__=="__main__": main()
