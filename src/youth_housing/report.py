import base64
import csv
import io
import json
import re
from datetime import datetime
from zoneinfo import ZoneInfo
from string import Template
import pandas as pd


def money(x):
    return f"{x:,.0f}"


def interval(lo,hi,pp=False):
    return f"[{lo*100:.0f}, {hi*100:.0f}]"+(" pp" if pp else "%")


def md_table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |"]+["| "+" | ".join(map(str,row))+" |" for row in rows])


def write_report(root,cfg):
    with (root/"data/manifest.csv").open(encoding="utf-8",newline="") as manifest:
        references=[]
        readable_references=[]
        sources=list(csv.DictReader(manifest))
        for i,r in enumerate(sources,1):
            accessed=datetime.fromisoformat(r["retrieved_at_utc"]).astimezone(ZoneInfo("Europe/Prague")).date().isoformat()
            provider={"MF":"Ministry of Finance of the Czech Republic","MPSV":"Ministry of Labour and Social Affairs",
                "MMR":"Ministry for Regional Development","CSSZ":"Czech Social Security Administration (CSSZ)","VZP":"VZP (Czech health insurer)"}.get(r["provider"],r["provider"])
            references.append("@misc{"+r["source_id"]+",\n  author = {{"+provider+"}},\n  title = {"+r["title"]+"},\n  url = {"+r["download_url"]+"},\n  urldate = {"+accessed+"},\n  note = {Reference: "+r["reference_period"]+"; "+r["release_or_revision"]+"}\n}")
            period=r["reference_period"]
            if period in ["schema","retrieval vintage"]:period="Documentation"
            title=r["title"]
            if r["source_id"]=="mf_2025":title="Reference rental estimates, November 2025, v02"
            readable_references.append(f'{i}. {provider}. *{title}*. {period}. [Official source]({r["download_url"]}). Accessed {accessed}.')
    (root/"report/references.bib").write_text("\n\n".join(references)+"\n",encoding="utf-8")
    s=json.loads((root/"results/summary.json").read_text(encoding="utf-8"))
    costs=pd.read_csv(root/"results/tables/table05_sharing_decomposition.csv").sort_values("rent_a",ascending=False)
    gains=pd.read_csv(root/"results/plot_data/fig03_sharing_gains.csv")
    original=pd.read_csv(root/"results/tables/table03_city_results.csv")
    knots=pd.read_parquet(root/"data/processed/earnings_quantiles.parquet")
    q=knots[knots.earnings_group==cfg["primary_group"]].sort_values("p").net_benchmark_czk.to_list()
    main=original[original.tau==.4].sort_values("required_a",ascending=False)
    pr,br,os=[costs[costs.geo_name==c].iloc[0] for c in cfg["focus_cities"]]
    def gain(city,arrangement,tau=.4):
        return gains[(gains.geo_name==city)&(gains.arrangement==arrangement)&(gains.tau==tau)].iloc[0]
    pg,bg,og=[gain(c,"S60") for c in cfg["focus_cities"]]
    p75=gain("Praha","S75")
    p30=original[(original.city=="Praha")&(original.tau==.3)].iloc[0]
    sensitivity=pd.read_csv(root/"results/tables/table04_sensitivity.csv")
    def sens(area=30,extras=0,budget=None):
        g=sensitivity[(sensitivity.locality=="Praha")&(sensitivity.arrangement=="A")&(sensitivity.area==area)&(sensitivity.extras_per_person==extras)
                      &(sensitivity.rounding_eps_czk==cfg["rounding_eps_czk"])&(sensitivity.savings==0)]
        return (g[g.residual_budget.isna()] if budget is None else g[g.residual_budget==budget]).iloc[0]
    pu,p40,pb=sens(extras=3500),sens(area=40),sens(budget=20000)
    earnings=md_table(["Earnings benchmark","Net P10","P25","P50","P75","P90"],
        [[cfg["earnings_groups"][r.earnings_group]["label"],*[money(getattr(r,"net_p"+str(p))) for p in [10,25,50,75,90]]]
         for r in pd.read_csv(root/"results/tables/table02_benchmarks.csv").itertuples()])
    city_table=md_table(["City","Units","Required A","Access A","Required S75","Access S75"],
        [[r.city,int(r.common_geo_n),money(r.required_a),interval(r.access_a_lo,r.access_a_hi),money(r.required_s),interval(r.access_s_lo,r.access_s_hi)] for r in main.itertuples()])
    sharing_table=md_table(["City","Discount (%)","Saving S60","Saving S75","Break-even area (m²)"],
        [[r.geo_name,f"{r.unit_price_discount*100:.1f}",f"{r.savings_s60:+,.1f}",f"{r.savings_s75:+,.1f}",f"{r.break_even_area_m2:.1f}"] for r in costs.itertuples()])
    values=dict(reference_list="\n\n".join(readable_references),earnings_table=earnings,city_table=city_table,sharing_table=sharing_table,
        source_localities=f"{s['source_localities']:,}",municipalities=f"{s['municipalities']:,}",cadastral_units=f"{s['cadastral_units']:,}",city_units=s["city_constituents"],
        net_p25=money(q[1]),net_p50=money(q[2]),net_p75=money(q[3]),
        pr_a=money(pr.rent_a/.4),br_a=money(br.rent_a/.4),os_a=money(os.rent_a/.4),
        pr_access=interval(pg.access_lo_a,pg.access_hi_a),br_access=interval(bg.access_lo_a,bg.access_hi_a),os_access=interval(og.access_lo_a,og.access_hi_a),
        pr_ratio=f"{pr.rent_a/os.rent_a:.2f}",discount_min=f"{costs.unit_price_discount.min()*100:.1f}",discount_max=f"{costs.unit_price_discount.max()*100:.1f}",
        s60_saving_min=money(costs.savings_s60.min()),s60_saving_max=money(costs.savings_s60.max()),n_cities=len(costs),
        n_s60_cheaper=int((costs.savings_s60>0).sum()),n_s75_cheaper=int((costs.savings_s75>0).sum()),n_s75_more=int((costs.savings_s75<0).sum()),
        pr_r1=money(pr.rent_m2_class1),pr_r3=money(pr.rent_m2_class3),pr_d=f"{pr.unit_price_discount*100:.1f}",
        pr_s60_rent=money(pr.rent_s60),pr_s60_saving=money(pr.savings_s60),pr_area_cost=money(pr.additional_area_component),pr_s75_saving=money(pr.savings_s75),
        pr_offset=f"{pr.unit_advantage_offset_fraction*100:.1f}",pr_break=f"{pr.break_even_area_m2:.1f}",
        br_s60_saving=money(br.savings_s60),br_area_cost=money(br.additional_area_component),br_s75_saving=money(br.savings_s75),
        os_s60_saving=money(os.savings_s60),os_area_cost=money(os.additional_area_component),os_s75_more=money(-os.savings_s75),
        os_d=f"{os.unit_price_discount*100:.1f}",os_break=f"{os.break_even_area_m2:.1f}",
        offset_min=f"{costs.unit_advantage_offset_fraction.min()*100:.1f}",offset_max=f"{costs.unit_advantage_offset_fraction.max()*100:.1f}",
        pr_s60_required=money(pg.required_net),br_s60_required=money(bg.required_net),pr_s60_gain=interval(pg.gain_lo,pg.gain_hi,True),
        br_s60_gain=interval(bg.gain_lo,bg.gain_hi,True),os_s60_gain=interval(og.gain_lo,og.gain_hi,True),
        pr_s75_gain=interval(p75.gain_lo,p75.gain_hi,True),pr_s60_point=f"{pg.gain_interp*100:.1f}",pr_s75_point=f"{p75.gain_interp*100:.1f}",
        pr30=money(p30.required_a),pr30_access=interval(p30.access_a_lo,p30.access_a_hi),
        extras_required=money(pu.required_net),extras_access=interval(pu.access_lo,pu.access_hi),area_required=money(p40.required_net),
        area_access=interval(p40.access_lo,p40.access_hi),residual_required=money(pb.required_net),residual_access=interval(pb.access_lo,pb.access_hi))
    template=(root/"report/research_note.template.md").read_text(encoding="utf-8")
    report=Template(template.replace("$$","__DISPLAY_MATH__")).substitute(values).replace("__DISPLAY_MATH__","$$")
    (root/"report/research_note.md").write_text(report,encoding="utf-8")
    (root/"audit/report_values.json").write_text(json.dumps(values,ensure_ascii=False,indent=2),encoding="utf-8")
    try:
        import markdown
    except ImportError:
        print("SKIP optional HTML: install the report extra")
    else:
        from matplotlib.mathtext import math_to_image
        import matplotlib
        def equation(match):
            buf=io.BytesIO()
            with matplotlib.rc_context({"svg.hashsalt":"youth-housing-cz-equations"}):
                math_to_image("$"+match.group(1).strip()+"$",buf,format="svg",dpi=180)
            svg=re.sub(rb"<dc:date>.*?</dc:date>",b"",buf.getvalue())
            encoded=base64.b64encode(svg).decode("ascii")
            return '<div class="equation"><img alt="Mathematical definition" src="data:image/svg+xml;base64,'+encoded+'"></div>'
        body=markdown.markdown(re.sub(r"\$\$(.*?)\$\$",equation,report,flags=re.S),extensions=["tables","fenced_code"])
        html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Entering the Rental Market</title><style>body{font:17px/1.65 Georgia,serif;color:#172c3c;max-width:1080px;margin:50px auto;padding:0 24px}h1,h2,h3,h4{font-family:Arial,sans-serif;line-height:1.2;color:#103c53}h1{font-size:42px}h2{font-size:26px}h3{margin-top:42px}img{width:100%;height:auto}.equation{padding:14px 0;overflow-x:auto}.equation img{width:auto;max-width:100%;height:auto}table{border-collapse:collapse;font:13px/1.5 Arial,sans-serif;width:100%;margin:24px 0}th,td{text-align:right;padding:8px;border-bottom:1px solid #d5dfe5}th:first-child,td:first-child{text-align:left}th{background:#edf3f6}a{color:#006da0}@media print{body{font-size:10pt;margin:0}img{max-height:210mm;object-fit:contain}h3{break-after:avoid}table,img{break-inside:avoid}}</style><body>'''+body+"</body></html>"
        (root/"report/research_note.html").write_text(html,encoding="utf-8")
    cards=[]
    for r in costs.itertuples():
        g60,g75=gain(r.geo_name,"S60"),gain(r.geo_name,"S75")
        cards.append(f"## {r.geo_name}\n\nObservation: discount {r.unit_price_discount*100:.3f}%; monthly savings S60 {r.savings_s60:,.2f}, S75 {r.savings_s75:,.2f} CZK. S75−A = {r.unit_price_component:,.2f} + {r.additional_area_component:,.2f} = {r.net_s75_cost_difference:,.2f} CZK; break-even total area {r.break_even_area_m2:.4f} m² (T5; F3A/B).\n\nControlled comparison: S60 and A both use 30 m² per person at their respective category reference prices. S75 adds 7.5 m² per person. All use the same common city constituent set.\n\nInterpretation: at 40%, paired gains are S60 {interval(g60.gain_lo,g60.gain_hi,True)} and S75 {interval(g75.gain_lo,g75.gain_hi,True)} (T6; F3C). Price differences are descriptive; equal total area per person is not equal private space or quality.\n")
    (root/"audit/result_cards.md").write_text("# Computed result cards\n\n"+"\n".join(cards),encoding="utf-8")
    from .publication import build_pdf
    build_pdf(root,report)
    print("Wrote refined research note and computed result cards")
