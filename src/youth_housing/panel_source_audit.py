"""Targeted source verification for conditional analysis, without changing inputs."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re

from bs4 import BeautifulSoup
import numpy as np
import openpyxl
import pandas as pd
import pymupdf as fitz
import requests

from .historical import digest,write_table
from .panel_conditional import tagged
from .panel_payroll import parameters,model_net

DOCS={
 'mf_archive':'https://mf.gov.cz/cs/rozpoctova-politika/podpora-projektoveho-rizeni/cenova-mapa/cenova-mapa-infografika',
 'mf_methodology':'https://mf.gov.cz/cs/rozpoctova-politika/podpora-projektoveho-rizeni/cenova-mapa/metodika',
 'mf_faq':'https://mf.gov.cz/cs/rozpoctova-politika/podpora-projektoveho-rizeni/cenova-mapa/faq-k-cenovym-mapam',
 'ispv_results':'https://www.ispv.cz/vysledky.html',
 'tax_2021':'https://financnisprava.gov.cz/cs/dane/dane/dan-z-prijmu/dotazy-a-odpovedi/dan-z-prijmu-ze-zavisle-cinnosti/aktualni-dotazy-a-odpovedi-2020-2021',
 'tax_2022':'https://financnisprava.gov.cz/cs/dane/dane/dan-z-prijmu/informace-stanoviska-a-sdeleni/2022/zmeny-v-zakone-o-danich-z-prijmu-FO-2022',
 'tax_2023':'https://financnisprava.gov.cz/cs/dane/dane/dan-z-prijmu/zamestnanci-zamestnavatele/obecne-informace/archiv-obecne-informace-2023',
 'tax_2024':'https://financnisprava.gov.cz/cs/dane/dane/dan-z-prijmu/zamestnanci-zamestnavatele/obecne-informace/archiv-obecne-informace-2024',
 'tax_2025':'https://financnisprava.gov.cz/cs/dane/dane/dan-z-prijmu/dotazy-a-odpovedi/dan-z-prijmu-fyzickych-osob/aktualne-k-dani-z-prijmu-fyzickych-osob-2025',
 'social_2019':'https://mpsv.gov.cz/socialni-pojisteni-v-roce-2019',
 'social_2024':'https://mpsv.gov.cz/socialni-pojisteni-v-roce-2024',
 'health_history':'https://www.vzp.cz/platci/informace/obzp/minimalni-mzda'}


def documentation(root,base,online=False):
    folder=base/'audit/documents';folder.mkdir(parents=True,exist_ok=True)
    path=base/'audit/documentation_manifest.json'
    if path.exists():
        records=json.loads(path.read_text(encoding='utf-8'))
        for r in records:
            if r.get('path'):assert digest(root/r['path'])==r['sha256']
        return records
    if not online:raise RuntimeError('Run source audit with --acquire-documents once; statistical input downloads are not refreshed')
    records=[]
    for sid,url in DOCS.items():
        rec=dict(source_id=sid,url=url,role='documentation only; not a new statistical input vintage')
        try:
            response=requests.get(url,timeout=40);response.raise_for_status()
            soup=BeautifulSoup(response.content,'html.parser')
            if soup.title and 'nenalezena' in soup.title.get_text().lower():raise ValueError('HTTP 200 soft-404')
            data=response.content
            import hashlib
            h=hashlib.sha256(data).hexdigest();p=folder/f'{sid}_{h[:12]}.html';p.write_bytes(data)
            rec.update(status='retrieved',path=p.relative_to(root).as_posix(),sha256=h,bytes=len(data),
                retrieved_at_utc=datetime.now(timezone.utc).isoformat(),title=soup.title.get_text() if soup.title else '',
                final_url=response.url,last_modified_header=response.headers.get('Last-Modified'))
        except Exception as exc:rec.update(status='failed',error=str(exc))
        records.append(rec)
    path.write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return records


def audit(root,base,online=False):
    out=base/'audit';out.mkdir(parents=True,exist_ok=True)
    docs=documentation(root,base,online)
    manifest=json.loads((root/'panel_work/download_manifest.json').read_text(encoding='utf-8'))
    by_id={r['source_id']:r for r in manifest}
    earnings=pd.read_parquet(root/'panel_work/data/processed/ispv_earnings_annual.parquet')
    methods=[];formats=[]
    for year in range(2019,2026):
        rec=by_id[f'ispv_{year}_MZS'];pages={}
        with fitz.open(root/rec['path']) as doc:
            texts=[re.sub(r'\s+',' ',page.get_text()) for page in doc]
            for name,pattern in [('minimum_30_hours',r'alespoň\s+30\s+hodin'),('converted_paid_months',r'přepočten.{0,30}placen.{0,20}měsíc'),
                ('poststratification',r'poststratif'),('economic_classification',r'CZ.NACE'),('occupation_classification',r'CZ.ISCO')]:
                hits=[]
                for i,text in enumerate(texts):
                    if re.search(pattern,text,re.I):hits.append(i+1)
                pages[name]=','.join(map(str,hits))
        visual=year in [2020,2021]
        methods.append(dict(year=year,source_id=rec['source_id'],source_sha256=rec['sha256'],**{k+'_pages':v for k,v in pages.items()},
            legacy_unicode_mapping_problem=visual,visually_verified_hours_poststrat_pages='78,80' if visual else '',
            findings='30-hour inclusion criterion and paid-time/survey/poststratification framework documented; not proof of identical annual weights',
            quantile_algorithm_verified=False,publication_precision_algorithm_verified=False,
            classification_note='2025 report explicitly records CZ-ISCO update effective 1 January 2025; national age-row effect not established' if year==2025 else 'source classifications retained; annual code/schema continuity does not certify constant population',
            report_results_date=earnings[earnings.year.eq(year)].report_results_date.iloc[0]))
        for sector in ['MZS','PLS']:
            x=by_id[f'ispv_{year}_{sector}_xlsx'];book=openpyxl.load_workbook(root/x['path'],read_only=True,data_only=True)
            try:
                s=book[sector+'-M1']
                for cell,field in [('B11','converted_count_thousands'),('C11','p50'),('E11','p10'),('F11','p25'),('G11','p75'),('H11','p90'),('I11','gross_mean')]:
                    c=s[cell]
                    formats.append(dict(year=year,sector=sector,source_id=x['source_id'],sheet=s.title,cell=cell,field=field,
                        stored_value=c.value,excel_number_format=c.number_format,source_sha256=x['sha256'],
                        interpretation='stored precision and display format confirmed; internal weighted-quantile/rounding algorithm not certified'))
            finally:book.close()
    write_table(out,'annual_ispv_methodology_verification',tagged(pd.DataFrame(methods)))
    write_table(out,'ispv_stored_display_precision',tagged(pd.DataFrame(formats)))
    payroll=[]
    for year,g in parameters().groupby('year'):
        e=earnings[(earnings.year==year)&earnings.sector.eq('MZS')&earnings.age.eq('20_29')&earnings.sex.eq('ALL')].iloc[0]
        low=min(e[f'gross_p{p}']-.5 for p in [10,25,50,75,90]);high=max(e[f'gross_p{p}']+.5 for p in [10,25,50,75,90])
        net=model_net([low,high],year)
        payroll.append(dict(year=year,primary_gross_interval_min=low,primary_gross_interval_max=high,
            supported_domain_min=g.domain_min.max(),supported_domain_max=g.domain_max.min(),all_primary_knots_and_tolerances_supported=bool(low>=g.domain_min.max() and high<=g.domain_max.min()),
            standardized_net_at_min=net[0],standardized_net_at_max=net[1],effective_periods=len(g),
            official_parameter_guidance_status='documented',authenticated_statutory_version_audit='incomplete',
            exact_individual_payroll_claim=False,profile='existing continuous fixed-profile benchmark; existing 2019 six/six annualization retained'))
    write_table(out,'annual_payroll_domain_audit',tagged(pd.DataFrame(payroll)))
    rows=[
      ('MF1','MF July 2026 complete revision and historical supplementation','confirmed announcement','mf_archive','update history, 7 July 2026','does not identify per-workbook common estimation vintage'),
      ('MF2','Common historical recalculation and look-ahead treatment','unresolved','mf_archive;mf_methodology;mf_faq','archive plus methodology','no common-version/backcast-coefficient documentation located; no real-time interpretation'),
      ('MF3','Point/lower/upper worksheet field ordering and raw values','confirmed for all 51200 capital-category rows','independent_xml_field_verification','explicit XLSX relationships and cell coordinates','extraction and simple column-order errors do not explain the flags'),
      ('MF4','Prediction interval interpretation','documented with terminology caveat','mf_methodology;decree_456_text','workbook basic-information definitions; decree Appendix 2 paragraph 5','prediction limits are not sampling confidence intervals for the estimated anchor'),
      ('MF5','Cause of nonbracketing limits','unresolved','anomalies/evidence_summary.json','2298 source rows','do not infer source-data error merely from a nonbracketing prediction interval; no documented alternate target located'),
      ('E1','Annual national wage-sector population and weights','documented framework, incomplete invariance audit','annual_ispv_methodology_verification','annual methodological appendices','paid-time weighting and survey/poststratification documented; frames and realized weights can change'),
      ('E2','Full-precision annual XLSX cells and display formats','confirmed stored values','ispv_stored_display_precision','M1 cells B/C/E/F/G/H/I11','underlying cells exceed printed precision; display formats do not establish quantile convention'),
      ('E3','Official weighted-quantile construction','unresolved','annual_ispv_methodology_verification','verbal quantile definitions and technical appendices','no algorithm establishing the maintained weak CDF inequalities was located'),
      ('E4','Publication rounding / exactness of means and converted weights','unresolved','ispv_stored_display_precision','stored values versus display formats','do not claim exact mixture weights or infer net means from gross means'),
      ('E5','Classification changes','confirmed example, effect unresolved','ispv_2025_MZS','technical appendix classification definitions','CZ-ISCO update effective 1 January 2025 is explicit; no causal adjustment to age-row statistics made'),
      ('P1','2019 tax-base transition and year-specific tax/insurance guidance','documented parameters; legal-version audit incomplete','tax_2019_transition;tax_2021;tax_2022;tax_2023;tax_2024;tax_2025;social_2019;social_2024;health_history','annual official guidance and prior archived transition PDF pp29-30','continuous standardized mapping is a maintained benchmark, not an actual payroll reconstruction'),
      ('P2','Primary quantile transformation domains','confirmed on stored primary inputs','annual_payroll_domain_audit','all seven primary gross intervals including tolerance','no extension outside supported affine segments'),
      ('G1','Balanced source-geographic coverage','confirmed within MF-covered codes','preserved candidate panel and crosswalk','400 codes, 13 capitals, all seven Q3 years','not a certification of administrative completeness or unchanged cadastral boundaries')]
    register=pd.DataFrame(rows,columns=['verification_id','question','finding_status','evidence','locator','limitation'])
    write_table(out,'source_verification_register',tagged(register))
    decisions=[
      ('D01','Provisional primary sample','author-authorized maintained specification','2019–2025 Q3 balanced 400-territory/13-capital panel; unweighted per-category medians','strict gate and old primary_sample=null untouched'),
      ('D02','Earnings and tolerance','maintained assumption','full-precision MZS age20–29 ALL XLSX; existing gross +/-0.5 CZK propagated through existing annual profile','weighted quantile convention/rounding unresolved'),
      ('D03','Conditional mode versus source admission','explicit mode separation','calculate under stated inputs without altering analysis_admissible=false','all historical outputs tagged conditional_exploratory; no validation upgrade'),
      ('D04','Anomalous points and limits','diagnostic only','retain every point and interval; do not winsorize/reorder or treat limits as rent uncertainty','independent XML verification; source cause unresolved'),
      ('D05','Exclusion sensitivity','diagnostic selection rule','exclude territory-year if either primary category is flagged, keeping matched classes','not a corrected panel or validated replacement; geographic selection reported'),
      ('D06','Threshold existence','existing exact method','all-positive-threshold ratio test and exact half-open intersections for 20–60%','41-point grid is for sensitivity display only, not a proof of existence'),
      ('D07','Shape monetary bounds and proportional savings','existing restrictions','independent category rent functions; denominator A varies coherently in proportional endpoints','fixed source anchors and maintained nonincreasing unit/nondecreasing total rent'),
      ('D08','Break-even area','existing arithmetic estimand','60*r1/r3, total area with two payers under constant unit rents','not claimed point-identified under arbitrary shape-restricted functions'),
      ('D09','Temporal interpretation','maintained limitation','nominal same-year comparisons and retrospectively retrieved rents with annual earnings','no real-time series, forecasting, causal effect or counterfactual decomposition'),
      ('D10','Original 2025','protected fixture','integer-JSON/original net benchmark remains separate from high-precision XLSX exploratory 2025','no forced agreement or overwriting of original results')]
    write_table(out,'methodological_decision_register',tagged(pd.DataFrame(decisions,columns=['decision_id','topic','status_of_decision','decision','constraint'])))
    return docs


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--acquire-documents',action='store_true');args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    audit(root,root/'panel_work/conditional',args.acquire_documents)
