"""Independent XML verification and descriptive rental-limit anomaly investigation."""
from collections import defaultdict
import json
from pathlib import Path
import posixpath
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

from .historical import digest,write_table
from .panel_conditional import tagged

NS={"m":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
COLS={1:["E","F","G","H","I","J","K","L"],2:["O","P","Q","R","S","T","U","V"],
      3:["Y","Z","AA","AB","AC","AD","AE","AF"],4:["AI","AJ","AK","AL","AM","AN","AO","AP"]}


def read_xml(path,rec,cities):
    """Independent of openpyxl, including explicit worksheet relationship resolution."""
    with zipfile.ZipFile(path) as z:
        shared=[]
        if "xl/sharedStrings.xml" in z.namelist():
            shared=["".join(si.itertext()) for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        book=ET.fromstring(z.read("xl/workbook.xml"))
        rels={v.attrib["Id"]:v.attrib["Target"] for v in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        target=None
        for s in book.find("m:sheets",NS):
            if s.attrib["name"]=="Cenové mapy nájemného":
                rid=s.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
                t=rels[rid];target=t.lstrip('/') if t.startswith('/') else posixpath.normpath('xl/'+t)
        if not target:raise ValueError("Rental sheet missing in XML relationships")
        def value(cell):
            typ=cell.attrib.get('t');v=cell.find('m:v',NS)
            if typ=='inlineStr':return ''.join(cell.find('m:is',NS).itertext())
            if v is None or v.text is None:return None
            if typ=='s':return shared[int(v.text)]
            if typ in ['str','e']:return v.text
            return float(v.text)
        records=[];header=None;formula_cells=0;selected_formula_cells=0
        with z.open(target) as stream:
            for event,row in ET.iterparse(stream,events=['end']):
                if row.tag!=f"{{{NS['m']}}}row":continue
                cells={c.attrib['r'].rstrip('0123456789'):c for c in row.findall('m:c',NS)}
                vals={col:value(c) for col,c in cells.items()}
                index=int(row.attrib['r'])
                formula_cells+=sum(c.find('m:f',NS) is not None for c in cells.values())
                if index==1:header=vals
                elif vals.get('C') in cities:
                    code=vals['D'];gid=str(int(code)) if isinstance(code,float) else str(code).strip()
                    for category,cols in COLS.items():
                        if vals[cols[0]]!=category:raise ValueError("Raw XML category-column mismatch")
                        selected_formula_cells+=sum(cells.get(col) is not None and cells[col].find('m:f',NS) is not None for col in cols[1:4])
                        records.append(dict(source_id=rec['source_id'],source_sha256=rec['sha256'],source_row=index,
                            territory_id=gid,territory_name=vals.get('B'),city=vals['C'],region=vals['A'],category=category,
                            unit_rent_xml=vals[cols[1]],prediction_lo_xml=vals[cols[2]],prediction_hi_xml=vals[cols[3]],
                            new_build_unit_rent=vals.get(cols[4]),listing_min=vals.get(cols[5]),listing_max=vals.get(cols[6]),listing_median=vals.get(cols[7]),
                            point_cell=f'{cols[1]}{index}',lower_cell=f'{cols[2]}{index}',upper_cell=f'{cols[3]}{index}'))
                row.clear()
        for _,cols in COLS.items():
            if "Nájemné referenčního bytu za m²" not in str(header[cols[1]]):raise ValueError("Point-field header drift")
            if not str(header[cols[2]]).startswith('Dolní interval') or not str(header[cols[3]]).startswith('Horní interval'):
                raise ValueError("Limit field ordering/header mismatch")
        return pd.DataFrame(records),dict(source_id=rec['source_id'],sheet_xml=target,all_formula_cells=formula_cells,
            selected_point_limit_formula_cells=selected_formula_cells,point_lower_upper_headers_verified=True,
            capital_category_rows=len(records),source_sha256=rec['sha256'])


def summarize_groups(data,columns):
    rows=[]
    for key,g in data.groupby(columns,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        bad=g[g.flagged]
        rows.append(dict(zip(columns,key))|dict(observations=len(g),flagged=len(bad),flagged_share=len(bad)/len(g),
            below_lower=int((g.direction=='below_lower').sum()),above_upper=int((g.direction=='above_upper').sum()),
            median_gap_czk_m2=float(bad.gap_czk_m2.median()) if len(bad) else 0.,
            p95_gap_czk_m2=float(bad.gap_czk_m2.quantile(.95)) if len(bad) else 0.,
            max_gap_czk_m2=float(g.gap_czk_m2.max()),max_gap_pct_point=float(g.gap_pct_point.max())))
    return tagged(pd.DataFrame(rows))


def selection_sensitivity(data):
    rows=data[(data.quarter==3)&data.year.between(2019,2025)&data.category.isin([1,3])].copy()
    composition=rows.groupby(['year','city','region','territory_id','territory_name'],as_index=False).agg(
        excluded_diagnostic=('flagged','any'),flagged_categories=('flagged','sum'))
    output=[]
    for (year,city),g in rows.groupby(['year','city']):
        comp=composition[(composition.year==year)&(composition.city==city)]
        keep=comp.loc[~comp.excluded_diagnostic,'territory_id']
        row=dict(year=year,city=city,original_territories=len(comp),retained_territories=len(keep),
            excluded_territories=int(comp.excluded_diagnostic.sum()),retained_share=len(keep)/len(comp),
            comparison='paired class-1/3 territory-year exclusion; diagnostic only; not a validated replacement')
        for k in [1,3]:
            original=g[g.category==k].unit_rent.median()
            filtered=g[(g.category==k)&g.territory_id.isin(keep)].unit_rent.median()
            row.update({f'r{k}_primary':original,f'r{k}_excluding_flagged':filtered,
                f'r{k}_change_czk_m2':filtered-original,f'r{k}_change_pct':100*(filtered/original-1)})
        row['s60_saving_primary']=30*(row['r1_primary']-row['r3_primary'])
        row['s60_saving_exclusion_diagnostic']=30*(row['r1_excluding_flagged']-row['r3_excluding_flagged'])
        row['s60_saving_change']=row['s60_saving_exclusion_diagnostic']-row['s60_saving_primary']
        row['s75_saving_primary']=30*row['r1_primary']-37.5*row['r3_primary']
        row['s75_saving_exclusion_diagnostic']=30*row['r1_excluding_flagged']-37.5*row['r3_excluding_flagged']
        row['s75_saving_change']=row['s75_saving_exclusion_diagnostic']-row['s75_saving_primary']
        output.append(row)
    return tagged(pd.DataFrame(output)),tagged(composition)


def investigate(root,base):
    out=base/'anomalies';out.mkdir(parents=True,exist_ok=True)
    processed=pd.read_parquet(root/'panel_work/data/processed/mf_territory_quarter.parquet')
    manifest=json.loads((root/'panel_work/download_manifest.json').read_text(encoding='utf-8'))
    xml=[];schemas=[];cache=base/'audit/xml_cache';cache.mkdir(parents=True,exist_ok=True)
    for rec in manifest:
        if rec.get('status')!='ok' or not rec['source_id'].startswith('mf_') or not rec.get('path','').endswith('.xlsx'):continue
        assert digest(root/rec['path'])==rec['sha256']
        target=cache/(rec['sha256']+'.parquet');meta=target.with_suffix('.json')
        if target.exists() and meta.exists():
            frame=pd.read_parquet(target);schema=json.loads(meta.read_text(encoding='utf-8'))
            assert digest(target)==schema['cache_sha256']
        else:
            frame,schema=read_xml(root/rec['path'],rec,set(processed.city))
            frame.to_parquet(target,index=False);schema['cache_sha256']=digest(target)
            meta.write_text(json.dumps(schema,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        xml.append(frame);schemas.append(schema)
        print('XML verified',rec['source_id'],flush=True)
    independent=pd.concat(xml,ignore_index=True)
    keys=['source_id','source_sha256','source_row','territory_id','territory_name','city','region','category']
    data=processed.merge(independent,on=keys,validate='one_to_one')
    assert len(data)==len(processed)==51200
    for col in ['unit_rent','prediction_lo','prediction_hi']:
        np.testing.assert_array_equal(data[col],data[col+'_xml'])
    data['flagged']=~data.prediction_interval_consistent
    data['direction']=np.select([data.unit_rent<data.prediction_lo,data.unit_rent>data.prediction_hi],['below_lower','above_upper'],default='inside')
    data['gap_czk_m2']=np.maximum.reduce([data.prediction_lo-data.unit_rent,data.unit_rent-data.prediction_hi,np.zeros(len(data))])
    data['gap_pct_point']=100*data.gap_czk_m2/data.unit_rent
    data['limits_reversed']=data.prediction_lo>data.prediction_hi
    data['nonpositive_limit']=(data.prediction_lo<=0)|(data.prediction_hi<=0)
    for alt in ['new_build_unit_rent','listing_median']:
        data[alt+'_inside_limits']=(data[alt]>=data.prediction_lo)&(data[alt]<=data.prediction_hi)
    bad=data[data.flagged].copy()
    assert len(bad)==2298
    write_table(out,'flagged_observations',tagged(bad))
    write_table(base/'audit','independent_xml_field_verification',tagged(pd.DataFrame(schemas)))
    for name,cols in [('quarter',['year','quarter','reference_date']),('territory',['territory_id','territory_name','city']),
                      ('category',['category']),('region',['region']),('city',['city']),('quarter_category',['year','quarter','category'])]:
        write_table(out,'summary_by_'+name,summarize_groups(data,cols))
    history=data.sort_values(['territory_id','category','reference_date']).copy()
    groups=history.groupby(['territory_id','category'])
    history['prior_point']=groups.unit_rent.shift(1)
    history['prior_lower']=groups.prediction_lo.shift(1)
    history['prior_upper']=groups.prediction_hi.shift(1)
    history['unchanged_limits_changed_point']=(history.prior_lower==history.prediction_lo)&(history.prior_upper==history.prediction_hi)&(history.prior_point!=history.unit_rent)
    write_table(out,'flagged_territory_histories',tagged(history[history.territory_id.isin(bad.territory_id.unique())]))
    anchors,composition=selection_sensitivity(data)
    write_table(out,'anchor_exclusion_sensitivity',anchors)
    write_table(out,'territorial_selection_composition',composition)
    evidence=dict(status='conditional_exploratory',independent_xml_rows_verified=len(data),flagged=len(bad),
        below_lower=int((bad.direction=='below_lower').sum()),above_upper=int((bad.direction=='above_upper').sum()),
        reversed_limits=int(data.limits_reversed.sum()),nonpositive_limits=int(data.nonpositive_limit.sum()),
        point_limit_formula_cells=sum(s['selected_point_limit_formula_cells'] for s in schemas),
        maximum_gap_czk_m2=float(bad.gap_czk_m2.max()),maximum_gap_percent_point=float(bad.gap_pct_point.max()),
        median_gap_czk_m2=float(bad.gap_czk_m2.median()),
        flagged_new_build_inside_limits=int(bad.new_build_unit_rent_inside_limits.sum()),
        flagged_listing_median_inside_limits=int(bad.listing_median_inside_limits.sum()),
        flagged_unchanged_limits_changed_point=int(history.loc[history.flagged,'unchanged_limits_changed_point'].sum()),
        target_Q3_class13_flagged=int(len(bad[(bad.year.between(2019,2025))&bad.quarter.eq(3)&bad.category.isin([1,3])])),
        no_corrections_or_primary_exclusions=True,scientific_cause_resolved=False)
    (out/'evidence_summary.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    return evidence
