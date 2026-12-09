"""Conditional subgroup identification; additive to the aggregate-only panel."""
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction as Q
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
import scipy

from .historical import digest, write_table, exact_gain
from .panel_conditional import tagged
from .subgroup_lp import QuantileMixture, rational as F, count_weight_bounds

PROBS = [.1, .25, .5, .75, .9]
PERCENTILES = [10, 25, 50, 75, 90]
INFORMATION = ['aggregate_only', 'subgroups_only', 'combined']
PRIMARY = 'stored_4dp_envelope'


def preserve(root, base):
    path = base/'preserved_inputs.json'
    if path.exists():
        prior = json.loads(path.read_text(encoding='utf-8'))
    else:
        old = root/'panel_work/conditional'
        prior = json.loads((old/'preserved_inputs.json').read_text(encoding='utf-8'))
        prior.update(json.loads((old/'delivery_manifest.json').read_text(encoding='utf-8'))['sha256'])
        for p in [old/'delivery_manifest.json', root/'housing_subgroup_bounds.py',
                  root/'output/conditional_historical_analysis_2026-12-06.zip',
                  root/'output/conditional_historical_analysis_2026-12-06.receipt.json']:
            prior[p.relative_to(root).as_posix()] = digest(p)
        path.write_text(json.dumps(prior, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for p, h in prior.items():
        if digest(root/p) != h:raise ValueError('Prior input/output changed: '+p)
    return len(prior)


def qset(row):
    for p in PERCENTILES:
        if not row[f'net_p{p}_supported']:raise ValueError('Subgroup payroll domain unsupported')
    return [(p, F(row[f'net_p{k}_lo']), F(row[f'net_p{k}_hi'])) for p, k in zip(PROBS, PERCENTILES)]


def count_sources(root, earnings):
    manifest = json.loads((root/'panel_work/download_manifest.json').read_text(encoding='utf-8'))
    records = {r['source_id']:r for r in manifest}
    ns = {'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    out = []
    for row in earnings.to_dict('records'):
        record = records[row['source_id']]
        with zipfile.ZipFile(root/record['path']) as z:
            wb = ET.fromstring(z.read('xl/workbook.xml'))
            sheet=next(s for s in wb.find('m:sheets',ns) if s.attrib['name']=='MZS-M1')
            rid=sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
            rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
            target=next(r.attrib['Target'] for r in rels if r.attrib['Id']==rid)
            target=target.lstrip('/') if target.startswith('/') else 'xl/'+target
            xml = ET.fromstring(z.read(target))
            address = 'B'+str(row['source_row'])
            cell = xml.find(f'.//m:c[@r="{address}"]/m:v', ns)
            raw = cell.text
            assert float(raw) == float(row['converted_count_thousands'])
            center=F(row['converted_count_thousands'])
            assert center*10000 == int(center*10000)
            assert abs(F(raw)-center)<Q(1,10**10)
            styles=ET.fromstring(z.read('xl/styles.xml'))
            style_index=int(xml.find(f'.//m:c[@r="{address}"]',ns).attrib.get('s','0'))
            format_id=styles.find('m:cellXfs',ns)[style_index].attrib['numFmtId']
            display_format=next(x.attrib['formatCode'] for x in styles.find('m:numFmts',ns) if x.attrib['numFmtId']==format_id)
            assert display_format=='#,##0.0'
        displayed = Decimal(raw).quantize(Decimal('.1'), rounding=ROUND_HALF_UP)
        out.append(dict(year=row['year'], sex=row['sex'], source_id=row['source_id'], source_sha256=record['sha256'],
            sheet='MZS-M1', cell=address, stored_xml_value=raw, stored_count_thousands=float(raw),
            displayed_count_thousands=float(displayed), display_format=display_format,
            xml_decimal_minus_existing_float_center_exact=str(F(raw)-center),
            stored_rounding_half_unit_thousands=.00005, displayed_rounding_half_unit_thousands=.05,
            precision_assumption='nearest 4dp stored / 1dp displayed closed envelopes; rounding algorithm unverified'))
    return pd.DataFrame(out)


def engines(earnings, count_data):
    result, diagnostics, weights = {}, [], []
    for year, g in earnings.groupby('year'):
        by = {r['sex']:r for r in g.to_dict('records')}
        cs = count_data[count_data.year.eq(year)].set_index('sex')
        qa, qm, qf = (qset(by[s]) for s in ['ALL', 'M', 'F'])
        aggregate = QuantileMixture(qa, [[]], [(1, 1)])
        for mode in [PRIMARY, 'stored_ratio_fixed', 'display_1dp_envelope']:
            column = 'displayed_count_thousands' if mode.startswith('display') else 'stored_count_thousands'
            m, f, t = [F(cs.loc[s, column]) for s in ['M', 'F', 'ALL']]
            if mode == 'stored_ratio_fixed':
                wf = f/(m+f); bounds = [(1-wf, 1-wf), (wf, wf)]; vertices = [(m, f)]
                count_status = 'diagnostic normalization by M+F; not exact aggregate count equality'
            else:
                bounds, vertices = count_weight_bounds(m, f, t, '.05' if mode.startswith('display') else '.00005')
                count_status = 'coherent joint count envelope with M+F=T'
            for sex, (lo, hi) in zip(['M', 'F'], bounds):
                weights.append(dict(year=year, weight_mode=mode, sex=sex, weight_lo=float(lo), weight_hi=float(hi),
                    weight_lo_exact=str(lo), weight_hi_exact=str(hi), reported_count_sum_gap_thousands=float(m+f-t),
                    count_polytope_vertices=json.dumps([[str(x), str(y)] for x, y in vertices]), count_status=count_status,
                    primary=mode == PRIMARY, count_rounding_algorithm_verified=False))
            es = [aggregate, QuantileMixture([], [qm, qf], bounds), QuantileMixture(qa, [qm, qf], bounds)]
            for information, engine in zip(INFORMATION, es):
                result[year, mode, information] = engine
                diagnostics.append(dict(year=year, weight_mode=mode, information_set=information,
                    compatible=engine.compatible, solver_status=engine.compatibility_status,
                    solver_message=engine.compatibility_message,
                    rational_feasible_witness=engine.compatibility_witness is not None,
                    restrictions_relaxed=False, source_compatibility_is_not_validation=True))
    return result, pd.DataFrame(diagnostics), pd.DataFrame(weights)


def gain(engine, row, tau):
    lower = engine.gain(F(row.housing_cost_hi)/tau, F(row.a_cost_lo)/tau)
    upper = engine.gain(F(row.housing_cost_lo)/tau, F(row.a_cost_hi)/tau)
    return dict(gain_lo=lower['lo'], gain_hi=upper['hi'], width=upper['hi']-lower['lo'],
                lower_exact=lower['lo_exact'], upper_exact=upper['hi_exact'],
                lower_certificate=lower['lower_certificate'], lower_feasible_witness=lower['lower_feasible_witness'],
                positive_lower_status=lower['sign'])


def threshold_cells(row, endpoints):
    costs = [F(getattr(row, c)) for c in ['housing_cost_lo', 'housing_cost_hi', 'a_cost_lo', 'a_cost_hi']]
    knots = sorted({c/q for c in costs for q in endpoints if c > 0 and q > 0} | {Q(1,5), Q(3,10), Q(2,5), Q(3,5)})
    previous = Q(0)
    for knot in knots:
        yield 'open_interval', previous, knot, (previous+knot)/2
        yield 'breakpoint', knot, knot, knot
        previous = knot
    yield 'open_interval', previous, None, previous*2


def reference_reconciliation(root, base, annual_engines, costs):
    import importlib.util
    spec = importlib.util.spec_from_file_location('supplied_subgroup_reference', root/'housing_subgroup_bounds.py')
    reference = importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    q = lambda v:[(p, Q(x)-Q(1,2), Q(x)+Q(1,2)) for p, x in zip(PROBS, v)]
    qa=q([24871,32091,40361,50771,65069]);qm=q([25196,33664,42105,53117,68706]);qf=q([24444,30500,37808,47241,59406])
    s, a = Q(25900-2570)*1000/734, Q(30700-2570)*1000/734
    variants = [('supplied_displayed_fixed', Q('153.2')/Q('379.9')), ('supplied_stored_fixed', Q('153.1977')/Q('379.9065'))]
    rows=[]
    for label, w in variants:
        wb=[(1-w,1-w),(w,w)]
        expected = reference.bounds(qa,[qm,qf],wb,s,a)
        found = QuantileMixture(qa,[qm,qf],wb).gain(s,a)
        np.testing.assert_allclose([found['lo'],found['hi']], expected, rtol=0, atol=1e-12)
        rows.append(dict(case=label, objective_scope='fixed_worst_case_cost_pair_for_lower', gain_lo=found['lo'],gain_hi=found['hi'],reference_lo=expected[0],reference_hi=expected[1],
                         lower_exact=found['lo_exact'],change_reason='matching reference quantiles, gross scale and weights'))
    row=next(r for r in costs.itertuples() if r.year==2025 and r.city.startswith('Hradec') and r.arrangement=='S60' and r.rental_specification=='shape_fixed_anchors')
    assert F(row.housing_cost_hi)/Q(3,10)==25900 and F(row.a_cost_lo)/Q(3,10)==30700
    for mode in [PRIMARY,'stored_ratio_fixed','display_1dp_envelope']:
        pair=annual_engines[2025,mode,'combined'].gain(25900,30700)
        rows.append(dict(case='historical_endpoint_pair_'+mode,objective_scope='fixed_worst_case_cost_pair_for_lower',
            gain_lo=pair['lo'],gain_hi=pair['hi'],lower_exact=pair['lo_exact'],
            change_reason='same fixed net thresholds as reference; full-precision XLSX quantiles and stated weight treatment'))
        v=gain(annual_engines[2025,mode,'combined'],row,Q(3,10))
        rows.append(dict(case='historical_shape_interval_'+mode,objective_scope='full_shape_cost_uncertainty',gain_lo=v['gain_lo'],gain_hi=v['gain_hi'],
            lower_exact=v['lower_exact'],change_reason='same lower cost pair; upper bound additionally optimizes the full shape cost range, unlike fixed-pair reference'))
    write_table(base/'audit','hradec_2025_reconciliation',tagged(pd.DataFrame(rows)))


def run(root):
    base=root/'panel_work/subgroup';base.mkdir(parents=True,exist_ok=True)
    protected=preserve(root,base)
    earnings=pd.read_parquet(root/'panel_work/data/processed/ispv_earnings_annual.parquet')
    earnings=earnings[earnings.sector.eq('MZS')&earnings.age.eq('20_29')].copy()
    assert len(earnings)==21
    counts=count_sources(root,earnings);write_table(base/'audit','count_precision_audit',tagged(counts))
    es,compatibility,weights=engines(earnings,counts)
    write_table(base/'audit','compatibility',tagged(compatibility));write_table(base/'audit','weight_bounds',tagged(weights))
    quantile_rows=[]
    for r in earnings.to_dict('records'):
        for p,k in zip(PROBS,PERCENTILES):
            quantile_rows.append(dict(year=r['year'],sex=r['sex'],p=p,gross=r[f'gross_p{k}'],
                net_lo=r[f'net_p{k}_lo'],net_hi=r[f'net_p{k}_hi'],source_id=r['source_id'],source_sha256=r['source_sha256'],
                source_quantile_compatibility_verified=r['source_quantile_compatibility_verified'],
                quantile_algorithm=r['quantile_algorithm'],gross_tolerance_czk=.5))
    write_table(base/'data','quantile_inputs',tagged(pd.DataFrame(quantile_rows)))
    costs=pd.read_parquet(root/'panel_work/conditional/data/city_year_results.parquet')
    costs=costs[costs.arrangement.isin(['S60','S75'])].copy()
    write_table(base/'data','rental_cost_inputs',costs)
    reference_reconciliation(root,base,es,costs)
    selected,continuum,existence=[],[],[]
    aggregate_reconciliation=[]
    for year, g in costs.groupby('year'):
        print(f'Subgroup identification: {year}',flush=True)
        endpoints=sorted({x for e in [es[year,PRIMARY,'combined']] for x in e.endpoints})
        for row in g.itertuples():
            key=dict(year=year,city=row.city,city_id=row.city_id,arrangement=row.arrangement,
                     rental_specification=row.rental_specification,vintage=row.vintage)
            for mode in [PRIMARY,'stored_ratio_fixed','display_1dp_envelope']:
                for info in INFORMATION:
                    engine=es[year,mode,info]
                    for tau in [Q(3,10),Q(2,5)]:
                        v=gain(engine,row,tau) if engine.compatible else {}
                        if engine.compatible:
                            alo=engine.gain(F(row.a_cost_hi)/tau,0)['lo']+1
                            ahi=engine.gain(F(row.a_cost_lo)/tau,0)['hi']+1
                            slo=engine.gain(F(row.housing_cost_hi)/tau,0)['lo']+1
                            shi=engine.gain(F(row.housing_cost_lo)/tau,0)['hi']+1
                            v.update(a_access_lo=alo,a_access_hi=ahi,shared_access_lo=slo,shared_access_hi=shi)
                        selected.append(dict(**key,weight_mode=mode,information_set=info,tau=float(tau),tau_exact=str(tau),
                                             compatible=engine.compatible,**v))
            events=list(threshold_cells(row,endpoints))
            for info in INFORMATION:
                engine=es[year,PRIMARY,info]
                positive_any,positive_range,unresolved,unresolved_range=0,0,0,0
                for kind,left,right,tau in events:
                    v=gain(engine,row,tau) if engine.compatible else {}
                    inside=Q(1,5)<=tau<=Q(3,5)
                    positive=v.get('positive_lower_status')=='positive'
                    positive_any+=positive;positive_range+=positive and inside
                    unresolved+=v.get('positive_lower_status')=='unresolved_numerical'
                    unresolved_range+=(v.get('positive_lower_status')=='unresolved_numerical') and inside
                    continuum.append(dict(**key,weight_mode=PRIMARY,information_set=info,compatible=engine.compatible,
                        cell_kind=kind,tau_left_exact=str(left),tau_right_exact='' if right is None else str(right),
                        left_closed=kind=='breakpoint',right_closed=kind=='breakpoint',
                        representative_tau_exact=str(tau),in_20_60=inside,**v))
                existence.append(dict(**key,weight_mode=PRIMARY,information_set=info,compatible=engine.compatible,
                    positive_lower_any_tau=(True if positive_any else None if unresolved else False) if engine.compatible else None,
                    positive_lower_tau_20_60=(True if positive_range else None if unresolved_range else False) if engine.compatible else None,
                    positive_partition_cells=positive_any,positive_partition_cells_20_60=positive_range,
                    unresolved_partition_signs=unresolved,partition_cells=len(events)))
            # Compare the new aggregate LP to the unchanged analytical formulas.
            eg=earnings[earnings.year.eq(year)&earnings.sex.eq('ALL')].iloc[0]
            lower=[F(eg[f'net_p{k}_lo']) for k in PERCENTILES];upper=[F(eg[f'net_p{k}_hi']) for k in PERCENTILES]
            for tau in [Q(3,10),Q(2,5)]:
                expected_lo=exact_gain(F(row.a_cost_lo)/tau,F(row.housing_cost_hi)/tau,PROBS,lower,upper)[0]
                expected_hi=exact_gain(F(row.a_cost_hi)/tau,F(row.housing_cost_lo)/tau,PROBS,lower,upper)[1]
                found=gain(es[year,PRIMARY,'aggregate_only'],row,tau)
                np.testing.assert_allclose([found['gain_lo'],found['gain_hi']],[expected_lo,expected_hi],rtol=0,atol=2e-10)
                aggregate_reconciliation.append(dict(**key,tau=float(tau),lp_lo=found['gain_lo'],lp_hi=found['gain_hi'],
                                                       benchmark_lo=expected_lo,benchmark_hi=expected_hi))
        for folder,name,rows in [('data','selected_thresholds',selected),('data','threshold_partition',continuum),('data','threshold_existence',existence)]:
            write_table(base/folder,name,tagged(pd.DataFrame(rows)))
    write_table(base/'audit','aggregate_benchmark_reconciliation',tagged(pd.DataFrame(aggregate_reconciliation)))
    stats=[]
    for (year,mode,info),engine in es.items():
        stats.append(dict(year=year,weight_mode=mode,information_set=info,lp_solves=engine.solves,
            cached_threshold_orderings=len(engine.cache),max_primal_violation=engine.max_primal_violation,
            max_rational_dual_gap=engine.max_certificate_gap,unresolved_signs=engine.unresolved_signs))
    write_table(base/'audit','solver_diagnostics',tagged(pd.DataFrame(stats)))
    from .panel_subgroup_outputs import outputs
    outputs(root,base)
    run_info=dict(status='conditional_exploratory',scientifically_validated=False,strict_historical_gate_open=False,
        real_time_information_set=False,protected_files_verified=preserve(root,base),protected_files_before=protected,
        reference_sha256=digest(root/'housing_subgroup_bounds.py'),scipy_version=scipy.__version__,python_version=sys.version,
        partition='exact rational endpoint ordering; singleton and open cells',means_used=False,
        weight_primary=PRIMARY,weight_rounding_algorithm_verified=False,
        continuum_source='finite quantile-crossing breakpoints, including endpoint values separately; no uniform grid')
    (base/'run_manifest.json').write_text(json.dumps(run_info,indent=2)+'\n',encoding='utf-8')
    print('Subgroup outputs complete; strict historical gate remains closed.',flush=True)


if __name__=='__main__':run(Path(__file__).resolve().parents[2])
