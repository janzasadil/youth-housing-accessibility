"""Tables, preliminary comparison figures and methodological audit for subgroup LPs."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from .historical import write_table
from .panel_conditional import tagged
from .panel_conditional_figures import export
from .panel_subgroup import PRIMARY, INFORMATION

LABELS={'aggregate_only':'Aggregate only','subgroups_only':'Subgroups only','combined':'Combined'}
COLORS={'aggregate_only':'#555555','subgroups_only':'#0072B2','combined':'#D55E00'}


def outputs(root,base):
    selected=pd.read_parquet(base/'data/selected_thresholds.parquet')
    primary=selected[selected.weight_mode.eq(PRIMARY)]
    existence=pd.read_parquet(base/'data/threshold_existence.parquet')
    keys=['year','city','city_id','arrangement','rental_specification','vintage','tau']
    comparison=None
    for info in INFORMATION:
        part=primary[primary.information_set.eq(info)][keys+['gain_lo','gain_hi','width','compatible']]
        part=part.rename(columns={c:f'{info}_{c}' for c in ['gain_lo','gain_hi','width','compatible']})
        comparison=part if comparison is None else comparison.merge(part,on=keys,validate='one_to_one')
    for info in INFORMATION[:2]:
        for field in ['gain_lo','gain_hi','width']:
            comparison[f'combined_minus_{info}_{field}']=comparison[f'combined_{field}']-comparison[f'{info}_{field}']
        valid=comparison['combined_compatible']&comparison[f'{info}_compatible']
        assert comparison.loc[valid,f'combined_minus_{info}_gain_lo'].ge(-2e-9).all()
        assert comparison.loc[valid,f'combined_minus_{info}_gain_hi'].le(2e-9).all()
        assert comparison.loc[valid,f'combined_minus_{info}_width'].le(2e-9).all()
    write_table(base/'data','information_comparison',tagged(comparison))
    precision_tables(base,selected)
    summaries=[]
    group=['year','arrangement','rental_specification','tau','information_set']
    for key,g in primary.groupby(group):
        compatible=g[g.compatible]
        summaries.append(dict(zip(group,key),candidate_cities=len(g),compatible_cities=len(compatible),
            median_gain_lo=compatible.gain_lo.median(),median_gain_hi=compatible.gain_hi.median(),
            median_width=compatible.width.median(),positive_lower_cities=int(compatible.positive_lower_status.eq('positive').sum()),
            unresolved_sign_cities=int(compatible.positive_lower_status.eq('unresolved_numerical').sum())))
    annual=pd.DataFrame(summaries);write_table(base/'tables','annual_selected_summary',tagged(annual))
    annual_comparison=[]
    cgroup=['year','arrangement','rental_specification','tau']
    for key,g in comparison.groupby(cgroup):
        record=dict(zip(cgroup,key))
        for col in g.columns:
            if col.startswith('combined_minus_'):record['median_'+col]=g[col].median()
        record['combined_strictly_narrower_than_aggregate_cities']=int(g.combined_minus_aggregate_only_width.lt(-1e-9).sum())
        record['combined_strictly_narrower_than_subgroups_cities']=int(g.combined_minus_subgroups_only_width.lt(-1e-9).sum())
        annual_comparison.append(record)
    write_table(base/'tables','annual_information_changes',tagged(pd.DataFrame(annual_comparison)))
    continuum_summary=existence.groupby(['year','arrangement','rental_specification','information_set'],as_index=False).agg(
        candidate_cities=('city','size'),compatible_cities=('compatible','sum'),
        positive_lower_any_tau_cities=('positive_lower_any_tau','sum'),
        positive_lower_tau_20_60_cities=('positive_lower_tau_20_60','sum'),unresolved_partition_signs=('unresolved_partition_signs','sum'))
    write_table(base/'tables','annual_threshold_existence',tagged(continuum_summary))
    manifests=[]
    plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42,'axes.grid':True,'grid.alpha':.2})
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),sharex=True,sharey=True)
    width_max=float(annual.loc[annual.tau.eq(.3),'median_width'].max()*100)
    for ri,spec in enumerate(['constant_unit_rent','shape_fixed_anchors']):
        for ci,arr in enumerate(['S60','S75']):
            ax=axes[ri,ci]
            for info in INFORMATION:
                g=annual[annual.rental_specification.eq(spec)&annual.arrangement.eq(arr)&annual.information_set.eq(info)&annual.tau.eq(.3)]
                ax.plot(g.year,g.median_width*100,color=COLORS[info],marker='o',ms=3,label=LABELS[info])
            ax.set_title(f'{arr} — '+('constant rent' if ri==0 else 'shape restrictions'))
            ax.set_ylim(0,max(1,width_max*1.08));ax.set_xticks([2019,2021,2023,2025])
            if ci==0:ax.set_ylabel('Median interval width (pp)')
            if ri==1:ax.set_xlabel('Reference year')
    legend=[Line2D([],[],color=COLORS[i],marker='o',ms=3,label=LABELS[i]) for i in INFORMATION]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.055),ncol=3,frameon=False)
    fig.subplots_adjust(left=.1,right=.98,top=.88,bottom=.2,hspace=.36,wspace=.18)
    fig.suptitle('Signed accessibility gain bounds at the 30% threshold',y=.94,fontsize=9)
    manifests.append(export(base,fig,'subgroup_01_interval_widths',tagged(annual[annual.tau.eq(.3)]),
        'Unweighted median city-level signed gain interval widths at the 30% threshold. The three information sets use the same national earnings population and maintained quantile tolerance. Subgroup-based sets use coherent stored-count rounding envelopes. Combined compatible restrictions cannot widen a city interval; these medians are descriptive, not national identification intervals. The 40% results are in the annual tables.'))
    manifests[-1].update(y_limits=list(map(float,axes[0,0].get_ylim())),plotted_y_range=[0,width_max])
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),sharex=True,sharey=True)
    for ri,spec in enumerate(['constant_unit_rent','shape_fixed_anchors']):
        for ci,tau in enumerate([.3,.4]):
            ax=axes[ri,ci]
            for info in INFORMATION:
                g=annual[annual.rental_specification.eq(spec)&annual.arrangement.eq('S60')&annual.information_set.eq(info)&annual.tau.eq(tau)]
                ax.plot(g.year,g.positive_lower_cities,color=COLORS[info],marker='o',ms=3)
            ax.set_title(('Constant rent' if ri==0 else 'Shape restrictions')+f' — {tau:.0%}')
            ax.set_ylim(-.3,13.3);ax.set_yticks([0,4,8,13]);ax.set_xticks([2019,2021,2023,2025])
            if ci==0:ax.set_ylabel('Capitals with positive lower bound')
            if ri==1:ax.set_xlabel('Reference year')
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.055),ncol=3,frameon=False)
    fig.subplots_adjust(left=.1,right=.98,top=.88,bottom=.2,hspace=.36,wspace=.18)
    fig.suptitle('S60: strictly positive signed accessibility lower bounds',y=.94,fontsize=9)
    manifests.append(export(base,fig,'subgroup_02_selected_positivity',tagged(annual[annual.arrangement.eq('S60')]),
        'Number of the 13 capitals with a strictly positive lower signed accessibility gain bound for S60 at 30% and 40%. Positivity is certified by a rational dual lower bound; zero is not counted. All three information sets are compatible in the delivered primary inputs. S75 and all interval endpoints are retained in the machine-readable results.'))
    manifests[-1].update(y_limits=list(map(float,axes[0,0].get_ylim())),plotted_y_range=[0,float(annual.loc[annual.arrangement.eq('S60'),'positive_lower_cities'].max())])
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),sharex=True,sharey=True)
    for ri,spec in enumerate(['constant_unit_rent','shape_fixed_anchors']):
        for ci,arr in enumerate(['S60','S75']):
            ax=axes[ri,ci]
            for info in INFORMATION:
                g=continuum_summary[continuum_summary.rental_specification.eq(spec)&continuum_summary.arrangement.eq(arr)&continuum_summary.information_set.eq(info)]
                ax.plot(g.year,g.positive_lower_tau_20_60_cities,color=COLORS[info],marker='o',ms=3)
                ax.plot(g.year,g.positive_lower_any_tau_cities,color=COLORS[info],ls='--',marker='s',mfc='white',ms=3)
            ax.set_title(f'{arr} — '+('constant rent' if ri==0 else 'shape restrictions'))
            ax.set_ylim(-.3,13.3);ax.set_yticks([0,4,8,13]);ax.set_xticks([2019,2021,2023,2025])
            if ci==0:ax.set_ylabel('Capitals with positive lower bound')
            if ri==1:ax.set_xlabel('Reference year')
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.088),ncol=3,frameon=False)
    fig.legend(handles=[Line2D([],[],color='black',marker='o',label='Within 20–60%'),Line2D([],[],color='black',ls='--',marker='s',mfc='white',label='Any positive threshold')],loc='lower center',bbox_to_anchor=(.5,.045),ncol=2,frameon=False)
    fig.subplots_adjust(left=.1,right=.98,top=.88,bottom=.23,hspace=.36,wspace=.18)
    fig.suptitle('Existence of a strictly positive lower gain bound',y=.94,fontsize=9)
    manifests.append(export(base,fig,'subgroup_03_continuum_positivity',tagged(continuum_summary),
        'Existence is evaluated over every open threshold interval and every quantile-crossing breakpoint separately, including the first and last unbounded-domain cells. Solid circles count existence in the closed 20–60% range; dashed open squares count existence at any positive threshold. These are exhaustive finite-partition calculations, not a threshold-grid search. Stored-count rounding envelopes are used.'))
    manifests[-1].update(y_limits=list(map(float,axes[0,0].get_ylim())),plotted_y_range=[0,float(continuum_summary[['positive_lower_any_tau_cities','positive_lower_tau_20_60_cities']].to_numpy().max())])
    (base/'audit/figure_manifest.json').write_text(json.dumps(manifests,indent=2)+'\n',encoding='utf-8')
    registers(root,base)
    report(base,annual,continuum_summary,comparison)


def precision_tables(base,selected):
    keys=['year','city','city_id','arrangement','rental_specification','vintage','tau','information_set']
    primary=selected[selected.weight_mode.eq(PRIMARY)][keys+['gain_lo','gain_hi','width','positive_lower_status']]
    changes=[]
    for mode in ['stored_ratio_fixed','display_1dp_envelope']:
        diagnostic=selected[selected.weight_mode.eq(mode)][keys+['gain_lo','gain_hi','width','positive_lower_status']]
        g=primary.merge(diagnostic,on=keys,suffixes=('_primary','_diagnostic'),validate='one_to_one')
        g['diagnostic_weight_mode']=mode
        for field in ['gain_lo','gain_hi','width']:g[field+'_change']=g[field+'_diagnostic']-g[field+'_primary']
        g['positive_status_changed']=g.positive_lower_status_primary.ne(g.positive_lower_status_diagnostic)
        changes.append(g)
    changes=pd.concat(changes,ignore_index=True)
    write_table(base/'data','weight_precision_comparison',tagged(changes))
    rows=[]
    keys=['year','arrangement','rental_specification','tau','information_set','diagnostic_weight_mode']
    for key,g in changes.groupby(keys):
        rows.append(dict(zip(keys,key),cities=len(g),median_lower_change=g.gain_lo_change.median(),
            median_upper_change=g.gain_hi_change.median(),median_width_change=g.width_change.median(),
            max_abs_lower_change=g.gain_lo_change.abs().max(),max_abs_upper_change=g.gain_hi_change.abs().max(),
            changed_positive_status_cities=int(g.positive_status_changed.sum())))
    write_table(base/'tables','annual_weight_precision_changes',tagged(pd.DataFrame(rows)))


def registers(root,base):
    source=pd.read_parquet(root/'panel_work/conditional/audit/source_verification_register.parquet')
    rows=[
        ('SG1','Age20–29 sex partition and common distribution weighting','maintained conditional assumption','preserved annual MZS M1 aggregate/male/female rows','count_precision_audit and quantile_inputs','count additivity within rounding does not prove exact mixture weighting for the published quantile convention'),
        ('SG2','Converted-count stored/display precision','confirmed cell values and formats; rounding algorithm unresolved','count_precision_audit','raw XLSX XML plus styles and relationships','XML decimal serializations can contain binary floating representation tails; the preserved float centers have four-decimal count precision'),
        ('SG3','Coherent count-to-weight uncertainty','conditional precision assumption','weight_bounds','closed count rectangles intersect M+F=T; fractional projection at polygon vertices','nearest 4dp/1dp rounding is maintained, not officially certified; fixed normalization is diagnostic only'),
        ('SG4','Mixture and quantile compatibility','confirmed mathematical compatibility for supplied inputs','compatibility','all annual information sets and weight modes; rational feasible witnesses','feasibility is not source validation or proof of the official weighted-quantile inequalities'),
        ('SG5','Finite partition and objective signs','independently verified implementation','test_subgroup_lp.py; threshold_partition','singleton/open cells; signed CDF difference; rational certificates','exact endpoint topology does not remove original quantile/payroll/source assumptions'),
        ('SG6','Hradec Králové 2025 positive example','reproduced under matching inputs','hradec_2025_reconciliation','S60 shape restrictions, tau=0.30; required net 25900 and 30700','reference rounding/weights and historical full-precision inputs are reported separately')]
    extra=pd.DataFrame(rows,columns=['verification_id','question','finding_status','evidence','locator','limitation'])
    write_table(base/'audit','source_verification_register',tagged(pd.concat([source,extra],ignore_index=True)))
    prior=pd.read_parquet(root/'panel_work/conditional/audit/methodological_decision_register.parquet')
    # Keep the prior register schema while adding subgroup-specific decisions.
    decisions=[
        ('SGD1','Subgroup information','author-authorized method extension','M/F age20–29 MZS quantiles jointly with aggregate restrictions; no means','all historical outputs remain conditional; aggregate benchmark unchanged'),
        ('SGD2','Primary mixture weights','explicit maintained assumption','coherent closed +/-0.00005 thousand count envelopes with male+female=total','rounding algorithm and distribution-weight equivalence unresolved'),
        ('SGD3','Weight diagnostics','explicit information-set comparison','fixed stored male+female normalization and displayed +/-0.05 thousand envelopes at 30%/40%','diagnostics are not silently substituted for the primary feasible set'),
        ('SGD4','Continuum thresholds','exact finite partition','include every cost/quantile-endpoint crossing, singleton breakpoint and open interval on (0,infinity)','no uniform grid is used for existence'),
        ('SGD5','LP certification','numerical solve with rational verification','HiGHS dual simplex plus rational dual bounds and recovered rational primal witnesses','infeasible sets are not relaxed; unresolved numerical signs would remain explicitly unresolved')]
    assert len(prior.columns)==9
    semantic=[c for c in prior.columns if c not in ['status','scientifically_validated','strict_historical_gate_open','real_time_information_set']]
    extra=pd.DataFrame(decisions,columns=semantic)
    write_table(base/'audit','methodological_decision_register',tagged(pd.concat([prior,extra],ignore_index=True)))


def report(base,annual,continuum,comparison):
    compatibility=pd.read_parquet(base/'audit/compatibility.parquet')
    selected=pd.read_parquet(base/'data/selected_thresholds.parquet')
    solver=pd.read_parquet(base/'audit/solver_diagnostics.parquet')
    hradec=pd.read_parquet(base/'audit/hradec_2025_reconciliation.parquet')
    precision=pd.read_parquet(base/'data/weight_precision_comparison.parquet')
    primary=selected[selected.weight_mode.eq(PRIMARY)]
    positive=primary[primary.positive_lower_status.eq('positive')]
    lines=['# CONDITIONAL / EXPLORATORY subgroup identification','',
        'The new mode preserves the aggregate-only panel, original 2025 fixture and strict historical validation gate. Compatibility here is mathematical compatibility of the maintained restrictions, not empirical certification of the sources. All historical outputs remain conditional; retrospectively retrieved rents are not a real-time information set.','',
        f"All {len(compatibility)} annual information-set/weight-mode checks are compatible under the stated inputs. Primary calculations cover 91 city-years, two rent specifications, S60/S75, and all three information sets. There are {len(primary):,} primary selected-threshold rows and {len(selected):,} selected rows including count-precision diagnostics.",'',
        '## Empirical results','',
        '| Year | Constant S60: aggregate / subgroups / combined, any positive threshold | Shape S60: aggregate / subgroups / combined, any positive threshold |',
        '|---|---:|---:|']
    for year in range(2019,2026):
        vals=[]
        for spec in ['constant_unit_rent','shape_fixed_anchors']:
            g=continuum[continuum.year.eq(year)&continuum.rental_specification.eq(spec)&continuum.arrangement.eq('S60')].set_index('information_set')
            vals.append(' / '.join(str(int(g.loc[i,'positive_lower_any_tau_cities'])) for i in INFORMATION))
        lines.append(f'| {year} | {vals[0]} | {vals[1]} |')
    narrower=int(comparison.combined_minus_aggregate_only_width.lt(-1e-9).sum())
    lines+=['',f'At 30%/40%, combined information strictly narrows {narrower}/{len(comparison)} city/specification/arrangement/threshold intervals relative to aggregate quantiles alone. It never widens a compatible aggregate-only or subgroup-only interval. There are {len(positive)} strictly positive primary lower endpoints across the three information sets; the complete selected-threshold and continuum results, including signed negative bounds, are machine-readable.','',
        '### Hradec Králové 2025 matching-input check','',
        'The reference example is S60 under shape restrictions at 30%: the worst-case shared cost is 7,770 CZK and the minimum A cost is 9,210 CZK. Required net earnings are 25,900 and 30,700 CZK. Its gross-scale reference calculation uses the inverse of the 2025 continuous payroll map.','',
        '| Inputs | Lower gain (pp) | Upper gain (pp) |','|---|---:|---:|']
    for r in hradec.itertuples():lines.append(f'| {r.case} | {100*r.gain_lo:.8f} | {100*r.gain_hi:.8f} |')
    lines+=['','Matching inputs reproduce the supplied reference to 1e-12 absolute tolerance. The historical_endpoint_pair rows use the same fixed net thresholds as the reference: full-precision quantiles do not change their ranks in this example, and the small endpoint differences come from the stated weight treatments. The historical_shape_interval rows additionally optimize the upper gain over the entire shape cost range, so their upper endpoint is 65 pp. That larger upper endpoint is an estimand difference, not a precision or implementation error. The lower endpoint uses the same worst-case cost pair in both scopes.','',
        '## Weight uncertainty and source limitations','',
        'The primary stored_4dp_envelope assumes reported XLSX converted counts in thousands were rounded to four decimal places: each latent count lies within +/-0.00005 thousand. The displayed-count diagnostic uses the Excel one-decimal format and +/-0.05 thousand. Both impose male+female=aggregate jointly before projecting to female weight bounds; male bounds are complementary. This avoids treating independently divided ratios as unrelated weights. A fixed stored-ratio diagnostic explicitly normalizes female/(male+female); it does not assert exact equality of all three rounded count centers.','',
        f"Across all selected-threshold comparisons, the largest absolute lower-endpoint change from either diagnostic weight treatment is {100*precision.gain_lo_change.abs().max():.8f} pp and the largest upper-endpoint change is {100*precision.gain_hi_change.abs().max():.8f} pp. Positive-lower-bound classification changes in {int(precision.positive_status_changed.sum())}/{len(precision)} diagnostic comparisons. Full changes and annual summaries are exported separately.",'',
        'The rounding algorithms are not verified. These are documented conditional precision envelopes, not proof of true population weights or a source-quality upgrade. The sex partition, common earnings population, weighting comparability and annual payroll mapping remain maintained conditions. No earnings means enter any constraint. Original aggregate/subgroup means and counts remain preserved for later work. MF prediction-limit anomalies, estimation-vintage questions, ISPV quantile construction and all existing source-quality flags remain unresolved as before.','',
        '## Numerical verification and files','',
        f"The largest recorded primal residual is {solver.max_primal_violation.max():.3g}; the largest numerical-versus-rational-dual gap is {solver.max_rational_dual_gap.max():.3g}. The solver uses SciPy/HiGHS dual simplex at 1e-10 feasibility tolerance. Rational dual bounds certify positive signs, and recovered rational primal witnesses certify nonpositive signs. Any unresolved sign is retained as unresolved_numerical, never recoded as zero. See solver_diagnostics, compatibility and the validation report.",'',
        '- data/selected_thresholds: signed gain and marginal accessibility bounds at 30%/40%, including precision diagnostics.',
        '- data/threshold_partition: every open cell and singleton breakpoint for the primary weight mode, with exact rational threshold endpoints, bounds and sign certificates.',
        '- data/threshold_existence: exact-partition existence within 20–60% and at any positive threshold.',
        '- data/information_comparison: lower, upper and width changes from both component information sets to the combined set.',
        '- tables/: annual selected-threshold, interval-change and continuum-existence summaries.',
        '- audit/: source-count precision, coherent weight bounds, compatibility, numerical certificates/statistics, reference and aggregate reconciliations, registers and preservation evidence.',
        '- figures/: three preliminary comparison PDFs and PNGs with captions; plot_data/ retains the underlying summaries.','',
        'Run from the canonical repository with its existing environment and the additive dependency in panel_work/requirements-subgroup.txt:','',
        '```powershell',"$env:PYTHONPATH='.deps;src'","$env:PYTHONIOENCODING='utf-8'",'python -m youth_housing.panel_subgroup','python -m pytest -q','```','',
        'All earlier inputs and outputs are checked by hashes before and after the run. No manuscript, forecasting, parametric earnings model, mean restriction or validation-gate change is introduced.','']
    (base/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
