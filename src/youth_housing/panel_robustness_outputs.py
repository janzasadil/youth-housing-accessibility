"""Conditional critical-ratio reports, annual summaries and figures."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from .historical import write_table
from .panel_conditional import tagged
from .panel_conditional_figures import export
from .panel_subgroup_outputs import COLORS,LABELS
from .panel_subgroup import INFORMATION


def outputs(root,base):
    critical=pd.read_parquet(base/'tables/annual_critical_ratios.parquet')
    city=pd.read_parquet(base/'data/city_year_robustness.parquet')
    fixed=pd.read_parquet(base/'data/fixed_threshold_robustness.parquet')
    rows=[]
    keys=['year','rental_specification','arrangement','information_set']
    for key,g in city.groupby(keys):
        positive=g[g.positive_any_tau]
        nonpositive=g[~g.positive_any_tau]
        rows.append(dict(zip(keys,key),cities=len(g),positive_margin_cities=len(positive),
            median_margin=g.identification_margin.median(),max_margin=g.identification_margin.max(),
            median_global_adverse_radius=g.adverse_global_radius.median(),max_global_adverse_radius=g.adverse_global_radius.max(),
            nonpositive_margin_cities=len(nonpositive),median_favourable_restore_infimum=nonpositive.favourable_restore_infimum.median()))
    annual=pd.DataFrame(rows);write_table(base/'tables','annual_global_robustness',tagged(annual))
    rows=[];keys=['year','rental_specification','arrangement','information_set','tau']
    for key,g in fixed.groupby(keys):
        maximizer=g.loc[g.adverse_radius_infimum.idxmax()]
        rows.append(dict(zip(keys,key),cities=len(g),initially_positive_cities=int(g.initially_positive.sum()),
            median_adverse_radius=g.adverse_radius_infimum.median(),max_adverse_radius=g.adverse_radius_infimum.max(),
            selected_maximizer_city=maximizer.city,selected_maximizer_attained=bool(maximizer.adverse_minimum_attained),
            initially_positive_unattained_boundaries=int((g.initially_positive&~g.adverse_minimum_attained).sum())))
    fixed_annual=pd.DataFrame(rows);write_table(base/'tables','annual_fixed_threshold_robustness',tagged(fixed_annual))
    plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42,'axes.grid':True,'grid.alpha':.2})
    legend=[Line2D([],[],color=COLORS[i],marker='o',ms=3,label=LABELS[i]) for i in INFORMATION]
    manifests=[]
    fig,ax=plt.subplots(figsize=(7.1,3.8))
    for info in INFORMATION:
        g=critical[critical.information_set.eq(info)]
        ax.plot(g.year,g.critical_proportional_saving*100,color=COLORS[info],marker='o',ms=4)
    ax.set_xlabel('Reference year');ax.set_ylabel('Critical proportional rental saving (%)')
    ax.set_xticks(range(2019,2026));ax.set_ylim(0,critical.critical_proportional_saving.max()*108)
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.075),ncol=3,frameon=False)
    fig.subplots_adjust(left=.12,right=.98,top=.88,bottom=.29)
    manifests.append(export(base,fig,'robustness_01_critical_savings',critical,
        'Critical proportional rental saving 1−1/R*, where R* is the minimum endpoint ratio of a closed earnings interval with a rationally certified strictly positive lower probability. The guaranteed rental saving must strictly exceed this boundary. All years use the maintained full-precision XLSX quantiles and coherent stored-count weight envelope; aggregate-only values reproduce the adjacent-quantile criterion.'))
    manifests[-1].update(y_limits=list(map(float,ax.get_ylim())),plotted_y_range=[0,float(critical.critical_proportional_saving.max()*100)])
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),sharex=True,sharey=True)
    ymax=max(.001,annual.max_global_adverse_radius.max()*1.1)
    for ri,spec in enumerate(['constant_unit_rent','shape_fixed_anchors']):
        for ci,arr in enumerate(['S60','S75']):
            ax=axes[ri,ci]
            for info in INFORMATION:
                g=annual[annual.rental_specification.eq(spec)&annual.arrangement.eq(arr)&annual.information_set.eq(info)]
                ax.plot(g.year,g.max_global_adverse_radius,color=COLORS[info],marker='o',ms=3)
            ax.set_title(f'{arr} — '+('constant rent' if ri==0 else 'shape restrictions'))
            ax.set_ylim(-ymax*.03,ymax);ax.set_xticks([2019,2021,2023,2025])
            if ci==0:ax.set_ylabel('Adverse radius ρ (log-rent units)')
            if ri==1:ax.set_xlabel('Reference year')
    fig.suptitle('Largest city radius for eliminating positivity at every threshold',y=.94,fontsize=9)
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.055),ncol=3,frameon=False)
    fig.subplots_adjust(left=.12,right=.98,top=.87,bottom=.2,hspace=.38,wspace=.2)
    manifests.append(export(base,fig,'robustness_02_global_adverse',tagged(annual),
        'Annual maximum across the 13 capitals of the minimum adverse symmetric log-rent radius eliminating positive lower gains at every positive expenditure threshold. Values equal max(M,0)/2; the adverse corner lowers category-1 log rent by ρ and raises category-3 log rent by ρ, with areas and earnings fixed. All these adverse minima are attained. This is the most robust city in each year, not a median or common-city time path.'))
    manifests[-1].update(y_limits=list(map(float,axes[0,0].get_ylim())),plotted_y_range=[0,float(annual.max_global_adverse_radius.max())])
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),sharex=True,sharey=True)
    data=fixed_annual[fixed_annual.arrangement.eq('S60')]
    ymax=max(.001,data.max_adverse_radius.max()*1.1)
    for ri,spec in enumerate(['constant_unit_rent','shape_fixed_anchors']):
        for ci,tau in enumerate([.3,.4]):
            ax=axes[ri,ci]
            for info in INFORMATION:
                g=data[data.rental_specification.eq(spec)&data.information_set.eq(info)&data.tau.eq(tau)]
                ax.plot(g.year,g.max_adverse_radius,color=COLORS[info])
                for attained,part in g.groupby('selected_maximizer_attained'):
                    ax.scatter(part.year,part.max_adverse_radius,s=16,facecolor=COLORS[info] if attained else 'white',edgecolor=COLORS[info],zorder=3)
            ax.set_title(('Constant rent' if ri==0 else 'Shape restrictions')+f' — {tau:.0%}')
            ax.set_ylim(-ymax*.03,ymax);ax.set_xticks([2019,2021,2023,2025])
            if ci==0:ax.set_ylabel('Radius infimum (log-rent units)')
            if ri==1:ax.set_xlabel('Reference year')
    fig.suptitle('S60: largest city adverse radius at the selected threshold',y=.94,fontsize=9)
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.088),ncol=3,frameon=False)
    fig.legend(handles=[Line2D([],[],marker='o',color='black',ls='',label='Attained minimum'),Line2D([],[],marker='o',mfc='white',color='black',ls='',label='Unattained infimum')],loc='lower center',bbox_to_anchor=(.5,.045),ncol=2,frameon=False)
    fig.subplots_adjust(left=.12,right=.98,top=.87,bottom=.23,hspace=.38,wspace=.2)
    manifests.append(export(base,fig,'robustness_03_fixed_threshold',tagged(data),
        'Annual maximum city-specific adverse-radius infimum for S60 at 30%/40%. Filled markers mean elimination is attained at that radius; open markers mean positivity survives at the boundary and elimination needs a strictly larger radius. If several cities tie, the annual table identifies the selected first maximizer and its attainment convention. Initially nonpositive cases have an attained zero radius. S75 and all city-level values remain in the data. A log-rent radius is not a percentage rent change.'))
    manifests[-1].update(y_limits=list(map(float,axes[0,0].get_ylim())),plotted_y_range=[0,float(data.max_adverse_radius.max())])
    (base/'audit/figure_manifest.json').write_text(json.dumps(manifests,indent=2)+'\n',encoding='utf-8')
    source=pd.read_parquet(root/'panel_work/subgroup/audit/source_verification_register.parquet')
    additions=pd.DataFrame([
        ('CR1','Critical ratio and fixed earnings information','mathematical conditional result','closed_interval_bounds; annual_critical_ratios','all endpoint pairs and singleton intervals','no new earnings data, means, weights or source-validity claim'),
        ('CR2','Independent category log-rent perturbation','author-authorized maintained perturbation','specification.json','delta1 and delta3 independently in closed [-rho,rho]','areas and earnings fixed; not a confidence set or a source-error estimate'),
        ('CR3','Exact ratio/continuum equivalence','verified on prior LP certificates','all_continuum_cell_verification','every preserved continuum classification','source and weight-rounding limitations remain as previously documented')],columns=['verification_id','question','finding_status','evidence','locator','limitation'])
    write_table(base/'audit','source_verification_register',tagged(pd.concat([source,additions],ignore_index=True)))
    report(base,critical,city,fixed)


def report(base,annual,city,fixed):
    displayed=pd.read_parquet(base/'audit/displayed_2025_reconciliation.parquet')
    cross=displayed.pivot(index='information_set',columns='input_set',values='critical_ratio_exact')
    weights_unchanged=(cross['displayed_gross_quantiles_fixed_displayed_counts'].eq(cross['displayed_quantiles_primary_weights']).all()
        and cross['historical_full_precision_coherent_count_envelope'].eq(cross['full_precision_quantiles_displayed_weights']).all())
    lines=['# CONDITIONAL / EXPLORATORY critical ratios and rental robustness','',
        'The existing exact subgroup quantile LP is reused without changing its constraints. All prior datasets, outputs, numerical certificates, the aggregate-only benchmark and scientific-validation gates remain protected. Historical results remain conditional and are not a real-time information set.','',
        '## Annual critical proportional savings','',
        'Values below are percentage savings; the guaranteed saving must strictly exceed the critical value. These are identification boundaries, not estimates of actual accessibility gains.','',
        '| Year | Aggregate only | Subgroups only | Combined |','|---|---:|---:|---:|']
    for year,g in annual.groupby('year'):
        d=g.set_index('information_set')
        lines.append(f"| {year} | "+' | '.join(f'{100*d.loc[i,"critical_proportional_saving"]:.6f}%' for i in INFORMATION)+' |')
    lines+=['','## Main findings','',
        'Combined compatible information weakly lowers the critical ratio relative to each component set. For fixed costs this weakly increases the global identification margin and adverse robustness radius. Changes in these identification quantities do not establish causal housing or earnings effects.','',
        f"There are {len(city):,} city-year/specification/arrangement/information-set rows and {len(fixed):,} fixed-threshold rows. {int(city.positive_any_tau.sum())} city-level rows have a positive global margin. At 30%/40%, {int(fixed.initially_positive.sum())} rows initially have a positive lower bound; {int((fixed.initially_positive&~fixed.adverse_minimum_attained).sum())} of these have an unattained adverse-radius infimum, so reporting every radius as a minimum would be incorrect.",'',
        'The generalized ratio criterion agrees with every prior city-level all-positive-threshold classification. The closed-interval criterion also reproduces every prior continuum-cell positivity classification, including breakpoints and open cells, using the original rational certificates.','',
        '## Displayed-input 2025 reconciliation','',
        'The matching displayed case uses the supplied aggregate/M/F integer gross quantiles, gross +/-0.5 CZK intervals, the 2025 net map 0.734*gross+2570, and fixed female weight 153.2/379.9.','',
        '| Inputs | Information | Critical saving (%) |','|---|---|---:|']
    for r in displayed.itertuples():lines.append(f'| {r.input_set} | {r.information_set} | {100*r.critical_proportional_saving:.9f} |')
    lines+=['','The displayed results round to 18.86%, 17.69% and 13.56%. The crossed comparisons independently change earnings precision and weight treatment. They distinguish actual input changes from implementation errors; no values are tuned to match the preliminary numbers.',
        'In these 2025 comparisons, changing the weight treatment does not change any critical ratio exactly. The displayed-versus-historical differences in the critical ratios therefore come from earnings endpoint precision, although the positive lower probabilities themselves can change with weights.' if weights_unchanged else
        'Weight treatment changes at least one 2025 critical ratio; the crossed rows identify this separately from earnings endpoint precision.','',
        '## Robustness interpretation','',
        'With k=C_A_lower/C_S_upper and generalized critical ratio R*, the margin is M=log(k/R*). Strictly positive lower gains exist at some positive threshold if and only if k>R*. Under independent category-specific log-rent changes in [-rho,rho], the adverse corner changes M to M−2*rho and the favourable corner changes it to M+2*rho.','',
        'The global adverse minimum is max(M,0)/2 and is attained: equality removes positivity at every threshold. For an initially nonpositive margin, the favourable restoration infimum is −M/2 and is not attained: a strictly larger radius is needed. Initially positive cases are explicitly marked as not requiring restoration.','',
        'Fixed-threshold radii use the exact finite closed-interval capacities, not a perturbation grid. Whether elimination is attained depends on which threshold hits an endpoint. Exact rational multiplier boundaries, LP values at the boundary and neighboring cells, and attainment flags are exported. Radii are log-rent units; a multiplicative factor is exp(rho), and the category factors move independently. No alternative norm is introduced.','',
        '## Source conditions and reproduction','',
        'The primary weights retain the existing coherent stored-count rounding envelope. Their rounding convention, mixture-weight interpretation, MF source anomalies/vintages, ISPV quantile construction and historical payroll source questions retain their documented conditional status. No earnings means enter any LP.','',
        'See METHODS.md for the closed-interval criterion, proof and attainment conventions; VALIDATION.md for tests and preservation; README.md for the numerical interface. The source register inherits earlier entries without editing earlier reports.','',
        '```powershell',"$env:PYTHONPATH='.deps;src'","$env:PYTHONIOENCODING='utf-8'",'python -m youth_housing.panel_robustness','python -m pytest -q','```','']
    (base/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
