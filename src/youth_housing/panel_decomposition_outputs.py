"""Annual accounting summaries and preliminary historical decomposition figures."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import pandas as pd

from .historical import write_table
from .panel_conditional import tagged
from .panel_conditional_figures import export
from .panel_subgroup import INFORMATION

COMPONENTS={'Rental inputs':'#D55E00','Earnings information':'#0072B2','Total change':'#222222'}
SHORT={'aggregate_only':'Aggregate','subgroups_only':'Subgroups','combined':'Combined'}


def outputs(root,base):
    margin=pd.read_parquet(base/'data/margin_decomposition.parquet')
    access=pd.read_parquet(base/'data/accessibility_decomposition.parquet')
    savings=pd.read_parquet(base/'data/nominal_real_savings.parquet')
    group=['comparison','initial_year','final_year','arrangement','rental_specification','information_set']
    annual_margin=margin.groupby(group,as_index=False).agg(cities=('city','size'),
        mean_margin_change=('margin_change','mean'),mean_rental_component=('rental_component','mean'),
        mean_earnings_component=('earnings_information_component','mean'))
    write_table(base/'tables','annual_margin_decomposition',tagged(annual_margin))
    annual_access=access.groupby(group+['tau','metric'],as_index=False).agg(cities=('city','size'),
        mean_change=('change','mean'),mean_rental_component=('rental_component','mean'),mean_earnings_component=('earnings_component','mean'))
    write_table(base/'tables','annual_accessibility_decomposition',tagged(annual_access))
    annual_savings=savings.groupby(['year','arrangement','rental_specification'],as_index=False).agg(cities=('city','size'),
        median_nominal_lo=('nominal_saving_lo','median'),median_nominal_hi=('nominal_saving_hi','median'),
        median_proportional_lo=('proportional_saving_lo','median'),median_proportional_hi=('proportional_saving_hi','median'),
        median_real_2025_lo=('real_2025_saving_lo','median'),median_real_2025_hi=('real_2025_saving_hi','median'),
        cpi_factor=('cpi_factor_to_2025_czk','first'))
    write_table(base/'tables','annual_savings',tagged(annual_savings))
    plt.rcParams.update({'font.size':7.5,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42,'axes.grid':True,'grid.alpha':.2})
    manifests=[]
    for metric,table,stem,title,ylabel,multiplier,cols in [
        ('margin',annual_margin,'decomposition_01_margin','S60: cumulative identification-margin decomposition','Change in margin (log units)',1,
         ['mean_rental_component','mean_earnings_component','mean_margin_change']),
        ('gain_lo',annual_access,'decomposition_02_accessibility','S60 at 30%: cumulative lower gain-bound decomposition','Change in lower gain bound (pp)',100,
         ['mean_rental_component','mean_earnings_component','mean_change'])]:
        data=table[table.comparison.eq('cumulative_2019')&table.arrangement.eq('S60')]
        if metric!='margin':data=data[data.metric.eq(metric)&data.tau.eq(.3)]
        values=data[cols].to_numpy()*multiplier
        low=min(0,float(values.min()));high=max(0,float(values.max()));pad=max(.001,(high-low)*.12)
        fig,axes=plt.subplots(2,3,figsize=(7.1,5.4),sharex=True,sharey=True)
        for ri,spec in enumerate(['constant_unit_rent','shape_fixed_anchors']):
            for ci,info in enumerate(INFORMATION):
                ax=axes[ri,ci];g=data[data.rental_specification.eq(spec)&data.information_set.eq(info)]
                for (label,color),column in zip(COMPONENTS.items(),cols):
                    ax.plot(g.final_year,g[column]*multiplier,color=color,marker='o',ms=2.5,lw=1.1)
                ax.axhline(0,color='#777777',lw=.6)
                ax.set_title(SHORT[info]+'\n'+('constant rent' if ri==0 else 'shape restrictions'),fontsize=7.5)
                ax.set_ylim(low-pad,high+pad);ax.set_xticks([2019,2021,2023,2025])
                if ci==0:ax.set_ylabel(ylabel)
                if ri==1:ax.set_xlabel('Final year')
        fig.suptitle(title,y=.94,fontsize=9)
        legend=[Line2D([],[],color=color,marker='o',ms=3,label=label) for label,color in COMPONENTS.items()]
        fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.065),ncol=3,frameon=False)
        fig.subplots_adjust(left=.11,right=.98,top=.83,bottom=.2,hspace=.55,wspace=.18)
        caption=('Unweighted arithmetic means across the same 13 capitals, relative to 2019. The rental component is the change in log guaranteed relative cost; the earnings-information component is minus the change in log critical ratio. Their sum reconciles the margin change. Rental inputs include year-specific reference-area anchors under shape restrictions; the component is not a pure price or causal effect.' if metric=='margin' else
            'Unweighted arithmetic means across 13 capitals of the exact two-factor endpoint Shapley components for the signed gain lower bound. Four direct LP evaluations per comparison exchange entire rental inputs and entire annual earnings information, including payroll and subgroup weights. Means of the two components sum to the mean bound change. Every annual point is calculated directly; connecting lines do not interpolate counterfactual bounds. Other endpoints, widths, S75 and 40% are in the data. Components are descriptive changes in bound functionals, not causal effects or bounds on an individual causal contribution.')
        manifests.append(export(base,fig,stem,tagged(data),caption))
        manifests[-1].update(y_limits=[low-pad,high+pad],plotted_y_range=[low,high])
    values=annual_savings[['median_nominal_lo','median_nominal_hi','median_real_2025_lo','median_real_2025_hi']].to_numpy()
    low=min(0,float(values.min()));high=max(0,float(values.max()));pad=max(1,(high-low)*.06)
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),sharex=True,sharey=True)
    series=[('median_nominal_lo','#555555','-','v','Nominal lower'),('median_nominal_hi','#555555','--','^','Nominal upper'),
            ('median_real_2025_lo','#6A3D9A','-','o','2025 CZK lower'),('median_real_2025_hi','#6A3D9A','--','s','2025 CZK upper')]
    for ri,spec in enumerate(['constant_unit_rent','shape_fixed_anchors']):
        for ci,arr in enumerate(['S60','S75']):
            ax=axes[ri,ci];g=annual_savings[annual_savings.rental_specification.eq(spec)&annual_savings.arrangement.eq(arr)]
            for col,color,style,marker,label in series:ax.plot(g.year,g[col],color=color,ls=style,marker=marker,ms=3)
            ax.fill_between(g.year,g.median_real_2025_lo,g.median_real_2025_hi,color='#6A3D9A',alpha=.1)
            ax.axhline(0,color='#777777',lw=.6);ax.set_ylim(low-pad,high+pad)
            ax.set_title(arr+' — '+('constant rent' if ri==0 else 'shape restrictions'))
            ax.set_xticks([2019,2021,2023,2025]);ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            if ci==0:ax.set_ylabel('Monthly savings per person (CZK)')
            if ri==1:ax.set_xlabel('Reference year')
    fig.suptitle('Cross-capital median nominal and constant-2025 savings',y=.94,fontsize=9)
    fig.legend(handles=[Line2D([],[],color=color,ls=style,marker=marker,ms=3,label=label) for col,color,style,marker,label in series],
        loc='lower center',bbox_to_anchor=(.5,.045),ncol=2,frameon=False)
    fig.subplots_adjust(left=.12,right=.98,top=.87,bottom=.23,hspace=.38,wspace=.2)
    manifests.append(export(base,fig,'decomposition_03_savings',tagged(annual_savings),
        'Unweighted medians of city nominal monetary saving endpoints and their descriptive conversion to constant 2025 CZK using the published Czech national all-households annual-average CPI (2025=100). Shape shading joins medians of city endpoint bounds; it is not a confidence interval or national probability bound. Constant-rent endpoints coincide. CPI values are published to one decimal index point; no rounded inflation-rate chaining is used. This calendar-year purchasing-power convention is separate from the Q3 rental reference inputs. All accessibility and margin calculations remain entirely nominal.'))
    manifests[-1].update(y_limits=[low-pad,high+pad],plotted_y_range=[low,high])
    (base/'audit/figure_manifest.json').write_text(json.dumps(manifests,indent=2)+'\n',encoding='utf-8')
    source=pd.read_parquet(root/'panel_work/robustness/audit/source_verification_register.parquet')
    extra=pd.DataFrame([
        ('HD1','Historical factor exchange','author-authorized descriptive decomposition','counterfactual_evaluations','entire annual rental inputs versus entire annual earnings information','mathematical exchange does not identify a causal effect or certify comparability'),
        ('HD2','Czech CPI series','official table and extraction verified','sources/cpi_manifest.json; cpi_deflators','national annual-average all-households CPI, 2025=100','published one-decimal indices; annual purchasing-power description only; never used in LPs'),
        ('HD3','Low 2019 combined critical ratio','mathematical certificate verified','diagnostics/combined_2019_certificate.json','aggregate p75 lower to female p90 upper, with male p75 upper below it','narrow interval with smaller positive guaranteed mass; economic mechanism not identified')],
        columns=['verification_id','question','finding_status','evidence','locator','limitation'])
    write_table(base/'audit','source_verification_register',tagged(pd.concat([source,extra],ignore_index=True)))
    report(base,annual_margin,annual_access,annual_savings)


def report(base,margin,access,savings):
    pairs=pd.read_parquet(base/'diagnostics/critical_minimizing_pairs.parquet')
    cert=json.loads((base/'diagnostics/combined_2019_certificate.json').read_text())
    from .subgroup_lp import rational as F
    u,v=F(cert['left_net_exact']),F(cert['right_net_exact'])
    p=F(cert['certificate_mass_exact'])
    s=savings[savings.arrangement.eq('S60')&savings.rental_specification.eq('constant_unit_rent')].set_index('year')
    m=margin[margin.comparison.eq('cumulative_2019')&margin.final_year.eq(2025)&margin.arrangement.eq('S60')&
        margin.rental_specification.eq('constant_unit_rent')&margin.information_set.eq('combined')].iloc[0]
    a=access[access.comparison.eq('cumulative_2019')&access.final_year.eq(2025)&access.arrangement.eq('S60')&
        access.rental_specification.eq('constant_unit_rent')&access.information_set.eq('combined')&access.tau.eq(.3)].set_index('metric')
    lines=['# CONDITIONAL / EXPLORATORY historical decomposition','',
        'All earlier inputs, analytical results, provisional specifications, numerical certificates and source-validation gates remain unchanged. The new layer performs descriptive accounting of changes in maintained identification bounds. Retrospectively retrieved rents are not a real-time information set, and no component is a causal effect.','',
        '## Scientific interpretation','',
        'The margin decomposition separates relative guaranteed rental-cost changes from changes in the critical earnings-information ratio. An improvement in absolute earnings levels can improve pointwise accessibility without improving the critical ratio: these are different features of the information set. All year-specific payroll transformations and subgroup weights are assigned to the earnings-information component.','',
        'The accessibility decomposition evaluates all four rental/earnings combinations directly with the existing exact LP. The rental factor includes the annual reference-area anchors already used in shape bounds. The endpoint Shapley rule splits interactions equally between the two factors. It decomposes bound endpoints and widths, not observed individual outcomes. A zero component can reflect coarse unchanged bounds even if some source inputs changed.','',
        'Cross-capital decomposition summaries use unweighted arithmetic means so the components retain additive reconciliation. They are descriptive summaries, not national identification intervals. Cumulative two-period Shapley components need not equal sums of consecutive components; totals telescope, but interaction allocation depends on the comparison endpoints. Margin log components do telescope.','',
        f"For constant-rent S60 with combined information, the mean margin changes by {m.mean_margin_change:+.6f} log units from 2019 to 2025: rental inputs contribute {m.mean_rental_component:+.6f} and earnings information {m.mean_earnings_component:+.6f}. The unusually low 2019 critical ratio makes the cumulative earnings-information margin component negative; this is not a statement that earnings levels fell.",'',
        f"At 30%, the corresponding mean shared-accessibility lower bound changes by {100*a.loc['shared_access_lo','mean_change']:+.6f} pp. Rental inputs contribute {100*a.loc['shared_access_lo','mean_rental_component']:+.6f} pp and earnings information {100*a.loc['shared_access_lo','mean_earnings_component']:+.6f} pp. The mean signed-gain lower bound changes by {100*a.loc['gain_lo','mean_change']:+.6f} pp, with contributions {100*a.loc['gain_lo','mean_rental_component']:+.6f} and {100*a.loc['gain_lo','mean_earnings_component']:+.6f} pp. A change that improves marginal accessibility need not improve the identified sharing gain, because the latter depends on both required-earnings thresholds.",'',
        '## Critical endpoint diagnostics','',
        '| Year | Information | Minimizing restriction pair | Critical saving (%) | Certified mass (%) |',
        '|---|---|---|---:|---:|']
    for r in pairs.sort_values(['year','information_set','pair_id']).itertuples():
        lines.append(f'| {r.year} | {r.information_set} | {r.origin_signature} | {100*r.critical_proportional_saving:.6f} | {100*r.minimum_probability:.6f} |')
    lines+=['','### Why the 2019 combined boundary is low','',
        f'The minimizing closed interval is [{float(u):,.6f}, {float(v):,.6f}] net CZK. Its left endpoint is the aggregate p75 lower bound; its right endpoint is the female p90 upper bound. The male p75 upper endpoint lies below the right endpoint. Consequently, F(v) is at least 0.75*(1−wF)+0.90*wF, while F(u−) is at most 0.75. The interval therefore has at least 0.15*wF probability. Minimizing over the maintained coherent weight range gives exactly {100*float(p):.9f}%, matching the sharp LP certificate.',
        'That relatively narrow cross-group interval is sufficient to produce the 10.770097% critical saving. The criterion requires any strictly positive guaranteed mass; it does not require the mass to be large. The 2019 certified mass is smaller than the masses at the later combined minimizing pairs. Endpoint-origin transitions show when the minimizing restriction pair changes. These are mathematical statements about the supplied endpoints and constraints. They do not establish an economic mechanism, and cannot distinguish economic distribution changes from source/population/weighting comparability questions.','',
        '## Nominal and constant-price savings','',
        f"The constant-rent S60 cross-capital median nominal monthly saving is CZK {s.loc[2019,'median_nominal_lo']:,.2f} in 2019 and CZK {s.loc[2025,'median_nominal_lo']:,.2f} in 2025. Using the official annual-average CPI, the 2019 amount is CZK {s.loc[2019,'median_real_2025_lo']:,.2f} at 2025 prices, compared with CZK {s.loc[2025,'median_real_2025_lo']:,.2f} in 2025. Thus the nominal increase does not imply an increase in the general purchasing power of the saving.",'',
        'The [Czech Statistical Office CPI table](https://csu.gov.cz/statistika/inflation_rate) supplies national all-households annual-average base indices directly, with 2025=100. Conversion is nominal saving*100/CPI_year; published precision is one decimal index point. This annual purchasing-power description is distinct from the Q3 rental reference convention and is not a city-specific or rent-only deflator. No CPI-adjusted input enters any accessibility or margin calculation. Proportional monetary savings remain the existing nominal within-year cost ratios.','',
        '## Scope and outputs','',
        'Both S60/S75, constant-rent/shape specifications, all three earnings information sets and 30%/40% thresholds are retained. Consecutive comparisons cover 2019→2020 through 2024→2025; cumulative comparisons include the zero 2019 baseline and 2019→2020 through 2019→2025.','',
        '- data/counterfactual_evaluations: direct rental-year/earnings-year LP evaluations and exact rational endpoint values.',
        '- data/margin_decomposition and accessibility_decomposition: city-level components, all four corner values, exact Shapley fractions and reconciliation records.',
        '- diagnostics/: all critical minimizing pairs, endpoint origins, structural/numerical transitions and the 2019 elementary probability certificate.',
        '- data/nominal_real_savings and cpi_deflators: annual monetary/proportional savings and separately documented CPI conversion.',
        '- tables/: annual summaries; figures/ and plot_data/: three preliminary figures, captions and underlying series.',
        '- audit/: compatibility, observed-year reconciliation, inherited source register, solver diagnostics and validation.','',
        'The same MF source anomalies/vintage questions, ISPV quantile/population/weight assumptions and payroll documentation limits remain unresolved. Mathematical reconciliation and the new CPI source do not open the historical scientific-validation gate. No forecasts, earnings mean restrictions, additional robustness norm or manuscript revisions are introduced.','']
    (base/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
