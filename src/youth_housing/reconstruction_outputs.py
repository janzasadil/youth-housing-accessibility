"""Scientific summaries and five comparison figures; no historical truth is assumed."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,Patch
from PIL import Image
import numpy as np
import pandas as pd

from .historical import write_table
from .panel_conditional import tagged

COLORS={'linear':'#0072B2','pchip':'#009E73','lognormal':'#D55E00','gb2':'#CC79A7','sharp_midpoint':'#222222'}
LABELS={'linear':'Linear','pchip':'PCHIP','lognormal':'Lognormal','gb2':'GB2','sharp_midpoint':'Midpoint'}


def export(base,fig,stem,data,caption,simulation=False):
    folder=base/'figures';folder.mkdir(exist_ok=True)
    header='CONTROLLED POPULATION EXPERIMENT' if simulation else 'CONDITIONAL / EXPLORATORY'
    footer='Population quantiles; no sampling uncertainty. Identified-set inclusion is not confidence coverage.' if simulation else 'Historical truth is unknown. Source-validation gates remain closed.'
    fig.text(.5,.985,header,ha='center',va='top',fontsize=9,fontweight='bold')
    fig.text(.5,.015,footer,ha='center',va='bottom',fontsize=6.5)
    fig.canvas.draw()
    for text in fig.findobj(plt.Text):
        if not text.get_visible() or not text.get_text():continue
        if text.axes and text in text.axes.get_xticklabels() and not text.axes.get_xlim()[0]<=text.get_position()[0]<=text.axes.get_xlim()[1]:continue
        box=text.get_window_extent(fig.canvas.get_renderer())
        if box.width and box.height:assert box.x0>=-1 and box.y0>=-1 and box.x1<=fig.bbox.width+1 and box.y1<=fig.bbox.height+1,(stem,text.get_text())
    for ext in ['pdf','png']:fig.savefig(folder/f'{stem}.{ext}',dpi=300,metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
    review=base/'audit/figure_review';review.mkdir(parents=True,exist_ok=True)
    with Image.open(folder/(stem+'.png')) as im:im.convert('L').save(review/(stem+'_grayscale.png'))
    write_table(base/'plot_data',stem,tagged(data))
    (folder/(stem+'_caption.md')).write_text(caption+'\n',encoding='utf-8');plt.close(fig)


def scores(frame,keys):
    records=[]
    for key,g in frame.groupby(keys):
        eligible=g[g.estimate.notna()]
        if 'payroll_supported' in g:eligible=eligible[eligible.payroll_supported.eq(True)]
        if not len(eligible):continue
        records.append(dict(zip(keys,key if isinstance(key,tuple) else (key,)),n=len(eligible),
            mae=eligible.absolute_error.mean(),rmse=np.sqrt(eligible.squared_error.mean()),median_absolute_error=eligible.absolute_error.median(),
            maximum_absolute_error=eligible.absolute_error.max(),mean_worst_case_absolute_error=eligible.worst_case_absolute_error.mean(),
            mean_excess_worst_case_error=eligible.excess_worst_case_error.mean(),mean_width=eligible.sharp_width.mean(),
            truth_inclusion_fraction=eligible.truth_in_sharp.mean(),outside_fraction=1-eligible.estimate_in_sharp.mean(),
            incorrect_sign_fraction=eligible.incorrect_sign.mean(),incorrect_gt5_fraction=eligible.incorrect_gt5.mean(),incorrect_gt10_fraction=eligible.incorrect_gt10.mean()))
    return pd.DataFrame(records)


def outputs(root,base,cfg):
    h=pd.read_parquet(base/'historical/estimator_comparison.parquet')
    agreement=pd.read_parquet(base/'historical/agreement_identification.parquet')
    sim=pd.read_parquet(base/'simulation/primary_results.parquet')
    extra=pd.read_parquet(base/'simulation/additional_quantiles.parquet')
    summary=scores(sim,['dgp','family','information_set','functional','method','specification'])
    write_table(base/'tables','simulation_scores',tagged(summary))
    write_table(base/'tables','additional_quantile_scores',tagged(scores(extra,['dgp','family','scheme','information_set','functional','method','specification'])))
    write_table(base/'tables','rounding_scores',tagged(scores(pd.read_parquet(base/'simulation/rounding_sensitivity.parquet'),['dgp','family','information_set','functional','method'])))
    shape=pd.read_parquet(base/'simulation/rental_uncertainty.parquet')
    write_table(base/'tables','rental_uncertainty_scores',tagged(scores(shape,['dgp','family','information_set','functional','method'])))
    eligible=h[h.primary_threshold&h.gain_payroll_supported&h.fit_available]
    rows=[]
    for key,g in eligible.groupby(['year','arrangement','rental_specification','information_set','method']):
        rows.append(dict(zip(['year','arrangement','rental_specification','information_set','method'],key),cases=len(g),
            compatible=bool(g.distribution_compatible.all()),outside_sharp_cases=int(g.gain_inside_sharp_interval.eq(False).sum()),
            mean_worst_case_lower_action=g.gain_lower_action_worst_absolute.mean(),mean_excess_worst_case_lower_action=g.gain_lower_action_excess_worst_absolute.mean()))
    write_table(base/'tables','historical_primary_summary',tagged(pd.DataFrame(rows)))
    unident=agreement[agreement.primary_threshold&agreement.compatible_methods.ge(2)&agreement.arrangement.ne('A')&agreement.agreement_without_identification_gt5]
    write_table(base/'historical','compatible_agreement_unidentified_examples',unident)
    write_table(base/'historical','compatible_positive_gain_unidentified_examples',unident[unident.sharp_lower.le(0)])
    extra_combined=pd.concat([sim[sim.information_set.eq('aggregate_only')&sim.functional.eq('gain')],extra],ignore_index=True)
    widths=extra_combined.drop_duplicates(['dgp','scheme','scenario'])[['dgp','family','scheme','scenario','sharp_width','payroll_supported']]
    baseline=widths[widths.scheme.eq('five')][['dgp','scenario','sharp_width']].rename(columns={'sharp_width':'five_width'})
    changes=widths.merge(baseline,on=['dgp','scenario'],validate='many_to_one')
    changes['width_reduction']=changes.five_width-changes.sharp_width
    changes['midpoint_worst_case_reduction']=changes.width_reduction/2
    changes['nested_addition']=changes.scheme.isin(['five','five_plus_tails','five_plus_interiors'])
    assert changes.loc[changes.nested_addition,'width_reduction'].ge(-1e-9).all()
    write_table(base/'tables','additional_information_changes',tagged(changes))
    plt.rcParams.update({'font.size':7.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.2})
    figure_historical(base,h)
    figure_agreement(base,agreement)
    figure_errors(base,summary)
    figure_worst_case(base,h,sim)
    figure_quantiles(base,changes)
    report(base,h,sim,summary,unident,changes)
    import scipy,mpmath
    manifest=dict(status='conditional_exploratory',scientifically_validated=False,strict_historical_gate_open=False,real_time_information_set=False,
        historical_rows=len(h),simulation_rows=len(sim),dgp_configurations=sim.dgp.nunique(),sampling_uncertainty=False,
        historical_truth_known=False,seed=cfg['seed'],scipy_version=scipy.__version__,mpmath_version=mpmath.__version__,
        sharp_bounds_projected=False,failed_gb2_replaced=False,earnings_means_used=False,additional_rental_norms=False)
    (base/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def figure_historical(base,h):
    data=h[h.year.eq(2025)&h.arrangement.eq('S60')&h.rental_specification.eq('constant_unit_rent')&h.tau.eq(.3)].copy()
    cities=sorted(data.city.unique());fig,axes=plt.subplots(1,3,figsize=(7.1,5.8),sharey=True,sharex=True)
    for ax,info in zip(axes,['aggregate_only','subgroups_only','combined']):
        g=data[data.information_set.eq(info)]
        for i,city in enumerate(cities):
            same=g[g.city.eq(city)];first=same.iloc[0]
            ax.plot([first.gain_sharp_lo*100,first.gain_sharp_hi*100],[i,i],color='#aaaaaa',lw=4,zorder=1)
            for j,r in enumerate(same.itertuples()):
                if not np.isfinite(r.gain_estimate_lo):continue
                method='lognormal' if 'lognormal' in r.method else 'gb2' if 'gb2' in r.method else r.method
                ax.scatter(r.gain_estimate_lo*100,i+(j-2)*.07,s=15,marker='D' if method=='sharp_midpoint' else 'o',
                    edgecolor=COLORS[method],facecolor=COLORS[method] if r.distribution_compatible else 'white',zorder=3)
        ax.set_title(info.replace('_only','').replace('_',' ').title());ax.set_xlabel('Signed gain (pp)');ax.set_xlim(-2,78);ax.set_xticks([0,25,50,75])
    axes[0].set_yticks(range(len(cities)),cities,fontsize=7);axes[0].invert_yaxis()
    legend=[Line2D([],[],marker='o' if m!='sharp_midpoint' else 'D',color=COLORS[m],ls='',label=LABELS[m]) for m in COLORS]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.09),ncol=5,frameon=False)
    fig.legend(handles=[Line2D([],[],marker='o',color='black',ls='',label='Compatible fit'),Line2D([],[],marker='o',mfc='white',color='black',ls='',label='Approximate incompatible fit')],loc='lower center',bbox_to_anchor=(.5,.045),ncol=2,frameon=False)
    fig.suptitle('2025 S60 at 30%: reconstructed points and sharp bounds',y=.94,fontsize=9)
    fig.subplots_adjust(left=.22,right=.98,top=.86,bottom=.2,wspace=.14)
    export(base,fig,'reconstruction_01_points_bounds',data,
        'Constant-unit-rent S60 at 30%, all 13 cities. Gray segments are sharp signed-gain intervals. Filled conventional markers indicate numerical compatibility with all maintained quantile intervals; open markers are approximate incompatible fits. Diamonds are functional-specific sharp midpoints, not CDF reconstructions. Missing conventional points are unsupported payroll queries or unavailable fits; no value is projected into the gray interval. Combined points are the separately labelled joint approximate fits; no arbitrary combined interpolation is created.')


def figure_agreement(base,a):
    data=a[a.arrangement.eq('S60')&a.rental_specification.eq('constant_unit_rent')&a.primary_threshold&a.compatible_methods.ge(2)&a.information_set.ne('combined')].copy()
    rows=[]
    for key,g in data.groupby(['year','information_set','tau']):
        identified=g.sharp_lower.gt(.05)
        agreed=g.agreement_without_identification_gt5
        rows.append(dict(zip(['year','information_set','tau'],key),eligible=len(g),identified=int(identified.sum()),agreed_not_identified=int(agreed.sum()),other=int((~identified&~agreed).sum())))
    counts=pd.DataFrame(rows);fig,axes=plt.subplots(2,2,figsize=(7.1,5.2),sharex=True,sharey=True)
    for ri,tau in enumerate([.3,.4]):
        for ci,info in enumerate(['aggregate_only','subgroups_only']):
            ax=axes[ri,ci];g=counts[counts.tau.eq(tau)&counts.information_set.eq(info)]
            ax.bar(g.year,g.identified,color='#009E73');ax.bar(g.year,g.agreed_not_identified,bottom=g.identified,color='#E69F00')
            ax.bar(g.year,g.other,bottom=g.identified+g.agreed_not_identified,color='#cccccc')
            ax.set_title(info.replace('_only','').title()+f' — {tau:.0%}');ax.set_ylim(0,13.7);ax.set_xticks([2019,2021,2023,2025])
            if ci==0:ax.set_ylabel('Eligible cities')
            if ri==1:ax.set_xlabel('Year')
    fig.legend(handles=[Patch(color=c,label=t) for c,t in [('#009E73','Gain >5 pp identified'),('#E69F00','Compatible agreement, unidentified'),('#cccccc','Other')]],loc='lower center',bbox_to_anchor=(.5,.05),ncol=1,frameon=False)
    fig.suptitle('Estimator agreement is distinct from identification',y=.94,fontsize=9)
    fig.subplots_adjust(left=.1,right=.98,top=.86,bottom=.26,hspace=.38)
    export(base,fig,'reconstruction_02_agreement',counts,
        'S60 constant rents. Eligible cities have at least two compatible conventional reconstructions with supported payroll queries. Orange counts cases where every compatible reconstruction supports a gain over 5 pp while the sharp lower bound does not. Green is identified gain over 5 pp; gray is the remainder. Bar height is the eligible denominator, not always 13. Combined information is omitted here because coherent compatible conventional fits may be unavailable. These are assumption-dependent historical comparisons, not observed estimation errors.')


def figure_errors(base,scores):
    data=scores[scores.information_set.eq('aggregate_only')&scores.functional.eq('gain')]
    matrix=data.groupby(['family','method']).mae.mean().unstack().reindex(columns=list(COLORS))*100
    fig,ax=plt.subplots(figsize=(7.1,4.7));im=ax.imshow(matrix.to_numpy(),aspect='auto',cmap='YlOrRd',vmin=0)
    ax.grid(False);ax.set_yticks(range(len(matrix)),[s.replace('_',' ') for s in matrix.index],fontsize=7)
    ax.set_xticks(range(len(matrix.columns)),[LABELS[m] for m in matrix.columns])
    for i,family in enumerate(matrix.index):
        for j,method in enumerate(matrix.columns):
            ax.text(j,i,f'{matrix.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if matrix.iloc[i,j]>.6*matrix.to_numpy().max() else 'black')
            if (family=='lognormal' and method=='lognormal') or (family=='gb2' and method=='gb2'):ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,color='black',lw=1.5))
    fig.colorbar(im,ax=ax,label='Mean absolute error (pp)',fraction=.045,pad=.03)
    fig.suptitle('Population simulation: gain reconstruction errors',y=.93,fontsize=9)
    fig.subplots_adjust(left=.3,right=.91,top=.85,bottom=.16)
    export(base,fig,'reconstruction_03_simulation_errors',data,
        'Aggregate-only gain MAE, averaging supported scenarios within each configuration and then the two configurations within each family. Black outlines mark native correctly specified parametric cases. All exact population quantiles, cost-grid rows, unsupported queries and failures are retained. The midpoint need not minimize realized simulation error, despite its minimax property. This is a deterministic configuration/scenario comparison, not a sampling distribution.',True)


def figure_worst_case(base,h,sim):
    historical=h[h.primary_threshold&h.arrangement.ne('A')&h.rental_specification.eq('constant_unit_rent')&h.information_set.eq('aggregate_only')&h.gain_payroll_supported]
    simulation=sim[sim.information_set.eq('aggregate_only')&sim.functional.eq('gain')&sim.payroll_supported]
    data=pd.concat([historical[['method','gain_lower_action_excess_worst_absolute']].rename(columns={'gain_lower_action_excess_worst_absolute':'excess'}).assign(experiment='Historical'),
                    simulation[['method','excess_worst_case_error']].rename(columns={'excess_worst_case_error':'excess'}).assign(experiment='Simulation')])
    rows=data.groupby(['experiment','method']).excess.mean().reset_index();fig,axes=plt.subplots(1,2,figsize=(7.1,3.8),sharey=True)
    ymax=max(.1,float(rows.excess.max()*110))
    for ax,label in zip(axes,['Historical','Simulation']):
        g=rows[rows.experiment.eq(label)].set_index('method').reindex(list(COLORS))
        ax.bar(range(len(g)),g.excess*100,color=list(COLORS.values()));ax.set_xticks(range(len(g)),[LABELS[m] for m in g.index],rotation=25,ha='right')
        ax.set_ylim(0,ymax);ax.set_title(label);ax.axhline(0,color='black',lw=.8)
    axes[0].set_ylabel('Mean excess worst-case error (pp)')
    fig.suptitle('Worst-case absolute loss relative to the sharp midpoint',y=.93,fontsize=9)
    fig.subplots_adjust(left=.11,right=.98,top=.82,bottom=.29,wspace=.2)
    export(base,fig,'reconstruction_04_minimax',data,
        'Fixed-rental aggregate-only gain estimates. Excess loss is max(|h−L|,|h−U|)−(U−L)/2. Historical rows use the two primary thresholds and sharing arrangements; simulation uses supported fixed-cost scenarios. Zero for the midpoint follows from scalar minimax absolute loss, not an assertion of universal empirical superiority. Shape-rental model intervals are not reduced to an undocumented cost midpoint; their endpoint-action losses are retained separately.')


def figure_quantiles(base,changes):
    data=changes[changes.payroll_supported]
    means=data.groupby(['dgp','family','scheme']).width_reduction.mean().reset_index().groupby(['family','scheme']).width_reduction.mean().unstack()
    columns=['five_plus_tails','five_plus_interiors','deciles'];matrix=means[columns]*100
    vmax=max(.1,float(np.abs(matrix.to_numpy()).max()));fig,ax=plt.subplots(figsize=(7.1,4.7))
    im=ax.imshow(matrix,aspect='auto',cmap='RdBu',vmin=-vmax,vmax=vmax);ax.grid(False)
    ax.set_yticks(range(len(matrix)),[s.replace('_',' ') for s in matrix.index],fontsize=7)
    ax.set_xticks(range(3),['+5th/95th','+20/40/60/80th','Deciles*'])
    for i in range(len(matrix)):
        for j in range(3):ax.text(j,i,f'{matrix.iloc[i,j]:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(matrix.iloc[i,j])>.55*vmax else 'black')
    fig.colorbar(im,ax=ax,label='Mean width reduction (pp)',fraction=.045,pad=.03)
    fig.suptitle('Additional published quantiles: identification width changes',y=.93,fontsize=9)
    fig.subplots_adjust(left=.3,right=.91,top=.85,bottom=.16)
    export(base,fig,'reconstruction_05_additional_quantiles',data,
        'Reduction relative to the five-quantile sharp gain width using identical DGPs/scenarios. The two additions are nested and cannot widen the set. *A regular decile grid omits the 25th/75th percentiles and is nonnested; its reduction can be negative. Width/2 is the midpoint worst-case absolute error, so its reduction is exactly half the displayed width change. Reconstruction-error changes are reported separately. No claim is made that ISPV currently publishes these extra quantiles.',True)


def report(base,h,sim,summary,examples,changes):
    fits=pd.read_parquet(base/'diagnostics/fit_diagnostics.parquet')
    observed=h[h.method.ne('sharp_midpoint')&h.fit_available&h.gain_payroll_supported&h.primary_threshold&h.arrangement.ne('A')]
    supported=sim[sim.payroll_supported&sim.estimate.notna()]
    ln=summary[(summary.family=='lognormal')&(summary.method=='lognormal')&(summary.functional=='gain')&(summary.information_set=='aggregate_only')]
    mid=summary[(summary.family=='lognormal')&(summary.method=='sharp_midpoint')&(summary.functional=='gain')&(summary.information_set=='aggregate_only')]
    text=['# Conditional reconstruction and controlled population simulation','',
        'This layer separates sharp identification from reconstruction assumptions and from estimation error when truth is known. Every prior research artifact and scientific gate is preserved. Historical results remain conditional/exploratory; no historical true distribution is observed.','',
        '## Historical results','',
        f'The historical benchmark contains {len(h):,} estimator/case rows over all 91 city-years, A/S60/S75, both rental specifications and 20–60% thresholds. At the primary thresholds there are {len(observed):,} available sharing-model queries; {int(observed.gain_inside_sharp_interval.eq(False).sum()):,} return a model-dependent interval not fully inside the sharp interval. Approximate incompatibility is not silently projected away.',
        f'There are {len(examples):,} primary-threshold sharing cases with at least two compatible conventional methods uniformly supporting a gain above 5 pp while the sharp lower bound does not identify that conclusion. They are listed in historical/compatible_agreement_unidentified_examples. These are assumption-dependent historical conclusions, not measured estimation errors.',
        f'In {int(examples.sharp_lower.le(0).sum()):,} of these cases the sharp lower bound is zero or negative, so even strict positivity is not identified; that subset is exported separately. The 10-pp flags are retained for every case.',
        'Independent linear/PCHIP models interpolate the same gross quantile centers exactly. Independent lognormal/GB2 fits minimize equal-weight squared log-quantile discrepancies and can be approximate despite optimizer convergence. Combined interpolation is not invented. Joint approximate parametric fits are separate from constrained compatibility attempts.','',
        f"Combined constrained outcomes: {fits[fits.scope.eq('combined')&fits.method.str.endswith('_constrained')].groupby(['method','fit_status']).size().to_dict()}. Lognormal incompatibility is proved by disjoint exact rational intervals for Q(p)*Q(1−p)=Q(0.5)^2; 80-digit slope diagnostics are additional checks. A failed GB2 constrained optimizer remains numerical failure, not proof that the parametric family is infeasible.",'',
        'Unsupported payroll queries remain in the data with missing reconstructed functionals and explicit support flags. Proper gross CDF tails are not an undocumented extension of the annual payroll map. Sharp net-quantile bounds and their midpoints can remain available when a reconstruction query is outside the audited payroll segment. Tail-assumption sensitivities are separate and use 30%/40%; the primary comparison retains the full 41-point 20–60% range.','',
        '## Controlled experiment','',
        'Twelve prespecified configurations span lognormal, gamma, GB2, heterogeneous subgroup lognormal mixtures, heavy upper tails and concentrated earnings. Exact population quantiles, not samples, feed all methods. The common deterministic cost/saving grid is supplemented by quantile-gap, equality, reverse-order and tail cases. Unsupported scenarios are retained but not scored. There is no sampling uncertainty and inclusion is not confidence-interval coverage.',
        f'The primary simulation has {len(sim):,} result rows, of which {len(supported):,} are scored. Known truth is included in every supported sharp interval. In the native lognormal cases the lognormal mean gain MAE is {ln.mae.mean()*100:.9f} pp, versus {mid.mae.mean()*100:.6f} pp for the sharp midpoint. Thus minimax optimality does not imply the midpoint is most accurate under a correctly specified DGP.',
        'GB2 multi-start outcomes, boundary flags, Jacobian conditioning, near-optimal parameter spread and quantile errors are retained. Native GB2, misspecified and other reconstruction cases are all reported; no failed GB2 is replaced by another family.','',
        '## Worst-case error and observational equivalence','',
        'For a scalar sharp interval [L,U], the midpoint has worst-case absolute error (U−L)/2 and squared error (U−L)^2/4. Each conventional scalar action h has worst-case absolute error max(|h−L|,|h−U|). Excess loss is retained even when h is outside the sharp set. The midpoint is specific to the functional and loss; the collection of midpoints need not arise from one earnings CDF.',
        'For shape-rental uncertainty, each reconstructed CDF produces minimum/maximum functionals at the attainable rental endpoints. Both are reported. There is no assumed point at the midpoint of the rental-cost range. Losses of the two endpoint actions are labelled separately; primary point-estimation accuracy uses fixed rental inputs.',
        'The observational-equivalence experiment recovers two rational extremal mass distributions satisfying identical weak published quantile restrictions. They generate different true gains, while each reconstruction receives identical inputs and returns identical predictions. These discrete worst-case identification examples are separate from calibrated continuous DGP families; their left-inverse quantiles need not uniquely equal the supplied weak-quantile centers. Their support is chosen within the audited 2025 payroll range.','',
        '## Additional quantiles and remaining conditions','',
        'Five-plus-tail and five-plus-interior schemes are genuinely nested and never widen the sharp interval. A regular decile grid is nonnested relative to the five points because it omits quartiles; signed width changes are retained. Additional information need not monotonically improve a misspecified reconstruction estimator. Quantile rounding is a separate sensitivity, not sampling uncertainty.',
        'Historical source vintage, MF anomalies, official ISPV quantile algorithms/population weighting and standardized payroll limitations remain unresolved as before. Numerical tolerances apply to continuous CDF compatibility/inversion and truth-oracle comparisons; sharp LP endpoints retain rational certification. No causal inference, forecast, earnings mean constraint, alternative rental norm or manuscript edit is introduced.','',
        'See METHODS.md and DECISIONS.md for definitions, tolerances and limitations; VALIDATION.md for tests and preservation; README.md for reproducibility and output paths. All five preliminary figures have separately exported data.','']
    (base/'RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
