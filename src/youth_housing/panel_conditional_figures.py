"""Preliminary figures explicitly labelled conditional and exploratory."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

from .historical import write_table

COLORS={'A':'#555555','S60':'#0072B2','S75':'#D55E00'}
FOCUS={'Praha':'#6A3D9A','Brno':'#1B7F79','Ostrava':'#A66C00'}


def export(base,fig,stem,records,caption):
    folder=base/'figures';folder.mkdir(parents=True,exist_ok=True)
    fig.text(.5,.985,'CONDITIONAL / EXPLORATORY',ha='center',va='top',fontsize=9,fontweight='bold')
    fig.text(.5,.018,'Retrospective retrieval; source comparability unresolved. Not a real-time information set.',
             ha='center',va='bottom',fontsize=6.5)
    fig.canvas.draw()
    for text in fig.findobj(plt.Text):
        if not text.get_visible() or not text.get_text():continue
        box=text.get_window_extent(fig.canvas.get_renderer())
        # Matplotlib may create hidden locator ticks outside the visible data interval.
        if text.axes and text in text.axes.get_xticklabels():
            if not text.axes.get_xlim()[0]<=text.get_position()[0]<=text.axes.get_xlim()[1]:continue
        if box.width and box.height:
            assert box.x0>=-1 and box.y0>=-1 and box.x1<=fig.bbox.width+1 and box.y1<=fig.bbox.height+1,(stem,text.get_text())
    for ext in ['pdf','png']:
        fig.savefig(folder/f'{stem}.{ext}',dpi=300,metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
    with Image.open(folder/f'{stem}.png') as im:
        audit=base/'audit/figure_review';audit.mkdir(parents=True,exist_ok=True)
        im.convert('L').save(audit/f'{stem}_grayscale.png')
    write_table(base/'plot_data',stem,records)
    (folder/f'{stem}_caption.md').write_text('# CONDITIONAL / EXPLORATORY\n\n'+caption+'\n',encoding='utf-8')
    size=fig.get_size_inches()*25.4
    plt.close(fig)
    return dict(stem=stem,width_mm=float(size[0]),height_mm=float(size[1]),dpi=300,status='conditional_exploratory')


def figures(root,base,costs,points,annual):
    manifests=[]
    with plt.rc_context(fname=root/'config/publication.mplstyle'):
        fig,axes=plt.subplots(1,2,figsize=(7.1,3.8),sharex=True)
        fig.subplots_adjust(left=.105,right=.98,top=.82,bottom=.29,wspace=.28)
        for ax,sid in zip(axes,['S60','S75']):
            for info,ls in [('constant_unit_rent','-'),('shape_fixed_anchors','--')]:
                g=annual[(annual.arrangement==sid)&(annual.rental_specification==info)].sort_values('year')
                if info.startswith('shape'):
                    ax.fill_between(g.year,g.median_saving_lo,g.median_saving_hi,color=COLORS[sid],alpha=.14)
                    ax.plot(g.year,g.median_saving_lo,ls,color=COLORS[sid],marker='v',ms=3)
                    ax.plot(g.year,g.median_saving_hi,ls,color=COLORS[sid],marker='^',ms=3)
                else:ax.plot(g.year,g.median_saving_lo,color=COLORS[sid],marker='o',ms=3)
            ax.axhline(0,color='.25',lw=.8)
            ax.set(title=sid,xlabel='Reference year',xticks=[2019,2021,2023,2025])
        axes[0].set_ylabel('Monthly savings per person (CZK)')
        fig.legend(handles=[Line2D([],[],color='.25',marker='o',label='Constant-price saving'),
                            Line2D([],[],color='.25',ls='--',marker='v',label='Shape lower/upper endpoints')],
                   loc='lower center',bbox_to_anchor=(.5,.075),ncol=1)
        manifests.append(export(base,fig,'conditional_01_savings',annual[annual.arrangement.isin(['S60','S75'])],
            'Across the 13 balanced-sample capitals, annual medians of nominal monthly savings relative to A. Solid circles use constant unit rents; dashed endpoints and shading are the medians of the sharp shape-restricted monetary lower and upper endpoints. The shading summarizes city-level bounds; it is not a confidence interval or a bound on a national aggregate. Positive values mean savings. All inputs and assumptions remain conditional.'))

        fig,axes=plt.subplots(3,3,figsize=(7.1,6.6),sharex=True,sharey=True)
        fig.subplots_adjust(left=.09,right=.98,top=.89,bottom=.19,hspace=.22,wspace=.12)
        records=points[points.tau.eq(.4)&points.city.isin(FOCUS)].copy()
        for row,sid in enumerate(['A','S60','S75']):
            for col,city in enumerate(FOCUS):
                ax=axes[row,col]
                for info,offset,marker,ls in [('constant_unit_rent',-.13,'o','-'),('shape_fixed_anchors',.13,'s','--')]:
                    g=records[(records.arrangement==sid)&(records.city==city)&(records.rental_specification==info)]
                    for v in g.itertuples():
                        ax.plot([v.year+offset]*2,[100*v.access_lo,100*v.access_hi],color=COLORS[sid],ls=ls,lw=1.1,
                                marker=marker,ms=2.2,markerfacecolor='white' if info.startswith('shape') else COLORS[sid])
                ax.set(ylim=(-3,103),xlim=(2018.5,2025.5),xticks=[2019,2021,2023,2025],yticks=[0,25,50,75,100])
                if row==0:ax.set_title(city)
                if col==0:ax.set_ylabel(sid+' accessibility (%)')
                if row==2:ax.set_xlabel('Reference year')
                ax.tick_params(labelsize=7)
        fig.legend(handles=[Line2D([],[],color='.3',marker='o',ls='-',label='Constant unit rent'),
                            Line2D([],[],color='.3',marker='s',markerfacecolor='white',ls='--',label='Shape-restricted rent')],
                   ncol=2,loc='lower center',bbox_to_anchor=(.53,.075),fontsize=7.5)
        fig.text(.5,.945,'Financial accessibility bounds at the 40% expenditure threshold',ha='center',fontsize=9)
        manifests.append(export(base,fig,'conditional_02_accessibility',records,
            'Pointwise financial accessibility bounds at the 40% threshold for A, S60 and S75 in three illustrative capitals. Circles/solid intervals denote constant unit rents; open squares/dashed intervals denote shape-restricted rents. Endpoints, not midpoints, are marked. The complete results include all 13 capitals, both primary thresholds and the 20–60% sensitivity grid. These are identification bounds under maintained quantile and payroll assumptions, not confidence intervals.'))

        fig,axes=plt.subplots(2,2,figsize=(7.1,5.1),sharex=True,sharey=True)
        fig.subplots_adjust(left=.12,right=.98,top=.87,bottom=.22,hspace=.27,wspace=.15)
        records=costs[costs.arrangement.isin(['S60','S75'])].copy()
        for row,info in enumerate(['constant_unit_rent','shape_fixed_anchors']):
            for col,sid in enumerate(['S60','S75']):
                ax=axes[row,col];g=records[(records.arrangement==sid)&(records.rental_specification==info)]
                for city,v in g.groupby('city'):
                    v=v.sort_values('year');focus=city in FOCUS
                    ax.plot(v.year,v.identification_margin,color=FOCUS.get(city,'.78'),lw=1.25 if focus else .65,
                            ls={'Praha':'-','Brno':'--','Ostrava':':'}.get(city,'-'),zorder=3 if focus else 1)
                ax.axhline(0,color='.15',lw=.85)
                ax.set(title=sid+(' — constant rent' if row==0 else ' — shape restrictions'),xticks=[2019,2021,2023,2025])
                if col==0:ax.set_ylabel('Identification margin M')
                if row==1:ax.set_xlabel('Reference year')
        fig.legend(handles=[Line2D([],[],color=c,ls={'Praha':'-','Brno':'--','Ostrava':':'}[city],label=city) for city,c in FOCUS.items()]+
                   [Line2D([],[],color='.7',label='Other 10 capitals')],ncol=4,loc='lower center',bbox_to_anchor=(.54,.075),fontsize=7)
        manifests.append(export(base,fig,'conditional_03_identification_margin',records,
            'Identification margin M=log(A cost lower/shared cost upper)-log(R_Q), by arrangement and rental specification. The sign of M corresponds to the analytically evaluated existence of a positive pointwise lower gain bound at some positive threshold; it does not itself establish existence within 20–60%, which is checked separately using exact half-open intervals. Highlighted lines show Praha, Brno and Ostrava; grey lines show all other capitals. This is a descriptive conditional index, with no causal or historical counterfactual decomposition.'))
    (base/'audit/figure_manifest.json').write_text(json.dumps(manifests,indent=2)+'\n',encoding='utf-8')
