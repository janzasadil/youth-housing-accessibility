import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from frontier import *
from reproduce import load_models,anchors,cost_bounds
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,MaxNLocator
plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def save(fig,name):
    fig.savefig(BASE/f'figures/{name}.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(BASE/f'figures/{name}.png',dpi=300);plt.close(fig)

def main():
    steps=pd.read_parquet(BASE/'data/direct_frontier_steps.parquet')
    steps=steps[(steps.model=='manuscript_v3')&steps.tau.eq(.3)]
    fig,axes=plt.subplots(1,3,figsize=(6.9,2.8),sharey=True)
    focus=['Praha','Brno','Ostrava']
    for ax,city in zip(axes,focus):
        z=steps[steps.city.eq(city)]
        for scope,color,ls in [('fixed_reference','#0072B2','-'),('linked_baseline_interval','#D55E00','--')]:
            zz=z[z.scope.eq(scope)]
            points={Q(r.saving_left_exact):(r.lower,r.upper) for r in zz[zz.cell.eq('point')].itertuples()}
            for r in zz[zz.cell.eq('open')].itertuples():
                for col,bound in [('lower',0),('upper',1)]:
                    val=getattr(r,col)*100;left,right=Q(r.saving_left_exact),Q(r.saving_right_exact)
                    ax.plot([float(left),float(right)],[val]*2,color=color,ls=ls,lw=1 if bound==0 else .7,alpha=1 if bound==0 else .6)
                    for x in [left,right]:
                        if points[x][bound]*100!=val:ax.plot(float(x),val,'o',mfc='white',mec=color,ms=2)
            for x,v in points.items():
                ax.plot([float(x)]*2,[v[0]*100,v[1]*100],'o',color=color,ms=1.6)
        ax.set_title(city);ax.set_xlabel('Monthly saving (CZK)');ax.xaxis.set_major_locator(MaxNLocator(3));ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:,.0f}'));ax.set_ylim(-2,102)
    axes[0].set_ylabel('Accessibility gain bounds (pp)')
    fig.legend([Line2D([0],[0],color='#0072B2'),Line2D([0],[0],color='#D55E00',ls='--')],['Fixed baseline reference','Linked baseline interval'],loc='lower center',ncol=2)
    fig.suptitle('Rent-saving frontier: conditional weak-quantile identification, τ = 30%',y=.98,fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.95));save(fig,'F1_accessibility_savings')
    k=load_models()['manuscript_v3'];cs={r['city']:r for r in anchors()};tau=Q(3,10)
    plotrows=[];fig,axes=plt.subplots(1,3,figsize=(6.9,2.9),sharey=True)
    for ax,city in zip(axes,focus):
        c=cs[city];left,right=Q(15),Q(45);ref=c['a3']/2
        for spec,color in [('constant_unit_rent','#0072B2'),('shape_fixed_anchors','#D55E00')]:
            A,_=cost_bounds(c,30,spec)
            knots=sorted({left,right,*[tau*e/c['r3'] for e in k.e if left<tau*e/c['r3']<right],*[ref]})
            for i,x in enumerate(knots):
                _,S=cost_bounds(c,x,spec);y=k.gain(S[1]/tau,A[0]/tau)[0]
                ax.plot(float(x),float(100*y),'o',color=color,ms=2)
                plotrows.append(dict(city=city,specification=spec,cell='point',left_exact=str(x),right_exact=str(x),gain_lower_exact=str(y)))
                if i+1<len(knots):
                    end=knots[i+1];mid=(x+end)/2;_,S=cost_bounds(c,mid,spec);v=k.gain(S[1]/tau,A[0]/tau)[0]
                    ax.plot([float(x),float(end)],[float(100*v)]*2,color=color,ls='-' if spec.startswith('constant') else '--',lw=1)
                    plotrows.append(dict(city=city,specification=spec,cell='open',left_exact=str(x),right_exact=str(end),gain_lower_exact=str(v)))
            for x,marker in [(Q(30),'s'),(Q(75,2),'D')]:
                _,S=cost_bounds(c,x,spec);y=k.gain(S[1]/tau,A[0]/tau)[0]
                ax.scatter(float(x),float(100*y),s=20,marker=marker,edgecolor=color,facecolor=color if spec.startswith('constant') else 'white',zorder=4)
        ax.scatter(30,0,s=16,color='#555555',marker='x',zorder=5);ax.axhline(0,color='gray',lw=.5)
        ax.set_title(city);ax.set_xlabel('Hypothetical area/person (m²)');ax.set_xlim(14,46)
    axes[0].set_ylabel('Signed gain lower bound (pp)')
    fig.suptitle('Area–accessibility trade-off: accounting counterfactual, τ = 30%',y=.98,fontsize=9)
    fig.legend([Line2D([0],[0],color='#0072B2'),Line2D([0],[0],color='#D55E00',ls='--'),Line2D([0],[0],marker='s',color='gray',ls=''),Line2D([0],[0],marker='D',color='gray',ls='')],['Constant unit rent','Full shape class','S60','S75'],loc='lower center',ncol=4)
    fig.tight_layout(rect=(0,.13,1,.95));save(fig,'F2_joint_area_accessibility');write('data/F2_plot_breakpoints.csv',plotrows)
    t=pd.read_csv(BASE/'tables/inverse_target_savings.csv');t=t[(t.model=='manuscript_v3')&t.target_pp.eq(10)]
    cityorder=[r['city'] for r in anchors()]
    fig,axes=plt.subplots(1,2,figsize=(6.9,4.5),sharey=True)
    for ax,tau in zip(axes,[.3,.4]):
        for off,scope,color in [(-.12,'fixed_reference','#0072B2'),(.12,'linked_baseline_interval','#D55E00')]:
            zz=t[t.scope.eq(scope)&t.tau.eq(tau)].set_index('city')
            for i,city in enumerate(cityorder):
                r=zz.loc[city]
                if r.guaranteed_attainable:
                    zero_only=scope=='fixed_reference' and Q(r.guaranteed_saving_exact)==30*cs[city]['r1']
                    ax.scatter(r.guaranteed_saving_infimum_czk,i+off,edgecolor=color,facecolor='white' if zero_only else color,s=15)
                else:ax.text(10400 if scope=='fixed_reference' else 11450,i,'NA',color=color,fontsize=7,va='center',ha='center')
        ax.set_title(f'Expenditure threshold {tau:.0%}');ax.set_xlim(-200,11900);ax.set_xlabel('Required monthly saving (CZK)');ax.xaxis.set_major_locator(MaxNLocator(3));ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:,.0f}'))
    axes[0].set_yticks(range(13),cityorder);axes[0].invert_yaxis()
    fig.suptitle('Minimum savings for a guaranteed 10pp gain; NA = unattainable',fontsize=9,y=.98)
    fig.legend([Line2D([0],[0],color=c,marker='o',ls='') for c in ['#0072B2','#D55E00']]+[Line2D([0],[0],color='#0072B2',marker='o',mfc='white',ls='')],['Fixed baseline reference','Linked baseline interval','Requires zero rent'],loc='lower center',ncol=3)
    fig.tight_layout(rect=(0,.08,1,.96));save(fig,'F3_required_savings_cities')

if __name__=='__main__':main()
