"""Publication-size figures from the completed analytical tables."""
import json
import shutil
import textwrap
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
from PIL import Image
from .accessibility import access_interp
from .analysis import evaluate

MM=1/25.4
COLORS={"A":"#555555","S60":"#0072B2","S75":"#D55E00","C":"#009E73"}
MARKERS={"A":"o","S60":"s","S75":"^","C":"D"}
CITY_COLORS=["#6A3D9A","#1B7F79","#A66C00"]
CITY_STYLES=["-","--","-."]
SOURCE=("Sources: MF November 2025 v02 rental workbook (September reference; pooled listings), ISPV full-year 2025. "
        "City reference prices are unweighted per-category medians on common cadastral support. "
        "Primary earnings: national wage-sector employees aged 20-29, standard-profile modelled net earnings. "
        "A: class 1, 30 m²/one payer; S60/S75: class 3, 60/75 m²/two equal payers; C: class 2, 50 m²/two payers. "
        "Unless explicitly varied, extras are zero. Area scaling holds the category unit price fixed. Identification bounds are not confidence intervals.")


def money(ax):
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x/1000:g}"))


def scenario_handles(ids):
    return [Line2D([],[],color=COLORS[s],marker=MARKERS[s],ls="-",label=s) for s in ids]


def export(root,fig,stem,title,note,manifest,supplement=False):
    base=root/"results/figures"
    prefix="supplementary" if supplement else "publication"
    for folder in [prefix,"standalone"]:(base/folder).mkdir(parents=True,exist_ok=True)
    width,height=fig.get_size_inches()*25.4
    for ext in ["pdf","png"]:
        metadata={"CreationDate":None,"ModDate":None} if ext=="pdf" else None
        fig.savefig(base/prefix/f"{stem}.{ext}",dpi=300,metadata=metadata)
    title_artist=fig.text(.01,1.035,title,fontsize=10,fontweight="bold",ha="left",va="bottom")
    notes_artist=fig.text(.01,-.035,"\n".join(textwrap.wrap(SOURCE+" "+note,115)),fontsize=7,ha="left",va="top")
    for ext in ["pdf","png"]:
        metadata={"CreationDate":None,"ModDate":None} if ext=="pdf" else None
        target=base/"standalone"/f"{stem}.{ext}"
        fig.savefig(target,dpi=300,bbox_inches="tight",pad_inches=.08,metadata=metadata)
        if not supplement:shutil.copyfile(target,base/f"{stem}.{ext}")
    title_artist.remove();notes_artist.remove()
    review=root/"audit/figure_review"
    review.mkdir(parents=True,exist_ok=True)
    with Image.open(base/prefix/f"{stem}.png") as im:im.convert("L").save(review/f"{stem}_grayscale.png")
    manifest.append(dict(stem=stem,width_mm=round(width,3),height_mm=round(height,3),dpi=300,
                         role="supplementary" if supplement else "primary",publication_path=f"results/figures/{prefix}/{stem}.pdf"))
    plt.close(fig)


def exact_curve(cost,p,q,eps,start=.2,stop=.6):
    # Existing grid remains untouched; extra rows locate analytical step boundaries.
    breaks=np.r_[cost/(q+eps),cost/(q-eps),cost/q]
    breaks=breaks[(breaks>start)&(breaks<stop)]
    tau=np.unique(np.r_[np.linspace(start,stop,401),breaks,
                        np.nextafter(breaks,-np.inf),np.nextafter(breaks,np.inf)])
    x=cost/tau
    lo,hi,point=evaluate(x,p,q,eps)
    return pd.DataFrame(dict(tau=tau,housing_cost=cost,required_net=x,access_lo=lo,access_hi=hi,access_interp=point))


def curves_figure(root,cfg,costs,p,q,eps,other,manifest):
    fig,axes=plt.subplots(1,3,figsize=(175*MM,91*MM),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.99,top=.79,bottom=.29,wspace=.10)
    records=[]
    for ax,city in zip(axes,cfg["focus_cities"]):
        d=costs[costs.geo_name==city].iloc[0]
        for sid in ["A",other]:
            cost=d[{"A":"rent_a","S60":"rent_s60","S75":"rent_s75"}[sid]]
            g=exact_curve(cost,p,q,eps)
            g["city"],g["scenario_id"]=city,sid
            records.append(g)
            x=g.tau*100
            ls="-" if sid=="A" else "--"
            ax.fill_between(x,g.access_lo*100,g.access_hi*100,step="post",color=COLORS[sid],alpha=.10)
            ax.step(x,g.access_lo*100,where="post",color=COLORS[sid],ls=ls,lw=.8)
            ax.step(x,g.access_hi*100,where="post",color=COLORS[sid],ls=ls,lw=.8)
            ax.plot(x,g.access_interp*100,color=COLORS[sid],ls=":",lw=1.1)
            for anchor in [.3,.4]:
                point=access_interp(cost/anchor,p,q)
                if np.isfinite(point):ax.plot(anchor*100,point*100,MARKERS[sid],ms=3,color=COLORS[sid])
        for anchor in [30,40]:
            ax.axvline(anchor,color=".55",ls=(0,(2,3)),lw=.55,zorder=0)
            ax.text(anchor,1.025,f"{anchor}%",transform=ax.get_xaxis_transform(),ha="center",fontsize=7.5,color=".35")
        ax.set(title=city,xlim=(20,60),ylim=(0,100),xticks=[20,30,40,50,60],yticks=[0,25,50,75,100])
        ax.set_title(city,pad=23)
        ax.tick_params(axis="both",length=2)
    axes[0].set_ylabel("Benchmark accessibility (%)")
    fig.supxlabel("Maximum rent share (%)",y=.17,fontsize=8.5)
    handles=scenario_handles(["A",other])+[Patch(facecolor=".6",alpha=.15,label="Identification bounds"),
        Line2D([],[],color=".2",ls=":",lw=1.1,label="Linear interpolation")]
    fig.legend(handles=handles,ncol=2,loc="lower center",bbox_to_anchor=(.5,-.015),columnspacing=1.6)
    stem="fig02_accessibility_curves" if other=="S60" else "supp_fig02_a_s75"
    pd.concat(records,ignore_index=True).to_csv(root/f"results/plot_data/publication/{stem}.csv",index=False,float_format="%.17g")
    export(root,fig,stem,"Rental accessibility: A versus "+other,
        "Ribbons and exact step boundaries apply the existing 1 CZK tolerance. Markers at 30%/40% and dotted interpolation are shown only within quantile support.",manifest,other=="S75")


def geographical(root,cfg,spatial,q,manifest,multiple=False):
    order=spatial[spatial.scenario_id=="A"].sort_values("required_median",ascending=False).city.tolist()
    fig,ax=plt.subplots(figsize=(175*MM,107*MM))
    fig.subplots_adjust(left=.235,right=.98,bottom=.14,top=.85)
    ids=["A","S75"] if multiple else ["A"]
    for i,city in enumerate(order):
        for j,sid in enumerate(ids):
            raw="S" if sid=="S75" else sid
            row=spatial[(spatial.city==city)&(spatial.scenario_id==raw)].iloc[0]
            y=i+(-.15 if j==0 else .15) if multiple else i
            ax.plot([row.required_q25,row.required_q75],[y,y],color=COLORS[sid],lw=2.3,solid_capstyle="butt",alpha=.65)
            ax.plot(row.required_median,y,MARKERS[sid],color=COLORS[sid],ms=4)
    ax.set(yticks=range(13),yticklabels=order,xlabel="Required net earnings at 40% (thousand CZK)")
    ax.invert_yaxis();money(ax);ax.grid(axis="y",visible=False)
    lo,hi=ax.get_xlim()
    for prob,knot in zip([10,25,50],q[:3]):
        if lo<=knot<=hi:
            ax.axvline(knot,color=".55",ls=(0,(3,3)),lw=.65,zorder=0)
            ax.text(knot,1.025,f"P{prob}",transform=ax.get_xaxis_transform(),ha="center",fontsize=8)
    if multiple:
        fig.subplots_adjust(bottom=.24)
        fig.legend(handles=scenario_handles(ids),ncol=2,loc="lower center",bbox_to_anchor=(.60,.005))
    else:ax.set_title("A: spatial median and within-city IQR",loc="left",pad=22)
    stem="supp_fig04_multi_arrangement" if multiple else "fig04_geographical_access"
    export(root,fig,stem,"Geographical variation in rental requirements",
        "Segments describe unweighted spatial IQRs, not confidence intervals, model-estimate intervals or earnings-identification bounds. Vertical guides identify national earnings knots within the displayed range.",manifest,multiple)


def render(root,cfg):
    with plt.rc_context(fname=root/"config/publication.mplstyle"):
        _render(root,cfg)
    package_exports(root)


def package_exports(root):
    from . import __version__
    target=root/f"output/figure_exports_{__version__}.zip"
    target.parent.mkdir(parents=True,exist_ok=True)
    paths=[]
    for folder in ["results/figures/publication","results/figures/standalone","results/figures/supplementary","results/plot_data"]:
        paths.extend(p for p in (root/folder).rglob("*") if p.is_file())
    paths.append(root/"config/publication.mplstyle")
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(paths):
            info=zipfile.ZipInfo(path.relative_to(root).as_posix(),date_time=(2026,12,4,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            bundle.writestr(info,path.read_bytes())


def _render(root,cfg):
    data=root/"results/plot_data"
    derived=data/"publication"
    derived.mkdir(parents=True,exist_ok=True)
    manifest=[]
    earnings=pd.read_csv(data/"fig01_earnings.csv")
    primary=earnings[earnings.earnings_group==cfg["primary_group"]].sort_values("p")
    p,q=primary.p.to_numpy(),primary.net_czk.to_numpy()
    costs=pd.read_csv(data/"fig03_discounts_costs.csv").sort_values("rent_a",ascending=False).reset_index(drop=True)
    gains=pd.read_csv(data/"fig03_sharing_gains.csv")
    requirements=pd.read_csv(data/"fig01_requirements.csv")
    fig,axes=plt.subplots(1,2,figsize=(175*MM,91*MM),sharex=True)
    fig.subplots_adjust(left=.185,right=.985,bottom=.25,top=.80,wspace=.43)
    labels=["Wage: 20-29","Salary: 20-29","Wage: 30-39","Wage: all ages"]
    for i,(gid,spec) in enumerate(cfg["earnings_groups"].items()):
        g=earnings[earnings.earnings_group==gid].sort_values("p")
        v=g.net_czk.to_numpy()
        color="#222222" if i==0 else "#aaaaaa"
        axes[0].plot(v[[0,4]],[i,i],color=color,lw=1)
        axes[0].plot(v[[1,3]],[i,i],color=color,lw=5,solid_capstyle="butt")
        axes[0].plot(v[2],i,"o",mec=color,mfc="white",mew=1 if i==0 else .8,ms=4.8 if i==0 else 4)
    for knot,prob in zip(q,[10,25,50,75,90]):
        axes[0].text(knot,-.34,f"P{prob}",fontsize=7.3,ha="center")
        axes[1].axvline(knot,color=".72",lw=.55,ls=(0,(2,3)),zorder=0)
    axes[0].set(yticks=range(4),yticklabels=labels,ylim=(3.5,-.8),title="A  Earnings quantiles")
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    for i,city in enumerate(cfg["focus_cities"]):
        g=requirements[requirements.geo_name==city].sort_values("tau")
        axes[1].plot(g.required_net,[i,i],color=".65",lw=1)
        for tau,marker,offset in [(.3,"o",-.15),(.4,"s",.20)]:
            value=g[g.tau==tau].required_net.item()
            axes[1].plot(value,i,marker,ms=4,color=CITY_COLORS[i],mfc="white" if tau==.3 else CITY_COLORS[i])
            axes[1].text(value,i+offset,f"{value/1000:.1f}",ha="center",va="bottom" if offset<0 else "top",fontsize=7.5,color=CITY_COLORS[i])
    axes[1].set(yticks=range(3),yticklabels=cfg["focus_cities"],ylim=(2.65,-.65),title="B  A: rental requirements")
    top=axes[1].secondary_xaxis("top")
    top.set_xticks(q,labels=["P10","P25","P50","P75","P90"])
    top.tick_params(length=0,labelsize=7.3,pad=2)
    axes[1].title.set_y(1.18)
    for ax in axes:
        ax.set(xlim=(15000,72500),xticks=[20000,40000,60000]);money(ax);ax.grid(axis="y",visible=False)
    fig.supxlabel("Monthly modelled net earnings (thousand CZK)",y=.12,fontsize=8.5)
    fig.legend(handles=[Line2D([],[],color=".3",marker="o",mfc="white",ls="",label="30% criterion"),
                        Line2D([],[],color=".3",marker="s",ls="",label="40% criterion")],ncol=2,loc="lower center",bbox_to_anchor=(.5,-.015))
    export(root,fig,"fig01_earnings_benchmark","Earnings benchmark and rental requirements",
           "Primary benchmark highlighted; comparators muted. P10/P25/P50/P75/P90 labels identify published earnings knots and the vertical guides. Quantile spans are distributional ranges, not confidence intervals. Endpoint labels are thousand CZK.",manifest)

    curves_figure(root,cfg,costs,p,q,cfg["rounding_eps_czk"],"S60",manifest)
    curves_figure(root,cfg,costs,p,q,cfg["rounding_eps_czk"],"S75",manifest)

    fig,axes=plt.subplots(3,1,figsize=(175*MM,210*MM))
    fig.subplots_adjust(left=.235,right=.985,bottom=.065,top=.935,hspace=.48)
    y=np.arange(len(costs))
    for ax in axes:
        ax.set(yticks=y,yticklabels=costs.geo_name,ylim=(12.65,-.65))
        ax.grid(axis="y",visible=False);ax.tick_params(axis="y",length=0)
    axes[0].set(xlim=(15,29),xticks=[16,18,20,22,24,26,28])
    axes[0].axvspan(15,20,color=".94",zorder=-2)
    axes[0].axvline(20,color=".25",lw=.9,ls=(0,(3,2)))
    axes[0].plot(costs.unit_price_discount*100,y,"D",color=".25",ms=3.5)
    axes[0].set_title("A  Reference unit-price discount (%)",loc="left",pad=18)
    axes[0].text(.01,1.025,"S75 costs more",transform=axes[0].transAxes,fontsize=7.5,color=".4")
    axes[0].text(.99,1.025,"S75 costs less | boundary: 20%",ha="right",transform=axes[0].transAxes,fontsize=7.5,color=".4")
    for i,row in costs.iterrows():
        axes[1].plot([row.savings_s75,row.savings_s60],[i,i],color=".65",lw=1.5)
    axes[1].plot(costs.savings_s60,y,MARKERS["S60"],color=COLORS["S60"],ms=4,label="S60")
    axes[1].plot(costs.savings_s75,y,MARKERS["S75"],color=COLORS["S75"],ms=4,label="S75")
    axes[1].axvline(0,color=".35",lw=.7)
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:,.0f}"))
    axes[1].set_title("B  Monthly savings relative to A (CZK)",loc="left",pad=7)
    axes[1].legend(ncol=2,loc="upper right",bbox_to_anchor=(1,1.32))
    for i,city in enumerate(costs.geo_name):
        for sid,offset in [("S60",-.17),("S75",.17)]:
            r=gains[(gains.geo_name==city)&(gains.arrangement==sid)&(gains.tau==.4)].iloc[0]
            axes[2].plot([r.gain_lo*100,r.gain_hi*100],[i+offset,i+offset],color=COLORS[sid],lw=1.5)
            axes[2].plot([r.gain_lo*100,r.gain_hi*100],[i+offset,i+offset],MARKERS[sid],mfc="white",mec=COLORS[sid],mew=.7,ms=3)
            if pd.notna(r.gain_interp):axes[2].plot(r.gain_interp*100,i+offset,MARKERS[sid],color=COLORS[sid],ms=3.7)
            if city=="Brno" and sid=="S60":axes[2].plot(r.gain_lo*100,i+offset,"s",ms=5,mfc=COLORS[sid],mec="black",mew=1)
    axes[2].axvline(0,color=".35",lw=.7)
    axes[2].set(xlim=(-28,53),xticks=[-20,0,20,40],xlabel="Accessibility change at 40% (percentage points)")
    brno=gains[(gains.geo_name=="Brno")&(gains.arrangement=="S60")&(gains.tau==.4)].iloc[0]
    axes[2].set_title(f"C  Paired gain bounds | Brno S60 lower bound: +{brno.gain_lo*100:.0f} pp",loc="left",pad=7)
    axes[2].get_yticklabels()[list(costs.geo_name).index("Brno")].set_fontweight("bold")
    export(root,fig,"fig03_sharing_comparison","The economics of shared housing",
        "In Panel B the connector is the extra expenditure from 7.5 m² more area per person. Positive values are savings. Panel C uses conservative paired bounds: hollow endpoints and filled supported interpolations. The boxed Brno S60 endpoint is strictly positive.",manifest)

    spatial=pd.read_csv(data/"fig04_city_iqr.csv")
    geographical(root,cfg,spatial,q,manifest)
    geographical(root,cfg,spatial,q,manifest,True)

    front=pd.read_csv(data/"fig05_frontier.csv")
    fig,ax=plt.subplots(figsize=(175*MM,91*MM))
    fig.subplots_adjust(left=.11,right=.98,bottom=.19,top=.94)
    median_records=[]
    for i,city in enumerate(cfg["focus_cities"]):
        g=front[front.city==city]
        rent=g.rent_m2.iloc[0]
        area=.4*q[2]/rent
        ax.plot(g.net_income/1000,g.frontier_m2,color=CITY_COLORS[i],ls=CITY_STYLES[i],lw=1.3)
        ax.plot(q[2]/1000,area,["o","s","^"][i],color=CITY_COLORS[i],ms=4)
        ax.annotate(f"{area:.1f} m²",(q[2]/1000,area),xytext=(5,-9 if i==0 else 5),textcoords="offset points",color=CITY_COLORS[i],fontsize=8)
        ax.text(59.3,g.frontier_m2.iloc[-1]+1.8,city,color=CITY_COLORS[i],ha="right",fontsize=8.5)
        median_records.append(dict(city=city,net_p50=q[2],rent_m2=rent,tau=.4,n=1,extras=0,frontier_m2=area))
    ax.axvline(q[2]/1000,color=".5",ls=(0,(2,3)),lw=.7)
    ax.text(q[2]/1000+.4,110,"P50",fontsize=8,color=".4")
    ax.set(xlim=(20,60),ylim=(15,115),xticks=[20,30,40,50,60],xlabel="Monthly modelled net earnings (thousand CZK)",ylabel="Arithmetic total floor area (m²)")
    pd.DataFrame(median_records).to_csv(derived/"fig05_median_points.csv",index=False)
    export(root,fig,"fig05_housing_frontiers","Arithmetic floor-area frontiers",
        "Class 1, one occupant, tau=40%, zero extras and a fixed within-class unit price. Complete curves use the same 20-60 thousand CZK earnings range. Markers show the primary earnings median and its implied area. No feasible supply range is inferred.",manifest)
    # Fixed arrangements remain available without repeating the frontier's message.
    categories=pd.read_csv(data/"fig05_categories.csv")
    fig,ax=plt.subplots(figsize=(175*MM,85*MM))
    fig.subplots_adjust(left=.25,right=.98,bottom=.20,top=.96)
    labels=[]
    for i,city in enumerate(cfg["focus_cities"]):
        for j,sid in enumerate(["A","S75","C"]):
            raw="S" if sid=="S75" else sid
            row=categories[(categories.geo_name==city)&(categories.scenario_id==raw)].iloc[0]
            ax.plot(row.required_net,i*3+j,MARKERS[sid],color=COLORS[sid],ms=4)
            labels.append(city+" - "+sid)
    for knot in q[1:4]:ax.axvline(knot,color=".65",ls=(0,(2,3)),lw=.6)
    ax.set(yticks=range(9),yticklabels=labels,xlabel="Required net earnings at 40% (thousand CZK)")
    ax.invert_yaxis();money(ax);ax.grid(axis="y",visible=False)
    export(root,fig,"supp_fig05_fixed_arrangements","Fixed housing arrangements",
        "Dotted guides mark primary P25/P50/P75 earnings. C uses equal individual cost splitting, not an estimated joint-income distribution.",manifest,True)

    sens=pd.read_csv(data/"fig06.csv")
    base=sens[(sens.arrangement=="A")&sens.residual_budget.isna()&(sens.rounding_eps_czk==cfg["rounding_eps_czk"])]
    fig=plt.figure(figsize=(175*MM,153*MM))
    grid=fig.add_gridspec(4,3,left=.105,right=.98,top=.93,bottom=.11,height_ratios=[1.05,.08,.28,1.4],hspace=.24,wspace=.18)
    norm=Normalize(base.required_net.min()/1000,base.required_net.max()/1000)
    cmap=plt.get_cmap("cividis")
    heatmap_axes=[]
    for i,city in enumerate(cfg["focus_cities"]):
        ax=fig.add_subplot(grid[0,i])
        ax.set_position([.105+i*.30,.65,.275,.27])
        heatmap_axes.append(ax)
        matrix=base[base.locality==city].pivot(index="area",columns="extras_per_person",values="required_net")/1000
        im=ax.imshow(matrix,cmap=cmap,norm=norm,origin="lower",aspect="auto")
        for y in range(4):
            for x in range(4):
                rgb=np.array(cmap(norm(matrix.iloc[y,x]))[:3])
                color="black" if rgb @ np.array([.2126,.7152,.0722])>.52 else "white"
                ax.text(x,y,f"{matrix.iloc[y,x]:.1f}",ha="center",va="center",fontsize=8,color=color)
        ax.add_patch(Rectangle((-.5,.5),1,1,fill=False,edgecolor="black",lw=1.6,clip_on=False))
        ax.set(xticks=range(4),xticklabels=["0","2","3.5","5"],yticks=range(4),yticklabels=[25,30,35,40],title=city)
        ax.set_xlabel("Extras (thousand CZK)",fontsize=7.5)
        if i==0:ax.set_ylabel("A: total area (m²)")
        else:ax.tick_params(labelleft=False)
        ax.grid(False);ax.tick_params(length=0)
    cax=fig.add_subplot(grid[1,:])
    cax.set_position([.105,.525,.875,.022])
    bar=fig.colorbar(im,cax=cax,orientation="horizontal")
    bar.set_label("Required net earnings at 40% (thousand CZK)",fontsize=8)
    bar.ax.tick_params(labelsize=7.5,length=2)
    ax=fig.add_subplot(grid[3,:])
    ax.set_position([.185,.11,.795,.30])
    ax.set_title("Fixed costs: identification bounds and interpolation",loc="left",pad=9)
    rows=[];labels=[]
    for i,city in enumerate(cfg["focus_cities"]):
        for j,sid in enumerate(["A","S60","S75"]):
            shared=gains[(gains.geo_name==city)&(gains.arrangement==("S60" if sid=="S60" else "S75"))&(gains.tau==.4)].iloc[0]
            suffix="_a" if sid=="A" else ""
            x=shared["required_net"+suffix]
            lo,hi=shared["access_lo"+suffix],shared["access_hi"+suffix]
            linear=shared["access_interp"+suffix]
            log=access_interp(x,p,q,"log")
            y=i*3+j
            ax.plot([lo*100,hi*100],[y,y],color=COLORS[sid],lw=1.8)
            ax.plot([lo*100,hi*100],[y,y],MARKERS[sid],mfc="white",mec=COLORS[sid],ms=3,mew=.7)
            if np.isfinite(linear):ax.plot(linear*100,y,MARKERS[sid],color=COLORS[sid],ms=3.5)
            if np.isfinite(log):ax.plot(log*100,y,"x",color="black",ms=3,mew=.7)
            labels.append(city+" - "+sid)
            rows.append(dict(city=city,scenario_id=sid,required_net=x,access_lo=lo,access_hi=hi,access_interp=linear,access_log_interp=log))
    ax.set(yticks=range(9),yticklabels=labels,xlim=(0,101),xlabel="Benchmark accessibility (%)")
    ax.invert_yaxis();ax.grid(axis="y",visible=False)
    fig.legend(handles=[Line2D([],[],color=".4",marker="o",ls="",label="Linear (filled scenario marker)"),
                        Line2D([],[],color="black",marker="x",ls="",label="Log earnings")],ncol=2,loc="lower center",bbox_to_anchor=(.5,-.005),fontsize=7.5)
    pd.DataFrame(rows).to_csv(derived/"fig06_distribution.csv",index=False)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    if any(a.xaxis.label.get_window_extent(renderer).overlaps(cax.get_window_extent(renderer)) for a in heatmap_axes):
        raise ValueError("Heatmap axis label overlaps the shared colourbar")
    export(root,fig,"fig06_robustness","Cost sensitivity and distributional assumptions",
        "Heatmaps vary A's area and per-person extras; the complete outlined cell is 30 m²/zero extras. The separate interval plot holds each arrangement's costs fixed and includes A, S60 and S75. Hollow markers are bound endpoints; filled scenario markers are supported linear estimates and crosses are log-earnings estimates. Tail estimates remain missing.",manifest)
    (root/"audit/figure_design.json").write_text(json.dumps(dict(width_limit_mm=175,colors=COLORS,markers=MARKERS,figures=manifest),indent=2),encoding="utf-8")
    print("Rendered six publication-size figures, three supplements, standalone versions and grayscale checks at 300 dpi")
