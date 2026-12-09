"""English, high-resolution figures for the four-model comparison."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from collect import DATA, DISPLAY, FIG, GROUPS, LABELS, NAMES, OLD, PART, read

plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":15, "axes.unicode_minus":False,
                     "savefig.facecolor":"white","figure.facecolor":"white","text.color":"#162C43"})
ink,sub,rule="#152C43","#4B6072","#D5DFE4"
teal,blue,rust="#007562","#2E61A9","#AC4B28"
colors=["#7E90A6","#506E89",blue,teal]
summary=read(DATA/"test_summary.csv")
runs=read(DATA/"test_by_seed.csv")
short=["People","Damage","Rescue","Other","Unrelated"]
nice=dict(zip(LABELS,DISPLAY))


def txt(f,x,y,s,sz=15,col=ink,bold=False,align="left",**kw):
    return f.text(x,y,s,fontsize=sz,fontweight="bold" if bold else "normal",
                  color=col,va="center",ha=align,**kw)


def line(f,x,x2,y,color=rule,lw=1.0):
    f.add_artist(Line2D([x,x2],[y,y],color=color,linewidth=lw,transform=f.transFigure))


def chart(title,desc,height=7.5):
    f=plt.figure(figsize=(14.4,height))
    txt(f,.036,1-.44/height,title,25,ink,True)
    txt(f,.037,1-.94/height,desc,15,sub)
    return f


def finish(f,name,notes=None):
    if notes:
        y=.63/f.get_figheight()
        line(f,.036,.964,y)
        txt(f,.037,.32/f.get_figheight(),notes,13,sub)
    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    for label in f.texts:
        box=label.get_window_extent(renderer)
        assert -1<=box.xmin and box.xmax<=f.bbox.xmax+1 and box.ymin>=-1 and box.ymax<=f.bbox.ymax+1, label.get_text()
    f.savefig(FIG/(name+".png"),dpi=200)
    plt.close(f)


def bar(f,x,y,w,h,color):
    f.add_artist(Rectangle((x,y-h/2),w,h,transform=f.transFigure,facecolor=color,edgecolor="none",zorder=0))


def splits():
    rows={(r["split"],r["label"]):r for r in read(DATA/"class_distribution.csv")}
    f=chart("The affected-people class has only 71 of 6,126 training pairs",
            "CrisisMMD v2.0   /   Five humanitarian classes   /   Text and image annotations agree",6.95)
    for x,t,align in [(.037,"Class","left"),(.279,"Share of training pairs","left"),(.642,"Train","right"),
                     (.752,"Validation","right"),(.838,"Test","right"),(.956,"B4 weight","right")]:
        txt(f,x,.745,t,14,sub,True,align)
    line(f,.036,.964,.699)
    for i,label in enumerate(LABELS):
        y=.636-i*.100
        color=rust if i==0 else blue
        txt(f,.037,y,DISPLAY[i],16,color if i==0 else ink,i==0)
        pct=float(rows["train",label]["fraction"])
        bar(f,.28,y,pct*.42,.041,color)
        txt(f,.29+pct*.42,y,f"{pct:.1%}",13.5,color,True)
        for x,s in ((.642,"train"),(.752,"dev"),(.838,"test")):
            txt(f,x,y,f"{int(rows[s,label]['pairs']):,}",16,color if i==0 else ink,i==0,"right")
        txt(f,.956,y,f"{float(rows['train',label]['inverse_frequency_weight']):.2f}×",16,
            color if i==0 else ink,i==0,"right")
    line(f,.036,.964,.183)
    txt(f,.037,.134,"Total pairs",15,ink,True)
    for x,v in ((.642,"6,126"),(.752,"998"),(.838,"955")):
        txt(f,x,.134,v,16,ink,True,"right")
    txt(f,.037,.049,"B4 scales each training loss by its true class weight. The weight equals 6,126 divided by five times the class count.",13,sub)
    finish(f,"01_class_distribution")


def performance():
    f=chart("Test performance across the four models",
        "955 test pairs   /   Mean ± sample standard deviation across seeds 0, 1 and 2",6.65)
    for x,t,align in [(.037,"Model","left"),(.273,"Macro F1","left"),(.617,"Macro F1","right"),
                      (.79,"Weighted F1","right"),(.961,"Accuracy (%)","right")]:
        if x==.273: t="Macro F1 ± SD"
        txt(f,x,.744,t,14,sub,True,align)
    line(f,.036,.964,.695)
    left=.274
    span=.191
    def unit(x): return left+x/.80*span
    for tick in [0,.20,.40,.60,.80]:
        pos=unit(tick)
        f.add_artist(Line2D([pos,pos],[.205,.66],transform=f.transFigure,color="#DFE6EA",lw=.85))
        txt(f,pos,.161,f"{tick:.1f}",12,sub,align="center")
    for i,row in enumerate(summary):
        group=row["model"]; y=.614-i*.116
        txt(f,.037,y,group,16,colors[i],True)
        txt(f,.081,y,NAMES[group],16,ink,i==3)
        m,sd=float(row["macro_f1_mean"]),float(row["macro_f1_sd"])
        bar(f,left,y,unit(m)-left,.038,colors[i])
        line(f,unit(m-sd),unit(m+sd),y,ink,1.6)
        for pos in (unit(m-sd),unit(m+sd)):
            f.add_artist(Line2D([pos,pos],[y-.012,y+.012],lw=1.25,color=ink,transform=f.transFigure))
        for j,(x,k) in enumerate([(.617,"macro_f1"),(.790,"weighted_f1"),(.961,"accuracy")]):
            mean,sd=float(row[k+"_mean"]),float(row[k+"_sd"])
            score=f"{mean:.4f} ± {sd:.4f}" if j<2 else f"{100*mean:.2f} ± {100*sd:.2f}"
            best=mean==max(float(a[k+"_mean"]) for a in summary)
            txt(f,x,y,score,15.2,colors[i] if best else ink,best,"right")
    finish(f,"03_test_performance","Bold numbers mark the highest mean for each metric. Each interval is one sample standard deviation across the three seeds.")


def people():
    f=chart("Class weighting changes both misses and false alarms",
            "Each seed sees the same nine affected-person pairs. The other 946 pairs can produce false alarms.",6.85)
    for ix,(x,title,field,limit,ticks) in enumerate([(.115,"Correct out of 9","affected_tp",9,[0,3,6,9]),
                                                    (.574,"False alarms","affected_fp",18,[0,6,12,18])]):
        txt(f,x,.737,title,17,ink,True)
        ax=f.add_axes([x,.253,.37,.426])
        for k,g in enumerate(["B3","B4"]):
            values=[int(r[field]) for r in runs if r["model"]==g]
            y=np.array([2,1,0])+.16-k*.32
            ax.barh(y,values,height=.245,color=colors[2+k],zorder=2)
            for yy,v in zip(y,values): ax.text(v+.025*limit,yy,str(v),va="center",fontsize=15,color=colors[2+k],fontweight="bold")
        ax.set_xlim(0,limit*1.12)
        ax.set_ylim(-.50,2.50)
        ax.set_xticks(ticks)
        ax.set_yticks([2,1,0],["Seed 0","Seed 1","Seed 2"] if ix==0 else [""]*3)
        ax.tick_params(axis="both",length=0,pad=8,labelsize=14,colors=sub)
        ax.grid(axis="x",color=rule,linewidth=.8,zorder=0)
        for s in ax.spines.values(): s.set_visible(False)
    for x,t,c in [(.114,"B3  Fusion",blue),(.313,"B4  Weighted fusion",teal)]:
        bar(f,x,.124,.022,.022,c)
        txt(f,x+.031,.124,t,14,c,True)
    txt(f,.574,.124,"Mean affected-person F1",14,sub)
    scores = {r["model"]: float(r["affected_f1_mean"]) for r in summary}
    txt(f,.947,.124,f"{scores['B3']:.4f} → {scores['B4']:.4f}",16,teal,True,"right")
    finish(f,"04_affected_people","Read each seed across both panels to compare the number of affected people detected and the false alarms associated with weighting.")


def confusion():
    f=chart("Where the four models make mistakes",
            "Rows show the true class. Columns show the prediction. Each cell gives a count and the percentage of its row.",10.15)
    rows=read(DATA/"confusion_counts.csv")
    cmap=LinearSegmentedColormap.from_list("inkblue",["#F3F7F9","#BFDAE5","#75A8C0","#28698B","#123F5C"])
    for n,g in enumerate(GROUPS):
        group=[r for r in rows if r["model"]==g]
        cm=np.array([[int(r[l]) for l in LABELS] for r in group])
        ratios=cm/cm.sum(axis=1,keepdims=True)
        x=.151+(n%2)*.477; y=.507-(n//2)*.400
        ax=f.add_axes([x,y,.319,.286])
        ax.imshow(ratios,vmin=0,vmax=1,aspect="auto",cmap=cmap)
        txt(f,x,y+.32,f"{g}   {NAMES[g]}",16,colors[n],True)
        txt(f,x+.319,y+.32,"Seed "+group[0]["seed"],13,sub,False,"right")
        ax.set_yticks(range(5),["Affected people","Infrastructure","Rescue or aid","Other relevant","Non-humanitarian"])
        ax.set_xticks(range(5),short)
        ax.tick_params(axis="both",length=0,labelsize=12.4,colors=sub,pad=6)
        for spine in ax.spines.values():spine.set_visible(False)
        for k in np.arange(.5,4.5,1):
            ax.axhline(k,color="white",lw=1.5);ax.axvline(k,color="white",lw=1.5)
        for (i,j),v in np.ndenumerate(cm):
            color="white" if ratios[i,j]>.56 else ink
            ax.text(j,i-.145,str(v),ha="center",va="center",color=color,size=14,weight="bold")
            ax.text(j,i+.184,f"{ratios[i,j]:.1%}",ha="center",va="center",color=color,size=10.5)
    finish(f,"05_confusion_matrices","Each panel uses the seed with the median validation macro F1 for that model. All panels cover the same 955 test pairs.")


def cases():
    rows=read(DATA/"paired_cases.csv")
    captions=["A dog is rescued after the Mexico earthquake.",
              "A family with a 10-day-old baby is rescued after Harvey.",
              "An earthquake hits historic churches in Mexico.",
              "Harvey flood victims face displaced alligators."]
    test_pairs = json.loads((OLD / "data/pairs.json").read_text())["test"]
    images = {p["image_id"]: OLD / "data" / p["image"] for p in test_pairs}
    seed = rows[0]["seed"]
    f=chart("Four examples of how class weighting affects predictions",
            f"B3 and B4 use seed {seed}. Percentages show the probability assigned to the predicted class.",8.25)
    for i,(r,caption) in enumerate(zip(rows,captions)):
        x=.037+(i%2)*.482; y=.770-(i//2)*.368
        txt(f,x,y,r["case"],17,ink,True)
        txt(f,x,y-.051,caption,13.3,sub)
        ax=f.add_axes([x,y-.292,.174,.211])
        ax.imshow(plt.imread(images[r["image_id"]]))
        ax.set_axis_off()
        ax.set_anchor("W")
        for j,k in enumerate(["Gold","B3","B4"]):
            target=r["true_label"] if j==0 else r[k+"_predicted"]
            right=x+.437
            label_x=x+.184
            ty=y-.113-j*.073
            txt(f,label_x,ty,k,12.6,sub,True)
            correct=(target==r["true_label"])
            color=ink if j==0 else (teal if correct else rust)
            txt(f,label_x+.050,ty,nice[target],12.3,color,j>0)
            if j:
                txt(f,right,ty,f"{float(r[k+'_top_probability']):.0%}",12.9,color,True,"right")
    for x in [.037,.519]:line(f,x,x+.444,.444)
    finish(f,"06_paired_examples","Gold shows the dataset label. Green and brown mark correct and incorrect predictions. Images are from QCRI CrisisMMD v2.0.")


def energy(rows=None):
    measured=rows is not None
    title="CodeCarbon energy per training run" if measured else "Estimated workstation electricity per training run"
    subtitle=("CodeCarbon   /   CPU, GPU and RAM   /   RTX 5080   /   Three seeds per model" if measured
              else "Project meter   /   Measured GPU power and estimated system overhead   /   UK workstation with an RTX 5080")
    f=chart(title,subtitle,6.6)
    if not measured:
        rows=summary
    values=[float(r["training_system_Wh_mean" if not measured else "energy_Wh_mean"]) for r in rows]
    left,span=.265,.228
    scale=max(values)*1.20
    for x,h,a in [(.037,"Model","left"),(left,"Mean electricity per run","left"),
                  (.62,"Wh ± SD","right"),(.718,"Seconds","right"),(.845,"g CO₂e","right"),(.963,"Macro F1","right")]:
        txt(f,x,.735,h,14,sub,True,a)
    line(f,.036,.964,.688)
    for i,(row,e) in enumerate(zip(rows,values)):
        y=.615-i*.113
        g=row["model"]
        txt(f,.037,y,g,15.7,colors[i],True)
        txt(f,.081,y,NAMES[g],15.5,ink,i==3)
        bar(f,left,y,span*e/scale,.042,colors[i])
        sd=float(row["energy_Wh_sd" if measured else "training_system_Wh_sd"])
        sec=float(row["duration_s_mean" if measured else "training_s_mean"])
        co=float(row["emissions_gCO2e_mean" if measured else "training_emissions_gCO2e_mean"])
        for x,v in [(.62,f"{e:.4f} ± {sd:.4f}"),(.718,f"{sec:.2f}"),(.845,f"{co:.5f}"),(.963,f"{float(summary[i]['macro_f1_mean']):.4f}")]:
            txt(f,x,y,v,14.5,ink,False,"right")
    line(f,.036,.964,.207)
    txt(f,.037,.151,"Mean of three fits with validation and early stopping. Image features and word embeddings were cached before timing.",13,sub)
    if measured:
        note="UK factor 130.96 g CO₂e/kWh. These 12 runs cover training and validation. Development costs are reported separately."
    else:
        totals=read(DATA/"historical_meter_totals.csv")
        wh=sum(float(r["system_Wh"]) for r in totals)
        grams=sum(float(r["emissions_gCO2e"]) for r in totals)
        count=sum(int(r["records"]) for r in totals)
        note=f"The {count} logged development runs used {wh:.3f} Wh and produced {grams:.3f} g CO₂e using the UK factor of 130.96 g CO₂e/kWh."
    finish(f,"08_codecarbon_training" if measured else "07_workstation_energy",note)


if __name__=="__main__":
    for plot in [splits,performance,people,confusion,cases,energy]:
        plot()
    cc=PART/"runs/codecarbon/tables/codecarbon_summary.csv"
    if cc.is_file():
        energy(read(cc))
    print("Rendered",len(list(FIG.glob("*.png"))),"figures")
