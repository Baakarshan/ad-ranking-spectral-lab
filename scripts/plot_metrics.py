"""Generate aggregate-only training figures from verified run receipts."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Noto Sans CJK SC","SimHei","PingFang SC"],"font.size":9,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.titlesize":11,"axes.grid":True,"grid.alpha":.25,"grid.linestyle":"--","svg.fonttype":"none"})
DIR=Path("docs/figures")
DIR.mkdir(parents=True,exist_ok=True)
import csv
with Path("experiments/results_ledger.csv").open() as ledger:
    runs=[json.loads(Path(row["source"]).read_text()) for row in csv.DictReader(ledger)]
colors=("#0072B2","#E69F00","#009E73","#CC79A7","#D55E00","#56B4E9")
markers=("o","s","^","D","v","P")


def finish(fig,name):
    fig.tight_layout()
    for ext in ("png","svg"):
        fig.savefig(DIR/f"{name}.{ext}",dpi=350,bbox_inches="tight")
    plt.close(fig)


def architecture():
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.8))
    paths=(("DCNv2 + DIN","Fields + target","DIN history summary","CrossNetV2 + MLP","CTR logit"),
           ("RankMixer","Fields + target","Target attention","Token mixing + FFN","CTR logit"),
           ("Spectral","Full history + 10 pool slots","Pool conditions events","Two slots reread events","Pool mixing + GLU per layer","CTR logit"))
    for i,(ax,path) in enumerate(zip(axes,paths)):
        ax.set_title(path[0]); ax.axis("off")
        ys=np.linspace(.85,.07,len(path)-1)
        for j,(y,label) in enumerate(zip(ys,path[1:])):
            ax.text(.5,y,label,ha="center",va="center",transform=ax.transAxes,bbox=dict(boxstyle="round,pad=.4",fc="white",ec=colors[i]))
            if j+1<len(ys):
                ax.annotate("",(.5,ys[j+1]+.054),(.5,y-.058),xycoords="axes fraction",arrowprops=dict(arrowstyle="->",color=colors[i]))
    finish(fig,"architecture")


architecture()
fig,axes=plt.subplots(1,2,figsize=(10.5,3.8))
for i,m in enumerate(("DCNv2-DIN","RankMixer","OneTrans","RankElastor","Spectral")):
    items=[r for r in runs if r["config"]["domain"]=="TaobaoAd_x1" and r["config"]["model"]==m and r["config"]["scale"]=="base" and r["config"]["variant"]=="full"]
    for ax,k in zip(axes,("erank","ferank")):
        series=[[v[k] for v in r["rank_trace"]["layers"]] for r in items]
        if series and all(x is not None for row in series for x in row):
            vals=np.asarray(series); x=np.arange(1,vals.shape[1]+1)
            ax.plot(x,vals.mean(0),marker=markers[i],color=colors[i],label=m)
            if len(vals)>1: ax.fill_between(x,vals.mean(0)-vals.std(0,ddof=1),vals.mean(0)+vals.std(0,ddof=1),alpha=.15,color=colors[i])
        ax.set_xlabel("Layer"); ax.set_ylabel(k); ax.set_title("TaobaoAd")
for ax in axes:
    if ax.lines: ax.legend(fontsize=8)
finish(fig,"ranks")
fig,axes=plt.subplots(1,2,figsize=(10.5,3.8))
for i,m in enumerate(("OneTrans","Spectral")):
    groups=[[r for r in runs if r["config"]["domain"]=="TaobaoAd_x1" and r["config"]["model"]==m and r["config"]["scale"]==s and r["config"]["variant"]=="full"] for s in ("small","base","large")]
    if not groups[0]: continue
    for ax,k in zip(axes,("auc","gauc")):
        origin=np.mean([r["test"][k] for r in groups[0]])
        coords=[]; values=[]
        for g in groups:
            if not g: continue
            ratio=g[0]["dense_parameters"]/groups[0][0]["dense_parameters"]
            arr=np.array([r["test"][k] for r in g]); val=float(arr.mean())-(origin if k=="auc" else 0)
            coords.append(ratio);values.append(val)
            if len(arr)>1: ax.errorbar(ratio,val,yerr=arr.std(ddof=1),color=colors[i],capsize=3)
        ax.plot(coords,values,color=colors[i],marker=markers[i],label=m)
for ax,k in zip(axes,("AUC change vs small","gAUC")):
    ax.set_xlabel("Measured dense parameter ratio"); ax.set_ylabel(k); ax.set_title("TaobaoAd")
    if ax.lines: ax.legend(fontsize=8)
finish(fig,"scaling")
fig,axes=plt.subplots(1,2,figsize=(10.5,3.8))
for ax,d in zip(axes,("TaobaoAd_x1","KuaiVideo_x1")):
    points=[]
    for r in runs:
        c=r["config"]
        if c["domain"]!=d or c["scale"]!="base" or c["seed"]!=2026: continue
        values=[x for x in r["efficiency"]["latency"] if x["mode"]=="eager" and x["batch"]==64 and "p50_ms" in x]
        if not values: continue
        v=values[0]; x=v["p50_ms"]; y=r["test"]["auc"]; points.append((x,y))
        i=len(points)-1; label=c["model"] if c["variant"]=="full" else c["variant"]
        ax.scatter(x,y,s=25+v["peak_bytes"]/2**30*8,marker=markers[i%6],color=colors[i%6],label=label)
    frontier=[]; best=-np.inf
    for p in sorted(points,key=lambda pair:(pair[0],-pair[1])):
        if p[1]>best: frontier.append(p);best=p[1]
    if frontier: ax.plot(*zip(*frontier),"--",color=".55",linewidth=.9); ax.legend(fontsize=7)
    ax.set_xlabel("Median latency, batch 64 (ms)"); ax.set_ylabel("AUC"); ax.set_title(d)
finish(fig,"latency")
