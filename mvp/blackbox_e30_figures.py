"""Render tables and native camera receipts into E30 publication figures."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from blackbox_e30 import PLANES, ROOT, dump, rows, sha


def build(output, report):
    folder=report/"figures"
    folder.mkdir(parents=True,exist_ok=True)
    index={}
    plt.rcParams.update({"figure.dpi":140,"font.size":9,"axes.spines.top":False,"axes.spines.right":False})

    def save(fig,name,caption,sources):
        path=folder/(name+".png")
        fig.savefig(path,bbox_inches="tight",facecolor="white")
        plt.close(fig)
        index[path.name]=dict(description=caption,sources=sources,sha256=sha(path))

    trials=rows(report/"trials.csv")
    fig, ax=plt.subplots(figsize=(8.2,4.1),layout="constrained")
    for case,tag in zip(PLANES,("Two Spot, color","Seven lights, color","One Spot, color","Seven lights, fixed color")):
        points=sorted((float(r["distance_m"]),float(r["final_max_position_cm"])) for r in trials if r["stage"]=="A-online" and r["case"]==case)
        ax.plot([r[0] for r in points],[r[1] for r in points],"-o",label=tag)
    ax.axhline(5,color="#777777",linestyle="--",linewidth=1,label="5 cm position threshold")
    ax.set(yscale="log",xticks=(0,.5,2),xticklabels=("Spherical","0.5","2"),xlabel="Fixed plane distance (m)",ylabel="Maximum final position error (cm)")
    ax.legend(ncol=2,frameon=False)
    save(fig,"plane-recovery","Actual A-online terminal position errors. The physical recovery gate also includes other axes.",["trials.csv"])

    scan=rows(report/"observation-weak-scan.csv")
    fig, axes=plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for ax,case,title in zip(axes,PLANES[:2],("Two Spot","Seven lights, color")):
        query=[r for r in scan if r["arm"]==f"D-fixed-{case}-plane-H1" and r["group"]=="5" and r["legal"]=="1"]
        j=min(int(r["mode"]) for r in query)
        q=sorted((r for r in query if int(r["mode"])==j),key=lambda r:float(r["multiple"]))
        for v,color in ((3,"#315b92"),(5,"#d15732")):
            x=[float(r["multiple"]) for r in q]
            y=[float(r[f"f{v}"])/float(r[f"center_f{v}"]) for r in q]
            ax.plot(x,y,"o-",color=color,label=f"{v} views")
        ax.axhline(1,color="#777777",linestyle="--",linewidth=1)
        ax.set(title=title,xlabel="Common physical step × trust scale",ylabel="Measured F / center F")
        ax.legend(frameon=False)
    save(fig,"weak-direction-replay","Native Hard scans along the same three-view weak direction. Each curve uses its own frozen objective.",["observation-weak-scan.csv"])

    timing=rows(report/"gpu-timing-summary.csv")
    fig, ax=plt.subplots(figsize=(9,4),layout="constrained")
    cases=sorted({r["case"] for r in timing})
    names={"OK20":"Point 28D","W35-2003":"Point 35D","color-full-911-xyziuv":"Point 42D",
           "complex-S2-L2-p1":"Single Spot","complex-double-C-p2":"Double Spot","complex-mix-C-p2":"Mixed 48D"}
    xs=np.arange(len(cases),dtype=float)
    for side,device in ((-1,"CPU"),(1,"GPU")):
        v={r["case"]:float(r["median_optimization_s"]) for r in timing if r["device"]==device}
        ax.bar(xs+side*.2,[v[c] for c in cases],.36,label=device)
    ax.set(xticks=xs,xticklabels=[names[k] for k in cases],ylabel="Median optimization wall time (s)")
    ax.legend(frameon=False)
    save(fig,"gpu-serial-timing","Warm serial CPU and GPU runs on the same inputs and machine.",["gpu-timing-summary.csv"])

    samples=(("C-core-complex-mix-p1-L0","Matched Hard · failed"),("C-off-complex-mix-p1-Off-L0","Matched Off · passed"))
    fig, axes=plt.subplots(2,3,figsize=(10.2,4.1),layout="constrained")
    paths=[]
    for (ident,title),line in zip(samples,axes):
        arm=output/"arms"/ident
        target,candidate=[np.asarray(Image.open(arm/f"{s}-v3.png").convert("RGB"),dtype=np.float32)/255 for s in ("gt","final")]
        error=np.abs(candidate-target).max(axis=2)
        for a,p,name in zip(line,(target,candidate,error),("Held target",title,"Display error, 0–0.25")):
            a.imshow(p,cmap="inferno" if p.ndim==2 else None,vmin=0,vmax=.25 if p.ndim==2 else 1)
            a.set_title(name,pad=4)
            a.set_axis_off()
        paths.extend([f"arms/{ident}/gt-v3.png",f"arms/{ident}/final-v3.png"])
    save(fig,"native-mixed-held","Rendered 896×512 holdout V3. Display error is the channel-wise maximum absolute PNG difference.",paths)
    dump(folder/"index.json",index)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results/e30")
    p.add_argument("--report",type=Path,default=ROOT/"docs/blackbox-e30")
    args=p.parse_args()
    build(args.output,args.report)
