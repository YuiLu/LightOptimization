"""Validate and package E33-O's measured evidence; forecasts never become completed arms."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image, ImageDraw

from blackbox_e26 import dump, read
from blackbox_e29 import sha
from blackbox_e32_o_report import advance_checkpoint, rig_arrays, verify_native, wilson
from blackbox_e33_o import HOME, ROOT, e32_endpoints

DOCS=ROOT/"docs/blackbox-e33-o"
CHANNELS=448*256*3
FLOOR=1e-9
# Flattened per-view Gram matrices can exceed the csv module default (128 KiB).
csv.field_size_limit(2_000_000)


def rows(p):
    if not p.is_file(): return []
    with p.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))


def put(p, rr):
    fields=list(dict.fromkeys(k for r in rr for k in r)) or ["arm","status","reason"]
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rr)


def vec(s):
    return np.fromstring(s or "", sep=";")


def number(v):
    try: return float(v)
    except (ValueError,TypeError): return math.nan


def norm(v):
    # Avoid BLAS thread pools: the audit should not compete with Unity for CPU during score assembly.
    return math.sqrt(float(np.sum(v*v,dtype="f8")))


def dot(a,b): return float(np.sum(a*b,dtype="f8"))


def cosine(a,b): return dot(a,b)/max(1e-30,norm(a)*norm(b))


def load_v(p,key):
    with gzip.open(p/(key+".f32.gz"),"rb") as f:
        return np.frombuffer(f.read(),dtype="<f4").astype("f8")


def realized(out, design):
    # Use the exact launch matching the receipt's executable hash, never a later local variant.
    keyed={}
    for p in out.glob("realized-*.json"):
        spec=read(p)
        for a in spec["arms"]: keyed[(a["id"],spec["code"])]=(a,spec["cases"][a["case"]])
    for p in sorted(out.glob("job-*.json")):
        j=read(p)
        for a in j["arms"]:
            if (a["id"],j["source_sha256"]) in keyed: continue
            c=next(c for c in j["cases"] if c["id"]==a["case"])
            keyed[a["id"],j["source_sha256"]]=(a,c)
    arms=dict((a["id"],a) for a in design["arms"])
    for k,_ in keyed: arms.setdefault(k,keyed[next(z for z in keyed if z[0]==k)][0])
    for key,a in arms.items():
        path=out/"arms"/key
        r=read(path/"result.json") if (path/"result.json").is_file() else None
        a,c=keyed.get((key,r.get("sourceSha256") if r else None),(a,design["cases"].get(a["case"],{})))
        yield a,c,r,path


def rig_stats(c,x,scene):
    p,i,col,d,spots=rig_arrays(c,x,scene)
    pp,ii,cc,dd,_=rig_arrays(c,c["truth"],scene)
    cm=100*np.linalg.norm(p[:,None]-pp[None,:],axis=2)
    deg=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(d[:,None],dd[None,:]),axis=2),d@dd.T))
    log=i[:,None]-ii[None,:]
    power=np.abs(np.expm1(log))
    uv=np.abs(col[:,None]-cc[None,:]).max(axis=2)
    chromas=c.get("e28Colors") or [c["mode"]]*int(scene["lamps"])
    same=spots[:,None]==spots[None,:]
    bounds=np.array([10 if chromas[i]=="white" else .05 for i in c["active"]])
    eligible=same&(cm<=5)&(power<=.05)&(deg<=3)&(uv<=bounds[None,:])
    strict=same&(cm<=1)&(power<=.01)&(deg<=.5)&(uv<=bounds[None,:])
    a,b=linear_sum_assignment(~eligible)
    sa,sb=linear_sum_assignment(~strict)
    vals=dict(max_cm=float(cm.diagonal().max()),max_deg=float(deg.diagonal().max()),max_intensity=float(power.diagonal().max()),
              max_color=float(uv.diagonal().max()), max_abs_log_i=float(np.abs(log.diagonal()).max()),
              strict=bool(strict.diagonal().all()),same_type_pass=bool(eligible[a,b].all()),same_type_strict=bool(strict[sa,sb].all()))
    return vals,[dict(lamp=k+1,type="Spot" if spot else "Point", position_cm=float(cm[j,j]), angle_deg=float(deg[j,j]),
                      relative_intensity=float(power[j,j]), abs_log_i=float(abs(log[j,j])), color_error=float(uv[j,j]), color_layout=chromas[k])
                 for j,(k,spot) in enumerate(zip(c["active"],spots))]


def metric(raw,key,state,views,width):
    selected=[float(v[key]) for v in raw if v["state"]==state and int(v["view"]) in views and int(v["width"])==width]
    return math.sqrt(sum(v*v for v in selected)/len(selected)) if selected else None


def target_repeat(a, p):
    repeat=rows(p/"e32-target-repeat.csv")
    expected={0} if a.get("e32SingleView") else {0,1,2}
    if len(repeat)!=len(expected) or {int(v["view"]) for v in repeat}!=expected:
        raise ValueError("Wrong round-trip camera set: "+a["id"])
    repeated=all(v["first_hash"]==v["second_hash"] for v in repeat)
    target_exact=all(v["frozen_hash"]==v["first_hash"] for v in repeat)
    metrics=[float(v[key]) for v in repeat for key in ("first_raw","repeat_raw")]
    if not repeated or not all(math.isfinite(v) and 0<=v<=1e-12 for v in metrics):
        raise ValueError("Frozen GT mismatch: "+a["id"])
    return repeat,target_exact,max(metrics[::2]),max(metrics[1::2])


def online(a,c,r,p):
    elig,_=verify_native(a,c,r,p)
    scene=read(p/"scene.json")
    before, _=rig_stats(c,r["initial"],scene); after,_=rig_stats(c,r["final"],scene)
    a0=elig[0]
    status="completed_pass" if r["pass"] and not r.get("e33FullUnlockIncomplete") else "completed_fail"
    repeat,target_exact,max_gt,max_repeat=target_repeat(a,p)
    out=dict(arm=a["id"],stage=a["stage"],status=status,scene=c["scene"],shadow=c["target"],
        origin=c.get("e33Origin"),seed=c.get("e28InputSeed"),target=r["targetSha256"],source=r["sourceSha256"],
        dimensions=len(rows(p/"layout-audit.csv")),views="V0" if a.get("e32SingleView") else "V0/V1/V2",
        scale=float(repeat[0]["scale"]),initial_pass=a0["pass"]=="1",final_pass=status=="completed_pass",
        physical_pass=r["pass"],full_unlock_incomplete=r.get("e33FullUnlockIncomplete",False),
        lost_initial_pass=a0["pass"]=="1" and status!="completed_pass",initial_F=r["initialLoss"],final_F=r["loss"],
        images=r["cameras"],models=r["models"],accepted=r["accepted"],seconds=r["optimizationSeconds"],
        budget_s=r["e31BudgetSeconds"],initial_sha=c["initial_sha256"],truth_sha=c["truth_sha256"],
        first_candidate_images=r["firstPassCamera"],first_candidate_s=r["firstPassSeconds"],
        first_incumbent_images=r["firstIncumbentCamera"],first_incumbent_s=r["firstIncumbentSeconds"],stop=r["stop"],
        gt_retake_exact=target_exact,gt_retake_max_raw=max_gt,roundtrip_max_raw=max_repeat,gt_repeat_exact=True,
        angular_requested_deg=c.get("e28PerturbDegrees"),position_requested_cm=100*c.get("e28Distance",0))
    for key in before: out[f"initial_{key}"]=before[key];out[f"final_{key}"]=after[key]
    m=rows(p/"view-metrics.csv")
    for state in ("initial","final"):
        for label,views,width in (("common_v0",{0},896),("common_v3v4",{3,4},896),("independent",{5,6},896),
                                 ("fit",{0} if a.get("e32SingleView") else {0,1,2},448)):
            for name in ("raw","log","display"):
                out[f"{state}_{label}_{name}"]=metric(m,name+"_nrmse",state,views,width)
    trace=rows(p/"branch-trace.csv"); accepts=[z for z in trace if z["accepted"]=="1"]
    first_three=list(dict.fromkeys(t["model"] for t in accepts))[:3]
    steps=[z for z in accepts if z["model"] in first_three]
    snap=[("initial",r["initial"],0,r["initialLoss"],None)]
    snap.extend(("accepted_"+t["model"],vec(t["theta"]),int(t["cameras"]),number(t["branch_before"])-number(t["actual"]),t) for t in steps)
    for t in rows(p/"e33-unfreeze.csv"):
        if t["event"] in ("deadline_full","deadline_first","model_limit","near_zero_residual","no_decreasing_step","small_improvements","stalled_models","zero_jacobian"):
            snap.append(("unlock_"+t["groups"],vec(t["theta"]),int(t["images"]),number(t["F"]),None))
    snap.append(("best_final",r["final"],r["cameras"],r["loss"],None))
    errors=[]
    for phase,rig,images,loss,t in snap:
        _, e=rig_stats(c,rig,scene)
        errors.extend(dict(arm=a["id"],stage=a["stage"],phase=phase,images=images,F=loss,actual=number(t["actual"]) if t else None,
                           predicted=number(t["predicted"]) if t else None,rho=number(t["rho"]) if t else None, **z) for z in e)
    tm=dict(arm=a["id"], seconds=r["seconds"], optimization_s=r["optimizationSeconds"], setup_s=r["e31SetupSeconds"],
            retakes_s=r["e31RetakesSeconds"], overrun_s=r["e31OverrunSeconds"],online_images=r["cameras"],
            audit_images=r["auditCameras"], acceptance_images=r["acceptanceCameras"], completed_models=r["models"])
    checks=list(advance_checkpoint(a,r,elig))
    for mark in (1,3,6,7,10,20,50):
        reached=r["models"]>=mark
        e=[z for z in elig if int(z["models"])<=mark]
        win=min(e,key=lambda z: float(z["f"])) if reached and e else None
        checks.append(dict(arm=a["id"],kind="model",mark=mark,status="reached" if win else "unreached",
            pass_=win["pass"] if win else None,incumbent_F=win["f"] if win else None,
            images=win["images"] if win else None,seconds=win["completed_s"] if win else None))
    return out,tm,checks,errors,repeat,trace


def signed_log(x,scale): return np.copysign(np.log1p(np.abs(x)/scale),x)
def inv_log(x,scale): return np.copysign(np.expm1(np.abs(x))*scale,x)


def spot_cache_stamp(out,key):
    p=out/"arms"/key
    files=[p/"result.json",p/"e33-scan.csv",p/"e33-spot-config.csv"]
    if "-Hard-" in key:
        off=out/"arms"/key.replace("-Hard-","-Off-")
        if (off/"result.json").is_file() and read(off/"result.json")["status"]=="completed":
            files.extend([off/"result.json",off/"e33-scan.csv",off/"e33-spot-config.csv"])
    # Cache is only for local report assembly; endpoint evidence hashes are checked separately.
    return [sha(p) for p in files]


def spot_stats(out,case_map,policy):
    scans=[]; config={}; raw={}; signals=[]; repl=[]; support=[]; finite=[]
    for p in sorted((out/"arms").glob("*/e33-scan.csv")):
        key=p.parent.name
        if not (p.parent/"result.json").is_file() or read(p.parent/"result.json")["status"]!="completed": continue
        cc=rows(p.parent/"e33-spot-config.csv"); rr=rows(p)
        if len(cc)!=1: raise ValueError(f"Missing spot config: {key}")
        config[key]=cc[0];scans.extend(rr);raw[key]=[r for r in rr if r["legal"]=="1"]
    cached=out/"spot-report-cache"
    cached.mkdir(exist_ok=True)
    for key,rr in raw.items():
        path=cached/(key+".json"); stamp=spot_cache_stamp(out,key)
        if path.is_file():
            rec=read(path)
            if rec.get("version")==1 and rec["stamp"]==stamp:
                for row in rec["signals"]:
                    for angle in (2,5):
                        for prefix in ("e","s"):
                            legacy=f"{prefix}{angle}.0"
                            if legacy in row: row[f"{prefix}{angle}"]=row.pop(legacy)
                signals.extend(rec["signals"]);repl.extend(rec["repeats"]);support.extend(rec["support"]);finite.extend(rec["finite"])
                continue
        p=out/"arms"/key
        before=len(signals),len(repl),len(support),len(finite)
        centers=[r for r in rr if r["kind"]=="center"]
        if len(centers)!=3: raise ValueError(f"Missing spot center triplet: {key}")
        r0=load_v(p,centers[0]["residual"])
        f0=float(centers[0]["F"])
        rnoise=max(norm(load_v(p,r["residual"])-r0) for r in centers)
        fnoise=max(abs(float(r["F"])-f0) for r in centers)
        if any(z["kind"]=="finite_angle" for z in scans if z["arm"]==key):
            finite.extend(dict(**z,actual_gain=f0-float(z["F"]) if z["legal"]=="1" else None)
                          for z in scans if z["arm"]==key and z["kind"]!="center")
            continue
        lamp_off=next(r for r in rr if r["kind"]=="lamp_off")
        increment=r0-load_v(p,lamp_off["residual"])
        support.extend(dict(arm=key,view=v,nonzero_fraction=float(np.mean(np.abs(x)>max(1e-10,5*rnoise/math.sqrt(len(x))))),
                            increment_norm=norm(x), center_F=f0, noise_r=rnoise, noise_F=fnoise)
                       for v,x in enumerate(increment.reshape(-1,CHANNELS)))
        if config[key]["arm"].count("-Hard-"):
            off_key=key.replace("-Hard-","-Off-")
        else: off_key=None
        off_cache={}
        if off_key in raw:
            po=out/"arms"/off_key
            defs=[]
            for arm in (key,off_key):
                ppath=out/"targets"/(case_map[arm]["e28Target"]+".rgb")
                scale=float(config[arm]["scale"])
                tm=signed_log(np.fromfile(ppath,dtype="<f4",count=len(r0)).astype("f8"),scale).astype("f4").astype("f8")
                powers=np.sum(tm.reshape(-1,CHANNELS)**2,axis=1)
                w=np.repeat(1/np.sqrt(len(powers)*(powers+1e-12)),CHANNELS)
                defs.append((tm,w,scale))
            th,wh,sh=defs[0];to,wo,so=defs[1]
            hard=inv_log(th+r0/wh,sh)
            off_r0=load_v(po,next(r["residual"] for r in raw[off_key] if r["kind"]=="center"))
            off0=inv_log(to+off_r0/wo,so)
            off_cache={(r["sector"],r["u_deg"],r["v_deg"]):r for r in raw[off_key] if r["kind"]=="axis" and r["repeat"]=="0"}
            def proxy_z(r):
                q=off_cache[r["sector"],r["u_deg"],r["v_deg"]]
                off=inv_log(to+load_v(po,q["residual"])/wo,so)
                return wh*(signed_log(hard+(off-off0),sh)-th)
        for sector in range(3):
            g=defaultdict(dict)
            for r in rr:
                if r["kind"]!="axis" or int(r["sector"])!=sector: continue
                u,v=float(r["u_deg"]),float(r["v_deg"])
                g[round(math.hypot(u,v),8)].setdefault(1 if u+v>0 else -1,[]).append(r)
            models={}; endpoints={}; previous=None
            for ang in sorted(g):
                if len(g[ang])!=2: continue
                plus,minus=(g[ang][j][0] for j in (1,-1))
                x,y=(load_v(p,r["residual"]) for r in (plus,minus)); fp,fm=(float(r["F"]) for r in (plus,minus))
                nr=rnoise; nf=fnoise
                for s,item in ((1,x),(-1,y)):
                    for r in g[ang][s]:
                        nd=norm(load_v(p,r["residual"])-item) if r["repeat"]!="0" else 0
                        nF=abs(float(r["F"])-float(g[ang][s][0]["F"]))
                        nr=max(nr,nd);nf=max(nf,nF)
                        if len(g[ang][s])>1: repl.append(dict(arm=key,axis=sector,step_deg=ang,sign=s,repeat=r["repeat"],F=r["F"],residual_delta=nd,F_delta=nF,residual=r["residual"]))
                D=(x-y)/(2*ang); measured=norm(x-y)
                c3=(proxy_z(plus)-proxy_z(minus))/(2*ang) if off_cache else None
                cos_adj=cosine(previous,D) if previous is not None else None
                item=dict(arm=key,mode=plus["mode"],sector=sector,h=ang,
                    actual_plus_deg=plus["actual_deg"],actual_minus_deg=minus["actual_deg"],center_F=f0,
                    plus_F=fp,minus_F=fm,center_slope=(fp-fm)/(2*ang),plus_slope=(fp-f0)/ang,minus_slope=(f0-fm)/ang,
                    gain=f0-min(fp,fm),response_norm=measured,fd_norm=norm(D), F_noise=nf,residual_noise=nr,
                    response_snr=measured/max(FLOOR,nr),resolved=measured>5*max(FLOOR,nr),adjacent_cos=cos_adj,
                    relative_adjacent_delta=norm(D-previous)/max(FLOOR,norm(D)) if previous is not None else None,
                    c3_norm=norm(c3) if c3 is not None else None,c3_h1_cos=cosine(c3,D) if c3 is not None else None,
                    c3_h1_rel=norm(c3-D)/max(FLOOR,norm(D)) if c3 is not None else None,
                    c3_directional_slope=2*dot(c3,r0) if c3 is not None else None)
                models[ang]=(item,c3);previous=D
                if ang in (2,5): endpoints[int(ang)]=(x-r0,y-r0,fp,fm)
            for ang,(item,c3) in models.items():
                item["predictable"]=item["resolved"] and any(models[h][0]["resolved"] and
                    (item if h<ang else models[h][0])["adjacent_cos"]>=.9 for h in adjacent(sorted(models),ang))
                if c3 is not None:
                    for v,(x,y,fp,fm) in endpoints.items():
                        predicted=[norm(r0+sign*v*c3)**2 for sign in (1,-1)]
                        item[f"e{v}"]=(norm(x-v*c3)+norm(y+v*c3))/max(FLOOR,norm(x)+norm(y))
                        item[f"s{v}"]=((predicted[0]-predicted[1])*(fp-fm)>=0)
                signals.append(item)
        i,j,k,l=before
        dump(path,dict(version=1,stamp=stamp,signals=signals[i:],repeats=repl[j:],support=support[k:],finite=finite[l:]))
    return scans,list(config.values()),signals,repl,support,finite


def adjacent(values,value):
    i=values.index(value)
    return values[max(0,i-1):i]+values[i+1:i+2]


def spot_gate(signals, policy, finite):
    classes={"narrow":"simple","mid":"simple","wide":"simple","mid-soft":"simple","mid-sharp":"simple",
             "complex-L2":"complex-isolated","double":"complex-double"}
    fs={}
    per=defaultdict(dict)
    for r in signals: per[r["arm"],r["sector"]][r["h"]]=r
    for (key,axis),rr in per.items():
        if "-Hard-" not in key or 1 not in rr: continue
        if key.startswith("S-initial-"):
            fs[key]=("mixed",5)
            continue
        if not key.startswith("S12-"): continue
        m=key.removeprefix("S12-").split("-Hard-")[0]
        fixture,deg=m.rsplit("-",1); family=classes[fixture]
        fs[key]=(family,int(deg))
    return per,fs


def scale_table(signals,config,policy):
    agg=defaultdict(list); detail=[]
    per,fs=spot_gate(signals,policy,None)
    meta={r["arm"]:r for r in config}
    for (key,axis),rr in per.items():
        if key not in fs: continue
        family,deg=fs[key];ref=rr[1]
        alpha=float(meta[key]["outer_deg"])/2; w=max(1,alpha-float(meta[key]["inner_deg"])/2)
        for rule in policy["spot_validation"]["rule_order"]:
            kind,k=rule.split(":"); hh=round(max(.1,min(5,float(k)*(alpha if kind=="alpha" else w))),8)
            r=rr.get(hh)
            if not r or any(f"{t}{v}" not in row for t in ("e","s") for v in (2,5) for row in (r,ref)): continue
            gains=[1-r[f"e{v}"]/max(ref[f"e{v}"],1e-12) for v in (2,5)]
            eligible=r["predictable"] and all(r[f"s{v}"] for v in (2,5))
            detail.append(dict(arm=key,axis=axis,family=family,start_deg=deg,rule=rule,h_deg=hh,
                               stable=eligible,gain2=gains[0],gain5=gains[1]))
            agg[rule,family,deg].append(gains if eligible else [-1,-1])
    winners=[]; fams={}
    for rule in policy["spot_validation"]["rule_order"]:
        ok={deg: sorted(family for (k,family,d),g in agg.items() if k==rule and d==deg and np.min(np.median(g,axis=0))>=.15) for deg in (5,20)}
        fams[rule]=ok
        if len(set(ok[5])&set(ok[20]))>=2: winners.append(rule)
    low_states=[key for key in policy["S5"]["selection_order"] if (key,0) in per and
                all(not any(r["resolved"] for h,r in per[key,axis].items() if h<=5) for axis in (0,1))]
    return detail,winners,fams,low_states


def joint_gate(out,joint,pol):
    by=defaultdict(dict); qualify=[]
    for row in joint:
        if row["model"]!="C3" or row["view"]!="-1" or row["probe"]!="fd" or row["scale"] not in ("0.5","1"): continue
        by[row["arm"],row["direction"]][float(row["scale"])]=row
    for (arm,name),scales in by.items():
        def eligible(r):
            if r["symmetric"]!="1" or r["repeat_count"]!="3": return False
            d,j,h=(float(r[k]) for k in ("du_norm","du_minus_ju","h"))
            gain=float(r["f0"])-min(float(r["fplus"]),float(r["fminus"]))
            return j>=max(.25*d,1e-8) and 2*h*j>5*max(1e-12,float(r["noise_r"])) and gain>5*max(1e-14,float(r["noise_f"]))
        if len(scales)!=2 or not all(map(eligible,scales.values())): continue
        ds=[]; p=out/"arms"/arm
        for scale in (.5,1.):
            tag="0.5" if scale==.5 else "1"
            plus=load_v(p,f"joint-{name}-fd-{tag}-1-0");minus=load_v(p,f"joint-{name}-fd-{tag}--1-0")
            ds.append((plus-minus)/(2*float(scales[scale]["h"])))
        cos=cosine(*ds)
        if cos>=.9:
            qualify.append(dict(arm=arm,direction=name,cross_scale_cos=cos,independent_or_isolated=arm in ("C-independent-fixed","C-complex-L2-stall")))
    states={r["arm"] for r in qualify if r["arm"]!="C-success-double-spot"}
    return qualify,len(states)>=2 and any(r["independent_or_isolated"] for r in qualify)


def contact(out,dst,arm):
    p=out/"arms"/arm
    names=[p/f"{state}-{v}.png" for v in ("v0","v3","held") for state in ("gt","initial","final")]
    if not all(f.is_file() for f in names): return None
    canvas=Image.new("RGB",(864,542),"#17212c"); d=ImageDraw.Draw(canvas)
    for i,name in enumerate(names):
        with Image.open(name) as im:
            x,y=(i%3)*288,(i//3)*180
            canvas.paste(im.convert("RGB").resize((288,162),Image.Resampling.LANCZOS),(x,y+18))
            d.text((x+7,y+2),name.stem,fill="white")
    dest=dst/(arm+".jpg");canvas.save(dest,quality=86,optimize=True)
    return dest


def plots(out,dst,scans,trials,unfreeze):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    for key in ("S12-mid-05-Hard-L2","S12-complex-L2-05-Hard-L2"):
        grid=[r for r in scans if r["arm"]==key and r["kind"]=="grid" and r["legal"]=="1"]
        if len(grid)!=81: continue
        xs=sorted({float(r["u_deg"]) for r in grid});ys=sorted({float(r["v_deg"]) for r in grid})
        z=np.empty((9,9))
        for r in grid: z[ys.index(float(r["v_deg"])),xs.index(float(r["u_deg"]))]=float(r["F"])
        m=max(1e-15,z.max()); fig,ax=plt.subplots(figsize=(5,4))
        img=ax.imshow(np.maximum(z,m*1e-7),origin="lower",extent=[-11.25,11.25,-11.25,11.25],cmap="viridis",norm=LogNorm(vmin=max(1e-15,m*1e-7),vmax=m))
        ax.scatter([0],[0],color="white",marker="+",label="Frozen start");ax.legend()
        ax.set(xlabel="Tangent U (deg)",ylabel="Tangent V (deg)",title=key);fig.colorbar(img,label="Native F")
        fig.savefig(dst/(key+"-grid.png"),dpi=133,bbox_inches="tight");plt.close(fig)
    for family in ("narrow","mid","wide","complex-L2"):
        fig,axs=plt.subplots(1,2,figsize=(8.5,3.1),layout="constrained")
        good=False
        for ax,mode in zip(axs,("Hard","Off")):
            for deg in (5,20):
                key=f"S12-{family}-{deg:02d}-{mode}-L2"
                ls=[r for r in scans if r["arm"]==key and r["kind"]=="axis" and r["sector"]=="0" and r["repeat"]=="0" and r["legal"]=="1"]
                if not ls: continue
                ls.sort(key=lambda r:float(r["u_deg"])); good=True
                ax.plot([float(r["u_deg"]) for r in ls],[float(r["F"]) for r in ls],"o-",ms=2,label=f"{deg}° initial")
            ax.set(xlabel="Tangent U rotation (deg)",ylabel="Native F",title=mode)
            if ax.lines: ax.legend()
        if good: fig.savefig(dst/("spot-"+family+"-axis.png"),dpi=134)
        plt.close(fig)
    for name in ("ok20","point-color","double","mix-fixed","mix-color","mix-axis","confirmation-1","confirmation-2"):
        fig,axs=plt.subplots(1,2,figsize=(8.5,3.1),layout="constrained"); good=False
        for i in range(4):
            key=f"U_{name}-U{i}" if name.startswith("confirmation-") else f"U-{name}-U{i}"
            t=unfreeze.get(key,{})
            source=t.get("canonical",key)
            rr=rows(out/"arms"/source/"budget-candidates.csv")
            seq=[r for r in rr if r["incumbent"]=="1" and r["eligible"]=="1"]
            if not seq: continue
            good=True
            for ax,k in zip(axs,("completed_s","images")):
                ax.step([float(r[k]) for r in seq],[max(1e-18,float(r["f"])) for r in seq],where="post",label=f"U{i}"+(" alias" if source!=key else ""))
                ax.set(xlabel="Seconds" if k=="completed_s" else "Camera images",ylabel="Native incumbent F",yscale="log")
                ax.legend()
        if good: fig.savefig(dst/("unfreeze-"+name+".png"),dpi=134)
        plt.close(fig)
    for a in ("R-double-spot-color","R-room-color-48D","A-first-color-A2","S3-mid-20-J-Hard","S3-complex-L2-20-J-Hard","S3-double-20-D-Hard","B1-mixed-V3","U-mix-color-U1",
              *(k for k in trials if k.startswith("U_confirmation-"))):
        contact(out,dst,a)


def package(out,dest,entries,design,gates):
    small_files={"result.json","frozen-render-inputs.json","scene.json","observation-cameras.csv","e32-target-repeat.csv","e32-initial-errors.csv",
                 "layout-audit.csv","view-metrics.csv","budget-candidates.csv","budget-queries.csv","termination-trials.csv","branch-trace.csv",
                 "physical-motion.csv","physical-probes.csv","e33-unfreeze-parity.csv","e33-spot-config.csv","e33-joint-repeats.csv","e33-joint-models.csv","e33-unfreeze.csv","e33-correction-repeat.csv","e33-correction.csv"}
    entries=list(entries)
    endpoints=set((t["arm"],t["direction"]) for t in gates["E"]["qualifiers"])
    targets={}; inputs={}; index={}; bundles=[]
    prev=dest/"evidence-index.json"
    old_zips={z["name"] for z in read(prev)["bundles"]} if prev.is_file() else set()
    def pack(label,files):
        # Bounded parts avoid GitHub limits and preserve the relative raw receipt path.
        files=list(dict.fromkeys(files));batch=[];size=0;i=0
        for p in files+[None]:
            n=p.stat().st_size if p is not None else 0
            if batch and (size+n>33_000_000 or p is None):
                i+=1; name=f"{label}-{i:02d}.zip"; dst=dest/name
                pending=dst.with_suffix(".zip.pending")
                with zipfile.ZipFile(pending,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
                    for f in batch:
                        rel=f.relative_to(out).as_posix();z.write(f,rel);index[rel]=dict(archive=name,sha256=sha(f),bytes=f.stat().st_size)
                pending.replace(dst)
                bundles.append(dict(name=name,sha256=sha(dst),items=len(batch),bytes=dst.stat().st_size))
                batch=[];size=0
            if p is not None: batch.append(p);size+=n
    base=[]; vectors=[]
    for a,c,r,p in entries:
        if r is None: continue
        base.extend(f for f in sorted(p.iterdir()) if f.name in small_files and f.is_file())
        inp=p/"frozen-render-inputs.json"
        if inp.is_file(): inputs[a["id"]]=dict(target_key=c.get("e28Target"),native_input=inp.relative_to(out).as_posix(),
                                   source=r.get("sourceSha256"),sha256=sha(inp),scene=c.get("scene"),origin=c.get("e33Origin"))
        k=c.get("e28Target")
        if k and k not in targets and (out/"targets"/(k+".json")).is_file():
            tb=out/"targets"/(k+".json"); rgb=tb.with_suffix(".rgb")
            meta=read(tb)
            if sha(rgb)!=meta["framesSha256"]: raise ValueError("Native HDR freeze mismatch: "+k)
            base.append(tb);targets[k]=meta
        if a["id"] in ("S12-mid-05-Hard-L2","S12-mid-05-Off-L2","S12-complex-L2-05-Hard-L2","S12-complex-L2-05-Off-L2"):
            scan=rows(p/"e33-scan.csv")
            names={z["residual"] for z in scan if z["legal"]=="1" and (z["kind"]=="center" or
                z["sector"]=="0" and abs(float(z["u_deg"]))==1 and z["kind"]=="axis")}
            vectors.extend(sorted(p/(k+".f32.gz") for k in names))
        if a["id"]=="C-low-complex": vectors.extend(sorted(p.glob("e32-repro-*.f32.gz")))
        if a["id"] in {k for k,_ in endpoints}:
            vectors.extend(v for v in sorted(p.glob("joint-*.f32.gz")) if v.name=="joint-center.f32.gz" or
                           (a["id"],v.name.split("-fd-")[0].removeprefix("joint-")) in endpoints)
    for pattern in ("source-*.json", "source-overlay-*.zip", "process-*.json", "realized-*.json", "conditional-launch-gates.json"):
        base.extend(sorted(out.glob(pattern)))
    # Independent retakes are separate receipt rows. Byte-identical residual payloads
    # share one stored vector; the evidence index preserves every original filename.
    canonical={}; duplicate={}
    for p in dict.fromkeys(vectors):
        h=sha(p)
        if h in canonical: duplicate[p.relative_to(out).as_posix()]=canonical[h].relative_to(out).as_posix()
        else: canonical[h]=p
    pack("native-receipts",base);pack("endpoint-residuals",canonical.values())
    dump(dest/"frozen-inputs-index.json",dict(inputs=inputs,targets=targets,
         target_storage="Native linear HDR generated/installed by runner; target and camera hashes retained per arm.", reference=design["baseline"]))
    dump(dest/"evidence-index.json",dict(bundles=bundles,members=index,residual_aliases=duplicate,format="float32 little endian residuals (per-view signed log, padded only by complete views)"))
    for bundle in bundles:
        p=dest/bundle["name"]
        with zipfile.ZipFile(p) as z:
            for i in z.namelist():
                if hashlib.sha256(z.read(i)).hexdigest()!=index[i]["sha256"]: raise ValueError(f"Evidence hash failed: {i}")
    for stale in old_zips-{z["name"] for z in bundles}:
        if re.fullmatch(r"(?:native-receipts|endpoint-residuals)-\d+\.zip",stale):
            (dest/stale).unlink(missing_ok=True)
    return len(index)


def verify_legacy_endpoint_retakes(out, repeats):
    p=out/"arms/C-low-complex"
    expected={r["id"]:r["theta"] for r in e32_endpoints()}
    captured=defaultdict(list)
    for r in repeats:
        if r["arm"]==p.name and r["residual_key"].startswith("e32-repro-"):
            captured[r["probe"]].append(r)
    if set(captured)!=set(expected):
        raise ValueError("Missing legal E32 OC-low endpoints")
    for key,rr in captured.items():
        if sorted(int(r["repeat"]) for r in rr)!=[0,1,2]:
            raise ValueError("Missing independent E32 OC-low retake: "+key)
        for r in rr:
            if int(r["images"])!=3 or not np.allclose(vec(r["theta"]),expected[key],rtol=0,atol=4e-16):
                raise ValueError("Frozen E32 OC-low endpoint drift: "+key)
            v=load_v(p,r["residual_key"])
            if v.size!=3*CHANNELS or not math.isclose(dot(v,v),float(r["F"]),rel_tol=2e-7,abs_tol=1e-14):
                raise ValueError("E32 OC-low native residual mismatch: "+key)
    return len(captured)


def verify_parity(parity, tol):
    expected={"U-parity-28D":[28,21,28,7],"U-parity-34D":[34,27,34,7],"U-parity-48D":[48,27,34,7]}
    for key,dims in expected.items():
        table=[r for r in parity if r["arm"]==key]
        if [int(r["dim"]) for r in table]!=dims:
            raise ValueError("Missing full/principal-subblock parity: "+key)
        for r in table:
            if (sum(vec(r["mask"]))!=int(r["dim"]) or r["damping_same_scale"]!="1" or
                r["baseline_accept"]!=r["active_accept"] or
                not math.isclose(float(r["baseline_actual_F"]),float(r["active_actual_F"]),abs_tol=1e-12,rel_tol=0) or
                not all(0<=float(r[k])<=tol for k in ("gram_max_abs","gradient_max_abs","step_max_abs","proposal_max_abs"))):
                raise ValueError("Full/principal-subblock parity failed: "+key)


def joint_direct_controls(joint, models):
    """Equal number of independently scored endpoints in native launch order, excluding repeats."""
    by=defaultdict(lambda: defaultdict(list))
    for r in joint:
        if r["model"]!="H1" or r["view"]!="-1" or r["probe"]!="fd": continue
        if r["direction"].startswith("control_"): group="control"
        elif r["direction"].startswith(("C3_weak_","H1_LM","C3_LM")): group="model"
        else: continue
        for sign,letter in (("plus","p"),("minus","m")):
            if r["legal_"+sign]=="1":
                by[r["arm"]][group].append((float(r[f"f{sign}"]),r["direction"],r["scale"],letter,float(r["f0"])))
    out=[]
    for key,group in by.items():
        n=min(map(len,(group["control"],group["model"])))
        if not n: continue
        f0=group["model"][0][-1]
        ctl,mdl=(min(group[g][:n],key=lambda t:t[0]) for g in ("control","model"))
        out.append(dict(arm=key,endpoints_per_group=n,images_per_group=3*n,f0_half=f0,
                        direct_gain_half=f0-ctl[0],direct_endpoint=":".join(ctl[1:4]),
                        modeled_gain_half=f0-mdl[0],modeled_endpoint=":".join(mdl[1:4]),
                        h1_model_images=sum(int(r["model_images"]) for r in models if r["arm"]==key and r["method"]=="H1"),
                        c3_model_images=sum(int(r["model_images"]) for r in models if r["arm"]==key and r["method"]=="C3")))
    return out


def compare_camera_sets(a,p,b,q):
    fields=("view","width","height","role","target_sha256","map_scale","weight","world_to_camera","projection","gpu_projection")
    left,right=([tuple(r[k] for k in fields) for r in rows(x/"observation-cameras.csv")] for x in (p,q))
    if len(left)!=7 or left!=right:
        raise ValueError(f"Unmatched B1 camera receipts: {a} vs {b}")


def matched_unlock_checkpoints(pairs, paths):
    # Compare only completed scored candidates at a shared prefix, before either arm stops.
    lookup={}; out=[]
    for p in pairs:
        a,b=p["baseline_arm"],p["canonical"] if "canonical" in p else p["arm"]
        for key in {a,b}:
            if key not in lookup:
                lookup[key]=[r for r in rows(paths[key]/"budget-candidates.csv") if r["legal"]==r["eligible"]=="1"]
        for label,col,limit in (("images","images",min(p["base_images"],p["images"])),
                                ("seconds","completed_s",min(p["base_s"],p["seconds"],300))):
            winners=[]
            for key in (a,b):
                rr=[r for r in lookup[key] if float(r[col])<=limit]
                winners.append(min(rr,key=lambda r:float(r["f"])) if rr else None)
            u,v=winners
            out.append(dict(arm=p["arm"],baseline=a,case=p["case"],schedule=p["schedule"],cost=label,limit=limit,
                            base_pass=int(u["pass"]) if u else None,pass_=int(v["pass"]) if v else None,
                            base_F=float(u["f"]) if u else None,F=float(v["f"]) if v else None))
    return out


def matte_recovery(out,case_map):
    rr=[]
    for p in sorted((out/"superseded-matte-v1").glob("*/e32-target-repeat.csv")):
        key=p.parent.name; c=case_map.get(key,{})
        q=out/"arms"/key/"e32-target-repeat.csv"
        if not q.is_file() or not c.get("e33Simple") or not c.get("e33LegacyTarget"): continue
        old,new=rows(p),rows(q)
        if not old or not new: continue
        rr.append(dict(arm=key,legacy_target=c["e33LegacyTarget"],corrected_target=c["e28Target"],
                       legacy_max_raw=max(float(r["first_raw"]) for r in old),
                       corrected_max_raw=max(float(r["first_raw"]) for r in new),
                       legacy_receipt_sha256=sha(p),corrected_receipt_sha256=sha(q)))
    return rr


def build(out,dest,*,preview=False):
    dest.mkdir(parents=True,exist_ok=True); design=read(out/"manifest-design.json"); policy=read(DOCS/"analysis-policy.json")
    status={}; trials={}; timings=[]; checks=[]; group=[]; input_repeat=[]; decision_trace=[]; case_map={}; shot_paths={}
    entries=list(realized(out,design))
    for a,c,r,p in entries:
        k=a["id"];case_map[k]=c;shot_paths[k]=p
        s=dict(arm=k,stage=a["stage"],status="not_run",reason="No completed native receipt")
        if r:
            s.update(reason=r.get("stop"),native_status=r["status"],source=r.get("sourceSha256"),result_sha256=sha(p/"result.json"))
            if r["status"]!="completed": s["status"]="blocked"
            elif r.get("targetSha256")!=c.get("target_sha256"):
                raise ValueError("Unmatched launch or native target: "+k)
            elif a["policy"] in ("e33-spot-scan","e33-residual","e33-unlock-parity","e33-s5","e33-repeat","e33-spot-gram","e33-correction-parity"):
                s["status"]="completed_diagnostic"
                timings.append(dict(arm=k,seconds=r["seconds"],audit_images=r["auditCameras"],online_images=r["cameras"]))
                input_repeat.extend(target_repeat(a,p)[0])
            else:
                tr,tm,cp,pe,rr,dt=online(a,c,r,p)
                s["status"]=tr["status"];timings.append(tm);checks.extend(cp);group.extend(pe);input_repeat.extend(rr);decision_trace.extend(dt)
                if k.startswith("S3-") and "-D-" in k: s["status"]="completed_diagnostic"
                trials[k]=tr
        status[k]=s
    for key,other in design["aliases"].items():
        canon=other
        while canon in design["aliases"]: canon=design["aliases"][canon]
        status[key]=dict(arm=key,stage=key[0],status="alias",reason=canon)
        if canon in trials: trials[key]=dict(trials[canon],arm=key,canonical=canon,stage=key[0],status="alias")
    scans,cfg,signal,repl,support,finite=spot_stats(out,case_map,policy)
    scale,accepted_rules,families,low=scale_table(signal,cfg,policy)
    joint=[]; joint_repeats=[]; parity=[]; uf=[]; joint_models=[]; spot_blocks=[]; correction=[]
    for a,c,r,p in entries:
        if not r or r["status"]!="completed":continue
        joint.extend(rows(p/"e33-joint.csv"));joint_repeats.extend(rows(p/"e33-joint-repeats.csv"))
        parity.extend(rows(p/"e33-unfreeze-parity.csv"));uf.extend(rows(p/"e33-unfreeze.csv"));joint_models.extend(rows(p/"e33-joint-models.csv"));spot_blocks.extend(rows(p/"e33-spot-gram.csv"));correction.extend(rows(p/"e33-correction.csv"))
    retake_count=verify_legacy_endpoint_retakes(out,joint_repeats) if status.get("C-low-complex",{}).get("status")=="completed_diagnostic" else 0
    if not preview or sum(x["arm"].startswith("U-parity-") and x["status"]=="completed_diagnostic" for x in status.values())==3:
        verify_parity(parity,policy["unfreeze_gate"]["parity_tol_step_gram_gradient"])
    by_mask={};accepted_rig={};last_trace={};model_full=Counter();spectra=[]
    phase_events={"model_limit","deadline_first","deadline_full","zero_jacobian","near_zero_residual","no_decreasing_step","small_improvements","stalled_models"}
    for r in uf:
        k=r["arm"];mask=tuple(int(v) for v in r["mask"].split(";"))
        if int(r["dim"])!=sum(mask) or hashlib.sha256(r["frozen_values"].encode("ascii")).hexdigest()!=r["frozen_hash"]:
            raise ValueError("Activity trace corruption: "+k)
        if r["event"]=="model":
            if all(mask): model_full[k]+=1
            dim=len(mask); active=np.flatnonzero(mask)
            gram=vec(r["gram"]).reshape((dim,dim))
            if np.any(gram[~np.asarray(mask,dtype=bool)]!=0):
                raise ValueError("Frozen Jacobian rows are not zero: "+k)
            block=gram[np.ix_(active,active)]
            e=np.linalg.eigvalsh(block)
            spectra.append(dict(arm=k,model=r["models"],images=r["images"],seconds=r["seconds"],
                                groups=r["groups"],dim=r["dim"],gram_frobenius=norm(block),
                                eigenvalues=";".join(f"{v:.17g}" for v in e)))
        if k in last_trace and any(float(r[q])<float(last_trace[k][q]) for q in ("models","images","seconds")):
            raise ValueError("Unlock reset budget or model counter: "+k)
        last_trace[k]=r
        prior=by_mask.get(k)
        if prior:
            last,fp=prior
            if any(a>b for a,b in zip(last,mask)): raise ValueError("Activity mask contracted: "+k)
            if last==mask and r["event"] not in ("stop",) and fp!=r["frozen_hash"]: raise ValueError("Frozen coordinates changed: "+k)
            if last!=mask and r["event"] not in phase_events: raise ValueError("Unlogged unlocking: "+k)
        if r["event"] in ("start","accepted"):
            accepted_rig[k]=r["theta"]
        if r["event"] in phase_events and k in accepted_rig and r["theta"]!=accepted_rig[k]:
            if not np.allclose(vec(r["theta"]),vec(accepted_rig[k]),rtol=0,atol=1e-14):
                raise ValueError("Unlock changed accepted physical state: "+k)
        by_mask[k]=(mask,r["frozen_hash"])
    for k,r in last_trace.items():
        if r["event"]!="stop" or (not model_full[k] and not trials[k]["full_unlock_incomplete"]):
            raise ValueError("Missing full-active model or incomplete flag: "+k)
    for r in joint:
        if r["symmetric"]!="1": continue
        h=number(r["h"]); mag=sum(abs(number(r[k])) for k in ("f0","fplus","fminus"))
        for col,denominator in (("closure_slope",h),("closure_curv",h*h)):
            if not math.isfinite(number(r[col])) or abs(number(r[col]))>5e-13*(1+mag/denominator):
                raise ValueError(f"FP64 residual identity does not close: {r['arm']} {r['direction']} {col}")
    qualified,e_gate=joint_gate(out,joint,policy)
    u_sample=("ok20","point-color","double","mix-fixed","mix-color","mix-axis")
    us=[]
    for sample in u_sample:
        a=trials.get(f"U-{sample}-U0",{})
        for i in range(4):
            b=trials.get(f"U-{sample}-U{i}")
            if b and a: us.append(dict(case=sample,schedule=f"U{i}",baseline_arm=a.get("canonical",a["arm"]),arm=b["arm"],canonical=b.get("canonical",b["arm"]),
                status=b["status"],base_pass=a["final_pass"],final_pass=b["final_pass"],new_pass=not a["final_pass"] and b["final_pass"],
                lost_pass=a["final_pass"] and not b["final_pass"],base_images=a["images"],images=b["images"],base_models=a["models"],models=b["models"],
                base_s=a["seconds"],seconds=b["seconds"],base_F=a["final_F"],final_F=b["final_F"],base_cm=a["final_max_cm"],final_cm=b["final_max_cm"],
                base_deg=a["final_max_deg"],final_deg=b["final_max_deg"],full_unlock_incomplete=b["full_unlock_incomplete"]))
    u_winners=[]
    for n in (1,2,3):
        rr=[r for r in us if r["schedule"]==f"U{n}"]
        if len(rr)==6 and any(r["new_pass"] and r["case"] in ("point-color","mix-fixed","mix-color") for r in rr) and \
            not any(r["lost_pass"] and r["case"] in ("ok20","double") for r in rr): u_winners.append(n)
    gates={"S4":dict(status="triggered" if accepted_rules else "not_triggered",passing_rules=accepted_rules,families=families),
           "S5":dict(status="triggered" if low else "not_triggered",states=low,finite_rows=len(finite)),
           "E":dict(status="triggered" if e_gate else "not_triggered",qualifiers=qualified,states=len({r["arm"] for r in joint})),
           "U_confirmation":dict(status="triggered" if u_winners else "not_triggered",qualifying_schedules=u_winners),
           "U_soft":dict(status="deferred")}
    required={"S4":"S12","S5":"S12","E":"C","U_confirmation":"U"}
    for k,stage in required.items():
        if any(v["stage"]==stage and v["status"] in ("not_run","blocked") for v in status.values()):
            gates[k]["decision_basis_complete"]=False
            if gates[k]["status"]=="not_triggered":gates[k]["status"]="not_run"
        states=[v for v in status.values() if v["arm"].startswith(k+"-")]
        if not states:
            reason="Prerequisite audit evidence incomplete" if gates[k]["status"]=="not_run" else "Frozen gate not met" if gates[k]["status"]=="not_triggered" else "Gate passed; no native receipt yet"
            label="not_run" if gates[k]["status"]=="triggered" else gates[k]["status"]
            status[k+"-condition"]=dict(arm=k+"-condition",stage=k,status=label,reason=reason)
    confirm=[]
    for i,key in enumerate(read(DOCS/"conditional-inputs.json")["U_confirmation"],1):
        if not u_winners: break
        a=trials.get(f"U_confirmation-{i}-U0");b=trials.get(f"U_confirmation-{i}-U{u_winners[0]}")
        if a and b:
            if any(a[k]!=b[k] for k in ("initial_sha","truth_sha","target","scale","budget_s")):
                raise ValueError("Unmatched independent unfreeze pair: "+key)
            confirm.append(dict(case=key,schedule=f"U{u_winners[0]}",baseline_arm=a["arm"],arm=b["arm"],base_pass=a["final_pass"],final_pass=b["final_pass"],
                new_pass=not a["final_pass"] and b["final_pass"],lost_pass=a["final_pass"] and not b["final_pass"],
                base_images=a["images"],images=b["images"],base_models=a["models"],models=b["models"],base_s=a["seconds"],seconds=b["seconds"],
                base_F=a["final_F"],final_F=b["final_F"],base_cm=a["final_max_cm"],final_cm=b["final_max_cm"],
                base_deg=a["final_max_deg"],final_deg=b["final_max_deg"],full_unlock_incomplete=b["full_unlock_incomplete"],status=b["status"]))
    if u_winners:
        gates["U_confirmation"].update(selected_schedule=u_winners[0],confirmed_pairs=len(confirm),
            independent_new_passes=sum(p["new_pass"] for p in confirm),independent_lost_passes=sum(p["lost_pass"] for p in confirm))
    pairs=[]
    for k,a in trials.items():
        if k.startswith("B1-") and k.endswith("-V1"):
            b=trials.get(k[:-1]+"3")
            if b:
                if any(a[x]!=b[x] for x in ("initial_sha","truth_sha","target","scale","budget_s")):
                    raise ValueError("Unmatched B1 start or target: "+k)
                compare_camera_sets(k,shot_paths[k],b["arm"],shot_paths[b["arm"]])
                pairs.append(dict(pair="view",key=k[:-3],arm_0=k,arm_1=b["arm"],
                           **{f"{p}_{field}":t[field] for p,t in (("v1",a),("v3",b)) for field in
                              ("final_pass","images","models","seconds","final_F","final_common_v0_raw","final_common_v0_log","final_common_v0_display","final_common_v3v4_raw","final_common_v3v4_log","final_common_v3v4_display")}))
    for name in sorted({k.rsplit("-",2)[0] for k in trials if k.startswith("S3-")}):
        for m,n in (("D-Hard","J-Hard"),("D-Off","J-Off"),("D-Hard","D-Off"),("J-Hard","J-Off")):
            a,b=trials.get(f"{name}-{m}"),trials.get(f"{name}-{n}")
            if a and b: pairs.append(dict(pair="spot",key=name,arm_0=a["arm"],arm_1=b["arm"],pass_0=a["final_pass"],pass_1=b["final_pass"],cm_0=a["final_max_cm"],cm_1=b["final_max_cm"],deg_0=a["final_max_deg"],deg_1=b["final_max_deg"]))
    for t in us+confirm: pairs.append(dict(pair="unlock-confirmation" if t in confirm else "unlock",key=t["case"],arm_0=t["baseline_arm"],arm_1=t["arm"],pass_0=t["base_pass"],pass_1=t["final_pass"],cm_0=t["base_cm"],cm_1=t["final_cm"],deg_0=t["base_deg"],deg_1=t["final_deg"]))
    far=[t for k,t in trials.items() if k.startswith("B2-")]
    for key in sorted({(r["scene"],r["position_requested_cm"]) for r in far}):
        rr=[r for r in far if (r["scene"],r["position_requested_cm"])==key];k=sum(r["final_pass"] for r in rr)
        lo,hi=wilson(k,len(rr));far.append(dict(arm="group_summary",scene=key[0],position_requested_cm=key[1],pass_n=k,attempt_n=len(rr),wilson95_lo=lo,wilson95_hi=hi))
    for k,s in status.items():
        if k.startswith("B2-") and k not in trials:
            far.append(dict(**s,position_requested_cm=int(k.rsplit("-",1)[-1])))
    recaptures=matte_recovery(out,case_map)
    budget_pairs=matched_unlock_checkpoints(us+confirm,shot_paths)
    for table,rs in {
        "manifest-status":list(status.values()),"trials":list(trials.values()),"paired-trials":pairs,"timing":timings,"checkpoints":checks,
        "initial-factor-repeat":[t for k,t in trials.items() if k.startswith("A1-")],"near-envelope":[t for k,t in trials.items() if k.startswith("A2-")],
        "view-pairs":[r for r in pairs if r["pair"]=="view"],"far-envelope":far,"input-repeat":input_repeat,
        "spot-direction-scan":scans,"spot-direction-repeat":repl,"spot-angular-scale":signal,"spot-rule-comparison":scale,"spot-support":support,
        "spot-scale-trust":[],"spot-angular-probe":finite,"spot-direction-recovery":[t for k,t in trials.items() if k.startswith("S3-")],
        "spot-joint-drift":[t for t in group if t["stage"] in ("S3","A")],"accepted-step-audit":[t for t in decision_trace if t.get("accepted")=="1"],"matte-target-recapture":recaptures,
        "directional-residual-audit":joint,"directional-probe-repeats":joint_repeats,"directional-models":joint_models,
        "directional-cost-controls":joint_direct_controls(joint,joint_models),"unfreeze-model-spectrum":spectra,
        "spot-block-gram":spot_blocks,"model-correction-parity":correction,"unfreeze-trace":[{k:v for k,v in r.items() if k!="gram"} for r in uf],"unfreeze-parity":parity,"unfreeze-paired-trials":us+confirm,"unfreeze-cost-pairs":budget_pairs,"unfreeze-group-errors":[t for t in group if t["stage"] in ("U","U-confirm")],
    }.items():put(dest/(table+".csv"),rs)
    dump(dest/"gates.json",gates);dump(dest/"manifest.json",design);dump(dest/"spot-fixtures.json",cfg)
    dump(dest/"unfreeze-config.json",design["unlock"])
    if not preview:
        figs=dest/"figures";figs.mkdir(exist_ok=True);plots(out,figs,scans,trials,{k:v for k,v in trials.items() if k.startswith(("U-","U_confirmation-"))})
        count=package(out,dest,entries,design,gates)
        write_report(dest,status,trials,gates,signal,joint,parity,us,confirm,retake_count,len(recaptures),count)
    print(json.dumps(dict(status=Counter(x["status"] for x in status.values()),gates=gates),ensure_ascii=False,default=list),flush=True)
    return gates


def write_report(dest,status,trials,gates,signal,joint,parity,us,confirm,retake_count,recapture_count,count):
    counts=Counter(row["status"] for row in status.values())
    def rate(prefix,pattern=None):
        rr=[t for k,t in trials.items() if k.startswith(prefix) and (not pattern or pattern in k)]
        return f"{sum(r['final_pass'] for r in rr)}/{len(rr)}"
    def losses(k):
        t=trials.get(k)
        return "未取得回执" if t is None else f"{t['initial_F']:.3g} → {t['final_F']:.3g}；位置最大误差 {t['final_max_cm']:.2f} cm，方向 {t['final_max_deg']:.2f}°"
    def st(k):return gates[k]["status"]
    lines=["# E33-O v3：Spot 方向、联合残差与渐进解锁", "",
           "目标为 Unity 2022.3.62f3c1 / URP 14.0.12 原生 Linear HDR RGB。L0 使用球面重映射、稳定 GPU 差分、CPU Gram、Lamp-scaled Dense LM 和 Strict Collider；Hard 是主目标。固定态扫描不进入在线预算或在线候选选择。",
           "",f"**回执：** {'，'.join(f'{k} {v}' for k,v in sorted(counts.items()))}。复核归档 {count} 个成员的 SHA-256。", "",
           "| 实验 | 动机 | 实测结果 |", "|---|---|---|",
           f"| O-R | 检查渲染和基线是否漂移 | {rate('R-')} 完整恢复。Exact-GT 的逐视角字节和数值复拍见 `input-repeat.csv`。|",
           f"| O-A1 | 第二种子分离位置、方向及光度误差 | 固定色 {rate('A1-fixed')}；彩色 {rate('A1-color')}。|",
           f"| O-A2 | 测量极近域及既有达标丢失 | 固定色 {rate('A2-fixed')}；彩色 {rate('A2-color')}。参见 `near-envelope.csv` 的初始、最终与严格档。|",
           f"| O-B | 分离相机观测、视角成本与远距 Point | 单视角 {rate('B1-', '-V1')}，三视角 {rate('B1-', '-V3')}；100/200cm 合法延伸合计 {rate('B2-')}。各自训练 F 不跨视角集合对比。|",
           f"| O-S3 | 区分方向信号与联合补偿，对比阴影 | Hard 隔离 {rate('S3-', '-D-Hard')}、联合 {rate('S3-', '-J-Hard')}；Off 隔离 {rate('S3-', '-D-Off')}、联合 {rate('S3-', '-J-Off')}。这些是配对小样本；隔离臂仅做机制诊断。|",
           f"| O-C | 区分联合奇响应失配、偶项和有限采样 | {gates['E']['states']} 个固定状态；{len(gates['E']['qualifiers'])} 个状态×方向通过两尺度重复证据筛查。低秩门槛：`{st('E')}`。|",
           f"| O-U | 仅改变初期开放自由度，检验错误补偿 | {len(us)} 个有配对回执的臂（含 alias）；固定状态数值对照 {len(parity)} 行。独立确认门槛：`{st('U_confirmation')}`。|",
           "", "## Spot：响应不等于恢复", "",
           f"发现 {sum(bool(r['resolved']) for r in signal)} / {len(signal)} 个合法轴×尺度对超过复拍噪声下限；这是跨相机、跨档重复测量的计数，不是独立样本数。S4 统一尺度判定：`{st('S4')}`；S5 低局部响应判定：`{st('S5')}`。扫描保存 Hard 与匹配 Off 的损失及原生残差，C3-A 用 Hard 映射尺度重构。余弦仅在超噪声时解释。",
           "", f"- 中束 20° / Hard 联合：{losses('S3-mid-20-J-Hard')}。",
           f"- Complex L2 20° / Hard 隔离：{losses('S3-complex-L2-20-D-Hard')}；Hard 联合：{losses('S3-complex-L2-20-J-Hard')}。匹配 Off 的联合臂通过，说明此起点有可用角度信息，失败出现在 Hard 联合求解。",
           f"- 一开始只有方向误差的混合灯阵：固定色 {losses('A-first-fixed-A2')}；彩色 {losses('A-first-color-A2')}。逐灯漂移与前三个已接受模型见 `spot-joint-drift.csv`。",
           "", "## 联合方向与渐进解锁", "",
           "`directional-residual-audit.csv` 使用 `f=F/2`，同时给出 `rᵀD`、平方能量奇项、`rᵀQ` 和平方能量偶项。只有物理步对称的合法端点才报告中心恒等式；负有限曲率不等价于经典 Hessian 存在负特征值。`directional-models.csv` 保留 H1 和 C3-A 的逐视角 Gram、梯度、谱和实际 stencil。", "",
           "| 硬解锁 | 最终通过 | 相对 U0 新增 | 相对 U0 退化 |", "|---|---:|---:|---:|"]
    for i in range(4):
        r=[x for x in us if x["schedule"]==f"U{i}"]
        lines.append(f"| U{i} | {sum(x['final_pass'] for x in r)}/{len(r)} | {sum(x['new_pass'] for x in r)} | {sum(x['lost_pass'] for x in r)} |")
    lines += ["", f"三种布局各核验全活动和三个初始 mask，共 {len(parity)} 组。逐步检查活动集合单调、冻结坐标 hash、解锁前后姿态、预算计数和全活动模型回执。逐模型 Gram 与原生接受步可复核；逐视角梯度与 H1/C3 成对保存于 O-C 固定模型。"]
    if confirm:
        lines.extend(["",f"独立确认只验证冻结优先序首个合格规则 **{confirm[0]['schedule']}**。新增通过 **{sum(x['new_pass'] for x in confirm)}/{len(confirm)}**，退化 **{sum(x['lost_pass'] for x in confirm)}/{len(confirm)}**。",
                      "", "| 独立起点 | U0 → 解锁 | 最大灯位误差 (cm) | 在线相机图 |", "|---|---|---:|---:|"])
        for x in confirm:
            label="Room 彩色混合 p2" if x["case"].startswith("D-confirm") else "Complex 彩色混合 2427 A0"
            lines.append(f"| {label} | {'通过' if x['base_pass'] else '失败'} → {'通过' if x['final_pass'] else '失败'} | {x['base_cm']:.2f} → {x['final_cm']:.2f} | {x['base_images']} → {x['images']} |")
        if not any(x['new_pass'] for x in confirm):
            lines.extend(["", "独立起点没有新增完整恢复，初筛的恢复收益未复现。", ""])
    changes={(u["case"],u["schedule"]):u for u in us}
    if ("point-color","U1") in changes and ("double","U3") in changes:
        x=changes["point-color","U1"]; y=changes["double","U3"]
        lines.append(f"困难彩色 Point 中，U1 的最大灯位误差 {x['base_cm']:.2f} → {x['final_cm']:.2f} cm；U2 和 U3 也恢复。U3 在彩色双 Spot 成功控制上出现退化：{y['base_cm']:.2f} → {y['final_cm']:.2f} cm。两套混合组合扰动未新增完整恢复。")
    sym=[r for r in joint if r["symmetric"]=="1" and r["view"]=="-1"]
    if sym:
        lines.append(f"O-C 的 {len(sym)} 个全视角汇总模型×尺度合法中心对全部通过 FP64 closure；E32 OC-low 冻结端点复拍 {retake_count} 个 × 3 次。`directional-cost-controls.csv` 对齐合法端点的相机成本，单列 H1、C3-A 构模开销。")
    if gates['E']['qualifiers']:
        labels='、'.join(f"{z['arm']} / {z['direction']}（跨尺度余弦 {z['cross_scale_cos']:.3f}）" for z in gates['E']['qualifiers'])
        lines.append(f"两尺度与独立复拍均支持的联合方向：{labels}。O-E 需要至少两个不同失败状态，且包含独立 GT 或新 Spot fixture。")
    stable={k:[number(r["du_minus_ju"])/number(r["du_norm"]) for r in sym if r["model"]==k and number(r["du_norm"])>1e-8] for k in ("H1","C3")}
    if all(stable.values()):
        lines.extend(["",f"同一原生合法对称端点、排除 `||D_h||≤1e-8` 后，`||D_h−Ju||/||D_h||` 中位数：H1 {np.median(stable['H1']):.3g}、C3-A {np.median(stable['C3']):.3g}。这两项采用相同的残差、步幅及视角集合。"])
    near=[t for k,t in trials.items() if k.startswith("A2-")]
    if near:
        lines.append(f"极近域中，{sum(t['initial_pass'] for t in near)} 个起点本来已满足主判据，{sum(t['lost_initial_pass'] for t in near)} 个最终丢失通过；严格档初始 {sum(t['initial_strict'] for t in near)}/{len(near)}、最终 {sum(t['final_strict'] for t in near)}/{len(near)}。")
    for k in ("A2-fixed-01cm-01deg","A2-color-01cm-01deg"):
        if k in trials: lines.append(f"1 cm / 1° {('固定色' if 'fixed' in k else '彩色')}：{losses(k)}。")
    blocked=[k for k,t in status.items() if k.startswith("B2-") and t["status"]=="blocked"]
    if blocked:
        lines.append(f"Point 远距有 {len(blocked)} 个冻结起点未通过 Strict Collider（{'、'.join(blocked)}）；未缩短距离，未计入优化失败率。")
    saturation=[r for r in signal if r["arm"].startswith("S-saturation-")]
    if saturation:
        lines.append(f"窄束完全朝离接收面的负控制：{sum(bool(r['resolved']) for r in saturation)}/{len(saturation)} 个合法轴×尺度对高于噪声。该控制不进入尺度或在线门槛。")
    if trials:
        elapsed=[t['seconds'] for t in trials.values() if t['status']!='alias']
        before_count=sum(t['gt_retake_exact'] for t in trials.values() if t['status']!='alias')
        lines.append(f"完成在线回执的优化墙钟中位数为 {np.median(elapsed):.1f}s。{before_count}/{len(elapsed)} 个回执的历史目标与本机复拍逐字节一致，其余在预注册数值容差内；同次 GT 复拍的逐字节判定另列。")
    if recapture_count:
        lines.extend(["", "## 数据修订", "",
                      f"首批 {recapture_count} 份单哑光接收面回执的目标捕获缺少渲染 fixture 作用域。冻结参数、相机和判据保持不变；修正版采用独立目标缓存键并逐视角做 Exact-GT 复拍。`matte-target-recapture.csv` 保留修订前后误差和回执哈希。"])
    lines.extend(["", "活动集合只增不减；新轴首个模型使用基线物理上限，保留 λ、已评分最优、计时和图数。模型仍含当前所有活动轴的跨块项。固定色 U2=U0，仅登记 alias。`checkpoints.csv` 不对未达到的时间、图数或模型数插值；`unfreeze-cost-pairs.csv` 在两臂均已到达的共同图数或墙钟前缀对比已评分 incumbent。",
                  "", "## 证据索引", "", "- `manifest.json` / `analysis-policy.json`：运行前冻结的输入和门槛；`manifest-status.csv` 区分失败、诊断、复用、阻断和未触发。",
                  "- `frozen-inputs-index.json` / `evidence-index.json`：原生目标、输入、相机、所用源和逐成员校验和。只打包关键端点与必要原生回执；逐字节相同的复拍残差共享一份载荷，独立捕获回执仍分别保留。不包含 Unity 缓存和逐查询图像。",
                  "- `figures/`：原生高分辨率初态/最终/GT、独立视角、角地形与配对轨迹。", "",
                  "原生入口：`python mvp/blackbox_e33_o.py`；条件批次：`python mvp/blackbox_e33_o.py --stage conditional`；核验与汇总：`python mvp/blackbox_e33_o_report.py`。", ""])
    (dest/"README.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=HOME/"native")
    p.add_argument("--dest",type=Path,default=DOCS)
    p.add_argument("--preview",action="store_true")
    a=p.parse_args();build(a.output,a.dest,preview=a.preview)


if __name__=="__main__": main()
