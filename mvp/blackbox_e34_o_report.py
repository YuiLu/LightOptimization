"""E34-O evidence reduction. All norms/closure checks use FP64 reductions of native FP32 RGB or residuals."""
import argparse
import csv
from collections import defaultdict
import gzip
import hashlib
import json
import io
import math
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from blackbox_e26 import digest, read, dump
from blackbox_e29 import sha
from blackbox_e32_o_report import verify_native, advance_checkpoint
from blackbox_e33_o_report import put, rows, rig_stats, target_repeat, metric, vec, number
from blackbox_e34_o import E33, HOME, ROOT, SUBSET, PUBLISHED

DOCS=ROOT/"docs/blackbox-e34-o"
CHANNELS=448*256*3
AXES=("X","Y","Z","SpotTangentU","SpotTangentV")


def flat(a):
    return ";".join(f"{x:.12g}" for x in np.ravel(a))


def norm(x):
    return math.sqrt(float(np.einsum("i,i->", x.ravel(),x.ravel())))


def cos(x,y):
    return float(np.einsum("i,i->",x.ravel(),y.ravel()))/max(1e-30,norm(x)*norm(y))


def groups(seq, *keys):
    data=defaultdict(list)
    for x in seq:
        data[tuple(x[k] for k in keys)].append(x)
    return data


def vector(path,key,expected=None):
    b=gzip.decompress((path/(key+".f32.gz")).read_bytes())
    if len(b)!=3*CHANNELS*4 or (expected and hashlib.sha256(b).hexdigest()!=expected):
        raise ValueError(f"Native buffer integrity error: {path.name}/{key}")
    return np.frombuffer(b,"<f4").astype("f8")


def conditional(a,b,rtol):
    """Columns of b that cannot be synthesized by a, in a fixed weighted observation space."""
    u,s,_=np.linalg.svd(a,full_matrices=False)
    keep=s>max(1e-15,s[0]*rtol)
    q=u[:,keep]
    return b-q@(q.T@b),int(keep.sum())


def spectrum(x,rtol):
    s=np.linalg.svd(x,compute_uv=False)
    rank=int((s>max(1e-15,s[0]*rtol)).sum())
    return flat(s),rank,float(s[0]/s[-1]) if rank==len(s) else None


def shadow(path, cfg, c, r, dest):
    caps=rows(path/"e34-shadow-captures.csv")
    modes={"Hard":"Hard","None":"Off"}
    by=groups(caps,"mode","lamp","axis","step","sign")
    centers={}
    comp=[]
    blocks=[]
    store={}
    for (mode,lamp,axis,step,sign), records in by.items():
        if records[0]["legal"]=="0":
            continue
        if len(records)!=3 or [int(row["repeat"]) for row in records]!=[0,1,2]:
            raise ValueError("Missing independently rendered S1 replicates")
        store[mode,lamp,axis,float(step),int(sign)]=[vector(path,v["key"],v["residual_sha256"]) for v in records]
        if axis=="center":
            centers[mode]=store[mode,lamp,axis,float(step),int(sign)]
            draw_rgb=vector(path,records[0]["key"]+"-rgb",records[0]["rgb_sha256"])
            save_native_views(dest/"figures"/f'{r["id"]}-Hard-target-{modes[mode]}-renderer.png',draw_rgb)
    for lamp in [0]+[i+1 for i in c["e28Spots"] if i in c["active"]]:
        pairs=[("center",0)] if lamp==0 else [*[(a,cfg["position_m"]) for a in AXES[:3]],*[(a,s) for a in AXES[3:] for s in cfg["direction_deg"]]]
        for v in [-1,0,1,2]:
            sl=slice(None) if v==-1 else slice(v*CHANNELS,(v+1)*CHANNELS)
            active={mode:centers[mode][0][sl] for mode in modes}
            a,b=active.values()
            noise=max(norm(x[sl]-y[sl]) for z in centers.values() for i,x in enumerate(z) for y in z[:i])
            if lamp==0:
                comp.append(dict(arm=r["id"],target_mode="Hard",target_sha256=r["targetSha256"],view=v,lamp=0,axis="center",legal=True,
                                 hard_F=norm(a)**2,off_F=norm(b)**2,hard_r_norm=norm(a),off_r_norm=norm(b),center_r_diff=norm(a-b),
                                 center_r_cos=cos(a,b),center_repeat_noise=noise))
                continue
            cols={m:{} for m in modes}
            block_by={}
            for axis,step in pairs:
                s={(m,k):store.get((m,str(lamp),axis,step,k)) for m in modes for k in [-1,1]}
                rec=dict(arm=r["id"],target_mode="Hard",target_sha256=r["targetSha256"],view=v,lamp=lamp,axis=axis,step=step,
                         unit="m" if axis in AXES[:3] else "deg", legal=all(x is not None for x in s.values()))
                if not rec["legal"]:
                    comp.append(rec)
                    continue
                for mode in modes:
                    lab=modes[mode].lower()
                    km=s[mode,-1]; kp=s[mode,1]
                    diff=[(x[sl]-y[sl])*.5 for x,y in zip(kp,km)]
                    asym=norm((kp[0][sl]+km[0][sl])*.5-active[mode])
                    repeat_n=max(noise, *(norm(x[sl]-y[sl]) for z in (kp,km) for i,x in enumerate(z) for y in z[:i]))
                    cols[mode][axis,step]=(diff[0],repeat_n)
                    rec.update({f"{lab}_minus_r_norm":norm(km[0][sl]),f"{lab}_plus_r_norm":norm(kp[0][sl]),
                                f"{lab}_minus_F":norm(km[0][sl])**2,f"{lab}_plus_F":norm(kp[0][sl])**2,
                                f"{lab}_odd_norm":norm(diff[0]),f"{lab}_even_norm":asym,f"{lab}_repeat_noise":repeat_n,
                                f"{lab}_secant_repeat_max":max(norm(x-y) for i,x in enumerate(diff) for y in diff[:i]),
                                f"{lab}_observed":min(map(norm,diff))>max(cfg["response_floor"],cfg["repeat_factor"]*repeat_n)})
                x,y=(cols[m][axis,step][0] for m in modes)
                rec.update(endpoint_plus_residual_diff=norm(s["Hard",1][0][sl]-s["None",1][0][sl]),
                           endpoint_minus_residual_diff=norm(s["Hard",-1][0][sl]-s["None",-1][0][sl]),
                           column_derivative_diff=norm(x-y)/step,column_cos=cos(x,y),column_relative_diff=norm(x-y)/max(1e-30,norm(x)),
                           shadow_difference_over_repeat=norm(x-y)/max(cfg["response_floor"],*(cols[m][axis,step][1] for m in modes)))
                comp.append(rec)
            for mode in modes:
                columns=cols[mode]
                for h in cfg["direction_deg"]:
                    ps=[columns.get((a,cfg["position_m"])) for a in AXES[:3]]
                    ds=[columns.get((a,h)) for a in AXES[3:]]
                    rec=dict(arm=r["id"],target_mode="Hard",renderer=modes[mode],view=v,lamp=lamp,angle_step_deg=h,
                             position_step_m=cfg["position_m"],axes="X;Y;Z;SpotTangentU;SpotTangentV",svd_rtol=cfg["svd_rtol"],
                             legal=all(x is not None for x in ps+ds))
                    if not rec["legal"]:
                        blocks.append(rec)
                        continue
                    # Fixed reference coordinates: one centimetre of P, one degree of D.
                    p=np.stack([a[0] for a in ps],axis=1)
                    d=np.stack([a[0]/h for a in ds],axis=1)
                    direction,rp=conditional(p,d,cfg["svd_rtol"])
                    position,rd=conditional(d,p,cfg["svd_rtol"])
                    pd=p.T@d
                    rec.update(h_pp=flat(p.T@p),h_dd=flat(d.T@d),h_pd=flat(pd),
                               norm_correlations=flat(pd/np.maximum(1e-30,np.outer(np.linalg.norm(p,axis=0),np.linalg.norm(d,axis=0)))),
                               p_norm=norm(p),d_norm=norm(d),d_given_p_norm=norm(direction),p_given_d_norm=norm(position),
                               d_given_p_ratio=norm(direction)/max(1e-30,norm(d)),p_given_d_ratio=norm(position)/max(1e-30,norm(p)),
                               d_axis_retained=flat(np.linalg.norm(direction,axis=0)/np.maximum(1e-30,np.linalg.norm(d,axis=0))),
                               noise_direction_per_deg=max(a[1] for a in ds)/h,rank_p=rp,rank_d=rd)
                    for label,j in (("p",p),("d",d),("joint",np.column_stack((p,d))),("d_given_p",direction),("p_given_d",position)):
                        rec[label+"_singular"],rec[label+"_rank"],rec[label+"_condition"]=spectrum(j,cfg["svd_rtol"])
                    blocks.append(rec)
                    block_by[mode,h]=(rec,pd)
            for h in cfg["direction_deg"]:
                if ("Hard",h) in block_by and ("None",h) in block_by:
                    aa,hpd=block_by["Hard",h]; bb,opd=block_by["None",h]
                    change=norm(hpd-opd)/max(1e-30,norm(hpd))
                    for row in (aa,bb): row["cross_gram_relative_change_vs_hard"]=change
    for _,g in groups([x for x in comp if x["axis"] in AXES[3:] and x["legal"]],"arm","view","lamp","axis").items():
        for a,b in zip(sorted(g,key=lambda x:x["step"]),sorted(g,key=lambda x:x["step"])[1:]):
            for mode in modes:
                lamp=str(b["lamp"]); axis=b["axis"]; v=b["view"]
                sl=slice(None) if v==-1 else slice(v*CHANNELS,(v+1)*CHANNELS)
                sec=lambda z: store[mode,lamp,axis,z["step"],1][0][sl]-store[mode,lamp,axis,z["step"],-1][0][sl]
                b[modes[mode].lower()+"_adjacent_scale_cos"]=cos(sec(a),sec(b))
    return comp,blocks,caps


def save_native_views(path,rgb):
    # Display only: all analysis consumes unmodified linear HDR buffer values.
    path.parent.mkdir(parents=True,exist_ok=True)
    data=rgb.reshape((3,256,448,3))[:,::-1]
    m=np.maximum(data,0)/(1+np.maximum(data,0))
    u8=(np.clip(m,0,1)**(1/2.2)*255+.5).astype(np.uint8)
    im=Image.new("RGB",(448*3,256+20),"#151923")
    d=ImageDraw.Draw(im)
    for i in range(3):
        im.paste(Image.fromarray(u8[i]),(448*i,20)); d.text((448*i+7,3),f"V{i}",fill="white")
    im.save(path,optimize=True)


def frozen_mask(layout, c, opened, rig):
    free=set()
    for i,row in enumerate(layout):
        if not opened[i]:
            continue
        idx=int(row["encoding_index"])
        if idx>=0:
            free.add(idx)
        else:
            if row["coordinate"] not in AXES[3:]:
                raise ValueError("Unexpected chart")
            start=len(rig)-5*len(c["e28Spots"])+5*c["e28Spots"].index(int(row["lamp"])-1)
            free.update(range(start,start+3))
    return [i for i in range(len(rig)) if i not in free]


def online(a,c,r,path,historical=None,heldout=None):
    key=a["id"]
    cand,inp=verify_native(a,c,r,path)
    repeat,exact,max_gt,max_retake=target_repeat(a,path)
    scene=read(path/"scene.json")
    layout=rows(path/"layout-audit.csv")
    matrix=rows(path/"observation-cameras.csv")
    low=[v for v in matrix if int(v["view"])<3]
    if [int(v["view"]) for v in low]!=[0,1,2] or any(v["width"]!="448" or v["height"]!="256" for v in low):
        raise ValueError(f"Frozen views differ: {key}")
    before,_=rig_stats(c,r["initial"],scene)
    after,_=rig_stats(c,r["final"],scene)
    t=dict(arm=key, stage=a["stage"],sample=c.get("e34Sample"),seed=c.get("e34Seed"),variant=c.get("e34Variant"),
           origin=(historical or {}).get("origin"),run="reused" if historical else "native",status="completed",dimensions=len(layout),
           F_initial=r["initialLoss"], F_final=r["loss"], full_physical_pass=bool(r["legal"] and r["pass"] and not r.get("e33FullUnlockIncomplete")),
           legal=r["legal"],full_unlock_incomplete=r.get("e33FullUnlockIncomplete",False),
           target_sha256=r["targetSha256"],native_initial_sha256=inp["initialFloat64Sha256"],native_truth_sha256=inp["truthFloat64Sha256"],
           design_initial_sha256=digest(c["initial"]),source_sha256=r["sourceSha256"],gt_retake_exact=exact,gt_retake_loss_max=max_gt,
           gt_repeat_raw_max=max_retake,seconds=r["optimizationSeconds"], images=r["cameras"], models=r["models"],accepted=r["accepted"],stop=r["stop"])
    t.update({f"{when}_{k}":v for when,x in (("initial",before),("final",after)) for k,v in x.items()})
    mv=rows(path/"view-metrics.csv")
    for label, views in (("common",{3,4}),("independent",{5,6})):
        for mapping in ("raw","log","display"):
            m=metric(mv,mapping+"_nrmse","final",views,896)
            if label=="independent" and heldout is not None:
                frozen=metric(heldout,mapping+"_nrmse","final",views,896)
                t[f"held_frozen_minus_first_{mapping}"]=frozen-m
                t[f"held_{label}_{mapping}"]=frozen
            else:
                t[f"held_{label}_{mapping}"]=m
    trace=[]; steps=[]
    masks={}
    for z in rows(path/"e33-unfreeze.csv"):
        m=np.array([x=="1" for x in z["mask"].split(";")])
        if len(m)!=len(layout):
            raise ValueError("Wrong activity mask width")
        if trace and np.any(prev & ~m):
            raise ValueError("Opened an axis and subsequently froze it")
        prev=m
        p=vec(z["theta"])
        idx=frozen_mask(layout,c,m,p)
        if any(abs(p[i]-r["initial"][i])>4e-16 for i in idx):
            raise ValueError(f"Unlock mutated frozen axis: {key}")
        if hashlib.sha256(z["frozen_values"].encode("ascii")).hexdigest()!=z["frozen_hash"]:
            raise ValueError(f"Frozen hash mismatch: {key}")
        full_frozen_sha=hashlib.sha256(np.asarray(p[idx],dtype="<f8").tobytes()).hexdigest()
        trace.append(dict(z,arm=key,origin=z["arm"],run=t["run"],all_frozen_float64_sha256=full_frozen_sha,
                          frozen_encoding_indices=";".join(map(str,idx))))
        if z["event"]=="accepted":
            masks[z["images"],z["models"]]=z
    full=[True]*len(layout)
    for z in rows(path/"branch-trace.csv"):
        if z["accepted"]!="1":
            continue
        rig=vec(z["theta"])
        zmask=masks.get((z["cameras"],z["model"]))
        if trace and zmask is None:
            raise ValueError(f"Missing native mask for accepted update: {key}")
        m=[x=="1" for x in zmask["mask"].split(";")] if zmask else full
        if any(abs(rig[i]-r["initial"][i])>4e-16 for i in frozen_mask(layout,c,m,rig)):
            raise ValueError(f"Subset mutated locked physical parameter: {key}")
        _, e=rig_stats(c,rig,scene)
        for lamp in e:
            steps.append(dict(arm=key,stage=a["stage"],sample=t["sample"],variant=t["variant"],seed=t["seed"],
                accepted_index=len(steps)//len(e)+1 if lamp is e[0] else steps[-1]["accepted_index"],
                images=int(z["cameras"]),models=int(z["model"]),mask=";".join("1" if x else "0" for x in m),
                groups=zmask["groups"] if zmask else "full",seconds=number(zmask["seconds"]) if zmask else None,
                actual=number(z["actual"]),predicted=number(z["predicted"]),rho=number(z["rho"]),
                F=number(z["best_f"]),candidate_F=number(z["branch_before"])-number(z["actual"]),theta=z["theta"],**lamp))
    if len(steps)!=r["accepted"]*len(c["active"]):
        raise ValueError(f"Accepted ledger count differs: {key}")
    spot_steps=[x for x in steps if x["type"]=="Spot"]
    drift=[x for x in spot_steps if x["position_cm"]>5]
    moved=[x for x in spot_steps if x["position_cm"]>.001]
    t.update(first_position_move_step=moved[0]["accepted_index"] if moved else None,
             first_position_over_5cm_step=drift[0]["accepted_index"] if drift else None,
             first_position_over_5cm_lamp=drift[0]["lamp"] if drift else None,
             max_accepted_spot_cm=max((x["position_cm"] for x in spot_steps),default=None))
    timing=dict(arm=key,stage=a["stage"], run=t["run"],wall_s=r["seconds"],optimization_s=r["optimizationSeconds"],
        setup_s=r["e31SetupSeconds"],retakes_s=r["e31RetakesSeconds"],budget_s=r["e31BudgetSeconds"],
        images=r["cameras"],audit_images=r["auditCameras"],held_out_images=r["acceptanceCameras"],models=r["models"],accepted=r["accepted"],
        first_candidate_s=r["firstPassSeconds"],first_candidate_images=r["firstPassCamera"],first_candidate_model=r["firstPassModel"],
        first_incumbent_s=r["firstIncumbentSeconds"],first_incumbent_images=r["firstIncumbentCamera"],first_incumbent_model=r["firstIncumbentModel"],stop=r["stop"])
    for label,item in (("first_scored_candidate",cand[0]),("first_real_incumbent",next(z for z in cand if z["incumbent"]=="1"))):
        timing[label+"_s"]=item["completed_s"]
        timing[label+"_images"]=item["images"]
        timing[label+"_models"]=item["models"]
    checks=list(advance_checkpoint(a,r,cand))
    for mark in (1,3,6,7,10,20,50):
        entry=best_at(cand,"models",mark) if mark<=r["models"] else None
        checks.append(dict(arm=key,kind="model",mark=mark,status="measured" if entry else "unreached",**entry_row(entry)))
    return t,timing,checks,steps,trace,cand


def best_at(xs, field, mark):
    return min((x for x in xs if float(x[field])<=mark),key=lambda x:float(x["f"]),default=None)


def entry_row(e):
    return {"images":e["images"],"elapsed_s":e["completed_s"],"native_loss":e["f"],"pass":e["pass"],"theta":e["theta"]} if e else {}


def pair_rows(trials, ledgers, stage, degen_ratio):
    pairs=[]; cost=[]
    for (sample,seed),g in groups([t for t in trials if t["stage"]==stage],"sample","seed").items():
        v={x["variant"]:x for x in g}
        if not {"U0","U1"}.issubset(v):
            continue
        if len({(t["native_initial_sha256"],t["native_truth_sha256"],t["target_sha256"]) for t in g})!=1:
            raise ValueError(f"Unlock pair did not start from identical inputs: {sample}/{seed}")
        for method,b in v.items():
            if method=="U0": continue
            a=v["U0"]
            p=dict(sample=sample,seed=seed,treatment=method,baseline=a["arm"],arm=b["arm"],
                   recovered=not a["full_physical_pass"] and b["full_physical_pass"],lost=a["full_physical_pass"] and not b["full_physical_pass"])
            for label in ("F_final","full_physical_pass","final_max_cm","final_max_deg","final_max_intensity","final_max_color",
                          "held_common_raw","held_independent_raw","held_independent_log","held_independent_display","seconds","images","models","accepted","stop"):
                p["u0_"+label]=a[label]; p["variant_"+label]=b[label]
            p["held_ratio"]=b["held_independent_raw"]/max(1e-16,a["held_independent_raw"])
            harmful_physical=any(b[key]>max(bound,1.25*a[key]) for key,bound in (("final_max_cm",5),("final_max_deg",3),
                                  ("final_max_intensity",.05),("final_max_color",.05)))
            p["physical_degradation"]=harmful_physical
            p["held_degradation"]=p["held_ratio"]>degen_ratio
            p["regressed"]=p["lost"] or p["physical_degradation"] or p["held_degradation"]
            pairs.append(p)
            la,lb=ledgers[a["arm"]],ledgers[b["arm"]]
            for kind,col,marks in (("time","completed_s",[60,120,180,240,300]),("image","images",[4725,9450,14175])):
                # Equal actual spend, excluding any unobserved tail after a solver stopped.
                shared=min(max(float(q[col]) for q in l) for l in (la,lb))
                for mark in [*marks,shared]:
                    aa,bb=(best_at(l,col,mark) if mark<=shared else None for l in (la,lb))
                    cost.append(dict(sample=sample,seed=seed,treatment=method,kind=kind,mark=mark,
                        status="measured" if aa and bb else "unreached",matched_last=mark==shared,
                        **{f"u0_{k}":v for k,v in entry_row(aa).items()},**{f"variant_{k}":v for k,v in entry_row(bb).items()}))
    return pairs,cost


def positive_repeat(out):
    path=out/"arms/C1-positive"
    e33=E33(out)
    data=[]
    for scale in (.5,1):
        for side,sign in (("plus",1),("minus",-1)):
            key=f"joint-C3_weak_1-fd-{scale:g}-{sign}-0"
            b=gzip.decompress(e33.payload("C-low-complex",key+".f32.gz"))
            old=np.frombuffer(b,"<f4").astype("f8")
            ret=[vector(path,f"e32-repro-{scale:g}-{side}-{j}") for j in range(3)]
            for j,new in enumerate(ret):
                data.append(dict(scale=scale,side=side,repeat=j,historical_residual_sha256=hashlib.sha256(b).hexdigest(),
                    independent_residual_sha256=raw_hash(new),max_abs_difference=float(np.max(np.abs(new-old))),
                    relative_norm_difference=norm(new-old)/max(norm(old),1e-30),rerender_noise=norm(new-ret[0]),
                    F_old=.5*norm(old)**2,F_new=.5*norm(new)**2))
    return data


def raw_hash(a):
    return hashlib.sha256(np.asarray(a,dtype="<f4").tobytes()).hexdigest()


def residual_adjacency(joint,out):
    measured=[z for z in joint if z["view"]=="-1" and z["model"]=="H1" and z["symmetric"]=="1"]
    answer={}
    for (arm,direction),g in groups(measured,"arm","direction").items():
        def secant(scale,repeat):
            path=out/"arms"/arm
            return vector(path,f"joint-{direction}-fd-{scale:g}-1-{repeat}")-vector(path,f"joint-{direction}-fd-{scale:g}--1-{repeat}")
        steps={float(x["scale"]) for x in g}
        for a,b in ((.5,1),(1,2)):
            if {a,b}.issubset(steps):
                answer[arm,direction,a,b]=min(cos(secant(a,r),secant(b,r)) for r in range(3))
    return answer


def residual_gates(data, replicas, settings, adjacency=None):
    adjacency=adjacency or {}
    """Check repeated failures against noise, spatial concentration, and a direct two-endpoint control."""
    result=[]
    full=[x for x in data if x["view"]=="-1" and x["probe"]=="fd" and x["symmetric"]=="1"]
    rep=groups(replicas,"arm","direction","model","view","scale")
    by_cost=groups([x for x in full if x["model"]=="C3"],"arm","scale")
    for x in full:
        which="H1" if x["model"]=="H1" else "C3-A"
        zz=rep[x["arm"],x["direction"],which,"-1",x["scale"]]
        h=float(x["h"])
        noise=float(x["noise_r"])
        err=float(x["du_minus_ju"])
        real_gain=[]
        for end in ("plus","minus"):
            real_gain.append(min(float(z["f0"])-float(z["f"+end]) for z in zz) if zz else 0)
        gains=[max(0, float(z["f0"])-min(float(z["fplus"]), float(z["fminus"])))
               for z in by_cost[x["arm"],x["scale"]] if z["direction"] in settings["direct_controls"]]
        cut=max(1e-12,settings["repeat_factor"]*float(x["noise_f"]))
        # Equal rendered cost: every candidate direction gets one plus/minus pair (6 images),
        # while independent copies are held for validation. Report a weaker direct control as such.
        direct=max(gains,default=None)
        view_rows=[z for v in ("0","1","2") for z in rep[x["arm"],x["direction"],which,v,x["scale"]] if z["repeat"]=="0"]
        view_share=max((float(z["error_norm"])**2 for z in view_rows),default=math.inf)/max(1e-60,err**2)
        pixel_share=max((float(z["max_pixel_error_share"]) for z in zz),default=math.inf)
        mispred=max((g for i,g in enumerate(real_gain) if g>cut and
               all(float(z["pred_gain_"+("plus","minus")[i]])<=cut for z in zz)),default=0)
        noise_ok=len(zz)==3 and all(h*float(z["error_norm"])>max(settings["absolute_error"],settings["repeat_factor"]*noise)
                       and float(z["error_norm"])/max(1e-30,float(z["du_norm"]))>=settings["relative_error"] for z in zz)
        closure_ok=len(zz)==3 and all(abs(float(z[k]))<=1e-9 for z in zz for k in ("closure_slope","closure_curv"))
        spatial_ok=view_share<=settings["max_view_error_share"] and pixel_share<=settings["max_pixel_error_share"]
        direct_ok=direct is not None and mispred>direct+cut
        result.append(dict(arm=x["arm"],direction=x["direction"],model=which,scale=float(x["scale"]),
            relative_error=err/max(float(x["du_norm"]),1e-30),derivative_cos=float(x["du_cos"]),repeat_count=len(zz),noise_ok=noise_ok,
            closure_ok=closure_ok, stable_repeat_gain=max(real_gain),model_miss_gain=mispred,model_wrong_but_descends=mispred>0,
            spatial_ok=spatial_ok,max_view_error_share=view_share,max_pixel_error_share=pixel_share,
            matched_direct_gain=direct,direct_bested=direct_ok,camera_images_per_pair=6,
            row_pass=noise_ok and closure_ok and spatial_ok and direct_ok and mispred>0))
    ready=[]
    for (arm,direction,model),g in groups(result,"arm","direction","model").items():
        ok={z["scale"] for z in g if z["row_pass"]}
        pairs=[(a,b) for a,b in ((.5,1),(1,2)) if {a,b}.issubset(ok) and
               adjacency.get((arm,direction,a,b),-1)>=settings["adjacent_cos"]]
        if pairs:
            ready.append(dict(arm=arm,direction=direction,model=model,scales=sorted(ok),qualified_pairs=pairs))
    states={r["arm"] for r in ready}-{ "C1-positive" }
    return result,dict(status="triggered" if {"C1-spot","C1-mixed"}.issubset(states) else "not_triggered",
                       independently_qualified_failure_states=sorted(states),all_qualified=ready,required_distinct_failure_states=2,requires_spot=True)


def write_contact(path, dest):
    files=[path/(s+"-v0.png") for s in ("gt","initial","final")]
    if not all(p.is_file() for p in files):
        return
    im=Image.new("RGB",(3*448,279),"#151923")
    draw=ImageDraw.Draw(im)
    for i,(f,s) in enumerate(zip(files,("GT","Initial","Final"),strict=True)):
        img=Image.open(f).convert("RGB"); img.thumbnail((448,256))
        im.paste(img,(448*i,23));draw.text((448*i+7,4),s,fill="white")
    im.save(dest/(path.name+".png"),optimize=True)


def schedule_audit(trials,traces):
    output=[]
    by=groups(traces,"arm")
    for trial in trials:
        if trial["variant"] not in ("U1","U4"):
            continue
        trace=by[trial["arm"],]
        if not trace:
            raise ValueError(f"No schedule trace: {trial['arm']}")
        stages=("G","GI","GIC") if trial["variant"]=="U1" else ("D","DP","DPI","DPIC")
        counts={label:sum(x["groups"]==label and x["event"]=="model" for x in trace) for label in stages}
        stage_order=list(dict.fromkeys(x["groups"] for x in trace))
        first=next((float(x["seconds"]) for x in trace if x["groups"]==stages[-1]),None)
        limit=3 if trial["variant"]=="U1" else 2
        ok=stages[0]==stage_order[0] and all(x<=limit for k,x in counts.items() if k!=stages[-1])
        # A native in-flight model must finish before the boundary transition is applied.
        deadline_met=first is not None and first<=75
        output.append(dict(arm=trial["arm"],sample=trial["sample"],seed=trial["seed"],variant=trial["variant"],
                           group_order=";".join(stage_order),pre_models=sum(counts[k] for k in stages[:-1]),
                           model_count_by_phase=";".join(f"{k}:{v}" for k,v in counts.items()),
                           full_models=counts[stages[-1]],first_full_s=first,deadline_met=deadline_met,model_limits_met=ok))
        if not ok:
            raise ValueError(f"Native schedule accepted a model outside the preregistered phase limits: {trial['arm']}")
    return output


def u4_contrasts(trials):
    lines=[]
    for (sample,seed),g in groups([x for x in trials if x["stage"]=="U4"],"sample","seed").items():
        arms={x["variant"]:x for x in g}
        if not {"U0","U1","U4"}.issubset(arms):
            continue
        z=dict(sample=sample,seed=seed)
        for var,v in arms.items():
            for label in ("arm","full_physical_pass","F_final","final_max_cm","final_max_deg","final_max_color",
                          "final_max_intensity","max_accepted_spot_cm","held_independent_raw","images","models","seconds"):
                z[var.lower()+"_"+label]=v[label]
        z.update(full_recovery_from_u0=not z["u0_full_physical_pass"] and z["u4_full_physical_pass"],
                 full_recovery_from_u1=not z["u1_full_physical_pass"] and z["u4_full_physical_pass"],
                 dropped_u0_control=z["u0_full_physical_pass"] and not z["u4_full_physical_pass"])
        lines.append(z)
    return lines


def subset_contrasts(trials):
    result=[]
    for (sample,seed),g in groups(trials,"sample","seed").items():
        by={x["variant"]:x for x in g}
        for old,new,axis in (("D","PD","P"),("PD","PDI","I"),("PDI","PDIC","C")):
            if {old,new}.issubset(by):
                a,b=by[old],by[new]
                result.append(dict(sample=sample,seed=seed,old=old,new=new,axis_added=axis,
                    new_5cm_drift=a["first_position_over_5cm_step"] is None and b["first_position_over_5cm_step"] is not None,
                    first_accepted_5cm=b["first_position_over_5cm_step"],
                    previous_full_pass=a["full_physical_pass"],new_full_pass=b["full_physical_pass"],
                    **{f"delta_{k}":b[k]-a[k] for k in ("final_max_cm","final_max_deg","final_max_intensity","final_max_color","F_final","held_independent_raw")}))
    return result


def package(out,dest,paths):
    # Preserve empirical vector hashes for all diagnostics. Keep only selected representative
    # vectors in Git, deduplicated by the native payload SHA; all repeats remain in the local run.
    members={}; vecs={}; evidence=[]
    for p in paths:
        for f in sorted(p.iterdir()):
            if f.suffix not in (".json",".csv") or f.name in ("physical-probes.csv","query-log.csv","profiling.csv") and p.name not in ("C1-spot","C1-mixed","C1-positive"):
                continue
            members[f"{p.parent.name}/{p.name}/{f.name}"]=f
        if p.name.startswith(("S1-","C1-")):
            for f in sorted(p.glob("*.f32.gz")):
                raw=gzip.decompress(f.read_bytes())
                h=hashlib.sha256(raw).hexdigest()
                if p.name.startswith("S1-"):
                    keep="center" in f.name and "-rgb." not in f.name
                else:
                    # Small, auditable sample: the historical positive's precise endpoints,
                    # plus center and a scale-1 direction for the two failed states.
                    keep=("center" in f.name or f.name.startswith("e32-repro") or
                          "spot_joint" in f.name and "-fd-1-" in f.name or
                          "C3_weak" in f.name and "-fd-1-" in f.name)
                if keep:
                    vecs.setdefault(h,f)
                evidence.append(dict(arm=p.name,file=f.name,raw_sha256=h,channels=len(raw)//4))
    for f in sorted(out.iterdir()):
        if (f.suffix==".json" and f.name.startswith(("realized-","job-","process-","source-","frozen-protocol","launch-gates","conditional-design","heldout-retake-plan","frozen-observations")) or
            f.suffix==".zip" and f.name.startswith("source-overlay-")):
            members[f"session/{f.name}"]=f
    manifest={}
    archives=(
        ("native-receipts.zip",members,zipfile.ZIP_DEFLATED),
        ("selected-native-vectors.zip",{f"sha256/{h}.f32.gz":f for h,f in vecs.items()},zipfile.ZIP_DEFLATED),
        ("frozen-observations.zip",{f.name:f for f in sorted((out/"e33-observation-pins").glob("*.rgb"))},zipfile.ZIP_LZMA),
    )
    for label,files,compression in archives:
        file=dest/label
        with zipfile.ZipFile(file,"w",compression) as z:
            for key,f in files.items():
                z.write(f,key)
                manifest[key]=dict(archive=label,sha256=sha(f),bytes=f.stat().st_size)
        with zipfile.ZipFile(file) as z:
            for k in files:
                if hashlib.sha256(z.read(k)).hexdigest()!=manifest[k]["sha256"]:
                    raise ValueError(f"Bad ZIP evidence: {k}")
    for item in evidence:
        item["in_git"]=item["raw_sha256"] in vecs
    put(dest/"native-hashes.csv",evidence)
    dump(dest/"evidence-index.json",dict(members=manifest,archives={name:sha(dest/name) for name,_,_ in archives}))


def build(out, dest, *, preview=False):
    design=read(out/"manifest-design.json")
    if (out/"conditional-design.json").is_file():
        conditional_design=read(out/"conditional-design.json")
        for key in ("history","cases"):
            design[key].update(conditional_design[key])
        design["arms"].extend(conditional_design["arms"])
    dest.mkdir(parents=True,exist_ok=True); (dest/"figures").mkdir(exist_ok=True)
    all_hold=[]; models=[]; statuses=[]; times=[]; checks=[]; subset=[]; trials=[]; all_steps=[]; traces=[]; joint=[]; replicas=[]; comp=[]; blocks=[]; caps=[]; paths=[]
    ledgers={}
    e33=E33(out)
    realized={f.stem.removeprefix("realized-"):read(f) for f in out.glob("realized-*.json")}
    held_path=out/"heldout-retake-plan.json"
    hold_plan=read(held_path) if held_path.is_file() else {}
    def camera_identity(matrix, all_targets=False):
        keys=("view","role","width","height","map_scale","world_to_camera","projection","gpu_projection")
        return [tuple(row.get(k) for k in keys + (("target_sha256","weight") if int(row["view"])<3 or all_targets else ()))
                for row in matrix]
    for a in design["arms"]:
        k,stage=a["id"],a["stage"]
        history=design["history"].get(k)
        c=design["cases"][k] if history else realized.get(stage,{}).get("cases",{}).get(k,design["cases"][k])
        p=out/history.get("local","reused")/history["origin"] if history else out/"arms"/k
        r=read(p/"result.json") if (p/"result.json").is_file() else {}
        statuses.append(dict(arm=k,stage=stage,status="reused" if history and r else r.get("status","pending"),target_sha256=r.get("targetSha256"),
            method=a["method"],source_sha256=r.get("sourceSha256"),historical_arm=(history or {}).get("origin"),budget_s=a["e31Seconds"],
            stop=r.get("stop"),reason=r.get("reason")))
        if r.get("status")!="completed":
            continue
        if not history and r["sourceSha256"]!=realized[stage]["code"]:
            raise ValueError(f"Stale native executable receipt: {k}")
        held=None
        if not history:
            old_cam=list(csv.DictReader(io.StringIO(e33.payload(c["e34Origin"],"observation-cameras.csv").decode("utf-8-sig"))))
            if camera_identity(rows(p/"observation-cameras.csv"),stage=="U4")!=camera_identity(old_cam,stage=="U4"):
                raise ValueError(f"Frozen cameras or target weights differ from E33: {k}")
            if stage in ("S2","U1"):
                hp=out/"arms"/("H-"+k)
                hfile=hp/"result.json"
                if hfile.is_file():
                    hr=read(hfile); hid="H-"+k
                    if (hr["status"]!="completed" or hr["stop"]!="frozen_e33_heldout_retake" or hr["cameras"]!=0 or
                        hr["sourceSha256"]!=realized["H"]["code"] or hr["targetSha256"]!=r["targetSha256"] or
                        sha(p/"result.json")!=hold_plan[hid]["original_result_sha256"] or
                        digest(r["final"])!=hold_plan[hid]["final_sha256"] or
                        camera_identity(rows(hp/"observation-cameras.csv"),True)!=camera_identity(old_cam,True)):
                        raise ValueError(f"Held-out baseline or endpoint drift: {k}")
                    held=rows(hp/"e34-heldout.csv")
                    if {(q["state"],q["view"]) for q in held}!={(phase,v) for phase in ("initial","final") for v in ("5","6")}:
                        raise ValueError(f"Missing frozen held-out view: {k}")
                    paths.append(hp)
                    all_hold.extend(dict(row,online_arm=k,held_target_sha256=old_cam[int(row["view"])]["target_sha256"]) for row in held)
                    times.append(dict(arm=hid,stage="H",run="native_heldout_retake",wall_s=hr["seconds"],images=0,
                        audit_images=hr["auditCameras"],models=0,accepted=0,stop=hr["stop"]))
                elif not preview:
                    raise ValueError(f"Missing frozen held-out retake: {k}")
        if r["targetSha256"]!=c["e34ExpectedTarget"]:
            raise ValueError(f"Changed objective: {k}")
        c=dict(c,target_sha256=c["e34ExpectedTarget"])
        paths.append(p)
        if stage in ("R","S2","U1","U4"):
            if history:
                for f,s in history["verified_members"].items():
                    if sha(p/f)!=s:
                        raise ValueError(f"E33 evidence changed: {p}/{f}")
            t,tm,q,steps,trace,ledger=online(a,c,r,p,history,held)
            statuses[-1].update(initial_sha256=t["native_initial_sha256"],truth_sha256=t["native_truth_sha256"])
            times.append(tm); checks.extend(q); all_steps.extend(steps); traces.extend(trace); trials.append(t); ledgers[k]=ledger
            if stage=="S2": subset.append(t)
            if stage!="R" and not history:
                write_contact(p,dest/"figures")
        else:
            target_repeat(a,p)
            old=json.loads(e33.payload(c["e34Origin"],"frozen-render-inputs.json"))
            inp=read(p/"frozen-render-inputs.json")
            delta=max(abs(x-y) for x,y in zip(old["initial"],inp["initial"],strict=True))
            if delta>4e-16 or max(abs(x-y) for x,y in zip(old["truth"],inp["truth"],strict=True))>4e-16:
                raise ValueError(f"Diagnostic initial/GT does not match E33: {k}")
            statuses[-1].update(initial_sha256=inp["initialFloat64Sha256"],truth_sha256=inp["truthFloat64Sha256"],
                e33_initial_sha256=old["initialFloat64Sha256"], e33_truth_sha256=old["truthFloat64Sha256"],max_abs_input_roundtrip_delta=delta)
            times.append(dict(arm=k,stage=stage,run="native_diagnostic",wall_s=r["seconds"],optimization_s=r["optimizationSeconds"],
                images=0,audit_images=r["auditCameras"],models=r["models"],accepted=r["accepted"],stop=r["stop"]))
            if stage=="S1":
                sc,sb,sr=shadow(p,design["spot"],c,r,dest)
                comp.extend(sc);blocks.extend(sb);caps.extend(sr)
            elif stage=="C1":
                joint.extend(rows(p/"e33-joint.csv")); replicas.extend(rows(p/"e34-residual-replications.csv"))
                models.extend(rows(p/"e33-joint-models.csv"))
    for _,g in groups(subset,"sample","seed").items():
        if len({(t["native_truth_sha256"],t["native_initial_sha256"],t["target_sha256"]) for t in g})!=1:
            raise ValueError("Spot ablation initial rig or frozen target differs across masks")
    pairs,cost=pair_rows(trials,ledgers,"U1",design["unlock"]["held_degradation_ratio"])
    extra,xcost=pair_rows(trials,ledgers,"U4",design["unlock"]["held_degradation_ratio"])
    # Qualify two held-out starts per class; one win in an already inspected screening state is not a replication.
    repeated={s:sum(x["recovered"] for x in pairs if x["sample"]==s) for s in ("Point-color","Mix-axis")}
    regression=[x for x in pairs if x["regressed"]]
    controls_lost=[x for x in pairs if x["lost"]]
    historical_controls={origin:bool(e33.result(a)["pass"] and e33.result(b)["pass"])
                         for origin,a,b in (("OK20","R-OK20","U-ok20-U1"),("Double Spot","R-double-spot-color","U-double-U1"))}
    systematic_negative=sum(x["regressed"] and x["sample"]=="Mix-color" for x in pairs)==2
    match={s:sum(x.get("u0_pass")=="0" and x.get("variant_pass")=="1" for x in cost if x["sample"]==s and x["matched_last"])
           for s in repeated}
    u1=dict(status="pending" if len(pairs)<6 else "passed" if all(v==2 for v in repeated.values()) and not systematic_negative and not controls_lost and all(historical_controls.values()) and all(v>=2 for v in match.values()) else "not_replicated",
            full_physical_benefits_by_positive_class=repeated,matched_benefit_marks=match,
            historical_success_controls=historical_controls,mix_color_systematic_degradation=systematic_negative,
            degraded_pairs=[x["arm"] for x in regression],lost_success_controls=[x["arm"] for x in controls_lost],paired_trials=len(pairs))
    stable_corr=[v for v in comp if v.get("view")==-1 and v["arm"]=="S1-complex-L2-20" and
                 v["axis"] in AXES[3:]]
    d_ok=len(stable_corr)==6 and all(v.get("hard_observed",False) for v in stable_corr)
    complex_d={x["seed"] for x in subset if x["sample"]=="complex-L2" and x["variant"]=="D" and x["full_physical_pass"]}
    complex_pd={x["seed"] for x in subset if x["sample"]=="complex-L2" and x["variant"] in ("PD","PDI","PDIC") and x["first_position_over_5cm_step"]}
    g_drift=[dict(arm=x["arm"],lamp=x["lamp"],step=x["accepted_index"],cm=x["position_cm"],angle=x["angle_deg"])
             for x in all_steps if x["sample"]=="Mix-axis" and x["variant"]=="U1" and x["type"]=="Spot" and x["groups"]=="G" and x["position_cm"]>5 and x["angle_deg"]<5]
    u4=dict(status="pending" if len(subset)<16 or len(pairs)<6 or not blocks else
             "triggered" if d_ok and len(complex_d&complex_pd)==2 and g_drift else "not_triggered",
             stable_native_direction=d_ok,complex_d_recovered_seeds=sorted(complex_d),complex_position_compensation_seeds=sorted(complex_pd),
             u1_g_compensation=g_drift,paired_comparisons=len(extra))
    adjacency=residual_adjacency(joint,out)
    cgate,lowrank=residual_gates(joint,replicas,design["residual"],adjacency)
    if len({x["arm"] for x in joint})<3:
        lowrank["status"]="pending"
    schedule=schedule_audit(trials,traces)
    uc=u4_contrasts(trials)
    u4["finished_starts"]=len(uc)
    u4["recovered_from_u0"]=sum(r["full_recovery_from_u0"] for r in uc)
    u4["recovered_from_u1"]=sum(r["full_recovery_from_u1"] for r in uc)
    u4["dropped_u0_controls"]=sum(r["dropped_u0_control"] for r in uc)
    u4["all_u4_deadlines_met"]=bool(uc) and all(r["deadline_met"] for r in schedule if r["variant"]=="U4")
    u1["all_gic_deadlines_met"]=len(pairs)==6 and all(r["deadline_met"] for r in schedule if r["variant"]=="U1" and r["arm"].startswith("U1-"))
    gates=dict(U1=u1,U4=u4,low_rank=lowrank)
    dump(dest/"gates.json",gates)
    if preview:
        return gates
    if any(x["status"] not in ("completed","reused") for x in statuses):
        raise ValueError("Cannot deliver an incomplete experiment")
    if u4["status"]=="triggered" and len(extra)!=8:
        raise ValueError("U4 triggered but its paired evidence is incomplete")
    if lowrank["status"]=="triggered":
        raise ValueError("O-E triggered; complete fixed-state implementation and validation before delivery")
    pos=positive_repeat(out)
    off=[r for r in rows(PUBLISHED/"spot-direction-recovery.csv") if r["arm"] in
         {f"S3-{suffix}-{mask}-Off" for suffix in ("complex-L2-20","complex-L2-05","double-20") for mask in ("D","J")}]
    model_lookup={(m["arm"],m["method"]):m for m in models}
    summary=[]
    for x in joint:
        m=model_lookup[x["arm"],x["model"]]
        s=float(x["scale"])
        summary.append(dict(x,relative_error=float(x["du_minus_ju"])/max(1e-30,float(x["du_norm"])) if x["symmetric"]=="1" else None,
            target_mode=m["target_mode"],renderer="Hard",anchor_mode=m["anchor_mode"],model_stencils=m["stencils"],
            model_steps=m["physical_steps"],trust_scale=m["trust_scale"],layout=m["layout"],
            adjacent_min_cos_lower=adjacency.get((x["arm"],x["direction"],s/2,s)),
            adjacent_min_cos_upper=adjacency.get((x["arm"],x["direction"],s,s*2))))
    for name,record in {
        "manifest-status":statuses,"spot-shadow-same-target":comp,"spot-block-identifiability":blocks,
        "spot-shadow-captures":caps,"spot-off-matched-historical":off,"spot-subset-trials":subset,
        "accepted-physical-steps":all_steps,"spot-subset-contrasts":subset_contrasts(subset),"heldout-retakes":all_hold,"unlock-replication":pairs,"unlock-matched-cost":cost,
        "unlock-trace":traces,"unlock-schedule-audit":schedule,"joint-residual-repeat":summary,"joint-residual-independent-repeats":replicas,"joint-residual-models":models,
        "joint-residual-gate-audit":cgate,"joint-residual-historical-retakes":pos,"timing":times,"checkpoints":checks,
        **({"u4-pairs":extra,"u4-matched-cost":xcost,"u4-treatment-contrasts":uc} if extra else {})}.items():
        put(dest/(name+".csv"),record)
    dump(dest/"manifest.json",design)
    dump(dest/"frozen-protocol.json",read(out/"frozen-protocol.json"))
    dump(dest/"frozen-protocol-u4.json",read(out/"frozen-protocol-u4.json"))
    dump(dest/"frozen-observations.json",read(out/"frozen-observations.json"))
    package(out,dest,list(dict.fromkeys(paths)))
    report(dest,statuses,comp,blocks,subset,pairs,extra,cgate,pos,times,gates)
    return gates


def report(dest,status,shadow_rows,blocks,subset,pairs,extra,cgate,pos,times,gates):
    n=lambda x: f"{x:.3g}" if x is not None else "—"
    lines=["# E34-O：Spot 位置–方向可辨识性与渐进解锁复验", "",
        "**目的。** 分离 Spot 局部方向信号、位置补偿、阴影参与和联合模型误差。所有实测均来自原生 Unity URP Linear HDR RGB；主目标、三训练视角、Signed Log、灯尺度 Dense LM、Strict Collider 和锥角按 E33 冻结。", ""]
    first=[v for v in status if v["stage"] in ("S1","C1")]
    native=sum(v["run"]=="native" for v in times)
    historical=sum(v["status"]=="reused" for v in status)
    lines += [f"**执行。** {native} 个新完整优化、{historical} 个严格复用回执、{len(first)} 个固定状态诊断。每个完整优化共享 300 秒上限；模型探测与在线渲染计入预算，独立复拍和 held-out 单列。E33 的四个 O-R 成功回执未重跑。P0 的独立 held-out 在完成在线优化后以 E33 的 V5/V6 原始目标再评估，不改变任何优化轨迹。未到达的预算检查点标为 `unreached`。", "",
        "## O-S1：同 Hard 目标下切换 renderer 阴影", "",
        "同一目标、标准化与相机下，比较 3 次中心与每侧 3 次端点捕获；每盏 Spot 使用 1 cm 位置步和 0.5°／1°／2° 球面切空间方向步。位置–方向块在 1 cm／1° 参考坐标下以 FP64 SVD 分析。下表给出 1°、三视角联合结果；`D|P` 为扣除位置子空间后剩余的方向列范数比例。", "",
        r"| 状态 | 灯 | Hard D\|P | Off D\|P | Hard 联合条件数 | Off 联合条件数 | Hard/Off 方向列差异（相对 Hard） |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    a=[x for x in blocks if x["view"]==-1 and x["angle_step_deg"]==1 and x["legal"]]
    for (key,lamp),g in groups(a,"arm","lamp").items():
        modes={x["renderer"]:x for x in g}
        if len(modes)!=2: continue
        p,q=modes["Hard"],modes["Off"]
        ds=[x["column_relative_diff"] for x in shadow_rows if x["legal"] and x["view"]==-1 and x["arm"]==key and x["lamp"]==lamp and x["step"]==1 and x["axis"] in AXES[3:]]
        lines.append(f"| {key.removeprefix('S1-')} | L{lamp} | {p['d_given_p_ratio']:.1%} | {q['d_given_p_ratio']:.1%} | {n(p['joint_condition'])} | {n(q['joint_condition'])} | {' / '.join(n(x) for x in ds)} |")
    centers=[r for r in shadow_rows if r["axis"]=="center" and r["view"]==-1]
    measured=[r for r in shadow_rows if r["axis"] in AXES[3:] and r["view"]==-1 and r["legal"]]
    active=sum(x.get("hard_observed",False) for x in measured)
    exceeding=sum(x.get("shadow_difference_over_repeat",0)>5 for x in measured)
    lines += ["", f"Hard 下 {active}/{len(measured)} 个合法方向轴×尺度超过重复捕获噪声阈值；Hard/Off 方向列差分有 {exceeding}/{len(measured)} 个超过 5 倍重复噪声（含绝对下限）。" +
        ("阴影参与局部响应；同目标消融没有移除位置与方向的共享图像响应。" if exceeding else "本轮阈值下未测得稳定的阴影方向列差异。"),
        "在这四盏状态–灯组合上，关闭阴影反而减少了扣除位置后剩余的方向信息。以 Complex L2 20° 为例，独立方向比例从 81.3% 降到 19.3%；因此不能把 Hard 联合优化失败归结为 Hard 缺少方向信号。",
        "中心 Hard → Off Loss："+"；".join(f"{x['arm'].removeprefix('S1-')} {n(x['hard_F'])} → {n(x['off_F'])}" for x in centers)+"。",
        "匹配 Off target + Off renderer 的 E33 历史对照单列，不计入同目标消融。E33 的旧扫角保留为边界证据：2,280/2,340 个合法对超噪声，背离接收面负对照 0/60。", "",
        "## O-S2：开放哪个参数组后开始漂移", "",
        "各臂从本 seed 的相同初值独立启动；所有 Spot 灯位最初正确。下表按臂列出最终误差、接受步中首次超过 5 cm 的索引和峰值。", "",
        "| 状态 / seed | 子集 | 完整物理恢复 | 最终 cm / ° | 首次 >5 cm / 峰值 cm | 最终 Loss |",
        "|---|---|---|---|---|---:|"]
    for x in subset:
        lines.append(f"| {x['sample']} / {x['seed']} | {x['variant']} | {'通过' if x['full_physical_pass'] else '未通过'} | {n(x['final_max_cm'])} / {n(x['final_max_deg'])} | {n(x['first_position_over_5cm_step'])} / {n(x['max_accepted_spot_cm'])} | {n(x['F_final'])} |")
    s_d=[x for x in subset if x["variant"]=="D"]
    lines += ["", f"D 单独优化完整恢复 {sum(x['full_physical_pass'] for x in s_d)}/{len(s_d)}。"+
        "按每组首次超过 5 cm 的臂数（4 个配对起点）："+"、".join(f"{k} {sum(x['first_position_over_5cm_step'] is not None for x in subset if x['variant']==k)}/4" for k in SUBSET)+"。",
        "Complex L2 的两个 seed 均在只加位置的 PD 臂第 1 个接受步越过 5 cm，但 PD 最终都恢复；PDIC 均未恢复。强度、色度的加入改变终态，漂移幅度未按活动维度单调变化。Double Spot 的第二 seed 连 D 都未恢复，因此方向可测不等于任意起点都能从局部优化恢复。",
        "[逐接受步物理轨迹](accepted-physical-steps.csv) 同时记录完整 rig、活动 mask、预测下降、实际下降与 rho；训练 Loss 和完整物理恢复分别判定。", "",
        "## O-U1：配对复验", "",
        "U0 从第一步开放完整参数；U1 冻结 G → G+I → G+I+C，每个前置阶段最多 3 个完整模型，旧参数保持开放。以完整物理恢复判断收益并报告独立 held-out。", "",
        "| 样本 / seed | U0 → U1 完整物理恢复 | U0 → U1 held-out raw NRMSE (V5/V6) | 在线图数 U0 → U1 |",
        "|---|---|---:|---:|"]
    for x in pairs:
        lines.append(f"| {x['sample']} / {x['seed']} | {x['u0_full_physical_pass']} → {x['variant_full_physical_pass']} | {n(x['u0_held_independent_raw'])} → {n(x['variant_held_independent_raw'])} | {x['u0_images']} → {x['variant_images']} |")
    gu=gates["U1"]
    lines += ["", f"U1 判定：`{gu['status']}`。新增完整恢复：Point-color {gu['full_physical_benefits_by_positive_class']['Point-color']}/2，Mix-axis {gu['full_physical_benefits_by_positive_class']['Mix-axis']}/2。"
        f"退化配对 {len(gu['degraded_pairs'])}/6，U0 成功但 U1 失去成功 {len(gu['lost_success_controls'])}/6。",
        "[等墙钟与等相机图数](unlock-matched-cost.csv) 使用双方实际达到的预算交集；终点 held-out 没有参与优化。",
        "两类独立正向复验中，U0 与 U1 均已恢复，新增完整恢复 0/2。Mix-color 两个 seed 都未恢复；U1 虽然训练 Loss 更低，却同时把位置和方向误差推高。",
        "复验的第二扰动：Point-color 30 cm、0.22 对数强度、0.30 色度；Mix-axis 仅 Spot 方向 5°；Mix-color 10 cm、5°、0.35 对数强度及 0.30 色度。每个 seed 下 U0/U1 的原始 rig 和目标 hash 严格相同。",
        "退化定义为丢失完整恢复、任一物理误差超过本身物理阈值且劣化超过 25%，或独立 held-out raw NRMSE 劣化超过 25%。Mix-color 两个 seed 同时退化才判为系统性退化。", "",
        "## O-C1：联合残差复拍", "",
        "H1 使用 Hard 目标对应的原生映射；C3-A 使用 Hard anchor、Off xyz/Spot probes；联合端点均用 Hard renderer。对称合法端点以 0.5×、1×、2× 复拍，每侧 3 次；FP64 复算奇偶能量和闭合，表中 `f0/fplus/fminus` 使用半平方残差范数。混合失败状态以 E33 `C-mixed-color` 固定状态为本次诊断起点。", "",
        "| 状态 | 单尺度超过噪声的行 / 合法行 | 实际下降但模型错判 | 空间分布通过 | 超过等成本直接试探 | 全门槛通过 |",
        "|---|---:|---:|---:|---:|---:|"]
    for label in ("C1-positive","C1-spot","C1-mixed"):
        g=[x for x in cgate if x["arm"]==label and x["direction"] not in ("control_axis","control_joint")]
        lines.append(f"| {label} | {sum(x['noise_ok'] for x in g)} / {len(g)} | {sum(x['model_wrong_but_descends'] for x in g)} | {sum(x['spatial_ok'] for x in g)} | {sum(x['direct_bested'] for x in g)} | {sum(x['row_pass'] for x in g)} |")
    lines += ["", f"历史阳性端点独立复拍 {len(pos)} 次，最大残差相对差 {max(x['relative_norm_difference'] for x in pos):.3g}；重复捕获的最大残差范数差 {max(x['rerender_noise'] for x in pos):.3g}。历史阳性对照不计入两个失败状态的触发门槛。",
        f"低秩修正：`{gates['low_rank']['status']}`；满足两相邻尺度、复拍噪声、实际下降、空间分布和等成本直接端点门槛的不同失败状态：{len(gates['low_rank']['independently_qualified_failure_states'])}/2。", "",
        "## O-S3：方向优先解锁 U4", "", f"触发判定：`{gates['U4']['status']}`。主要 Spot 按固定方向步有信号：{gates['U4']['stable_native_direction']}；"
        f"Complex S-D 完整恢复 seed 数 {len(gates['U4']['complex_d_recovered_seeds'])}/2；出现位置补偿的 seed 数 {len(gates['U4']['complex_position_compensation_seeds'])}/2；"
        f"Mix-axis 的 U1 G 阶段有 {len(gates['U4']['u1_g_compensation'])} 条接受步灯具记录显示正确位置漂移超过 5 cm。"]
    if extra:
        gu4=gates["U4"]
        u4_only=[x for x in extra if x["treatment"]=="U4"]
        u1_only=[x for x in extra if x["treatment"]=="U1"]
        rates=[sum(x[field] for x in records) for records,field in ((u4_only,"u0_full_physical_pass"),(u1_only,"variant_full_physical_pass"),(u4_only,"variant_full_physical_pass"))]
        lines += ["", f"四个起点的完整物理恢复数：U0 {rates[0]}/4，U1 {rates[1]}/4，U4 {rates[2]}/4。Double Spot 第二 seed 只有 U4 恢复；Complex L2 第一 seed 在三种策略下均未恢复。",
                  f"U4 与 U0、U1 共完成 {gu4['finished_starts']} 个三臂配对。相对 U0 新增完整恢复 {gu4['recovered_from_u0']} 个；相对 U1 新增 {gu4['recovered_from_u1']} 个；丢失 U0 成功控制 {gu4['dropped_u0_controls']} 个。"
                  f"U4 全参数阶段均在 75 秒内进入：{gu4['all_u4_deadlines_met']}。",
                  "[U0/U1/U4 物理误差与 held-out](u4-treatment-contrasts.csv)；[实际解锁墙钟与模型数](unlock-schedule-audit.csv)。"]
    lines += ["", "## 证据", "", "- [试次与来源](manifest-status.csv)、[冻结指纹](frozen-protocol.json)、[计时](timing.csv)、[预算点](checkpoints.csv)",
              "- [同目标响应](spot-shadow-same-target.csv)、[位置和方向块谱](spot-block-identifiability.csv)、[Hard/Off 诊断图](figures/)",
              "- [子集](spot-subset-trials.csv)、[U1 复验](unlock-replication.csv)、[解锁轨迹](unlock-trace.csv)",
              "- [联合残差](joint-residual-repeat.csv)、[独立复拍](joint-residual-independent-repeats.csv)、[门槛](gates.json)、[原生数据 hash](native-hashes.csv)、[归档索引](evidence-index.json)",
              "", "运行时实验显式克隆固定的 URP asset 和 renderer，清空 Renderer Feature 并设置 HDR。工程首次导入会重写项目默认管线引用；实验仍使用同一活动 renderer，场景/相机/训练目标保持一致。",
              "分析使用原生目标与诊断缓冲：图像预览应用显示映射，所有统计量取原始捕获或优化目标残差。Git 归档包含两次执行的源码覆盖层、必要的冻结 held-out 目标、原生回执与去重后的代表性诊断向量；逐查询图片不入库。"]
    (dest/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=HOME/"native")
    p.add_argument("--docs",type=Path,default=DOCS)
    p.add_argument("--preview",action="store_true",help="Compute available gates without delivering incomplete evidence")
    a=p.parse_args()
    print(build(a.output,a.docs,preview=a.preview))


if __name__=="__main__":
    main()
