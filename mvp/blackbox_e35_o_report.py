"""Verify and package the E35-O experiment, keeping render cost separate from diagnostics."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import gzip
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np

from blackbox_e26 import digest, dump, read, rows
from blackbox_e29 import sha
from blackbox_e29_report import encode_target, decode_target
from blackbox_e32_o_report import verify_native, wilson, matching, rig_arrays
from scipy.optimize import linear_sum_assignment
from blackbox_e33_o_report import rig_stats, metric
from blackbox_e34_o_report import conditional, frozen_mask
from blackbox_e35_o import BASE, CONTROLS, HOME, OLD, E34, ROOT
from blackbox_e35_o_diagnostics import numeric, old_run, s_gate, c_gate, u_gate, vector

DEST=ROOT/"docs/blackbox-e35-o"
TIMES=(60,120,180,240,300)
IMAGES=(4725,9450,14175)
FIXED={"R":("R-GT-A","R-GT-B","R-U4-single","R-U4-mixed"),
       "S1":("S1-complex-original","S1-complex-stall","S1-double-original","S1-new-mixed"),
       "C":("C1-positive","C1-spot","C1-mixed","C-independent","C-success")}


def table(path,data,default=()):
    fields=list(dict.fromkeys(k for row in data for k in row)) or list(default)
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(data)


def f64(a): return hashlib.sha256(np.asarray(a,dtype="<f8").tobytes()).hexdigest()


def checkpoints(a,r,qs,eligible):
    data=[]
    for kind,marks,fld,qfld in (("s",TIMES,"completed_s","completed_s"),("images",IMAGES,"images","total_images")):
        for mark in marks:
            completed=max(numeric(z[qfld]) for z in qs)
            reached=(r["optimizationSeconds"]>=mark and (mark!=300 or r["stop"]=="wall_clock")) if kind=="s" else completed>=mark
            prefix=[z for z in eligible if numeric(z[fld])<=mark] if reached else []
            best=min(prefix,key=lambda z:float(z["f"])) if prefix else None
            data.append(dict(arm=a["id"],kind=kind,checkpoint=mark,status="reached" if reached else "unreached",
                F=None if best is None else float(best["f"]), images=None if best is None else int(best["images"]),
                seconds=None if best is None else float(best["completed_s"]),pass_=None if best is None else best["pass"]=="1"))
    return data


def physical_matching(c,theta,scene):
    p,l,col,d,spot=rig_arrays(c,theta,scene)
    q,m,g,e,_=rig_arrays(c,c['truth'],scene)
    cones=np.zeros((len(spot),2))
    gt_cones=cones.copy()
    for i,lamp in enumerate(c['active']):
        if not spot[i]: continue
        j=42+5*c['e28Spots'].index(lamp)+3
        cones[i]=np.asarray(theta[j:j+2])*[80,98]
        gt_cones[i]=np.asarray(c['truth'][j:j+2])*[80,98]
    dist=np.linalg.norm(p[:,None]-q[None,:],axis=2)
    direction=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(d[:,None],e[None,:]),axis=2),d@e.T))
    power=np.abs(np.expm1(l[:,None]-m[None,:]))
    color=np.abs(col[:,None]-g[None,:]).max(axis=2)
    aperture=np.abs(cones[:,None]-gt_cones[None,:]).max(axis=2)
    eligible=(spot[:,None]==spot[None,:]) & (dist<=.05) & (direction<=3) & (power<=.05) & (color<=.05) & (aperture<=3)
    i,j=linear_sum_assignment(~eligible)
    return dict(same_type_full_pass=bool(eligible[i,j].all()),same_type_full_count=int(eligible[i,j].sum()))


def metrics(a,c,r,p,meta):
    eligible,inp=verify_native(a,c,r,p)
    scene=read(p/"scene.json"); lay=rows(p/"layout-audit.csv"); dims=len(lay)
    if scene["unity"]!="2022.3.62f3c1" or scene["urp"]!="14.0.12" or scene["graphics"]!="Direct3D11" or scene["colorSpace"]!="Linear":
        raise ValueError(f"Wrong renderer/version: {a['id']}")
    query=rows(p/"budget-queries.csv"); images=sum(int(x["query_images"]) for x in query)
    replay=rows(p/"e32-target-repeat.csv")
    if any(z["first_hash"]!=z["second_hash"] or float(z["first_raw"])>1e-14 for z in replay):
        raise ValueError(f"Training GT/native capture drift: {a['id']}")
    if len(replay)!=3: raise ValueError("Training view count changed")
    for k in ("truth","initial"):
        # Native hash also exists in each receipt (raw binary64, before JSON representation).
        if not np.allclose(inp[k],r[k],atol=4e-16,rtol=0): raise ValueError(f"Native rig drift {a['id']}: {k}")
    ident=a["id"]
    m=dict(arm=ident,stage=a["stage"],gt=c.get("e35GT","historical"),distribution=c.get("e35Distribution"),
           seed=c.get("e35NominalSeed"),actual_seed=c.get("e28InputSeed"),variant=f"U{a.get('e33Unlock',0)}",
           model=a.get("e35Columns") or a["method"],dim=dims,stop=r["stop"],status="completed_pass" if r["pass"] else "completed_fail",
           pass_=r["pass"],legal=r["legal"],initial_F=r["initialLoss"],final_F=r["loss"],seconds=r["optimizationSeconds"],
           images=images,models=r["models"],accepted=r["accepted"],full_unlock_incomplete=r.get("e33FullUnlockIncomplete",False),
           target_sha256=r["targetSha256"],native_initial_sha256=inp["initialFloat64Sha256"],native_truth_sha256=inp["truthFloat64Sha256"],
           source_sha256=r["sourceSha256"])
    visual=rows(p/"view-metrics.csv")
    perlamp=[]
    for kind,d,v in (("initial",r["initial"],None),("final",r["final"],None)):
        agg,ls=rig_stats(c,d,scene)
        m.update({kind+"_"+k:v for k,v in (agg | matching(c,d,scene) | physical_matching(c,d,scene)).items()})
        for lamp in ls: perlamp.append(dict(arm=ident,phase=kind,images=v,**lamp))
        for space,vs,w in (("train",{0,1,2},448),("held",{5,6},896)):
            for mapping in ("raw","log","display"):
                val=metric(visual,mapping+"_nrmse",kind,vs,w)
                if val is None: raise ValueError(f"Missing {space} readback {ident}")
                m[kind+"_"+space+"_"+mapping]=val
    trace=[]; pre=None; full=0; phase_models=Counter(); phase_accepted=Counter(); peaks={}; histories=defaultdict(list)
    for z in rows(p/"e33-unfreeze.csv"):
        mask=np.array([v=="1" for v in z["mask"].split(";")]); pose=vector(z["theta"])
        if len(mask)!=dims or (pre is not None and np.any(pre & ~mask)):
            raise ValueError(f"Nonmonotonic activity mask: {ident}")
        locked=frozen_mask(lay,c,mask,pose)
        if any(abs(pose[k]-r["initial"][k])>4e-16 for k in locked): raise ValueError(f"Frozen parameter drift {ident}")
        opens=pre is not None and np.any(mask & ~pre)
        pre=mask
        phase=z["event"]
        if phase=="model":
            phase_models[z["groups"]]+=1
            if mask.all(): full+=1
        if phase=="accepted": phase_accepted[z["groups"]]+=1
        trace.append(dict({k:v for k,v in z.items() if k!='gram'},opens_new_axes=opens,
                          gram_in_native_ledger=bool(z['gram']),locked_native_float64_sha256=f64([pose[k] for k in locked])))
        if phase in ("start","accepted","stop") or opens:
            error=rig_stats(c,pose,scene)[1]
            for lamp in error:
                histories[lamp["lamp"]].append(lamp)
                j=lamp["lamp"]
                peaks[j]=max(peaks.get(j,0),lamp["position_cm"])
                if opens or (phase=="accepted" and sum(phase_accepted.values())<=3):
                    perlamp.append(dict(arm=ident,phase=phase,images=z["images"],stage_groups=z["groups"],movement_groups="opened" if opens else "existing",**lamp))
    if a["policy"]=="e33-unlock" and not trace: raise ValueError(f"Missing active-set trace {ident}")
    if a.get("e33Unlock")==4:
        if any(phase_models[x]>2 for x in ("D","DP","DPI")): raise ValueError(f"U4 model cap failed: {ident}")
        if not full and not m["full_unlock_incomplete"]: raise ValueError(f"No full model or incomplete flag {ident}")
    for lamp,h in histories.items():
        for k in ("position_cm","angle_deg","relative_intensity","color_error"):
            best=min(h,key=lambda z:z[k]); worst=max(h,key=lambda z:z[k]);
            perlamp.append(dict(arm=ident,phase="drift",lamp=lamp,type=h[0]["type"],metric=k,peak=worst[k],minimum=best[k],final_minus_min=h[-1][k]-best[k]))
    m.update(full_models=full,phase_models=";".join(f"{k}:{v}" for k,v in phase_models.items()),
             phase_accepts=";".join(f"{k}:{v}" for k,v in phase_accepted.items()),peak_position_cm=max(peaks.values(),default=None),
             first_pass_s=r["firstPassSeconds"],first_incumbent_pass_s=r["firstIncumbentSeconds"],
             first_pass_images=r["firstPassCamera"],first_incumbent_pass_images=r["firstIncumbentCamera"])
    prof=rows(p/'profiling.csv')[0]
    phases={k:float(prof[k]) for k in ('render_s','readback_s','mapping_fd_s','gram_gradient_s','solve_s','gpu_sync_s')}
    timing=dict(arm=ident,stage=a["stage"],mode="online",wall_s=r["seconds"],online_s=r["optimizationSeconds"],
        overhead_s=r["e31SetupSeconds"],evaluation_s=r["e31RetakesSeconds"],online_images=images,audit_images=r["auditCameras"],
        held_evaluation_images=r["acceptanceCameras"],model_builds=r["models"],budget_s=r["e31BudgetSeconds"],stop=r["stop"],
        eligible_images=sum(int(x['query_images']) for x in query if x['budget_eligible']=='1'),
        dispatch_overrun_s=r['e31OverrunSeconds'],**phases)
    return m,trace,perlamp,timing,checkpoints(a,r,query,eligible),eligible


def clipping(path, trace):
    models={}; old=None
    for row in trace:
        if row['event']!='model': continue
        m=np.array([v=='1' for v in row['mask'].split(';')])
        if old is not None and np.any(m & ~old): models[row['models']]=(row['groups'],m,old)
        old=m
    ret=[]
    for r in rows(path/'branch-trace.csv'):
        if r['model'] not in models or r['source']!='full': continue
        group,m,old=models[r['model']]
        u,z,p=map(lambda k:np.array(vector(r[k])),('unclipped_step','radius_step','step_normalized'))
        if not (len(u)==len(z)==len(m)==len(p)): raise ValueError(f"Clipping ledger widths differ: {path.name}")
        if np.any(p[~m]!=0): raise ValueError(f"Inactive step changed: {path.name}")
        def limit(ids):
            return float(np.linalg.norm(u[ids]-z[ids])),float(np.linalg.norm(z[ids]-p[ids]))
        nr,nc=limit(m & ~old);oR,oC=limit(old)
        ret.append(dict(arm=path.name,groups=group,model=r['model'],images=r['cameras'],new_axes=int(np.sum(m & ~old)),
                        new_radius_clip=nr,new_constraint_clip=nc,old_radius_clip=oR,old_constraint_clip=oC,
                        accepted=r['accepted'],constraint=r['constraint'],lambda_logged_in='unlock-trace.csv'))
    return ret


def decompose_gram(g):
    eigen,v=np.linalg.eigh((g+g.T)/2)
    if eigen[0]<-max(1e-17,1e-10*eigen[-1]): raise ValueError("Native Gram is not PSD")
    return (np.sqrt(np.maximum(eigen,0))[:,None] * v.T)


def jacobian_condition(out):
    result=[]
    for p in sorted((out/"arms").glob("S1-*")):
        layout=rows(p/"layout-audit.csv")
        reg=rows(p/"e35-shadow-grams.csv")
        if not reg: continue
        d=len(layout)
        scales=np.array([(.01 if z["coordinate"] in "XYZ" else 1)/(float(z["maximum"])-float(z["minimum"])) for z in layout])
        for r in reg:
            g=np.asarray(vector(r["gram"])).reshape(d,d)*scales[:,None]*scales[None,:]
            j=decompose_gram(g)
            for lamp in sorted({int(z["lamp"]) for z in layout if z["coordinate"]=="SpotTangentU"}):
                D=[i for i,z in enumerate(layout) if int(z["lamp"])==lamp and z["coordinate"].startswith("SpotTangent")]
                P=[i for i,z in enumerate(layout) if int(z["lamp"])==lamp and z["coordinate"] in "XYZ"]
                others=[i for i in range(d) if i not in D]
                block=j[:,D]
                for tol in (1e-6,1e-5,1e-7):
                    for cond,inds in (("P",P),("full_other",others)):
                        x=conditional(j[:,inds],block,tol)
                        if isinstance(x,tuple): x=x[0]
                        sv=np.linalg.svd(x,compute_uv=False)
                        gv=np.linalg.svd(j,compute_uv=False)
                        result.append(dict(arm=p.name,model=r["model"],view=r["view"],lamp=lamp,conditioned_on=cond,rtol=tol,
                           total=np.linalg.norm(block),conditional=np.linalg.norm(x),fraction=np.linalg.norm(x)/max(np.linalg.norm(block),1e-30),
                           min_sv=sv[-1],rank=int(np.sum(sv>tol*sv[0])),global_min_sv=gv[-1],global_rank=int(np.sum(gv>tol*gv[0]))))
    return result


def collect_arms(out):
    ans={}
    for path in sorted(out.glob("realized-*.json")):
        d=read(path)
        for a in d["arms"]: ans[a["id"]]=(a,d["cases"][a["case"]],d["code"])
    return ans


def contrast(m,eligible):
    out=[]
    grouped=defaultdict(dict)
    for a in m:
        if a["stage"]=="U": grouped[a["gt"],a["seed"],a["distribution"]][a["variant"]]=a
    for (gt,seed,dist),v in grouped.items():
        if len(v)!=3: continue
        for comp in ("U0","U1"):
            l,r=v[comp],v["U4"]
            for field,prefix in (("seconds","completed_s"),("images","images")):
                cap=min(l[field],r[field],300) if field=="seconds" else min(l[field],r[field]); winners=[]
                for a in (l,r):
                    data=[z for z in eligible[a["arm"]] if float(z[prefix])<=cap]
                    winners.append(min(data,key=lambda z:float(z["f"])) if data else {})
                out.append(dict(gt=gt,seed=seed,distribution=dist,versus=comp,matched_cost_kind=field,matched_cost=cap,
                    F_other=winners[0].get("f"),F_U4=winners[1].get("f"),pass_other=winners[0].get("pass"),pass_U4=winners[1].get("pass"),
                    final_pass_other=l["pass_"],final_pass_U4=r["pass_"],final_held_ratio=r["final_held_raw"]/max(l["final_held_raw"],1e-30)))
    return out


def strata(m):
    g=defaultdict(list)
    for r in m:
        if r["stage"]=="U": g[r["gt"],r["distribution"],r["variant"]].append(r)
    out=[]
    for (gt,dist,variant),rs in sorted(g.items()):
        good=sum(r["pass_"] for r in rs); lo,hi=wilson(good,len(rs))
        out.append(dict(gt=gt,distribution=dist,variant=variant,success=good,n=len(rs),wilson95_low=lo,wilson95_high=hi,
            held_raw_min=min(r["final_held_raw"] for r in rs),held_raw_max=max(r["final_held_raw"] for r in rs)))
    return out


def stall(out):
    design=read(out/"stall-replay.json") if (out/"stall-replay.json").is_file() else {}
    why=[]; ret=[]
    for origin,d in design.items():
        p=out/"arms"/f"T-retake-{origin}"
        replay=rows(p/"e35-stall-retakes.csv")
        center=[float(x["F"]) for x in replay if x["endpoint"]=="solver_center"]
        old_path,old=old_run(origin)
        logs=rows(old_path/"budget-queries.csv")
        for z in d["rows"]:
            t=next((l for l in reversed(logs) if l["total_images"]==z["cameras"]),{})
            why.append(dict(z,original_stop=old["stop"],elapsed_s=t.get("completed_s"),
                            images_used=z["cameras"],sha256_original_result=sha(old_path/"result.json")))
        for z in replay:
            corr=next((x for x in d["rows"] if z["endpoint"]==f"trial_{x['terminal_trial']}"),None)
            ret.append(dict(z,origin=origin,comparison="Hard versus Off at exact replay pose",reason="center" if corr is None else corr["reason"],
                            gain=min(center)-float(z["F"]) if center else None,center_repeat_range=max(center)-min(center) if center else None))
    return why,ret


def archive(dest,groups):
    members={}; archives={}
    for name,entries in groups.items():
        if not entries: continue
        with zipfile.ZipFile(dest/name,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for key,fp in sorted(entries.items()):
                raw=fp.read_bytes(); encoded=raw; record={}
                if key.endswith(('.rgb','.f32.gz')):
                    if key.endswith('.f32.gz'):
                        record['native_container_sha256']=hashlib.sha256(raw).hexdigest()
                        raw=gzip.decompress(raw)
                        key=key.removesuffix('.gz')
                    encoded=encode_target(raw); key+='.xor32shuffle'
                    record.update(codec='xor32shuffle',decoded_sha256=hashlib.sha256(raw).hexdigest(),decoded_bytes=len(raw))
                z.writestr(key,encoded)
                members[key]=dict(record,archive=name,sha256=hashlib.sha256(encoded).hexdigest(),bytes=len(encoded))
        archives[name]=dict(bytes=(dest/name).stat().st_size,sha256=sha(dest/name))
        if archives[name]["bytes"]>95_000_000: raise ValueError(f"Archive above repository ceiling: {name}")
    return dict(members=members,archives=archives)


def verify(dest):
    idx=read(dest/"evidence-index.json")
    for name, archive in idx["archives"].items():
        p=dest/name
        if p.stat().st_size!=archive["bytes"] or sha(p)!=archive["sha256"]: raise ValueError(f"Archive hash: {name}")
        with zipfile.ZipFile(p) as z:
            if set(z.namelist())!={k for k,v in idx["members"].items() if v["archive"]==name}:
                raise ValueError(f"Archive membership: {name}")
            for key in z.namelist():
                b=z.read(key); expected=idx["members"][key]
                if len(b)!=expected["bytes"] or hashlib.sha256(b).hexdigest()!=expected["sha256"]: raise ValueError(f"Archive payload: {key}")
                if expected.get('codec')=='xor32shuffle':
                    decoded=decode_target(b)
                    if len(decoded)!=expected['decoded_bytes'] or hashlib.sha256(decoded).hexdigest()!=expected['decoded_sha256']:
                        raise ValueError(f"Decoded native payload: {key}")
    for key,value in idx.get("files",{}).items():
        if sha(dest/key)!=value: raise ValueError(f"Loose evidence hash: {key}")
    print(f"Verified {len(idx['archives'])} archives and {len(idx['members'])} members.")


def figures(out,dest,ms):
    from PIL import Image, ImageDraw
    keep={r["arm"] for r in ms if r["stage"]=="U" and r["distribution"]=="B"}
    f=dest/"figures"; f.mkdir(exist_ok=True)
    outputs=[]
    for gt in "AB":
        for seed in (35001,35009):
            prefix=f"U-{gt}-{seed}-B-U"
            chosen=[prefix+v for v in ("0","1","4")]
            if any(x not in keep for x in chosen): continue
            ps=[out/"arms"/chosen[0]/(x+"-held.png") for x in ("gt","initial")]+[out/"arms"/x/"final-held.png" for x in chosen]
            if not all(p.is_file() for p in ps): continue
            w,h=420,240
            panel=Image.new("RGB",(w*2,(h+22)*3),(22,25,31)); draw=ImageDraw.Draw(panel)
            for j,(p,label) in enumerate(zip(ps,("Ground truth","Joint perturbation","U0: fully joint","U1: G first","U4: D first"),strict=True)):
                x,y=(j%2)*w,(j//2)*(h+22)
                draw.text((x+7,y+5),label,fill=(240,240,246))
                with Image.open(p) as im:
                    panel.paste(im.convert("RGB").resize((w,h),Image.Resampling.LANCZOS),(x,y+22))
            name=f"heldout-{gt}-{seed}-B.png"; panel.save(f/name,optimize=True)
            outputs.append(f"figures/{name}")
    return outputs


def make_readme(dest,status,ms,rtrip,shadow,cond,twhy,tr,cnew,cpar,slopes,number_control,gates,timing,figs,s2pairs):
    lines=["# E35-O：方向优先解锁、原生阴影与停滞", "",
           "冻结 E34-O `144e24c`。E35 在 Unity 2022.3.62f3c1 / URP 14.0.12 的原生 Linear HDR RGB 上优化：3 个拟合视角，2 个独立留出视角。GT、灯具匹配和留出只用于离线评价。所有计时试次串行，每臂上限 300 s；目标生成与复拍单独计量。", ""]
    u=[x for x in ms if x["stage"]=="U"]
    lines += [f"**执行情况：** U {len(u)}/24 臂；S1 {len({x['arm'] for x in shadow})}/4 状态；T {len({x['origin'] for x in twhy})}/6 状态；C {len(cpar)}/5 状态。" , "",
              "## R：输入与执行回归",""]
    for k in "AB":
        reg=[x for x in rtrip if x["arm"]==f"R-GT-{k}"]
        on=[x for x in reg if x["mode"]=="Hard"]
        off=[float(x["raw"]) for x in reg if x["mode"]=="Off"]
        if on:
            lines.append(f"- GT-{k}：{len(on)}/10 次 Hard round-trip，Raw NRMSE 最大 {max(float(x['raw']) for x in on):.2e}，同进程独立重拍逐视角哈希一致；Hard/Off Raw 差为 {min(off):.2%}–{max(off):.2%}（训练视角）。")
    lines += ["- U4 固定状态回归覆盖单 Spot 和七灯混合的四个掩码、已开启轴的 Gram 交叉块及原生状态冻结。2/2/2 模型上限、75 s 全开与停滞提前解锁用实际调度代码验证。默认 U4 对新轴恢复初始半径；顺序比较包含这项处理。历史四项控制保留核验引用，不计入新成功数。", "", "## U：U4 在联合误差下的独立泛化", "",
              "A 只扰动方向（20°）；B 叠加 10/20 cm、|ΔlogI|=0.25/0.35、|Δlog 色比|=0.20/0.30。同种子 A/B 使用相同实际方向。GT-A 为 Complex 两盏彩色 Spot；GT-B 为 Room 的 4 Point + 3 Spot、48 维。", "",
              "| GT / 分布 | U0 | U1 | U4 |", "|---|---:|---:|---:|"]
    for gt in "AB":
        for dist in "AB":
            counts=[]
            for variant in ("U0","U1","U4"):
                rr=[r for r in u if (r['gt'],r['distribution'],r['variant'])==(gt,dist,variant)]
                counts.append(f"{sum(r['pass_'] for r in rr)}/{len(rr)}")
            lines.append(f"| GT-{gt} / {dist} | "+" | ".join(counts)+" |")
    lines += ["", "| B 起点 | 臂 | 最大位置 / 方向误差 | 留出 Raw | 时间 / 图数 |", "|---|---|---:|---:|---:|"]
    for z in sorted((z for z in u if z["distribution"]=="B"),key=lambda r:(r["gt"],r["seed"],r["variant"])):
        lines.append(f"| {z['gt']}/{z['seed']} | {z['variant']} | {z['final_max_cm']:.2f} cm / {z['final_max_deg']:.2f}° | {z['final_held_raw']:.3%} | {z['seconds']:.2f} s / {z['images']} |")
    for dist in "AB":
        x=[{r["variant"]:r for r in u if r["gt"]==k and r["seed"]==s and r["distribution"]==dist} for k in "AB" for s in (35001,35009)]
        x=[z for z in x if len(z)==3]
        summary=[]
        for other in ("U0","U1"):
            gained=sum(z["U4"]["pass_"] and not z[other]["pass_"] for z in x)
            lost=sum(z[other]["pass_"] and not z["U4"]["pass_"] for z in x)
            summary.append(f"相对 {other} 新增 {gained}、丢失 {lost}")
        lines += ["",f"- {dist}：U4 "+"；".join(summary)+"。"]
    seven_direction=[z for z in u if z['gt']=='B' and z['distribution']=='A']
    if any(z['pass_'] for z in seven_direction):
        pass_rows=[z for z in seven_direction if z['pass_']]
        detail="；".join(f"{z['seed']}/{z['variant']} 首次达标 incumbent {z['first_incumbent_pass_s']:.1f} s，最终留出 {z['final_held_raw']:.3%}" for z in pass_rows)
        lines.append("- 七灯方向对照的通过试次："+detail+"。")
    for row in sorted((z for z in u if z['gt']=='B' and z['distribution']=='B' and z['variant']=='U4'),key=lambda x:x['seed']):
        base=next(z for z in u if (z['gt'],z['distribution'],z['seed'],z['variant'])==('B','B',row['seed'],'U0'))
        lines.append(f"- 七灯联合扰动 {row['seed']}：U0 → U4 留出 Raw {base['final_held_raw']:.3%} → {row['final_held_raw']:.3%}；位置最大误差 {base['final_max_cm']:.1f} → {row['final_max_cm']:.1f} cm。")
    if gates["U"]["status"]=="triggered":
        lines.append("- B 达到探索性门槛；trust 对照单列，不将联合恢复增益全部归因于活动维数。")
    else:
        lines.append("- B 未同时满足新增恢复、控制不丢失与留出门槛。该矩阵没有支持 U4 对联合扰动的推广。trust 控制未触发。")
    lines += ["- 两个种子是同一 GT 内的重复。分层样本数和描述性 Wilson 区间见 `u4-strata.csv`；等时间和等图数使用实测 incumbent，见 `u4-matched-cost.csv`。", "",
              "## S：额外的阴影方向信息能否改善真实提案", ""]
    groups=defaultdict(list)
    for z in shadow:
        if z["status"]=="legal" and z["damping"]=="fixed": groups[z["arm"],z["model"]].append(float(z["actual"]))
    lines+= ["| 固定状态 | J0 | JD | JP | JPD | H1 |", "|---|---:|---:|---:|---:|---:|"]
    for k in FIXED["S1"]:
        vals=[]
        for v in ("J0","JD","JP","JPD","H1"):
            a=groups[k,v]
            vals.append(f"{max(a):.4g}" if a else ("=JPD" if any(z["arm"]==k and z["model"]==v and z["status"]=="alias_JPD" for z in shadow) else "—"))
        lines.append(f"| {k.removeprefix('S1-')} | "+" | ".join(vals)+" |")
    lines += ["", "表值为各模型在同一 Hard 中心、相同 damping 和 trust、1 / 1⁄2 / 1⁄4 三个合法端点中最大实测 ΔF；正值为下降。每个不同端点重复 3 次。原生 damping 对照和图数另记。", ""]
    for k in FIXED["S1"]:
        vals={m:[z['fraction'] for z in cond if z['arm']==k and z['model']==m and z['rtol']==1e-6 and z['view']=='all' and z['conditioned_on']=='full_other'] for m in ('J0','JD')}
        if vals['J0'] and vals['JD']:
            lines.append(f"- {k.removeprefix('S1-')}：扣除其它全部活动列后，方向范数保留率 J0 {min(vals['J0']):.1%}–{max(vals['J0']):.1%}，JD {min(vals['JD']):.1%}–{max(vals['JD']):.1%}。")
    if gates["S"]["selected"]:
        lines += ["",f"{gates['S']['selected']} 在 {len(gates['S']['wins'][gates['S']['selected']])}/4 个固定状态胜过 J0，达到跨 fixture 门槛。S2："]
        for s in s2pairs:
            lines.append(f"- {s['case']}：物理通过 {int(s['base_pass'])} → {int(s['pass_'])}；留出 Raw {s['base_raw']:.3%} → {s['raw']:.3%}。")
        lines.append(f"- JD 在 {sum(x['raw']<x['base_raw'] for x in s2pairs)}/{len(s2pairs)} 例降低留出误差，新增物理通过 {sum(x['pass_'] and not x['base_pass'] for x in s2pairs)}/{len(s2pairs)}。U4 交互状态："+gates.get("SU4",{}).get("status","未判定")+"。")
    else: lines += ["", "没有候选在两个不同 fixture 上重复胜出，S2 未触发。条件化方向信息与实际联合提案收益分开判定。"]
    counts=Counter(x["reason"] for x in twhy)
    exceptions=[x for x in tr if x.get("gain") is not None and x["reason"]!="center" and x["gain"]>max(1e-12,3*x['center_repeat_range'])]
    lines += ["", "## T：停止标签的实际含义", "",
              f"历史最后完整模型共 {len(twhy)} 个 trial："+"；".join(f"{k} {v}" for k,v in sorted(counts.items()))+"。",
              f"{len(tr)} 条中心/端点 Hard 复拍，{len(exceptions)} 条提案复拍显示超噪声下降。未合法或被筛掉的步不能解释为已实测不下降；有限端点也不证明局部极小值。", "",
              "## C：低秩修正能否生成真实的新提案", "",
              "| 固定状态 | 稳定秩 | C2 新提案 | 相对同成本直接试探 | 同一点预测误差更低 |", "|---|---:|---|---:|---|"]
    by={x['arm']:x for x in cpar}
    for z in gates['C']['checks']:
        lines.append(f"| {z['arm']} | {by.get(z['arm'],{}).get('rank','—')} | {z['c2']} | "+(f"{z['margin']:+.4g}" if 'margin' in z else "—")+f" | {z.get('lower_error','—')} |")
    if slopes:
        reliable=sum(z['status']=='stable' for z in slopes)
        rat=[float(z['correction_change'])/float(z['correction_norm']) for z in slopes if float(z.get('correction_norm') or 0)>0]
        lines += ["",f"{reliable}/{len(slopes)} 个方向通过双尺度稳定性门槛。实测跨尺度变化 / 修正范数为 {min(rat):.2f}–{max(rat):.2f}，高于冻结的 0.50 上限；不把不稳定斜率送入 C2。"]
    if number_control:
        x=number_control[0]
        lines.append(f"同一历史阳性状态的独立数值控制保留了秩 {x['columns']}：显式与低秩 Gram 最大差 {float(x['parity_h']):.2e}、梯度最大差 {float(x['parity_g']):.2e}。该控制不生成 C2，也不计入在线门槛。")
    if gates['C']['status']=='not_triggered':
        lines += ["", "可重复、超出直接试探的 C2 提案没有在规定的独立困难状态上同时成立，C 在线矩阵未触发。这不是一次在线优化失败。"]
    else: lines += ["", "C2 固定状态达到了独立提案门槛；在线试次状态单列于 `manifest-status.csv`。"]
    lines += ["", "集中度是诊断量。保留逐视角、top-1 像素、top-1% 像素能量与去热点诊断；原目标及接受规则保持不变。E34 原门槛记录保留原样。", "",
              "## 成本与证据", ""]
    live=[z for z in timing if z['mode']=='online']
    if live:
        lines += [f"{len(live)} 个新在线臂共 {sum(z['online_s'] for z in live):.2f} 秒、{sum(z['online_images'] for z in live):,} 幅原生训练图。最长 {max(z['online_s'] for z in live):.2f} 秒；停止标签："+"，".join(f"{k}×{v}" for k,v in sorted(Counter(z['stop'] for z in live).items()))+"。", ""]
    hit=[z for z in live if z['stop']=='wall_clock']
    if hit:
        limiting=max(hit,key=lambda z:z['online_s'])
        lines += [f"{len(hit)} 臂触及 300 s。最慢臂 `{limiting['arm']}` 的映射/有限差分 {limiting['mapping_fd_s']:.1f} s、Gram/梯度 {limiting['gram_gradient_s']:.1f} s、渲染及读回 {limiting['render_s']+limiting['readback_s']:.1f} s。截止时间后完成的在途查询记账，但不具备 incumbent 资格。", ""]
    lines += ["[运行状态](manifest-status.csv) · [门槛](gates.json) · [成本账本](timing.csv) · [配对结果](u4-generalization.csv) · [S 提案](shadow-model-proposals.csv) · [T 分类](stall-reason-audit.csv) · [C 提案](correction-new-proposals.csv) · [证据索引](evidence-index.json)", ""]
    lines.append("二进制证据按原始 RGB/残差字节做可逆压缩；索引同时校验压缩内容与解码内容。保留各状态中心、LM 两端点及独立七灯状态的弱方向向量；全 Gram、逐试探与弱方向端点参数在原生账本。四张图为独立留出视角 5 的对照，未归档逐查询截图。")
    lines.append("")
    for f in figs: lines.append(f"- [独立留出对照 {Path(f).stem}]({f})")
    (dest/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def build(out,dest):
    dest.mkdir(parents=True,exist_ok=True)
    arms=collect_arms(out); d=read(out/"manifest-design.json")
    games={}; m=[]; t=[]; check=[]; perlamp=[]; trace=[]; clip=[]; status=[]; eligible={}; newinputs={}; stage_files=defaultdict(list)
    proto={p.name:read(p) for p in out.glob("frozen-protocol-e35-*.json") if p.name.endswith(("-r4.json","-r5.json"))}
    for a,c,code in arms.values():
        ident=a["id"]; p=out/"arms"/ident; receipt=p/"result.json"
        if not receipt.exists():
            status.append(dict(arm=ident,stage=a["stage"],status="blocked",reason="No native receipt")); continue
        r=read(receipt)
        if r["sourceSha256"]!=code: raise ValueError(f"Runtime source receipt mismatch {ident}")
        s=dict(arm=ident,stage=a["stage"],stop=r["stop"],status="completed_diagnostic",source_sha256=code,target_sha256=r["targetSha256"])
        if r["status"]!="completed":
            s.update(status="blocked",reason=r.get("reason","")); status.append(s); continue
        for q in p.glob('e35-*.csv'): stage_files[q.name]+=rows(q)
        if ident=='C-numeric-native': stage_files['e33-correction.csv']+=rows(p/'e33-correction.csv')
        tp=out/"targets"/(c["e28Target"]+".json"); meta=read(tp)
        if r["targetSha256"]!=meta["hash"] or sha(tp.with_suffix(".rgb"))!=meta['framesSha256']:
            raise ValueError(f"Target hash {ident}")
        camera=rows(p/"observation-cameras.csv")
        cam=[{k:v for k,v in y.items() if k!="arm"} for y in camera]
        obs=out/"observations"/(c["e28Target"]+".rgb")
        a_hash=sha(obs)
        if obs.with_suffix(".sha256").read_text().strip()!=a_hash: raise ValueError(f"Observation hash {ident}")
        registration=dict(e28_target=c['e28Target'],target_sha256=meta['hash'],raw_payload_sha256=meta['framesSha256'],observation_sha256=a_hash,
            target_unity=meta["unity"],target_gpu=meta["gpu"],target_driver=meta["driver"],scale=meta['scale'],camera_matrix_sha256=digest(cam),views=cam)
        if c["e28Target"] not in games:
            with tp.with_suffix(".rgb").open("rb") as low, obs.open("rb") as held:
                for v,z in enumerate(cam):
                    f=low if v<3 else held
                    b=f.read(12*int(z["width"])*int(z["height"]))
                    if hashlib.sha256(b).hexdigest()!=z["target_sha256"]:
                        raise ValueError(f"Per-view target payload mismatch: {ident}/V{v}")
                if held.read(1): raise ValueError("Extra observation bytes")
        previous=games.setdefault(c["e28Target"],registration)
        if registration!=previous: raise ValueError(f"Pairing view/scale mismatch: {ident}")
        inp=read(p/"frozen-render-inputs.json")
        newinputs[ident]=dict(source_sha256=code,training=registration['target_sha256'],camera_matrix_sha256=registration['camera_matrix_sha256'],
                             initial64=inp['initialFloat64Sha256'],truth64=inp['truthFloat64Sha256'])
        if a["stage"] in ("U","S2","SU4","Utrust","C-online"):
            q,tr,pl,ti,ck,e=metrics(a,c,r,p,meta)
            m.append(q); t.append(ti); check+=ck; perlamp+=pl; trace+=tr; clip+=clipping(p,tr); eligible[ident]=e
            s.update(status=q["status"],seconds=q['seconds'],models=q['models'],images=q['images'])
        else:
            if r['stop']=='low_rank_numeric_parity_failed': s.update(reason=r['stop'])
            t.append(dict(arm=ident,stage=a["stage"],mode="fixed_state",wall_s=r["seconds"],diagnostic_s=r["optimizationSeconds"],
                        audit_images=r["auditCameras"],model_builds=r["models"],stop=r["stop"]))
        status.append(s)
    primary=[z for z in m if z['stage']=='U']
    planned={a['id'] for a in d['U']}
    if {z['arm'] for z in primary}!=planned:
        raise ValueError(f"Full U matrix not verified; missing {sorted(planned-{z['arm'] for z in primary})}")
    for gt in "AB":
        for seed in d['seeds']:
            pair_a=arms[f"U-{gt}-{seed}-A-U0"][1]
            pair_b=arms[f"U-{gt}-{seed}-B-U0"][1]
            if pair_a['initial'][:42]!=pair_a['truth'][:42] or pair_a['initial'][42:]!=pair_b['initial'][42:]:
                raise ValueError(f"U A/B perturbation drift {gt}/{seed}")
            for dist in 'AB':
                arms_in_triplet=[z for z in primary if (z['gt'],z['seed'],z['distribution'])==(gt,seed,dist)]
                for key in ('target_sha256','native_initial_sha256','native_truth_sha256','dim'):
                    if len({z[key] for z in arms_in_triplet})!=1:
                        raise ValueError(f"Paired inputs disagree for {gt}/{seed}/{dist}/{key}")
    parity=stage_files['e35-unlock-parity.csv']
    if len(parity)!=8 or any(z['native_frozen']!='1' or z['legal']!='1' for z in parity):
        raise ValueError('Required U4 native frozen-axis parity missing')
    # The all-active proposal at the frozen one-Spot starting state must equal the archived U0 proposal.
    old,_=old_run('U4-complex-L2-34001-U0')
    prev=next(z for z in rows(old/'branch-trace.csv') if z['model']=='1' and z['source']=='full')
    old_F=float(prev['branch_before'])-float(prev['actual'])
    full=next(z for z in parity if z['arm']=='R-U4-single' and z['groups']=='DPIC')
    rel=abs(float(full['baseline_proposal_F'])-old_F)
    stage_files['u0-original-parity.csv'].append(dict(reused=old.name, archived_original_F=old_F, native_proposal_F=full['baseline_proposal_F'],
                    abs_error=rel, acceptance_match=prev['accepted']=='1' and float(prev['branch_before'])>float(full['baseline_proposal_F'])))
    if rel>max(1e-10,1e-7*old_F): raise ValueError('Original archived U0 parity exceeds native replay tolerance')
    for label in CONTROLS:
        path,r=old_run(label)
        status.append(dict(arm=label,stage="R",status="alias",origin=path.name,reason="E34 control; exact run reused",
            source_sha256=r['sourceSha256'],target_sha256=r['targetSha256'],original_result_sha256=sha(path/"result.json")))
    for z in stage_files['e35-shadow-proposals.csv']:
        if z['status']=='alias_JPD': status.append(dict(arm=z['arm']+'-H1',stage="S1",status="alias",origin=z['arm']+'-JPD'))
    gates=read(out/"launch-gates-e35.json") if (out/"launch-gates-e35.json").exists() else dict(S=s_gate(out,d),C=c_gate(out),U=u_gate(out,d))
    gates['R']=dict(status="completed",hard_round_trip_max_nrmse=1e-7,repeat_requires_identical_hash=True,original_u0_proposal_tolerance="max(1e-10, 1e-7*F_archived)")
    gates['old_c_gate']=dict(source=BASE,path="docs/blackbox-e34-o/gates.json",sha256=sha(E34/"gates.json"))
    int_file=out/"shadow-interaction-gate.json"; s2pairs=[]
    if int_file.is_file():
        gates['SU4']=read(int_file); s2pairs=gates['SU4']['edges']
        for p in s2pairs:
            status.append(dict(arm=p['new']+'-baseline',stage="S2",status="alias",origin=p['baseline'],reason="Exact frozen start, target, views and budget"))
    else: gates['SU4']={"status":"not_triggered"}
    for k,stage in (("S","S2"),("SU4","SU4"),("C","C-online"),("U","Utrust")):
        if gates[k]['status']=='not_triggered': status.append(dict(arm=stage,stage=stage,status="not_triggered"))
        elif not any(z['stage']==stage for z in status): status.append(dict(arm=stage,stage=stage,status="blocked",reason="Gate triggered, native online receipts unavailable"))
    blocked=[x for x in status if x['status']=='blocked']
    cond=jacobian_condition(out); tw,tr=stall(out); figs=figures(out,dest,m)
    for name,rows_ in (('e35-shadow-proposals.csv',stage_files['e35-shadow-proposals.csv']),
                       ('e35-correction-new.csv',stage_files['e35-correction-new.csv'])):
        for row in rows_:
            key='step' if name=='e35-shadow-proposals.csv' else 'chart_dx'
            if not row.get(key): continue
            layout=rows(out/'arms'/row['arm']/'layout-audit.csv')
            units=[float(x['maximum'])-float(x['minimum']) for x in layout]
            row['physical_axis_steps']=';'.join(f'{a*b:.14g}' for a,b in zip(vector(row[key]),units,strict=True))

    t.extend(dict(arm=p.name.removeprefix('process-').removesuffix('.json'),stage="batch",mode="whole_process",wall_s=read(p)['wall_seconds'],
                  process_exit=read(p)['return_code']) for p in sorted(out.glob('process-*.json')) if p.name.endswith('-r5.json'))
    t.extend(dict(arm=k,stage="R",mode="target_capture",audit_images=v['target_cameras']) for k,v in
             [(c['e28Target'],{'target_cameras':read(out/'targets'/(c['e28Target']+'.json'))['targetCameras']}) for c in d['gt'].values()])
    sets={"manifest-status":status,"u4-generalization":[z for z in m if z['stage']=='U'],"u4-strata":strata(m),"u4-matched-cost":contrast(m,eligible),
          "unlock-trace":trace,"unlock-parity":stage_files["e35-unlock-parity.csv"],"u0-original-parity":stage_files["u0-original-parity.csv"],"unlock-physical":perlamp,"unlock-trial-clip":clip,
          "round-trip":stage_files["e35-round-trip.csv"],"spot-shadow-model-parity":stage_files["e35-shadow-parity.csv"],
          "spot-conditional-full-jacobian":cond,"shadow-model-proposals":stage_files["e35-shadow-proposals.csv"],
          "shadow-model-trials":[z for z in m if z['stage'] in ('S2','SU4')],"shadow-model-pairs":s2pairs,
          "stall-reason-audit":tw,"stall-endpoint-retakes":tr,"correction-parity":stage_files['e35-correction-parity.csv'],
          "correction-new-proposals":stage_files['e35-correction-new.csv'],"correction-symmetric-probes":stage_files['e35-correction-slopes.csv'],
          "correction-numeric-control":stage_files["e33-correction.csv"],"correction-online-trials":[z for z in m if z['stage']=='C-online'],"u4-trust-trials":[z for z in m if z['stage']=='Utrust'],
          "timing":t,"checkpoints":check}
    for k,v in sets.items(): table(dest/(k+'.csv'),v,default=('arm','status'))
    proto_data=dict(preregistration=d, source_receipts=proto, parent_sha256=sha(OLD/"frozen-protocol-u4.json"),
          native_renderer=dict(mode="Forward+",features=0,additional_shadows="Hard",additional_atlas=2048,medium_tile=256,shadow_distance=22,
                               render_scale=1,msaa=1,linear=True,hdr_color_bits=64),
          round_trip=dict(tolerance=1e-7,preflight_reason="Measured cross-process ~1e-8 Raw NRMSE in GT-B before optimization; same-state native repeats exact; original target not replaced."))
    dump(dest/"frozen-protocol.json",proto_data)
    dump(dest/"manifest.json",dict(d,realized=sorted(arms),statuses=dict(Counter(z['status'] for z in status)),
        required_U=24,actual_U=sum(z['stage']=='U' for z in m),blocked=blocked))
    dump(dest/"frozen-inputs-index.json",dict(targets=games,arms=newinputs,sampling=read(out/"sampling-ledger.json")))
    dump(dest/"gates.json",gates)
    groups=defaultdict(dict)
    for a,_,_ in arms.values():
        p=out/"arms"/a['id']
        for q in p.iterdir():
            if q.suffix in ('.csv','.json','.txt'):
                groups['native-ledgers.zip'][q.relative_to(out).as_posix()]=q
            if q.name.endswith('.f32.gz') and (a['id']=='C-independent' or '-weak_' not in q.name):
                groups['native-residuals-'+a['id']+'.zip'][q.relative_to(out).as_posix()]=q
    keep=("sampling-ledger.json","frozen-starts.json","stall-replay.json","frozen-protocol-e35-o-r4.json","frozen-protocol-e35-o-r5.json")
    for p in out.iterdir():
        if p.name in keep or p.name.startswith(('realized-','source-e35-o-r4','source-e35-o-r5','source-overlay-e35-o-r4','source-overlay-e35-o-r5','job-freeze-gt-and-primary-starts','process-freeze-gt-and-primary-starts')):
            groups['native-ledgers.zip'][p.name]=p
    for p in (out/"targets/fixtures").rglob('*.csv'):
        groups['native-ledgers.zip'][p.relative_to(out).as_posix()]=p
    for k,c in d['gt'].items():
        h=c['e28Target']; groups[f"frozen-native-GT-{k}.zip"].update({p.relative_to(out).as_posix():p for p in
            [out/'targets'/(h+'.rgb'),out/'targets'/(h+'.json'),out/'observations'/(h+'.rgb'),out/'observations'/(h+'.sha256')]})
    idx=archive(dest,groups)
    idx['files']={p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file() and p.name!='evidence-index.json' and p.suffix!='.zip' and p.name!='README.md'}
    dump(dest/"evidence-index.json",idx)
    make_readme(dest,status,m,stage_files['e35-round-trip.csv'],sets['shadow-model-proposals'],cond,tw,tr,sets['correction-new-proposals'],sets['correction-parity'],sets['correction-symmetric-probes'],sets['correction-numeric-control'],gates,t,figs,s2pairs)
    verify(dest)
    print(f"U {sum(z['stage']=='U' for z in m)}/24; status {dict(Counter(z['status'] for z in status))}; blocked: {[z['arm'] for z in blocked]}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HOME/'native')
    parser.add_argument('--dest',type=Path,default=DEST)
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    verify(a.dest) if a.verify else build(a.output,a.dest)


if __name__=='__main__':
    main()
