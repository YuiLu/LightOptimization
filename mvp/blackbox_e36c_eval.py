"""Independent native image evaluation for the actual initial and final L0 rig."""

from collections import Counter
from pathlib import Path

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_metrics import rig_hash
from blackbox_e33c_report import write_json
import blackbox_e36c_analysis as analyze
import blackbox_e36c_inputs as plan
import blackbox_e36c_native as native
from blackbox_e36c_trials import native_call_partial, relative_metrics

PHASE="independent-view-retakes"
SETS=("A-near-support","B-development","B-independent-and-controls","C-view-factorial",
      "C-exact-and-near","C-Bstar","D-fixed-dual-start")


def recovery_rows(args):
    rows,starts=[],[]
    for phase in SETS:
        src=args.work/f"{phase}-result.json"
        if src.is_file():
            data=e32.load(src)
            rows.extend(data["rows"])
            starts.extend(data["starts"])
    return rows,starts


def evaluate(args,frozen):
    rows,starts=recovery_rows(args)
    lookup={r["id"]:r for r in rows}
    jobs=[]
    held=dict(frozen["held"])
    new_held=args.work/"B-new-held.json"
    if new_held.is_file():
        held.update(e32.load(new_held))
    configs=frozen["configs"]
    targets={}
    unique={}
    for start in starts:
        case=start["case"]
        target_id=start["case_id"]
        train_ids=start["views"]
        hd=held[case]
        view_ids=tuple(train_ids)+tuple(hd["views"])
        if len(set(view_ids))!=len(view_ids):
            raise ValueError(f"A held-out camera leaked into training: {case}")
        key=(case,target_id)
        if key not in targets:
            hpath=args.work/hd["folder"]
            target=native.fmap(args.work/"blind/targets"/f"{target_id}.rgb",1,len(train_ids))[0]
            held_rgb=native.fmap(hpath/"pixels.rgb",1,len(hd["views"]))[0]
            held_camera=e32.load(hpath/"scene.json")["camera_ids"]
            targets[key]=dict(target=np.concatenate((target,held_rgb)),views=view_ids,scales=start["scales"]+[native.scale(v) for v in held_rgb],
                              cameras=start["camera_matrices"]+held_camera,train_count=len(train_ids),held_file=str(hpath.relative_to(args.work)))
        if case in configs:
            cfg=configs[case]
        else:
            cfg=frozen["independent"][case]["config"]
        for stage,rig,expected in (("initial",start["rig_native_parameters"],start["initial_hash"]),("final",start["final"],start["final_hash"])):
            if rig_hash(rig)!=expected:
                raise ValueError(f"Retake pose hash changed: {start['id']}/{stage}")
            identity=(case,view_ids,expected)
            ident=f"{start['id']}-{stage}"
            if identity not in unique:
                unique[identity]=ident
                jobs.append(plan.job(cfg,ident,case,view_ids,rig=rig))
    out=native_call_partial(args,args.work/"evaluator",PHASE,"e36-frame",jobs)
    values=[]
    summary={}
    rendered=set()
    for s in starts:
        ident=s["id"]
        case=s["case"]
        row=lookup[ident]
        target=targets[case,s["case_id"]]
        stats={}
        for stage,key in (("initial","initial_hash"),("final","final_hash")):
            path=out/unique[case,target["views"],s[key]]
            if not (path/"complete").is_file():
                stats[f"{stage}_visual_status"]="blocked"
                continue
            receipt=e32.load(path/"capture.json")
            camera=e32.load(path/"scene.json")["camera_ids"]
            if camera!=target["cameras"]:
                raise ValueError(f"Independent native retake changed camera matrices: {path.name}")
            shots=native.fmap(path/"pixels.rgb",1,len(camera))[0]
            if e32.sha(shots.tobytes())!=receipt["frame_hash"]:
                raise ValueError(f"Retake RGB hash changed: {path}")
            met=relative_metrics(target["target"],shots,target["scales"])
            trains=target["train_count"]
            training_F=float(np.mean(np.asarray(met["log"][:trains])**2))
            recorded=row[f"{stage}_Hard_F"]
            delta=abs(training_F-recorded)
            stats[f"{stage}_visual_status"]="completed" if delta<=2e-6 else "retake_training_F_changed"
            stats[f"{stage}_visual_training_F_abs_delta"]=delta
            stats[f"{stage}_visual_sha256"]=receipt["frame_hash"]
            stats[f"{stage}_retake_id"]=path.name
            stats[f"{stage}_retake_images_evaluator"]=receipt["images"] if path.name not in rendered else 0
            rendered.add(path.name)
            for j,v in enumerate(target["views"]):
                values.append(dict(id=ident,case=case,stage=stage,view=v,role="train" if j<trains else "held",
                                   raw_NRMSE=met["raw"][j],log_NRMSE=met["log"][j],display_NRMSE=met["display"][j],
                                   scale=target["scales"][j],image_sha256=receipt["frame_hash"]))
            for label,metrics in met.items():
                for part,group in (("train",metrics[:trains]),("held",metrics[trains:])):
                    stats[f"{stage}_{part}_{label}_NRMSE"]=float(np.sqrt(np.mean(np.asarray(group)**2)))
                    stats[f"{stage}_{part}_{label}_worst_NRMSE"]=float(max(group))
        summary[ident]=stats
    result=dict(view_rows=values,arm_metrics=summary,unique_native_retakes=len(rendered),evaluator_jobs=len(jobs))
    write_json(args.work/"view-fidelity.json",result)
    print("Independent retakes:",len(rendered),"unique native receipts;",len(values),"view-metrics rows",flush=True)
    return result
