"""Native dictionary acquisition and repeatability controls for E36-C."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_report import write_csv
from blackbox_e33c_report import write_json
import blackbox_e34c as e34
import blackbox_e36c_inputs as plan

CHANNELS=448*256*3
PRIMARY="A-dictionaries"
EXTRA="B-development-dictionaries"
MULTI="C-view-dictionaries"
VERIFY="C-exact-position-dictionaries"
A_EXACT="A-exact-position-dictionaries"
C_TARGETS="C-training-targets-legal"


def fmap(path,count,views=1):
    if path.stat().st_size!=count*views*CHANNELS*4:
        raise ValueError(f"Invalid F32 frame length: {path}")
    return np.memmap(path,dtype="<f4",mode="r",shape=(count,views,CHANNELS))


def scale(rgb):
    positive=rgb[rgb>0]
    if not len(positive):
        raise ValueError("A camera target has no positive HDR energy")
    i=int(np.ceil(.90*len(positive)))-1
    return max(1e-8,float(np.partition(positive,i)[i]))


def slog(data,scale_value):
    return np.copysign(np.log1p(np.abs(data)/scale_value),data)


def compare_frames(reference,candidate,target,s,signal=None):
    a=reference.astype(np.float64)
    b=candidate.astype(np.float64)
    diff=b-a
    t=target.astype(np.float64)
    la,lb,lt=(slog(x,s) for x in (a,b,t))
    log_energy=np.inner(lt,lt)+1e-12
    d1,d2=la-lt,lb-lt
    return dict(raw_absolute_l2=float(np.linalg.norm(diff)),raw_max_abs=float(np.max(np.abs(diff))),
                raw_relative_l2=float(np.linalg.norm(diff)/max(np.linalg.norm(a),1e-12)),
                response_relative_l2=float(np.linalg.norm(diff)/max(signal or np.linalg.norm(a),1e-12)),
                raw_F_delta=float(abs(diff@(a+b-2*t))/(t@t+1e-12)),
                log_relative_l2=float(np.linalg.norm(lb-la)/max(np.linalg.norm(la),1e-12)),
                log_F_delta=float(abs(np.inner(d2,d2)-np.inner(d1,d1))/log_energy))


def repeat_audit(args,frozen):
    rows=[]
    gate={}
    ev=args.work/"evaluator"
    panels=[(key,"R-repeat") for key in plan.REPEAT_POOLS]
    if (ev/"R-stage-isolated-2/stage256-3433/complete").is_file():
        panels.append(("stage256-3433","R-stage-isolated"))
    if (ev/"R-complex-noise-2/complex512-3301/complete").is_file():
        panels.append(("complex512-3301","R-complex-noise"))
    for key,panel in panels:
        p=frozen["pools"][key]
        target=fmap(args.work/"blind/targets"/f"{p['case']}.rgb",1)[0,0]
        s=scale(target)
        locations=[ev/f"{panel}-{i}"/key for i in range(3)]
        baseline=fmap(locations[0]/"repeat.f32",30)
        first_rows=e32.table(locations[0]/"frames.csv")
        base_meta=first_rows[3:13]
        base_scene=e32.load(locations[0]/"scene.json")
        active=[]
        for j,folder in enumerate(locations):
            meta=e32.table(folder/"frames.csv")
            actual=fmap(folder/"repeat.f32",30 if j==0 else 10)
            sc=e32.load(folder/"scene.json")
            if any(base_scene[k]!=sc[k] for k in ("camera_ids","scene_hash","pipeline_hash","renderer_hash","gpu")):
                raise ValueError(f"Renderer or camera changed across R repeats: {key}")
            for idx,stage in enumerate(("startup","dark","dark-check")):
                native=e32.load(folder/"capture.json")
                buffer=fmap(folder/(stage+".f32"),1)
                summary=compare_frames(baseline[0,0],buffer[0,0],target,s)
                rows.append(dict(pool=key,panel=panel,initialization=j,repeat=-1,stage=stage,column=-1,original_id=-1,
                    reference_sha256=base_meta[0]["sha256"],measured_sha256=meta[idx]["sha256"],
                    atlas_slots=meta[idx]["atlas_slots"],atlas_matches_base=int(base_meta[0]["atlas_slots"]==meta[idx]["atlas_slots"]),
                    norm=meta[idx]["frame_l2"],seconds=meta[idx]["seconds"],views=native["views"],**summary))
            for idx,buf in enumerate(actual):
                col=idx%10
                m=meta[3+idx]
                ref=base_meta[col]
                signal=float(np.linalg.norm(baseline[col,0].astype(float)-baseline[0,0])) if col else None
                summary=compare_frames(baseline[col,0],buf[0],target,s,signal=signal)
                gate_ok=summary["raw_relative_l2"]<=plan.REL_TOL and summary["log_F_delta"]<=plan.LOG_TOL
                active.append(gate_ok)
                rows.append(dict(pool=key,panel=panel,initialization=j,repeat=idx//10,stage=m["stage"],column=col-1,
                    original_id=plan.REPEAT_IDS[col-1] if 1<=col<=8 else -1,reference_sha256=ref["sha256"],measured_sha256=m["sha256"],
                    atlas_slots=m["atlas_slots"],atlas_matches_base=int(ref["atlas_slots"]==m["atlas_slots"]),
                    norm=m["frame_l2"],seconds=m["seconds"],views=1,accepted_post_warm=int(gate_ok),**summary))
        first=gate.get(key)
        gate[key]=dict(passed=all(active),panel=panel,tests=len(active),failures=sum(not b for b in active),
                       post_warm_hash_flips=sum(r["reference_sha256"]!=r["measured_sha256"] for r in rows if r["pool"]==key and r["panel"]==panel and r["repeat"]>=0),
                       startup_anomalies=sum(r["raw_relative_l2"]>plan.REL_TOL or r["log_F_delta"]>plan.LOG_TOL
                                             for r in rows if r["pool"]==key and r["panel"]==panel and r["stage"]=="startup"))
        if first is not None:
            gate[key]["first_panel"]=first
    write_csv(args.report/"dictionary-repeat.csv",rows)
    write_json(args.work/"R-gates.json",gate)
    print("R capture panel:",gate,flush=True)
    return gate


def capture_dictionaries(args,frozen,keys,stage,*,pool_key=None, exact=None, views=(0,)):
    jobs=[]
    locations={}
    for key in keys:
        p=frozen["pools"][key]
        vcase=p["case"] if len(views)==1 else p["case"]+"-v3"
        stem=key if pool_key is None else pool_key(key)
        fields=dict(seed=p["seed"])
        if exact is not None:
            fields["pool_override"]=[l["p"] for l in exact[p["case"]]]
        elif "positions" in p:
            fields["pool_override"]=p["positions"]
        else:
            fields["pool_size"]=p["count"]
        jobs.append(plan.job(p["config"],stem,vcase,views,**fields))
        locations[key]=stem
    out=e32.call(args,args.work/"blind",stage,"e36-dictionary",jobs)
    return {key:out/stem for key,stem in locations.items()}


def run_ab_capture(args,frozen):
    gates=repeat_audit(args,frozen)
    allowed=lambda keys:tuple(k for k in keys if gates.get(k,{"passed":True})["passed"])
    return (capture_dictionaries(args,frozen,allowed(plan.A_POOLS+plan.ORACLE_POOLS),PRIMARY) |
            capture_dictionaries(args,frozen,allowed(("alchemist256-3509","museum256-3527","museum256-3541")),EXTRA))


def repeat_stage_isolated(args,frozen,truth):
    isolated_repeat(args,frozen,truth,"stage256-3433","R-stage-isolated")


def isolated_repeat(args,frozen,truth,key,tag):
    p=frozen["pools"][key]
    for idx,count in enumerate((3,1,1)):
        task=plan.job(p["config"],key,p["case"],rig=truth[p["case"]],seed=p["seed"],e36_repeats=count,
                      pool_override=[p["positions"][i] for i in plan.REPEAT_IDS])
        e32.call(args,args.work/"evaluator",f"{tag}-{idx}","e36-repeat",[task])


def margin_noise_calibration(args,frozen,truth):
    e32.dump(args.work/"A-margin-noise-protocol.json",dict(pool="complex512-3301",
        use="Measure the objective noise scale for Complex replacement margins; keep the original R limits and use the existing U512 pool/seed.",
        count=8,indices=plan.REPEAT_IDS,ratio_floor=1e-15))
    isolated_repeat(args,frozen,truth,"complex512-3301","R-complex-noise")
    return repeat_audit(args,frozen)


def views_targets(args,frozen,truth):
    e32.dump(args.work/"C-camera-calibration.json",dict(room_T2_before=plan.CAMERAS["room"][1],
             room_T2_after=plan.pose_fields({"scene":"room"}),reason="initial Room pose intersected Cabinet's collider at the 6 cm preflight",
             changes_made_before_candidate_or_lm=True,prior_capture_status="room view 6 rejected by Collider"))
    jobs=[plan.job(frozen["pools"][key]["config"],key,frozen["pools"][key]["case"],plan.VIEWS3,
                   rig=truth[frozen["pools"][key]["case"]],e36_repeats=1) for key in plan.C_POOLS]
    out=e32.call(args,args.work/"evaluator",C_TARGETS,"e36-frame",jobs)
    frozen_views={}
    for key in plan.C_POOLS:
        p=frozen["pools"][key]
        case=p["case"]
        path=out/key
        captured=fmap(path/"pixels.rgb",1,3)[0]
        again=fmap(path/"repeat.rgb",1,3)[0]
        base=args.work/"blind/targets"/f"{case}.rgb"
        archived=fmap(base,1)[0,0]
        checks=[compare_frames(a,b,a,scale(a)) for a,b in zip(captured,again)]
        baseline=compare_frames(archived,captured[0],archived,scale(archived))
        if any(r["raw_relative_l2"]>plan.REL_TOL or r["log_F_delta"]>plan.LOG_TOL for r in checks+[baseline]):
            raise ValueError(f"C initialized target differs from the frozen static view: {case}")
        # T0 uses the exact published frame in both the one-view and three-view experiments.
        full=base.read_bytes()+captured[1:].tobytes()
        e34.put(args.work/"blind/targets"/f"{case}-v3.rgb",full)
        frozen_views[case]=dict(hash=e32.sha(full),views=plan.VIEWS3,scales=[scale(archived),*(scale(a) for a in captured[1:])],
                                original_T0_sha256=e32.sha_file(base),capture_repeat=checks,archived_T0_difference=baseline,
                                camera=e32.load(path/"scene.json")["camera_ids"])
    e32.dump(args.work/"C-observations.json",frozen_views)


def auxiliary_capture(args,frozen,truth):
    r=e32.load(args.work/"R-gates.json")
    a_keys=tuple(k for k in ("complex512-3301","room256-3319","stage256-3433") if r.get(k,{"passed":True})["passed"])
    capture_dictionaries(args,frozen,a_keys,A_EXACT,exact=truth)
    views_targets(args,frozen,truth)
    capture_dictionaries(args,frozen,plan.C_POOLS,MULTI,views=plan.VIEWS3)
    capture_dictionaries(args,frozen,plan.C_POOLS,VERIFY,exact=truth,views=plan.VIEWS3)


if __name__=="__main__":
    args=plan.args_for(argparse.ArgumentParser(description=__doc__))
    frozen=e32.load(args.work/"inputs.json")
    gates=repeat_audit(args,frozen)
    if not gates["stage256-3433"]["passed"] and gates["stage256-3433"]["panel"]=="R-repeat":
        repeat_stage_isolated(args,frozen,e32.load(args.work/"evaluator/gt.json"))
    run_ab_capture(args,frozen)
