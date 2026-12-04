"""Frozen inputs and native baseline runner for the E37 Candidate integration."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import blackbox_e32c as native
from blackbox_e32c_metrics import rig_hash
from blackbox_e34c import put
from blackbox_e35c_scene import stage
from blackbox_e36c_native import scale, fmap

ROOT = native.ROOT
WORK = ROOT / "results/e37c"
REPORT = ROOT / "docs/blackbox-e37-c-integration"
BASE = "0b04f0d2e565dde982a57d5bfba652fe8a9f099b"
SOURCE = "157f026cc7e1e31a0022bc033cefb64ff16417a7"
L0 = "96457d7a56842b6a8d0c1bdfe38dc11fab444c65"
BRANCH = "integration/e37-c-optimizer"
POINT_CASES = (
    ("room-near2-1109-C1", "E32-success"),
    ("complex-free2-1109-C1", "E32-success"),
    ("room256-3319-A0", "E36-natural-failure"),
    ("complex512-3301-A0", "E36-natural-failure"),
    ("D-e35-museum-k2-3509-G0-shared", "E35-candidate-success"),
    ("D-e35-alchemist-k2-3509-G0", "E35-candidate-success"),
)
HANDOFF = (
    ("room",3301,"E33","e33-room-seven-3301-G0"),
    ("room",3319,"E36","room256-3319-A0"),
    ("room",3337,"new","e37-room-seven-3337"),
    ("complex",3301,"E36","complex512-3301-A0"),
    ("complex",3319,"E36","complex1024-3319-A0"),
    ("complex",3337,"E36","complex512-3337-A0"),
)
MODES = ("L0-E31", "L0-E36-Experimental")


def git(*args):
    return native.git(*args)


def pinned(folder,name):
    p=ROOT/"docs"/folder/name
    if native.sha_file(p)!=native.sha(git("show",f"{BASE}:docs/{folder}/{name}")):
        raise ValueError(f"Frozen Candidate file differs: {p}")
    return p


def jsonl(data):
    return [json.loads(x) for x in data.splitlines() if x]


def tasks(archive,name="l0-replay.json"):
    data=json.loads(archive.read(name))
    return {x["id"]:x for x in data["tasks"]}


def archived_target(args,z,member,case,sha):
    raw=z.read(member)
    if native.sha(raw)!=sha:
        raise ValueError(f"Target payload mismatch: {member}")
    put(args.work/"blind/targets"/f"{case}.rgb",raw)
    return raw


def held(args,z,prefix,case):
    folder=args.work/"evaluator/held"/case
    for name in ("pixels.rgb","render.json","scene.json"):
        put(folder/name,z.read(f"{prefix}/{name}"))
    render=native.load(folder/"render.json")
    scene=native.load(folder/"scene.json")
    if render["target_hash"]!=native.sha_file(folder/"pixels.rgb"):
        raise ValueError(f"Frozen held-out RGB mismatch: {case}")
    return dict(target_hash=render["target_hash"], views=[x["id"] for x in scene["camera_ids"]], cameras=scene["camera_ids"])


def public_scope(x):
    return {k:x[k] for k in ("id","case_id","scene","scene_hash","target_hash","views","k","seed")}


def freeze(args):
    path=args.work/"preregistration.json"
    supplied=native.sha_file(args.spec) if args.spec else native.load(path)["spec_sha256"]
    observed=json.loads((args.work/"git-baseline.json").read_text(encoding="utf-8-sig")) if (args.work/"git-baseline.json").is_file() else {}
    native.dump(path,dict(spec_sha256=supplied,base=BASE,source=SOURCE,merge_base=L0,
        initial_git_snapshot=observed,regression=POINT_CASES,handoff=HANDOFF,default_backend=MODES[0],experimental_backend=MODES[1],
        raw_relative_l2=1e-5,log_F_drift=1e-10,trajectory_F_abs=1e-10,numeric_position_m=2e-6,numeric_power_abs=2e-6,
        held_NRMSE_abs=1e-5,checkpoints_s=[60,120,300],budget_s=300,
        timing_policy="Report exact queries and wall clock separately. No timing tolerance may excuse a changed model, proposal, stop or incumbent.",
        point_research_modes=["U0","U1","U4","U5"],stage_3433="repeatability gate, separate from the six primary controls"))


def prepare(args):
    freeze(args)
    if any(not (args.project/"Assets/Scenes"/f"{n}.unity").is_file() for n in native.SCENES.values()):
        native.restore(args.project)
    ext=stage(SimpleNamespace(project=args.project,work=ROOT/"results/e35c"))
    expected=native.load(pinned("blackbox-e36-c","manifest.json"))["frozen_renderer"]
    if expected["assets"]["Assets/Settings/URP-HighFidelity.asset"] != native.sha_file(args.project/"Assets/Settings/URP-HighFidelity.asset"):
        raise ValueError("Recorded Candidate Forward+ pipeline asset changed.")
    ref={"runs":{},"handoff":{},"held":{},"scene_sources":ext}
    truth={}
    bl=args.work/"blind"
    with zipfile.ZipFile(pinned("blackbox-e32-c","frozen-inputs.zip")) as a, \
         zipfile.ZipFile(pinned("blackbox-e32-c","native-evidence.zip")) as b:
        old=tasks(b,"blind/main.json")
        rigs={x["case_id"]:x["rig"] for x in json.loads(a.read("evaluator/core-held.json"))["tasks"]}
        for ident,cls in POINT_CASES[:2]:
            task=old[ident]
            case=task["case_id"]
            src=next(n for n in a.namelist() if n.endswith(f"/{case}/pixels.rgb") and "/core-train/" in n)
            archived_target(args,a,src,case,task["target_hash"])
            ref["held"][case]=held(args,a,f"evaluator/core-held/{case}",case)
            truth[case]=rigs[case]
            hist=json.loads(b.read(f"blind/main/{ident}/result.json"))
            ref["runs"][ident]=dict(task=task,role="run",category=cls,historical_final_pass=1,
                                    historical_initial_hash=hist["initial_hash"],historical_final_F=hist["final_F"])
    with zipfile.ZipFile(pinned("blackbox-e36-c","optimizer-blind-handoff.zip")) as a, \
         zipfile.ZipFile(pinned("blackbox-e36-c","independent-evaluator.zip")) as b, \
         zipfile.ZipFile(pinned("blackbox-e36-c","native-receipts.zip")) as n:
        old=tasks(a)
        starts={x["id"]:x for x in jsonl(a.read("optimizer-starts.jsonl"))}
        old_gt=json.loads(b.read("gt.json"))
        for ident,cls in POINT_CASES[2:4]:
            t=old[ident]
            key=t["case_id"]
            archived_target(args,a,f"targets/{key}.rgb",key,t["target_hash"])
            ref["held"][key]=held(args,b,f"held/{key}",key)
            truth[key]=old_gt[key]
            ref["runs"][ident]=dict(task=t,role="e36-l0",category=cls,historical_final_pass=0,
                                    historical_initial_hash=starts[ident]["initial_hash"],historical_final_F=None)
        for scene,seed,version,ident in HANDOFF:
            if version!="E36":
                continue
            t=old[ident]
            key=t["case_id"]
            start=starts[ident]
            folder=start["dictionary_origin"].replace("\\","/").removeprefix("blind/")
            pool=n.read(f"dictionaries/{folder}/pool.csv")
            check=rig_hash(t["rig"])
            if check!=start["initial_hash"]:
                raise ValueError("Archived E36-C selected start SHA differs")
            put(bl/"pools"/f"{scene}-{seed}.csv",pool)
            archived_target(args,a,f"targets/{key}.rgb",key,t["target_hash"])
            ref["handoff"][f"{scene}-{seed}"]=dict(task=t,start=start,version=version,source_id=ident)
    with zipfile.ZipFile(pinned("blackbox-e35-c","optimizer-blind-handoff.zip")) as a, \
         zipfile.ZipFile(pinned("blackbox-e35-c","new-geometry-evaluator.zip")) as b:
        gt=json.loads(b.read("D-frozen-gt.json"))
        old=tasks(a)
        starts={x["id"]:x for x in jsonl(a.read("candidate-starts.jsonl"))} if "candidate-starts.jsonl" in a.namelist() else {x["id"]:x for x in jsonl(a.read("optimizer-starts.jsonl"))}
        csv={r["id"]:r for r in native.table(pinned("blackbox-e35-c","trial-budget.csv"))}
        for ident,cls in POINT_CASES[4:]:
            t=dict(old[ident])
            key=t["case_id"]
            archived_target(args,a,f"targets/{key}.rgb",key,t["target_hash"])
            ref["held"][key]=held(args,b,f"D-held-static/{key}",key)
            truth[key]=gt[key]
            t.update(method="e37-frozen-handoff",e36_scales=[scale(fmap(bl/"targets"/f"{key}.rgb",1)[0,0])],
                     e36_pre_spent=float(csv[ident]["candidate_seconds"]))
            ref["runs"][ident]=dict(task=t,role="e36-l0",category=cls,historical_final_pass=1,
                                    historical_initial_hash=starts[ident]["initial_hash"],historical_final_F=float(csv[ident]["final_Hard_F"]))
    with zipfile.ZipFile(pinned("blackbox-e33-c","blind-inputs.zip")) as a, \
         zipfile.ZipFile(pinned("blackbox-e33-c","native-evidence.zip")) as z:
        ident="e33-room-seven-3301-G0"
        t=tasks(a)[ident]
        s={x["id"]:x for x in jsonl(a.read("candidate-starts.jsonl"))}[ident]
        pool=z.read(f"{ident}/online-pool.csv")
        put(bl/"pools/room-3301.csv",pool)
        ref["handoff"]["room-3301"]=dict(task=t,start=s,version="E33",source_id=ident)
        t=dict(ref["handoff"]["room-3319"]["task"])
        t.update(id="e37-room-seven-3337",seed=3337,method="e37-new-natural")
        t.pop("rig")
        t.pop("e36_pre_spent",None)
        ref["handoff"]["room-3337"]=dict(task=t,version="new",source_id=t["id"])
    native.dump(args.work/"evaluator/gt.json",truth)
    native.dump(args.work/"frozen-inputs.json",ref)
    return ref,truth


def cases_by_role(ref):
    for role in ("run","e36-l0"):
        yield role,[ref["runs"][x]["task"] for x,_ in POINT_CASES if ref["runs"][x]["role"]==role]


def run_candidate(args,ref,tag,backend=None):
    output={}
    for role,items in cases_by_role(ref):
        rows=[dict(x,e37_backend=backend) for x in items] if backend is not None else items
        out=native.call(args,args.work/"blind",f"{tag}-{role}",role,rows)
        output.update({x["id"]:out/x["id"] for x in rows})
    return output


def repeat_targets(args,ref,truth,tag):
    jobs=[]
    known=set()
    for x in ref["runs"].values():
        t=x["task"]
        case=t["case_id"]
        if case in known:
            continue
        known.add(case)
        job=public_scope(t)
        if "external_scene" in t:
            job["external_scene"]=t["external_scene"]
        job.update(id=case,rig=truth[case],e36_repeats=1)
        jobs.append(job)
    return native.call(args,args.work/"evaluator",f"repeat-{tag}","e36-frame",jobs)


def run_integration(args,ref):
    # Default and switch-back E31 execute in the same editor session as E36.
    for role,rows in cases_by_role(ref):
        job=[dict(t,id=t["id"]+"-default") for t in rows]
        job.extend(dict(t,id=t["id"]+"-experimental",e37_backend=MODES[1],e37_preset="U0",e37_diagnostics=True) for t in rows)
        if role=="run":
            job.append(dict(rows[0],id=rows[0]["id"]+"-experimental-untraced",e37_backend=MODES[1]))
        job.extend(dict(t,id=t["id"]+"-explicit",e37_backend=MODES[0]) for t in rows)
        native.call(args,args.work/"blind",f"integrated-{role}",role,job)
    smoke=public_scope(ref["runs"][POINT_CASES[0][0]]["task"])
    native.call(args,args.work/"blind","switch-smoke","e37-switch-smoke",[dict(smoke,id="switch-options")])


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","baseline","integrated"))
    p.add_argument("--spec",type=Path)
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--project",type=Path,default=native.PROJECT)
    p.add_argument("--unity",type=Path,default=native.LOCAL_UNITY)
    args=p.parse_args()
    ref,truth=prepare(args)
    if args.action=="baseline":
        run_candidate(args,ref,"base")
        repeat_targets(args,ref,truth,"base")
    if args.action=="integrated":
        run_integration(args,ref)
        repeat_targets(args,ref,truth,"integrated")


if __name__=="__main__":
    cli()
