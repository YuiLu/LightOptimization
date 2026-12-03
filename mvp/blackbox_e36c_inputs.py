"""Freeze E36-C observations and capture the native OLAT repeatability panel."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import blackbox_e32c as e32
from blackbox_e32c_metrics import xyz
import blackbox_e34c as e34
from blackbox_e34c_scene import install as install_stage, vector
from blackbox_e35c_scene import stage as install_new

ROOT = e32.ROOT
WORK = ROOT / "results/e36c"
DEST = ROOT / "docs/blackbox-e36-c"
E35 = "86e50934d65a7452e3cddc72531cc0074eefe7a8"
E35_CODE = "98783f1caa94c6cd517143d4f7fe5c721475a3f3"
E34 = "2f4901d5fe9acc691165531ac19463db9d825c8f"
ROOM = "e33-room-seven"
COMPLEX = "e33-complex-seven"
STAGE = "e34-stage-three"
ALCH = "e35-alchemist-k3"
MUSEUM = "e35-museum-k3"
A_POOLS = ("complex512-3301", "complex512-3337", "complex512-3359", "room256-3319", "stage256-3433", "complex1024-3319")
ORACLE_POOLS = (*(f"room-oracle-{seed}" for seed in (3301,3319,3337,3359)), "complex-oracle-3301", "complex-oracle-3319")
DEV_POOLS = ("room-oracle-3301", "room-oracle-3319", "stage256-3433", "room256-3319",
             "complex512-3301", "complex512-3337", "alchemist256-3509", "museum256-3527")
C_POOLS = ("alchemist256-3509", "museum256-3541", "room256-3319")
REPEAT_POOLS = ("museum256-3509", "museum256-3541", "stage256-3433", "alchemist256-3509", "room-oracle-3319")
REPEAT_IDS = (0,1,2,4,8,16,32,63)
VIEWS3 = (0,5,6)
REL_TOL = 1e-5
LOG_TOL = 1e-10
CANDIDATE_LIMIT = 90
# Poses were chosen from the existing floor plan and world bounds.
CAMERAS = {
    "room": (((3.03,1.82,2.45),(.12,1.05,-.46)), ((-3.05,1.72,1.9),(.45,1.2,-.4))),
    "e35-museum": (((5.3,2.05,-.55),(6,1.7,5)), ((9.75,2.3,7.6),(5,2,3))),
    "e35-alchemist": (((6.3,2.55,5.8),(5,1.5,3.2)), ((4.35,1.9,2.2),(4.5,1.4,5.2))),
}
PERTURB = (
    (((1,0,0),1), ((0,0,-1),-1), ((-1,0,0),1)),
    (((0,0,-1),-1), ((-1,0,0),1), ((0,0,1),-1)),
)
CONFIRM_SEEDS = (3613,3631)
CONFIRM_TRUTH = {
    "e36-independent-alchemist-k3": (((2.96,2.19,3.57),2.8), ((5.5,2.56,5.19),3.8), ((7.16,2.31,4.17),2.05)),
    "e36-independent-room-k7": (((-2.38,1.62,-2.52),2.4), ((.46,1.53,-2.03),4.1), ((2.57,2.24,-.87),2.8),
                                ((.71,.93,-.74),2.09), ((-1.76,2,.51),2.3), ((1.33,1.67,1.51),2.0), ((2.98,2.11,2.01),3.65)),
}
CONTROLS = ("control-alchemist-k2-3509", "control-museum-k3-3509")


def reference(revision, folder, name):
    file = ROOT / "docs" / folder / name
    if e32.sha_file(file) != e32.sha(e32.git("show", f"{revision}:docs/{folder}/{name}")):
        raise ValueError(f"Reference blob differs from {revision[:7]}: {file}")
    return file


def history_file(name):
    return reference(E35, "blackbox-e35-c", name)


def register(args):
    src = args.work/"preregistration.json"
    spec = e32.sha_file(args.spec) if args.spec else e32.load(src)["spec_sha256"]
    e32.dump(src, dict(spec_sha256=spec, experiment="E36-C", E35=E35, E35_code=E35_CODE, E34=E34, L0=e32.BASE,
                     point_range_m=9, intensity_bounds=[.055,9], collider_sphere_m=.06, reference=2, column_floor=1e-6,
                     budget_300_s=300, candidate_soft_60_s=60, candidate_cap_90_s=CANDIDATE_LIMIT,
                     recovery_reserve_s=210, max_frames=1_000_000, max_accepted_updates=30, eta_backtracks=8,
                     log_refit_models=20, log_refit_s=5, htp_relative_change=1e-6, repeat_pools=REPEAT_POOLS,
                     repeat_ids=REPEAT_IDS, repeat_rel_l2=REL_TOL, repeat_log_delta=LOG_TOL,
                     offline_pools=A_POOLS+ORACLE_POOLS, a_pools=A_POOLS, development_pools=DEV_POOLS, c_pools=C_POOLS,
                     confirmation_seeds=CONFIRM_SEEDS, controls=CONTROLS, training_cameras=CAMERAS, perturbation=PERTURB,
                     min_serious_match_regression_cm=30, min_serious_hard_regression_factor=2,
                     serious_hard_delta=0.001, B_selection="at least two natural development cases with improved joint 60cm coverage or >=10cm and >=10% smaller bottleneck, zero serious regression; rank eligible then gains then Hard wins then B1,B2,B3",
                     confirm_rule="offline eligibility and at least one new natural development physical success, positive net and no loss of a successful development arm",
                     optional_D_rule="B1/B2/B3 has no stable natural recovery gain or failed independent/control confirmation",
                     P1_branch_lm_s=120, D_pairs="all five common failures, two U64-only, two G0-only ordered by seed then case",
                     comparative_history="old E35 columns only as check, each primary comparison uses recaptured native bytes",
                     scales="positive P90 per original camera; L0 radio normalization to common units before frozen kernel",
                     repeat_order="three draws per sample in one process plus two new editor invocations; preserve three startup dark frames"))


def prepare(args):
    register(args)
    if any(not (args.project/"Assets/Scenes"/f"{s}.unity").is_file() for s in e32.SCENES.values()):
        e32.restore(args.project)
    e35_work = ROOT/"results/e35c"
    ext=install_new(SimpleNamespace(project=args.project,work=e35_work))
    stage=install_stage(SimpleNamespace(project=args.project,work=e34.WORK,report=e34.DEST))
    historic=e34.historic(args)
    configs={}
    truth={k:v for k,v in historic["truth"].items() if k in (ROOM,COMPLEX)}
    held={}
    for case in truth:
        target=historic["meta"]["targets"][case]
        scene=historic["meta"]["cases"][case]["scene"]
        configs[case]=dict(scene=scene,scene_hash=target["scene_hash"],k=len(truth[case]),target_hash=target["sha256"])
        folder=args.work/"evaluator/reference-held"/case/"held"
        held[case]=dict(folder=str(folder.relative_to(args.work)),views=[v["id"] for v in e32.load(folder/"scene.json")["camera_ids"]])
    blind=args.work/"blind/targets"
    eval_dir=args.work/"evaluator/reference-held"
    with zipfile.ZipFile(history_file("optimizer-blind-handoff.zip")) as archive, \
         zipfile.ZipFile(history_file("new-geometry-evaluator.zip")) as ev:
        old=e32.load(history_file("fixed-geometry-fixtures.json"))
        truth.update(json.loads(ev.read("D-frozen-gt.json")))
        for case,item in old["targets"].items():
            data=archive.read(f"targets/{case}.rgb")
            if e32.sha(data)!=item["target_sha256"]:
                raise ValueError(f"Old D training payload changed: {case}")
            slug=case.rsplit("-",1)[0]
            configs[case]=dict(scene=slug,scene_hash=ext[slug]["scene_sha256"],k=item["k"],target_hash=e32.sha(data),
                               external_scene=old["profiles"][slug])
            e34.put(blind/f"{case}.rgb",data)
            folder=eval_dir/case/"held"
            for n in ("pixels.rgb","render.json","scene.json"):
                e34.put(folder/n,ev.read("D-held-static/"+case+"/"+n))
            held[case]=dict(folder=str(folder.relative_to(args.work)),views=[1])
    with zipfile.ZipFile(reference(E34,"blackbox-e34-c","new-scene-blind-inputs.zip")) as ar, \
         zipfile.ZipFile(reference(E34,"blackbox-e34-c","new-scene-offline-evaluator.zip")) as ev:
        truth.update(json.loads(ev.read("D-frozen-gt.json")))
        for case in ("e34-stage-two",STAGE):
            rgb=ar.read(f"targets/{case}.rgb")
            e34.put(blind/f"{case}.rgb",rgb)
            configs[case]=dict(scene="inside-stage",scene_hash=stage["scene_sha256"],k=len(truth[case]),target_hash=e32.sha(rgb),
                               external_scene=stage["profile"])
            folder=eval_dir/case/"held"
            for n in ("pixels.rgb","render.json","scene.json"):
                e34.put(folder/n,ev.read(case+"/held/"+n))
            held[case]=dict(folder=str(folder.relative_to(args.work)),views=[1,2])
    old1=e32.table(history_file("k7-pool-scale.csv"))
    covered={int(r["seed"]) for r in old1 if r["method"]=="U512" and r["pool_full_60"]=="1"}
    if covered!={3301,3337,3359}:
        raise ValueError(f"Published B full-coverage set disagrees with freeze: {covered}")
    pools={}
    def add(archive,key,case,seed,arm,oracle=False):
        rows=e34.unpack_csv(archive.read(f"{arm}/online-pool.csv"))
        positions=[{d:float(row[d]) for d in "xyz"} for row in rows]
        case_config=configs[case]
        pools[key]=dict(case=case,seed=seed,positions=positions,oracle=oracle,reference_arm=arm,config=case_config)
    with zipfile.ZipFile(history_file("native-evidence.zip")) as arc, \
         zipfile.ZipFile(reference(E34,"blackbox-e34-c","native-evidence.zip")) as old:
        for seed in (3301,3337,3359):
            add(arc,f"complex512-{seed}",COMPLEX,seed,f"B-complex-seven-{seed}-U512")
        add(arc,"complex1024-3319",COMPLEX,3319,"B-complex-seven-3319-U1024")
        add(arc,"room256-3319",ROOM,3319,f"C-{ROOM}-3319-S0")
        add(arc,"stage256-3433",STAGE,3433,f"C-{STAGE}-3433-S0-common")
        for seed in (3301,3319,3337,3359):
            add(arc,f"room-oracle-{seed}",ROOM,seed,f"A-room-seven-{seed}-S0",True)
        for seed in (3301,3319):
            add(old,f"complex-oracle-{seed}",COMPLEX,seed,f"{COMPLEX}-{seed}-K7-C",True)
        drows=e32.table(history_file("new-geometry-paired.csv"))
        for case,seed in ((ALCH,3509),(MUSEUM,3509),(MUSEUM,3527),(MUSEUM,3541)):
            base=f"D-{case}-{seed}-G0"
            arm=base if f"{base}/online-pool.csv" in arc.namelist() else base+"-shared"
            add(arc,f"{'museum' if case==MUSEUM else 'alchemist'}256-{seed}",case,seed,arm)
        add(arc,CONTROLS[0],"e35-alchemist-k2",3509,"D-e35-alchemist-k2-3509-G0")
        alias=dict(pools["museum256-3509"])
        pools[CONTROLS[1]]=alias
        def old_outcome(r):
            return r["U64_final_pass_physical"]+r["G0_final_pass_physical"]
        ordered=sorted(drows,key=lambda r:(int(r["seed"]),r["case"]))
        p1=[r for r in ordered if old_outcome(r)=="00"]+[r for r in ordered if old_outcome(r)=="10"][:2]+[r for r in ordered if old_outcome(r)=="01"][:2]
        if len(p1)!=9 or not any(r["case"]==ALCH for r in p1):
            raise ValueError("Unexpected historical P1 pairing strata.")
        for r in p1:
            case,seed=r["case"],int(r["seed"])
            base=f"D-{case}-{seed}-G0"
            if r["source"]=="E34-C":
                add(old,f"p1-{case}-{seed}",case,seed,f"{case}-{seed}-G0")
            else:
                arm=base if f"{base}/online-pool.csv" in arc.namelist() else base+"-shared"
                add(arc,f"p1-{case}-{seed}",case,seed,arm)
    independent={}
    for case,lights in CONFIRM_TRUTH.items():
        truth[case]=[e32.lamp(p,i) for p,i in lights]
        base=ALCH if "alchemist" in case else ROOM
        independent[case]=dict(config=configs[base],base=base)
    runner=dict(pools=pools,configs=configs,held=held,p1=[f"p1-{r['case']}-{r['seed']}" for r in p1],independent=independent)
    e32.dump(args.work/"inputs.json",runner)
    e32.dump(args.work/"evaluator/gt.json",truth)
    return runner,truth


def pose_fields(config):
    layout=CAMERAS[config["scene"]]
    if config["scene"]=="room":
        layout=(layout[0],((2.9,1.66,-2.75),(-.1,1.17,.82)))
    return dict(e36_eyes=[vector(eye) for eye,_ in layout],e36_looks=[vector(look) for _,look in layout])


def job(config, ident, case, views=(0,), **fields):
    result=dict(config,id=ident,case_id=case,views=list(views),**fields)
    if set(views)&{5,6}:
        result.update(pose_fields(config))
    return result


def repeat(args, frozen, truth):
    for idx, repeats in enumerate((3,1,1)):
        jobs=[]
        for key in REPEAT_POOLS:
            p=frozen["pools"][key]
            jobs.append(job(p["config"],key,p["case"],e36_repeats=repeats,rig=truth[p["case"]],
                            pool_override=[p["positions"][i] for i in REPEAT_IDS],seed=p["seed"]))
        e32.call(args,args.work/"evaluator",f"R-repeat-{idx}","e36-repeat",jobs)


def args_for(parser):
    parser.add_argument("--spec",type=Path)
    parser.add_argument("--work",type=Path,default=WORK)
    parser.add_argument("--report",type=Path,default=DEST)
    parser.add_argument("--project",type=Path,default=e32.PROJECT)
    parser.add_argument("--unity",type=Path,default=e32.LOCAL_UNITY)
    args=parser.parse_args()
    for k in ("work","project","report","unity"):
        setattr(args,k,getattr(args,k).resolve())
    if args.spec is None and not (args.work/"preregistration.json").is_file():
        parser.error("Provide --spec for the first freeze")
    if not args.unity.is_file():
        parser.error("Provide the existing Unity 2022.3.62f3c1 executable")
    args.report.mkdir(parents=True,exist_ok=True)
    return args


if __name__=="__main__":
    args=args_for(argparse.ArgumentParser(description=__doc__))
    inputs,gt=prepare(args)
    repeat(args,inputs,gt)
