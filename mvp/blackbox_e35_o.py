"""E35-O preregistration, foreground native runs, and phase gates."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import shutil
import subprocess

import numpy as np

from blackbox_e26 import digest, read, rows
from blackbox_e29 import sha
from blackbox_e30 import freeze
import blackbox_e31
from blackbox_e31 import invoke
from blackbox_e32_o import ROOT, BACKEND, History, materialize, setup, trial_arm
from blackbox_e33_o import spot_start

BASE = "144e24c8aef7b3b58bfef59ac2d2e4a4043e9b52"
HOME = ROOT / "tmp/e35-o"
OLD = ROOT / "tmp/e34-o/native"
E34 = ROOT / "docs/blackbox-e34-o"
REQ = Path.home() / "Downloads/E35-O_optimization_requirements.md"
SOURCES = {"Editor/E27Study.cs", "Editor/E27Search.cs", "Editor/E28Search.cs", "Editor/E33Unlock.cs",
           "Runtime/E33ActiveSet.cs", "Runtime/ImageJacobianLmTrustRegion.cs"}
S_START = ("U4-complex-L2-34001-U0", "U4-double-34002-U0")
T_ORIGINS = (*S_START, "U4-complex-L2-34001-U4", "U1-mix-color-2421-U1", "U4-double-34002-U4", "R-room-color-48D")
CONTROLS = ("R-OK20", "R-point-color-42D", "R-double-spot-color", "R-room-color-48D")


def prior():
    d=read(OLD / "manifest-design.json")
    conditional=read(OLD / "conditional-design.json")
    return dict(d,cases=d["cases"]|conditional["cases"],history=d["history"]|conditional["history"])


def fixture(kind):
    old = prior()["cases"]["R-double-spot-color" if kind == "A" else "R-room-color-48D"]
    if kind == "A":
        lamps = [1, 3]
        coords = [(.28, .74, .34, .79), (.29, .76, .68, .73)]
        colors = [(.56, .47), (.45, .57)]
        aim = [(.76, -.55, .35), (.8, -.43, -.43)]
    else:
        lamps = [0, 2, 5]
        coords = [(.51,.88,.53,.89), (.19,.87,.70,.77), (.81,.88,.33,.86), (.44,.91,.84,.79),
                  (.08,.68,.52,.71), (.68,.42,.60,.74), (.24,.37,.16,.72)]
        colors = [(.55,.48),(.50,.55),(.46,.56),(.54,.54),(.47,.48),(.55,.47),(.48,.56)]
        aim = [(.28,-.93,-.23),(-.69,-.59,.42),(-.44,-.76,-.48)]
    active = lamps if kind == "A" else list(range(7))
    x = old["truth"][:42]
    for i, pos, color in zip(active, coords, colors, strict=True):
        x[4*i:4*i+4] = pos
        x[28+2*i:30+2*i] = color
    for j, direction in enumerate(aim):
        x.extend((np.array(direction)/np.linalg.norm(direction)).tolist() + [(.25,.40,.32)[j], (.22,.30,.26)[j]])
    key = digest(["E35-native-fixed", kind, old["scene"], lamps, active, x, "E30-camera-V0V1V2-V5V6"])
    template = {k:old[k] for k in ("scene","scene_sha256_actual","mode","target","axes","e28Colors")}
    return dict(template, id=f"GT-{kind}", e28Target=key, e28Spots=lamps, active=active,
                e33Only=lamps if kind=="A" else [], e28Transform="", e29RenderMap="", e28Fixture="",
                e28Axes=["xyziabuv" if i in lamps else "xyziuv" if i in active else "" for i in range(7)],
                truth=x, initial=x, e35GT=kind)


def design():
    return dict(protocol="E35-O", baseline=BASE, requirements_sha256=sha(REQ) if REQ.is_file() else None,
        unity="2022.3.62f3c1", urp="14.0.12", backend=BACKEND, gt={k:fixture(k) for k in "AB"},
        seeds=[35001,35009], backup=[[35031,35041],[35039,35049]],
        tiers=[dict(cm=10,abs_log_i=.25,abs_log_chroma=.2),dict(cm=20,abs_log_i=.35,abs_log_chroma=.3)],
        direction_degrees=20, training=[0,1,2], held_out=[5,6], budget=300,
        U=[dict(id=f"U-{k}-{seed}-{dist}-U{u}", gt=k, seed=seed, distribution=dist, unlock=u)
           for k in "AB" for seed in (35001,35009) for dist in "AB" for u in (0,1,4)],
        S=[S_START[0]+"-initial", S_START[0]+"-final", S_START[1]+"-initial", "GT-B-35001-B"],
        T=list(T_ORIGINS), C=["C1-positive","C1-spot","C1-mixed","GT-B-35009-B",CONTROLS[-1]+"-final"],
        S2=list(S_START)+["GT-A-35001-B","GT-B-35009-B"], controls=list(CONTROLS),
        thresholds=dict(position_cm=5,intensity_relative=.05,spot_direction_deg=3,cone_angle_deg=3,chromatic_log_ratio=.05,mired=10),
        gates=dict(S=dict(order=["JD","JP","JPD","H1"],minimum_states=2,minimum_fixtures=2,replicates=3,
                      comparison="best of equal number of distinct legal endpoints; advantage > max(1e-12, 1e-9*F0, 3*repeat range)",
                      interaction="net new physical success and no lost success or >1.25x held-out in a control"),
                   U=dict(B_new_success_min=1, lost_success_max=0, other_gt_heldout_ratio=1.25,
                      trust="execute two registered controls only if B shows addition without control loss; compare against named U4"),
                   C=dict(minimum_states=2,needs_independent_fixture=True,replicates=3,
                      scale="largest paired legal axis FD-normalized h<=1, with h/2 check; slope cosine >=0.9 and signed correction within 50%",
                      comparison="novel legal C2 beats equal-cost direct best by > max(1e-12,1e-9*F0,3*repeat range) with lower on-proposal Jc residual error"),
                   T=dict(selection="one nonpositive_prediction, then one positive-actual rejection (or first finite rejection), distinct legal nonzero clipped endpoints; no additional search")))


def isolated(args):
    args.output, args.project = args.output.resolve(), args.project.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    pkg=ROOT/"Light/Assets/LightingMvp"
    frozen=read(OLD/"source-e34-o-u4.json")
    diff = SOURCES | {p.relative_to(pkg).as_posix() for p in (pkg/"Editor").glob("E35*.cs*")}
    pinned = {p:OLD.parent/"project"/p for p in frozen["source"]
              if p.removeprefix("Assets/LightingMvp/") not in diff}
    if any(sha(path)!=frozen["source"][p] for p,path in pinned.items()):
        raise ValueError("E34 frozen source cache does not match its receipt")
    extra=[f"Assets/LightingMvp/{p}" for p in sorted(diff)]
    source=setup(args,History(args.output),project_root=HOME.resolve(),extra_sources=extra,pinned_sources=pinned)
    drift={k for k,v in frozen["source"].items() if source["source"].get(k)!=v}
    if any(v.removeprefix("Assets/LightingMvp/") not in diff for v in drift) or source["urp"]!="14.0.12":
        raise ValueError(f"Unregistered source changes: {drift}")
    protocol=read(OLD/"frozen-protocol-u4.json")
    for name, expected in protocol["settings"].items():
        current=args.project/"ProjectSettings"/name
        if not current.is_file() or sha(current)!=expected:
            original=OLD.parent/"project/ProjectSettings"/name
            if sha(original)!=expected: raise ValueError(f"Frozen E34 settings drift: {name}")
            shutil.copyfile(original,current)
    changed_settings={p.name:sha(p) for p in sorted((args.project/"ProjectSettings").glob("*.asset"))}
    if changed_settings!=protocol["settings"]: raise ValueError("Unexpected frozen E35 settings")
    renderer={p.relative_to(args.project).as_posix():sha(p) for p in (args.project/"Assets/Settings").rglob("*.asset")}
    if renderer!=protocol["renderer"]:
        raise ValueError("Frozen E34 renderer asset drift")
    freeze(args.output/f"frozen-protocol-{args.revision}.json",dict(baseline=BASE,code=source["code"],
        settings=changed_settings,renderer=renderer,scenes=source["scenes"],drift=sorted(drift),budget=300,
        hardware="GTX 1060 6GB / D3D11; serial batch runs; editor idle live project not modified",
        time="online FD/render/readback/solve/trial; capture of targets, warmup and evaluation separately"))
    blackbox_e31.BASE=BASE
    return source


def capture(args, source, d):
    out=args.output
    realized={}
    ledger=[]
    pending={}
    for k,t in d["gt"].items():
        for i,seed in enumerate(d["seeds"]):
            name=f"GT-{k}-{seed}-sampling"
            if not (out/f"targets/fixtures/{name}/fixture.json").is_file():
                tier=d["tiers"][i]
                pending[name]=dict(t,id=name,e28Fixture="e31-existing",e28InputSeed=seed,e28Distance=tier["cm"]/100,
                    e28PerturbDegrees=d["direction_degrees"],e28IntensityStep=tier["abs_log_i"],e28ColorStep=tier["abs_log_chroma"])
    if pending: invoke(args,"freeze-gt-and-primary-starts",pending,[],source,"e28-capture")
    for k,t in d["gt"].items():
        for tier,nominal in enumerate(d["seeds"]):
            for seed in (nominal,*d["backup"][tier]):
                tid=f"GT-{k}-{seed}-sampling"
                c=dict(t,id=tid,e28Fixture="e31-existing",e28InputSeed=seed,e28Distance=d["tiers"][tier]["cm"]/100,
                       e28PerturbDegrees=d["direction_degrees"],e28IntensityStep=d["tiers"][tier]["abs_log_i"],
                       e28ColorStep=d["tiers"][tier]["abs_log_chroma"])
                path=out/f"targets/fixtures/{tid}/fixture.json"
                if not path.is_file(): invoke(args,tid,{tid:c},[],source,"e28-capture")
                captured=read(path)
                ledger.append(dict(fixture=tid, nominal_seed=nominal, actual_seed=seed, failure=captured.get("e28Failure",""),
                                   pose_ledger_sha256=sha(path.parent/"pose-sampling.csv")))
                if not captured.get("e28Failure"): break
            else: raise ValueError(f"Exhausted preregistered collider sampling seeds: {k}, {nominal}")
            x=captured["initial"]
            a=t["truth"][:42]+x[42:]
            stem=f"GT-{k}-{nominal}"
            for dist, initial in (("A",a),("B",x)):
                ident=f"{stem}-{dist}"
                realized[ident]=dict(t,id=ident,initial=initial,e35NominalSeed=nominal,e28InputSeed=seed,
                  e35Distribution=dist,e28Distance=(captured["e28Distance"] if dist=="B" else 0),
                  e28PerturbDegrees=captured["e28PerturbDegrees"],e28Rejected=captured["e28Rejected"])
    freeze(out/"sampling-ledger.json",ledger)
    freeze(out/"frozen-starts.json",realized)
    return realized


def add(cases, arms, ident, c, stage, policy, **changes):
    cases[ident]=dict(c,id=ident)
    a=trial_arm(stage,cases[ident]); a.update(policy=policy,**changes)
    if stage in ("R","S1","T","C"):
        a.update(e31Ledger=False,e31Seconds=0,cap=100_000)
    arms.append(a)


def historical(out, origin):
    d=prior(); c=d["cases"][origin]; expected=c["e34ExpectedTarget"]
    src=OLD/"targets"/c["e28Target"]
    if not src.with_suffix(".json").exists(): src=ROOT/"tmp/e33-o/native/targets"/c["e28Target"]
    meta=read(src.with_suffix(".json"))
    if meta["hash"]!=expected: raise ValueError(f"Frozen target mismatch {origin}")
    for ext in (".json",".rgb"):
        p=src.with_suffix(ext); q=out/"targets"/p.name
        if not q.exists(): shutil.copyfile(p,q)
    if sha((out/"targets"/src.name).with_suffix(".rgb"))!=meta["framesSha256"]:
        raise ValueError(f"Target payload mismatch {origin}")
    obs_name=src.name+".rgb"
    obs=OLD/"observations"/obs_name
    published=read(E34/"frozen-observations.json")
    if not obs.exists(): obs=ROOT/"tmp/e33-o/native/observations"/obs_name
    if obs.exists():
        pin=published.get(src.name)
        if pin is None:
            from blackbox_e35_o_diagnostics import old_run
            path,_=old_run(origin)
            views={int(z["view"]):z["target_sha256"] for z in rows(path/"observation-cameras.csv")}
            data=obs.read_bytes(); at=0
            for v,size in enumerate([448*256*12]*2+[896*512*12]*2,3):
                if hashlib.sha256(data[at:at+size]).hexdigest()!=views[v]:
                    raise ValueError(f"Historical observation frames drift: {origin}/V{v}")
                at+=size
            if at!=len(data): raise ValueError(f"Wrong observation length: {origin}")
            pin={"sha256":hashlib.sha256(data).hexdigest()}
        (out/"observations").mkdir(exist_ok=True)
        dest=out/"observations"/obs_name
        if not dest.exists(): shutil.copyfile(obs,dest)
        if sha(dest)!=pin["sha256"]: raise ValueError(f"Historical observations drift: {origin}")
        dest.with_suffix(".sha256").write_text(pin["sha256"],encoding="ascii")
    else:
        raise ValueError(f"Pinned historical held-out targets unavailable: {origin}")
    return dict(c,e28Fixture="")


def run_ru(args, source, d, starts):
    out=args.output
    if args.stage in ("R","RU","all"):
        cases,arms={},[]
        for k in "AB":
            add(cases,arms,f"R-GT-{k}",starts[f"GT-{k}-35001-B"],"R","e35-round-trip")
        single=historical(out,S_START[0]); mixed=starts["GT-B-35001-B"]
        add(cases,arms,"R-U4-single",single,"R","e35-unlock-parity")
        add(cases,arms,"R-U4-mixed",mixed,"R","e35-unlock-parity")
        materialize(args,source,dict(cases=cases),"R",arms)
        for a in arms:
            r=read(out/f"arms/{a['id']}/result.json")
            if r["status"]!="completed" or r["stop"] not in ("exact_gt_round_trip","u4_fixed_state_parity"):
                raise ValueError(f"R gate: {a['id']} {r['status']} {r['stop']}")
    if args.stage in ("U","RU","all"):
        cases,arms={},[]
        for k in ("R-GT-A","R-GT-B","R-U4-single","R-U4-mixed"):
            if read(out/f"arms/{k}/result.json")["status"]!="completed": raise ValueError("Round-trip and parity are mandatory")
        for u in d["U"]:
            ident=u["id"]; start=starts[f"GT-{u['gt']}-{u['seed']}-{u['distribution']}"]
            add(cases,arms,ident,start,"U","e33-unlock",e33Unlock=u["unlock"],e28Save=u["distribution"]=="B")
        materialize(args,source,dict(cases=cases),"U",arms)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",choices=("R","U","RU","D","C-control","all"),default="all")
    ap.add_argument("--output",type=Path,default=HOME/"native")
    ap.add_argument("--project",type=Path,default=HOME/"project")
    ap.add_argument("--package-cache",type=Path,default=OLD.parent/"project/Library/PackageCache")
    ap.add_argument("--unity",type=Path,default=Path("E:/UnityEngine/2022.3.62f3c1/Editor/Unity.exe"))
    ap.add_argument("--revision",default="e35-o-r5")
    args=ap.parse_args()
    d=design(); source=isolated(args)
    freeze(args.output/"manifest-design.json",d)
    starts=capture(args,source,d)
    run_ru(args,source,d,starts)
    if args.stage in ("D","all","C-control"):
        from blackbox_e35_o_diagnostics import fixed, conditions, correction_number_control
        if args.stage!="C-control":
            fixed(args,source,d,starts)
            conditions(args,source,d,starts)
        correction_number_control(args,source)


if __name__=="__main__":
    main()
