"""E34-O: preregister paired native Unity runs and wait for their receipts."""
import argparse
import csv
import io
from functools import lru_cache
import hashlib
from pathlib import Path
import shutil
import subprocess
import zipfile

from blackbox_e26 import digest, read, rows
from blackbox_e29 import sha
from blackbox_e30 import freeze
from blackbox_e31 import invoke
from blackbox_e32_o import ROOT, BACKEND, History, factor, materialize, setup, trial_arm
from blackbox_e33_o import spot_start

BASE = "0e462402c5c2342949c65f774ea386aa02204b10"
HOME = ROOT / "tmp/e34-o"
PREVIOUS = ROOT / "tmp/e33-o/native"
PUBLISHED = ROOT / "docs/blackbox-e33-o"
REQUIREMENTS = Path.home() / "Downloads/E34-O_optimization_requirements.md"
SPOT = ("complex-L2", "double")
SUBSET = {"D":"ab", "PD":"xyzab", "PDI":"xyziab", "PDIC":"xyziabuv"}
STAGES = ("S1", "S2", "U1", "C1")


class E33:
    def __init__(self, store):
        self.store = store
        self.design = read(PUBLISHED / "manifest.json")
        self.index = read(PUBLISHED / "evidence-index.json")

    def payload(self, arm, name):
        member = f"arms/{arm}/{name}"
        record = self.index["members"][member]
        with zipfile.ZipFile(PUBLISHED / record["archive"]) as z:
            data = z.read(member)
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"E33 evidence hash mismatch: {member}")
        return data

    @lru_cache(maxsize=None)
    def result(self, arm):
        import json
        return json.loads(self.payload(arm, "result.json"))

    def case(self, arm):
        c = self.design["cases"][arm]
        r = self.result(arm)
        if r["status"] != "completed" or c["target"] not in ("Hard", "Off"):
            raise ValueError(f"Missing frozen case: {arm}")
        # C-mixed-color in E33 was an explicitly captured stall snapshot; use that exact state as the E34 diagnostic start.
        for field in ("initial","truth"):
            if field=="initial" and c.get("e33Snapshot"):
                continue
            if any(abs(x-y)>4e-16 for x,y in zip(c[field],r[field],strict=True)):
                raise ValueError(f"E33 {field} mismatch: {arm}")
        # Unity may round a binary64 by one ulp in its decimal JSON serializer.
        # Submit the original design values, with the archived native float64 hash as a separate check.
        initial=r["initial"] if c.get("e33Snapshot") else c["initial"]
        return dict(c, initial=initial, e28Fixture="", e34Origin=arm,
                    e34ExpectedTarget=r["targetSha256"])

    def install(self, c, history):
        key = c["e28Target"]
        target = self.store / "targets"
        target.mkdir(parents=True, exist_ok=True)
        old = PREVIOUS / "targets" / key
        dest = target / key
        if dest.with_suffix(".json").is_file():
            meta=read(dest.with_suffix(".json"))
            if meta["hash"]!=c["e34ExpectedTarget"] or sha(dest.with_suffix(".rgb"))!=meta["framesSha256"]:
                raise ValueError(f"Installed target mismatch: {key}")
            return
        if key in history.e30.targets or f"targets/{key}.json" in history.members:
            history.install(key,c["e34ExpectedTarget"])
            return
        meta = read(old.with_suffix(".json"))
        if meta["hash"] != c["e34ExpectedTarget"] or sha(old.with_suffix(".rgb")) != meta["framesSha256"]:
            raise ValueError(f"E33 target cache mismatch: {key}")
        for ext in (".rgb", ".json"):
            shutil.copyfile(old.with_suffix(ext),dest.with_suffix(ext))

    def proof(self, a, c, origin):
        r = self.result(origin)
        old = next(x for x in self.design["arms"] if x["id"] == origin)
        oc = self.case(origin)
        started = (a.get("e33Unlock",0), r["policy"])
        # U0 via e33-unlock is exactly e31-lm plus a full-mask trace; no schedule is created.
        policy_equal = (a["policy"] == r["policy"] or
                        (started == (0,"e31-lm") and a["policy"] == "e33-unlock"))
        arm_keys = ("method","e28","gpu","e30StableNumeric","e30WorldTrust","e28AnchorDirection",
                    "e30FitViews","e32SingleView","e32SharedScale","e33Unlock","e31Seconds","cap")
        case_keys = ("scene","target","mode","axes","active","e28Colors","e28Spots","e28Axes","e28Target",
                     "truth","initial","e33Simple","e33Only","e29RenderMap")
        if not policy_equal or any(a.get(k,0)!=old.get(k,0) for k in arm_keys) or any(c.get(k)!=oc.get(k) for k in case_keys):
            raise ValueError(f"Reuse design does not match: {origin} → {a['id']}")
        if r["e31BudgetSeconds"] != 300 or r["targetSha256"] != c["e34ExpectedTarget"]:
            raise ValueError(f"Wrong target or budget: {origin}")
        dest = self.store / "reused" / origin
        dest.mkdir(parents=True, exist_ok=True)
        required = {"result.json", "budget-candidates.csv", "budget-queries.csv", "branch-trace.csv",
                    "view-metrics.csv", "e32-target-repeat.csv", "layout-audit.csv", "scene.json", "e32-initial-errors.csv",
                    "frozen-render-inputs.json", "observation-cameras.csv", "e33-unfreeze.csv", "checkpoints.csv"}
        evidence = {}
        for name in sorted(required):
            member = f"arms/{origin}/{name}"
            if member in self.index["members"]:
                (dest/name).write_bytes(self.payload(origin, name))
                evidence[name] = self.index["members"][member]["sha256"]
        return dict(origin=origin, baseline=BASE, initial_sha256=digest(c["initial"]), truth_sha256=digest(c["truth"]),
                    target_sha256=r["targetSha256"], source=r["sourceSha256"], method=r["method"],
                    budget_s=300, views=[0,1,2], verified_members=evidence)


def plan(e33):
    d = dict(protocol="E34-O", baseline=BASE, unity="2022.3.62f3c1", urp="14.0.12", backend=BACKEND,
             requirements_sha256=sha(REQUIREMENTS) if REQUIREMENTS.is_file() else read(ROOT/"docs/blackbox-e34-o/manifest.json")["requirements_sha256"],
             cases={}, arms=[], history={}, limits=dict(seconds=300, time=[60,120,180,240,300], images=[4725,9450,14175], models=[1,3,6,7,10,20,50]),
             spot=dict(seeds=[34001,34002], azimuth_deg=[30,150], position_m=.01, direction_deg=[.5,1,2], repeat=3,
                       svd_rtol=1e-6, repeat_factor=5, response_floor=1e-9, compensation_cm=5),
             unlock=dict(initial_max_models=3, second_max_models=3, first_deadline_sec=37.5, full_deadline_sec=75,
                         held_degradation_ratio=1.25, position_gate_cm=5, direction_gate_deg=3, intensity_gate=.05, chroma_gate=.05,
                         second_seed={"Point-color":34017, "Mix-axis":34021,"Mix-color":34021}),
             residual=dict(scales=[.5,1,2], repeats=3, relative_error=.25, absolute_error=1e-8, repeat_factor=5,
                           adjacent_cos=.9, max_view_error_share=.8, max_pixel_error_share=.05, direct_controls=["control_axis","control_joint"]))

    def add(identifier,c,stage,*,previous=None,policy="e33-unlock",save=True,**kw):
        c=dict(c,id=identifier)
        c.update(initial_sha256=digest(c["initial"]),truth_sha256=digest(c["truth"]))
        a=trial_arm(stage,c,save=save,**kw)
        a["policy"]=policy
        if policy in ("e34-same-target","e33-residual","e34-heldout"):
            a.update(e31Seconds=0,e31Ledger=False,cap=100000)
        if previous:
            if policy=="e31-lm" or not kw.get("e33Unlock"):
                a.pop("e33Unlock",None)
            d["history"][identifier]=e33.proof(a,c,previous)
        d["cases"][identifier]=c
        d["arms"].append(a)

    for key in ("R-OK20","R-point-color-42D","R-double-spot-color","R-room-color-48D"):
        add(key,e33.case(key),"R",previous=key,policy="e31-lm")
    for suffix in ("complex-L2-20","complex-L2-05","double-20"):
        origin=f"S3-{suffix}-J-Hard"
        add("S1-"+suffix,e33.case(origin),"S1",policy="e34-same-target",save=False)
    for name in SPOT:
        base=e33.case(f"S3-{name}-20-J-Hard")
        for run,seed in enumerate(d["spot"]["seeds"]):
            c=base if run==0 else spot_start(base,20,2.6179938779914944)
            for subset,mask in SUBSET.items():
                origin=f"S3-{name}-20-{'D' if subset=='D' else 'J'}-Hard" if run==0 and subset in ("D","PDIC") else None
                spec=dict(c,e34Seed=seed,e34Sample=name,e34Variant=subset,
                          e28Axes=[mask if i in c["active"] and i in c["e28Spots"] else "" for i in range(len(c["e28Axes"]))])
                add(f"S2-{name}-{seed}-{subset}",spec,"S2",previous=origin,policy="e31-lm" if origin else "e33-unlock")
    for name,slug,base0 in (("Point-color","point-color","U-point-color-U0"),
                            ("Mix-axis","mix-axis","A-first-color-A2"), ("Mix-color","mix-color","U-mix-color-U0")):
        base=e33.case(base0)
        seed=int(base.get("e28InputSeed",4211)); seed2=d["unlock"]["second_seed"][name]
        second = dict(base,e28InputSeed=seed2,e28Fixture="e31-existing")
        if name=="Point-color":
            second.update(e28Colors=["colored"]*7,e28Spots=[],e28Distance=.30,e28PerturbDegrees=0,e28IntensityStep=.22,e28ColorStep=.3)
        if name=="Mix-axis":
            second=dict(e33.case("U-mix-color-U0"),e28InputSeed=seed2,e28Fixture="e31-existing",e34Factor="A2")
        # Sample once per input, not separately in the paired optimizations.
        second["id"]=f"seed-{slug}-{seed2}"
        for current,c in ((seed,base),(seed2,second)):
            for u in (0,1):
                prev=(base0 if not u else f"U-{slug}-U1") if current==seed else None
                add(f"U1-{slug}-{current}-U{u}",dict(c,e34Seed=current,e34Sample=name,e34Variant=f"U{u}",
                                                     e34FixtureId=c["id"] if current==seed2 else ""),
                    "U1",previous=prev,e33Unlock=u)
    old=[r for r in rows(PUBLISHED/"directional-residual-audit.csv") if r["arm"]=="C-low-complex"]
    archived=[]
    for r in old:
        if r["direction"]=="C3_weak_1" and r["probe"]=="fd" and r["model"]=="C3" and r["view"]=="-1" and float(r["scale"]) in (.5,1):
            for side in ("plus","minus"):
                archived.append(dict(id=f'{r["scale"]}-{side}',theta=[float(x) for x in r[side+"_theta"].split(";")]))
    assert len(archived)==4
    for kind,origin in (("spot","S3-complex-L2-20-J-Hard"),("mixed","C-mixed-color"),("positive","C-low-complex")):
        add(f"C1-{kind}",e33.case(origin),"C1",policy="e33-residual", save=False,e34Residual=kind,
            **({"e33Endpoints":archived} if kind=="positive" else {}))
    return d


def install_observations(e33, cases):
    """Pin both common/held-out GT frames to the E33 hashes before evaluating any new endpoints."""
    root=e33.store/"observations"
    root.mkdir(exist_ok=True)
    archived=e33.store/"e33-observation-pins"
    archived.mkdir(exist_ok=True)
    sizes=[448*256*12]*2+[896*512*12]*2
    result={}
    for c in cases:
        key=c["e28Target"]
        if key in result:
            continue
        name=key+".rgb"
        old=PREVIOUS/"observations"/name
        if old.is_file():
            data=old.read_bytes()
        else:
            zip_path=ROOT/"docs/blackbox-e34-o/frozen-observations.zip"
            with zipfile.ZipFile(zip_path) as z:
                data=z.read(name)
        original=e33.payload(c["e34Origin"],"observation-cameras.csv").decode("utf-8-sig")
        hashes={int(row["view"]):row["target_sha256"] for row in csv.DictReader(io.StringIO(original))}
        at=0
        for v,size in enumerate(sizes,start=3):
            if hashlib.sha256(data[at:at+size]).hexdigest()!=hashes[v]:
                raise ValueError(f"Pinned E33 evaluation views do not match: {c['e34Origin']}, V{v}")
            at+=size
        if len(data)!=at:
            raise ValueError("Invalid supplemental observation size")
        h=hashlib.sha256(data).hexdigest()
        pin=archived/name
        if not pin.is_file():
            pin.write_bytes(data)
        if sha(pin)!=h:
            raise ValueError(f"Changed pinned E33 evidence: {name}")
        dest=root/name
        if dest.is_file() and sha(dest)!=h:
            prev=e33.store/"observations-first-capture"
            prev.mkdir(exist_ok=True)
            if not (prev/name).is_file():
                shutil.copyfile(dest,prev/name)
                shutil.copyfile(dest.with_suffix(".sha256"),(prev/name).with_suffix(".sha256"))
        dest.write_bytes(data)
        dest.with_suffix(".sha256").write_text(h,encoding="ascii")
        result[key]=dict(sha256=h,views={v:hashes[v] for v in range(3,7)},origin=c["e34Origin"])
    freeze(e33.store/"frozen-observations.json",result)


def heldout_run(args, e33, history, design, source):
    studies={stage:read(args.output/f"realized-{stage}.json") for stage in ("S2","U1")}
    cases={}; arms=[]; provenance={}
    for a in design["arms"]:
        k=a["id"]
        if a["stage"] not in studies or k in design["history"]:
            continue
        rfile=args.output/f"arms/{k}/result.json"
        r=read(rfile); c=studies[a["stage"]]["cases"][k]
        if r["status"]!="completed" or r["targetSha256"]!=c["e34ExpectedTarget"] or not r["legal"]:
            raise ValueError(f"Malformed frozen optimizer endpoint: {k}")
        i="H-"+k
        c=dict(c,id=i,e32ReplayFinal=r["final"])
        a=trial_arm("H",c)
        a.update(policy="e34-heldout",e31Seconds=0,e31Ledger=False,cap=100000)
        cases[i]=c; arms.append(a)
        provenance[i]=dict(online_optimization_arm=k,original_result_sha256=sha(rfile),initial_sha256=digest(r["initial"]),
                           final_sha256=digest(r["final"]),target_sha256=r["targetSha256"],origin=c["e34Origin"])
    freeze(args.output/"heldout-retake-plan.json",provenance)
    install_observations(e33,cases.values())
    for c in cases.values(): e33.install(c,history)
    materialize(args,source,dict(cases=cases),"H",arms)


def direction_first(design, out):
    gate=read(out/"launch-gates.json")["U4"]
    if gate["status"]!="triggered":
        raise ValueError("O-S3 is conditional on the measured E34 gate")
    result=dict(arms=[],cases={},history={},launch_gate=gate,
                schedule=dict(order=["D","DP","DPI","DPIC"],max_pre_models=[2,2,2],full_deadline_s=75))
    full=read(out/"realized-S2.json")["cases"]
    for name in SPOT:
        for seed in design["spot"]["seeds"]:
            base=f"S2-{name}-{seed}-PDIC"
            history=design["history"].get(base)
            path=out/"reused"/history["origin"] if history else out/"arms"/base
            receipt=read(path/"result.json")
            c=design["cases"][base] if history else full[base]
            if receipt["status"]!="completed" or receipt["targetSha256"]!=c["e34ExpectedTarget"] or receipt["e31BudgetSeconds"]!=300:
                raise ValueError(f"U4 lacks a complete, matched U0: {base}")
            for variant in (0,1,4):
                key=f"U4-{name}-{seed}-U{variant}"
                spec=dict(c,id=key,e34Variant=f"U{variant}")
                a=trial_arm("U4",spec,save=True,e33Unlock=variant)
                a["policy"]="e33-unlock"
                result["arms"].append(a)
                result["cases"][key]=spec
                if variant==0:
                    inp=read(path/"frozen-render-inputs.json")
                    result["history"][key]=dict(origin=history["origin"] if history else base,
                        local="reused" if history else "arms",baseline=BASE,method="C3",views=[0,1,2],budget_s=300,
                        initial_sha256=inp["initialFloat64Sha256"],truth_sha256=inp["truthFloat64Sha256"],
                        target_sha256=receipt["targetSha256"],source=receipt["sourceSha256"],
                        verified_members={f:sha(path/f) for f in ("result.json","frozen-render-inputs.json","budget-queries.csv","budget-candidates.csv")})
    freeze(out/"conditional-design.json",result)
    return result


def run(args):
    args.output, args.project = args.output.resolve(), args.project.resolve()
    e33=E33(args.output)
    args.output.mkdir(parents=True,exist_ok=True)
    design=plan(e33)
    freeze(args.output/"manifest-design.json",design)
    requested=args.stage or STAGES
    if "U4" in requested:
        if any(s not in ("U4","H") for s in requested) or args.revision=="e34-o":
            raise ValueError("Run the measured U4 condition separately with --revision e34-o-u4")
        design_for_run=direction_first(design,args.output)
    else:
        design_for_run=design
    history=History(args.output)
    # Reproduce E33 with the frozen asset archive, never the user's open Unity project or settings.
    folder=ROOT/"Light/Assets/LightingMvp"
    files=subprocess.check_output(["git","ls-tree","-r","--name-only",BASE,"Light/Assets/LightingMvp"],cwd=ROOT,text=True).splitlines()
    required=[p.removeprefix("Light/") for p in files if ("/E33" in p or p.endswith(("/E28Targets.cs","/ImageJacobianLmTrustRegion.cs")))]
    required += [str(p.relative_to(ROOT/"Light")).replace("\\","/") for p in (folder/"Editor").glob("E34*")]
    source=setup(args,history,project_root=HOME.resolve(),extra_sources=required)
    if source["urp"] != design["urp"] or design["unity"] not in (args.project/"ProjectSettings/ProjectVersion.txt").read_text():
        raise ValueError("Unity/URP frozen versions do not match")
    freeze(args.output/("frozen-protocol-u4.json" if any(s in ("H","U4") for s in requested) else "frozen-protocol.json"),dict(baseline=BASE,code=source["code"],scenes=source["scenes"],
        settings={p.name:sha(p) for p in sorted((args.project/"ProjectSettings").glob("*.asset"))},
        renderer={p.relative_to(args.project).as_posix():sha(p) for p in sorted((args.project/"Assets/Settings").rglob("*.asset"))}))
    for stage in requested:
        if stage=="H":
            heldout_run(args,e33,history,design,source)
            continue
        if stage=="U4" and not (args.output/"frozen-observations.json").is_file():
            raise ValueError("Install E33 evaluation buffers with --stage H before U4")
        selected=[a for a in design_for_run["arms"] if a["stage"]==stage and a["id"] not in design_for_run["history"] and (not args.only or a["id"]==args.only)]
        cases={a["case"]:design_for_run["cases"][a["case"]] for a in selected}
        if not cases:
            continue
        for c in cases.values():
            e33.install(c,history)
        seeds={c["e34FixtureId"]:dict(c,id=c["e34FixtureId"]) for c in cases.values() if c.get("e34FixtureId")}
        if any(not c["e28Fixture"] for c in seeds.values()):
            raise ValueError("Missing preregistered seeded start configuration")
        pending={k:c for k,c in seeds.items() if not (args.output/f"targets/fixtures/{k}/fixture.json").is_file()}
        if pending:
            invoke(args,"U1-perturbation",pending,[],source,"e28-capture")
        for k,c in list(cases.items()):
            if c.get("e34FixtureId"):
                saved=read(args.output/f'targets/fixtures/{c["e34FixtureId"]}/fixture.json')
                if saved.get("e28Failure"):
                    raise ValueError(saved["e28Failure"])
                x=saved["initial"]
                if c.get("e34Factor")=="A2":
                    x=factor(dict(c,initial=x),"A2")
                cases[k]=dict(c,e28Fixture="",initial=x,e28Distances=saved.get("e28Distances"),e28Rejected=saved.get("e28Rejected"))
        for c in cases.values():
            if not (args.output / f'targets/{c["e28Target"]}.json').is_file():
                invoke(args,"target-"+c["id"],{c["id"]:c},[],source,"e28-capture")
            meta=read(args.output/f'targets/{c["e28Target"]}.json')
            if meta["hash"]!=c["e34ExpectedTarget"] or sha(args.output/f'targets/{c["e28Target"]}.rgb')!=meta["framesSha256"]:
                raise ValueError(f"Frozen target does not match E33: {c['id']}")
        materialize(args,source,dict(cases=cases),stage,selected)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=HOME/"native")
    ap.add_argument("--project",type=Path,default=HOME/"project")
    ap.add_argument("--unity",type=Path,default=Path("E:/UnityEngine/2022.3.62f3c1/Editor/Unity.exe"))
    ap.add_argument("--package-cache",type=Path,default=ROOT/"tmp/e33-o/project/Library/PackageCache")
    ap.add_argument("--revision",default="e34-o")
    ap.add_argument("--stage",action="append",choices=STAGES+("H","U4",))
    ap.add_argument("--only")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
