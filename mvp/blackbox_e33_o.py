"""E33-O v3: freeze the Optimization-only plan, then run native stages in the foreground."""
import argparse
import hashlib
import math
from pathlib import Path
import shutil

import numpy as np

from blackbox_e26 import digest, read, rows
from blackbox_e29 import sha
from blackbox_e30 import freeze
from blackbox_e31 import invoke
from blackbox_e32_o import (BASE, BACKEND, ROOT, R, MIXED, SNAPSHOTS, History,
                            factor, materialize, setup, trial_arm)

REFERENCE = "bbb4628e7dc39a8d5bc4296ef892b79d903687a7"
HOME = ROOT / "tmp/e33-o"
OLD = ROOT / "tmp/e32-o/native"
REQUIREMENTS = Path.home() / "Downloads/E33-O_optimization_requirements_v3.md"
COMPLEX_L2 = "S-long-complex-S3-C-L2-p1-L0"
STAGES = ("R", "S12", "A", "S3", "S-post", "C", "B", "U", "S3-blocks")


def rotated(b, degrees, phi):
    d = np.asarray(b)/np.linalg.norm(b)
    u = np.cross([0,1,0] if abs(d[1]) < .9 else [1,0,0], d)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    t = math.radians(degrees)
    return (math.cos(t)*d + math.sin(t)*(math.cos(phi)*u+math.sin(phi)*v)).tolist()


def spot_start(c, deg, phi):
    x = list(c["truth"])
    for j in range(len(x)-5*len(c["e28Spots"]), len(x), 5):
        x[j:j+3] = rotated(x[j:j+3], deg, phi)
    return dict(c, initial=x, e28PerturbDegrees=deg)


def near(c, cm, degrees):
    gt, init = np.array(c["truth"]), np.array(c["initial"])
    x = gt.copy()
    for i in c["active"]:
        p = slice(i*4, i*4+3)
        x[p] = gt[p]+(init[p]-gt[p])*cm/10
    for j in range(len(x)-5*len(c["e28Spots"]), len(x), 5):
        a,b = gt[j:j+3], init[j:j+3]
        a,b = a/np.linalg.norm(a), b/np.linalg.norm(b)
        t = math.acos(np.clip(a @ b, -1, 1))
        v = math.sin(t*(1-degrees/5))*a + math.sin(t*degrees/5)*b
        x[j:j+3] = v/np.linalg.norm(v)
    return dict(c, initial=x.tolist(), e28Distance=cm/100, e28PerturbDegrees=degrees)


def archived_point(h, scene, seed):
    key = f"OB-point-{scene}-{seed}-20"
    local = OLD / "realized-O-B-point-retry.json"
    if local.is_file():
        c = read(local)["cases"][key]
    else:
        import zipfile, json
        with zipfile.ZipFile(ROOT / "docs/blackbox-e32-o/native-ledger-01.zip") as z:
            manifest = next(n for n in z.namelist() if n.endswith("realized-O-B-point-retry.json"))
            c = json.loads(z.read(manifest))["cases"][key]
    import zipfile, json
    from blackbox_e29_report import decode_target
    stem = "targets/"+c["e28Target"]
    f = h.out/(stem+".rgb")
    f.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ROOT / "docs/blackbox-e32-o/training-targets-01.zip") as z:
        prefix = next(n[:-5] for n in z.namelist() if n.endswith(stem+".json"))
        meta = json.loads(z.read(prefix+".json"))
        train = decode_target(z.read(prefix+".rgb.xor32shuffle"))
    local = OLD/(stem+".rgb")
    if hashlib.sha256(train).hexdigest()!=meta["hash"] or meta["hash"]!=c["target_sha256"]:
        raise ValueError("E32 Point calibration target drift")
    if local.is_file() and sha(local)==meta["framesSha256"]:
        if not f.is_file() or sha(f)!=meta["framesSha256"]: shutil.copyfile(local,f)
        freeze(f.with_suffix(".json"), meta)
    return dict(c,e28Fixture="",e33Origin=key)


def plan(h):
    cases, arms, aliases = {}, [], {}

    def add(key, c, stage, *, policy="e31-lm", single=False, shared=False, save=False, **options):
        c = dict(c, id=key, e28Fixture=c.get("e28Fixture", ""))
        c["initial_sha256"], c["truth_sha256"] = digest(c["initial"]), digest(c["truth"])
        cases[key] = c
        a = trial_arm(stage, c, single=single, save=save, **options)
        a.update(policy=policy, e32SharedScale=shared)
        if policy in ("e33-residual", "e33-spot-scan", "e33-unlock-parity"):
            a.update(e31Seconds=0, e31Ledger=False, cap=100_000)
        arms.append(a)

    def historical(key):
        c,r=h.case(key)
        return dict(c,e28Fixture="",e33Origin=key),r

    def target(c, **changes):
        old = c["e28Target"]
        c = dict(c, **changes)
        c["e28Target"] = digest(["E33-URP14-v1",old,c["scene"], c["target"],c["truth"],c.get("e33Simple"),c.get("e33Only")])
        return c

    control = {}
    for name, key in R.items():
        c,_ = historical(key)
        control[name] = c
        add("R-"+name,c,"R",save=True)

    second = {}
    first = {}
    for chrom,seed in (("fixed",2417),("color",2427)):
        c,_=historical(f"D-envelope-envelope-{chrom}-{seed}-10-L0")
        assert (c["e28InputSeed"], c["e28Distance"], c["e28PerturbDegrees"], c["e28IntensityStep"], c["e28ColorStep"]) == (seed,.1,5,.2 if chrom=="fixed" else .35,.3)
        second[chrom]=c
        first[chrom],_=historical(f"D-envelope-{MIXED[chrom]}-L0")
        for i in range(7):
            if i==4 and chrom=="fixed": continue
            name=f"A1-{chrom}-A{i}"
            spec=dict(c,initial=factor(c,f"A{i}"))
            if i==6: spec["e28Fixture"]="e31-neutral"
            add(name,spec,"A",save=i in (0,2,5))
        for cm,deg in ((1,1),(2,2),(5,2),(10,5)):
            key=f"A2-{chrom}-{cm:02d}cm-{deg:02d}deg"
            if cm == 10: aliases[key] = f"A1-{chrom}-A5"
            else: add(key,near(c,cm,deg),"A",save=True)
        add(f"A-first-{chrom}-A2",dict(first[chrom],initial=factor(first[chrom],"A2")),"A",save=True)

    c_room,_=historical(R["room-color-48D"])
    lamp=1
    truth=list(c_room["truth"][:42]); truth.extend([0,-1,0,0,0]);
    simple={}
    for key,outer,inner in (("narrow",20,12),("mid",50,30),("wide",90,54),("mid-soft",50,15),("mid-sharp",50,45)):
        x=list(truth); x[-2:]=[(outer-20)/80,inner/98]
        c=target(c_room, truth=x, initial=x, e28Spots=[lamp], active=[lamp],
                 e28Axes=["xyziabuv" if i==lamp else "" for i in range(7)], e33Simple=True,e33Only=[lamp])
        simple[key]=c
    complex_l2,_=historical(COMPLEX_L2)
    fixtures = dict(simple, **{"complex-L2": complex_l2, "double": control["double-spot-color"]})
    phi=math.pi/6
    for name,c in fixtures.items():
        for degrees in (5,20):
            p=spot_start(c,degrees,phi)
            for mode in ("Hard","Off"):
                q=target(p,target="Off") if mode=="Off" else p
                use_lamps = q["e28Spots"] if name=="double" else q["e28Spots"][:1]
                for i in use_lamps:
                    key=f"S12-{name}-{degrees:02d}-{mode}-L{i+1}"
                    add(key,q,"S12", policy="e33-spot-scan", e33Lamp=i,
                        e33Grid=(name in ("mid","complex-L2") and degrees==5 and mode=="Hard"))
                if name in ("mid","complex-L2","double"):
                    for kind in ("D","J"):
                        spec=dict(q,e28Axes=[("ab" if i in q["active"] and i in q["e28Spots"] else "")
                                             for i in range(len(q["e28Axes"]))]) if kind=="D" else q
                        add(f"S3-{name}-{degrees:02d}-{kind}-{mode}",spec,"S3",save=True)
    for chrom,c in first.items():
        p=dict(c,initial=factor(c,"A2"))
        for which in ("initial","stall"):
            for mode in ("Hard","Off"):
                for i in c["e28Spots"]:
                    q=target(p,target="Off") if mode=="Off" else p
                    if which=="stall": q=dict(q,e33Snapshot=f"A-first-{chrom}-A2")
                    add(f"S-{which}-{chrom}-{mode}-L{i+1}",q,"S12" if which=="initial" else "S-post",policy="e33-spot-scan",e33Lamp=i)

    for name in ("high-complex","low-complex","independent-fixed","classroom-L6-off","success-double-spot"):
        c,r=historical(SNAPSHOTS[name]); add(f"C-{name}",dict(c,initial=r["final"]),"C",policy="e33-residual")
    for name,origin in (("mixed-fixed","A-first-fixed-A2"),("mixed-color","A-first-color-A2"),("complex-L2-stall","S3-complex-L2-20-J-Hard")):
        add("C-"+name,dict(cases[origin],e33Snapshot=origin),"C",policy="e33-residual")

    three=archived_point(h,"room",32011)
    for name,c in (("three-point",three),("seven-point",control["OK20"]),
                   ("double-spot",control["double-spot-color"]),("mixed",cases["A-first-color-A2"])):
        for n in (1,3): add(f"B1-{name}-V{n}",c,"B",single=n==1,shared=True,save=True)
    for scene in ("room","complex"):
        for seed in (32011,32017):
            c=archived_point(h,scene,seed)
            if scene=="complex":
                c=target(c,active=c["active"][:2])
            for cm in (100,200):
                x=list(c["initial"])
                for i in c["active"]:
                    for j in range(4*i,4*i+3): x[j]=c["truth"][j]+(x[j]-c["truth"][j])*cm/20
                add(f"B2-{scene}-{seed}-{cm}",dict(c,initial=x,e28Distance=cm/100),"B",single=True,save=True)

    difficult,_=historical("R-color-full-4211-xyziuv-baseline")
    for name,c,u0 in (("ok20",control["OK20"],"R-OK20"),("point-color",difficult,None),
                      ("double",control["double-spot-color"],"R-double-spot-color"),("mix-fixed",first["fixed"],None),
                      ("mix-color",first["color"],None),("mix-axis",cases["A-first-color-A2"],"A-first-color-A2")):
        for n in range(4):
            key=f"U-{name}-U{n}"
            if n==0 and u0: aliases[key]=u0
            elif n==2 and name in ("ok20","mix-fixed"): aliases[key]=f"U-{name}-U0"
            else: add(key,c,"U",save=True,e33Unlock=n)
    for name,c in (("28D",control["OK20"]),("34D",first["fixed"]),("48D",first["color"])):
        add("U-parity-"+name,c,"U",policy="e33-unlock-parity")

    return dict(protocol="E33-O-v3", reference=REFERENCE, baseline=BASE, backend=BACKEND,
        requirements_sha256=(sha(REQUIREMENTS) if REQUIREMENTS.is_file() else
                             read(ROOT / "docs/blackbox-e33-o/manifest.json")["requirements_sha256"]), case_order=list(cases), cases=cases, arms=arms, aliases=aliases,
        limits=dict(seconds=300, time_marks=[60,120,180,240,300],camera_marks=[4725,9450,14175]),
        metrics=dict(position_cm=5,relative_intensity=.05,spot_deg=3,log_chroma=.05,mired=10,strict=[1,.01,.5]),
        spot=dict(abs_residual_floor=1e-9,noise_factor=5,adjacent_cos=.9,relative_prediction_improvement=.15,
                  h_deg=[.1,.25,.5,1,2,5,10], k=[.025,.05,.1,.2], beam_w_floor_deg=1, h_min_deg=.1,h_max_deg=5,
                  perturb_azimuth_degree=30,grid=[9,2.5], center_repeats=3,key_endpoints_repeats=3,
                  finite_query_directions=8, finite_seed=33239),
        joint=dict(relative_deviation=.25, absolute_deviation=1e-8, noise_factor=5, adjacent_cos=.9,
                   center_repeats=3,key_endpoints_repeats=3,scales=[.25,.5,1,2],physical_symmetry=.001, control_seed=32023),
        unlock=dict(initial_max_models=3, second_max_models=3,color_delay_max_models=6,
                    first_deadline_sec=37.5,full_deadline_sec=75,lambda_policy="inherit", u2_fixed="alias U0",
                    confirmation=["B1-independent-room-original", "second-seed-color-A0"]),
        conditions=dict(S4="two different fixture families with the same independently validated scale rule",
                        S5="local direction signal under the predeclared repeat bound; at most narrow and Complex L2",
                        E="two different failed states, at least one independent GT or new Spot fixture, stable direction deviation and independent endpoint repeats",
                        U_confirmation="non-oracle new recovery and no success-control regression"))


def e32_endpoints():
    selected=[]
    for row in rows(ROOT/"docs/blackbox-e32-o/curvature-scan.csv"):
        if row["arm"]!="OC-low-complex" or row["direction"] not in ("H1_weak_0","C3_weak_0"): continue
        for sign in ("plus","minus"):
            if row[sign+"_legal"]!="1": continue
            selected.append(dict(id=row["direction"]+"-"+row["scale"]+"-"+sign,
                theta=[float(v) for v in row[sign+"_theta"].split(";")]))
    if not selected: raise ValueError("Missing E32 OC-low archived endpoints")
    return selected


def run(args):
    args.output, args.project = args.output.resolve(), args.project.resolve()
    h = History(args.output)
    plan_file = args.output / "manifest-design.json"
    if not plan_file.is_file(): freeze(plan_file,plan(h))
    design = read(plan_file)
    # Retain the preregistered poses and fixture settings. A distinct cache key prevents
    # reuse of v1 matte targets captured by a source overlay without E33SimpleScope.
    for c in design["cases"].values():
        if c.get("e33Simple"):
            c["e33LegacyTarget"] = c["e28Target"]
            c["e28Target"] = digest(["E33-URP14-matte-v2", c["e28Target"]])
    extra = ["Assets/LightingMvp/Editor/E28Targets.cs", "Assets/LightingMvp/Editor/E33SpotAudit.cs",
             "Assets/LightingMvp/Editor/E33SpotAudit.cs.meta"]
    for item in ("Editor/E33ResidualAudit.cs", "Editor/E33Unlock.cs", "Editor/E33Correction.cs", "Runtime/ImageJacobianLmTrustRegion.cs", "Runtime/E33ActiveSet.cs"):
        rel="Assets/LightingMvp/"+item
        if (ROOT/"Light"/rel).is_file():
            extra.append(rel)
            if item.startswith(("Editor/E33", "Runtime/E33")): extra.append(rel+".meta")
    source=setup(args,h,project_root=HOME.resolve(),extra_sources=[p for p in extra if (ROOT/"Light"/p).is_file()])
    for stage in args.stage or STAGES:
        if stage in ("S3-blocks", "conditional"):
            supplemental(args,h,source,design,stage)
            continue
        affected=[a for a in design["arms"] if a["stage"]==stage and (not args.only or args.only==a["id"])
                  and (not args.simple_only or design["cases"][a["case"]].get("e33Simple"))]
        if not affected: continue
        if stage=="U":
            affected=[dict(a,policy="e33-unlock") if a["policy"]=="e31-lm" else a for a in affected]
        if stage=="C":
            affected=[dict(a,e33Endpoints=e32_endpoints()) if a["id"]=="C-low-complex" else a for a in affected]
        cases=dict(design["cases"])
        for a in affected:
            c=cases[a["case"]]
            if "e33Snapshot" in c:
                prior=args.output / "arms" / c["e33Snapshot"] / "result.json"
                receipt=read(prior) if prior.is_file() else {}
                if receipt.get("status") != "completed":
                    from blackbox_e26 import dump
                    dump(args.output/"arms"/a["id"]/"result.json",dict(id=a["id"],status="blocked",stop="Missing completed predecessor "+c["e33Snapshot"]))
                    continue
                cases[a["case"]]=dict(c,initial=receipt["final"],e33SnapshotSource=receipt["sourceSha256"])
        tag=(stage if not args.only else args.only)+"-"+args.revision
        materialize(args,source,dict(cases=cases),tag,affected)


def supplemental(args,h,source,design,stage):
    cases,arms={},[]
    def arm(key,c,group,policy="e31-lm",diagnostic=False,**options):
        spec=dict(c,id=key,e28Fixture="",initial_sha256=digest(c["initial"]),truth_sha256=digest(c["truth"]))
        a=trial_arm(group,spec,save=not diagnostic,**options)
        a["policy"]=policy
        if diagnostic:a.update(e31Seconds=0,e31Ledger=False,cap=100_000)
        cases[key]=spec;arms.append(a)
    def frozen(name):
        c,r=h.case(name);return dict(c,e33Origin=name),r
    def batch(group):
        selected=[a for a in arms if a["stage"]==group and (not args.only or a["id"]==args.only)]
        selected=[a for a in selected if not args.simple_only or cases[a["case"]].get("e33Simple")]
        if selected:materialize(args,source,dict(cases=cases),f"{group}-{args.revision}",selected)
    if stage=="S3-blocks":
        for k,c in design["cases"].items():
            if k.startswith("S3-") and "-J-" in k:
                arm("S3-block-"+k.removeprefix("S3-"),c,stage,"e33-spot-gram",True)
        batch(stage)
        # Negative control: an exactly upward narrow beam cannot hit the single horizontal receiver.
        # This is outside the S5 finite probe/online eligibility sample, and not used to select an FD rule.
        for shadow in ("Hard","Off"):
            c=design["cases"][f"S12-narrow-20-{shadow}-L2"]
            arm(f"S-saturation-{shadow}",spot_start(c,180,math.pi/6),"S-saturation","e33-spot-scan",True,e33Lamp=1)
        batch("S-saturation")
        return
    from blackbox_e33_o_report import build
    analysis=read(ROOT/"docs/blackbox-e33-o/conditional-inputs.json")
    gates=build(args.output,args.output/"condition-preview",preview=True)
    freeze(args.output/"conditional-launch-gates.json",gates)
    if gates["S5"]["status"]=="triggered":
        for k in gates["S5"]["states"]:
            c=design["cases"][k]; lamp=next(a["e33Lamp"] for a in design["arms"] if a["id"]==k)
            arm("S5-"+k,c,"S5","e33-spot-scan",True,e33Lamp=lamp,e33Finite=True)
        batch("S5")
    if gates["E"]["status"]=="triggered":
        for n in (0,1,2):arm(f"E-proposal-E{n}",design["cases"][analysis["E"]["fixed_proposal_state"]],"E-parity","e33-correction-parity",True,e33Correction=n)
        batch("E-parity")
        native=[read(args.output/"arms"/f"E-proposal-E{n}"/"result.json") for n in (0,1,2)]
        if not all(r["status"]=="completed" for r in native):
            print("E online arms blocked by fixed-state numerical/native parity.",flush=True)
        else:
            starts=analysis["E"]["original_starts"]
            for i,key in enumerate(starts):
                c=design["cases"][key] if key in design["cases"] else frozen(key)[0]
                for n in range(3): arm(f"E-start{i+1}-E{n}",c,"E-online","e33-correction",e33Correction=n)
            for key in analysis["E"]["controls"]:
                if key not in starts:
                    c,_=frozen(key)
                    arm("E-regression-"+key,c,"E-online","e33-correction",e33Correction=2)
            batch("E-online")
    selected=gates["U_confirmation"]["qualifying_schedules"]
    if selected:
        n=selected[0]
        for i,key in enumerate(analysis["U_confirmation"]):
            c=design["cases"][key] if key in design["cases"] else frozen(key)[0]
            for j in (0,n):arm(f"U_confirmation-{i+1}-U{j}",c,"U-confirm","e33-unlock",e33Unlock=j)
        batch("U-confirm")
    if gates["S4"]["status"]=="triggered":
        print("Frozen S4 gate met:",gates["S4"]["passing_rules"],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=HOME/"native")
    ap.add_argument("--project",type=Path,default=HOME/"project")
    ap.add_argument("--unity",type=Path,default=Path("E:/UnityEngine/2022.3.62f3c1/Editor/Unity.exe"))
    ap.add_argument("--package-cache",type=Path,default=ROOT/"tmp/e32-o/project/Library/PackageCache")
    ap.add_argument("--revision",default="e33-v3")
    ap.add_argument("--stage",action="append",choices=STAGES+("conditional",))
    ap.add_argument("--only")
    ap.add_argument("--simple-only", action="store_true", help="Limit requested stages to the matte receiver fixture.")
    args=ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
