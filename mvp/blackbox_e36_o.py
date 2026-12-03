"""E36-O preregistration and serial native experiment driver."""
import argparse
from pathlib import Path
from functools import lru_cache
import hashlib
import shutil
import zipfile

import numpy as np

import blackbox_e31
import blackbox_e32_o
from blackbox_e26 import digest, read
from blackbox_e29 import sha
from blackbox_e29_report import decode_target
from blackbox_e30 import freeze
from blackbox_e31 import invoke as unity_invoke
from blackbox_e32_o import BACKEND, ROOT, SCENES, materialize
from blackbox_e35_o import add
from blackbox_e35_o_report import f64

BASE = "57760b90e332f1b87331143db0989730e947258c"
HOME = ROOT / "tmp/e36-o"
E35 = ROOT / "docs/blackbox-e35-o"
OLD = ROOT / "tmp/e35-o/native"
REQ = Path.home() / "Downloads/E36-O_optimization_requirements.md"
STAGES = {0: ("full",), 1: ("G", "GI", "GIC"), 4: ("D", "DP", "DPI", "DPIC"),
          5: ("P", "PD", "PDI", "PDIC")}
SEEDS = (35017, 35023)
S_STATES = ("35017-A", "35023-A", "35017-B")
SPOT_STALL = "U-A-35001-B-U0"
CHANGES = ("Runtime/E33ActiveSet.cs", "Editor/E35Audit.cs", "Editor/E33Unlock.cs")


def design():
    return dict(protocol="E36-O", baseline=BASE, requirements_sha256=sha(REQ) if REQ.is_file() else None,
                backend=BACKEND, unity="2022.3.62f3c1", urp="14.0.12", graphics_api="D3D11",
                training=[0, 1, 2], held_out=[5, 6], target="Hard Linear HDR RGB", online_seconds=300,
                limits=dict(position_cm=5, spot_direction_deg=3, relative_intensity=.05, chromatic_log_ratio=.05, cone_angle_deg=3),
                gt=read(E35/"frozen-protocol.json")["preregistration"]["gt"]["B"],
                tiers={str(seed):dict(cm=cm, abs_log_i=power, abs_log_chroma=chroma, direction_degrees=20)
                       for seed,cm,power,chroma in zip(SEEDS,(10,20),(.25,.35),(.20,.30),strict=True)},
                schedules={str(u):list(s) for u,s in STAGES.items()},
                caps={"1":[3,3],"4":[2,2,2],"5":[2,2,2]}, full_unlock_deadline_s=75,
                U=[dict(id=f"U-{seed}-{d}-U{u}", state=f"{seed}-{d}", seed=seed, distribution=d, unlock=u)
                   for seed in SEEDS for d in "AB" for u in STAGES], historical_U_seeds=[35001,35009],
                S=dict(states=list(S_STATES), fractions=[1,.5,.25], replicates=3, minimum_wins=2,
                       margin="min(J0 repeats) - max(JD repeats) > max(3*repeat range,1e-12,1e-9*F0)",
                       online="no lost matched recovery and >=1 new recovery or both recovery pairs >=20% faster in time and images; no held-out Raw loss beyond 3x repeat range"),
                T=dict(spot=SPOT_STALL, mixed="first completed failing no_decreasing_step U0/U1/U4/U5 in seed order 35017,35023 on B with a legal queried rejected full LM endpoint",
                       directions=["P","D","I","C","Q1","Q2"], signs=[-1,1], scales=[.5,1], replicates=3,
                       noise="min(center repeats)-max(best repeats) > max(3*repeat range,1e-12,1e-9*F0)"),
                C=dict(spot="T-spot center", mixed="35023-B initial independent mixed state", scales=[1,.5,.25,.125],
                       directions=["canonical LM", "orthogonal P/D"], replicates=3, cosine_min=.90,
                       correction_change_max=.50, snr_min=3, online="not authorized"))


@lru_cache(maxsize=4)
def evidence_index(doc):
    return read(doc/"evidence-index.json")


def published_member(key, preferred):
    """Restore a missing prior receipt from its committed archive; a corrupt local receipt is an error."""
    if preferred.is_file():
        pinned_file(E35,key,preferred)
        return preferred
    idx=evidence_index(E35)
    rel=key if key in idx["members"] else key+".xor32shuffle"
    record=idx["members"][rel]
    archive=E35/record["archive"]
    with zipfile.ZipFile(archive) as z:
        payload=z.read(rel)
    if hashlib.sha256(payload).hexdigest()!=record["sha256"]:
        raise ValueError(f"Prior archive member changed: {rel}")
    dest=HOME/"ancestor-cache"/key
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(decode_target(payload) if record.get("codec")=="xor32shuffle" else payload)
    pinned_file(E35,key,dest)
    return dest


def pinned_file(doc, key, path):
    index=evidence_index(doc)
    record=index["members"].get(key) or index["members"].get(key+".xor32shuffle")
    expected=(record.get("decoded_sha256",record["sha256"]) if record else index.get("files",{}).get(key))
    if not expected or sha(path)!=expected:
        raise ValueError(f"Published evidence mismatch: {key}")
    return expected


def historical_arm(ident):
    rel=f"arms/{ident}"
    folder=OLD/rel
    if not (folder/"result.json").is_file():
        for key in evidence_index(E35)["members"]:
            if key.startswith(rel+"/"): published_member(key,OLD/key)
        folder=HOME/"ancestor-cache"/rel
    ledger={f:pinned_file(E35,f"{rel}/{f}",folder/f) for f in
            ("result.json","branch-trace.csv","budget-queries.csv","budget-candidates.csv","frozen-render-inputs.json","observation-cameras.csv","e33-unfreeze.csv")}
    r=read(folder/"result.json")
    if (OLD/"realized-U.json").is_file():
        c=read(OLD/"realized-U.json")["cases"][ident]
    else:
        _,kind,seed,dist,_=ident.split('-')
        inp=read(folder/"frozen-render-inputs.json")
        gt=read(E35/"frozen-protocol.json")["preregistration"]["gt"][kind]
        c=dict(gt,id=ident,initial=inp["initial"],truth=inp["truth"],target_sha256=inp["targetSha256"],
               e35NominalSeed=int(seed),e28InputSeed=int(seed),e35Distribution=dist)
    if r["status"]!="completed" or not np.allclose(r["initial"],c["initial"],atol=4e-16,rtol=0) or r["targetSha256"]!=c["target_sha256"]:
        raise ValueError(f"Invalid historical arm {ident}")
    return folder,r,c,ledger


def pin_target(args, key):
    manifest={}
    for folder,exts in (("targets",(".json",".rgb")),("observations",(".rgb",".sha256"))):
        (args.output/folder).mkdir(exist_ok=True)
        for ext in exts:
            rel=f"{folder}/{key}{ext}"
            original=published_member(rel,OLD/rel)
            expected=pinned_file(E35,rel,original)
            if not (args.output/rel).exists(): shutil.copyfile(original,args.output/rel)
            if sha(args.output/rel)!=expected: raise ValueError(f"Local target changed: {rel}")
            manifest[rel]=expected
    meta=read(args.output/f"targets/{key}.json")
    if meta["framesSha256"]!=manifest[f"targets/{key}.rgb"]:
        raise ValueError("Historical target metadata disagrees with published bytes")
    return manifest


def restore_settings(args, source):
    old_project=OLD.parent/"project"
    for name,v in source["settings"].items():
        if sha(args.project/"ProjectSettings"/name)!=v:
            original=next((p/"ProjectSettings"/name for p in (old_project,ROOT/"tmp/e34-o/project")
                           if sha(p/"ProjectSettings"/name)==v),None)
            if original is None: raise ValueError(f"E35 settings drift: {name}")
            shutil.copyfile(original,args.project/"ProjectSettings"/name)


def invoke(args, tag, cases, arms, source, entry="e27-run"):
    restore_settings(args,source)
    unity_invoke(args,tag,cases,arms,source,entry)


def setup(args, additions=()):
    old_project=OLD.parent/"project"
    if not args.project.is_relative_to(HOME.resolve()) or (args.project/"Temp/UnityLockfile").exists():
        raise ValueError(f"Run in an unlocked isolated project below {HOME}")
    args.output.mkdir(parents=True,exist_ok=True)
    args.project.mkdir(parents=True,exist_ok=True)
    if not (args.project/".e36-o").is_file():
        for folder in ("Assets","Packages","ProjectSettings","Library/PackageCache"):
            shutil.copytree(old_project/folder,args.project/folder,dirs_exist_ok=True)
        (args.project/".e36-o").write_text(BASE,encoding="ascii")
    old=read(published_member("source-e35-o-r5.json",OLD/"source-e35-o-r5.json"))
    protocol=read(E35/"frozen-protocol.json")
    pin=protocol["source_receipts"]["frozen-protocol-e35-o-r5.json"]
    if old["code"]!=pin["code"] or digest(old["source"])!=old["code"] or old["urp"]!="14.0.12":
        raise ValueError("E35 source identity mismatch")
    changes={f"Assets/LightingMvp/{x}" for x in (*CHANGES,*additions)}
    for rel in changes:
        shutil.copyfile(ROOT/"Light"/rel,args.project/rel)
        if (ROOT/"Light"/(rel+".meta")).is_file():
            shutil.copyfile(ROOT/"Light"/(rel+".meta"),args.project/(rel+".meta"))
    spec={k:sha(args.project/k) for k in old["source"].keys()|changes}
    drift=sorted(k for k in spec if old["source"].get(k)!=spec[k])
    if not set(drift)<=changes: raise ValueError(f"Unexpected E35 source drift: {set(drift)-changes}")
    restore_settings(args,pin)
    renderer={p.relative_to(args.project).as_posix():sha(p) for p in (args.project/"Assets/Settings").rglob("*.asset")}
    scenes={k:sha(args.project/v) for k,v in SCENES.items()}
    if renderer!=pin["renderer"] or scenes!=old["scenes"]: raise ValueError("Scene or renderer drift")
    package_lock=args.project/"Packages/packages-lock.json"
    if read(package_lock)["dependencies"]["com.unity.render-pipelines.universal"]["version"]!="14.0.12":
        raise ValueError("URP version drift")
    source=dict(revision=args.revision, baseline=BASE, e35_source=old["code"], code=digest(spec), source=spec,
                changed_files=drift, renderer=renderer, scenes=scenes, settings=pin["settings"],
                package_lock_sha256=sha(package_lock), urp=old["urp"])
    freeze(args.output/f"source-{args.revision}.json",source)
    snapshot=args.output/f"source-overlay-{args.revision}.zip"
    if not snapshot.exists():
        with zipfile.ZipFile(snapshot,"w",zipfile.ZIP_DEFLATED) as z:
            for rel in drift:
                z.write(args.project/rel,rel)
    blackbox_e31.BASE=BASE
    return source


def sample_starts(args, source, d, seeds=SEEDS, receipt="frozen-starts.json"):
    out,t=args.output,d["gt"]
    pinned=pin_target(args,t["e28Target"])
    freeze(out/"target-pins.json",pinned)
    samples={f"GT-B-{seed}-sampling":dict(t,id=f"GT-B-{seed}-sampling",e28Fixture="e31-existing",
                 e28InputSeed=seed,e28Distance=tier["cm"]/100,e28PerturbDegrees=tier["direction_degrees"],
                 e28IntensityStep=tier["abs_log_i"],e28ColorStep=tier["abs_log_chroma"])
             for seed in seeds for tier in [d["tiers"][str(seed)]]}
    pending={k:v for k,v in samples.items() if not (out/f"targets/fixtures/{k}/fixture.json").is_file()}
    if pending: invoke(args,"starts",pending,[],source,"e28-capture")
    starts={}
    for name,s in samples.items():
        folder=out/f"targets/fixtures/{name}"
        r=read(folder/"fixture.json")
        if r.get("e28Failure") or not np.array_equal(np.asarray(r["truth"],dtype=np.float32),np.asarray(t["truth"],dtype=np.float32)) or r["e28Target"]!=t["e28Target"]:
            raise ValueError(f"Invalid primary frozen start {name}: {r.get('e28Failure')}")
        a,b=t["truth"][:42]+r["initial"][42:],r["initial"]
        seed=s["e28InputSeed"]
        if f64(a[42:])!=f64(b[42:]): raise ValueError("A/B direction pairing failed")
        for dist,x in zip("AB",(a,b),strict=True):
            k=f"{seed}-{dist}"
            starts[k]=dict(t,id=k,initial=x,e28InputSeed=seed,e35NominalSeed=seed,e35GT="B",e35Distribution=dist,
                           e28Distance=r["e28Distance"] if dist=="B" else 0,e28Rejected=r["e28Rejected"],
                           e28PerturbDegrees=r["e28PerturbDegrees"],pose_sampling_sha256=sha(folder/"pose-sampling.csv"),
                           initial_float64_sha256=f64(x),truth_float64_sha256=f64(t["truth"]),direction_float64_sha256=f64(x[42:]),
                           packed_delta=(np.array(x)-t["truth"]).tolist(),actual_position_m=r["e28Distances"] if dist=="B" else [0]*7,
                           slot_identity=[dict(lamp=i+1,type="Spot" if i in t["e28Spots"] else "Point",source_slot=i) for i in t["active"]])
    freeze(out/receipt,starts)
    return starts


def run_group(args,source,stage,entries):
    cases,arms={},[]
    for ident,c,policy,kw in entries:
        add(cases,arms,ident,c,stage,policy,**kw)
        if stage not in {"U","S4","T-online","U-replicate","U-radius"}:
            arms[-1].update(e31Ledger=False,e31Seconds=0,cap=100_000)
    registered={}
    for plan in sorted(args.output.glob("realized-*.json")):
        spec=read(plan)
        for arm in spec['arms']:
            registered[arm['id'],spec['code']]=(arm,spec['cases'][arm['case']])
    pending=[]
    for arm in arms:
        p=args.output/f"arms/{arm['id']}/result.json"
        if not p.is_file():
            pending.append(arm)
            continue
        r=read(p)
        saved=registered.get((arm['id'],r.get('sourceSha256')))
        c=cases[arm['case']]
        if r['status']!='completed' or not saved or saved[0]!=arm or any(saved[1][k]!=c[k] for k in ('initial','truth','e28Target')):
            raise ValueError(f"Unusable existing receipt {arm['id']}: {r.get('reason')}")
    if pending:
        phase=stage
        if (args.output/f"realized-{phase}.json").exists():
            phase+=f"-{source['revision']}"
        previous=blackbox_e32_o.invoke
        try:
            blackbox_e32_o.invoke=invoke
            materialize(args,source,dict(cases=cases),phase,pending)
        finally:
            blackbox_e32_o.invoke=previous
        for arm in pending:
            r=read(args.output/f"arms/{arm['id']}/result.json")
            if r['status']!="completed" or r['sourceSha256']!=source['code']:
                raise ValueError(f"Invalid native receipt {arm['id']}: {r.get('reason')}")
    return arms


def primary(args,source,d):
    starts=sample_starts(args,source,d)
    rig=starts["35017-B"]
    parity=[("R36-roundtrip",rig,"e35-round-trip",{})]+[(f"R36-U{u}",rig,"e35-unlock-parity",dict(e33Unlock=u)) for u in STAGES]
    run_group(args,source,"R36",parity)
    for ident,*_ in parity:
        expected="exact_gt_round_trip" if ident=="R36-roundtrip" else "e36_fixed_state_parity"
        if read(args.output/f"arms/{ident}/result.json")["stop"]!=expected: raise ValueError(f"Mandatory preflight failed: {ident}")
    run_group(args,source,"U",[(a["id"],starts[a["state"]],"e33-unlock",dict(e33Unlock=a["unlock"])) for a in d["U"]])
    return starts


def secondary_design():
    return {'checkpoint_policy': {'matched_time': '10/30/60/120/180/240/300s clipped to the shortest run in each paired '
                                           'cohort; separate 300s carry-forward',
                           'matched_images': '25/50/100% of the smallest train-image count, rounded down to complete '
                                             'V0–V2 packs',
                           'candidate': 'lowest completed legal hard objective, never selected by held-out score'},
     'u5_independent': {'criterion': 'U5 adds >=1 B recovery not recovered by either U0 or U1, no loss of A recovery '
                                     'vs either, and no A held-out Raw >1.25x the better A U0/U1 score',
                        'seed': 35027,
                        'tier': 'same 20cm / .35 / .30 B tier as 35023; paired A with same 20-degree rotation',
                        'arms': 'U0/U1/U4/U5 at both A and B'},
     'radius': {'criterion': 'at least two failed main U4/U5 B arms with at least two distinct unlock models for '
                             'which the first trial on newly released axes differs in the radius clip when initial '
                             'versus saved live radius is substituted',
                'arms': 'first two qualifying failures in frozen order, current-radius alternative vs existing reset '
                        'control; exactly two new arms'}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",choices=("U","D"),default="U")
    ap.add_argument("--output",type=Path,default=HOME/"native")
    ap.add_argument("--project",type=Path,default=HOME/"project")
    ap.add_argument("--unity",type=Path,default=Path("E:/UnityEngine/2022.3.62f3c1/Editor/Unity.exe"))
    a=ap.parse_args()
    a.output,a.project=a.output.resolve(),a.project.resolve()
    d=design()
    if a.stage=="U":
        a.revision="e36-u1"
        source=setup(a)
        freeze(a.output/"manifest-design.json",d)
        freeze(a.output/"secondary-design.json",secondary_design())
        primary(a,source,d)
    else:
        from blackbox_e36_o_diagnostics import diagnostics
        diagnostics(a,d)


if __name__=="__main__":
    main()
