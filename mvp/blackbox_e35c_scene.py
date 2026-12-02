"""Stage pinned Unity scene dependency graphs and execute E35-D."""

import itertools
from pathlib import Path, PurePosixPath
import random
import re
import subprocess
import zipfile

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_metrics import rig_hash
from blackbox_e32c_report import fidelity, pixels, write_csv
import blackbox_e34c as e34
from blackbox_e34c_experiments import candidate_task
from blackbox_e34c_scene import vector

MUSEUM = "a861c6bcaca3ebcd16649d2dc828944e389726e4"
ALCHEMIST = "a56df0beff8920699ddc14dfdb5153218b15e9af"
SCENES = {
    "e35-museum": dict(repository="jalagam-saineha/VR-Virtual-Museum", revision=MUSEUM,
                       source_scene="Scenes/MuseumScene.unity", authored_lights=10),
    "e35-alchemist": dict(repository="Praneet4042/TheForgottenHouse", revision=ALCHEMIST,
                          source_scene="BK_AlchemistHouse/Scenes/Scene.unity", authored_lights=6),
}
STAGED = "Assets/E35Scenes"
ASSET_TYPES = {".unity", ".prefab", ".mat", ".asset", ".fbx", ".obj", ".png", ".exr", ".jpg", ".jpeg",
               ".tga", ".tif", ".tiff", ".dds", ".psd", ".bmp", ".physicmaterial", ".cubemap", ".hdr"}
SERIALIZED = {".unity", ".prefab", ".mat", ".asset", ".physicmaterial"}
GUID = re.compile(rb"guid:\s*([a-f0-9]{32})", re.I)
META_GUID = re.compile(rb"(?m)^guid:\s*([a-f0-9]{32})")
LFS = b"version https://git-lfs.github.com/spec/v1"
TRAIN = "D-targets-static"
HELD = "D-held-static"
RET = "D-solution-retakes"
BATCH = "D-new-geometry"
RECAPTURE = "D-shared-prefix-recapture"
VALIDATED = "D-new-geometry-validated"
FIXTURES = {
    "e35-museum": dict(bounds=((3.82,1.0,-.2),(10.4,5.4,8.45)), eye=(8.65,2.2,-1.4), look=(6.2,1.65,5.35),
                       held=(((10.7,2.7,6.85),(6.15,1.55,3)),((4.15,2.65,7.8),(7.2,1.5,2.9))), fov=58),
    "e35-alchemist": dict(bounds=((1.4,1.04,1.6),(8.3,2.96,5.95)), eye=(7.9,1.7,2.1), look=(4.7,1.4,4.8),
                         held=(((2.1,1.85,5.6),(5.45,1.45,3.75)),((5.35,2.54,5.9),(6.35,1.49,2.3))), fov=58),
}
RIGS = {
    "e35-museum-k2": (((4.35,3.95,3.50),4.0),((8.85,3.35,5.9),4.35)),
    "e35-museum-k3": (((4.15,2.45,2.88),4.25),((6.65,3.65,6.3),6.4),((8.9,2.8,1.1),4.2)),
    "e35-alchemist-k2": (((3.1,2.30,4.82),2.8),((7.27,2.12,3.18),3.9)),
    "e35-alchemist-k3": (((2.73,2.24,3.25),2.65),((5.27,2.52,5.35),3.45),((7.48,2.36,4.26),2.25)),
}


def material_asset(path):
    return Path(path).suffix.lower() in ASSET_TYPES and Path(path).name != "LightingData.asset"


def stage_graph(descriptor, names, read, existing):
    source = descriptor["source_scene"]
    by_guid = {}
    metadata = {}
    for path in sorted(names):
        if path.endswith(".meta") and path[:-5] in names and material_asset(path[:-5]):
            data = read(path)
            key = META_GUID.search(data)
            if key:
                by_guid[key.group(1)] = path[:-5]
                metadata[path[:-5]] = data
    selected, unresolved, pending = {}, set(), {source}
    while pending:
        path = min(pending)
        pending.remove(path)
        if path in selected:
            continue
        data = read(path)
        if data.startswith(LFS):
            raise ValueError(f"Required Unity asset is an unresolved Git LFS pointer: {path}")
        meta = metadata.get(path)
        selected[path] = data
        if meta:
            selected[path + ".meta"] = meta
        text = meta or b""
        if Path(path).suffix.lower() in SERIALIZED and data.startswith(b"%YAML"):
            text += b"\n" + data
        for guid in GUID.findall(text):
            if guid in by_guid and guid not in existing:
                pending.add(by_guid[guid])
            elif guid not in existing and not guid.startswith(b"0000000000000000"):
                unresolved.add(guid.decode("ascii"))
    return selected, sorted(unresolved)


def stage(args):
    lock = args.work / "D-scene-source-lock.json"
    if lock.is_file():
        configs = e32.load(lock)
        if all((args.project/p).is_file() and e32.sha_file(args.project/p)==digest
               for config in configs.values() for p,digest in config["assets"].items()):
            return configs
    source = args.work / "sources"
    original = args.project / "Assets"
    if not (args.project / "ProjectSettings/ProjectVersion.txt").is_file():
        raise ValueError("E35-D needs the existing Unity project")
    guids = {}
    staged_path = args.project / STAGED
    for meta in original.rglob("*.meta"):
        if staged_path in meta.parents or meta == staged_path.with_suffix(".meta"):
            continue
        key = META_GUID.search(meta.read_bytes())
        if key:
            guids[key.group(1)] = meta
    configs = {}
    for slug, descriptor in SCENES.items():
        origin = {}
        if slug == "e35-museum":
            archive = source / f"museum-{MUSEUM}.zip"
            prefix = f"VR-Virtual-Museum-{MUSEUM}/Assets/"
            with zipfile.ZipFile(archive) as z:
                names = {n[len(prefix):] for n in z.namelist() if n.startswith(prefix) and not n.endswith("/")}
                assets, unresolved = stage_graph(descriptor, names, lambda n: z.read(prefix+n), guids)
            origin["source_archive_sha256"] = e32.sha_file(archive)
        else:
            checkout = source / "alchemist-source"
            revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"]).strip()
            if revision.decode() != descriptor["revision"]:
                raise ValueError("Alchemist House asset source checkout revision differs")
            base = checkout / "ForgottenHouse/Assets"
            names = {f.relative_to(base).as_posix() for f in (base / "BK_AlchemistHouse").rglob("*") if f.is_file()}
            eol = subprocess.check_output(["git", "-C", str(checkout), "ls-files", "--eol", "-z", "--",
                                           "ForgottenHouse/Assets/BK_AlchemistHouse"])
            normalize = {p.split(b"\t",1)[1].decode().removeprefix("ForgottenHouse/Assets/")
                         for p in eol.split(b"\0") if p.startswith(b"i/lf") and b"w/crlf" in p}
            def read_pinned(name):
                data = (base / name).read_bytes()
                return data.replace(b"\r\n",b"\n") if name in normalize else data
            assets, unresolved = stage_graph(descriptor, names, read_pinned, guids)
        scene = assets[descriptor["source_scene"]]
        count = len(re.findall(rb"^--- !u!108 ", scene, re.M))
        if count != descriptor["authored_lights"]:
            raise ValueError(f"Authored scene light count changed: {slug}")
        root = f"{STAGED}/{slug}"
        configs[slug] = dict(**descriptor, **origin, scene_asset=f"{root}/{descriptor['source_scene']}",
                             scene_sha256=e32.sha(scene), runtime_unresolved_guids=unresolved,
                             assets={f"{root}/{k}": e32.sha(v) for k,v in sorted(assets.items())})
        archived_scene = source / ({"e35-museum":"VR-Virtual-Museum-0.unity", "e35-alchemist":"TheForgottenHouse-2.unity"}[slug])
        if archived_scene.is_file() and e32.sha_file(archived_scene) != configs[slug]["scene_sha256"]:
            raise ValueError(f"Pinned source scene bytes disagree: {slug}")
        for path, data in assets.items():
            if ".." in PurePosixPath(path).parts or PurePosixPath(path).is_absolute():
                raise ValueError(f"Invalid Unity asset path: {path}")
            target = args.project / root / path
            e34.put(target, data)
            if path.endswith(".meta"):
                key = META_GUID.search(data)
                if key:
                    guids[key.group(1)] = target
        print(slug, len(assets), "source files", sum(map(len, assets.values())), "bytes", flush=True)
    e32.dump(lock,configs)
    return configs


def profile(config, bounds, eye, look, held, fov):
    return dict(asset_path=config["scene_asset"], min=vector(bounds[0]), max=vector(bounds[1]),
                train_eye=vector(eye), train_look=vector(look), fov=fov, ambient=.035,
                hold_eyes=[vector(x[0]) for x in held], hold_looks=[vector(x[1]) for x in held])


def frozen_fixtures(args):
    sources=stage(args)
    configs={slug:dict(source,scene=slug,profile=profile(source,**FIXTURES[slug])) for slug,source in sources.items()}
    return configs,{case:[e32.lamp(p,power) for p,power in rig] for case,rig in RIGS.items()}


def task(config, ident, case, k, views=(0,), **fields):
    return dict(id=ident, case_id=case, scene=config["scene"], scene_hash=config["scene_sha256"],
                external_scene=config["profile"], views=list(views), k=k, **fields)


def inspect(args, configs):
    jobs = []
    for slug, source in configs.items():
        setup = dict(source, scene=slug, profile=profile(source, ((-1,-1,-1),(1,1,1)),
                     (0,1,-3), (0,1,0), (((3,1,0),(0,1,0)),((-3,1,0),(0,1,0))), 58))
        jobs.append(task(setup, slug, slug, 2))
    return e32.call(args, args.work / "evaluator", "D-inspect", "e35-inspect", jobs)


def audit(args, configs, truth, phase, starts=None):
    entries = {scene:[] for scene in configs}
    for case, rig in truth.items():
        slug = case.rsplit("-",1)[0]
        if starts is None:
            entries[slug].extend((dict(id=case, case=case, phase="gt", slot=i),
                                  [lamp["p"][d] for d in "xyz"]) for i,lamp in enumerate(rig))
    for start in starts or []:
        case = start["case_id"]
        entries[case.rsplit("-",1)[0]].extend((dict(id=start["id"], case=case, phase=label, slot=i),
            [lamp["p"][d] for d in "xyz"]) for label,rig in (("selected",start["rig_native_parameters"]),("final",start["final"]))
            for i,lamp in enumerate(rig))
    options = {scene:{k:v for k,v in task(cfg,scene,scene,3).items() if k not in ("id","case_id")} for scene,cfg in configs.items()}
    rows, surfaces = e34.mesh_tasks(args, phase, entries, options)
    if starts is None and any(r["collider_legal"] != "True" or r["inside_closed"] or r["sphere_intersects"] for r in rows):
        raise ValueError("A fixed D rig intersects authored geometry or lies outside the collider domain")
    write_csv(args.report / f"{phase.lower()}.csv",rows)
    if starts is None:
        write_csv(args.report / "new-geometry-renderers.csv",surfaces)
    return rows


def render_targets(args, configs, truth):
    local = args.work / "evaluator"
    builder = lambda case: configs[case.rsplit("-",1)[0]]
    captures = {}
    for name, views in ((TRAIN,(0,)),(HELD,(1,))):
        jobs = [task(builder(case),case,case,len(rig),views,method="initial",rig=rig) for case,rig in truth.items()]
        captures[name] = e32.call(args, local, name, "capture", jobs)
    identities = {}
    for case in truth:
        a, b = [captures[stage] / case for stage in (TRAIN,HELD)]
        target, held = [e32.load(p / "render.json") for p in (a,b)]
        train_cam, held_cam = [e32.load(p / "scene.json")["camera_ids"] for p in (a,b)]
        if train_cam[0]["id"] != 0 or held_cam[0]["id"] != 1 or train_cam[0]["view"] == held_cam[0]["view"]:
            raise ValueError(f"Independent held camera protocol invalid: {case}")
        for render, folder in ((target,a),(held,b)):
            frame = pixels(folder/"pixels.rgb", render["target_hash"])
            if max(render["repeat_raw_loss"],render["repeat_log_loss"])>1e-12 or render["scale"]<=0 or np.ptp(frame)<=.01:
                raise ValueError(f"Static view failed repeatability or signal check: {folder}")
        response=[float(r["l2_ratio_to_full_rig_increment"]) for r in e32.table(a/"response.csv")]
        if len(response)!=len(truth[case]) or min(response)<.02:
            raise ValueError(f"One or more GT lamps was effectively invisible to the training camera: {case} {response}")
        data = dict(target_sha256=target["target_hash"], held_sha256=held["target_hash"],
                    train_cameras=train_cam, held_cameras=held_cam, k=len(truth[case]),
                    train_per_lamp_response_ratio=response,
                    train_repeat=max(target["repeat_raw_loss"],target["repeat_log_loss"]),
                    held_repeat=max(held["repeat_raw_loss"],held["repeat_log_loss"]))
        identities[case] = data
        e34.put(args.work / "blind/targets" / f"{case}.rgb",(a/"pixels.rgb").read_bytes())
    e32.dump(args.work / "D-target-identities.json",identities)
    return identities


def retakes(args, configs, starts, trials, identities):
    lookup = {}
    jobs = []
    for start in starts:
        case = start["case_id"]
        cfg = configs[case.rsplit("-",1)[0]]
        for stage, rig, expected in (("initial",start["rig_native_parameters"],start["initial_hash"]),
                                     ("final",start["final"],start["final_hash"])):
            if rig_hash(rig) != expected:
                raise ValueError(f"Published native rig SHA differs: {start['id']}/{stage}")
            ident = f"{start['id']}-{stage}"
            lookup[start["id"],stage] = ident
            jobs.append(task(cfg,ident,case,len(rig),(0,1),rig=rig))
    local = args.work / "evaluator"
    out = e32.call(args,local,RET,"capture",jobs)
    targets = {case:np.concatenate((pixels(local/TRAIN/case/"pixels.rgb",v["target_sha256"]),
                                    pixels(local/HELD/case/"pixels.rgb",v["held_sha256"]))) for case,v in identities.items()}
    for row in trials:
        case = row["case"]
        target_id = identities[case]
        for stage in ("initial","final"):
            path = out / lookup[row["id"],stage]
            shot = e32.load(path/"render.json")
            cameras = e32.load(path/"scene.json")["camera_ids"]
            if cameras != target_id["train_cameras"]+target_id["held_cameras"]:
                raise ValueError(f"Native retake used different camera matrices: {path.name}")
            metrics = fidelity(targets[case],pixels(path/"pixels.rgb",shot["target_hash"]),row["p90"])
            if abs(float(metrics["log"][0]**2)-row[f"{stage}_Hard_F"])>2e-6:
                raise ValueError(f"Retake training capture disagrees with optimization: {path.name}")
            for mapping, scores in metrics.items():
                row[f"{stage}_held_{mapping}_NRMSE"] = float(scores[1])
            row[f"{stage}_retake_rgb_sha256"] = shot["target_hash"]
            row[f"{stage}_retake_images_evaluator"] = shot["cameras"] * 3
        row["held_target_sha256"] = target_id["held_sha256"]


def run_geometry(args, configs, truth):
    from blackbox_e35c import D_SEEDS, dictionary_hash, prefix_hash, receipt
    local = args.work / "evaluator"
    e32.dump(local / "D-frozen-gt.json",truth)
    e32.dump(args.work / "D-fixtures.json",configs)
    audit(args,configs,truth,"D-geometry-preflight")
    identities = render_targets(args,configs,truth)
    jobs = []
    for case, seed, count in itertools.product(truth,D_SEEDS,(64,256)):
        method = "U64" if count==64 else "G0"
        cfg = configs[case.rsplit("-",1)[0]]
        job = task(cfg,f"D-{case}-{seed}-{method}",case,len(truth[case]),target_hash=identities[case]["target_sha256"])
        jobs.append(candidate_task(job,method,seed,count))
    out = e32.call(args,args.work/"blind",BATCH,"e35-run",jobs)
    def matching(directory, short, long):
        a,b=[e32.table(directory/j["id"]/"online-pool.csv") for j in (short,long)]
        if prefix_hash(a,64)!=prefix_hash(b,64):
            raise ValueError(f"D changed the first 64 candidate positions: {short['id']}")
        return dict(prefix_64=prefix_hash(a,64), U64_columns=dictionary_hash(a), U256_prefix_columns=dictionary_hash(b[:64]),
                    unequal_columns=sum(x["column_sha256"]!=y["column_sha256"] for x,y in zip(a,b)))

    primary_pairs=list(zip(jobs[::2],jobs[1::2],strict=True))
    corrections={}
    for short,long in primary_pairs:
        check=matching(out,short,long)
        if check["unequal_columns"]:
            key=short["id"].removesuffix("-U64")
            pair=[dict(j,id=j["id"]+"-shared",shared_columns=key,shared_prefix=64,write_shared_columns=i==0)
                  for i,j in enumerate((short,long))]
            corrections[short["id"]]=(pair,check,key)
    pairs_to_retake=[j for pair,_,_ in corrections.values() for j in pair]
    proof={}
    if pairs_to_retake:
        replacement = e32.call(args,args.work/"blind",RECAPTURE,"e35-run",pairs_to_retake)
        for short_id,(pair,check,key) in corrections.items():
            after=matching(replacement,*pair)
            if after["unequal_columns"]:
                raise ValueError(f"D shared U64 columns did not replay: {short_id}")
            proof[short_id]=dict(before=check,after=after,cache_sha256=e32.sha_file(args.work/"blind/dictionaries"/f"{key}.f32"))
    e32.dump(args.work/"D-prefix-replay-proof.json",proof)
    trial, starts, ranks = [], [], []
    for short,long in primary_pairs:
        fixed=corrections.get(short["id"])
        pair,directory,batch=(fixed[0],replacement,RECAPTURE) if fixed else ((short,long),out,BATCH)
        prefix_capture=0
        for j in pair:
            t,s,r=receipt(j,directory,truth[j["case_id"]],batch)
            if j["pool_size"]==64:
                prefix_capture=t["dictionary_capture_s"]
            t.update(geometry=j["scene"],shared_prefix_replay=int(bool(fixed)),
                     candidate_standalone_upper_s=t["candidate_seconds"]+(prefix_capture if t.get("reused_olat_columns",0) else 0))
            trial.append(t)
            starts.append(s)
            ranks.extend(r)
    audit(args,configs,truth,"D-geometry-acquired",starts)
    retakes(args,configs,starts,trial,identities)
    result = dict(trials=trial,starts=starts,ranks=ranks)
    e32.dump(args.work/f"{VALIDATED}-collected.json",result)
    print("D 24 native trials; verified 12 nested pairs and independent held retakes",flush=True)
    return result
