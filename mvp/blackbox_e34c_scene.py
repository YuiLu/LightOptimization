"""Install the fixed Inside Stage sample assets and run the unseen-geometry pairs."""

import itertools
import random
import re
import zipfile

import blackbox_e32c as e32
from blackbox_e32c_report import write_csv
import blackbox_e34c as plan
from blackbox_e34c_experiments import candidate_task, scored_trial, write_jsonl

SCENE = "inside-stage"
SOURCE = "freesleeperr/inside-stage-unity"
COMMIT = "f55fb25a9031a940821998470cd87336ad75ef6b"
ARCHIVE_SHA = "6f3a1b3dc7547894586202e2ba3edc33fd34400c18e22320687418a795f01175"
ASSET_ROOT = "Assets/E34InsideStage"
SCENE_FILE = f"{ASSET_ROOT}/Scn_InsideMood.unity"
TRAIN_STAGE = "D-targets-static"
HELD_STAGE = "D-held-static"
SEEDS = (3407, 3433)
BOUNDS = ((-4.8, .20, 4.2), (4.8, 3.0, 11.8))
HOLD_EYES = ((4.2, 2.6, 4.35), (-4.5, 2.3, 11.5))
HOLD_LOOKS = ((0, 1.0, 8.7), (0, 1.0, 7.15))
CASES = {
    "e34-stage-two": (((-.65, 1.75, 5.35), 2.5), ((3.62, 2.14, 10.15), 1.6)),
    "e34-stage-three": (((-3.63, 1.9, 8.5), 3.1), ((1.4, 2.25, 5.45), 2.2), ((.7, 2.6, 10.15), 1.45)),
}


def vector(x):
    return dict(zip("xyz", x))


def install(args):
    package = args.report / "inside-stage-native.zip"
    lock = args.report / "scene-source-lock.json"
    if not (args.project / "ProjectSettings/ProjectVersion.txt").exists():
        raise ValueError("Provide the existing Unity project for E34-C")
    if not package.is_file():
        upstream = args.work / "sources" / f"inside-stage-{COMMIT}.zip"
        if e32.sha_file(upstream) != ARCHIVE_SHA:
            raise ValueError("Unexpected publisher archive checksum")
        prefix = "inside-stage-unity-" + COMMIT + "/"
        sample = "Samples~/InsideStageDemo/"
        data = {}
        with zipfile.ZipFile(upstream) as source:
            for name in source.namelist():
                if not name.startswith(prefix) or name.endswith("/"):
                    continue
                relative = name[len(prefix):]
                if relative.startswith(sample):
                    q = relative[len(sample):]
                    if q.startswith(("Materials/", "Meshes/")) or q in ("Materials.meta", "Meshes.meta", "Scn_InsideMood.unity", "Scn_InsideMood.unity.meta"):
                        data[f"{ASSET_ROOT}/{q}"] = source.read(name)
                if relative in ("Shaders/VFX/InsideWetFloor.shader", "Shaders/VFX/InsideWetFloor.shader.meta"):
                    data[f"{ASSET_ROOT}/{relative.rsplit('/', 1)[1]}"] = source.read(name)
                if relative == "LICENSE.md":
                    data["LICENSE.md"] = source.read(name)
        scene_text = data[SCENE_FILE].decode("utf-8-sig")
        lights = len(re.findall(r"^--- !u!108 ", scene_text, re.M))
        if lights != 9 or b"MIT" not in data["LICENSE.md"]:
            raise ValueError("Publisher scene or license no longer matches the intended fixture")
        with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as dest:
            for path, contents in sorted(data.items()):
                entry = zipfile.ZipInfo(path)
                entry.compress_type = zipfile.ZIP_DEFLATED
                dest.writestr(entry, contents)
        profile = dict(min=vector(BOUNDS[0]), max=vector(BOUNDS[1]), ambient=.035,
                       hold_eyes=[vector(v) for v in HOLD_EYES], hold_looks=[vector(v) for v in HOLD_LOOKS])
        e32.dump(lock, dict(repository=SOURCE, source_commit=COMMIT, source_archive_sha256=ARCHIVE_SHA,
                            scene_asset=SCENE_FILE, actual_source_light_components=lights, scene_sha256=e32.sha(data[SCENE_FILE]),
                            asset_archive_sha256=e32.sha_file(package), license="MIT", assets={p: e32.sha(x) for p, x in data.items()},
                            profile=profile, training_camera="original Main Camera", held_views=[1, 2],
                            runtime="existing meshes, transforms, colliders and supported authored materials. Stock Forward+; authored lights, reflection, fog, optional effects and GI cleared on load."))
    config = e32.load(lock)
    if config["source_commit"] != COMMIT or config["asset_archive_sha256"] != e32.sha_file(package):
        raise ValueError("Frozen Inside Stage source asset bundle no longer matches")
    with zipfile.ZipFile(package) as bundle:
        if set(bundle.namelist()) != set(config["assets"]):
            raise ValueError("Unexpected Inside Stage asset inventory")
        for name, digest in config["assets"].items():
            payload = bundle.read(name)
            if e32.sha(payload) != digest or ".." in name.split("/"):
                raise ValueError(f"Invalid frozen Inside Stage asset: {name}")
            if name.startswith(ASSET_ROOT + "/"):
                plan.put(args.project / name, payload)
    return config


def external_task(config, ident, case, k, views=(0,), **fields):
    return dict(id=ident, case_id=case, scene=SCENE, scene_hash=config["scene_sha256"], external_scene=config["profile"],
                k=k, views=list(views), **fields)


def pre_audit(args, config, truth):
    samples = []
    r = random.Random(34479)
    for i in range(1024):
        p = [r.uniform(a, b) for a, b in zip(*BOUNDS)]
        samples.append((dict(id="audit-uniform", case="preflight", phase="bounded_uniform", slot=i), p))
    for case, rig in truth.items():
        for i, lamp in enumerate(rig):
            samples.append((dict(id=case, case=case, phase="gt", slot=i), [lamp["p"][d] for d in "xyz"]))
    options = dict(scene=SCENE, scene_hash=config["scene_sha256"], external_scene=config["profile"], k=3, views=[0])
    rows, renderers = plan.mesh_tasks(args, "D-preflight-geometry", {SCENE: samples}, {SCENE: options})
    if any(r["collider_legal"] != "True" or r["inside_closed"] or r["sphere_intersects"] for r in rows if r["phase"] == "gt"):
        raise ValueError("Frozen Inside Stage GT failed the collider and triangle audit")
    scene = e32.load(args.work / "evaluator/D-preflight-geometry" / SCENE / "scene.json")
    if scene["removed_lights"] != config["actual_source_light_components"] or len(renderers) < 8:
        raise ValueError("Inside Stage Unity scene did not load its expected geometry and lights")
    write_csv(args.report / "new-scene-mesh-preflight.csv", rows)
    write_csv(args.report / "new-scene-renderers.csv", renderers)
    e32.dump(args.work / "D-geometry-control.json", scene)


def phase_d(args):
    config = install(args)
    truth = {case: [e32.lamp(pos, power) for pos, power in rig] for case, rig in CASES.items()}
    e32.dump(args.work / "evaluator/D-frozen-gt.json", truth)
    pre_audit(args, config, truth)
    e32.dump(args.work / "D-capture-amendment.json", dict(initial_failure="the original animated Wet Floor failed exact repeat in the held cameras",
             cause="InsideWetFloor.shader computes ripple phase from _Time.y multiplied by _RippleSpeed",
             change="set _RippleSpeed to zero in per-renderer material overrides; recapture training and both held views before online trials",
             asset_bytes_changed=False, original_scene_geometry_retained=True, threshold=1e-12))
    local = args.work / "evaluator"
    train = e32.call(args, local, TRAIN_STAGE, "capture", [external_task(config, c, c, len(rig), rig=rig) for c, rig in truth.items()])
    held = e32.call(args, local, HELD_STAGE, "capture", [external_task(config, c, c, len(rig), (1, 2), rig=rig) for c, rig in truth.items()])
    targets = {}
    for case, rig in truth.items():
        target_path = train / case
        train_id = e32.load(target_path / "render.json")
        held_id = e32.load(held / case / "render.json")
        targets[case] = dict(target_sha256=train_id["target_hash"], held_sha256=held_id["target_hash"], gt_k=len(rig),
                            train_cameras=e32.load(target_path / "scene.json")["camera_ids"],
                            held_cameras=e32.load(held / case / "scene.json")["camera_ids"])
        plan.put(args.work / "blind/targets" / f"{case}.rgb", (target_path / "pixels.rgb").read_bytes())
    e32.dump(args.work / "D-target-identities.json", targets)
    jobs = []
    for case, seed, method in itertools.product(truth, SEEDS, ("U64", "G0")):
        task = external_task(config, f"{case}-{seed}-{method}", case, targets[case]["gt_k"], target_hash=targets[case]["target_sha256"])
        jobs.append(candidate_task(task, method, seed, 64 if method == "U64" else 256))
    out = e32.call(args, args.work / "blind", "D-new-geometry", "e33-run", jobs)
    trials, starts, points = [], [], []
    for job in jobs:
        path = out / job["id"]
        trial, start = scored_trial(job, path, truth[job["case_id"]])
        trials.append(trial); starts.append(start)
        pool = e32.table(path / "online-pool.csv")
        points.extend((dict(id=job["id"], case=job["case_id"], phase="pool", slot=int(p["index"])), [float(p[d]) for d in "xyz"]) for p in pool)
        points.extend((dict(id=job["id"], case=job["case_id"], phase="selected", slot=i), [l["p"][d] for d in "xyz"]) for i, l in enumerate(start["rig_native_parameters"]))
    options = dict(scene=SCENE, scene_hash=config["scene_sha256"], external_scene=config["profile"], k=3, views=[0])
    geometry, _ = plan.mesh_tasks(args, "D-acquired-geometry", {SCENE: points}, {SCENE: options})
    write_csv(args.report / "new-scene-mesh-acquired.csv", geometry)
    write_csv(args.report / "new-scene-trials.csv", trials)
    write_jsonl(args.report / "new-scene-initial-rigs.jsonl", starts)
    print("D unseen geometry", len(trials), "native trials", flush=True)
    return trials, starts, config
