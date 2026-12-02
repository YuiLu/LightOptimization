"""Replay E32-C starts on the pinned native L0, with a separate offline evaluator."""
import argparse
import csv
import importlib.util
import io
import itertools
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

from blackbox_e32_o import ROOT, BASE, freeze, read, sha

HANDOFF = "e83bb672a385861caf56c6833b4869b512af0f15"
C_SOURCE = "9523e19efcbe2e566a18919da8a89ff383710052"
REL = "docs/blackbox-e32-c"
DEFAULT = ROOT / "tmp/e32-o/od"
DEST = ROOT / "docs/blackbox-e32-o"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen replay file changed: {path}")
    else:
        path.write_bytes(data)


def records(data):
    return [json.loads(line) for line in data.splitlines() if line]


def table(data):
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def source(revision, name):
    return git("show", f"{revision}:{name}")


def load_adapter(work):
    code = work / "adapter"
    for name in ("blackbox_e32c.py", "blackbox_e32c_metrics.py", "blackbox_e32c_report.py"):
        put(code / name, source(C_SOURCE, "mvp/" + name))
    exporter = code / "export_od_inputs.py"
    put(exporter, source(HANDOFF, REL + "/od-handoff/export_od_inputs.py"))
    spec = importlib.util.spec_from_file_location("e32c_export_od", exporter)
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)
    if (export.SOURCE, export.E31) != (C_SOURCE, BASE):
        raise ValueError("Candidate exporter references a different source or E31")
    sys.path.insert(0, str(code))
    import blackbox_e32c as study
    study.ROOT = ROOT
    return export, study


def rig_separation(left, right):
    """Minimax one-to-one XYZ distance in cm, independent of rig slot labels."""
    a, b = [[tuple(lamp["p"][axis] for axis in "xyz") for lamp in rig] for rig in (left, right)]
    if len(a) != len(b) or len(a) not in (2, 3):
        raise ValueError("Expected equal 2- or 3-Point rigs")
    return 100 * min(max(math.dist(x, y) for x, y in zip(a, q)) for q in itertools.permutations(b))


def select(starts, train_rows):
    """Select exactly four unique ranked C starts; no GT, held-out, or physical pass inputs."""
    ranked = {s["id"]: s for s in starts if s["group"] == "ranked_candidate"}
    if len(ranked) != 16 or set(ranked) != set(train_rows):
        raise ValueError("Incomplete ranked E32-C training ledger")
    for key, info in train_rows.items():
        if info["initial_F"] != ranked[key]["initial_train_F"] or not (0 <= info["final_F"] <= info["initial_F"]):
            raise ValueError(f"Unexpected training ledger: {key}")
    used, out = set(), []

    def choose(role, ids, key, rule, **extra):
        ident = min((x for x in ids if x not in used), key=lambda x: (*key(x), x))
        used.add(ident)
        out.append(dict(role=role, id=ident, selection=rule, **train_rows[ident], **{k:v[ident] for k,v in extra.items()}))

    initial = lambda key: train_rows[key]["initial_F"]
    final = lambda key: train_rows[key]["final_F"]
    converged = [x for x in ranked if train_rows[x]["stop"] == "near_zero_residual"]
    stalled = [x for x in ranked if train_rows[x]["stop"] == "no_decreasing_step"]
    choose("success_control", converged, lambda x: (final(x),), "Lowest final training F among near-zero stops")
    choose("failure_high_residual", stalled, lambda x: (-final(x),), "Highest final training F among non-decreasing stops")
    choose("failure_low_residual", [x for x in stalled if 0 < final(x) <= 1e-4], lambda x: (-initial(x), final(x)),
           "Among non-decreasing stops with sqrt(final training F) <= 1%, largest initial F")
    distances, peers = {}, {}
    for ident, r in ranked.items():
        peer, = [p for p in ranked.values() if (p["case_id"], p["pool_seed"]) == (r["case_id"], r["pool_seed"])
                 and p["candidate_method"] != r["candidate_method"]]
        distances[ident] = rig_separation(r["rig_native_parameters"], peer["rig_native_parameters"])
        peers[ident] = peer["id"]
    choose("displaced_candidate", ranked, lambda x: (-distances[x], -initial(x)),
           "Largest one-to-one XYZ separation from the other ranked method's proposal for the same target and pool seed; tie: higher initial F",
           paired_proposal_cm=distances, paired_proposal_id=peers)
    return out


def prepare(args):
    work = args.work
    export, study = load_adapter(work)
    loader = export.source_reader(ROOT, None)
    blind, offline = export.build(loader)
    if json.loads(blind["manifest.json"])["reference_budget"]["o_lm_only_seconds"] != 300:
        raise ValueError("The handoff uses a different LM-only budget")
    found = records(blind["candidate-starts.jsonl"])
    for name in ("manifest.json", "candidate-starts.jsonl", "l0-replay.json"):
        if source(HANDOFF, f"{REL}/od-handoff/{name}") != blind[name]:
            raise ValueError(f"Regenerated blind package disagrees with published handoff: {name}")
    ids = {s["id"] for s in found if s["group"] == "ranked_candidate"}
    fit = {r["id"]: {"initial_F": float(r["initial_F"]), "final_F": float(r["final_F"]), "stop": r["stop"]}
           for r in table(loader("trials.csv")) if r["id"] in ids}
    chosen = select(found, fit)
    design = dict(handoff_commit=HANDOFF, frozen_c_source=C_SOURCE, frozen_e31=BASE,
                  blind_manifest_sha256=export.digest(blind["manifest.json"]), selection=chosen, selection_input=fit,
                  candidate_source_ids=sorted(ids), backend=json.loads(blind["manifest.json"])["frozen_C_backend_sha256"],
                  lm_budget_seconds=300, lm_method="lm-only", historical_receipts_reused=False,
                  variant="E32-C frozen L0 (Point C3, Signed Log, strict collider, stable GPU Anchored FD / CPU Gram)",
                  comparison="Frozen L0 only; no O method cleared the independent gate",
                  far_trigger="Strict majority of 16 ranked single-view starts with one-to-one bottleneck >20 cm; offline only")
    freeze(work / "design-od.json", design)
    tasks = json.loads(blind["l0-replay.json"])["tasks"]
    mapping = {t["id"]: t for t in tasks}
    (work / "blind").mkdir(parents=True, exist_ok=True)
    freeze(work / "blind/replay.json", {"role": "run", "tasks": [mapping[r["id"]] for r in chosen]})
    for name, data in blind.items():
        if not name.startswith("unity-project/"):
            put(work / "blind" / name, data)
    # The evaluator directory is separate; the native replay job does not reference it.
    for name, data in offline.items():
        put(work / "evaluator" / name, data)
    project = args.project
    if (project / "Temp/UnityLockfile").exists():
        raise ValueError("The isolated replay project is already open in Unity")
    project.mkdir(parents=True, exist_ok=True)
    project_src = work / "frozen-c-source.zip"
    if not project_src.exists():
        subprocess.run(["git", "archive", "--format=zip", "-o", str(project_src), C_SOURCE,
                        "Light/Assets/LightingMvp", "Light/Packages", "Light/ProjectSettings"], cwd=ROOT, check=True)
    meta = json.loads(loader("manifest.json"))
    with zipfile.ZipFile(project_src) as z:
        # Renderer project settings in the capture archive take precedence over the Git defaults.
        published_assets = meta["archives"]["frozen-inputs.zip"]["members"]
        for m in z.infolist():
            if not m.is_dir():
                rel = m.filename.removeprefix("Light/")
                if "unity-project/" + rel not in published_assets:
                    data = z.read(m)
                    if Path(rel).name in meta["freeze"]["provenance"]["adapter"]:
                        # git archive can apply Windows checkout EOL conversion.
                        data = data.replace(b"\r\n", b"\n")
                        export.checked(data, meta["freeze"]["provenance"]["adapter"][Path(rel).name], rel)
                    destination = project/rel
                    if rel.startswith("ProjectSettings/") and destination.is_file() and (
                            destination.read_bytes().replace(b"\r\n", b"\n") == data.replace(b"\r\n", b"\n")):
                        # Unity can rewrite the line endings of unrelated generated defaults.
                        # The archived render settings still require their exact published bytes below.
                        continue
                    put(destination, data)
    input_bytes = loader("frozen-inputs.zip")
    with zipfile.ZipFile(io.BytesIO(input_bytes)) as z:
        for name, info in published_assets.items():
            if name.startswith("unity-project/"):
                data = export.checked(z.read(name), info["sha256"], name)
                put(project / name.removeprefix("unity-project/"), data)
    if args.package_cache.is_dir() and not (project / "Library/PackageCache").exists():
        shutil.copytree(args.package_cache, project / "Library/PackageCache")
    provenance = study.provenance(project)
    expected = meta["freeze"]["provenance"]
    # The released Python batch driver is orchestration, not part of the executable backend identity.
    if {k:v for k,v in provenance.items() if k != "driver"} != {k:v for k,v in expected.items() if k != "driver"}:
        raise ValueError("Native scene, settings, frozen backend, or adapter differs from E32-C provenance")
    freeze(work / "native-provenance.json", dict(provenance, historical_driver_sha256=expected["driver"]))
    print("Frozen OD roles:", [(v["role"], v["id"]) for v in chosen], flush=True)
    return design, study


def launch(args, study, directory, name, role, tasks):
    started = time.perf_counter()
    result = study.call(args, directory, name, role, tasks)
    timing = directory / f"process-{name}.json"
    if not timing.exists():
        freeze(timing, {"batch":name,"seconds":time.perf_counter()-started,"tasks":len(tasks)})
    return result


def compare_scene(path, expected):
    actual = read(path)
    if actual.keys() != expected.keys():
        raise ValueError(f"Native render receipt schema changed: {path}")

    def close(a, b):
        if isinstance(b, float):
            return math.isclose(a, b, rel_tol=1e-6, abs_tol=2e-7)
        if isinstance(b, dict):
            return a.keys() == b.keys() and all(close(a[k], v) for k, v in b.items())
        if isinstance(b, list):
            return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
        return a == b

    for key in expected.keys() - {"gpu", "driver", "warm_cameras"}:
        if not close(actual[key], expected[key]):
            raise ValueError(f"Native render receipt differs at {key}: {path}")
    return actual


def replay_inputs(work, export):
    blind_manifest = work/"blind/manifest.json"
    blind = read(blind_manifest)
    offline = read(work/"evaluator/manifest.json")
    design = read(work/"design-od.json")
    if offline["blind_manifest_sha256"] != sha(blind_manifest) or design["blind_manifest_sha256"] != sha(blind_manifest):
        raise ValueError("Blind and offline manifest identities differ")
    for root, manifest in (("blind", blind), ("evaluator", offline)):
        for name, expected in manifest["members_sha256"].items():
            if not name.startswith("unity-project/") and sha(work/root/name) != expected:
                raise ValueError(f"Frozen input hash differs: {name}")
    starts = {s["id"]: s for s in records((work/"blind/candidate-starts.jsonl").read_bytes())}
    for key, start in starts.items():
        packed = export.packed_rig(start["rig_native_parameters"])
        export.checked(packed, start["initial_hash"], key)
        if packed.hex() != start["initial_xyzI_f32le_hex"]:
            raise ValueError(f"Candidate float32 encoding differs: {key}")
    return blind, offline, design, starts


def offline_distribution(work, starts, offline):
    items = [dict(id=s["id"], case=s["case_id"], method=s["candidate_method"],
                  bottleneck_position_cm=rig_separation(s["rig_native_parameters"], offline["cases"][s["case_id"]]["rig_gt"]))
             for s in starts.values() if s["group"] == "ranked_candidate"]
    tiers = {str(cm):sum(r["bottleneck_position_cm"] > cm for r in items) for cm in (5,10,20,30,60)}
    data = dict(n=len(items), above_cm=tiers, triggered=tiers["20"] > len(items)/2, rows=items)
    freeze(work/"candidate-distance-audit.json", data)
    return data


def checked_run(path, task, target, export, published=None):
    actual = read(path/"result.json")
    scores = table((path/"scores.csv").read_bytes())
    start_hash = export.digest(export.packed_rig(task["rig"]))
    if (not (path/"complete").is_file() or len(scores) < 2 or actual["id"] != task["id"] or actual["method"] != "lm-only"
            or actual["case_id"] != task["case_id"] or actual["scene"] != task["scene"] or actual["k"] != task["k"]
            or actual["camera_ids"] != task["views"] or actual["scene_hash"] != task["scene_hash"]
            or actual["target_hash"] != task["target_hash"] or actual["initial_hash"] != start_hash
            or export.digest(export.packed_rig(actual["initial"])) != start_hash
            or export.digest(export.packed_rig(actual["final"])) != actual["final_hash"]
            or not math.isclose(actual["log_p90"], target["log_p90"], rel_tol=1e-12)
            or not 0 <= actual["lm_time"] == actual["budget_time"] <= 300
            or actual["gpu_columns"] < 1
            or actual["total_cameras"] != actual["hard_cameras"]+actual["off_cameras"]
            or actual["total_cameras"] != sum(actual[f"{x}_cameras"] for x in ("setup", "candidate", "lm"))):
        raise ValueError(f"Invalid L0 identity, native budget, or serialization: {path}")
    scene = compare_scene(path/"scene.json", target["native_scene_receipt"])
    first, second = scores[:2]
    pack_csv = lambda row: export.packed_rig([
        dict(p=dict(zip("xyz", xyz_i[:3])), intensity=xyz_i[3]) for xyz_i in
        itertools.batched(map(float, row["rig_xyzI"].split(";")), 4)])
    first_lm_hash = export.digest(pack_csv(second))
    if ([first["stage"], second["stage"]] != ["initial_retake", "lm_initial"]
            or export.digest(pack_csv(first)) != start_hash or not export.close(first["F"], actual["initial_F"])):
        raise ValueError(f"Invalid entry scores: {path}")
    if published and (first_lm_hash != published["first_native_lm_evaluation"]["rig_hash"]
                      or abs(actual["initial_F"] - published["initial_train_F"]) > 2e-8
                      or abs(float(second["F"]) - published["first_native_lm_evaluation"]["F"]) > 2e-8):
        raise ValueError(f"Native initial replay differs from C: {path}")
    return actual, scene, first_lm_hash


def make_retake(task, ident, views, rig, kind="retake"):
    return dict(id=ident, case_id=task["case_id"], scene=task["scene"], scene_hash=task["scene_hash"],
                k=task["k"], views=views, rig=rig, method=kind)


def retake_tasks(task, held, r):
    return [make_retake(task, f'{task["id"]}-{phase}', task["views"] + held, r[phase], phase)
            for phase in ("initial", "final")]


def evaluate_od(args, export, study, blind, offline, design, starts):
    work = args.work
    tasks = read(work/"blind/replay.json")["tasks"]
    captures = []
    for task in tasks:
        ident, case = task["id"], task["case_id"]
        native = work/"blind/od-l0"/ident
        r, _, _ = checked_run(native, task, blind["cases"][case], export, starts[ident])
        captures.extend(retake_tasks(task, offline["cases"][case]["held_camera_ids"], r))
    for task in {t["case_id"]:t for t in tasks}.values():
        case = task["case_id"]
        ref = offline["cases"][case]
        captures.append(make_retake(task, case+"-gt", task["views"]+ref["held_camera_ids"], ref["rig_gt"], "gt-repeat"))
    launch(args, study, work/"evaluator", "od-retakes", "capture", captures)


B_RECIPES = {"room": (3, 32929, "room-free3"), "complex": (2, 32933, "complex-free2")}
B_SEEDS = (32011, 32017)


def calibration(args, export, study, blind, dist):
    """Redo the single-view calibration on the actual C primary pose and white Point domain."""
    import random

    work = args.work / "calibration"
    targets = []
    for scene, (k, seed, source_case) in B_RECIPES.items():
        ref = blind["cases"][source_case]
        targets.append(study.task(f"ob-match-{scene}", f"ob-match-{scene}", scene, k,
                                  ref["camera_ids"], method="free", seed=seed,
                                  rig_options=study.gt_options(scene, "free", seed, k)))
    work.mkdir(parents=True, exist_ok=True)
    gt = launch(args, study, work, "targets-train", "capture", targets)
    domains, trial_tasks, direction_tasks, held_tasks, directions = {}, [], [], [], {}
    for task in targets:
        ident, scene = task["id"], task["scene"]
        _, _, ref_id = B_RECIPES[scene]
        ref = blind["cases"][ref_id]
        compare_scene(gt/ident/"scene.json", ref["native_scene_receipt"])
        rig = read(gt/ident/"rig.json")["lamps"]
        if len(rig) != task["k"]:
            raise ValueError(f"Invalid independent calibration GT: {ident}")
        receipt = read(gt/ident/"render.json")
        train = (gt/ident/"pixels.rgb").read_bytes()
        if sha(gt/ident/"pixels.rgb") != receipt["target_hash"]:
            raise ValueError(f"Calibration target hash differs: {ident}")
        put(work/"blind/targets"/(ident+".rgb"), train)
        domains[ident] = dict(log_p90=receipt["scale"], target_hash=receipt["target_hash"],
                              native_scene_receipt=read(gt/ident/"scene.json"), rig_gt=rig, gt_seed=task["seed"],
                              camera_ids=task["views"], held_camera_ids=[3,4], source_camera_case=ref_id)
        held_tasks.append(make_retake(task, ident, [3,4], rig, "held-gt"))
        for seed in B_SEEDS:
            tiers = (5,10,20,30,60) if seed == B_SEEDS[0] and dist["triggered"] else (5,10,20)
            rng = random.Random(seed)
            options = []
            for _ in range(256):
                unit = []
                for _ in rig:
                    y, phi = rng.uniform(-1,1), rng.uniform(0,2*math.pi)
                    xz = math.sqrt(1-y*y)
                    unit.append((xz*math.cos(phi), y, xz*math.sin(phi)))
                options.append(unit)
            key = f"{ident}-{seed}"
            directions[key] = (task, rig, tiers, options)
            definition = make_retake(task, key, task["views"], rig, "direction")
            del definition["rig"]
            definition["rig_options"] = [{"lamps": perturb(study, rig, u, max(tiers))} for u in options]
            direction_tasks.append(definition)
    # For the smaller tiers the center's native .44 m clearance exceeds .30 + .06 m;
    # bounds are convex. The largest endpoint still passes Snapshot.Legal separately.
    samples = launch(args, study, work, "directions", "capture", direction_tasks)
    design = dict(cases=domains, arms=[])
    for key, (task, rig, tiers, options) in directions.items():
        chosen = read(samples/key/"rig.json")["option"]
        seed = int(key.rsplit("-",1)[1])
        for cm in tiers:
            ident = f"{key}-{cm:02d}"
            case = task["case_id"]
            xyzi = perturb(study, rig, options[chosen], cm)
            trial_tasks.append(study.task(ident, case, task["scene"], task["k"], task["views"], method="lm-only", seed=seed,
                                          rig=xyzi, target_hash=domains[case]["target_hash"]))
            design["arms"].append(dict(id=ident, case_id=case, seed=seed, requested_cm=cm, sampled_direction_index=chosen,
                                       unit_directions=options[chosen]))
    freeze(work/"design-calibration.json", design)
    fitted = launch(args, study, work/"blind", "ob-l0", "run", trial_tasks)
    captures = []
    for task in trial_tasks:
        ref = domains[task["case_id"]]
        r, _, _ = checked_run(fitted/task["id"], task, ref, export)
        captures.extend(retake_tasks(task, ref["held_camera_ids"], r))
    launch(args, study, work, "targets-held", "capture", held_tasks)
    launch(args, study, work, "ob-retakes", "capture", captures)


def perturb(study, rig, directions, cm):
    return [study.lamp([l["p"][axis]+u*cm/100 for axis, u in zip("xyz", ray)], 2.0)
            for l, ray in zip(rig, directions)]


def analyze_arm(export, metrics, evaluate, native, retakes, task, target, truth, held, expected_scene, target_rgb,
                stage, info, figure=None, start=None):
    import numpy as np

    r, scene, first_lm_hash = checked_run(native, task, target, export, start)
    states = evaluate.scored_states(native, truth)
    best = next(s for s in reversed(states) if s["improved"])
    if (not export.close(best["F"], r["final_F"]) or best["hash"] != r["final_hash"]
            or best["stage"] != r["best_phase"] or not export.close(min(s["F"] for s in states), r["final_F"])):
        raise ValueError(f"Final state is not the budgeted best legal native F: {native}")
    draws = table((native/"draws.csv").read_bytes())
    if sum(int(d["group_cameras"]) for d in draws) != r["total_cameras"]:
        raise ValueError(f"Unaccounted optimization camera shots: {native}")
    checks, milestones = evaluate.ledger_stats(r, states, draws)
    view_ids = task["views"]+held["held_camera_ids"]
    roles = ["train"]*len(task["views"])+["held"]*len(held["held_camera_ids"])
    row = dict(arm=task["id"], stage=stage, case=task["case_id"], family=r["scene"],
               light_count=r["k"], dim=r["k"]*4, backend="E32-C-L0", lm_budget_s=300,
               target_sha256=r["target_hash"], native_initial_sha256=r["initial_hash"], final_sha256=r["final_hash"],
               first_lm_native_sha256=first_lm_hash, scene_sha256=r["scene_hash"], train_scale=r["log_p90"], views=len(task["views"]),
               training_views=task["views"], held_views=held["held_camera_ids"], held_target_sha256=held["held_hash"],
               initial_f=r["initial_F"], final_f=r["final_F"], stop=r["stop"], optimization_s=r["lm_time"],
               seconds=r["total_time"], images=r["total_cameras"], lm_images=r["lm_cameras"],
               initialization_images=r["candidate_cameras"], setup_images=r["setup_cameras"],
               hard_images=r["hard_cameras"], off_images=r["off_cameras"], gpu_columns=r["gpu_columns"],
               render_s=r["render_time"], readback_s=r["readback_time"], cpu_gram_s=r["cpu_gram_time"],
               gpu_column_s=r["gpu_column_time"], local_gpu=scene["gpu"], **info)
    offset = r["total_time"]-r["budget_time"]
    row.update({k.replace("_seconds","_arm_s"): v for k,v in milestones.items() if not k.startswith("first_eligible_state")})
    row.update({f"first_{k}_s": (max(0., milestones[f"first_{k}_seconds"]-offset)
                                  if milestones[f"first_{k}_seconds"] != "" else "") for k in ("candidate", "incumbent")})
    retake_images, retake_s = 0, 0.
    rgb = {}
    for phase in ("initial", "final"):
        folder = retakes/f'{task["id"]}-{phase}'
        compare_scene(folder/"scene.json", expected_scene)
        receipt = read(folder/"render.json")
        retake_images += receipt["cameras"]
        retake_s += receipt["seconds"]
        rgb[phase] = evaluate.pixels(folder/"pixels.rgb", receipt["target_hash"])
        f = evaluate.camera_metrics(target_rgb, rgb[phase], view_ids, roles, r["log_p90"])
        if abs(f["train_log"]**2-r[phase+"_F"]) > 2e-8 + 2e-6*r[phase+"_F"]:
            raise ValueError(f"Hard RGB retake disagrees with training F: {folder}")
        row.update({f"{phase}_{key}": value for key,value in f.items()})
        phys = metrics.errors(truth, r[phase])
        row.update({f"{phase}_{key}":value for key,value in dict(
            passed=bool(phys["passed"]), joint_count=phys["joint_count"],
            position_cm=phys["position_cm"].tolist(), relative_i=phys["relative_i"].tolist(), log_i=phys["log_i"].tolist(),
            max_cm=float(max(phys["position_cm"])), median_cm=float(np.median(phys["position_cm"])),
            max_relative_i=float(max(phys["relative_i"])), median_relative_i=float(np.median(phys["relative_i"])),
            max_log_i=float(max(phys["log_i"])), median_log_i=float(np.median(phys["log_i"])),
            one_to_one_bottleneck_cm=rig_separation(truth, r[phase])).items()})
    row.update(status="pass" if row["final_passed"] else "fail", retake_images=retake_images, retake_s=retake_s)
    if figure:
        contact_sheet(figure, evaluate, target_rgb, rgb, roles, view_ids)
    return row, [dict(c, stage=stage) for c in checks]


def contact_sheet(path, evaluate, target, rgb, roles, views):
    import numpy as np
    from PIL import Image, ImageDraw

    w,h = 292,167
    out = Image.new("RGB", (3*w, (h+24)*len(views)), (27,29,35))
    draw = ImageDraw.Draw(out)
    for x,(title,frames) in enumerate((("GT Target",target),("Initial",rgb["initial"]),("Returned L0",rgb["final"]))):
        for i, (view, role) in enumerate(zip(views,roles)):
            display = evaluate.display(frames[i][::-1])
            img = Image.fromarray(np.uint8(np.clip(display,0,1)*255+.5)).resize((w,h), Image.Resampling.LANCZOS)
            y = i*(h+24)
            draw.text((x*w+7,y+5), f"{title} | {role} v{view}", fill=(239,240,244))
            out.paste(img,(x*w,y+24))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path, optimize=True)


def with_held(scene, held_scene):
    return dict(scene, camera_ids=scene["camera_ids"]+held_scene["camera_ids"])


def calibration_camera_audit(blind):
    result = {}
    source_manifest = json.loads(source(OLD_PUBLICATION, "docs/blackbox-e32-o/manifest.json"))
    for scene, (_,_,case) in B_RECIPES.items():
        name = f"arms/OB-point-{scene}-32011-05/observation-cameras.csv"
        reference = blind["cases"][case]["native_scene_receipt"]["camera_ids"][0]
        # Read the archived observation so no unpublished O-B run directory is needed.
        for filename in source_manifest["native_archives"]:
            path = ROOT/"docs/blackbox-e32-o"/filename
            with zipfile.ZipFile(path) as z:
                if name not in z.namelist():
                    continue
                data = z.read(name)
                if sha_blob(data) != source_manifest["native_members_sha256"][name]:
                    raise ValueError("Original C/O camera witness is corrupt")
                previous = table(data)[0]
                break
        else:
            raise ValueError(f"Missing original camera witness: {name}")
        a = list(map(float,previous["world_to_camera"].split(";")))  # old O stores row-major
        b = [reference["view"][c*4+r] for r in range(4) for c in range(4)]
        result[scene] = dict(camera_id=reference["id"], previous_pose=a, c_pose=b,
                             previous_matches_c_pose=all(abs(x-y)<1e-6 for x,y in zip(a,b)))
    return result


OLD_PUBLICATION = "ed5982d68b5d3651c461df93be5a6274d77f263d"


def sha_blob(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def report(args):
    import numpy as np
    from blackbox_e26 import dump
    from blackbox_e31_report import table as write_table
    from blackbox_e32_o_report import wilson

    work, dest = args.work, args.dest
    export, _ = load_adapter(work)
    import blackbox_e32c_metrics as metrics
    import blackbox_e32c_report as evaluator

    blind, offline, design, starts = replay_inputs(work, export)
    dist = offline_distribution(work, starts, offline)
    camera_audit = calibration_camera_audit(blind)
    history = {r["id"]: r for r in records((work/"evaluator/historical-c32.jsonl").read_bytes())}
    case_design = read(work/"calibration/design-calibration.json")
    captures = work/"evaluator/od-retakes"
    b_dir = work/"calibration"
    replay, calib, checks, gt_repeats, evidence, fig_paths = [], [], [], [], {}, []

    def keep(folder, names):
        for name in names:
            file = folder/name
            evidence[file.relative_to(work).as_posix()] = file

    def scores(target, held, train_data, held_data, expected_scene):
        t = evaluator.pixels(train_data, target["target_hash"])
        h = evaluator.pixels(held_data, held["held_hash"])
        return np.concatenate((t,h)), with_held(target["native_scene_receipt"], expected_scene)

    for task, role in zip(read(work/"blind/replay.json")["tasks"], design["selection"], strict=True):
        ident, case = task["id"], task["case_id"]
        if ident != role["id"]:
            raise ValueError("Replay job differs from registered role list")
        start, target, held = starts[ident], blind["cases"][case], offline["cases"][case]
        target_rgb, scene = scores(target, held, work/"blind"/target["target_path"],
                                  work/"evaluator"/held["held_path"], held["native_held_scene_receipt"])
        h = history[ident]["c_full_wall_reference"]
        native = work/"blind/od-l0"/ident
        fig = dest/"figures"/f"OD-{ident}.png"
        row, points = analyze_arm(export, metrics, evaluator, native, captures, task, target, held["rig_gt"], held,
            scene, target_rgb, "O-D", dict(role=role["role"], selection=role["selection"], c_method=start["candidate_method"],
                    input_sha256=start["initial_hash"], input_target_sha256=start["target_hash"], input_backend=design["backend"],
                    paired_proposal_cm=role.get("paired_proposal_cm"), paired_proposal_id=role.get("paired_proposal_id"),
                    c_initial_f=h["initial_F"], c_final_f=h["final_F"], c_full_pipeline_physical=h["status"],
                    c_full_pipeline_lm_s=h["lm_time"], c_full_pipeline_s=h["total_time"], c_full_pipeline_images=h["total_cameras"],
                    c_full_pipeline_held_log=h["final_held_log"], c_full_pipeline_stop=h["stop"], baseline_reused=False), fig, start)
        replay.append(row)
        checks.extend(points)
        keep(native, ("result.json", "scene.json", "scores.csv", "draws.csv"))
        for phase in ("initial", "final"):
            keep(captures/f"{ident}-{phase}", ("scene.json", "render.json"))
        keep(captures/f"{ident}-initial", ("response.csv",))
        fig_paths.append(fig.relative_to(dest).as_posix())
        gt_path = captures/f"{case}-gt"
        compare_scene(gt_path/"scene.json", scene)
        gt = read(gt_path/"render.json")
        keep(gt_path, ("scene.json", "render.json"))
        if not any(item["case"] == case for item in gt_repeats):
            rmse = evaluator.camera_metrics(target_rgb, evaluator.pixels(gt_path/"pixels.rgb", gt["target_hash"]),
                   task["views"]+held["held_camera_ids"], ["train"]*len(task["views"])+["held"]*len(held["held_camera_ids"]), target["log_p90"])
            gt_repeats.append(dict(case=case, stage="O-D-cross-machine-GT", render_hash=gt["target_hash"], images=gt["cameras"],
                                   seconds=gt["seconds"], local_repeat_log_loss=gt["repeat_log_loss"], **rmse))

    b_tasks = {t["id"]:t for t in read(b_dir/"blind/ob-l0.json")["tasks"]}
    for arm in case_design["arms"]:
        ident, case, cm = arm["id"], arm["case_id"], arm["requested_cm"]
        task, target = b_tasks[ident], case_design["cases"][case]
        train, hold = b_dir/"targets-train"/case, b_dir/"targets-held"/case
        held = dict(held_camera_ids=target["held_camera_ids"], held_hash=read(hold/"render.json")["target_hash"])
        target_rgb, scene = scores(target, held, train/"pixels.rgb", hold/"pixels.rgb", read(hold/"scene.json"))
        native = b_dir/"blind/ob-l0"/ident
        fig = dest/"figures"/f"{ident}.png" if cm == 60 else None
        if fig:
            fig_paths.append(fig.relative_to(dest).as_posix())
        row, points = analyze_arm(export, metrics, evaluator, native, b_dir/"ob-retakes", task, target, target["rig_gt"], held,
                                  scene, target_rgb, "O-B-far" if cm > 20 else "O-B-C-matched",
                                  dict(requested_cm=cm, seed=arm["seed"], camera_source_case=target["source_camera_case"]), fig)
        if any(abs(x-cm)>.002 for x in row["initial_position_cm"]):
            raise ValueError(f"Realized calibration lacks the registered displacement: {ident}")
        calib.append(row)
        checks.extend(points)
        keep(native, ("result.json", "scene.json", "scores.csv", "draws.csv"))
        for phase in ("initial", "final"):
            keep(b_dir/"ob-retakes"/f"{ident}-{phase}", ("scene.json", "render.json"))
        keep(train, ("rig.json", "pixels.rgb", "scene.json", "render.json"))
        keep(hold, ("pixels.rgb", "scene.json", "render.json"))
        key = ident.rsplit("-",1)[0]
        keep(b_dir/"directions"/key, ("rig.json", "scene.json", "render.json"))
    for key in ("blind/replay.json", "blind/od-l0.json", "blind/manifest.json", "blind/candidate-starts.jsonl",
                "evaluator/manifest.json", "design-od.json", "native-provenance.json", "candidate-distance-audit.json",
                "calibration/design-calibration.json", "calibration/blind/ob-l0.json", "calibration/targets-train.json",
                "calibration/directions.json", "evaluator/od-retakes.json", "calibration/targets-held.json", "calibration/ob-retakes.json"):
        keep(work, (key,))
    timing = []
    process_receipts = (p for folder in (work/"blind", work/"evaluator", b_dir, b_dir/"blind")
                        for p in folder.glob("process-*.json"))
    for p in sorted(process_receipts):
        keep(p.parent, (p.name,))
        t = read(p)
        timing.append(dict(stage="E32-O-followup-process", kind=t["batch"], seconds=t["seconds"], task_count=t["tasks"]))
    evidence_archive = dest/"od-native-evidence.zip"
    export.write_zip(evidence_archive, {k:p.read_bytes() for k,p in evidence.items()})

    trials = replay+calib
    def old(name):
        return source(OLD_PUBLICATION, f"docs/blackbox-e32-o/{name}")
    write_table(dest/"trials.csv", table(old("trials.csv"))+trials)
    write_table(dest/"candidate-replay.csv", replay)
    write_table(dest/"candidate-distance-audit.csv", dist["rows"])
    write_table(dest/"calibration-c-matched.csv", calib)
    write_table(dest/"checkpoints.csv", table(old("checkpoints.csv"))+checks)
    write_table(dest/"input-repeat.csv", table(old("input-repeat.csv"))+gt_repeats)
    timing += [{k:v for k,v in r.items() if k in ("arm", "stage", "optimization_s", "seconds", "images", "lm_images",
               "setup_images", "initialization_images", "retake_s", "retake_images", "hard_images", "off_images",
               "render_s", "readback_s", "cpu_gram_s", "gpu_column_s")} for r in trials]
    write_table(dest/"timing.csv", table(old("timing.csv"))+timing)
    bands = []
    for scene, tier in sorted({(r["family"],r["requested_cm"]) for r in calib}):
        group = [r for r in calib if (r["family"],r["requested_cm"]) == (scene,tier)]
        passes = sum(r["status"] == "pass" for r in group)
        lo, hi = wilson(passes,len(group))
        bands.append(dict(stage=group[0]["stage"], family=scene, initial_xyz_band_cm=tier,
                          cell_pass=passes, cell_n=len(group), cell_blocked=0, wilson95_low=lo, wilson95_high=hi,
                          fused_visual=False, mean_final_f=float(np.mean([r["final_f"] for r in group])),
                          median_first_incumbent_s=float(np.median([r["first_incumbent_s"] for r in group if r["status"] == "pass"])) if passes else ""))
    write_table(dest/"recovery-envelope.csv", table(old("recovery-envelope.csv"))+bands)
    count = lambda records: {k:sum(r["status"] == k for r in records) for k in ("pass", "fail", "blocked")}
    regular = count([r for r in calib if r["stage"] == "O-B-C-matched"])
    far = count([r for r in calib if r["stage"] == "O-B-far"])
    od_count = count(replay)
    gates = json.loads(old("gates.json"))
    gates["O-D"] = dict(status="pass", expected=4, completed=4, counts=od_count, matching_inputs=4,
                         historical_receipts_reused=False, new_method_status="not_triggered",
                         selection_roles={r["role"]:r["status"] for r in replay})
    gates["O-B-far"] = dict(status="pass" if dist["triggered"] else "not_triggered", triggered=dist["triggered"], counts=far,
                            ranked_positions_above_cm=dist["above_cm"], ranked_candidates=dist["n"])
    gates["O-B-C-matched"] = dict(status="pass", expected=12, counts=regular, prior_camera_comparison=camera_audit)
    gates["new_recovery_counts"].update({"O-D":od_count,"O-B-C-matched":regular,"O-B-far":far})
    dump(dest/"gates.json",gates)
    (dest/"README.md").write_text(summary(old("README.md").decode(), replay, bands, gates, dist, gt_repeats, trials),
                                  encoding="utf8", newline="\n")
    manifest = json.loads(old("manifest.json"))
    manifest["followup"] = dict(code_commit=git("rev-parse","HEAD").decode().strip(), handoff_commit=HANDOFF,
        predecessor=OLD_PUBLICATION, candidate_source_commit=C_SOURCE, backend=design["backend"],
        design=design, b_camera_audit=camera_audit, old_protocol_preserved=True,
        archive=dict(file=evidence_archive.name, sha256=sha(evidence_archive), members={k:sha(p) for k,p in evidence.items()}),
        files={k:published_sha(dest/k) for k in ["README.md","trials.csv","candidate-replay.csv","candidate-distance-audit.csv",
                 "calibration-c-matched.csv","checkpoints.csv","input-repeat.csv","timing.csv","recovery-envelope.csv",
                 "gates.json",*fig_paths]})
    dump(dest/"manifest.json", manifest)
    verify(dest)


def summary(original, replay, bands, gates, dist, repeats, trials):
    status = lambda r: "通过" if r["status"] == "pass" else "未达标"
    original = original.replace("| O-D | C 线真实 Candidate 输入副本 | `blocked` |", "| O-D | C 线真实 Candidate 原生回放 | `pass`（4 例完成） |")
    original = original.replace("Point 为 Room / Complex 各一套独立", "首批（E31 配置）Point 为 Room / Complex 各一套独立")
    original = original.replace("单视角 Point 通过 10/12", "首批单视角 Point 通过 10/12")
    regular, far, od = (gates[k]["counts"] for k in ("O-B-C-matched", "O-B-far", "O-D"))
    lines = ["## O-B · C 配置对齐与远距标定", "",
        "首批 O-B 的 Room `v0` 与 C 的主机位矩阵不同；Complex `v0` 一致。补测使用 C 实际相机、白色 Point、严格碰撞域和冻结 C 后端。"
        "Room 3 灯、Complex 2 灯各用一套新独立 GT，强度从 C 的标称值 2.0 开始，XYZ 与 logI 从第一步同时开放。该批与首批 O-B 不合并。",
        f"C 的 16 套排序初值中，{dist['above_cm']['20']}/16 整套一对一瓶颈超过 20 cm，{dist['above_cm']['60']}/16 超过 60 cm。"
        "远距门槛触发。每个场景各取一个固定方向种子补 30/60 cm；各方向先在各自最大档通过合法性筛选，再冻结所有较小档的同向初值。该分布不参与选解。", "",
        "| 场景 | 位移 | 物理通过 | 95% Wilson CI |", "|---|---:|---:|---:|"]
    for b in bands:
        lines.append(f"| {b['family']} | {b['initial_xyz_band_cm']} cm | {b['cell_pass']}/{b['cell_n']} | "
                     f"{100*b['wilson95_low']:.0f}%–{100*b['wilson95_high']:.0f}% |")
    lines.extend(["",f"5–20 cm：{regular['pass']}/12；30/60 cm：{far['pass']}/4。这些档位不覆盖真实候选的最小瓶颈距离，也不能据此建立可靠恢复区。", "",
        "## O-D · 真实 Candidate 回放", "",
        f"从 `main` 的 `e83bb67` 交接核验 25 套原生输入，按停止标签、训练 F 和 C1/C2 配对提议分歧冻结四例。"
        f"每例重新运行同一冻结 L0，单例 300 秒 LM-only；四例初值、目标、首个 LM 原生姿态、相机和 Signed Log P90 均与交接一致。"
        f"不复用 C 全流程成本；没有新方法通过前置门槛，本批无新后端对照。物理恢复 {od['pass']}/4。", "",
        "| 预注册角色 | 真实初值 | 物理 | 训练 √F 初→末 | 留出 Log NRMSE 初→末 | 末态最大位置 / 强度误差 | 首个达标 incumbent / LM 耗时 | LM / 总图数 | 停止 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|"])
    labels={"success_control":"成功控制","failure_high_residual":"高残差停滞","failure_low_residual":"低残差停滞","displaced_candidate":"配对提议分歧最大"}
    for r in replay:
        first = f"{r['first_incumbent_s']:.2f}" if r["first_incumbent_s"] != "" else "—"
        lines.append(f"| {labels[r['role']]} | [{r['arm']}](figures/OD-{r['arm']}.png) | {status(r)} | "
                     f"{math.sqrt(r['initial_f']):.4g} → {math.sqrt(r['final_f']):.4g} | {r['initial_held_log']:.4g} → {r['final_held_log']:.4g} | "
                     f"{r['final_max_cm']:.2f} cm / {r['final_max_relative_i']:.2%} | {first} / {r['optimization_s']:.2f} s | "
                     f"{r['lm_images']} / {r['images']} | `{r['stop']}` |")
    low = next(r for r in replay if r["role"]=="failure_low_residual")
    if low["status"] == "pass":
        lines += ["", "低残差样本虽以 `no_decreasing_step` 结束，却通过物理门槛；这个预注册样本没有复现低残差、高参数误差的组合。"
                            "固定名册不按 GT 替换，四例恢复率也不是 16 套候选的总体通过率。"]
    lines += ["", "同一 GT 跨机器复拍与交接目标的最大训练 Signed Log NRMSE 为 "
                      f"{max(r['train_log'] for r in repeats):.3g}，最大独立留出为 {max(r['held_log'] for r in repeats):.3g}。"
                      "物理恢复只按离线一对一联合门槛（5 cm、5%）判定；返回值只按合法原生训练 F 最低选取。", "",
              "[候选回放](candidate-replay.csv) · [候选距离](candidate-distance-audit.csv) · [C 对齐标定](calibration-c-matched.csv) · "
              "[回执与必要训练/留出目标](od-native-evidence.zip)", "", ""]
    prefix = original[:original.index("## O-D · 真实 Candidate 回放")]
    tail = original[original.index("## 成本与证据"):].replace("原生恢复批次（含匹配重拍）", "首批原生恢复（含匹配重拍）")
    new_cost = (f"交接补批新增 {len(trials)} 个原生优化试次，合计 {sum(r['optimization_s'] for r in trials):.1f} 秒 LM 和 "
                f"{sum(r['images'] for r in trials):,} 张在线相机图；初始化、留出重拍和 Unity 进程启动另列。\n\n")
    tail = tail.replace("首批原生恢复", new_cost+"首批原生恢复", 1)
    return prefix+"\n".join(lines)+tail


def published_sha(path):
    if path.suffix in {".md", ".csv", ".json"}:
        return sha_blob(path.read_bytes().replace(b"\r\n", b"\n"))
    return sha(path)


def verify(dest):
    manifest = read(dest/"manifest.json")["followup"]
    archive = manifest["archive"]
    for name, expected in manifest["files"].items():
        if published_sha(dest/name) != expected:
            raise ValueError(f"Follow-up report hash differs: {name}")
    if sha(dest/archive["file"]) != archive["sha256"]:
        raise ValueError("Follow-up evidence archive hash differs")
    with zipfile.ZipFile(dest/archive["file"]) as z:
        if set(z.namelist()) != set(archive["members"]) or len(z.namelist()) != len(archive["members"]):
            raise ValueError("Incomplete O-D evidence archive")
        for name, expected in archive["members"].items():
            if sha_blob(z.read(name)) != expected:
                raise ValueError(f"Follow-up evidence member hash differs: {name}")
    from PIL import Image
    for name in manifest["files"]:
        if name.endswith(".png"):
            with Image.open(dest/name) as img:
                img.verify()
    print(f"Verified {len(archive['members'])} E32-O follow-up evidence records and {len(manifest['files'])} output files",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run", "evaluate", "report", "verify"))
    parser.add_argument("--work", type=Path, default=DEFAULT)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--unity", type=Path, default=Path("E:/UnityEngine/2022.3.62f3c1/Editor/Unity.exe"))
    parser.add_argument("--package-cache", type=Path, default=ROOT/"tmp/e32-o/project/Library/PackageCache")
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.project = (args.project or args.work/"project").resolve()
    if not args.work.is_relative_to(ROOT/"tmp/e32-o") or args.work == args.project or not args.project.is_relative_to(args.work):
        raise ValueError("Use an isolated replay work directory under tmp/e32-o")
    if args.phase == "verify":
        verify(args.dest)
    elif args.phase == "report":
        report(args)
    elif args.phase == "evaluate":
        if (args.project/"Temp/UnityLockfile").exists():
            raise ValueError("The isolated replay project is already open in Unity")
        export, study = load_adapter(args.work)
        blind, offline, design, starts = replay_inputs(args.work, export)
        evaluate_od(args, export, study, blind, offline, design, starts)
        distribution = offline_distribution(args.work, starts, offline)
        calibration(args, export, study, blind, distribution)
    else:
        _, study = prepare(args)
        if args.phase == "run":
            tasks = read(args.work/"blind/replay.json")["tasks"]
            launch(args, study, args.work/"blind", "od-l0", "run", tasks)


if __name__ == "__main__":
    main()
