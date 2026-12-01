"""Run E32-C with separate native evaluator and blind job directories."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import zipfile

import numpy as np

from blackbox_e32c_metrics import bottleneck, cardinality, distance, errors, rig_hash, xyz

ROOT = Path(__file__).resolve().parent.parent
BASE = "96457d7a56842b6a8d0c1bdfe38dc11fab444c65"
SCENE_HASHES = {
    "room": "5d5e11a6f37bba47cefe7e907c488856db74fc63ea5c6a54668a52d93f46b084",
    "complex": "f0857934e241d49d5597cd5bdb1b38b96de2fbfdb13928af764a480f7a7e8501",
}
SCENES = {"room": "UrpNativeRoom", "complex": "UrpNativeComplexRoom"}
SEEDS = (1109, 2903)
CASES = {
    "room-near2": ("room", 2, "near", 81072),
    "complex-free2": ("complex", 2, "free", 649301),
    "room-free3": ("room", 3, "free", 521875),
    "complex-near3": ("complex", 3, "near", 719463),
}
EXTENDED = {
    "room-seven": ("room", 7, "extended", 460271),
    "complex-seven": ("complex", 7, "extended", 884571),
}
METHODS = ("C0", "C1", "C2")
MULTI_SOURCE = "room-free3"
MULTI = "room-free3-multi"
LM_ONLY_SOURCE = "room-free3"
TRAIN = (0,)
HELD = (3, 4)
MULTI_TRAIN = (0, 1, 2)
MULTI_HELD = (4,)
E31_FILES = (
    "Editor/E23Study.cs", "Editor/E23AtlasStudy.cs", "Editor/E24Jacobian.cs", "Editor/E25Gpu.cs",
    "Editor/E25Observations.cs", "Editor/E26Study.cs", "Editor/E27Search.cs", "Editor/E28Spot.cs",
    "Editor/E31Budget.cs", "Editor/NativeRecoveryExperiment.cs", "Runtime/NativeRenderBackend.cs",
    "Runtime/ImageJacobianLm.cs", "Runtime/ImageJacobianLmLayout.cs", "Runtime/ImageJacobianLmTrustRegion.cs",
    "Runtime/ImageJacobianLmTrustBoundary.cs", "Runtime/ImageJacobianLmTrustSecant.cs", "Runtime/E31TrustDamping.cs",
    "Shaders/E25AnchoredFd.compute",
)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def sha_file(path):
    return sha(path.read_bytes())


def payload(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def dump(path, value):
    data = payload(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen file changed: {path}")
        return
    tmp = path.with_suffix(".pending")
    tmp.write_bytes(data)
    tmp.replace(path)


def load(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def restore(project):
    published = ROOT / "docs/blackbox-e32-c"
    native = published / "frozen-inputs.zip"
    selected = {}

    def verified(path, receipt, members):
        if sha_file(path) != receipt["sha256"]:
            raise ValueError(f"Scene asset archive changed: {path}")
        with zipfile.ZipFile(path) as archive:
            for relative, member, expected in members:
                data = archive.read(member)
                if sha(data) != expected:
                    raise ValueError(f"Asset snapshot differs from its index: {relative}")
                selected[relative] = (expected, data)

    if native.is_file():
        receipt = load(published / "manifest.json")["archives"][native.name]
        verified(native, receipt, ((name.removeprefix("unity-project/"), name, meta["sha256"])
                                  for name, meta in receipt["members"].items() if name.startswith("unity-project/")))
    else:
        evidence = ROOT / "docs/blackbox-e30"
        index = load(evidence / "evidence-index.json")
        version = load(evidence / "source-r5.json")["source"]
        allowed = ("Assets/Scenes/UrpNativeRoom", "Assets/Scenes/UrpNativeComplexRoom", "Assets/Settings",
                   "Assets/UniversalRenderPipelineGlobalSettings.asset", "Assets/Scenes.meta")
        for name, receipt in index["assets"].items():
            members = ((r, member, digest) for member in receipt["members"] for _, digest, r in [member.split("/", 2)]
                       if r.startswith(allowed) and version.get(r) == digest)
            verified(evidence / name, receipt, members)
    for scene, name in SCENES.items():
        if selected[f"Assets/Scenes/{name}.unity"][0] != SCENE_HASHES[scene]:
            raise ValueError(f"Archived scene differs from the frozen {scene} identity")
    destinations = {}
    for relative, (expected, data) in selected.items():
        path = (project / relative).resolve()
        if project not in path.parents:
            raise ValueError(f"Unsafe asset path {relative}")
        if not path.exists():
            destinations[path] = data
        elif sha_file(path) != expected:
            raise ValueError(f"Project asset conflicts with frozen copy: {path}. Use an isolated project directory.")
    for path, data in destinations.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(f"Verified/restored {len(selected)} archived project files", flush=True)


def provenance(project):
    folder = Path("Assets/LightingMvp")
    frozen = {}
    for name in E31_FILES:
        checkout = project / folder / name
        repo_file = "Light/" + (folder / name).as_posix()
        base = git("show", f"{BASE}:{repo_file}").replace(b"\r\n", b"\n")
        actual = checkout.read_bytes().replace(b"\r\n", b"\n")
        if actual != base:
            raise ValueError(f"Frozen E31 source changed: {repo_file}")
        frozen[repo_file] = sha(base)
    adapter = {path.name: sha_file(path) for path in sorted((project / folder / "Editor").glob("E32Candidate*.cs"))}
    if len(adapter) != 4:
        raise ValueError(f"Expected the four E32-C adapter files: {adapter}")
    assets = {}
    for kind, name in SCENES.items():
        path = f"Assets/Scenes/{name}.unity"
        assets[path] = sha_file(project / path)
        if assets[path] != SCENE_HASHES[kind]:
            raise ValueError(f"Frozen scene changed: {path}")
    for path in ("Assets/Settings/URP-HighFidelity.asset", "Assets/Settings/URP-HighFidelity-Renderer.asset",
                 "ProjectSettings/GraphicsSettings.asset", "ProjectSettings/QualitySettings.asset",
                 "ProjectSettings/ProjectSettings.asset", "Packages/packages-lock.json"):
        assets[path] = sha_file(project / path)
    for name in SCENES.values():
        for asset in sorted((project / "Assets/Scenes" / name).rglob("*")):
            if asset.is_file():
                assets[asset.relative_to(project).as_posix()] = sha_file(asset)
    return dict(e31_commit=BASE, e31_sources=frozen, adapter=adapter, assets=assets,
                e31_backend_hash=sha(payload(frozen)), backend_hash=sha(payload([frozen, adapter["E32CandidateLm.cs"]])),
                driver=sha_file(Path(__file__)), metrics=sha_file(Path(__file__).with_name("blackbox_e32c_metrics.py")))


def task(ident, case, scene, k, views, **extra):
    return dict(id=ident, case_id=case, scene=scene, scene_hash=SCENE_HASHES[scene], k=k, views=list(views), **extra)


def call(args, directory, name, role, tasks):
    job = directory / f"{name}.json"
    dump(job, {"role": role, "tasks": tasks})
    out = directory / name
    if all((out / t["id"] / "complete").is_file() for t in tasks):
        return out
    attempt = 1
    while (directory / f"unity-{name}-{attempt}.log").is_file():
        attempt += 1
    log = directory / f"unity-{name}-{attempt}.log"
    command = [str(args.unity), "-batchmode", "-force-d3d11", "-job-worker-count", "4", "-projectPath", str(args.project),
               "-executeMethod", "LightingMvp.Editor.NativeRecoveryExperiment.BatchE32Candidate",
               "-e32Job", str(job), "-logFile", str(log)]
    print(f"{name}: {len(tasks)} native {role} tasks  {log}", flush=True)
    subprocess.run(command, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for item in tasks:
        if not (out / item["id"] / "complete").is_file():
            raise ValueError(f"Missing native receipt for {item['id']} in {out}")
    return out


def stage_target(source, role_dir, case):
    info = load(source / "render.json")
    path = source / "pixels.rgb"
    if sha_file(path) != info["target_hash"]:
        raise ValueError(f"Capture hash mismatch in {source}")
    target = role_dir / "targets" / f"{case}.rgb"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(path, target)
    if sha_file(target) != info["target_hash"]:
        raise ValueError(f"Staged target does not match native receipt: {target}")
    return info["target_hash"]


def lamp(position, intensity):
    return {"p": dict(zip("xyz", position)), "intensity": intensity}


def development(args):
    out = args.work / "dev"
    case = "dev-room2"
    pilot = out / "blind/main"
    if (out / "target/dev-room2/complete").is_file() and all((pilot / f"dev-{m}" / "complete").is_file() for m in METHODS):
        return pilot
    capture = task(case, case, "room", 2, TRAIN, rig=[lamp([-1.45, 2.45, 1.8], 2.1), lamp([2.15, 1.75, -1.4], 3.4)])
    render = call(args, out, "capture-dev", "capture", [capture])
    blind = out / "blind"
    digest = stage_target(render / case, blind, case)
    return call(args, blind, "validate-dev", "run", [
        task(f"dev-{method}", case, "room", 2, TRAIN, seed=SEEDS[0], method=method, target_hash=digest)
        for method in METHODS
    ])


def freeze(args):
    path = args.work / "freeze.json"
    source = provenance(args.project)
    if path.is_file():
        frozen = load(path)
        expected = dict(frozen["provenance"])
        for name in ("workflow-amendment.json", "release-amendment.json"):
            amendment = args.work / name
            if amendment.is_file():
                receipt = load(amendment)
                if receipt["previous_driver"] != expected["driver"]:
                    raise ValueError("Workflow amendment does not match the preceding source receipt")
                expected["driver"] = receipt["actual_driver"]
        if expected != source:
            raise ValueError("Source or native inputs changed after freeze")
        return frozen
    dev = development(args)
    results = {method: load(dev / f"dev-{method}" / "result.json") for method in METHODS}
    if any(r["gpu_columns"] < 1 or r["total_cameras"] != r["setup_cameras"] + r["candidate_cameras"] + r["lm_cameras"] for r in results.values()):
        raise ValueError("Development native model or cost accounting failed")
    point = {method: {key: r[key] for key in ("target_hash", "initial_F", "final_F", "gpu_columns", "total_cameras", "stop")}
             for method, r in results.items()}
    frozen = dict(experiment="E32-C", preregistration_version=1, provenance=source,
                  requirements_sha256=sha_file(args.requirements), development=point,
                  methods=METHODS, seeds=SEEDS, core_trials=24, pool_sizes=[32, 64, 128],
                  main_pool_size=64, room_domain=[[-3.6, .30, -3.6], [3.6, 2.85, 3.6]],
                  complex_domain=[[-4.2, .35, -3.35], [4.2, 2.80, 3.35]],
                  collider_radius_m=.06, candidate_separation_m=.05, g_free_separation_m=.42, min_group_area_m2=.5,
                  plane_offset_m=[.1, .3, .5], plane_normal_quantum=.01, plane_distance_quantum_m=.035,
                  plane_proposal_limit=128, pool_slot_proposal_limit=4096, nominal_intensity=2.0, point_range_m=9.0,
                  color_linear_rgb=[1, 1, 1], intensity_bounds=[.055, 9], raw_weight="single fixed whole-view T energy normalizer",
                  objective="E31 Signed Log positive pooled P90, per-camera unit-energy residual, native Hard",
                  column_floor=1e-6, shortlist_width=4, rank_gate={"median_spearman_min": .90, "top1_min": .75},
                  recovery_gate={"position_cm": 5, "intensity_rel": .05, "mired_when_active": 10,
                                 "color_uv_when_active": .05, "spot_angle_deg_when_active": 3},
                  view_indices={"primary_train": TRAIN, "primary_held": HELD, "multi_train": MULTI_TRAIN, "multi_held": MULTI_HELD},
                  first_capture_and_cross_replay_loss_tolerance=1e-12,
                  oracle={"seed": SEEDS[0], "pool": "U64", "replace_tail_count": "K", "injection_radius_m": [.04, .08]},
                  lm_only={"source": LM_ONLY_SOURCE, "seed": SEEDS[0], "methods": METHODS, "budget_s": 300},
                  multiview={"source": MULTI_SOURCE, "seed": SEEDS[0], "method": "C1"},
                  wall_budget_s=300, camera_safety_limit=1_000_000, image_marks=[4725, 9450, 14175], wall_marks=[60, 120, 180, 240, 300],
                  expansion_gate={"paired_training_wins": 6, "recovered": 4, "distinct_recovered_targets": 2,
                                  "pool_full_at_60cm": 4, "require_both_scenes": True},
                  execution="One D3D11 native process at a time; one frozen L0 call per core arm")
    dump(path, frozen)
    print(f"Frozen E32-C algorithm {sha_file(path)}", flush=True)
    return load(path)


def gt_options(scene, mode, seed, k):
    """Evaluator-only recipes. The solver jobs receive no layouts."""
    centers = {
        ("room", "near"): [(-1.65, 2.74, -1.45), (2.2, 1.38, -.95)],
        ("room", "free"): [(-2.45, 1.52, 2.28), (2.45, 1.34, -2.50), (1.55, 1.89, 2.49)],
        ("complex", "free"): [(-2.96, 1.26, -1.78), (2.55, 1.59, 1.73)],
        ("complex", "near"): [(2.08, 2.72, -1.13), (-2.48, 1.60, 2.19), (1.38, 1.39, -.45)],
        ("room", "extended"): [(-2.45, 1.52, 2.28), (2.45, 1.34, -2.50), (1.55, 1.89, 2.49),
                               (-2.05, 2.72, -1.22), (-2.2, 1.70, .8), (.3, 1.42, -2.4), (1.4, 2.64, .65)],
        ("complex", "extended"): [(-2.96, 1.26, -1.78), (2.55, 1.59, 1.73), (2.08, 2.72, -1.13),
                                  (-2.48, 1.60, 2.19), (1.38, 1.39, -.45), (-2.41, 2.72, -.9), (1.25, 1.09, 2.75)],
    }[(scene, mode)]
    rng = random.Random(seed)
    options = []
    for _ in range(128):
        rig = []
        for i, (x, y, z) in enumerate(centers):
            dy = .045 if mode == "near" and i == 0 else .23
            p = [x + rng.uniform(-.33, .33), y + rng.uniform(-dy, dy), z + rng.uniform(-.30, .30)]
            rig.append(lamp(p, math.exp(rng.uniform(math.log(1.2), math.log(5.0)))))
        if len(rig) != k:
            raise ValueError("Evaluator recipe cardinality differs")
        options.append({"lamps": rig})
    return options


def cross_replay(original, replay):
    first, second = (load(folder / "render.json") for folder in (original, replay))
    a, b = (np.fromfile(folder / "pixels.rgb", dtype="<f4").reshape(-1, 448*256*3)
            for folder in (original, replay))
    if a.shape != b.shape:
        raise ValueError("Native replay dimensions differ")
    def loss(t, r):
        return ((t.astype(float)-r)**2).sum(axis=1) / ((t.astype(float)**2).sum(axis=1) + 1e-12)
    def log(rgb):
        return np.copysign(np.log1p(np.abs(rgb.astype(float))/first["scale"]), rgb).astype(np.float32)
    raw, signed = loss(a, b).tolist(), loss(log(a), log(b)).tolist()
    if max(raw + signed) > 1e-12:
        raise ValueError(f"Independent process native replay exceeded E31 tolerance: {original.name}")
    return dict(first_hash=first["target_hash"], replay_hash=second["target_hash"],
                cross_raw_loss=raw, cross_signed_log_loss=signed)


def capture_targets(args, cases, tag, multi=False):
    private = args.work / "evaluator"
    native_train = call(args, private, f"{tag}-train", "capture", [
        task(case, case, scene, k, TRAIN, method=kind, seed=seed, rig_options=gt_options(scene, kind, seed, k))
        for case, (scene, k, kind, seed) in cases.items()
    ])
    truth = {case: load(native_train / case / "rig.json")["lamps"] for case in cases}
    observations = {case: (scene, k, TRAIN) for case, (scene, k, _, _) in cases.items()}
    multi_source = None
    if multi:
        scene, k, _ = observations[MULTI_SOURCE]
        truth[MULTI] = truth[MULTI_SOURCE]
        observations[MULTI] = (scene, k, MULTI_TRAIN)
        multi_source = call(args, private, f"{tag}-multi", "capture",
                            [task(MULTI, MULTI, scene, k, MULTI_TRAIN, rig=truth[MULTI])])
    replay = call(args, private, f"{tag}-replay", "capture",
                  [task(case, case, scene, k, train, rig=truth[case]) for case, (scene, k, train) in observations.items()])
    held = call(args, private, f"{tag}-held", "capture",
                [task(case, case, scene, k, MULTI_HELD if case == MULTI else HELD, rig=truth[case])
                 for case, (scene, k, train) in observations.items()])
    checks = {}
    for case, (scene, k, views) in observations.items():
        original = (multi_source if case == MULTI else native_train) / case
        checks[case] = cross_replay(original, replay / case)
    dump(private / f"{tag}-roundtrip.json", checks)
    result = dict(observations={case: (scene, k, list(views)) for case, (scene, k, views) in observations.items()},
                  truth=truth, first=native_train.name, replay=replay.name, held=held.name)
    if multi_source:
        result["multi_source"] = multi_source.name
    dump(private / f"{tag}-targets.json", result)
    return result


def arm(case, target_hash, seed, method, observations, label=None, **extra):
    scene, k, views = observations[case]
    ident = label or f"{case}-{seed}-{method}"
    return task(ident, case, scene, k, views, seed=seed, method=method, target_hash=target_hash, **extra)


def ranked_audit(path):
    rows = table(path)
    groups = {}
    for row in rows:
        if row["combination"].startswith("rank-"):
            groups.setdefault((row["shadow"], row["view"]), []).append(row)
    result = []
    for (mode, view), subset in groups.items():
        real = sorted(subset, key=lambda r: (float(r["native_hard_target_F"]), r["combination"]))
        proxy = sorted(subset, key=lambda r: (float(r["proxy_hard_target_F"]), r["combination"]))
        names = [r["combination"] for r in proxy]
        permutation = [names.index(r["combination"]) for r in real]
        rho = 1 - 6 * sum((i-j)**2 for i,j in enumerate(permutation)) / (len(real)*(len(real)**2-1))
        result.append(dict(shadow=mode, view=view, spearman=rho, top1=int(permutation[0] == 0),
                           top3_overlap=sum(j < 3 for j in permutation[:3]), native_best=real[0]["combination"], proxy_best=names[0]))
    return result


def need_forward(audits, scene):
    groups = [g for audit in audits if audit["scene"] == scene for g in audit["rank"] if g["view"] == "all"]
    for mode in ("Hard", "Off"):
        rows = [g for g in groups if g["shadow"] == mode]
        if np.median([r["spearman"] for r in rows]) < .90 or np.mean([r["top1"] for r in rows]) < .75:
            return True
    return False


def point_rows(pool):
    return [[float(row[axis]) for axis in "xyz"] for row in pool]


def oracle_tasks(targets, hashes, pool_root, private):
    output = []
    for case, (scene, k, kind, _) in CASES.items():
        truth = targets["truth"][case]
        points = point_rows(table(pool_root / f"{scene}-{SEEDS[0]}" / "U.csv")[:64])
        _, matching = bottleneck(distance(truth, points))
        output.append(arm(case, hashes[case], SEEDS[0], "oracle-bottleneck", targets["observations"],
                          rig=[lamp(points[index], 2.) for index in matching]))
        candidates = table(private / targets["first"] / case / "oracle-options.csv")
        kept = points[:-k]
        injected = []
        for i in range(k):
            for candidate in candidates:
                point = [float(candidate[axis]) for axis in "xyz"]
                if int(candidate["lamp"]) == i and np.all(np.linalg.norm(np.asarray(kept + injected) - point, axis=1) >= .050001):
                    injected.append(point)
                    break
            else:
                raise ValueError(f"Frozen legal oracle points exhausted for {case}/{i}")
        output.append(arm(case, hashes[case], SEEDS[0], "oracle-injection", targets["observations"],
                          pool_override=[dict(zip("xyz", point)) for point in injected]))
    return output


def expansion_check(core, targets, pools):
    gates = {}
    for method, family in (("C1", "U"), ("C2", "G")):
        wins, passes, full = 0, set(), 0
        recovered = 0
        for case, (scene, k, _, _) in CASES.items():
            truth = targets["truth"][case]
            for seed in SEEDS:
                data = load(core / f"{case}-{seed}-{method}" / "result.json")
                baseline = load(core / f"{case}-{seed}-C0" / "result.json")
                wins += data["initial_F"] < baseline["initial_F"]
                if errors(truth, data["final"])["passed"]:
                    passes.add(case)
                    recovered += 1
                dist = distance(truth, point_rows(table(pools / f"{scene}-{seed}" / (family + ".csv"))[:64]))
                full += min(cardinality(dist <= 60)) >= 0
        gates[method] = dict(paired_training_wins=int(wins), recovered=recovered, distinct_recovered_targets=len(passes),
                             pool_full_at_60cm=int(full), both_scenes=len({CASES[c][0] for c in passes}) == 2)
    triggered = any(row["paired_training_wins"] >= 6 and row["recovered"] >= 4 and row["distinct_recovered_targets"] >= 2 and
                    row["pool_full_at_60cm"] >= 4 and row["both_scenes"] for row in gates.values())
    return dict(triggered=triggered, metrics=gates)


def formal(args):
    freeze(args)
    base = args.work
    private, blind, diagnosis = (base / name for name in ("evaluator", "blind", "diagnostic"))
    targets = capture_targets(args, CASES, "core", multi=True)
    independent = private / targets["first"]
    multi_source = private / targets["multi_source"]
    hashes = {case: stage_target((multi_source if case == MULTI else independent) / case, blind, case) for case in targets["observations"]}
    pools = call(args, blind, "pools", "pool", [
        task(f"{scene}-{seed}", f"{scene}-{seed}", scene, 3, TRAIN, seed=seed) for scene in SCENES for seed in SEEDS
    ])
    audit_tasks = [task(f"{scene}-pack{i+1}", f"{scene}-pack{i+1}", scene, k, (0, 1), seed=seed)
                   for scene, seeds in (("room", (10141, 20267, 31231)), ("complex", (41389, 51413, 61559)))
                   for i, (k, seed) in enumerate(zip((2, 3, 3), seeds))]
    audit_output = call(args, private, "olat", "audit", audit_tasks)
    audit = [dict(id=t["id"], scene=t["scene"], seed=t["seed"], rank=ranked_audit(audit_output / t["id"] / "olat.csv")) for t in audit_tasks]
    dump(private / "audit-ranks.json", audit)
    call(args, blind, "spot", "spot", [task("spot-room", "spot-room", "room", 1, TRAIN, seed=79271)])
    planned = []
    for i, case in enumerate(CASES):
        for j, seed in enumerate(SEEDS):
            order = (i+j) % 3
            planned.extend(arm(case, hashes[case], seed, method, targets["observations"]) for method in METHODS[order:] + METHODS[:order])
    main = call(args, blind, "main", "run", planned)
    gate = expansion_check(main, targets, pools)
    dump(base / "expansion-gate.json", gate)
    extra = [arm(MULTI, hashes[MULTI], SEEDS[0], "C1", targets["observations"])]
    extra.extend(arm(case, hashes[case], SEEDS[0], "C1-native", targets["observations"])
                 for case in ("room-near2", "complex-free2") if need_forward(audit, CASES[case][0]))
    comparable = call(args, blind, "comparisons", "run", extra)
    for case in CASES:
        stage_target(independent / case, diagnosis, case)
    oracle = call(args, diagnosis, "oracle", "run", oracle_tasks(targets, hashes, pools, private))
    lm_only = []
    for method in METHODS:
        earlier = load(main / f"{LM_ONLY_SOURCE}-{SEEDS[0]}-{method}" / "result.json")
        lm_only.append(arm(LM_ONLY_SOURCE, hashes[LM_ONLY_SOURCE], SEEDS[0], "lm-only", targets["observations"],
                           label=f"{LM_ONLY_SOURCE}-{SEEDS[0]}-{method}-lm-only", rig=earlier["initial"]))
    lm_path = call(args, diagnosis, "lm-only", "run", lm_only)
    folders = [main, comparable, oracle, lm_path]
    if gate["triggered"]:
        more = capture_targets(args, EXTENDED, "expansion")
        extended_hashes = {case: stage_target(private / more["first"] / case, blind, case) for case in EXTENDED}
        folders.append(call(args, blind, "expansion", "run", [
            arm(case, extended_hashes[case], seed, method, more["observations"])
            for case in EXTENDED for seed in SEEDS for method in ("C1", "C2")
        ]))
        targets["observations"].update(more["observations"])

    retakes = []
    for folder in folders:
        for path in sorted(folder.glob("*/result.json")):
            r = load(path)
            case = r["case_id"]
            scene, k, train = targets["observations"][case]
            views = train + list(MULTI_HELD if case == MULTI else HELD)
            for label in ("initial", "final"):
                retakes.append(task(f"{r['id']}-{label}", case, scene, k, views, method=label, rig=r[label]))
    call(args, private, "retakes", "capture", retakes)
    print(f"All native jobs complete. Offline retakes: {len(retakes)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("restore", "dev", "freeze", "formal"))
    p.add_argument("--unity", type=Path)
    p.add_argument("--project", type=Path, default=ROOT / "Light")
    p.add_argument("--work", type=Path, default=ROOT / "results/e32c-work")
    p.add_argument("--requirements", type=Path)
    args = p.parse_args()
    args.project, args.work = args.project.resolve(), args.work.resolve()
    if args.phase != "restore" and (not args.unity or not args.unity.is_file()):
        p.error("Native run requires --unity pointing to Unity.exe")
    if args.phase in ("freeze", "formal") and not (args.work / "freeze.json").exists() and not args.requirements:
        p.error("Initial freeze requires --requirements")
    {"restore": lambda a: restore(a.project), "dev": development, "freeze": freeze, "formal": formal}[args.phase](args)


if __name__ == "__main__":
    main()
