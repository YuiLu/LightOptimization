"""Run E33-C in the existing Unity project with separate blind and evaluator jobs."""

import argparse
import itertools
import json
import shutil
import struct
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_metrics import errors, rig_hash, xyz

ROOT = e32.ROOT
REPORT = ROOT / "docs/blackbox-e33-c"
WORK = ROOT / "results/e33c"
HISTORY = ROOT / "docs/blackbox-e32-c"
MAIN = "e83bb672a385861caf56c6833b4869b512af0f15"
SOURCE = "9523e19efcbe2e566a18919da8a89ff383710052"
OPTIMIZATION = "bbb4628e7dc39a8d5bc4296ef892b79d903687a7"
RADII = (5, 10, 20, 30, 60, 100, 200)
SIZES = (64, 128, 256, 512, 1024, 2048)
CHECKPOINTS = (64, 128, 192, 256, 512)
GROUPS = list(itertools.product(e32.CASES, e32.SEEDS))
CONTROLS = ("room-near2-1109-C1", "complex-free2-1109-C1")
PREFLIGHT = (("room-near2", 1109), ("complex-near3", 2903))
D_GROUPS = (("room-free3", 1109), ("complex-near3", 2903))
E_SEEDS = (3301, 3319)
INDEPENDENT = {
    "e33-room-free2": ("room", 2, "free", 338921),
    "e33-room-near3": ("room", 3, "near", 339283),
    "e33-complex-near2": ("complex", 2, "near", 339589),
    "e33-complex-free3": ("complex", 3, "free", 339743),
}
SEVEN = {
    "e33-room-seven": ("room", 7, "free", 337701),
    "e33-complex-seven": ("complex", 7, "near", 337707),
}
ALGORITHMS = {
    "U64": ("G0", "S0", 64), "G0": ("G0", "S0", 256), "U512": ("G0", "S0", 512),
    "S1": ("G0", "S1", 256), "S2": ("G0", "S2", 256),
    "B-raw": ("G0", "Braw", 256), "B-path": ("G0", "Bpath", 256),
    **{f"G{i}": (f"G{i}", "S0", 256) for i in range(1, 5)},
}


def frozen_json(path, data):
    if path.exists():
        if e32.load(path) != data:
            raise ValueError(f"Frozen receipt changed: {path}")
    else:
        e32.dump(path, data)


def preregister(args):
    file = args.work / "preregistration.json"
    environment = e32.provenance(args.project)
    data = {
        "experiment": "E33-C v2", "candidate_head": MAIN, "candidate_source": SOURCE,
        "optimization_head": OPTIMIZATION, "e31_l0": e32.BASE,
        "e31_backend_hash": environment["e31_backend_hash"],
        "requirements_sha256": e32.sha_file(args.spec) if args.spec else None,
        "input_archives": {name: e32.sha_file(HISTORY / name) for name in ("frozen-inputs.zip", "native-evidence.zip")},
        "scene_hashes": e32.SCENE_HASHES, "views": [0], "held": [3, 4], "units": "m, Unity Light.intensity",
        "range": 9, "reference": 2, "intensity": [.055, 9], "collider_radius_m": .06,
        "duplicate_radius_m": .05, "wall_seconds": 300, "time_checkpoints": [60, 120, 180, 240, 300],
        "image_checkpoints": [4725, 9450, 14175], "physical_pass": {"cm": 5, "relative_intensity": .05},
        "historical_groups": [list(g) for g in GROUPS], "controls": list(CONTROLS),
        "pool_sizes": list(SIZES), "radii_cm": list(RADII), "query_checkpoints": list(CHECKPOINTS),
        "density_control": "3D Halton bases 2,3,5 with seeded additive offsets, same rejection",
        "volume_estimator": "32768 iid AABB points per scene, seed 330879, independent of GT and de-duplication",
        "S0": "E32 weighted Raw positive correlation / energy fallback + bounded coordinate NNLS",
        "S1": "Top4 S0 correlation, one path ranked by partial native Hard mapped F",
        "S2": "4x4 unordered beam, mapped additive ranking, <=4 full native Hard finalists",
        "G2": "L4 centers with 0.5m spacing, 26 fixed lexicographic directions at 0.5m then 0.25m",
        "G3": "0.25m grid from AABB min; 26 neighbors by distance then lexicographic, two per pop; connect global points to closest legal grid point",
        "G4": "1.6m root cells from AABB min, clipped at max, fixed four splits, Morton order; center then eight internal octants for an unobserved cell",
        "adaptive_budget": {"initial_U": 64, "independent_U": 48, "guided": 144, "rounds": "K; global before guided; global reserve disjoint from guided 5cm neighborhoods"},
        "preflight": [list(g) for g in PREFLIGHT], "factorial": [list(g) for g in D_GROUPS],
        "factorial_scale": "freeze original v0 P90 for candidate and LM; report pooled P90 separately",
        "B_exact_pair_enumeration": "room-near2-1109 U64, 2016 Raw pairs, Top8 native Hard",
        "B_targeted_audits": ["complex-free2-2903", "complex-near3-2903"],
        "B_ablations": {"if_S2_new_pass": [list(g) for g in PREFLIGHT]},
        "independent_cases": {k: list(v) for k, v in INDEPENDENT.items()}, "independent_seeds": list(E_SEEDS),
        "selection_policy": "choose the measured single arm with most development passes above C1; break ties by fewer original passes lost, then fewer queries and simpler search; choose C1 if no gain",
        "independent_gate": "at least two paired new passes across at least two independent GT and zero paired losses; fallback C1 stable if >=6/8 across all four GT",
        "seven_cases": {k: list(v) for k, v in SEVEN.items()},
        "optional_U1024_native": False,
    }
    if file.exists() and args.spec is None:
        data["requirements_sha256"] = e32.load(file)["requirements_sha256"]
    frozen_json(file, data)
    return data


def archive_member(archive, name, dest):
    contents = archive.read(name)
    path = dest / name
    if path.exists():
        if e32.sha_file(path) != e32.sha(contents):
            raise ValueError(f"Reference changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)


def history(args):
    ref = args.work / "reference"
    with ZipFile(HISTORY / "frozen-inputs.zip") as archive:
        for name in archive.namelist():
            if name.startswith("evaluator/core-") and name.endswith(("/pixels.rgb", "/render.json", "/scene.json", "/rig.json", "/oracle-options.csv", "-targets.json")):
                archive_member(archive, name, ref)
    with ZipFile(HISTORY / "native-evidence.zip") as archive:
        for name in archive.namelist():
            if (name.startswith("blind/main/") and "-C1/" in name) or name.startswith("blind/comparisons/"):
                archive_member(archive, name, ref)
    historical = [r for r in e32.table(HISTORY / "trials.csv") if r["method"] == "C1" and r["scope"] == "core"]
    h = ref / "candidate-starts.jsonl"
    if not h.exists():
        h.write_bytes(e32.git("show", f"{MAIN}:docs/blackbox-e32-c/od-handoff/candidate-starts.jsonl"))
    handoff = {r["id"]: r for r in map(json.loads, h.read_text(encoding="utf-8-sig").splitlines())}
    receipts = []
    for item in historical:
        tid = item["id"]
        trial = ref / "blind/main" / tid
        native = e32.load(trial / "result.json")
        entry = handoff[tid]
        pool = e32.table(trial / "online-pool.csv")
        target = ref / "evaluator/core-train" / item["case_id"]
        first = next(r for r in e32.table(trial / "scores.csv") if r["stage"] == "lm_initial")
        first_hash = e32.sha(struct.pack(f"<{4 * native['k']}f", *map(float, first["rig_xyzI"].split(";"))))
        selected = [int(r["index"]) for r in e32.table(trial / "selected.csv")]
        camera = e32.load(trial / "scene.json")
        if not (len(pool) == 64 and selected == entry["selected_pool_indices"]
                and rig_hash(native["initial"]) == entry["initial_hash"] == item["initial_hash"]
                and first_hash == entry["first_native_lm_evaluation"]["rig_hash"]
                and e32.sha_file(target / "pixels.rgb") == entry["target_hash"] == item["target_hash"]
                and camera["camera_ids"] == e32.load(target / "scene.json")["camera_ids"]
                and [c["id"] for c in camera["camera_ids"]] == entry["camera_ids"]
                and item["fixed_backend_hash"] == entry["backend_hash"]):
            raise ValueError(f"History checkpoint disagrees for {tid}")
        for lamp, idx in zip(native["initial"], selected):
            assert struct.pack("<3f", *xyz(lamp)) == struct.pack("<3f", *map(float, (pool[idx][a] for a in "xyz")))
        receipts.append(dict(id=tid, pool_count=64, selected_ids=selected, initial_hash=entry["initial_hash"],
                             first_native_lm_hash=first_hash, target_hash=entry["target_hash"],
                             camera_hash=e32.sha(e32.payload(camera["camera_ids"])), backend_hash=entry["backend_hash"]))
    if len(receipts) != 8:
        raise ValueError("Expected eight historical C1 controls")
    e32.dump(args.work / "historical-c1.json", receipts)
    return historical, handoff


def stage(args, case, path, tag=None):
    name = tag or case
    path = Path(path)
    target = args.work / "blind/targets" / f"{name}.rgb"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(path, target)
    digest = e32.sha_file(path)
    if e32.sha_file(target) != digest:
        raise ValueError(f"Frozen blind target differs: {name}")
    return digest


def regress(args):
    historical, handoff = history(args)
    ref = args.work / "reference/evaluator/core-train"
    blind = args.work / "blind"
    evaluator = args.work / "evaluator"
    truth = {case: e32.load(ref / case / "rig.json")["lamps"] for case in e32.CASES}
    hashes = {case: stage(args, case, ref / case / "pixels.rgb") for case in e32.CASES}
    native = e32.call(args, evaluator, "R-exact", "capture", [
        e32.task(case, case, scene, k, (0,), rig=truth[case]) for case, (scene, k, _, _) in e32.CASES.items()
    ])
    checks = {}
    for case in e32.CASES:
        old = e32.load(ref / case / "scene.json")
        current = e32.load(native / case / "scene.json")
        for key in ("camera_ids", "scene_hash", "pipeline_hash", "renderer_hash", "shadow_atlas", "range", "color_space"):
            if old[key] != current[key]:
                raise ValueError(f"Frozen scene/camera/renderer receipt changed for {case}: {key}")
        checks[case] = e32.cross_replay(ref / case, native / case)
        checks[case]["capture"] = e32.load(native / case / "render.json")
    jobs = []
    for source in CONTROLS:
        record = handoff[source]
        case = record["case_id"]
        scene, k, _, _ = e32.CASES[case]
        floats = struct.unpack(f"<{4 * k}f", bytes.fromhex(record["initial_xyzI_f32le_hex"]))
        rig = [e32.lamp(floats[j:j + 3], floats[j + 3]) for j in range(0, len(floats), 4)]
        jobs.append(e32.task("R-" + source, case, scene, k, (0,), method="lm-only", seed=record["pool_seed"],
                             target_hash=hashes[case], rig=rig))
    out = e32.call(args, blind, "R-fixed-L0", "run", jobs)
    controls = []
    for job, source in zip(jobs, CONTROLS):
        item = e32.load(out / job["id"] / "result.json")
        expected = handoff[source]
        first = next(r for r in e32.table(out / job["id"] / "scores.csv") if r["stage"] == "lm_initial")
        first_hash = e32.sha(struct.pack(f"<{4 * job['k']}f", *map(float, first["rig_xyzI"].split(";"))))
        if not errors(truth[job["case_id"]], item["final"])["passed"] or item["initial_hash"] != expected["initial_hash"] or first_hash != expected["first_native_lm_evaluation"]["rig_hash"]:
            raise ValueError(f"Frozen L0 control failed: {source}")
        controls.append(dict(id=item["id"], target_hash=item["target_hash"], initial_hash=item["initial_hash"],
                             first_native_lm_hash=first_hash, initial_F=item["initial_F"], final_F=item["final_F"],
                             initial_F_absolute_delta=abs(item["initial_F"] - expected["initial_train_F"]),
                             seconds=item["total_time"], cameras=item["total_cameras"], pass_physical=True))
    e32.dump(args.work / "baseline-regression.json", dict(exact_gt=checks, l0_controls=controls))
    return historical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("r", "develop", "confirm", "evaluate", "all"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--unity", type=Path, default=e32.LOCAL_UNITY)
    parser.add_argument("--project", type=Path, default=e32.PROJECT)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    for key in ("work", "unity", "project", "report"):
        setattr(args, key, getattr(args, key).resolve())
    if not args.unity.is_file():
        parser.error("Supply --unity with the path to Unity 2022.3.62f3c1")
    preregister(args)
    regress(args)
    if args.stage != "r":
        from blackbox_e33c_stages import execute
        execute(args)


if __name__ == "__main__":
    main()
