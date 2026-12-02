"""Package the E32-C L0 entry records and frozen observations for E32-O O-D."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import struct
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


SOURCE = "9523e19efcbe2e566a18919da8a89ff383710052"
SOURCE_MANIFEST_SHA256 = "82e6898f5f19699dafd54e3c95d5cccb4af2a2ad29878f81c3463a1cbf637952"
E31 = "96457d7a56842b6a8d0c1bdfe38dc11fab444c65"
PREFIX = "docs/blackbox-e32-c"
SCENES = {"room": "Assets/Scenes/UrpNativeRoom.unity", "complex": "Assets/Scenes/UrpNativeComplexRoom.unity"}
SCHEMA = "lightoptimization.e32c-od.v1"


def digest(payload):
    return sha256(payload).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def lines(records):
    return b"".join((json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
                    for r in records)


def csv_rows(data):
    return list(csv.DictReader(StringIO(data.decode("utf-8-sig"), newline="")))


def checked(data, expected, name):
    if digest(data) != expected:
        raise ValueError(f"SHA-256 differs: {name}")
    return data


def source_reader(repo, source_dir):
    if source_dir is None:
        return lambda name: subprocess.check_output(["git", "-C", str(repo), "show", f"{SOURCE}:{PREFIX}/{name}"])

    def read(name):
        data = (source_dir / name).read_bytes()
        return data.replace(b"\r\n", b"\n") if name.endswith((".json", ".jsonl", ".csv")) else data

    return read


def packed_rig(rig):
    values = [v for light in rig for v in (*(light["p"][axis] for axis in "xyz"), light["intensity"])]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite native lamp state")
    return struct.pack("<" + "f" * len(values), *values)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=2e-13, abs_tol=2e-15)


def target_record(frozen, directory, case, views, sha=None):
    root = f"evaluator/{directory}/{case}"
    raw = frozen.read(root + "/pixels.rgb")
    receipt = json.loads(frozen.read(root + "/render.json"))
    scene = json.loads(frozen.read(root + "/scene.json"))
    checked(raw, sha or receipt["target_hash"], root)
    if receipt["target_hash"] != digest(raw) or len(raw) != scene["width"] * scene["height"] * 12 * len(views):
        raise ValueError(f"Unexpected HDR receipt/dimensions: {root}")
    if [c["id"] for c in scene["camera_ids"]] != views:
        raise ValueError(f"Camera order differs: {root}")
    return raw, receipt, scene, root


def matching_pool(native, root, method, rig):
    pool = {int(row["index"]): row for row in csv_rows(native.read(root + "/online-pool.csv"))}
    if method == "C0":
        picks = list(range(len(rig)))
    else:
        selected = csv_rows(native.read(root + "/selected.csv"))
        if [int(row["slot"]) for row in selected] != list(range(len(rig))):
            raise ValueError(f"Incomplete or reordered selection: {root}")
        picks = [int(row["index"]) for row in selected]
        for row, light in zip(selected, rig):
            # selected.csv rounds Unity floats for reporting. The score ledger and rig hash keep the exact bits.
            if not math.isclose(float(row["intensity"]), light["intensity"], rel_tol=1e-6):
                raise ValueError(f"Selected strength differs: {root}")
    if len(set(picks)) != len(picks):
        raise ValueError(f"Repeated selected candidate: {root}")
    for index, light in zip(picks, rig):
        if struct.pack("<3f", *(float(pool[index][a]) for a in "xyz")) != struct.pack("<3f", *(light["p"][a] for a in "xyz")):
            raise ValueError(f"Selected candidate position differs: {root}")
    return picks


def build(read, trial_ids=()):
    meta = json.loads(checked(read("manifest.json"), SOURCE_MANIFEST_SHA256, "published E32-C manifest.json"))
    if meta["experiment"] != "E32-C" or meta["baseline"] != E31:
        raise ValueError("Unexpected E32-C source evidence")
    freeze = meta["freeze"]
    backend = freeze["provenance"]["backend_hash"]
    input_table = checked(read("initial-rigs.jsonl"), meta["tables_and_previews"]["initial-rigs.jsonl"], "initial-rigs.jsonl")
    trials_table = checked(read("trials.csv"), meta["tables_and_previews"]["trials.csv"], "trials.csv")
    trials = {row["id"]: row for row in csv_rows(trials_table)}
    starts = [json.loads(row) for row in input_table.splitlines() if row]
    starts = [s for s in starts if s["scope"] in ("core", "multiview")]
    if len(starts) != 25 or sum(s["scope"] == "core" and s["candidate_method"] in ("C1", "C2") for s in starts) != 16:
        raise ValueError("The frozen ranked/controls matrix is incomplete")
    blind, offline, cases, held, catalog, historic = {}, {}, {}, {}, [], []
    source_hashes = {name: meta["archives"][name]["sha256"] for name in ("native-evidence.zip", "frozen-inputs.zip")}

    with ZipFile(BytesIO(checked(read("native-evidence.zip"), source_hashes["native-evidence.zip"], "native evidence"))) as native, \
         ZipFile(BytesIO(checked(read("frozen-inputs.zip"), source_hashes["frozen-inputs.zip"], "frozen inputs"))) as frozen:
        reference = json.loads(frozen.read("evaluator/core-targets.json"))
        asset_hashes = {}
        for name, item in meta["archives"]["frozen-inputs.zip"]["members"].items():
            if name.startswith("unity-project/Assets/"):
                blind[name] = checked(frozen.read(name), item["sha256"], name)
                asset_hashes[name.removeprefix("unity-project/")] = item["sha256"]
        for case in sorted(reference["observations"]):
            kind, k, views = reference["observations"][case]
            target = meta["frozen_targets"][case]
            source = reference["multi_source"] if case == "room-free3-multi" else reference["first"]
            rgb, receipt, scene, member = target_record(frozen, source, case, views, target["target_hash"])
            if asset_hashes[SCENES[kind]] != scene["scene_hash"] or receipt["scale"] != target["p90"]:
                raise ValueError(f"Frozen scene or target scale differs: {case}")
            target_file = f"targets/{case}.rgb"
            blind[target_file] = rgb
            cases[case] = {
                "scene": kind, "scene_path": SCENES[kind], "scene_hash": scene["scene_hash"], "lamp_count": k,
                "camera_ids": views, "target_path": target_file, "target_hash": receipt["target_hash"],
                "target_bytes": len(rgb), "log_p90": receipt["scale"], "source_rgb": member + "/pixels.rgb",
                "legal_domain": {"min_xyz_m": scene["min"], "max_xyz_m": scene["max"],
                                 "check_sphere_m": freeze["collider_radius_m"], "layer_mask": -1, "query_triggers": "Ignore",
                                 "intensity_bounds_unity": freeze["intensity_bounds"]},
                "native_scene_receipt": scene,
            }
            hold_views = [v for v in target["views"] if v not in views]
            payload, hr, hs, _ = target_record(frozen, reference["held"], case, hold_views)
            held_path = f"held-targets/{case}.rgb"
            offline[held_path] = payload
            held[case] = {"rig_gt": reference["truth"][case], "held_path": held_path, "held_hash": hr["target_hash"],
                          "held_camera_ids": hold_views, "native_held_scene_receipt": hs}

        for start in starts:
            ident, case, method = (start[key] for key in ("id", "case_id", "candidate_method"))
            root = ("blind/main/" if start["scope"] == "core" else "blind/comparisons/") + ident
            result_bytes = native.read(root + "/result.json")
            result = json.loads(result_bytes)
            trial = trials[ident]
            rig = start["rig_native_parameters"]
            packed = packed_rig(rig)
            identity = ("id", "case_id", "target_hash", "scene_hash", "initial_hash", "camera_ids")
            if (any(start[key] != result[key] for key in identity)
                    or result["method"] != method or result["seed"] != start["pool_seed"]
                    or result["initial"] != rig or start["backend_hash"] != backend
                    or len(rig) != cases[case]["lamp_count"] or result["target_hash"] != cases[case]["target_hash"]
                    or result["camera_ids"] != cases[case]["camera_ids"] or result["log_p90"] != cases[case]["log_p90"]):
                raise ValueError(f"Unmatched initializer receipt: {ident}")
            checked(packed, start["initial_hash"], ident)
            score_bytes = native.read(root + "/scores.csv")
            scores = csv_rows(score_bytes)
            if [r["stage"] for r in scores[:2]] != ["initial_retake", "lm_initial"]:
                raise ValueError(f"Unexpected native handoff phases: {ident}")
            capture, lm = scores[:2]
            score_pack = lambda row: struct.pack("<" + "f" * (4 * len(rig)), *map(float, row["rig_xyzI"].split(";")))
            if (score_pack(capture) != packed or not close(capture["F"], result["initial_F"])
                    or not close(trial["initial_F"], result["initial_F"]) or trial["initial_hash"] != start["initial_hash"]):
                raise ValueError(f"Selected Hard retake differs from the L0 input: {ident}")
            first_lm = score_pack(lm)
            group = "three_view_control" if start["scope"] == "multiview" else "random_control" if method == "C0" else "ranked_candidate"
            catalog.append({
                **start, "group": group, "lamp_type": "Point", "lamp_count": len(rig),
                "selected_pool_indices": matching_pool(native, root, method, rig), "initial_xyzI_f32le_hex": packed.hex(),
                "initial_train_F": result["initial_F"], "log_p90": result["log_p90"],
                "first_native_lm_evaluation": {
                    "xyzI_f32le_hex": first_lm.hex(), "rig_hash": digest(first_lm), "F": float(lm["F"]),
                    "cameras_since_C_arm_start": int(lm["cameras"]), "elapsed_since_C_arm_start_s": float(lm["elapsed_s"]),
                },
                "source_receipt": {
                    "path_in_native_evidence": root, "result_json_sha256": digest(result_bytes), "scores_csv_sha256": digest(score_bytes),
                },
            })
            diagnostic = f"diagnostic/lm-only/{ident}-lm-only/result.json"
            matching_l0 = None
            if diagnostic in native.namelist():
                candidate = json.loads(native.read(diagnostic))
                trial_lm_only = trials[ident + "-lm-only"]
                if (all(candidate[key] == result[key] for key in ("case_id", "target_hash", "scene_hash", "initial_hash", "camera_ids"))
                        and trial_lm_only["scope"] == "lm_only" and trial_lm_only["fixed_backend_hash"] == backend):
                    matching_l0 = {"budget_seconds": 300, "trial": trial_lm_only, "native_result": candidate}
            historic.append({"id": ident, "c_full_wall_reference": trial, "c_final_rig": result["final"],
                             "same_input_lm_only_reference": matching_l0})

    catalog.sort(key=lambda r: (r["group"], r["case_id"], r["pool_seed"], r["candidate_method"]))
    indexed = {r["id"]: r for r in catalog}
    if len(indexed) != 25 or len(cases) != 5:
        raise ValueError("Missing or duplicate candidate start IDs")
    if trial_ids:
        if len(set(trial_ids)) != len(trial_ids) or not set(trial_ids).issubset(indexed):
            raise ValueError("Give distinct E32-C trial IDs from candidate-starts.jsonl")
        replay = [indexed[ident] for ident in trial_ids]
    else:
        replay = [r for r in catalog if r["group"] == "ranked_candidate"]
    job = {
        "role": "run",
        "tasks": [{"id": r["id"], "case_id": r["case_id"], "scene": cases[r["case_id"]]["scene"],
                   "scene_hash": r["scene_hash"], "k": r["lamp_count"], "views": r["camera_ids"], "method": "lm-only",
                   "seed": r["pool_seed"], "target_hash": r["target_hash"], "rig": r["rig_native_parameters"]}
                  for r in replay],
    }
    blind["candidate-starts.jsonl"] = lines(catalog)
    blind["l0-replay.json"] = json_bytes(job)
    manifest = {
        "schema": SCHEMA, "source_commit": SOURCE, "frozen_E31_commit": E31, "frozen_C_backend_sha256": backend,
        "source_archives_sha256": source_hashes, "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "signed_log_objective": freeze["objective"],
        "cases": cases, "asset_hashes": asset_hashes,
        "camera_matrix_convention": "Unity Matrix4x4[index], column-major, world-to-camera and camera projection",
        "rig_hash_convention": "SHA-256 of little-endian float32 x,y,z,Light.intensity in native lamp slot order",
        "rgb_convention": "linear HDR, contiguous little-endian float32 RGB, x fastest, Unity lower-left origin; camera order in camera_ids",
        "lamp_defaults": {"type": "Point", "range_m": freeze["point_range_m"], "color_linear_rgb": freeze["color_linear_rgb"],
                          "use_color_temperature": False, "shadows": "Hard", "shadow_strength": 1, "lightmap_bake_type": "Realtime"},
        "renderer": {"mode": "stock URP Forward+", "clear_color": [0, 0, 0, 1], "remove_authored_lights": True,
                     "renderer_features": [], "allow_msaa": False, "hdr_color_buffer_precision": "_64Bits",
                     "target_format": "R32G32B32A32_SFloat", "backend_commit": SOURCE,
                     "optimized_axes": ["x", "y", "z", "logI"]},
        "reference_budget": {"c_wall_seconds": freeze["wall_budget_s"], "o_lm_only_seconds": 300,
                             "reference_only_same_input_and_budget": True},
        "groups": {name: [r["id"] for r in catalog if r["group"] == name]
                   for name in ("ranked_candidate", "random_control", "three_view_control")},
        "members_sha256": {name: digest(data) for name, data in sorted(blind.items())},
    }
    blind["manifest.json"] = json_bytes(manifest)
    offline["historical-c32.jsonl"] = lines(historic)
    offline["manifest.json"] = json_bytes({
        "schema": SCHEMA, "role": "offline_evaluator_only", "source_commit": SOURCE,
        "blind_manifest_sha256": digest(blind["manifest.json"]), "recovery_gate": freeze["recovery_gate"],
        "cases": held, "members_sha256": {name: digest(payload) for name, payload in sorted(offline.items())},
    })
    return blind, offline


def install_assets(project, entries):
    project = project.resolve()
    if not (project / "ProjectSettings/ProjectVersion.txt").is_file() or not (project / "Packages/manifest.json").is_file():
        raise ValueError("Select an existing Unity project with --unity-project")
    missing = {}
    for member, data in entries.items():
        if not member.startswith("unity-project/Assets/"):
            continue
        path = (project / member.removeprefix("unity-project/")).resolve()
        if project not in path.parents:
            raise ValueError(f"Unsafe Unity asset path: {path}")
        if path.exists():
            checked(path.read_bytes(), digest(data), f"existing Unity asset {path}")
        else:
            missing[path] = data
    for path, data in missing.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(data)


def write_zip(path, entries):
    temp = path.with_suffix(".pending")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=6) as output:
        for name, data in sorted(entries.items()):
            info = ZipInfo(name, (2026, 12, 2, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            output.writestr(info, data, compresslevel=6)
    with ZipFile(temp) as verification:
        if set(verification.namelist()) != set(entries):
            raise ValueError(f"Missing package entries: {path}")
        for name, data in entries.items():
            checked(verification.read(name), digest(data), name)
    temp.replace(path)
    return digest(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Path to the LightOptimization Git checkout")
    parser.add_argument("--from-dir", type=Path, help="Use the published E32-C source files in this directory")
    parser.add_argument("--out", type=Path, default=Path("results/e32o-candidate-handoff"))
    parser.add_argument("--trial", action="append", default=[], help="Add a preregistered trial ID to l0-replay.json")
    parser.add_argument("--unity-project", type=Path, help="Verify assets and install missing files into this existing Unity project")
    args = parser.parse_args()
    blind, offline = build(source_reader(args.repo, args.from_dir), args.trial)
    if args.unity_project is not None:
        install_assets(args.unity_project, blind)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, items in (("e32o-blind-inputs.zip", blind), ("e32o-offline-evaluator.zip", offline)):
        path = args.out / name
        print(write_zip(path, items), path)
    for name in ("candidate-starts.jsonl", "manifest.json"):
        (args.out / name).write_bytes(blind[name])


if __name__ == "__main__":
    main()
