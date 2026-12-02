"""E34-C native candidate diagnostics in the existing Unity project."""

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import struct
import zipfile

import blackbox_e32c as e32
from blackbox_e32c_metrics import xyz
from blackbox_e32c_report import write_csv

ROOT = e32.ROOT
WORK = ROOT / "results/e34c"
DEST = ROOT / "docs/blackbox-e34-c"
BASE = "573e7bbfe4ec5a43d96cdfa6e02af3b838b65f09"
OPT = "bbb4628e7dc39a8d5bc4296ef892b79d903687a7"
REF = ROOT / "docs/blackbox-e33-c"
SEVEN = ("e33-room-seven", "e33-complex-seven")
SEEDS = (3301, 3319)
OLAT_CASES = ("room-near2", "complex-free2", "room-free3", "complex-near3")


def unpack_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def historic(args):
    manifest = e32.load(REF / "manifest.json")
    required = ("blind-inputs.zip", "offline-evaluator.zip", "native-evidence.zip", "trials.csv", "olat-audit.csv")
    for name in required:
        observed = e32.sha_file(REF / name)
        if observed != manifest["files"][name] or e32.sha(e32.git("show", f"{BASE}:docs/blackbox-e33-c/{name}")) != observed:
            raise ValueError(f"E33 reference changed: {name}")
    with zipfile.ZipFile(REF / "blind-inputs.zip") as blind, zipfile.ZipFile(REF / "offline-evaluator.zip") as evaluator:
        meta = json.loads(blind.read("manifest.json"))
        held = json.loads(evaluator.read("manifest.json"))
        if e32.sha(blind.read("manifest.json")) != held["blind_manifest_sha256"]:
            raise ValueError("E33 blind/evaluator identities differ")
        tasks = {r["id"]: r for r in json.loads(blind.read("l0-replay.json"))["tasks"]}
        starts = {r["id"]: r for r in map(json.loads, blind.read("candidate-starts.jsonl").splitlines())}
        gt = {c: detail["rig_gt"] for c, detail in held["cases"].items()}
        for case, identity in meta["targets"].items():
            payload = blind.read(f"targets/{case}.rgb")
            if e32.sha(payload) != identity["sha256"]:
                raise ValueError(f"Target identity changed: {case}")
            put(args.work / "blind/targets" / f"{case}.rgb", payload)
        for case in gt:
            for relative in ("pixels.rgb", "scene.json", "render.json"):
                name = f"{case}/held/{relative}"
                payload = evaluator.read(name)
                if e32.sha(payload) != held["members_sha256"][name]:
                    raise ValueError(f"Held-out identity changed: {name}")
                put(args.work / "evaluator/reference-held" / name, payload)
    return dict(meta=meta, starts=starts, tasks=tasks, truth=gt,
                trials={r["id"]: r for r in e32.table(REF / "trials.csv")}, archive_hashes={n: manifest["files"][n] for n in required})


def put(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != contents:
        raise ValueError(f"Frozen native input changed: {path}")
    if not path.exists():
        path.write_bytes(contents)


def freeze(args, hist):
    path = args.work / "preregistration.json"
    script = e32.provenance(args.project)
    data = dict(experiment="E34-C", specification_sha256=e32.sha_file(args.spec) if args.spec else None,
                e33_main=BASE, e32_o_replay=OPT, e31_l0=e32.BASE, e31_sources=script["e31_backend_hash"],
                native_width=448, native_height=256, pipeline="Unity URP Forward+ Hard", white_point=True, range_m=9,
                intensity_bounds=[.055, 9], reference_intensity=2, sphere_radius_m=.06, duplicate_radius_m=.05,
                recovery_seconds=300, pass_position_cm=5, pass_relative_intensity=.05, candidate="G0 uniform 256 + S0",
                historical_replay=dict(archive_sha256=hist["archive_hashes"], trials=len(hist["trials"])),
                mesh=dict(topology_weld_m=1e-5, strict_missing="no direct or related collider and no broad-phase overlap",
                          containment="oriented closed manifold solid angle; open surfaces tested for intersection only",
                          trigger="selected position at a non-direct-collider mesh conflict",
                          rerun="all G0 single-view history pairs in affected scene; historical controls reused"),
                additivity=dict(development_cases=list(OLAT_CASES), methods=["G0", "S1", "S2"],
                                modes=["matched_intensity", "reference_2_scaled"], nested_seven_prefix=[1, 2, 3, 7],
                                significant_relative_raw=.005, numerical_relative_raw=1e-5,
                                boundary_proxy="top 10% of nonzero Hard minus Off screen-space gradient; not a visibility mask"),
                seven=dict(cases=list(SEVEN), seeds=list(SEEDS), a="exact GT", b="GT positions only with Hard OLAT bounded NNLS",
                           c="replace last seven accepted uniform positions with GT, S0 only; keep 249 uniform positions distinct from GT",
                           input_revision="apply candidate MeshFree to background if triggered. Keep historical GT and document any incompatibility"),
                new_geometry=dict(source_policy="existing publisher-authored Unity scene, single existing project",
                                  seeds=[3407, 3433], matrix="K2/K3 x two seeds x U64/G0, one training camera plus held-out",
                                  multiview="conditional on reliable references outside synthetic captures and application acquisition context"))
    if path.exists() and args.spec is None:
        data["specification_sha256"] = e32.load(path)["specification_sha256"]
    e32.dump(path, data)
    return data


def historical_points(hist):
    entries = defaultdict(list)
    with zipfile.ZipFile(REF / "native-evidence.zip") as archive:
        for ident, row in hist["trials"].items():
            task = hist["tasks"][ident]
            result = json.loads(archive.read(f"{ident}/result.json"))
            for pt in unpack_csv(archive.read(f"{ident}/online-pool.csv")):
                vector = [float(pt[d]) for d in "xyz"]
                entries[task["scene"]].append((dict(id=ident, case=row["case"], method=row["method"], scope=row["scope"],
                    phase="pool", slot=int(pt["index"]), physical_pass=int(row["final_pass_physical"])), vector))
            for phase, rig in (("selected", result["initial"]), ("final", result["final"])):
                for slot, point in enumerate(rig):
                    entries[task["scene"]].append((dict(id=ident, case=row["case"], method=row["method"], scope=row["scope"],
                        phase=phase, slot=slot, physical_pass=int(row["final_pass_physical"])), xyz(point)))
    for case, lamps in hist["truth"].items():
        scene = next(t["scene"] for name, t in hist["tasks"].items() if hist["trials"][name]["case"] == case)
        for i, lamp in enumerate(lamps):
            entries[scene].append((dict(id=case, case=case, method="GT", scope="evaluator", phase="gt", slot=i, physical_pass=""), xyz(lamp)))
    return entries


def mesh_tasks(args, stage, entries, options):
    tasks, indices = [], {}
    for scene, rows in entries.items():
        index = {}
        for _, xyz_value in rows:
            key = struct.pack("<3f", *xyz_value)
            if key not in index:
                index[key] = len(index)
        coords = [dict(zip("xyz", struct.unpack("<3f", key))) for key in index]
        common = options[scene]
        tasks.append(dict(**common, id=scene, case_id=scene, method="all_meshes" if scene != "complex" else "non_direct", pool_override=coords))
        indices[scene] = index
    out = e32.call(args, args.work / "evaluator", stage, "e34-mesh", tasks)
    rows, meshes = [], []
    for scene, items in entries.items():
        source = out / scene
        facts = {r["renderer_id"]: r for r in e32.table(source / "mesh-renderers.csv")}
        cover = {int(r["point"]): r for r in e32.table(source / "mesh-points.csv")}
        if len(cover) != len(indices[scene]):
            raise ValueError(f"Mesh audit dropped points in {scene}")
        by_point = defaultdict(list)
        for hit in e32.table(source / "mesh-hits.csv"):
            by_point[int(hit["point"])].append(hit)
        meshes.extend(dict(scene=scene, **v) for v in facts.values())
        for label, p in items:
            ident = indices[scene][struct.pack("<3f", *p)]
            r = cover[ident]
            hits = by_point[ident]
            hit_mesh = [facts[h["renderer_id"]] for h in hits]
            non_direct = sum(int(m["direct_colliders"]) == 0 for m in hit_mesh)
            strict = sum(all(int(m[k]) == 0 for k in ("direct_colliders", "hierarchy_colliders", "aabb_overlaps")) for m in hit_mesh)
            rows.append(dict(scene=scene, **label, point_id=ident, x=r["x"], y=r["y"], z=r["z"], collider_legal=r["collider_legal"],
                             nearest_m=r["nearest_m"], nearest_renderer=facts.get(r["nearest_renderer_id"], {}).get("renderer", ""),
                             inside_closed=int(r["inside_count"]), sphere_intersects=int(r["intersecting_count"]),
                             non_direct_mesh_hits=non_direct, strict_missing_mesh_hits=strict,
                             hit_renderers=";".join(m["renderer"] for m in hit_mesh),
                             hit_modes=";".join(("inside+surface" if h["intersects_sphere"] == "True" else "inside") if h["inside_closed_mesh"] == "True" else "surface" for h in hits)))
    return rows, meshes


def phase_a(args, hist):
    matrix = historical_points(hist)
    opts = {scene: dict(scene=scene, scene_hash=e32.SCENE_HASHES[scene], views=[0], k=7) for scene in matrix}
    rows, meshes = mesh_tasks(args, "A-mesh-history", matrix, opts)
    if any(r["collider_legal"] != "True" for r in rows):
        raise ValueError("Historic collider-legal positions no longer reproduce")
    trigger = sorted({r["scene"] for r in rows if r["phase"] == "selected" and r["non_direct_mesh_hits"]})
    write_csv(args.report / "mesh-candidate-overlap.csv", rows)
    write_csv(args.report / "mesh-renderers.csv", meshes)
    groups = defaultdict(Counter)
    for r in rows:
        role = r["phase"]
        for grouping in (role, role + "-failed" if r["physical_pass"] == 0 else None,
                         "seven-initial" if role == "selected" and "seven" in r["case"] else None):
            if grouping is None:
                continue
            key = r["scene"], grouping
            groups[key].update(dict(positions=1, hit_non_direct=int(r["non_direct_mesh_hits"] > 0), hit_strict_missing=int(r["strict_missing_mesh_hits"] > 0),
                                    inside=int(r["inside_closed"] > 0), sphere=int(r["sphere_intersects"] > 0)))
    write_csv(args.report / "mesh-summary.csv", [dict(scene=s, group=g, **n) for (s, g), n in sorted(groups.items())])
    e32.dump(args.work / "A-gate.json", dict(meshfree=trigger, gt_conflict=[r for r in rows if r["phase"] == "gt" and r["non_direct_mesh_hits"]]))
    print("A MeshFree trigger", trigger, "historical point records", len(rows), flush=True)
    return trigger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("a", "b", "diagnose", "new-scene", "report", "all"))
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--work", default=WORK, type=Path)
    parser.add_argument("--report", default=DEST, type=Path)
    parser.add_argument("--project", default=e32.PROJECT, type=Path)
    parser.add_argument("--unity", default=e32.LOCAL_UNITY, type=Path)
    args = parser.parse_args()
    for name in ("work", "report", "project", "unity"):
        setattr(args, name, getattr(args, name).resolve())
    if not args.unity.is_file():
        parser.error("Supply --unity with the path to Unity 2022.3.62f3c1")
    if any(not (args.project / "Assets/Scenes" / f"{scene}.unity").is_file() for scene in e32.SCENES.values()):
        e32.restore(args.project)
    args.report.mkdir(parents=True, exist_ok=True)
    hist = historic(args)
    freeze(args, hist)
    if args.phase in ("a", "diagnose", "all"):
        phase_a(args, hist)
    if args.phase != "a":
        from blackbox_e34c_experiments import execute
        execute(args, hist)


if __name__ == "__main__":
    main()
