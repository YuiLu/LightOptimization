"""Controlled native additivity and seven-light diagnostics for E34-C."""

from collections import defaultdict
from hashlib import sha256
import itertools
import json
import math
import struct
import zipfile

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_metrics import bottleneck, cardinality, distance, rig_hash, xyz
from blackbox_e32c_report import display, exposure, fidelity, pixels, write_csv
from blackbox_e33c_audit import from_xyzI, rig_fields
import blackbox_e34c as plan

def native_task(hist, ident, case, **fields):
    case_meta = hist["meta"]["cases"][case]
    scene = case_meta["scene"]
    k = fields.pop("k", case_meta["k"])
    return e32.task(ident, case, scene, k, (0,), target_hash=hist["meta"]["targets"][case]["sha256"], **fields)


def fixtures(hist):
    jobs = []
    for case in plan.OLAT_CASES:
        for seed, m in itertools.product(e32.SEEDS, ("G0", "S1", "S2")):
            source = f"{case}-{seed}-{m}"
            rig = hist["starts"][source]["rig_native_parameters"]
            jobs.append(native_task(hist, "B-" + source, case, method=m, seed=seed, rig=rig))
        jobs.append(native_task(hist, f"B-{case}-GT", case, method="GT", rig=hist["truth"][case]))
    for case in plan.SEVEN:
        for k in (1, 2, 3, 7):
            jobs.append(native_task(hist, f"B-{case}-K{k}", case, method="nested-GT", k=k, rig=hist["truth"][case][:k]))
    return jobs


def positive_p90(rgb):
    v = rgb[rgb > 0]
    if not len(v):
        raise ValueError("Native target has no positive samples")
    rank = math.ceil(.9 * len(v)) - 1
    return max(1e-8, float(np.partition(v, rank)[rank]))


def pixel_rms(data):
    return np.sqrt(np.mean(np.square(data.astype(np.float64)), axis=-1))


def energy_share(error, region):
    if not np.any(region):
        return 0.
    squared = np.square(error.astype(np.float64)).sum(axis=-1)
    return float(squared[region].sum() / max(1e-30, squared.sum()))


def tail(image, percent):
    live = image[image > 0]
    return image >= np.percentile(live, percent) if len(live) else np.zeros(image.shape, dtype=bool)


def read_frames(path):
    frames = np.memmap(path / "frames.f32", dtype="<f4", mode="r").reshape(-1, 256, 448, 3)
    ledger = e32.table(path / "frames.csv")
    if len(ledger) != len(frames) or not np.isfinite(frames).all():
        raise ValueError(f"Invalid B capture dimensions: {path}")
    data = defaultdict(dict)
    for i, row in enumerate(ledger):
        if int(row["frame"]) != i or sha256(frames[i].tobytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Corrupt B frame {path}:{i}")
        data[row["shadow"]][row["kind"], int(row["slot"])] = frames[i]
    return data, ledger


def measure_fixture(args, item, folder):
    target = pixels(args.work / "blind/targets" / f"{item['case_id']}.rgb", item["target_hash"])
    scale = positive_p90(target)
    data, ledger = read_frames(folder)
    shadow_delta = np.linalg.norm((data["Hard"]["multi", -1] - data["Off"]["multi", -1]).astype(float), axis=-1)
    grad = np.hypot(*np.gradient(shadow_delta))
    boundary = tail(grad, 90)
    boundary_region = float(boundary.mean())
    result, ledgers = [], []
    for mode, captures in data.items():
        dark, native = (captures[label, -1].astype(np.float64) for label in ("dark", "multi"))
        response = native - dark
        salient = tail(np.linalg.norm(response, axis=-1), 99)
        f_native = fidelity(target, native[None].astype(np.float32), scale)
        atlas = next(r["atlas"] for r in ledger if r["kind"] == "multi" and r["shadow"] == mode)
        # Compare equal-power singles to the same native multi image. The second predictor reproduces E33 reference scaling.
        for kind, name in (("single_matched", "matched"), ("single_reference", "scaled_olat")):
            estimate = dark.copy()
            for i, lamp in enumerate(item["rig"]):
                factor = 1 if kind == "single_matched" else lamp["intensity"] / 2
                estimate += factor * (captures[kind, i].astype(np.float64) - dark)
            err = native - estimate
            score = fidelity(target, estimate[None].astype(np.float32), scale)
            row = dict(id=item["id"], case=item["case_id"], fixture=item["method"], seed=item.get("seed", ""), k=item["k"],
                       shadow=mode, predictor=name, rig_hash=rig_hash(item["rig"]), target_hash=item["target_hash"], p90_scale=scale,
                       raw_l2_rel=float(np.linalg.norm(err) / max(1e-30, np.linalg.norm(response))),
                       proxy_target_raw_F=float(score["raw"][0] ** 2), proxy_target_log_F=float(score["log"][0] ** 2),
                       proxy_target_display_F=float(score["display"][0] ** 2), native_target_raw_F=float(f_native["raw"][0] ** 2),
                       native_target_log_F=float(f_native["log"][0] ** 2), native_target_display_F=float(f_native["display"][0] ** 2),
                       shadow_boundary_proxy_pixel_fraction=boundary_region, shadow_boundary_proxy_error_energy=energy_share(err, boundary),
                       high_response_pixel_fraction=float(salient.mean()), high_response_error_energy=energy_share(err, salient),
                       native_total_images=int(ledger[-1]["cameras"]), multi_atlas=atlas)
            mapping = (("raw", lambda x: x), ("signed_log", lambda x: exposure(x, scale)), ("display", display))
            for label, convert in mapping:
                residual = convert(native) - convert(estimate)
                mapped_increment = convert(native) - convert(dark)
                percentile = np.percentile(pixel_rms(residual), (90, 99))
                row.update({f"{label}_p90_pixel_rms": float(percentile[0]), f"{label}_p99_pixel_rms": float(percentile[1]),
                            f"{label}_increment_rel_l2": float(np.linalg.norm(residual) / max(1e-30, np.linalg.norm(mapped_increment)))})
            result.append(row)
    ledgers.extend(dict(id=item["id"], **row) for row in ledger)
    return result, ledgers


def rank_metrics(values, proxy_space):
    def ranks(key):
        order = sorted(values, key=lambda r: (r[key], r["id"]))
        return {r["id"]: i + 1 for i, r in enumerate(order)}
    proxy, native = f"proxy_target_{proxy_space}_F", "native_target_log_F"
    a, b = ranks(proxy), ranks(native)
    inversions = tested = 0
    for x, y in itertools.combinations(values, 2):
        ap, bp = x[proxy] - y[proxy], x[native] - y[native]
        if abs(ap) <= 1e-9 or abs(bp) <= 1e-9:
            continue
        tested += 1
        inversions += ap * bp < 0
    for r in values:
        r[f"proxy_{proxy_space}_rank"] = a[r["id"]]
        r["native_rank"] = b[r["id"]]
    return dict(case=values[0]["case"], predictor=values[0]["predictor"], proxy_space=proxy_space,
                combinations=len(values), comparable_pairs=tested,
                pair_inversions=inversions, proxy_top_id=min(a, key=a.get), native_top_id=min(b, key=b.get))


def phase_b(args, hist):
    jobs = fixtures(hist)
    e32.dump(args.work / "B-fixed-fixtures.json", [dict(id=t["id"], case=t["case_id"], target_hash=t["target_hash"],
                                                          rig_hash=rig_hash(t["rig"]), rig=t["rig"], k=t["k"], method=t["method"]) for t in jobs])
    out = e32.call(args, args.work / "evaluator", "B-additivity", "e34-additivity", jobs)
    rows, frames = [], []
    for t in jobs:
        a, b = measure_fixture(args, t, out / t["id"])
        rows.extend(a)
        frames.extend(b)
    pairs = defaultdict(list)
    for r in rows:
        if r["shadow"] == "Hard" and r["fixture"] not in ("nested-GT", "GT"):
            pairs[r["case"], r["predictor"]].append(r)
    ranks = [rank_metrics(r, space) for r in pairs.values() for space in ("raw", "log")]
    e32.dump(args.work / "B-gate.json", dict(fixtures=len(jobs), actual_cameras=sum(int(r["native_total_images"]) for r in rows[::4]),
        max_complex_near3_hard=max(r["raw_l2_rel"] for r in rows if r["case"] == "complex-near3" and r["shadow"] == "Hard"),
        max_off=max(r["raw_l2_rel"] for r in rows if r["shadow"] == "Off"),
        significant_off_matched=[r["id"] for r in rows if r["shadow"] == "Off" and r["predictor"] == "matched" and r["raw_l2_rel"] >= .005],
        protocol="Oracle I fitting uses actual Hard references. F and physical decisions always use full native Hard frames."))
    write_csv(args.report / "olat-additivity.csv", rows)
    write_csv(args.report / "olat-ranking.csv", ranks)
    write_csv(args.report / "olat-native-frames.csv", frames)
    print("B additivity", len(jobs), "fixtures;", sum(r["pair_inversions"] for r in ranks), "proxy rank inversions", flush=True)


def candidate_task(task, method, seed, count, **extra):
    return dict(**task, method=method, seed=seed, pool_size=count, generator="G0", selector="S0", **extra)


def basic_task(hist, ident, case):
    meta = hist["meta"]["cases"][case]
    return dict(id=ident, case_id=case, scene=meta["scene"], k=meta["k"], views=[0],
                scene_hash=hist["meta"]["targets"][case]["scene_hash"], target_hash=meta["target_hash"])


def pool_metrics(truth, pool):
    costs = distance(truth, pool)
    nearest = costs.min(axis=1)
    bott, _ = bottleneck(costs)
    fields = dict(pool_bottleneck_cm=bott)
    for cm in (20, 30, 60, 100):
        size = sum(i >= 0 for i in cardinality(costs <= cm))
        fields.update({f"pool_recall_{cm}": float((nearest <= cm).mean()), f"pool_match_{cm}": size, f"pool_full_{cm}": int(size == len(truth))})
    return fields


def values(row):
    return tuple(float(row[d]) for d in "xyz")


def json_pose(rig):
    return b"".join(struct.pack("<4f", *xyz(lamp), lamp["intensity"]) for lamp in rig).hex()


def scored_trial(task, folder, truth, *, history=False, historic_files=None):
    read = ((lambda name: json.loads(historic_files.read(f"{task['id']}/{name}"))) if history else
            (lambda name: e32.load(folder / name)))
    table = ((lambda name: plan.unpack_csv(historic_files.read(f"{task['id']}/{name}"))) if history else
             (lambda name: e32.table(folder / name)))
    r = read("result.json")
    scene = read("scene.json")
    expected = task["views"]
    cams = [cam for i in expected for cam in scene["camera_ids"] if cam["id"] == i]
    if ([v["id"] for v in cams] != expected or r["scene_hash"] != task["scene_hash"] or
        r["target_hash"] != task["target_hash"] or rig_hash(r["initial"]) != r["initial_hash"] or
        rig_hash(r["final"]) != r["final_hash"]):
        raise ValueError(f"Native trial receipt differs for {task['id']}")
    states = table("scores.csv")
    entry = [x for x in states if x["stage"] == "lm_initial"]
    if len(entry) != 1:
        raise ValueError(f"Wrong count of L0 entry states in {task['id']}")
    first = from_xyzI(entry[0]["rig_xyzI"])
    camera_hash = e32.sha(e32.payload(cams))
    trial = dict(id=task["id"], case=task["case_id"], method=task["method"], seed=task["seed"], k=task["k"], scene=task["scene"],
                 source="E33-C" if history else "E34-C", scene_hash=task["scene_hash"], camera_sha256=camera_hash,
                 target_hash=task["target_hash"], initial_hash=r["initial_hash"], final_hash=r["final_hash"], first_lm_hash=rig_hash(first),
                 initial_Hard_F=r["initial_F"], initial_Raw_NRMSE=r["initial_train_raw"], initial_Log_NRMSE=math.sqrt(r["initial_F"]),
                 initial_Display_NRMSE=r["initial_train_display"], final_Hard_F=r["final_F"], raw_OLAT_proxy_F=r["proxy_loss"],
                 p90=r["log_p90"], stop=r["stop"], best_phase=r["best_phase"], candidate_seconds=r["candidate_time"],
                 lm_seconds=r["lm_time"], total_seconds=r["total_time"], candidate_images=r["candidate_cameras"],
                 lm_images=r["lm_cameras"], total_images=r["total_cameras"],
                 **rig_fields(truth, r["initial"], "initial_"), **rig_fields(truth, r["final"], "final_"))
    pool = table("online-pool.csv") if history or (folder / "online-pool.csv").exists() else []
    if pool:
        trials_pool = [values(x) for x in pool]
        if len(trials_pool) != task["pool_size"]:
            raise ValueError(f"Wrong candidate count for {task['id']}")
        trial.update(pool_metrics(truth, trials_pool), queries=len(pool), pool_source="native OLAT query positions")
    else:
        trial.update(pool_metrics(truth, [xyz(l) for l in r["initial"]]), queries=0, pool_source="exact GT arm positions")
    if history:
        sampled = []
        for i, ident in enumerate(task["historical_selected_ids"]):
            intensity = r["initial"][i]["intensity"]
            if struct.pack("<3f", *values(pool[ident])) != struct.pack("<3f", *xyz(r["initial"][i])):
                raise ValueError("Historical pool and selected positions disagree")
            sampled.append(dict(index=ident, bound="lower" if intensity <= .05500002 else "upper" if intensity >= 8.999999 else "interior"))
    else:
        sampled = table("selected.csv") if (folder / "selected.csv").exists() else []
    if sampled:
        ids = [int(x["index"]) for x in sampled]
        trial.update(selected_ids=";".join(map(str, ids)), nnls_bounds=";".join(x["bound"] for x in sampled),
                     upper_hits=sum(x["bound"] == "upper" for x in sampled), lower_hits=sum(x["bound"] == "lower" for x in sampled))
        injected = {int(pt["index"]) for pt in pool if pt["source"] == "oracle_injection"}
        trial.update(injected_pool_count=len(injected), injected_selected_count=len(injected.intersection(ids)))
    if not history and (folder / "oracle-nnls.csv").exists():
        fit = e32.table(folder / "oracle-nnls.csv")[0]
        trial.update(nnls_converged=fit["converged"], nnls_kkt=fit["kkt"], proxy_mapped_F=fit["mapped_proxy_F"])
    if not history and (folder / "selection-audit.csv").exists():
        steps = [x for x in e32.table(folder / "selection-audit.csv") if x["chosen"] == "True"]
        trial.update(nnls_converged=steps[-1]["converged"], nnls_all_insertions_converged=int(all(x["converged"] == "True" for x in steps)),
                     nnls_kkt=steps[-1]["kkt"], proxy_mapped_F=steps[-1]["mapped_proxy_F"],
                     fallback_insertions=sum(x["fallback"] == "True" for x in steps))
    if not history and (folder / "mesh-filter.csv").exists():
        trial.update({"mesh_" + k: v for k, v in e32.table(folder / "mesh-filter.csv")[0].items()})
    starts = dict(id=task["id"], case_id=task["case_id"], method=task["method"], seed=task["seed"], k=task["k"], scene=task["scene"],
                  source=trial["source"], scene_hash=r["scene_hash"], target_hash=r["target_hash"],
                  camera_matrices=cams, camera_sha256=camera_hash, initial_hash=r["initial_hash"], final_hash=r["final_hash"],
                  initial_xyzI_f32le_hex=json_pose(r["initial"]), rig_native_parameters=r["initial"], final=r["final"],
                  first_native_lm_evaluation=dict(rig_hash=rig_hash(first), xyzI_f32le_hex=json_pose(first), F=float(entry[0]["F"])),
                  initial_train_F=r["initial_F"], total_images=r["total_cameras"], log_p90=r["log_p90"], views=expected)
    return trial, starts


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def phase_c(args, hist):
    geom = e32.load(args.work / "A-gate.json")
    photo = e32.load(args.work / "B-gate.json")
    if photo["significant_off_matched"]:
        raise ValueError("Complete Shadow Off diagnostic follow-up before the oracle run")
    truth = hist["truth"]
    control = [candidate_task(basic_task(hist, case + "-K7-A", case), "K7-A", 0, 0, rig=truth[case]) for case in plan.SEVEN]
    private = args.work / "evaluator/oracle"
    for case in plan.SEVEN:
        plan.put(private / "targets" / f"{case}.rgb", (args.work / "blind/targets" / f"{case}.rgb").read_bytes())
    out = e32.call(args, private, "C-exact", "e34-oracle", control)
    trials, starts = [], []
    for job in control:
        r, s = scored_trial(job, out / job["id"], truth[job["case_id"]])
        trials.append(r); starts.append(s)
    passed = all(t["final_pass_physical"] and t["initial_Hard_F"] <= 1e-12 for t in trials)
    e32.dump(args.work / "C-controls.json", dict(exact_pass=passed, trials=trials))
    if passed:
        jobs = []
        for case in plan.SEVEN:
            p = [lamp["p"] for lamp in truth[case]]
            jobs.append(candidate_task(basic_task(hist, case + "-K7-B", case), "K7-B", 0, 7, pool_override=p))
            mesh_free = hist["meta"]["cases"][case]["scene"] in geom["meshfree"]
            if mesh_free and any(gt["case"] == case for gt in geom["gt_conflict"]):
                raise ValueError(f"Oracle GT in {case} conflicted with the revised candidate domain")
            for seed in plan.SEEDS:
                jobs.append(candidate_task(basic_task(hist, f"{case}-{seed}-K7-C", case), "K7-C", seed, 256,
                                           pool_override=p, audit=True, mesh_free=mesh_free))
        stage = e32.call(args, private, "C-oracle", "e34-oracle", jobs)
        for job in jobs:
            r, s = scored_trial(job, stage / job["id"], truth[job["case_id"]])
            trials.append(r); starts.append(s)
    with zipfile.ZipFile(plan.REF / "native-evidence.zip") as z:
        for case, seed, method in itertools.product(plan.SEVEN, plan.SEEDS, ("G0", "U64")):
            ident = f"{case}-{seed}-{method}"
            old = hist["starts"][ident]
            job = candidate_task(basic_task(hist, ident, case), method, seed, 256 if method == "G0" else 64,
                                 historical_selected_ids=old["selected_pool_indices"])
            r, s = scored_trial(job, None, truth[case], history=True, historic_files=z)
            if (r["initial_hash"] != old["initial_hash"] or r["first_lm_hash"] != old["first_native_lm_evaluation"]["rig_hash"] or
                r["final_pass_physical"] != int(hist["trials"][ident]["final_pass_physical"])):
                raise ValueError(f"Seven-light control does not match its E33 result: {ident}")
            trials.append(r); starts.append(s)
    write_csv(args.report / "k7-oracle-ladder.csv", trials)
    write_jsonl(args.report / "k7-initial-rigs.jsonl", starts)
    print("C oracle", sum(r["source"] == "E34-C" for r in trials), "new arms with 8 reused historical trials", flush=True)
    return trials, starts, passed


def execute(args, hist):
    if args.phase in ("b", "diagnose", "all", "report"):
        phase_b(args, hist)
    if args.phase != "b":
        from blackbox_e34c_report import continue_experiment
        continue_experiment(args, hist)
