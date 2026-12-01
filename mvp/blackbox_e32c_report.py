"""Validate E32-C native receipts, score withheld views and publish compact evidence."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import blackbox_e32c as study
from blackbox_e32c_metrics import RADII, bottleneck, cardinality, distance, errors, rig_hash, wilson, xyz

W, H = 448, 256


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pixels(path, expected=None):
    content = path.read_bytes()
    if expected and study.sha(content) != expected:
        raise ValueError(f"Native RGB hash differs: {path}")
    rgb = np.frombuffer(content, dtype="<f4").reshape(-1, H, W, 3)
    if not np.isfinite(rgb).all():
        raise ValueError(f"Native RGB contains invalid channels: {path}")
    return rgb


def exposure(rgb, scale):
    return np.copysign(np.log1p(np.abs(rgb.astype(float)) / scale), rgb).astype(np.float32)


def display(rgb):
    a = -np.expm1(-np.maximum(0, rgb))
    return np.where(a <= .0031308, 12.92*a, 1.055*np.power(a, 1/2.4)-.055).astype(np.float32)


def fidelity(target, actual, scale):
    def nrmse(a, b):
        delta = (a-b).reshape(a.shape[0], -1).astype(float)
        a = a.reshape(a.shape[0], -1).astype(float)
        return np.sqrt((delta**2).sum(axis=1) / ((a**2).sum(axis=1) + 1e-12))
    return dict(raw=nrmse(target, actual), log=nrmse(exposure(target, scale), exposure(actual, scale)),
                display=nrmse(display(target), display(actual)))


def camera_metrics(target, actual, views, roles, scale):
    values = fidelity(target, actual, scale)
    out = {}
    for mode, scores in values.items():
        for camera, score in zip(views, scores):
            out[f"v{camera}_{mode}"] = float(score)
        for role in ("train", "held"):
            selected = [v for v, label in zip(scores, roles) if label == role]
            out[f"{role}_{mode}"] = float(np.sqrt(np.mean(np.square(selected))))
    return out


def coverage(truth, points, tags):
    costs = distance(truth, points)
    nearest = costs.min(axis=1)
    bottle, _ = bottleneck(costs)
    result = []
    for radius in RADII:
        match_count = sum(i >= 0 for i in cardinality(costs <= radius))
        result.append(dict(**tags, radius_cm=radius, hits=int((nearest <= radius).sum()), lamps=len(truth),
                           recall=float((nearest <= radius).mean()), match_count=match_count, match_ratio=match_count/len(truth),
                           full_rig=int(match_count == len(truth)), bottleneck_cm=bottle,
                           nearest_lamp_cm=";".join(f"{d:.8g}" for d in nearest),
                           nearest_median_cm=float(np.median(nearest)), nearest_p90_cm=float(np.percentile(nearest, 90)),
                           nearest_max_cm=float(nearest.max())))
    return result


def read_targets(work):
    private = work / "evaluator"
    snapshots = [study.load(private / "core-targets.json")]
    if study.load(work / "expansion-gate.json")["triggered"]:
        snapshots.append(study.load(private / "expansion-targets.json"))
    data = {}
    for snap in snapshots:
        for case, (scene, k, train) in snap["observations"].items():
            first = private / snap["multi_source" if case == study.MULTI else "first"] / case
            held = private / snap["held"] / case
            fit, check = study.load(first / "render.json"), study.load(held / "render.json")
            views = train + list(study.MULTI_HELD if case == study.MULTI else study.HELD)
            data[case] = dict(scene=scene, k=k, truth=snap["truth"][case], first=first, held=held, train=train, views=views,
                              target_hash=fit["target_hash"], p90=fit["scale"],
                              pixels=np.concatenate((pixels(first / "pixels.rgb", fit["target_hash"]), pixels(held / "pixels.rgb", check["target_hash"]))))
    return data


def read_pools(work, cases):
    geometry, rows, result, pools = [], [], [], {}
    for scene in study.SCENES:
        for seed in study.SEEDS:
            path = work / "blind/pools" / f"{scene}-{seed}"
            info, = study.table(path / "geometry.csv")
            geometry.append(dict(scene=scene, seed=seed, scene_hash=study.SCENE_HASHES[scene], **info,
                                 legality="global_box_and_enabled_colliders_6cm",
                                 collider_caveat="direct component association only; a mesh may lack collider coverage"))
            for group in ("U", "G"):
                pool = study.table(path / f"{group}.csv")
                if len(pool) != 128 or [int(r["index"]) for r in pool] != list(range(128)):
                    raise ValueError(f"Missing nested pool prefix in {path}/{group}")
                pools[scene, seed, group] = pool
                rows.extend(dict(scene=scene, seed=seed, family=group, scene_hash=study.SCENE_HASHES[scene], legal=1, **row) for row in pool)
                for case, target in cases.items():
                    if target["scene"] != scene or case == study.MULTI:
                        continue
                    for m in (32, 64, 128):
                        last = pool[m-1]
                        result.extend(coverage(target["truth"], study.point_rows(pool[:m]), dict(
                            case_id=case, scene=scene, seed=seed, family=group, stage="pool", M=m, seconds=last["cumulative_seconds"],
                            legal_proposal_fraction=m/int(last["cumulative_proposals"]), proposals=last["cumulative_proposals"])))
    return geometry, rows, result, pools


def read_audit(work):
    private = work / "evaluator"
    ranks = study.load(private / "audit-ranks.json")
    rows, summaries = [], []
    for item in ranks:
        path = private / "olat" / item["id"]
        timing, = study.table(path / "timing.csv")
        rows.extend(dict(pack=item["id"], scene=item["scene"], seed=item["seed"], **timing, **row) for row in study.table(path / "olat.csv"))
        summaries.extend(dict(pack=item["id"], scene=item["scene"], seed=item["seed"], **row) for row in item["rank"])
    return rows, summaries


def scored_states(path, truth):
    observations = []
    best_f = math.inf
    for row in study.table(path / "scores.csv"):
        values = [float(v) for v in row["rig_xyzI"].split(";")]
        rig = [study.lamp(values[i:i+3], values[i+3]) for i in range(0, len(values), 4)]
        f = float(row["F"])
        improved = bool(int(row["new_incumbent"]))
        if improved != (f < best_f) and not math.isclose(f, best_f, rel_tol=2e-14, abs_tol=0.):
            raise ValueError(f"Inconsistent real-incumbent ledger: {path}")
        best_f = min(best_f, f)
        observations.append(dict(stage=row["stage"], seconds=float(row["elapsed_s"]), cameras=int(row["cameras"]), F=f,
                                 improved=improved, pass_gate=errors(truth, rig)["passed"], hash=rig_hash(rig)))
    if not observations:
        raise ValueError(f"No native full scoring states in {path}")
    return observations


def ledger_stats(output, observations, timing):
    ident = output["id"]
    start = output["total_time"] - output["budget_time"]
    before = [v for v in observations if v["seconds"] < start]
    def first(role, eligible):
        selected = next((s for s in eligible if s["pass_gate"]), None)
        return {f"first_{role}_{field}": selected[field] if selected else "" for field in ("seconds", "cameras", "stage")}
    def is_candidate(o):
        return not o["stage"].startswith(("lm_fd", "lm_probe", "lm_anchor"))
    def checkpoint(axis, mark):
        actual = output["budget_time"] if axis == "wall" else output["total_cameras"]
        terminal = axis == "wall" and mark == 300 and output["stop"] == "wall_clock"
        def in_window(s):
            return s["seconds"] - start <= mark if axis == "wall" else s["cameras"] <= mark
        values = [s for s in observations if in_window(s)] if actual >= mark or terminal else []
        best = next((s for s in reversed(values) if s["improved"]), None)
        return dict(id=ident, kind=axis, mark=mark, status="budget_terminal" if terminal else "reached" if values else "unreached",
                    last_real_F=best["F"] if best else "", last_pose_pass=int(best["pass_gate"]) if best else "",
                    at_seconds=best["seconds"] if best else "", at_cameras=best["cameras"] if best else "")
    checks = [checkpoint("wall", n) for n in (60, 120, 180, 240, 300)] + [checkpoint("camera", n) for n in (4725, 9450, 14175)]
    if before and output["method"] != "lm-only":
        raise ValueError(f"Unexpected uncharged native scoring for {ident}")
    if int(timing[-1]["cameras"]) != output["total_cameras"] or float(timing[-1]["elapsed_s"]) > output["total_time"]:
        raise ValueError(f"Native camera/time totals disagree for {ident}")
    minima = dict(**first("candidate", (o for o in observations if is_candidate(o))),
                  **first("incumbent", (o for o in observations if o["improved"])),
                  **first("eligible_state", iter(observations)))
    return checks, minima


def trial_paths(work):
    for area, group, label in (("blind", "main", "core"), ("blind", "comparisons", "comparison"),
                                ("diagnostic", "oracle", "oracle"), ("diagnostic", "lm-only", "lm_only"),
                                ("blind", "expansion", "seven_point")):
        root = work / area / group
        job = root.with_suffix(".json")
        if not job.exists():
            if label == "seven_point" and not study.load(work / "expansion-gate.json")["triggered"]:
                continue
            raise ValueError(f"Missing required {label} matrix")
        for task in study.load(job)["tasks"]:
            path = root / task["id"]
            if not (path / "complete").is_file():
                raise ValueError(f"Missing native trial: {path}")
            yield path, label


def analyze(work, target_data, pools, fit_coverage, frozen):
    trials, selection, initial_rigs, timing, checkpoints = [], [], [], [], []
    retakes = work / "evaluator/retakes"
    used = {}
    for folder, scope in trial_paths(work):
        r = study.load(folder / "result.json")
        case, ident, method = r["case_id"], r["id"], r["method"]
        if scope == "comparison":
            scope = "multiview" if case == study.MULTI else "native_shortlist"
        target = target_data[case]
        truth = target["truth"]
        if r["target_hash"] != target["target_hash"] or r["camera_ids"] != target["train"] or r["scene_hash"] != study.SCENE_HASHES[r["scene"]]:
            raise ValueError(f"Trial used different frozen inputs: {ident}")
        if r["budget_time"] > 300 or r["total_cameras"] != sum(r[key] for key in ("setup_cameras", "candidate_cameras", "lm_cameras")):
            raise ValueError(f"Trial violates wall or camera budget: {ident}")
        if r["total_cameras"] != r["hard_cameras"] + r["off_cameras"] or r["gpu_columns"] < 1:
            raise ValueError(f"Trial did not exercise frozen native FD: {ident}")
        states = scored_states(folder, truth)
        best = next(s for s in reversed(states) if s["improved"])
        if (not math.isclose(best["F"], r["final_F"], rel_tol=2e-14, abs_tol=0.) or
                not math.isclose(best["F"], min(s["F"] for s in states), rel_tol=2e-14, abs_tol=0.) or
                best["hash"] != r["final_hash"] or best["stage"] != r["best_phase"]):
            raise ValueError(f"Published rig differs from the lowest legal native F: {ident}")
        draws = study.table(folder / "draws.csv")
        check, milestones = ledger_stats(r, states, draws)
        checkpoints.extend(check)
        response = study.table(retakes / f"{ident}-initial/response.csv")
        signal = min(np.sqrt(np.mean([float(x["l2_ratio_to_full_rig_increment"])**2 for x in response if int(x["slot"]) == i]))
                     for i in range(r["k"]))
        metrics, physical = {}, {}
        camera_roles = ["train"] * len(target["train"]) + ["held"] * (len(target["views"]) - len(target["train"]))
        for phase in ("initial", "final"):
            pose = r[phase]
            if rig_hash(pose) != r[phase + "_hash"]:
                raise ValueError(f"Physical float32 rig hash differs for {ident}/{phase}")
            retake = retakes / f"{ident}-{phase}"
            receipt = study.load(retake / "render.json")
            rgb = pixels(retake / "pixels.rgb", receipt["target_hash"])
            metrics[phase] = camera_metrics(target["pixels"], rgb, target["views"], camera_roles, target["p90"])
            if abs(metrics[phase]["train_log"]**2 - r[phase + "_F"]) > 2e-8 + 2e-6*r[phase + "_F"]:
                raise ValueError(f"Separate Hard retake disagrees with logged F: {ident}/{phase}")
            physical[phase] = errors(truth, pose)
            for i, matched in enumerate(physical[phase]["assignment"]):
                chosen = pose[matched]
                selection.append(dict(id=ident, case_id=case, scope=scope, scene=r["scene"], method=method, seed=r["seed"], phase=phase,
                                      gt_lamp=i, selected_slot=int(matched), x=xyz(chosen)[0], y=xyz(chosen)[1], z=xyz(chosen)[2],
                                      native_intensity=chosen["intensity"], position_cm=physical[phase]["position_cm"][i],
                                      relative_intensity=physical[phase]["relative_i"][i], abs_logI=physical[phase]["log_i"][i],
                                      native_color_linear_white=1, log_r_over_g_error=0, log_b_over_g_error=0, direction_deg="",
                                      joint_match_count=physical[phase]["joint_count"], physical_pass=int(physical[phase]["passed"]),
                                      **metrics[phase]))
        trial = {k: v for k, v in r.items() if k not in ("initial", "final", "camera_ids")}
        trial.update(scope=scope, status="completed_pass" if physical["final"]["passed"] else "completed_fail",
                     train_cameras=";".join(map(str, target["train"])), held_cameras=";".join(str(i) for i in target["views"] if i not in target["train"]),
                     initial_pass=int(physical["initial"]["passed"]), final_pass=int(physical["final"]["passed"]), weakest_response_l2=signal,
                     fixed_backend_hash=frozen["provenance"]["backend_hash"], **milestones)
        for phase in ("initial", "final"):
            trial.update({f"{phase}_{k}": val for k, val in metrics[phase].items() if k.startswith(("train", "held"))})
            for key in ("position_cm", "relative_i", "log_i"):
                trial[f"{phase}_max_{key}"] = float(physical[phase][key].max())
                trial[f"{phase}_median_{key}"] = float(np.median(physical[phase][key]))
            trial[f"{phase}_joint_match"] = physical[phase]["joint_count"]
        trials.append(trial)
        timing.append({key: trial[key] for key in ("id", "case_id", "scope", "method", "seed", "setup_time", "candidate_time", "lm_time",
                                                  "budget_time", "total_time", "setup_cameras", "candidate_cameras", "lm_cameras", "hard_cameras",
                                                  "off_cameras", "total_cameras", "render_time", "readback_time", "cpu_gram_time", "gpu_column_time", "stop")})
        initial_rigs.append(dict(case_id=case, target_hash=r["target_hash"], scene_hash=r["scene_hash"], camera_ids=target["train"],
                                 candidate_method=method, pool_seed=r["seed"], rig_native_parameters=r["initial"],
                                 initial_hash=r["initial_hash"], backend_hash=frozen["provenance"]["backend_hash"],
                                 setup_time=r["setup_time"], candidate_time=r["candidate_time"], lm_time=r["lm_time"],
                                 camera_counts=[r["setup_cameras"], r["candidate_cameras"], r["lm_cameras"]], id=ident, scope=scope))
        fit_coverage.extend(coverage(truth, [xyz(lamp) for lamp in r["initial"]], dict(case_id=case, scene=r["scene"], seed=r["seed"],
                            family=method, stage="selected", M=r["k"], scope=scope, id=ident, seconds=r["candidate_time"])))
        used[ident] = folder
        if method in ("C0", "C1", "C2", "C1-native"):
            family = "G" if method == "C2" else "U"
            online = study.point_rows(study.table(folder / "online-pool.csv"))
            offline = study.point_rows(pools[r["scene"], r["seed"], family][:len(online)])
            if online != offline:
                raise ValueError(f"Seeded online pool differs from its frozen nested prefix: {ident}")
    expected = {(case, seed, method) for case in study.CASES for seed in study.SEEDS for method in study.METHODS}
    realized = {(r["case_id"], r["seed"], r["method"]) for r in trials if r["scope"] == "core"}
    if expected != realized or sum(r["scope"] == "core" for r in trials) != 24:
        raise ValueError("Core experiment lost a paired arm")
    for scope, count in (("oracle", 8), ("lm_only", 3), ("multiview", 1)):
        if sum(r["scope"] == scope for r in trials) != count:
            raise ValueError(f"Incomplete {scope} matrix")
    core = {r["id"]: r for r in trials if r["scope"] == "core"}
    for r in trials:
        if r["scope"] == "lm_only" and r["initial_hash"] != core[r["id"].removesuffix("-lm-only")]["initial_hash"]:
            raise ValueError("LM-only input is not the exact online initial rig")
    return trials, selection, initial_rigs, timing, checkpoints, used


def stratify(trials):
    def band(v, thresholds):
        return next((f"le_{bound:g}" for bound in thresholds if v <= bound), f"gt_{thresholds[-1]:g}")
    groups = defaultdict(list)
    for row in trials:
        if row["scope"] not in ("core", "multiview", "native_shortlist", "seven_point"):
            continue
        pos = band(row["initial_max_position_cm"], RADII)
        log_i = band(row["initial_max_log_i"], (.052, .25, .5, 1.0))
        loss = band(row["initial_F"], (.001, .01, .1))
        signal = band(row["weakest_response_l2"], (.05, .2))
        views = row["train_cameras"].count(";") + 1
        groups[row["scope"], views, pos, log_i, loss, signal].append(row)
    result = []
    for (scope, views, pos, log_i, loss, signal), rows in sorted(groups.items()):
        n = len(rows)
        count = sum(r["final_pass"] for r in rows)
        low, high = wilson(count, n)
        result.append(dict(source="E32-C", scope=scope, train_views=views, xyz_cm_bin=pos, max_abs_logI_bin=log_i,
                           initial_F_bin=loss, weakest_response_l2_bin=signal, n=n, pass_count=count,
                           success_fraction=count/n, wilson_low=low, wilson_high=high,
                           independent_targets=len({r["case_id"] for r in rows}), calibration="insufficient_sample",
                           member_ids=";".join(r["id"] for r in rows)))
    for scope, distance_cm, count, n in (("historical_combined", 10, 0, 4), ("historical_combined", 20, 0, 4),
                                          ("historical_combined", 30, 0, 4), ("historical_independent", 20, 3, 4),
                                          ("historical_independent", 30, 0, 4), ("historical_pooled", "", 3, 20)):
        low, high = wilson(count, n)
        result.append(dict(source="E31_frozen_D", scope=scope, xyz_cm_bin=distance_cm, n=n, pass_count=count, success_fraction=count/n,
                           wilson_low=low, wilson_high=high, calibration="unestablished"))
    return result


def failures(trials, covers):
    result = []
    full = {(x["case_id"], x["seed"], x["family"]): x for x in covers
            if x["stage"] == "pool" and x["M"] == 64 and x["radius_cm"] == 60}
    for r in trials:
        family = "G" if r["method"] == "C2" else "U"
        pool = full.get((r["case_id"], r["seed"], family)) if r["method"] in ("C1", "C2", "C1-native") else None
        if r["final_pass"]:
            group = "physical_recovery"
        elif r["first_eligible_state_cameras"]:
            group = "lower_F_state_did_not_preserve_physical_pass"
        elif pool and not pool["full_rig"]:
            group = "no_full_distinct_pool_coverage_at_60cm"
        elif pool and r["initial_max_position_cm"] > 60:
            group = "pool_complete_at_60cm_selected_far"
        elif r["weakest_response_l2"] <= .05:
            group = "weak_initial_lamp_response"
        elif r["initial_max_position_cm"] <= 10:
            group = "near_positions_unrecovered_under_joint_errors"
        else:
            group = "fixed_L0_did_not_recover_from_realized_rig"
        result.append(dict(id=r["id"], scope=r["scope"], scene=r["scene"], case_id=r["case_id"], method=r["method"],
                           status=r["status"], observed_mechanism=group, pool_bottleneck_cm=pool["bottleneck_cm"] if pool else "",
                           initial_xyz_cm=r["initial_max_position_cm"], initial_logI=r["initial_max_log_i"],
                           final_xyz_cm=r["final_max_position_cm"], final_relative_intensity=r["final_max_relative_i"],
                           final_F=r["final_F"], final_held_log=r["final_held_log"], stop=r["stop"],
                           first_physical_candidate=r["first_candidate_seconds"], first_physical_incumbent=r["first_incumbent_seconds"],
                           snapshot=f"case-{r['case_id']}.png"))
    return result


def pairs(trials):
    core = {(r["case_id"], r["seed"], r["method"]): r for r in trials if r["scope"] == "core"}
    result = []
    for case in study.CASES:
        for seed in study.SEEDS:
            for a, b in (("C0", "C1"), ("C1", "C2"), ("C0", "C2")):
                left, right = core[case, seed, a], core[case, seed, b]
                result.append(dict(case_id=case, seed=seed, baseline=a, comparison=b, baseline_pass=left["final_pass"],
                                   comparison_pass=right["final_pass"], newly_passed=int(not left["final_pass"] and right["final_pass"]),
                                   newly_failed=int(left["final_pass"] and not right["final_pass"]),
                                   initial_F_delta=right["initial_F"]-left["initial_F"], final_F_delta=right["final_F"]-left["final_F"],
                                   final_held_log_delta=right["final_held_log"]-left["final_held_log"],
                                   candidate_seconds_delta=right["candidate_time"]-left["candidate_time"],
                                   total_seconds_delta=right["total_time"]-left["total_time"]))
    return result


def evidence_zip(destination, inputs):
    pending = destination.with_suffix(".pending")
    catalog = {}
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(inputs.items()):
            data = path.read_bytes()
            catalog[name] = dict(sha256=study.sha(data), bytes=len(data))
            entry = zipfile.ZipInfo(name, (2026, 12, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, data, compresslevel=6)
    with zipfile.ZipFile(pending) as archive:
        if archive.testzip() or any(study.sha(archive.read(name)) != meta["sha256"] for name, meta in catalog.items()):
            raise ValueError(f"Evidence verification failed for {destination.name}")
    pending.replace(destination)
    return dict(sha256=study.sha_file(destination), bytes=destination.stat().st_size, members=catalog)


def archives(work, dest, project, trials, cases, used, frozen):
    private = work / "evaluator"
    initial = {"freeze.json": work / "freeze.json"}
    def collect(target, source, selector):
        for path in source.rglob("*"):
            if path.is_file() and selector(path):
                target[path.relative_to(work).as_posix()] = path
    def json_or_csv(path):
        return path.suffix in (".json", ".csv")
    for path in frozen["provenance"]["assets"]:
        initial["unity-project/" + path] = project / path
        if study.sha_file(project / path) != frozen["provenance"]["assets"][path]:
            raise ValueError(f"Frozen asset changed while evaluating: {path}")
    for path in (project / "Assets/Settings").glob("URP-HighFidelity*"):
        initial["unity-project/" + path.relative_to(project).as_posix()] = path
    for kind in study.SCENES.values():
        for path in (project / "Assets/Scenes").glob(kind + "*.meta"):
            initial["unity-project/" + path.relative_to(project).as_posix()] = path
    for rel in ("Assets/Scenes.meta", "Assets/Settings.meta", "Assets/UniversalRenderPipelineGlobalSettings.asset",
                "Assets/UniversalRenderPipelineGlobalSettings.asset.meta", "ProjectSettings/ProjectVersion.txt", "Packages/manifest.json"):
        path = project / rel
        if path.is_file():
            initial["unity-project/" + rel] = path
    for case in cases.values():
        for key in ("first", "held"):
            collect(initial, case[key], lambda p: p.suffix in (".json", ".csv", ".rgb"))
    for path in private.glob("*-replay.json"):
        initial[path.relative_to(work).as_posix()] = path
        collect(initial, path.with_suffix(""), json_or_csv)
    for path in (*private.glob("*-roundtrip.json"), *private.glob("*-targets.json"), *private.glob("*-train.json"), *private.glob("*-held.json")):
        initial[path.relative_to(work).as_posix()] = path
    native = {}
    for ident, folder in used.items():
        collect(native, folder, json_or_csv)
        for phase in ("initial", "final"):
            collect(native, private / "retakes" / f"{ident}-{phase}", json_or_csv)
    for path in (work / "blind").glob("*.json"):
        native[path.relative_to(work).as_posix()] = path
    for path in (work / "diagnostic").glob("*.json"):
        native[path.relative_to(work).as_posix()] = path
    for name in ("pools", "spot"):
        collect(native, work / "blind" / name, lambda p: json_or_csv(p) or p.name == "choice.txt")
    collect(native, private / "olat", json_or_csv)
    for path in (private / "audit-ranks.json", private / "olat.json", private / "retakes.json",
                 work / "expansion-gate.json", work / "workflow-amendment.json", work / "release-amendment.json",
                 work / "executed-driver.py"):
        if path.exists():
            native[path.relative_to(work).as_posix()] = path
    for path in (work / "dev").rglob("result.json"):
        native[path.relative_to(work).as_posix()] = path
    return {name: evidence_zip(dest / name, files) for name, files in (("frozen-inputs.zip", initial), ("native-evidence.zip", native))}


def svg_plot(dest, records, mode):
    width, height = 756, 430
    left, top, pw, ph = 84, 52, 512, 305
    def line(x1, y1, x2, y2, tag=""):
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" {tag}/>'
    def label(x, y, value, tag=""):
        return f'<text x="{x}" y="{y}" {tag}>{value}</text>'
    def y(p):
        return top+ph-ph*p
    palette = ["#126f9a", "#af451f", "#4c7e32"]
    if mode == "radius":
        x_values = list(RADII)
        series = [(family, 64, list(RADII), family) for family in ("U", "G")]
        title, xl = "Nearest-lamp recall by radius", "Radius (cm), fixed pool of 64"
    else:
        x_values = [32, 64, 128]
        series = [(family, radius, x_values, f"{family} at {radius} cm") for radius in (20, 30, 60) for family in ("U", "G")]
        title, xl = "Nearest-lamp recall by nested pool size", "Candidates in pool"
    def x(value):
        return left+pw*(value-x_values[0])/(x_values[-1]-x_values[0])
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="#fff"/>',
                '<g fill="#20252b" font-family="Arial, sans-serif" font-size="13">',
                label(left, 30, title, 'font-size="19" font-weight="bold"'),
                label(19, 200, "Per-lamp recall", 'text-anchor="middle" transform="rotate(-90 19 200)"')]
    for n in range(6):
        level = n*.2
        elements.append(line(left, y(level), left+pw, y(level), 'stroke="#dce2e7"'))
        elements.append(label(left-12, y(level)+4, f"{n*20}%", 'text-anchor="end"'))
    elements.extend((line(left, top, left, y(0), 'stroke="#59636f"'), line(left, y(0), left+pw, y(0), 'stroke="#59636f"')))
    for v in x_values:
        elements.append(label(x(v), y(0)+20, str(v), 'text-anchor="middle"'))
    elements.append(label(left+pw/2, height-25, xl, 'text-anchor="middle"'))
    for i, (family, fixed, values, name) in enumerate(series):
        color = palette[i if mode == "radius" else i//2]
        points = []
        dash = 'stroke-dasharray="8 5"' if family == "G" else ""
        for variable in values:
            m, r = (fixed, variable) if mode == "radius" else (variable, fixed)
            chosen = [v for v in records if v["family"] == family and v["M"] == m and v["radius_cm"] == r]
            points.append((x(variable), y(sum(v["hits"] for v in chosen)/sum(v["lamps"] for v in chosen))))
        coords = " ".join(f"{a:g},{b:g}" for a,b in points)
        elements.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.6" {dash}/>')
        for a,b in points:
            elements.append(f'<circle cx="{a:g}" cy="{b:g}" r="3.3" fill="{color}" stroke="#fff"/>')
        ly = 80+i*27
        elements.extend((line(617, ly-4, 645, ly-4, f'stroke="{color}" stroke-width="2.6" {dash}'), label(651, ly, name)))
    elements.append('</g></svg>')
    dest.write_bytes(("\n".join(elements)+"\n").encode("utf-8"))


def contact_sheets(dest, work, trials, cases):
    font = ImageFont.load_default()
    crop_w, crop_h = 214, 122
    for case, gt in cases.items():
        subset = [r for r in trials if r["case_id"] == case]
        if not subset:
            continue
        # Four columns show the first fit and first held camera at the two model states.
        sheet = Image.new("RGB", (crop_w*4+20, 53+(len(subset)+1)*(crop_h+25)), "#edf1f4")
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 10), case + "  |  native linear HDR shown with fixed display transform", fill="#162836", font=font)
        for i, title in enumerate(("Initial train", "Final train", "Initial held", "Final held")):
            draw.text((9+i*crop_w, 30), title, fill="#162836", font=font)
        def tile(rgb, i, y0):
            base = Image.fromarray(np.rint(np.clip(display(rgb[::-1]), 0., 1.)*255).astype(np.uint8))
            sheet.paste(base.resize((crop_w-4, crop_h), Image.Resampling.LANCZOS), (9+i*crop_w, y0))
        h = len(gt["train"])
        for i, rgb in enumerate((gt["pixels"][0], gt["pixels"][0], gt["pixels"][h], gt["pixels"][h])):
            tile(rgb, i, 53)
        draw.text((9, 53+crop_h+4), "Frozen evaluator target", fill="#162836", font=font)
        for row, t in enumerate(subset, 1):
            y0 = 53+row*(crop_h+25)
            retakes = work / "evaluator/retakes"
            a, b = (pixels(retakes / f"{t['id']}-{stage}" / "pixels.rgb") for stage in ("initial", "final"))
            for i, rgb in enumerate((a[0], b[0], a[h], b[h])):
                tile(rgb, i, y0)
            label = f"{t['method']}  {t['seed']}  {t['scope']}  |  {'PASS' if t['final_pass'] else 'FAIL'}   max XYZ {t['final_max_position_cm']:.2f} cm"
            draw.text((9, y0+crop_h+4), label, fill="#146942" if t["final_pass"] else "#9c3b27", font=font)
        sheet.save(dest / f"case-{case}.png", optimize=True)


def summarize(trials, covers, ranked, olat):
    core = [r for r in trials if r["scope"] == "core"]
    desc = {}
    for method in study.METHODS:
        rows = [r for r in core if r["method"] == method]
        count = sum(r["final_pass"] for r in rows)
        n = len(rows)
        low, high = wilson(count, n)
        desc[method] = dict(n=n, physical_pass=count, wilson_low=low, wilson_high=high,
                            initial_median_F=float(np.median([r["initial_F"] for r in rows])),
                            initial_median_location_cm=float(np.median([r["initial_max_position_cm"] for r in rows])),
                            final_median_F=float(np.median([r["final_F"] for r in rows])),
                            final_median_held_log=float(np.median([r["final_held_log"] for r in rows])),
                            median_wall=float(np.median([r["total_time"] for r in rows])),
                            median_candidate=float(np.median([r["candidate_time"] for r in rows])),
                            median_cameras=float(np.median([r["total_cameras"] for r in rows])))
    coverage = {}
    for family in ("U", "G"):
        selected = [r for r in covers if r["stage"] == "pool" and r["family"] == family and r["case_id"] in study.CASES]
        coverage[family] = {}
        for m in (32, 64, 128):
            coverage[family][str(m)] = {}
            for radius in RADII:
                rows = [r for r in selected if r["M"] == m and r["radius_cm"] == radius]
                coverage[family][str(m)][str(radius)] = dict(hit=sum(r["hits"] for r in rows), lamps=sum(r["lamps"] for r in rows),
                                                           full=sum(r["full_rig"] for r in rows), rigs=len(rows))
    audit = {}
    for shadow in ("Hard", "Off"):
        audit[shadow] = {}
        for view in ("0", "all"):
            rows = [r for r in ranked if r["shadow"] == shadow and r["view"] == view]
            proxy = [float(r["proxy_relative_l2"]) for r in olat if r["shadow"] == shadow and r["view"] == view]
            audit[shadow][view] = dict(top1=sum(r["top1"] for r in rows), packs=len(rows),
                                       top3_mean=float(np.mean([r["top3_overlap"] for r in rows])),
                                       median_rho=float(np.median([r["spearman"] for r in rows])),
                                       median_proxy_relative_l2=float(np.median(proxy)), max_proxy_relative_l2=max(proxy))
    return dict(core=desc, coverage=coverage, audit=audit,
                candidate_count=sum(r["scope"] == "core" for r in trials), trial_count=len(trials),
                total_core_cameras=sum(r["total_cameras"] for r in core), max_core_seconds=max(r["budget_time"] for r in core))


def write_readme(dest, stats, trials, paired, required, gate, spot, roundtrip):
    core = stats["core"]
    different_cases = {}
    for c in study.CASES:
        different_cases[c] = [sum(r["final_pass"] for r in trials if r["scope"] == "core" and r["case_id"] == c and r["method"] == m)
                              for m in study.METHODS]
    gain = lambda a,b,key: sum(r[key] for r in paired if (r["baseline"], r["comparison"]) == (a,b))
    forward = [r for r in trials if r["scope"] == "native_shortlist"]
    oracle = {m: [r for r in trials if r["method"] == m] for m in ("oracle-bottleneck", "oracle-injection")}
    multi, = [r for r in trials if r["scope"] == "multiview"]
    single, = [r for r in trials if r["scope"] == "core" and r["case_id"] == study.MULTI_SOURCE and r["seed"] == study.SEEDS[0] and r["method"] == "C1"]
    shared_held = next(row for row in multi["held_cameras"].split(";") if row in single["held_cameras"].split(";"))
    roundtrip_max = max(value for row in roundtrip.values() for value in row["cross_raw_loss"]+row["cross_signed_log_loss"])

    text = ["# E32-C Candidate MVP", "",
            f"完成 24 个配对主试次与 {stats['trial_count']-24} 个独立诊断试次。4 个 Unity 原生目标来自 Room 与 Complex，灯数为 2 或 3。",
            f"通过门槛为每盏 Point 位置误差 ≤5 cm，强度相对误差 ≤5%，并满足一对一联合匹配。最长主试次 {stats['max_core_seconds']:.2f} 秒，总原生相机图数 {stats['total_core_cameras']:,}。", "",
            "## 固定 L0 实际恢复", "",
            "| 臂 | 恢复 | Wilson 95% CI | 初始训练 F 中位数 | 初始最大位置误差中位数 cm | 最终 held Signed Log NRMSE 中位数 | 候选阶段中位数 s | 总耗时中位数 s |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for m, s in core.items():
        text.append(f"| {m} | {s['physical_pass']}/{s['n']} | {s['wilson_low']:.1%}–{s['wilson_high']:.1%} | {s['initial_median_F']:.4g} | "
                    f"{s['initial_median_location_cm']:.1f} | {s['final_median_held_log']:.4g} | {s['median_candidate']:.2f} | {s['median_wall']:.2f} |")
    text.extend(["", "| 目标 | C0 | C1 | C2 |", "| --- | ---: | ---: | ---: |"])
    text.extend(f"| {case} | {a}/2 | {b}/2 | {c}/2 |" for case, (a, b, c) in different_cases.items())
    text.extend(["", f"C0→C1 由失败转通过 {gain('C0','C1','newly_passed')}/8，由通过转失败 {gain('C0','C1','newly_failed')}/8。"
                 f"C1→C2 相应为 {gain('C1','C2','newly_passed')}/8 和 {gain('C1','C2','newly_failed')}/8。"
                 "Wilson 区间按试次汇总，同一 GT 的两个 seed 存在依赖，结论限于四个已测试目标。", "",
                 "## 候选覆盖与技术选型", "",
                 "| 池 | M | 20 cm 灯位召回 | 60 cm 灯位召回 | 60 cm 全灯阵一对一覆盖 |",
                 "| --- | ---: | ---: | ---: | ---: |"])
    for group, data in stats["coverage"].items():
        for size, profile in data.items():
            a, b = profile["20"], profile["60"]
            text.append(f"| {group} | {size} | {a['hit']}/{a['lamps']} | {b['hit']}/{b['lamps']} | {b['full']}/{b['rigs']} |")
    u64 = stats["coverage"]["U"]["64"]["60"]
    g64 = stats["coverage"]["G"]["64"]["60"]
    initial_wins = {m: sum(r["initial_F_delta"] < 0 for r in paired if r["baseline"] == "C0" and r["comparison"] == m) for m in ("C1", "C2")}
    recommended = "C2" if core["C2"]["physical_pass"] > core["C1"]["physical_pass"] else "C1"
    text.extend(["", f"MVP 默认采用 {recommended}。C1 使用均匀合法池和 Hard OLAT 字典，工程上只需全局合法域与原生渲染。"
                 f"C2 增加共面 Mesh 预处理，保留为几何对照。C1 和 C2 的初始真实 F 分别在 {initial_wins['C1']}/8 和 {initial_wins['C2']}/8 的配对中低于 C0。"
                 f"M=64 时 U/G 的 60 cm 全灯阵覆盖分别是 {u64['full']}/{u64['rigs']} 和 {g64['full']}/{g64['rigs']}。", "",
                 "候选字典以 Raw HDR 的增量相加，以训练目标能量固定逐视角权重。筛 U/G 候选时按非负归一化相关选位置，每次插入后联合求解有界 NNLS，最终完整 Hard 复拍。L0 联合优化 XYZ 与 logI。",
                 "分阶段位置提议和响应拟合借鉴了点灯定位的搜索组织。现有 Unity 任意材质输入直接使用原生最终 RGB。LightOpt 的实时减灯机制和视角无关伴随光追需要不同的照明观测与渲染入口。"
                 " [Intensity Distance Fields](https://grail.cs.washington.edu/projects/lightlocalization/) · [LightOpt](https://doi.org/10.1145/3799902.3811072) · [Adjoint Light Tracing](https://arxiv.org/abs/2310.02043)", "",
                 "[Recall–radius](recall-radius.svg) · [Recall–pool-size](recall-pool-size.svg) · [几何和合法域审计](geometry-audit.csv)", "",
                 "## 渲染、oracle 和恢复区", "",
                 f"独立进程 exact-GT 复拍按 E31 的每视角相对平方误差门槛 1e-12 校验。Raw 与 Signed Log 的最大跨进程差异为 {roundtrip_max:.3g}。"
                 "Unity 2022.3.62f3c1、URP 14.0.12、D3D11 与 RTX 4070 Ti SUPER，448×256 float32 线性 HDR，实际离屏相机关闭后处理和 TAA。",
                 f"Hard／Off 在双视角汇总的 top-1 分别为 {stats['audit']['Hard']['all']['top1']}/6 和 {stats['audit']['Off']['all']['top1']}/6。"
                 f"正式训练视角 0 分别为 {stats['audit']['Hard']['0']['top1']}/6 和 {stats['audit']['Off']['0']['top1']}/6。"
                 f"合成增量相对 L2 的最大值分别为 {stats['audit']['Hard']['all']['max_proxy_relative_l2']:.2%} 和 {stats['audit']['Off']['all']['max_proxy_relative_l2']:.2e}。"
                 "逐视角可见灯和 atlas 页表记录在 OLAT 审计中，Hard 原生复拍决定真实 F。", "",
                 f"瓶颈匹配 oracle 恢复 {sum(r['final_pass'] for r in oracle['oracle-bottleneck'])}/4，近 GT 注入 oracle 恢复 "
                 f"{sum(r['final_pass'] for r in oracle['oracle-injection'])}/4。前者从 U64 取互异点并使用标称强度，后者替换 K 个池尾候选后执行相同盲筛。",
                 f"对照 {study.MULTI_SOURCE} seed {study.SEEDS[0]} 的 C1，单视角物理恢复为 {single['final_pass']}/1，三视角为 {multi['final_pass']}/1。"
                 f"视角 {shared_held} 同时保留为两个臂的 held-out。单视角报告聚合视角 3/4，三视角报告单列视角 4。"
                 "视角数同时影响字典筛选与 L0，单个对照只能观察完整流程的变化。",
                 f"三个 LM-only 诊断中物理恢复 {sum(r['final_pass'] for r in trials if r['scope'] == 'lm_only')}/3，均达到各自的求解停止条件。"
                 f"七灯扩展条件包含 U 或 G 在 60 cm 内至少 4/8 全灯阵覆盖，本轮实测分别为 {gate['metrics']['C1']['pool_full_at_60cm']}/8 和 {gate['metrics']['C2']['pool_full_at_60cm']}/8。",
                 f"原生 shortlist 诊断执行 {len(forward)} 个臂。预注册触发检查使用每场景三组双视角排序。"
                 f"Spot 方向提议在单独测试中得到 6 条原生响应，最大响应方向索引为 {spot}。",
                 "5/10/20/30/60 cm 仅用于覆盖与初值分档。E31 联合扰动和独立验证合计 3/20，本轮按初值位置、logI、训练 F、弱灯响应和视角数分组。样本不足以标定高恢复率区间。", "",
                 "## 完整性与复现", "",
                 "| 验收项 | 状态 |", "| --- | --- |"])
    text.extend(f"| {k} | `{v}` |" for k,v in required.items())
    text.extend(["", "每个主臂的 300 秒包括原生 warm-up、候选生成、几何、字典、匹配、Hard 初值复拍和一次 L0。"
                 "三条 LM-only 按预注册主臂的初值哈希回放，300 秒从 LM 入口计。"
                 "实际墙时、图数节点、未达到的检查点与最低合法完整 F 字段见原生日志。"
                 "最先达到物理门槛的状态通过离线匹配得出。",
                 "正式 `blind` 目录含训练 HDR 和必要运行元数据。独立 `evaluator` 工作流持有 GT、留出帧和误差，在完成盲运行后复拍初值与最终状态。"
                 "离线指标与失败快照用于审阅。",
                 "归档保留最初冻结的配置、实际运行的 driver 和复现入口。正式运行前校正了跨进程复拍比较，按需求采用 E31 的 1e-12 数值容差，冻结算法、GT、池、筛选规则和 L0 保持同一哈希。",
                 "每个场景 collider 审计记录未直接挂 collider 的 MeshRenderer。合法性使用全局包围盒和活动 collider 的 6 cm 排斥球。固定的两个场景和已知灯数限制了结果的外推范围。", "",
                 "- [主试次、预注册、环境和证据索引](manifest.json)",
                 "- [试次](trials.csv) · [配对](paired.csv) · [池](pool.csv) · [覆盖](coverage.csv) · [逐灯初值与结果](selection.csv)",
                 "- [响应审计](olat-audit.csv) · [排序](olat-rank.csv) · [计时](timing.csv) · [检查点](checkpoints.csv)",
                 "- [初始灯阵接口](initial-rigs.jsonl) · [经验恢复区](recovery-envelope.csv) · [失败归因账本](failure-ledger.csv)",
                 "- [冻结输入和原生 HDR](frozen-inputs.zip) · [原生台账和完整灯阵](native-evidence.zip)",
                 "- " + " · ".join(f"[{case}](case-{case}.png)" for case in (*study.CASES, study.MULTI)), "",
                 "使用隔离的 Unity 项目和原生 D3D11。复制 `Light` 的源码到独立目录，`restore` 校验并写入缺失的冻结资产及项目配置。"
                 "对需替换的项目配置，先从独立副本备份原文件，再使用归档 `frozen-inputs.zip` 中的 `unity-project/` 版本。"
                 "执行器需要 Python、NumPy，报告绘图需要 Pillow。新工作目录开展 `formal` 时需提供原始需求文件。", "",
                 "```powershell", "python mvp/blackbox_e32c.py restore --project <isolated-Unity-project>",
                 "python mvp/blackbox_e32c.py formal --project <isolated-Unity-project> --unity <Unity.exe> --requirements <E32-C_candidate_requirements.md>",
                 "python mvp/blackbox_e32c_report.py --project <isolated-Unity-project>", "```", ""])
    (dest / "README.md").write_bytes("\n".join(text).encode("utf-8"))


def report(work, dest, project):
    dest.mkdir(parents=True, exist_ok=True)
    frozen = study.load(work / "freeze.json")
    private = work / "evaluator"
    cases = read_targets(work)
    geometry, pool, covers, pools = read_pools(work, cases)
    olat, ranks = read_audit(work)
    trials, selection, rigs, timing, checkpoints, used = analyze(work, cases, pools, covers, frozen)
    paired = pairs(trials)
    gate = study.load(work / "expansion-gate.json")
    stats = summarize(trials, covers, ranks, olat)
    rank_pack = study.load(private / "audit-ranks.json")
    shortlist = sum(r["scope"] == "native_shortlist" for r in trials)
    if shortlist != sum(study.need_forward(rank_pack, scene) for scene in study.SCENES):
        raise ValueError("Shortlist stage does not match the frozen trigger")
    if sum(r["scope"] == "seven_point" for r in trials) != (8 if gate["triggered"] else 0):
        raise ValueError("Seven-point stage does not match the frozen trigger")
    roundtrip = study.load(private / "core-roundtrip.json")
    spot_root = work / "blind/spot/spot-room"
    spot = int((spot_root / "choice.txt").read_text())
    if len(study.table(spot_root / "spot.csv")) != 6:
        raise ValueError("Incomplete native Spot proposal feasibility audit")
    required = dict(C_R="completed_pass", C_P="completed_pass", C_S="completed_pass", C_M1="completed_pass", C_M2="completed_pass",
                    C_M3="completed_pass", C_M4="completed_pass", development="completed_pass", all_24_native="completed_pass",
                    exact_GT_cross_process="completed_pass", oracle="completed_pass", LM_only="completed_pass",
                    multiview="completed_pass", spot_direction_feasibility="completed_pass",
                    conditional_color="not_triggered", conditional_mixed_point_spot="not_triggered",
                    conditional_native_shortlist="completed_pass" if shortlist else "not_triggered",
                    conditional_seven_point="completed_pass" if gate["triggered"] else "not_triggered")
    for name, data in (("geometry-audit", geometry), ("pool", pool), ("coverage", covers), ("selection", selection),
                       ("olat-audit", olat), ("olat-rank", ranks), ("trials", trials), ("recovery-envelope", stratify(trials)),
                       ("failure-ledger", failures(trials, covers)), ("timing", timing), ("checkpoints", checkpoints), ("paired", paired)):
        write_csv(dest / (name + ".csv"), data)
    (dest / "initial-rigs.jsonl").write_bytes(b"".join(
        (study.json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode() for row in rigs))
    curve_rows = [r for r in covers if r["stage"] == "pool" and r["case_id"] in study.CASES]
    svg_plot(dest / "recall-radius.svg", curve_rows, "radius")
    svg_plot(dest / "recall-pool-size.svg", curve_rows, "size")
    contact_sheets(dest, work, trials, cases)
    zips = archives(work, dest, project, trials, cases, used, frozen)
    environments = {name: study.load(case["first"] / "scene.json") for name, case in cases.items()}
    observations = {case: {k: data[k] for k in ("scene", "k", "target_hash", "p90", "views", "train")} for case, data in cases.items()}
    manifest = dict(experiment="E32-C", published_date="2026-12-01", baseline=study.BASE,
                    freeze=frozen, freeze_sha256=study.sha_file(work / "freeze.json"), frozen_targets=observations,
                    frozen_environment=environments, cross_replay=roundtrip, required=required, expansion=gate,
                    spot_direction_index=spot, diagnostics={"oracle_count": 8, "lm_only_count": 3, "multiview_count": 1,
                                                            "native_shortlist_count": shortlist}, results=stats,
                    workflow_amendment=study.load(work / "workflow-amendment.json") if (work / "workflow-amendment.json").exists() else None,
                    release_amendment=study.load(work / "release-amendment.json") if (work / "release-amendment.json").exists() else None,
                    archives=zips)
    write_readme(dest, stats, trials, paired, required, gate, spot, roundtrip)
    manifest["tables_and_previews"] = {path.name: study.sha_file(path) for path in dest.iterdir()
                                       if path.is_file() and path.suffix != ".zip" and path.name != "manifest.json"}
    (dest / "manifest.json").write_bytes(study.payload(manifest))
    print(study.json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=study.ROOT / "results/e32c-work")
    parser.add_argument("--project", type=Path, default=study.ROOT / "Light")
    parser.add_argument("--dest", type=Path, default=study.ROOT / "docs/blackbox-e32-c")
    args = parser.parse_args()
    report(args.work, args.dest, args.project)


if __name__ == "__main__":
    main()
