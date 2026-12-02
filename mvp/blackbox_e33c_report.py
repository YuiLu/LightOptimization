"""Join the blind native receipts to evaluator-only GT and independent views."""

from collections import defaultdict
import itertools
import json
import math
import shutil
import struct
import zipfile

import numpy as np
from PIL import Image, ImageDraw

import blackbox_e32c as e32
from blackbox_e32c_metrics import errors, rig_hash, xyz
from blackbox_e32c_report import display, fidelity, pixels, write_csv
import blackbox_e33c as plan
from blackbox_e33c_audit import coverage, from_xyzI, rig_fields, search_locality, targeted
from blackbox_e33c_stages import points, registry, result_for, trial_dir, truth_for


def source_dir(args, case, held=False):
    if case in e32.CASES:
        return args.work / "reference/evaluator" / ("core-held" if held else "core-train") / case
    stage = "E-targets" if case in plan.INDEPENDENT else "E-seven-targets"
    return args.work / "evaluator" / (stage + "-held" if held else stage) / case


def run_retakes(args, records):
    batches = defaultdict(list)
    for rec in records:
        result = result_for(args, rec)
        if result is None:
            continue
        t = rec["task"]
        batch = "retakes-seven" if rec["scope"] == "E7" else "retakes"
        for stage in ("initial", "final"):
            rig = result[stage]
            if rig_hash(rig) != result[f"{stage}_hash"]:
                raise ValueError(f"Native {stage} f32 pose hash drift for {t['id']}")
            batches[batch].append(e32.task(f"{t['id']}-{stage}", rec["case"], t["scene"], t["k"], (*t["views"], 3, 4), rig=rig))
    outputs = {}
    for batch, jobs in batches.items():
        out = e32.call(args, args.work / "evaluator", batch, "capture", jobs)
        outputs.update({job["id"]: out / job["id"] for job in jobs})
    return outputs


def fidelity_receipt(args, record, native, result, stage):
    t, case = record["task"], record["case"]
    train = pixels(args.work / "blind/targets" / (t["case_id"] + ".rgb"), t["target_hash"])
    hold_src = source_dir(args, case, held=True)
    hold_info = e32.load(hold_src / "render.json")
    hold = pixels(hold_src / "pixels.rgb", hold_info["target_hash"])
    receipt = e32.load(native / "render.json")
    frame = pixels(native / "pixels.rgb", receipt["target_hash"])
    camera = e32.load(native / "scene.json")["camera_ids"]
    train_src = args.work / "evaluator/D-targets" / case if len(train) == 3 else source_dir(args, case)
    if camera[:len(train)] != e32.load(train_src / "scene.json")["camera_ids"]:
        raise ValueError(f"Training camera matrices differ in {t['id']}")
    if camera[len(train):] != e32.load(hold_src / "scene.json")["camera_ids"]:
        raise ValueError(f"Held-out camera matrices differ in {t['id']}")
    scores = fidelity(np.concatenate((train, hold)), frame, result["log_p90"])
    fields = {}
    for mode, values in scores.items():
        fields[f"{stage}_train_{mode}_NRMSE"] = float(np.sqrt(np.mean(values[:len(train)] ** 2)))
        fields[f"{stage}_held_{mode}_NRMSE"] = float(np.sqrt(np.mean(values[len(train):] ** 2)))
        fields[f"{stage}_held_v3_{mode}_NRMSE"] = float(values[-2])
        fields[f"{stage}_held_v4_{mode}_NRMSE"] = float(values[-1])
    fields[f"{stage}_retake_F_delta"] = abs(fields[f"{stage}_train_log_NRMSE"] ** 2 - result[f"{stage}_F"])
    fields[f"{stage}_offline_seconds"] = receipt["seconds"]
    fields[f"{stage}_offline_cameras"] = receipt["cameras"]
    fields[f"{stage}_retake_hash"] = receipt["target_hash"]
    if t.get("fixed_scale"):
        scales = e32.load(args.work / "D-scales.json")
        normal = scales[case]["v012" if len(train) == 3 else "v0"]
        v = fidelity(train, frame[:len(train)], normal)["log"]
        fields[f"{stage}_train_original_P90_F"] = float(np.mean(v ** 2))
    return fields


def states_and_budgets(folder, result, gt):
    states = e32.table(folder / "scores.csv")
    draws = e32.table(folder / "draws.csv")
    if sum(int(r["group_cameras"]) for r in draws) != result["total_cameras"]:
        raise ValueError(f"Render count ledger changed in {folder}")
    if sum(r["stage"] == "lm_initial" for r in states) != 1 and result["stop"] != "wall_clock":
        raise ValueError(f"Expected one frozen L0 entry in {folder}")
    chosen = {}
    for state in states:
        rig = from_xyzI(state["rig_xyzI"])
        if "initial" in state["stage"] and state["stage"] not in chosen:
            chosen[state["stage"]] = (state, rig)
        if errors(gt, rig)["passed"]:
            chosen.setdefault("first_any", (state, rig))
            if state["new_incumbent"] == "1":
                chosen.setdefault("first_incumbent", (state, rig))
    fields = {}
    for key in ("first_any", "first_incumbent"):
        state = chosen.get(key, ({}, []))[0]
        fields.update({f"{key}_seconds": state.get("elapsed_s", "NA"), f"{key}_cameras": state.get("cameras", "NA"),
                       f"{key}_stage": state.get("stage", "NA")})
    result_rows = []
    for axis, bounds, key in (("time", (60, 120, 180, 240, 300), "elapsed_s"), ("images", (4725, 9450, 14175), "cameras")):
        for bound in bounds:
            reached = (result["total_time"] if axis == "time" else result["total_cameras"]) >= bound
            eligible = [r for r in states if r["new_incumbent"] == "1" and float(r[key]) <= bound] if reached else []
            observed = [r for r in draws if float(r[key]) <= bound] if reached else []
            row = dict(id=result["id"], axis=axis, threshold=bound, reached=int(reached),
                       F=float(eligible[-1]["F"]) if eligible else "NA", actual_cameras=observed[-1]["cameras"] if observed else "NA",
                       physical_pass=int(errors(gt, from_xyzI(eligible[-1]["rig_xyzI"]))["passed"]) if eligible else "NA")
            result_rows.append(row)
    first = chosen.get("lm_initial")
    if first:
        fields["first_native_lm_hash"] = rig_hash(first[1])
        values = [z for lamp in first[1] for z in (*xyz(lamp), lamp["intensity"])]
        fields["first_native_lm_xyzI_f32le_hex"] = struct.pack(f"<{len(values)}f", *values).hex()
        fields["first_native_lm_F"] = float(first[0]["F"])
    return fields, result_rows


def extend_csv(dest, path, tags):
    if path.is_file():
        dest.extend({**tags, **{("event_" + key if key in tags else key): value for key, value in row.items()}}
                    for row in e32.table(path))


def collect(args, records, retakes):
    tables = defaultdict(list)
    initials = []
    for r in records:
        t, case, scope = r["task"], r["case"], r["scope"]
        ident = t["id"]
        folder = trial_dir(args, r)
        gt = truth_for(args, case)
        raw = result_for(args, r)
        tags = dict(id=ident, case=case, scope=scope, generator=t["generator"], selector=t["selector"], method=t["method"], seed=t["seed"])
        status = dict(**tags, stage=r["stage"], target_hash=t["target_hash"], budget_s=300, requested_queries=t["pool_size"],
                      view_ids=";".join(map(str, t["views"])), lm_runs=0)
        if raw is None and not (folder / "limited.csv").is_file():
            status["status"] = "code_error" if (folder / "error.txt").is_file() else "missing"
            tables["manifest-status"].append(status)
            continue
        pool = e32.table(folder / "online-pool.csv")
        coords = points(pool)
        if raw and len(pool) != t["pool_size"]:
            raise ValueError(f"Unexpected acquired dictionary size in {ident}")
        if len(coords) != len(set(coords)) or any(math.dist(a, b) < .05 - 1e-7 for i, a in enumerate(coords) for b in coords[:i]):
            raise ValueError(f"Separation invariant failed in {ident}")
        status["queried"] = len(coords)
        metrics = list(coverage(gt, coords, dict(**tags, window="full"))) if len(coords) >= t["k"] else []
        tables["coverage"].extend(metrics)
        for name in ("selection-audit", "selection-branches", "proposal-trace", "graph-frontier", "octree-cells"):
            extra = dict(tags)
            if name == "selection-branches":
                extra["arm"] = extra.pop("method")
            extend_csv(tables[name], folder / (name + ".csv"), extra)
        if coords:
            tables["search-locality-audit"].extend(search_locality(r, folder, gt, pool))
        memory = e32.table(folder / "memory.csv")
        mem = dict(**tags, samples=len(memory))
        for m in ("cpu_working_bytes", "cpu_private_bytes", "managed_bytes", "unity_allocated_bytes", "unity_graphics_driver_bytes"):
            values = [int(row[m]) for row in memory]
            mem[m + "_peak"] = max(values) if max(values) > 0 else "NA"
            mem[m + "_start"] = values[0] if values[0] > 0 else "NA"
        for g in ("gc0", "gc1", "gc2", "thread_allocated_bytes"):
            mem[g + "_delta"] = int(memory[-1][g]) - int(memory[0][g]) if int(memory[0][g]) >= 0 else "NA"
        tables["memory"].append(mem)
        tm = e32.table(folder / "candidate-timing.csv")[0]
        extra_timing = {}
        for name, prefix in (("graph-stats.csv", "graph_"), ("octree-stats.csv", "octree_"), ("offline-timing.csv", "offline_audit_")):
            if (folder / name).exists():
                extra_timing.update({prefix + key: value for key, value in e32.table(folder / name)[0].items()})
        if raw is None:
            limited = e32.table(folder / "limited.csv")[0]
            tables["timing"].append(dict(**tags, **tm, **extra_timing, total_s=limited["elapsed_s"], total_cameras=limited["cameras"]))
            tables["manifest-status"].append(dict(**status, status="budget_before_l0", stop=limited["stop"]))
            tables["failure-ledger"].append(dict(**tags, evidence="candidate_budget_cutoff", status="budget_before_l0"))
            continue
        cams = e32.load(folder / "scene.json")
        camera_hash = e32.sha(e32.payload(cams["camera_ids"]))
        state_fields, checkpoints = states_and_budgets(folder, raw, gt)
        tables["wall-query-checkpoints"].extend(checkpoints)
        audit = {}
        for stage in ("initial", "final"):
            receipt = retakes[f"{ident}-{stage}"]
            audit.update(fidelity_receipt(args, r, receipt, raw, stage))
        if any(audit[f"{stage}_retake_F_delta"] > 2e-6 for stage in ("initial", "final")):
            raise ValueError(f"Native train re-evaluation changed objective in {ident}")
        trial = dict(**tags, k=t["k"], scene=t["scene"], queried=len(pool), target_hash=t["target_hash"], scene_hash=raw["scene_hash"],
                     camera_hash=camera_hash, initial_hash=raw["initial_hash"], final_hash=raw["final_hash"],
                     best_phase=raw["best_phase"], stop=raw["stop"], train_views=status["view_ids"],
                     candidate_views=";".join(map(str, t.get("candidate_views", t["views"]))),
                     initial_F=raw["initial_F"], final_F=raw["final_F"], initial_sqrt_F=math.sqrt(raw["initial_F"]),
                     final_sqrt_F=math.sqrt(raw["final_F"]), raw_proxy_F=raw["proxy_loss"], P90=raw["log_p90"],
                     total_s=raw["total_time"], candidate_s=raw["candidate_time"], lm_s=raw["lm_time"],
                     total_cameras=raw["total_cameras"], candidate_cameras=raw["candidate_cameras"], lm_cameras=raw["lm_cameras"],
                     weakest_column_l2=raw["weakest_initial_response"], **state_fields, **audit)
        trial.update(rig_fields(gt, raw["initial"], "initial_"))
        trial.update(rig_fields(gt, raw["final"], "final_"))
        b60 = next(m for m in metrics if m["radius_cm"] == 60)
        trial.update(pool_bottleneck_position_cm=b60["bottleneck_position_cm"], pool_match_60=b60["match_count"], pool_full_60=b60["full_rig"])
        q = e32.table(folder / "query-checkpoints.csv")
        sel = e32.table(folder / "selection-branches.csv")
        kept = [item for item in sel if item["kept"] == "True" and int(item["depth"]) == t["k"]]
        leaf = next((row for row in kept if row["method"].endswith("-finalist")), kept[0])
        trial["proxy_signed_log_F"] = float(leaf["mapped_proxy_F"])
        actual_selected = e32.table(folder / "selected.csv")
        trial["selected_ids"] = ";".join(row["index"] for row in actual_selected)
        status.update(lm_runs=int("first_native_lm_hash" in trial), stop=raw["stop"],
                      status="budget_with_incumbent" if raw["stop"] == "wall_clock" else ("physical_pass" if trial["final_pass_physical"] else "physical_fail"))
        tables["manifest-status"].append(status)
        tables["timing"].append(dict(**tags, **tm, **extra_timing, total_s=trial["total_s"], candidate_s=trial["candidate_s"],
            setup_s=raw["setup_time"], lm_s=trial["lm_s"], native_render_s=raw["render_time"], native_readback_s=raw["readback_time"],
            cpu_gram_s=raw["cpu_gram_time"], gpu_columns_s=raw["gpu_column_time"], total_cameras=trial["total_cameras"],
            candidate_cameras=trial["candidate_cameras"], lm_cameras=trial["lm_cameras"], setup_cameras=raw["setup_cameras"],
            final_and_initial_evaluator_s=audit["initial_offline_seconds"] + audit["final_offline_seconds"],
            final_and_initial_evaluator_cameras=audit["initial_offline_cameras"] + audit["final_offline_cameras"]))
        tables["trials"].append(trial)
        if scope == "D":
            scales = e32.load(args.work / "D-scales.json")[case]
            tables["view-factorial"].append(dict(**trial, native_v0_P90=scales["v0"], native_v012_P90=scales["v012"]))

        for checkpoint in q:
            n = int(checkpoint["query"])
            tag = dict(**tags, query=n, available=int(checkpoint["available"] == "True"))
            if not tag["available"]:
                tables["coverage-vs-budget"].append(dict(**tag, cameras="NA", seconds="NA"))
                continue
            p = pool[n - 1]
            tag.update(cameras=int(p["cameras"]), seconds=float(p["seconds"]))
            fit = rig_fields(gt, from_xyzI(checkpoint["rig_xyzI"]), "selected_")
            delta = None
            if n > 64:
                prev = next((x for x in q if int(x["query"]) == n - 64 and x["available"] == "True"), None)
                if prev:
                    delta = rig_fields(gt, from_xyzI(prev["rig_xyzI"]), "selected_")
            old_cover = {r["radius_cm"]: r for r in coverage(gt, coords[:n-64], {})} if 64 < n <= 256 else {}
            for m in coverage(gt, coords[:n], tag):
                previous = old_cover.get(m["radius_cm"])
                tables["coverage-vs-budget"].append(dict(**m, **fit, S0_ids=checkpoint["ids"],
                    S0_raw_proxy_F=float(checkpoint["raw_proxy"]), S0_signed_log_proxy_F=float(checkpoint["mapped_proxy_F"]),
                    max_selected_cosine=float(checkpoint["max_selected_cosine"]),
                    newly_matched_vs_prev64=m["match_count"] - previous["match_count"] if previous else "NA",
                    selected_position_cm_improvement_vs_prev64=delta["selected_Hungarian_max_position_cm"] - fit["selected_Hungarian_max_position_cm"] if delta else "NA"))
        if not trial["final_pass_physical"]:
            evidence = []
            if not trial["pool_full_60"]:
                evidence.append("pool_incomplete_within_60cm")
            if trial["initial_bottleneck_position_cm"] > trial["pool_bottleneck_position_cm"] + 1e-4:
                evidence.append("selected_rig_more_distant_than_pool_bottleneck")
            if trial["initial_max_relative_intensity"] > .05:
                evidence.append("initial_intensity_error")
            if abs(trial["proxy_signed_log_F"] - trial["initial_F"]) > .001:
                evidence.append("OLAT_native_F_discrepancy_gt_0.001")
            if trial["final_train_log_NRMSE"] <= .02 and trial["final_held_log_NRMSE"] > 2 * trial["final_train_log_NRMSE"]:
                evidence.append("small_train_residual_and_held_out_gap")
            evidence.append("fixed_L0_did_not_meet_joint_gate")
            tables["failure-ledger"].append(dict(**tags, evidence=";".join(evidence), status=status["status"],
                pool_bottleneck_position_cm=trial["pool_bottleneck_position_cm"], initial_bottleneck_position_cm=trial["initial_bottleneck_position_cm"],
                final_bottleneck_position_cm=trial["final_bottleneck_position_cm"], stop=raw["stop"]))
        rig = raw["initial"]
        pose = np.asarray([[*xyz(lamp), lamp["intensity"]] for lamp in rig], dtype="<f4")
        chosen_views = [cam for ident_view in t["views"] for cam in cams["camera_ids"] if cam["id"] == ident_view]
        first_native = {key: state_fields.get("first_native_lm_" + key) for key in ("hash", "xyzI_f32le_hex", "F")}
        initials.append(dict(**tags, case_id=t["case_id"], scene_hash=raw["scene_hash"], target_hash=t["target_hash"],
            camera_ids=t["views"], native_camera_matrices=chosen_views, pool_seed=t["seed"], lamp_count=t["k"], lamp_type="Point",
            candidate_method=t["method"], group="view_factorial" if scope == "D" else "ranked_candidate",
            camera_counts=[raw["setup_cameras"], raw["candidate_cameras"], raw["lm_cameras"]],
            setup_time=raw["setup_time"], candidate_time=raw["candidate_time"], lm_time=raw["lm_time"],
            source_receipt=dict(path_in_native_evidence=ident, result_json_sha256=e32.sha_file(folder / "result.json"),
                                scores_csv_sha256=e32.sha_file(folder / "scores.csv")),
            selected_pool_indices=[int(row["index"]) for row in actual_selected], log_p90=raw["log_p90"],
            rig_native_parameters=rig, initial_hash=rig_hash(rig), initial_train_F=raw["initial_F"], initial_xyzI_f32le_hex=pose.tobytes().hex(),
            first_native_lm_evaluation=dict(rig_hash=first_native["hash"], xyzI_f32le_hex=first_native["xyzI_f32le_hex"], F=first_native["F"])))
    return tables, initials


def density_tables(args):
    output, volumes, collider_data, geometry = [], [], [], []
    old = e32.table(plan.HISTORY / "pool.csv")
    for cases, seeds, folder in ((e32.CASES, e32.SEEDS, "A-density"), (plan.INDEPENDENT, plan.E_SEEDS, "E-density")):
        for case, seed in itertools.product(cases, seeds):
            scene, _, _, _ = cases[case]
            source = args.work / "evaluator" / folder / f"{scene}-{seed}"
            gt = truth_for(args, case)
            pools = {f: e32.table(source / (f + ".csv")) for f in ("U", "H")}
            if folder == "A-density":
                pools["G"] = [r for r in old if r["scene"] == scene and int(r["seed"]) == seed and r["family"] == "G"]
            for family, pool in pools.items():
                xyzs = points(pool)
                for size in (plan.SIZES if family != "G" else (64, 128)):
                    last = pool[size - 1]
                    attempts = int(last["cumulative_proposals"])
                    tags = dict(case=case, scene=scene, seed=seed, family=family, M=size, independent=int(folder == "E-density"),
                                trials=attempts, rejected=attempts - size, rejection_rate=(attempts - size) / attempts,
                                collider_or_bounds=int(last["cumulative_bound_or_collider"]), duplicate=int(last["cumulative_duplicate"]),
                                generation_elapsed_s=float(last["cumulative_seconds"]) - (float(pool[0]["cumulative_seconds"]) if family != "G" else 0))
                    output.extend(coverage(gt, xyzs[:size], tags))
    for scene in e32.SCENES:
        source = args.work / "evaluator/A-density" / f"{scene}-{e32.SEEDS[0]}"
        extend_csv(volumes, source / "volume.csv", {"scene": scene})
        extend_csv(collider_data, source / "mesh-colliders.csv", {"scene": scene})
        extend_csv(geometry, source / "geometry.csv", {"scene": scene})
    return output, volumes, collider_data, geometry


def paired_tables(trials):
    base = {(r["case"], r["seed"]): r for r in trials if r["method"] == "U64" and r["scope"] in ("A", "E", "E7")}
    uniform = {(r["case"], r["seed"]): r for r in trials if r["method"] == "G0" and r["scope"] in ("A", "E")}
    output = []
    for row in trials:
        if row["scope"] not in ("A", "B", "C", "B-ablation", "E", "E7"):
            continue
        key = row["case"], row["seed"]
        for label, candidate in (("C1-U64", base.get(key)), ("U256-S0", uniform.get(key))):
            if not candidate or row["id"] == candidate["id"]:
                continue
            a, b = candidate["final_pass_physical"], row["final_pass_physical"]
            output.append(dict(case=key[0], seed=key[1], scope=row["scope"], baseline=label, baseline_id=candidate["id"],
                               arm=row["method"], id=row["id"], baseline_pass=a, arm_pass=b, new_pass=int(b > a), new_fail=int(a > b),
                               pool_bottleneck_cm_delta=row["pool_bottleneck_position_cm"] - candidate["pool_bottleneck_position_cm"],
                               init_rig_bottleneck_cm_delta=row["initial_bottleneck_position_cm"] - candidate["initial_bottleneck_position_cm"],
                               initial_F_delta=row["initial_F"] - candidate["initial_F"], time_delta_s=row["total_s"] - candidate["total_s"],
                               camera_count_delta=row["total_cameras"] - candidate["total_cameras"]))
    return output


def clustered_interval(means):
    values = np.asarray(means)
    distributions = [np.mean(values[list(draw)]) for draw in itertools.product(range(len(values)), repeat=len(values))]
    return tuple(map(float, np.percentile(distributions, (2.5, 97.5))))


def summaries(paired, trials):
    clusters = defaultdict(lambda: defaultdict(list))
    for row in paired:
        group = (row["scope"], row["baseline"], row["arm"])
        clusters[group][row["case"]].append(row)
    pair_summary = []
    for (scope, baseline, arm), cases in clusters.items():
        groups = list(cases.values())
        obs = sum(groups, [])
        diffs = np.asarray([np.mean([r["arm_pass"] - r["baseline_pass"] for r in g]) for g in groups])
        lo, hi = clustered_interval(diffs)
        pair_summary.append(dict(scope=scope, baseline=baseline, arm=arm, pairs=len(obs), GT=len(groups),
            new_pass=sum(r["new_pass"] for r in obs), new_fail=sum(r["new_fail"] for r in obs),
            GT_with_new_pass=sum(any(r["new_pass"] for r in g) for g in groups), gt_cluster_delta=float(diffs.mean()),
            cluster_resampling_percentile_2_5=float(lo), cluster_resampling_percentile_97_5=float(hi)))
    envelope = defaultdict(list)
    limits = (20, 60, 100, 200, 400, float("inf"))
    for t in trials:
        if t["scope"] not in ("A", "B", "C", "E"):
            continue
        p = next(c for c in limits if t["initial_bottleneck_position_cm"] <= c)
        intensity = next(c for c in (.05, .2, .5, 1, float("inf")) if t["initial_max_relative_intensity"] <= c)
        envelope[t["scope"] if t["scope"] == "E" else "development", p, intensity].append(t)
    bins = []
    for (scope, pos, intensity), group in sorted(envelope.items()):
        groups = {name: [t["final_pass_physical"] for t in group if t["case"] == name] for name in sorted({t["case"] for t in group})}
        lo, hi = clustered_interval([np.mean(g) for g in groups.values()])
        bins.append(dict(scope=scope, position_bin_upper_cm=pos, max_hungarian_relative_I_bin_upper=intensity,
                         trials=len(group), GT=len(groups), successes=sum(sum(g) for g in groups.values()),
                         successes_by_GT=";".join(f"{case}={sum(g)}/{len(g)}" for case, g in groups.items()),
                         clustered_pass_lo=lo, clustered_pass_hi=hi, trial_ids=";".join(t["id"] for t in group)))
    return pair_summary, bins


def reference_budgets(rows):
    checkpoints = defaultdict(list)
    for r in rows:
        if r["scope"] in ("A", "C") and r.get("radius_cm") == 60 and r["available"]:
            checkpoints[r["case"], r["seed"], r["method"]].append(r)
    output = []
    for case, seed in plan.GROUPS:
        for baseline, m in (("G0", 256), ("U512", 512)):
            ref = next(r for r in checkpoints[case, seed, baseline] if r["query"] == m)
            for method in ("G0", "G1", "G2", "G3", "G4"):
                for endpoint in ("pool_coverage", "selected_quality"):
                    matched = []
                    for c in checkpoints[case, seed, method]:
                        if endpoint == "pool_coverage":
                            ok = c["match_count"] >= ref["match_count"] and c["bottleneck_position_cm"] <= ref["bottleneck_position_cm"] + 1e-6
                        else:
                            ok = (c["selected_bottleneck_position_cm"] <= ref["selected_bottleneck_position_cm"] + 1e-6 and
                                  c["selected_max_relative_intensity"] <= ref["selected_max_relative_intensity"] + 1e-6)
                        if ok:
                            matched.append(c)
                    found = min(matched, key=lambda r: r["query"]) if matched else {}
                    output.append(dict(case=case, seed=seed, method=method, reference=baseline, endpoint=endpoint,
                                       reference_query=m, reference_seconds=ref["seconds"], reference_cameras=ref["cameras"],
                                       reached_query=found.get("query", "NA"), reached_seconds=found.get("seconds", "NA"), reached_cameras=found.get("cameras", "NA")))
    return output


def contact_sheet(args, retakes, trials):
    good = next((t for t in trials if t["scope"] == "E" and t["final_pass_physical"]), None)
    if good is None:
        good = next(t for t in trials if t["id"] == "room-near2-1109-U64")
    hard = next(t for t in trials if t["id"] == "complex-near3-2903-U64")
    width, height = 223, 127
    sheet = Image.new("RGB", (6 * width + 24, 2 * (height + 28) + 48), "#f1f4f5")
    draw = ImageDraw.Draw(sheet)
    for i, title in enumerate(("Target train v0", "Initial train v0", "Final train v0", "Target held v3", "Initial held v3", "Final held v3")):
        draw.text((12 + width * i, 12), title, fill="#102b39")
    for row, t in enumerate((good, hard)):
        index = len(t["train_views"].split(";"))
        gt = pixels(source_dir(args, t["case"]) / "pixels.rgb")[0]
        held = pixels(source_dir(args, t["case"], True) / "pixels.rgb")[0]
        a, b = [pixels(retakes[t["id"] + "-" + stage] / "pixels.rgb") for stage in ("initial", "final")]
        y = 34 + (height + 28) * row
        for i, rgb in enumerate((gt, a[0], b[0], held, a[index], b[index])):
            mapped = (np.clip(display(rgb[::-1]), 0, 1) * 255).round().astype("uint8")
            image = Image.fromarray(mapped).resize((width - 6, height), Image.Resampling.LANCZOS)
            sheet.paste(image, (12 + width * i, y))
        desc = f"{t['id']}   {'PASS' if t['final_pass_physical'] else 'FAIL'}   final XYZ max {t['final_Hungarian_max_position_cm']:.2f} cm"
        draw.text((12, y + height + 5), desc, fill="#102b39")
    sheet.save(args.report / "native-train-held.png", optimize=True)


def zip_files(path, files):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for name, source in sorted(files.items()):
            archive.write(source, name)


def write_json(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_bytes(e32.payload(data))
    pending.replace(path)


def handoff(args, initials, records):
    out = args.report
    ledger = out / "initial-rigs.jsonl"
    reference = e32.provenance(args.project)
    with ledger.open("w", encoding="utf-8", newline="\n") as stream:
        for entry in initials:
            entry["backend_hash"] = reference["backend_hash"]
            stream.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
    work = args.work / "blind"
    sealed = {
        "schema": "lightoptimization.e33c-handoff.v1", "frozen_E31_commit": e32.BASE,
        "candidate_commit_reference": plan.MAIN, "source_c32": plan.SOURCE, "optimization_commit_reference": plan.OPTIMIZATION,
        "backend": reference["e31_backend_hash"], "native_backend_and_adapter": reference["backend_hash"],
        "frozen_C_backend_sha256": reference["backend_hash"], "application_scene_hashes": e32.SCENE_HASHES,
        "rig_hash_encoding": "ordered little-endian float32 world XYZ, Unity Light.intensity",
        "resolution": [448, 256], "targets": {}, "cases": {}, "initial_rig_count": len(initials), "Unity_white_Point_range": 9,
        "range_collider_m": .06, "intensity_bounds": [.055, 9], "target_files":"linear RGB f32le, views concatenated in recorded order, Unity pixel order",
        "reference_budget": {"c_wall_seconds": 300, "o_lm_only_seconds": 300},
        "asset_hashes": reference["assets"], "scene_restore_archive": "docs/blackbox-e32-c/frozen-inputs.zip",
    }
    replay = []
    by_id = {rec["task"]["id"]: rec for rec in records}
    for r in initials:
        case = r["case_id"]
        camera = r["native_camera_matrices"]
        expected = e32.sha_file(work / "targets" / f"{case}.rgb")
        identity = dict(sha256=expected, camera_matrices=camera, scene_hash=r["scene_hash"])
        if expected != r["target_hash"] or (case in sealed["targets"] and sealed["targets"][case] != identity):
            raise ValueError(f"Handoff target identity differs for {case}")
        sealed["targets"][case] = identity
        record = by_id[r["id"]]
        t = record["task"]
        scene_receipt = e32.load(trial_dir(args, record) / "scene.json")
        scene_receipt["camera_ids"] = camera
        sealed["cases"][case] = dict(scene=t["scene"], k=t["k"], train_views=t["views"], log_p90=r["log_p90"],
                                     target_hash=expected, native_scene_receipt=scene_receipt)
        replay.append({**{k: t[k] for k in ("id", "case_id", "scene", "scene_hash", "k", "seed", "views", "target_hash")},
                       "method": "lm-only", "rig": r["rig_native_parameters"], **({"fixed_scale": t["fixed_scale"]} if t.get("fixed_scale") else {})})
    write_json(args.work / "l0-replay.json", {"role": "run", "tasks": replay})
    blind = {f"targets/{key}.rgb": work / "targets" / f"{key}.rgb" for key in sealed["targets"]}
    blind.update({"candidate-starts.jsonl": ledger, "l0-replay.json": args.work / "l0-replay.json"})
    sealed["members_sha256"] = {name: e32.sha_file(source) for name, source in blind.items()}
    write_json(out / "handoff-manifest.json", sealed)
    blind["manifest.json"] = out / "handoff-manifest.json"
    evaluator = {}
    offline = {"schema": "lightoptimization.e33c-evaluator.v1", "blind_manifest_sha256": e32.sha_file(blind["manifest.json"]), "cases": {}}
    for case in sorted({r["case"] for r in records}):
        train = source_dir(args, case)
        held = source_dir(args, case, True)
        evaluator[f"{case}/rig.json"] = train / "rig.json"
        for f in ("pixels.rgb", "render.json", "scene.json"):
            evaluator[f"{case}/held/{f}"] = held / f
        offline["cases"][case] = dict(rig_gt=e32.load(train / "rig.json")["lamps"], held_views=[3, 4],
                                       held_sha256=e32.sha_file(held / "pixels.rgb"))
    offline["members_sha256"] = {name: e32.sha_file(source) for name, source in evaluator.items()}
    write_json(args.work / "offline-evaluator-manifest.json", offline)
    evaluator["manifest.json"] = args.work / "offline-evaluator-manifest.json"
    zip_files(out / "blind-inputs.zip", blind)
    zip_files(out / "offline-evaluator.zip", evaluator)
    names = ("draws.csv", "scores.csv", "scene.json", "result.json", "online-pool.csv", "memory.csv", "rounds.csv",
             "query-checkpoints.csv", "limited.csv", "error.txt", "graph-stats.csv", "octree-stats.csv", "offline-timing.csv")
    evidence = {f"{rec['task']['id']}/{name}": trial_dir(args, rec) / name for rec in records for name in names
                if (trial_dir(args, rec) / name).is_file()}
    zip_files(out / "native-evidence.zip", evidence)


def verify_pairs(args, records, by_group, tables):
    rows = []
    for case, seed in plan.GROUPS:
        folders = {m: trial_dir(args, by_group[case, seed, m]) for m in ("G0", "S1", "S2")}
        lists = {m: e32.table(p / "online-pool.csv") for m, p in folders.items()}
        for m in ("S1", "S2"):
            base, alternative = lists["G0"], lists[m]
            if points(base) != points(alternative):
                raise ValueError(f"B selector matched positions differ: {case}/{seed}/{m}")
            rows.append(dict(case=case, seed=seed, baseline="S0", selector=m, queries=len(base), ordered_positions_equal=True,
                             native_column_sha256_matches=sum(a["column_sha256"] == b["column_sha256"] for a, b in zip(base, alternative))))
    tables["selection-pool-parity"] = rows
    factorial, diffs = tables["view-factorial"], []
    if len(factorial) != 8:
        raise ValueError("D factorial requires all eight arms")
    for case, seed in plan.D_GROUPS:
        base_frame = pixels(args.work / "blind/targets" / f"{case}.rgb")
        triple = pixels(args.work / "blind/targets" / f"{case}-v012.rgb")
        f = float(fidelity(base_frame, triple[:1], 1)["log"][0] ** 2)
        for sel in ("0", "0;1;2"):
            a, b = [r for r in factorial if r["case"] == case and r["candidate_views"] == sel]
            diffs.append(dict(case=case, seed=seed, candidate_views=sel, single_lm_id=a["id"], triple_lm_id=b["id"],
                              initial_bitwise_equal=a["initial_hash"] == b["initial_hash"],
                              recaptured_v0_bitwise_equal=bool(np.array_equal(base_frame, triple[:1])), recaptured_v0_signed_log_F=f))
    tables["view-pair-parity"] = diffs
    counts = defaultdict(int)
    for r in records:
        counts[r["scope"], r["task"]["method"]] += 1
    for scope, names in (("A", ("U64", "G0", "U512")), ("B", ("S1", "S2")), ("C", ("G1", "G2", "G3", "G4"))):
        if any(counts[scope, name] != 8 for name in names):
            raise ValueError(f"Incomplete fixed matrix for {scope}")


def write_readme(args, tables, gates):
    out = args.report
    trials = tables["trials"]
    develop = [t for t in trials if t["scope"] in ("A", "B", "C")]
    independent = [t for t in trials if t["scope"] == "E"]
    scale_trials = [t for t in trials if t["scope"] == "E7"]
    status = tables["manifest-status"]
    build = e32.load(args.work / "baseline-regression.json")
    parity = e32.load(args.work / "current-c1-parity.json")
    confirm = gates["E_freeze"]
    gate = gates["E_independent"]
    n_pass = sum(t["final_pass_physical"] for t in trials)
    stop_counts = defaultdict(int)
    for row in status:
        stop_counts[row["status"]] += 1
    med = lambda rows, key: float(np.median([r[key] for r in rows]))
    cs = tables["coverage-vs-budget"]
    audit = e32.table(out / "olat-audit.csv")
    enumeration = e32.table(out / "pair-enumeration.csv")
    before_after = [(row["case"], row["role"], float(row["native_Hard_F"]), float(row["Hungarian_max_position_cm"])) for row in audit]
    regress_delta = max(r["initial_F_absolute_delta"] for r in build["l0_controls"])
    mem = tables["memory"]
    cpu = [r["cpu_working_bytes_peak"] for r in mem if r["cpu_working_bytes_peak"] != "NA"]
    gpu = [r["unity_graphics_driver_bytes_peak"] for r in mem if r["unity_graphics_driver_bytes_peak"] != "NA"]
    pre = {r["method"]: r for r in develop if r["case"] == "room-near2" and r["seed"] == 1109}
    lines = [
        "# E33-C v2 · Unity 原生候选搜索与组合筛选", "",
        f"完成 {len(trials)}/{len(status)} 个登记恢复臂，其中 {n_pass} 个达到全灯阵物理阈值。阈值要求一对一匹配下每盏灯位置误差 ≤5 cm 且强度误差 ≤5%。",
        f"单臂最长 {max(t['total_s'] for t in trials):.2f} 秒，最多 {max(t['total_cameras'] for t in trials)} 张原生相机图。每个完整灯阵调用一次 E31 冻结 L0，GT 与 v3/v4 留出在评价阶段读入。",
        f"独立确认冻结 **{confirm['chosen']}**，同查询数与同筛选器的均匀参照为 **{confirm['same_selector_uniform']}**。七灯探索{'已触发' if scale_trials else '门槛未触发'}。", "",
        "## R 冻结回归", "",
        f"原生 exact-GT 复拍 {len(build['exact_gt'])}/4，固定 L0 成功控制 {len(build['l0_controls'])}/2，初始 F 与历史最大绝对差 {regress_delta:.3g}。"
        f"八条历史 C1 的池前缀、选中顺序及物理判定均已对账。新 U64 共 {sum(r['initial_bit_equal'] for r in parity)}/8 初值和 "
        f"{sum(r['lm_first_bit_equal'] for r in parity)}/8 首次 LM 姿态逐位匹配。 [冻结回归](baseline-regression.json) · [C1 对账](current-c1-parity.json)", "",
        "Room 和 Complex 均使用同一现有 Unity 工程，448×256 原生线性 HDR、Forward+、Hard、Range 9m、参考强度 2 和 6cm Collider 排斥球。用固定白色 Point 和已知 K。"
        "网格与 Collider 记录直接挂接、层级关系和 AABB 覆盖。AABB 重叠仅供对应审计，合法性仍按冻结的球查询。 [配置与源哈希](manifest.json) · [网格和 Collider](mesh-colliders.csv)", "",
        "## A 密度与空间覆盖", "",
        "A1 的 U、H 为同一确定性序列的嵌套合法前缀。H 使用带三维种子偏移的 Halton 序列。G64/G128 是 E32 几何池历史回执。",
        "", "| 历史池 | M | 60cm 最近召回 | 60cm 全灯阵覆盖 | 瓶颈中位 cm |", "| --- | ---: | ---: | ---: | ---: |",
    ]
    density = tables["pool-density"]
    for family in ("U", "H", "G"):
        for size in (plan.SIZES if family != "G" else (64, 128)):
            sample = [r for r in density if r["family"] == family and r["M"] == size and not r["independent"] and r["radius_cm"] == 60]
            lines.append(f"| {family} | {size} | {sum(r['nearest_lamp_hits'] for r in sample)}/{sum(r['lamps'] for r in sample)} | {sum(r['full_rig'] for r in sample)}/{len(sample)} | {med(sample, 'bottleneck_position_cm'):.1f} |")
    lines += ["", f"U256/U512 已在八个开发组分别完成真实响应字典和同一 L0。Room 预审组锁定版 U256/U512 的总墙钟为 {pre['G0']['total_s']:.2f}s / {pre['U512']['total_s']:.2f}s。"
               f"字典列使用完整 float32，单视角载荷分别为 352.3 MB、704.6 MB。正式计时使用相同 SHA-256 位模式并调用系统实现；早期测量保留为工程预审。 [密度](pool-density.csv) · [时延分解](timing.csv)", "",
              "## B 同池组合与 C 空间生成", "",
              "B 的 S1 用原生 Hard 排序 Top4，S2 用宽度 4 的部分灯阵组合并对完整候选复拍。C 的全部生成臂统一 S0，G3 用已测父节点排队，G4 按已测 cell 代表细分。", "",
              "| 臂 | 完整恢复 | 60cm 全套覆盖 | 池瓶颈中位 cm | 初值瓶颈中位 cm | 初值 √F 中位 | 总秒数中位 | 总图数中位 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for method in ("U64", "G0", "U512", "S1", "S2", "G1", "G2", "G3", "G4"):
        group = [r for r in develop if r["method"] == method]
        lines.append(f"| {method} | {sum(r['final_pass_physical'] for r in group)}/{len(group)} | {sum(r['pool_full_60'] for r in group)}/{len(group)} | "
                     f"{med(group, 'pool_bottleneck_position_cm'):.1f} | {med(group, 'initial_bottleneck_position_cm'):.1f} | "
                     f"{med(group, 'initial_sqrt_F'):.4f} | {med(group, 'total_s'):.2f} | {med(group, 'total_cameras'):.0f} |")
    lines += ["", f"B1 在固定 U64 两灯组枚举 {len(enumeration)} 个不同位置对，并原生复拍 Raw 前八名、GT 瓶颈与 S0。"
               f"两例 Complex 组另外复拍 GT 瓶颈、近 GT 注入和盲选备选。S0 与正相关 fallback、每轮 KKT、强度上下界和真实部分灯阵 F 可逐条复核。 [组合枚举](pair-enumeration.csv) · [Hard 复拍](olat-audit.csv) · [筛选审计](selection-audit.csv)", ""]
    for case in ("complex-free2", "complex-near3"):
        nearest = next(t for t in before_after if t[:2] == (case, "gt-bottleneck"))
        selected = next(t for t in before_after if t[:2] == (case, "S0"))
        injected = next(t for t in before_after if t[:2] == (case, "oracle-injection"))
        lines.append(f"- `{case}-2903` 的 GT 瓶颈组合、S0 和注入初值的原生 F 分别为 {nearest[2]:.4g}、{selected[2]:.4g}、{injected[2]:.4g}。"
                     f"对应 Hungarian 最大位置误差为 {nearest[3]:.1f}、{selected[3]:.1f}、{injected[3]:.1f} cm。")
    for scope, methods in (("B", ("S1", "S2")), ("C", ("G1", "G2", "G3", "G4"))):
        for method in methods:
            paired = [r for r in tables["paired"] if r["scope"] == scope and r["arm"] == method and r["baseline"] == "U256-S0"]
            better_f = sum(r["initial_F_delta"] < -1e-9 for r in paired)
            lines.append(f"- {method} 相对同数 U256-S0 新增通过 {sum(r['new_pass'] for r in paired)}，新增失败 {sum(r['new_fail'] for r in paired)}，初值真实 F 更低 {better_f}/{len(paired)}。")
    if gates["B_ablations"]["ablation"]:
        lines += ["", "S2 触发了 Raw 排序 beam 与单路径 mapped 排序的独立消融。 [配对表](paired.csv)"]
    else:
        lines += ["", "S2 相对同池 S0 的新增通过为 0，宽度与排序域的附加消融门槛未触发。 [组合分支](selection-branches.csv)"]
    lines += ["", "固定五个生成臂的在线查询检查点为 64、128、192、256 个真实位置。检查点的离线 S0 重选复用已查询列，末尾为完整灯阵的真实 Hard 复拍。",
              "", "| 生成 | 64 → 128 → 192 → 256 的 60cm 匹配灯数 / 20 | 独立实际图数中位 |", "| --- | --- | ---: |"]
    for method in ("G0", "G1", "G2", "G3", "G4"):
        group = [r for r in cs if r["method"] == method and r["scope"] in ("A", "C") and r.get("radius_cm") == 60]
        counts = [sum(r["match_count"] for r in group if r["query"] == q) for q in (64, 128, 192, 256)]
        lines.append(f"| {method} | {' → '.join(map(str, counts))} | {med([t for t in develop if t['method'] == method], 'total_cameras'):.0f} |")
    lines += ["", "逐组记录达到 U256 或 U512 实测覆盖和选中质量的首个观察档位，缺失处为 NA。"
                  " [查询与质量曲线](coverage-vs-budget.csv) · [达到参照的预算](coverage-reference-budget.csv) · [候选提议](proposal-trace.csv) · [图队列](graph-frontier.csv) · [八叉树状态](octree-cells.csv) · [空间相关性](search-locality-audit.csv)", "",
              "## D 匹配视角的 2×2 因子实验", "",
              "固定 v0 P90，并对每个配对核验交给 LM 的设备端物理灯阵。附表同时给出 v0–v2 原定义 P90 下的 F。共同留出为 v3/v4。", "",
              "| 目标和种子 | 评分视角数 / LM 视角数 | 物理通过 | 末值最大 cm | 留出 Log NRMSE | 原生图数 |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for t in tables["view-factorial"]:
        lines.append(f"| {t['case']}-{t['seed']} | {len(t['candidate_views'].split(';'))} / {len(t['train_views'].split(';'))} | {t['final_pass_physical']} | "
                     f"{t['final_Hungarian_max_position_cm']:.2f} | {t['final_held_log_NRMSE']:.4g} | {t['total_cameras']} |")
    view = tables["view-pair-parity"]
    lines += ["", f"跨 LM 视角的 {sum(r['initial_bitwise_equal'] for r in view)}/{len(view)} 对候选初值逐位一致。"
                  f"三视角复拍的首帧相对历史 v0 的最大 Signed Log F 差为 {max(r['recaptured_v0_signed_log_F'] for r in view):.3g}。"
                  " [视角回执](view-factorial.csv) · [视角对账](view-pair-parity.csv) · [实际初值恢复分布](recovery-envelope.csv) · [按 GT 聚类配对](paired-by-GT.csv)", "",
              "## E 独立确认", "",
              f"方法按开发组物理通过数排序，再按保留原成功、查询数和复杂度打破并列。选择在四个新 GT 捕获以前冻结。独立比较中新增成功 **{len(gate['new_pass'])}**、新增失败 **{len(gate['new_fail'])}**。", "",
              "| 臂 | 独立通过 | 独立 GT 有通过 | 初值瓶颈中位 cm | 最终留出 Log NRMSE 中位 |", "| --- | ---: | ---: | ---: | ---: |"]
    for method in confirm["methods"]:
        group = [r for r in independent if r["method"] == method]
        lines.append(f"| {method} | {sum(r['final_pass_physical'] for r in group)}/{len(group)} | {len({r['case'] for r in group if r['final_pass_physical']})}/4 | "
                     f"{med(group, 'initial_bottleneck_position_cm'):.1f} | {med(group, 'final_held_log_NRMSE'):.4g} |")
    lines += ["", f"同查询数同筛选器参照下，冻结方法新增成功 {len(gate['same_selector_extra_pass'])}，新增失败 {len(gate['same_selector_new_fail'])}。"
               "每个 GT 下的种子为配对重复。按 GT 重采样区间仅用于描述该小矩阵。 [配对结果](paired.csv) · [推进门槛](gates.json)", ""]
    if scale_trials:
        reason = "C1 在 2–3 灯的独立集达到稳定门槛" if gates["E7_scale"]["trigger"] == "stable_frozen_C1" else "新策略达到独立恢复门槛"
        lines += [f"七灯探索因{reason}触发。两个新的白色 Point 目标各有两个种子，沿用 300 秒预算及冻结方法。", "",
                  "| 七灯臂 | 完整恢复 | 最终最大位置误差中位 cm | 总图数中位 |", "| --- | ---: | ---: | ---: |"]
        for method in gates["E7_scale"]["methods"]:
            group = [t for t in scale_trials if t["method"] == method]
            lines.append(f"| {method} | {sum(r['final_pass_physical'] for r in group)}/{len(group)} | {med(group, 'final_Hungarian_max_position_cm'):.1f} | {med(group, 'total_cameras'):.0f} |")
        lines.append("")
    lines += ["## 计量与复现", "",
              f"抽样的 Unity 进程工作集峰值 {max(cpu, default=0)/2**30:.2f} GiB，Unity 图形驱动分配计数峰值 {max(gpu, default=0)/2**20:.1f} MiB。"
              "后者覆盖 Unity 跟踪的分配，WDDM 驻留峰值未测。Mono 当前线程分配计数在该编辑器返回不可用，保留受管堆、字典字节数和 GC 次数。"
              "在线时间从场景加载与 warm-up 开始，包含完整同臂的字典获取、候选选择、复拍和 L0。Hard/Off 按实际相机计数。评分计时是生成或选择步骤内的子项，额外评价时长与图数单列。 [内存](memory.csv) · [预算检查点](wall-query-checkpoints.csv)", "",
              f"登记状态为 {', '.join(f'{s} {n}' for s,n in sorted(stop_counts.items()))}。失败行可同时带有池覆盖、选择、图像代理和 L0 证据。 [登记状态](manifest-status.csv) · [失败证据](failure-ledger.csv) · [主试次](trials.csv)", "",
              "从仓库根运行以下命令。已有 Room/Complex 场景按哈希复用。新机器可用 `mvp/blackbox_e32c.py restore` 恢复原生场景。", "",
              "```powershell", "python mvp/blackbox_e33c.py all --unity <Unity.exe> --spec <E33-C-v2.md>", "```", "",
              "初始物理灯阵使用每槽 little-endian float32 的世界 XYZ 和 `Light.intensity`，另存第一次 LM 物理姿态。盲包包括训练 HDR 和 L0 回放 JSON，评价包包含隐藏灯阵和独立视角。 [盲包](blind-inputs.zip) · [独立评价包](offline-evaluator.zip) · [原生回执](native-evidence.zip) · [代表试次图](native-train-held.png)", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def evaluate(args):
    args.report.mkdir(parents=True, exist_ok=True)
    records = registry(args)
    if not records or not (args.work / "E-gate.json").is_file():
        raise ValueError("Report requires development and independent confirmation first")
    by_group = {(r["case"], r["task"]["seed"], r["task"]["method"]): r for r in records if r["scope"] in ("A", "B", "C")}
    b_audit = targeted(args, by_group, args.report)
    retakes = run_retakes(args, records)
    tables, initials = collect(args, records, retakes)
    tables["pool-density"], tables["legal-volume"], tables["mesh-colliders"], tables["geometry-audit"] = density_tables(args)
    tables["paired"] = paired_tables(tables["trials"])
    tables["paired-by-GT"], tables["recovery-envelope"] = summaries(tables["paired"], tables["trials"])
    tables["coverage-reference-budget"] = reference_budgets(tables["coverage-vs-budget"])
    verify_pairs(args, records, by_group, tables)
    for name, rows in tables.items():
        if rows:
            write_csv(args.report / (name + ".csv"), rows)
    gates = {key: e32.load(args.work / path) for key, path in (
        ("B_ablations", "B-trigger.json"), ("E_freeze", "E-freeze.json"), ("E_independent", "E-gate.json"), ("E7_scale", "E7-scale-gate.json"))}
    gates["B_offline_cameras_and_fit"] = b_audit
    write_json(args.report / "gates.json", gates)
    for name in ("baseline-regression.json", "historical-c1.json", "current-c1-parity.json", "historical-pool-prefixes.json"):
        shutil.copyfile(args.work / name, args.report / name)
    handoff(args, initials, records)
    contact_sheet(args, retakes, tables["trials"])
    write_readme(args, tables, gates)
    manifest = dict(plan=e32.load(args.work / "preregistration.json"), implementation=e32.load(args.work / "implementation.json"),
                    candidate_reference=plan.MAIN, optimization_reference=plan.OPTIMIZATION, head=e32.git("rev-parse", "HEAD").decode().strip(),
                    environment=e32.provenance(args.project), registered=records,
                    drivers={p.name: e32.sha_file(p) for p in sorted((plan.ROOT / "mvp").glob("blackbox_e33c*.py"))},
                    execution_amendments=["Switched the preflight dictionary evidence hashes to Windows CNG before the timed matrix. Both exported preflight dictionaries matched formal bytes.",
                                          "Executed the fixed seven-light comparison under the independent frozen C1 stability clause when applicable."],
                    evaluator_targets={r["case"]: e32.load(source_dir(args, r["case"]) / "render.json")["target_hash"] for r in records},
                    historical_baseline_verified=8, files={p.name: e32.sha_file(p) for p in sorted(args.report.iterdir()) if p.is_file() and p.name != "manifest.json"})
    write_json(args.report / "manifest.json", manifest)
    print(f"E33-C report {args.report}, {len(tables['trials'])}/{len(records)} complete native trials", flush=True)
