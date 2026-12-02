"""Evaluator-only analysis of queried positions and bounded OLAT combinations."""

import itertools
import math
import time

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_metrics import bottleneck, cardinality, distance, errors, xyz
from blackbox_e32c_report import fidelity, pixels, write_csv
import blackbox_e33c as plan
from blackbox_e33c_stages import points, trial_dir, truth_for

LOW, HIGH = .055 / 2, 9 / 2
ENUM_GROUP = ("room-near2", 1109, "U64")
TARGETED = (("complex-free2", 2903, "G0"), ("complex-near3", 2903, "G0"))


def rig_fields(gt, rig, prefix=""):
    detail = errors(gt, rig)
    worst, assignment = bottleneck(detail["distance"])
    return {prefix + k: v for k, v in dict(
        bottleneck_position_cm=worst, Hungarian_max_position_cm=float(max(detail["position_cm"])),
        Hungarian_median_position_cm=float(np.median(detail["position_cm"])),
        max_relative_intensity=float(max(detail["relative_i"])), median_relative_intensity=float(np.median(detail["relative_i"])),
        max_abs_logI=float(max(detail["log_i"])), median_abs_logI=float(np.median(detail["log_i"])),
        lamp_position_cm=";".join(map(str, detail["position_cm"])), lamp_relative_I=";".join(map(str, detail["relative_i"])),
        lamp_abs_logI=";".join(map(str, detail["log_i"])), pass_physical=int(detail["passed"]), joint_match_count=detail["joint_count"],
        bottleneck_assignment=";".join(map(str, assignment)), Hungarian_assignment=";".join(map(str, detail["assignment"]))).items()}


def coverage(gt, positions, tags):
    costs = distance(gt, positions)
    closest = costs.min(axis=1)
    value, _ = bottleneck(costs)
    for radius in plan.RADII:
        matched = sum(i >= 0 for i in cardinality(costs <= radius))
        hits = int(np.count_nonzero(closest <= radius))
        yield dict(**tags, radius_cm=radius, nearest_lamp_hits=hits, nearest_recall=hits / len(gt), match_count=matched,
                   full_rig=int(matched == len(gt)), lamps=len(gt), bottleneck_position_cm=value, points=len(positions),
                   nearest_lamp_cm=";".join(map(str, closest)), nearest_median_cm=float(np.median(closest)),
                   nearest_p90_cm=float(np.percentile(closest, 90)), nearest_max_cm=float(closest.max()))


def from_xyzI(text):
    values = list(map(float, text.split(";")))
    return [e32.lamp(values[i:i+3], values[i+3]) for i in range(0, len(values), 4)]


def read_dictionary(args, record):
    folder = trial_dir(args, record)
    rows = e32.table(folder / "online-pool.csv")
    target = pixels(args.work / "blind/targets" / f"{record['case']}.rgb")
    dark = pixels(folder / "dark.rgb")
    weights = list(map(float, (folder / "raw-weights.csv").read_text().strip().split(",")))
    if len(weights) != 1:
        raise ValueError("The targeted E33 OLAT audit expects a single view")
    w = weights[0]
    y = (w * (target.astype(float) - dark)).astype(np.float32).ravel()
    matrix = np.memmap(folder / "dictionary.f32", dtype="<f4", mode="r", shape=(len(rows), y.size))
    return folder, target, dark, w, y, matrix, points(rows)


def bounded_fit(gram, products, yy, previous=()):
    n = len(products)
    amplitudes = np.full(n, LOW)
    amplitudes[:len(previous)] = previous
    for _ in range(1500):
        change = 0.0
        for i in range(n):
            if gram[i, i] <= 1e-12:
                amplitudes[i] = LOW
                continue
            s = products[i] - sum(gram[i, j] * amplitudes[j] for j in range(n) if j != i)
            v = max(LOW, min(HIGH, s / gram[i, i]))
            change = max(change, abs(v - amplitudes[i]))
            amplitudes[i] = v
        if change <= 1e-9:
            break
    kkt = gram @ amplitudes - products
    kkt[amplitudes <= LOW + 1e-8] = np.minimum(0, kkt[amplitudes <= LOW + 1e-8])
    kkt[amplitudes >= HIGH - 1e-8] = np.maximum(0, kkt[amplitudes >= HIGH - 1e-8])
    loss = max(0, yy - 2 * amplitudes @ products + amplitudes @ gram @ amplitudes)
    return amplitudes, float(loss), change <= 1e-9, float(np.max(np.abs(kkt)))


def fit_ids(matrix, y, ids, previous=()):
    sample = matrix[list(ids)].astype(float)
    yd = y.astype(float)
    return bounded_fit(sample @ sample.T, sample @ yd, yd @ yd, previous)


def injected_greedy(matrix, y, k):
    active, powers = [], []
    norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix, dtype=np.float64))
    for _ in range(k):
        residual = y.copy()
        for i, a in zip(active, powers):
            residual -= np.float32(a) * matrix[i]
        dot = np.einsum("ij,j->i", matrix, residual, dtype=np.float64)
        score = np.divide(dot, norms, out=np.zeros_like(dot), where=norms >= 1e-6)
        i = min((j for j in range(len(matrix)) if j not in active),
                key=lambda j: (score[j] <= 0, -score[j] if score[j] > 0 else -norms[j], j))
        active.append(i)
        powers, raw, _, _ = fit_ids(matrix, y, active, powers)
    return active, powers, raw


def audit_positions(args, case, positions, k):
    old = args.work / "reference/evaluator/core-train" / case / "oracle-options.csv"
    rows = e32.table(old)
    samples = list(zip(points(rows), rows))
    chosen = []
    for lamp in range(k):
        pool = positions[:-k] + chosen
        candidates = (p for p, r in samples if int(r["lamp"]) == lamp)
        p = next(p for p in candidates if all(math.dist(p, q) >= .05 for q in pool))
        chosen.append(p)
    return chosen


def targeted(args, by_group, report):
    evaluator = args.work / "evaluator"
    required = (ENUM_GROUP, *TARGETED)
    if any((trial_dir(args, by_group[g]) / "limited.csv").is_file() for g in required):
        raise ValueError("Targeted B1 audit needs acquired U64/U256 response columns")
    inject = {}
    for case, seed, method in TARGETED:
        folder = trial_dir(args, by_group[case, seed, method])
        p = points(e32.table(folder / "online-pool.csv"))
        inject[case] = audit_positions(args, case, p, e32.CASES[case][1])
    injections = e32.call(args, evaluator, "B-oracle-olat", "capture", [
        e32.task(f"{case}-slot{i}", case, e32.CASES[case][0], 1, (0,), rig=[e32.lamp(p, 2)])
        for case, coords in inject.items() for i, p in enumerate(coords)])
    jobs, receipts, predictions, pair_rows = [], {}, {}, []
    ledger = {"injected_OLAT_cameras": 0, "fit_cpu_wall_s": 0.0}
    for group in required:
        case, seed, method = group
        scene, k, _, _ = e32.CASES[case]
        truth = truth_for(args, case)
        start = time.perf_counter()
        folder, target, dark, w, y, matrix, coords = read_dictionary(args, by_group[group])
        scale = e32.load(folder / "result.json")["log_p90"]

        def add(label, ids, fit, mat=matrix, positions=coords):
            ids = list(ids)
            a, raw = fit
            name = f"{case}-{seed}-{method}-{label}"
            rig = [e32.lamp(positions[i], float(2 * v)) for i, v in zip(ids, a)]
            pred = dark.copy().ravel()
            for i, v in zip(ids, a):
                pred += (float(v) / w * mat[i]).astype(np.float32)
            pred = pred.reshape(dark.shape)
            jobs.append(e32.task(name, case, scene, k, (0,), rig=rig))
            fields = dict(id=name, case=case, seed=seed, pool=method, role=label, ids=";".join(map(str, ids)),
                          proxy_raw_F=float(raw), proxy_signed_log_F=float(fidelity(target, pred, scale)["log"][0] ** 2),
                          **rig_fields(truth, rig))
            predictions[name] = target, pred, dark, scale
            receipts[name] = fields

        _, nearest = bottleneck(distance(truth, coords))
        fit = fit_ids(matrix, y, nearest)
        add("gt-bottleneck", nearest, fit[:2])
        s0 = e32.table(folder / "selected.csv")
        ids = [int(r["index"]) for r in s0]
        a = np.asarray([float(r["intensity"]) / 2 for r in s0])
        add("S0", ids, (a, e32.load(folder / "result.json")["proxy_loss"]))
        if group == ENUM_GROUP:
            dense = matrix.astype(float)
            y64 = y.astype(float)
            gram, products, yy = dense @ dense.T, dense @ y64, y64 @ y64
            del dense
            pairs = []
            for pair in itertools.combinations(range(len(coords)), 2):
                a, loss, converged, kkt = bounded_fit(gram[np.ix_(pair, pair)], products[list(pair)], yy)
                pairs.append((loss, pair, a, converged, kkt))
            pairs.sort(key=lambda v: (v[0], v[1]))
            picked = {tuple(sorted(ids)): "S0", tuple(sorted(nearest)): "gt-bottleneck"}
            for rank, (loss, pair, a, converged, kkt) in enumerate(pairs, 1):
                pair_rows.append(dict(case=case, seed=seed, rank=rank, i=pair[0], j=pair[1], raw_proxy_F=loss,
                                      intensity_i=a[0] * 2, intensity_j=a[1] * 2, converged=int(converged), kkt=kkt,
                                      marked=picked.get(pair, ""), recapture=int(rank <= 8)))
                if rank <= 8:
                    add(f"raw-top{rank}", pair, (a, loss))
        else:
            for method in ("S1", "S2"):
                other = trial_dir(args, by_group[case, seed, method])
                other_pool = e32.table(other / "online-pool.csv")
                if points(other_pool) != coords:
                    raise ValueError(f"Selector pool changed for {case}/{seed}/{method}")
                candidates = [r for r in e32.table(other / "selection-branches.csv") if len(r["ids"].split(";")) == k and
                              r["method"] == ("S2-finalist" if method == "S2" else "S1")]
                for rank, r in enumerate(sorted(candidates, key=lambda row: float(row["hard_F"]))[:2], 1):
                    add(f"{method}-native{rank}", list(map(int, r["ids"].split(";"))),
                        ([float(i) / 2 for i in r["powers"].split(";")], float(r["raw_proxy"])))
            more = matrix.copy()
            for i, p in enumerate(inject[case]):
                cap = injections / f"{case}-slot{i}"
                info = e32.load(cap / "render.json")
                ledger["injected_OLAT_cameras"] += info["cameras"]
                more[-k + i] = ((pixels(cap / "pixels.rgb", info["target_hash"]).astype(float) - dark) * w).astype(np.float32).ravel()
            ids, a, loss = injected_greedy(more, y, k)
            add("oracle-injection", ids, (a, loss), more, coords[:-k] + inject[case])
            receipts[jobs[-1]["id"]]["injected_slots_chosen"] = sum(i >= len(coords) - k for i in ids)
        ledger["fit_cpu_wall_s"] += time.perf_counter() - start
    write_csv(report / "pair-enumeration.csv", pair_rows)
    native = e32.call(args, evaluator, "B-combination-retakes", "capture", jobs)
    ledger["combination_Hard_cameras"] = 0
    for item in jobs:
        name = item["id"]
        output = native / name
        receipt = e32.load(output / "render.json")
        frame = pixels(output / "pixels.rgb", receipt["target_hash"])
        target, predicted, dark, scale = predictions[name]
        discrepancy = np.linalg.norm((frame - predicted).astype(float)) / max(1e-30, np.linalg.norm((frame - dark).astype(float)))
        f = fidelity(target, frame, scale)
        receipts[name].update(native_Hard_F=float(f["log"][0] ** 2), native_raw_NRMSE=float(f["raw"][0]),
                              native_display_NRMSE=float(f["display"][0]), native_additive_relative_l2=float(discrepancy),
                              audit_cameras=receipt["cameras"], audit_seconds=receipt["seconds"], hard_rgb_sha256=receipt["target_hash"])
        ledger["combination_Hard_cameras"] += receipt["cameras"]
    write_csv(report / "olat-audit.csv", list(receipts.values()))
    return ledger


def search_locality(rec, folder, gt, pool):
    method = rec["task"]["generator"]
    if method not in ("G2", "G3", "G4"):
        return []
    trace = e32.table(folder / "proposal-trace.csv")
    draws = [r for r in trace if r["outcome"] == "queried" and int(r["parent"]) >= 0]
    poses = np.asarray(points(pool))
    costs = distance(gt, poses)
    records = []
    for rnd in sorted({int(r["round"]) for r in draws}):
        group = [r for r in draws if int(r["round"]) == rnd]
        p = np.asarray([float(r["parent_score"]) for r in group]); c = np.asarray([float(r["child_score"]) for r in group])
        ids = [int(r["id"]) for r in group]
        parents = [int(r["parent"]) for r in group]
        q1, q3 = np.percentile(p, (25, 75))
        high = poses[np.asarray(ids)[c >= np.percentile(c, 90)]]
        occupied = lambda xyz_array: len(np.unique(np.floor(xyz_array / .5), axis=0))
        added = 0
        for i in ids:
            before = sum(j >= 0 for j in cardinality(costs[:, :i] <= 60))
            after = sum(j >= 0 for j in cardinality(costs[:, :i+1] <= 60))
            added += after > before
        records.append(dict(id=rec["task"]["id"], method=method, round=rnd, children=len(group), parents=len(set(parents)),
                            parent_child_pearson=float(np.corrcoef(p, c)[0, 1]) if p.std() > 1e-15 and c.std() > 1e-15 else "NA",
                            children_above_parent=int(np.count_nonzero(c > p)), low_parent_high_child=int(np.count_nonzero((p <= q1) & (c > q3))),
                            children_increasing_matched_at_60cm=int(added), high_child_occupied_half_meter_cells=occupied(high),
                            all_child_occupied_half_meter_cells=occupied(poses[ids]),
                            parent_score_q25=float(q1), parent_score_q75=float(q3), max_child_score=float(c.max())))
    if method == "G3":
        graph = e32.table(folder / "graph-frontier.csv")
        for row in records:
            round_edges = [g for g in graph if int(g["round"]) <= row["round"] and int(g["child"]) >= 0]
            last = max(int(point["index"]) for point in pool if int(point["round"]) <= row["round"])
            components = list(range(last + 1))

            def find(i):
                while components[i] != i:
                    i = components[i]
                return i

            for g in round_edges:
                x, y = int(g["parent"]), int(g["child"])
                if x <= last and y <= last:
                    components[find(x)] = find(y)
            row["observed_components_through_round"] = len(set(find(i) for i in range(last + 1)))
    if method == "G4":
        cells = e32.table(folder / "octree-cells.csv")
        for row in records:
            current = [c for c in cells if c["event"] == "child_queried" and int(c["round"]) == row["round"]]
            row.update({f"queries_at_depth_{d}": sum(int(c["depth"]) == d for c in current) for d in range(1, 5)})
    return records
