"""Preregister conservative experiment lanes and execute each frozen Unity batch."""

import shutil
import statistics
import zipfile

from blackbox_e30 import (BASE, E29, MIX, PLANES, POINT, SCENES, VIEW_CASES, complete, digest, freeze, invoke, local_target,
                         materialized_cases, read, rows, run_stage, sha, stage_source)

SEEDS = (1701, 1709, 1723)
DISTANCES = (0, .5, 1, 2, 4)
OFF = ("complex-double-p4", "complex-mix-p1", "complex-mix-p2", "complex-mix-C-p2")
DATA = ("complex-double-C-p2", "complex-mix-C-p2", "complex-S3-C-L2-p1", "complex-mix-p1")
POINT_CHECKS = ("OK20", "WF35", "color-full-4211-xyziuv", "complex-mix-p1", "CF-O")
CHECK_TOL = {"encoded": 1e-4, "loss": 1e-7, "relative_loss": 1e-3}
INDEPENDENT = (("fixed", "complex-mix-p1", 1901, (1913, 1919)), ("color", "complex-mix-C-p2", 1907, (1931, 1933)))


def plan():
    return {
        "revision": 1, "e29_commit": BASE, "views_fit": [0, 1, 2], "resolution_fit": [448, 256],
        "resolution_high": [896, 512], "budget_single": 1500, "budget_joint": 4725, "budget_extended": 9450,
        "cost_unit": "one native camera image; fit, audit, acceptance, and target capture are separate ledgers",
        "fit": "frozen Signed Log, LampScaledDense, measured matched Hard acceptance, fixed chart within an FD model",
        "world_trust": {"position_initial_m": .24, "spot_initial_deg": 10, "spot_max_deg": 30, "angular_tolerance_deg": 1e-5},
        "plane": {"distances_m": DISTANCES, "common_step_multiples": [-1, -.5, -.25, .25, .5, 1],
                  "non_2m_selection": "lowest median relative true/predicted error on shared legal non-GT state steps, closest to 2m on ties",
                  "promotion": "retain single/double successes of fixed 2m; at least one additional mixed recovery or two mixed problems with >=25% gains in position and true F, held loss <=10% worse"},
        "B": {"covariant_relative_tolerance": 1e-8, "new_damping": "conditional on incremental true descent and independently recovered difficult states; validate one changed mechanism at a time"},
        "C": {"cases": MIX, "off_cases": OFF, "cma_seeds": SEEDS, "cma_images": 1890,
              "isolation": {"cases": MIX, "lamps": [1, 2], "control": [MIX[0], 3], "branch_reserved": .25},
              "independent": INDEPENDENT, "tiers": [[.2, 10], [.3, 25]], "cma_trigger": "a majority of three fixed seeds recovers a baseline failure"},
        "D": {"cases": VIEW_CASES, "held_ids": [5, 6], "gate_energy_ratio": 2, "min_relative_scan_separation": .05,
              "scan_steps": [-2, -1, -.5, -.25, .25, .5, 1, 2], "held_camera_interp": [[0, 3, .58], [1, 4, .57]], "look_at": [0, .3, 0]},
        "E": {"core": "three accepted-state pairs per case plus a controlled single-light change", "gate": [".95 proposal cosine", ".10 Gram and gradient", ".80 measured decrease"]},
        "F": {"core": "Research, Visual, Visual + Refine; separate photometric and scale controls", "practical": [.02, .01], "strict": [.005, .005], "refine_fraction": .10},
        "G": {"old_relative_l2": 1e-4, "old_absolute_l2_floor": 1e-12, "historical_checks": 942,
              "timing_repeats": [3, 3, 3, 3, 3, 2], "checkpoint_tolerances": CHECK_TOL, "replay_per_process": 3},
        "mandatory": ["R-target", "R", "R-local-gt", "A-fixed", "A-online", "B-equivalence", "C-core", "C-cma", "C-long", "C-off", "C-oracle-base",
                      "C-oracle", "C-independent", "D-fixed", "G1-pixels", "G1-native", "G1-timing", "G2-state", "G2-render-a", "G2-render-b"],
        "separate_required_core": ["E-fixed", "F-visual", "F-reference"],
        "conditional": ["A-dynamic", "B-damping", "B-combined", "C-view-branches", "C-ladder", "C-independent-cma", "D-online", "E-online", "G1-gram-gpu"],
    }


def arm(stage, case, label, *, method="C3", cap=4725, distance=0, **flags):
    return dict(id=f"{stage}-{case}-{label}", stage=stage, case=case, label=label, method=method, cap=cap, e28=True,
                policy=flags.pop("policy","e28-base"), e28AnchorDirection=method == "C3",
                e30WorldTrust=True, e30Distance=distance, **flags)


def e29_arm(a, stage, label=None, **flags):
    a = {k: v for k, v in a.items() if k not in ("reuse", "reused_e28", "gate", "e29Resume", "old_parity")}
    label = label or a["label"]
    return dict(a, id=f"{stage}-{a['case']}-{label}", stage=stage, label=label, historical=a["id"], **flags)


def anchored(evidence, source, names):
    return {name: local_target(evidence.case(name), source) for name in names}


def at_pose(case, ident, pose, evidence_id):
    return dict(case, id=ident, initial=pose, pose_evidence=evidence_id)


def prepare_independent(args, evidence, source):
    cases = {}
    for kind, parent, gt_seed, starts in INDEPENDENT:
        original = evidence.case(parent)
        key = digest(["E30 independent native GT", kind, gt_seed, source["source"][SCENES[original["scene"]]]])
        for i, (seed, (distance, angle)) in enumerate(zip(starts, ((.2, 10), (.3, 25))), 1):
            name = f"independent-{kind}-p{i}"
            c = {k: v for k, v in original.items() if k not in (
                "initial", "truth", "target_sha256", "frames_sha256", "scale", "initial_sha256", "truth_sha256")}
            cases[name] = dict(c, id=name, e28Target=key, e28Fixture="independent", e28GtSeed=gt_seed, e28InputSeed=seed,
                               e28Distance=distance, e28PerturbDegrees=angle, frozen_from="new independent GT")
    lock = args.output/"independent-fixtures-r1.json"
    freeze(lock, cases)
    pending = {name: dict(c, scene_sha256_actual=source["source"][SCENES[c["scene"]]]) for name, c in cases.items()
               if not (args.output/"targets"/"fixtures"/name/"fixture.json").is_file()}
    if pending:
        invoke(args, "independent-provision", pending, [], source, entry="e28-capture")
    materialized = materialized_cases(args, cases)
    for name, c in materialized.items():
        if not c.get("initial") and not c.get("e28Failure"):
            raise RuntimeError(f"Missing fixture receipt {name}")
    freeze(args.output/"independent-fixtures-realized.json", materialized)
    return cases


def parity_archive(args, evidence, source):
    destination = args.output/"parity-input"
    destination.mkdir(exist_ok=True)
    index = {}
    for name, entries in evidence.target_index["parity_pixels"].items():
        archive = E29/name
        if sha(archive) != entries["sha256"]:
            raise ValueError(f"Changed E29 archive {archive}")
        with zipfile.ZipFile(archive) as z:
            for member in entries["members"]:
                ident = member.split("/")[1]
                path = destination/f"{ident}.gz"
                if not path.is_file():
                    with z.open(member) as stream, path.open("xb") as out:
                        shutil.copyfileobj(stream, out)
                index[ident] = dict(archive=name, member=member, sha256=sha(path))
    freeze(args.output/"parity-archive-index.json", index)
    if not (args.output/"gpu-pixel-replay.csv").is_file():
        invoke(args, "G1-pixels", {}, [], source, execute="LightingMvp.Editor.NativeRecoveryExperiment.BatchE30Parity",
               extra=("-bbE30ParityInputs", str(destination)))
    replay = rows(args.output/"gpu-pixel-replay.csv")
    if set(x["case"] for x in replay) != set(index) | {"synthetic_signed_extreme_hdr"} or not replay:
        raise ValueError("Incomplete frozen pixel parity replay")


def g1_native(args, evidence, source):
    cases, arms = {}, []
    for a in evidence.arms.values():
        if a["stage"] != "G-parity":
            continue
        name = a["case"]
        cases[name] = local_target(evidence.case(name, a["id"]), source)
        qualified = e29_arm(a, "G1-native", e30StableNumeric=True)
        qualified["e29GpuPixels"] = False
        arms.append(qualified)
    for name, distance in ((PLANES[0], 2), (PLANES[1], 2)):
        cases[name] = local_target(evidence.case(name), source)
        arms.append(arm("G1-native", name, "new-fixed-plane", distance=distance, policy="e28-spot-audit", e30StableNumeric=True))
    run_stage(args, "G1-native", cases, arms, source, evidence)


def g1_timing(args, evidence, source):
    names = (*POINT, "complex-S2-L2-p1", PLANES[0], PLANES[1])
    cases = anchored(evidence, source, names)
    arms = []
    for name, repeats in zip(names, plan()["G"]["timing_repeats"]):
        distance = 2 if name == PLANES[0] else 0
        for number in range(1, repeats + 1):
            for use_gpu in (False, True):
                arms.append(arm("G1-timing", name, f"{'GPU' if use_gpu else 'CPU'}-{number}", distance=distance,
                                cap=1500 if len(cases[name]["active"]) == 1 else 4725,
                                policy="e28-timed", gpu=use_gpu, e30StableNumeric=True))
    run_stage(args, "G1-timing", cases, arms, source, evidence)


def fixed_plane(args, evidence, source):
    cases, arms = {}, []
    for name in PLANES:
        c = local_target(evidence.case(name), source)
        hist = f"B-baseline-{name}-C3-A" if name == PLANES[2] else f"A-{name}-A0"
        for state, pose, registered in (("initial", c["initial"], c["frozen_from"]),
                                        ("final", evidence.result(hist)["final"], hist), ("gt", c["truth"], c["frozen_from"])):
            ident = f"{name}-{state}"
            cases[ident] = at_pose(c, ident, pose, registered)
            methods = ("C3", "H1") if (name, state) in ((PLANES[0], "final"), (PLANES[1], "initial"), (PLANES[1], "final")) else ("C3",)
            for method in methods:
                for distance in DISTANCES:
                    arms.append(arm("A-fixed", ident, f"{method}-L{distance:g}", method=method, distance=distance,
                                    policy="e30-plane-audit", e29State=state))
    run_stage(args, "A-fixed", cases, arms, source, evidence)


def plane_choice(args):
    data = read(args.output/"manifest-A-fixed.json")
    groups = {}
    for a in data["arms"]:
        if a["e29State"] == "gt":
            continue
        for r in rows(args.output/"arms"/a["id"]/"plane-replay.csv"):
            key = a["case"], a["method"], r["multiple"]
            groups.setdefault(key, {})[a["e30Distance"]] = r
    errors = {d: [] for d in DISTANCES}
    for candidates in groups.values():
        if set(candidates) != set(DISTANCES) or not all(r["legal"] == "1" for r in candidates.values()):
            continue
        for d, row in candidates.items():
            actual, predicted = float(row["actual_reduction"]), float(row["predicted_reduction"])
            scale = max(1e-10, abs(actual), .01 * float(row["center_f"]))
            errors[d].append(abs(actual - predicted) / scale)
    med = {d: statistics.median(e) if e else None for d, e in errors.items()}
    if not errors[0]:
        raise ValueError("No complete common-step comparisons across distances")
    retain = min((.5, 1, 4), key=lambda d: (med[d], abs(d-2)))
    freeze(args.output/"A-fixed-selection.json", dict(distance=retain, median_errors=med, comparable_scans=len(errors[0])))
    return retain


def online_plane(args, evidence, source, choice):
    cases = anchored(evidence, source, PLANES)
    arms = [arm("A-online", name, f"L{d:g}", distance=d, cap=1500 if name == PLANES[2] else 4725)
            for name in PLANES for d in (0, 2, choice)]
    run_stage(args, "A-online", cases, arms, source, evidence)


def fixed_view(args, evidence, source):
    cases, arms = {}, []
    for name in VIEW_CASES:
        c = local_target(evidence.case(name), source)
        raw = f"A-{name}-A0"; plane = f"B-plane-{name}-plane"
        for state, pose, hist in (("initial", c["initial"], c["frozen_from"]), ("final", evidence.result(raw)["final"], raw),
                                  ("plane", evidence.result(plane)["final"], plane), ("gt", c["truth"], c["frozen_from"])):
            ident = f"{name}-{state}"
            cases[ident] = at_pose(c, ident, pose, hist)
            for method in ("H1", "C3"):
                arms.append(arm("D-fixed", ident, method, method=method, policy="e30-view-audit", e29State=state))
    run_stage(args, "D-fixed", cases, arms, source, evidence)


def cma(stage, name, seed, distance):
    return arm(stage, name, f"L{distance:g}-s{seed}", distance=distance, seed=seed, e29CmaCap=1890, policy="e29-cma")


def candidate_gate(args, choice):
    eligible = []
    detail = []
    for d in (2, choice):
        gains = 0
        new = 0
        protected = True
        for name in PLANES:
            base = complete(args, f"A-online-{name}-L0")
            current = complete(args, f"A-online-{name}-L{d:g}")
            reference = complete(args, f"A-online-{name}-L2")
            if name in (PLANES[0], PLANES[2]):
                protected &= bool(current["pass"]) if base["pass"] or reference["pass"] else False
            else:
                new += current["pass"] and not base["pass"]
                gains += (current["maxCm"] <= .75 * base["maxCm"] and current["loss"] <= .75 * base["loss"] and
                          current["heldLog"] <= 1.10 * base["heldLog"] and current["maxRelative"] <= base["maxRelative"] + .005)
        if protected and (new >= 1 or gains >= 2):
            eligible.append((new, gains, d == 2, d))
        detail.append(dict(distance=d, retains_controls=protected, mixed_additional_pass=new, mixed_dual_gain=gains))
    selected = max(eligible)[-1] if eligible else 0
    freeze(args.output/"M-star.json", dict(distance=selected, rationale="frozen before independent trials", distances=detail))
    return selected


def c_core(args, evidence, source, selected):
    cases = anchored(evidence, source, MIX)
    arms = [arm("C-core", name, f"L{d:g}", distance=d, e28Save=True) for name in MIX for d in sorted({0, 2, selected})]
    # A-online uses the same solver; C receipts are measured independently here because C retains native endpoint imagery.
    run_stage(args, "C-core", cases, arms, source, evidence)
    arms = [cma("C-cma", name, seed, d) for name in MIX for seed in SEEDS for d in sorted({0, selected})]
    run_stage(args, "C-cma", cases, arms, source, evidence)
    arms = [arm("C-long", MIX[-1], f"L{d:g}", distance=d, cap=9450, e28Save=True) for d in sorted({0, selected})]
    run_stage(args, "C-long", {MIX[-1]:cases[MIX[-1]]}, arms, source, evidence)
    offs = anchored(evidence, source, [name+"-Off" for name in OFF])
    arms = [arm("C-off", name, f"L{d:g}", method="Off", distance=d, e28Save=True) for name in offs for d in sorted({0, 2, selected})]
    run_stage(args, "C-off", offs, arms, source, evidence)


def c_oracle(args, evidence, source, selected):
    cases, arms = {}, []
    for name, lamp in [(n, l) for n in MIX for l in (1, 2)] + [(MIX[0], 3)]:
        key = f"{name}-oracle-L{lamp}"
        old = f"C-oracle-{key}-C3-A"
        cases[key] = local_target(evidence.case(key, old), source)
        offs = key+"-Off"
        cases[offs] = off_target(cases[key], offs)
        arms.extend([arm("C-oracle-base", key, "C0", cap=1500), arm("C-oracle-base", key, "H1", method="H1", cap=1500),
                     arm("C-oracle-base", offs, "Off", method="Off", cap=1500)])
        if lamp == 2 and selected != 0:
            arms.append(arm("C-oracle-base", key, "Mstar", distance=selected, cap=1500))
    run_stage(args, "C-oracle-base", cases, arms, source, evidence)
    branches = []
    failures = ("stalled_models", "small_improvements", "no_decreasing_step", "zero_jacobian")
    for a in arms:
        if a["label"] not in ("C0", "H1"):
            continue
        r = complete(args, a["id"])
        if not r["pass"] and r["stop"] in failures:
            branches.append(arm("C-oracle", a["case"], a["label"]+"-branch", method=a["method"], cap=1500, policy="e30-view-branch"))
    historic = "complex-mix-p1-oracle-L2"
    old = f"C-oracle-{historic}-C3-A"
    forced = historic+"-historical-final"
    cases[forced] = at_pose(cases[historic], forced, evidence.result(old)["final"], old)
    branches.append(arm("C-oracle", forced, "fixed-branch", cap=1500, policy="e30-view-branch", selected="forced"))
    run_stage(args, "C-oracle", cases, branches, source, evidence)


def off_target(case, ident):
    c = {k: v for k, v in case.items() if k not in ("target_sha256", "frames_sha256", "scale", "historical_target_id")}
    return dict(c, id=ident, target="Off", e28Target=digest(["E30 independent matched Off", case["e28Target"]]))


def c_independent(args, evidence, source, selected, cases):
    arms = [arm("C-independent", name, f"L{d:g}", distance=d, e28Save=True) for name in cases for d in sorted({0, selected})]
    run_stage(args, "C-independent", cases, arms, source, evidence)
    outcomes = {n: sum(complete(args, f"C-cma-{n}-L{selected:g}-s{s}")["pass"] for s in SEEDS) for n in MIX}
    stable = [n for n, count in outcomes.items() if count >= 2 and not complete(args, f"C-core-{n}-L{selected:g}")["pass"]]
    freeze(args.output/"C-independent-cma-gate.json", dict(positive=stable, passing_seed_counts=outcomes))
    if stable:
        run_stage(args, "C-independent-cma", cases, [cma("C-independent-cma", name, seed, selected) for name in cases for seed in SEEDS], source, evidence)


def view_gate(args, evidence, source, selected):
    detail = []
    for a in read(args.output/"manifest-D-fixed.json")["arms"]:
        if a["method"] != "H1" or a["e29State"] == "gt":
            continue
        for r in rows(args.output/"arms"/a["id"]/"observation-weak-scan.csv"):
            if r["group"] != "5" or r["legal"] != "1":
                continue
            ratio = float(r["energy_sum5"]) / max(1e-30, float(r["energy_sum3"]))
            separation = abs(float(r["relative_f5"]) - float(r["relative_f3"]))
            if ratio >= 2 and separation >= .05:
                detail.append(dict(arm=a["id"], state=a["case"], mode=r["mode"], multiple=r["multiple"], ratio=ratio, relative_separation=separation))
    freeze(args.output/"D-online-gate.json", dict(triggered=bool(detail), supporting_scans=detail))
    if detail:
        cases = anchored(evidence, source, VIEW_CASES)
        arms = [arm("D-online", name, f"L{d:g}-{mode}", distance=d, e30FitViews=5 if mode == "five" else 3,
                    policy="e30-view-branch" if mode in ("single", "pairs") else "e28-base", selected=mode)
                for name in VIEW_CASES for d in sorted({0, selected}) for mode in ("three", "five", "single", "pairs")]
        run_stage(args, "D-online", cases, arms, source, evidence)


def g2(args, evidence, source):
    specs = [a for a in evidence.arms.values() if a["stage"] == "G-checkpoint" and a["e29Checkpoint"] == "continuous"]
    cases = {a["case"]: local_target(evidence.case(a["case"], a["id"]), source) for a in specs}
    name = PLANES[0]
    cases[name] = local_target(evidence.case(name), source)
    specs.append(arm("G2-state", name, "continuous", distance=2, e29Checkpoint="continuous", policy="e29-checkpoint"))
    arms = []
    for a in specs:
        for mode in ("continuous", "same", "cross"):
            b = e29_arm(a, "G2-state", mode)
            b["e29Checkpoint"] = "continuous" if mode == "continuous" else (
                "cma_handoff" if b["case"] == "CF-O" else "accepted" if b["case"] == "OK20" else "difficult")
            b["e30SameProcessResume"] = mode == "same"
            arms.append(b)
    run_stage(args, "G2-state", cases, arms, source, evidence, checkpoints=True)
    for tag in ("a", "b"):
        stage = f"G2-render-{tag}"
        arms = [arm(stage, name, "native", method="Off" if name=="CF-O" else "C3", policy="e30-render-replay") for name in cases]
        run_stage(args, stage, cases, arms, source, evidence)


def run(args, evidence):
    prefrozen = args.output/f"source-{args.revision}.json"
    if prefrozen.is_file() and not args.sync:
        source = read(prefrozen)
        for name, value in source["source"].items():
            if not name.endswith(".meta") and sha(args.project/name)!=value:
                raise ValueError(f"Isolated source does not match {args.revision}: {name}")
    else:
        source = stage_source(args.project, args.output, args.revision)
    freeze(args.output/"protocol-r1.json", plan())
    lane = args.lane
    if lane in ("pixel", "all"):
        parity_archive(args, evidence, source)
        if lane == "pixel":
            return
    if lane in ("audit", "all"):
        prepare_independent(args, evidence, source)
        original = anchored(evidence, source, {a["case"] for a in evidence.arms.values() if a["stage"]=="R"})
        arms = [arm("R-local-gt", name, "replay", policy="e29-replay-target") for name in sorted(original)]
        run_stage(args, "R-local-gt", original, arms, source, evidence)
        fixed_plane(args, evidence, source)
        choice = plane_choice(args)
        online_plane(args, evidence, source, choice)
        fixed_view(args, evidence, source)
        if lane == "audit":
            return
    if lane in ("core", "all"):
        selected = candidate_gate(args, float(read(args.output/"A-fixed-selection.json")["distance"]))
        c_core(args, evidence, source, selected)
        c_oracle(args, evidence, source, selected)
        c_independent(args, evidence, source, selected, prepare_independent(args, evidence, source))
        view_gate(args, evidence, source, selected)
    if lane in ("engineering", "all"):
        g1_native(args, evidence, source)
        g2(args, evidence, source)
        g1_timing(args, evidence, source)
    if lane == "timing":
        g1_timing(args,evidence,source)
        return
    if lane == "response":
        from blackbox_e30_secondary import response
        response(args,evidence,source)
        return
    if lane == "calibration":
        from blackbox_e30_secondary import calibration_gauge
        calibration_gauge(args,evidence,source,read(args.output/"manifest-F-reference.json"))
        return
    if lane == "secondary":
        from blackbox_e30_secondary import run as secondary
        secondary(args, evidence, source)
        return
    if lane not in ("core", "engineering", "all"):
        raise ValueError(f"Unknown E30 lane {lane}")
