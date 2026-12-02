"""Schedule paired E33-C stages and prepare independent evaluator inputs."""

import itertools
import math
import random
import struct

import blackbox_e32c as e32
from blackbox_e32c_metrics import errors, rig_hash, xyz
import blackbox_e33c as plan


def job(args, case, seed, method, cases=None, ident=None, **extra):
    cases = cases or e32.CASES
    scene, k, _, _ = cases[case]
    generator, selector, pool = plan.ALGORITHMS[method]
    views = extra.pop("views", (0,))
    target = extra.pop("target_id", case)
    h = e32.sha_file(args.work / "blind/targets" / f"{target}.rgb")
    return e32.task(ident or f"{case}-{seed}-{method}", target, scene, k, views, method=method,
                    seed=seed, target_hash=h, generator=generator, selector=selector, pool_size=pool, **extra)


def registered(args, name, jobs, scope, case_of=None):
    for item in jobs:
        case = case_of(item) if case_of is not None else item["case_id"]
        if case.endswith("-v012"):
            case = case[:-5]
        plan.frozen_json(args.work / "registry" / f"{item['id']}.json", dict(stage=name, scope=scope, case=case, task=item))
    return e32.call(args, args.work / "blind", name, "e33-run", jobs)


def registry(args):
    return [e32.load(p) for p in sorted((args.work / "registry").glob("*.json"))]


def trial_dir(args, record):
    return args.work / "blind" / record["stage"] / record["task"]["id"]


def truth_for(args, case):
    folder = "reference/evaluator/core-train" if case in e32.CASES else "evaluator/E-targets" if case in plan.INDEPENDENT else "evaluator/E-seven-targets"
    return e32.load(args.work / folder / case / "rig.json")["lamps"]


def result_for(args, record):
    path = trial_dir(args, record) / "result.json"
    return e32.load(path) if path.exists() else None


def pass_for(args, record):
    result = result_for(args, record)
    return bool(result and errors(truth_for(args, record["case"]), result["final"])["passed"])


def density(args, seeds):
    private = args.work / "evaluator"
    items = [e32.task(f"{scene}-{seed}", f"{scene}-{seed}", scene, 2, (0,), seed=seed,
                      method="volume" if seed == e32.SEEDS[0] else "density")
             for scene, seed in itertools.product(e32.SCENES, seeds)]
    out = e32.call(args, private, "A-density" if tuple(seeds) == e32.SEEDS else "E-density", "e33-density", items)
    if tuple(seeds) == e32.SEEDS:
        old = e32.table(plan.HISTORY / "pool.csv")
        pool_checks = []
        for scene, seed in itertools.product(e32.SCENES, seeds):
            ref = [r for r in old if r["family"] == "U" and r["scene"] == scene and int(r["seed"]) == seed]
            cur = e32.table(out / f"{scene}-{seed}" / "U.csv")[:128]
            coords = lambda rows: b"".join(struct.pack("<3f", *(float(r[a]) for a in "xyz")) for r in rows)
            if len(ref) != 128 or coords(ref) != coords(cur):
                raise ValueError(f"A1 did not recreate historical uniform prefix: {scene}/{seed}")
            pool_checks.append(dict(scene=scene, seed=seed, count=128, ordered_xyz_f32_sha256=e32.sha(coords(cur))))
        plan.frozen_json(args.work / "historical-pool-prefixes.json", pool_checks)
    return out


def verify_c1(args):
    ref = args.work / "reference/blind/main"
    checks = []
    for record in registry(args):
        t = record["task"]
        if record["scope"] != "A" or t["method"] != "U64":
            continue
        case = record["case"]
        old_dir = ref / f"{case}-{t['seed']}-C1"
        old = e32.load(old_dir / "result.json")
        out = trial_dir(args, record)
        new = result_for(args, record)
        selected = lambda p: [int(row["index"]) for row in e32.table(p / "selected.csv")]
        ids = selected(out)
        first = lambda p: next(r for r in e32.table(p / "scores.csv") if r["stage"] == "lm_initial")["rig_xyzI"]
        fields = first(out)
        sha = lambda raw: e32.sha(struct.pack(f"<{4*t['k']}f", *map(float, raw.split(";"))))
        if ids != selected(old_dir) or any(xyz(a) != xyz(b) for a, b in zip(old["initial"], new["initial"])):
            raise ValueError(f"E33 S0 changed the historical C1 positions for {case}/{t['seed']}")
        f_delta = abs(new["initial_F"] - old["initial_F"])
        intensity_delta = max(abs(b["intensity"] / a["intensity"] - 1) for a, b in zip(old["initial"], new["initial"]))
        gt = truth_for(args, case)
        old_pass = bool(errors(gt, old["final"])["passed"])
        new_pass = bool(errors(gt, new["final"])["passed"])
        if intensity_delta > 1e-5 or f_delta > 1e-7:
            raise ValueError(f"E33 S0 exceeded numeric parity check: {t['id']}")
        checks.append(dict(id=t["id"], source=old["id"], selected_ids=ids, initial_bit_equal=new["initial_hash"] == old["initial_hash"],
                           lm_first_bit_equal=sha(fields) == sha(first(old_dir)), first_native_lm_hash=sha(fields),
                           intensity_rel_delta=intensity_delta, initial_F_abs_delta=f_delta,
                           history_pass=old_pass, current_pass=new_pass, targets_equal=new["target_hash"] == old["target_hash"]))
    if len(checks) != 8:
        raise ValueError("Missing historical U64 reruns")
    plan.frozen_json(args.work / "current-c1-parity.json", checks)


def develop(args):
    editor = args.project / "Assets/LightingMvp/Editor"
    sources = sorted(editor.glob("E33Candidate*.cs")) + [editor / name for name in (
        "E32CandidateExperiment.cs", "E32CandidatePool.cs", "E32CandidateLm.cs", "NativeExperimentRendering.cs")]
    hashes = {p.name: e32.sha(p.read_bytes().replace(b"\r\n", b"\n")) for p in sources}
    plan.frozen_json(args.work / "implementation.json", hashes)
    density(args, e32.SEEDS)
    for stage, groups in (("A-preflight-locked", plan.PREFLIGHT), ("A-density-online", [x for x in plan.GROUPS if x not in plan.PREFLIGHT])):
        items = []
        for case, seed in groups:
            for method in ("U64", "G0", "U512"):
                export = seed == 2903 and case in ("complex-free2", "complex-near3") and method == "G0"
                export |= (case, seed, method) == ("room-near2", 1109, "U64")
                items.append(job(args, case, seed, method, audit=method in ("U64", "G0"), export_dictionary=bool(export)))
        registered(args, stage, items, "A")
    verify_c1(args)
    registered(args, "B-selectors", [job(args, case, seed, m) for case, seed in plan.GROUPS for m in ("S1", "S2")], "B")
    lookup = {(r["case"], r["task"]["seed"], r["task"]["method"]): r for r in registry(args)}
    added = [list(g) for g in plan.GROUPS if pass_for(args, lookup[(*g, "S2")]) and not pass_for(args, lookup[(*g, "G0")])]
    plan.frozen_json(args.work / "B-trigger.json", {"s2_new_pass": added, "ablation": bool(added)})
    if added:
        registered(args, "B-ablations", [job(args, case, seed, m) for case, seed in plan.PREFLIGHT for m in ("B-raw", "B-path")], "B-ablation")
    for stage, groups in (("C-preflight", plan.PREFLIGHT), ("C-generators", [x for x in plan.GROUPS if x not in plan.PREFLIGHT])):
        registered(args, stage, [job(args, case, seed, m) for case, seed in groups for m in ("G1", "G2", "G3", "G4")], "C")
        check_search(args, stage)
    factorial(args)


def points(rows):
    return [tuple(float(row[d]) for d in "xyz") for row in rows]


def check_search(args, stage):
    for rec in (r for r in registry(args) if r["stage"] == stage):
        task = rec["task"]
        folder = trial_dir(args, rec)
        if (folder / "limited.csv").exists():
            continue
        candidates = e32.table(folder / "online-pool.csv")
        if len(candidates) != 256 or [int(r["index"]) for r in candidates] != list(range(256)):
            raise ValueError(f"Native queries do not match E33 budget: {task['id']}")
        gen = task["generator"]
        origin = args.work / "evaluator/A-density" / f"{task['scene']}-{task['seed']}"
        if gen == "G1":
            if points(candidates) != points(e32.table(origin / "H.csv")[:256]):
                raise ValueError("G1 changed the frozen low-discrepancy prefix")
            continue
        common = e32.table(origin / "U.csv")[:112]
        observed = [r for r in candidates if r["source"] in ("common_seed", "global_reserve")]
        if points(observed) != points(common):
            raise ValueError(f"Shared 64+48 sequence differs: {task['id']}")
        if gen == "G3":
            trace = e32.table(folder / "graph-frontier.csv")
            probed = [r for r in trace if r["event"] == "queried"]
            if sorted(int(r["child"]) for r in probed) != [i for i, r in enumerate(candidates) if r["source"] == "grid"]:
                raise ValueError("G3 attempted to score an unqueried grid position")
            if any(int(r["parent"]) >= int(r["child"]) for r in probed):
                raise ValueError("G3 native column exists before its parent")
        if gen == "G4":
            trace = e32.table(folder / "octree-cells.csv")
            probed = [r for r in trace if r["event"] == "child_queried"]
            if [int(r["representative"]) for r in probed] != [i for i, r in enumerate(candidates) if r["source"] == "octree"]:
                raise ValueError("G4 did not tie every observed cell score to a real query")
            if any(r["score"] for r in trace if r["event"] == "final_unknown"):
                raise ValueError("G4 invented a score for an unknown cell")


def factorial(args):
    evaluator = args.work / "evaluator"
    captures = e32.call(args, evaluator, "D-targets", "capture", [
        e32.task(case, case, e32.CASES[case][0], e32.CASES[case][1], (0, 1, 2), rig=truth_for(args, case))
        for case, _ in plan.D_GROUPS])
    jobs = []
    scales = {}
    for case, seed in plan.D_GROUPS:
        tag = f"{case}-v012"
        native = captures / case
        plan.stage(args, case, native / "pixels.rgb", tag)
        ref = e32.load(args.work / "reference/evaluator/core-train" / case / "render.json")
        scales[case] = dict(v0=ref["scale"], v012=e32.load(native / "render.json")["scale"])
        for selection, lm in itertools.product((1, 3), repeat=2):
            c = case if selection == 1 else tag
            l = case if lm == 1 else tag
            ident = f"D-{case}-{seed}-C{selection}-L{lm}"
            jobs.append(job(args, case, seed, "U64", ident=ident, views=(0,) if lm == 1 else (0, 1, 2), target_id=l,
                            candidate_views=[0] if selection == 1 else [0, 1, 2], candidate_target_id=c,
                            candidate_target_hash=e32.sha_file(args.work / "blind/targets" / f"{c}.rgb"), fixed_scale=ref["scale"]))
    plan.frozen_json(args.work / "D-scales.json", scales)
    output = registered(args, "D-views", jobs, "D")
    for first, second in zip(jobs[::2], jobs[1::2]):
        a, b = (e32.load(output / j["id"] / "result.json") for j in (first, second))
        if a["initial_hash"] != b["initial_hash"]:
            anchors = a["initial"], b["initial"]
            p = max(math.dist(xyz(v), xyz(w)) for v, w in zip(*anchors))
            power = max(abs(v["intensity"] / w["intensity"] - 1) for v, w in zip(*anchors))
            if p > 0 or power > 1e-6:
                raise ValueError(f"D cannot compare different physical candidate rigs: {first['id']}")


def independent_options(scene, k, kind, seed):
    rng = random.Random(seed)
    x, z = (3.35, 3.25) if scene == "room" else (3.95, 3.00)
    for _ in range(160):
        rig = []
        while len(rig) < k:
            y = rng.uniform(2.59, 2.76) if kind == "near" else rng.uniform(.83, 2.25)
            p = (rng.uniform(-x, x), y, rng.uniform(-z, z))
            if any(math.dist(p, xyz(l)) < .9 for l in rig):
                continue
            rig.append(e32.lamp(p, math.exp(rng.uniform(math.log(1.2), math.log(5.0)))))
        yield {"lamps": rig}


def confirmation_plan(args):
    dev = [r for r in registry(args) if r["scope"] in ("A", "B", "C")]
    counts = {m: [pass_for(args, r) for r in dev if r["task"]["method"] == m]
              for m in ("U64", "G0", "U512", "S1", "S2", "G1", "G2", "G3", "G4")}
    if any(len(v) != 8 for v in counts.values()):
        raise ValueError("E may only freeze after complete A/B/C pairs")
    base = counts["U64"]
    preference = {m: i for i, m in enumerate(("U64", "G0", "G1", "S1", "G2", "S2", "G3", "G4", "U512"))}
    ranking = sorted(counts, key=lambda m: (-sum(counts[m]), sum(a and not b for a, b in zip(base, counts[m])),
                                           plan.ALGORITHMS[m][2], preference[m]))
    chosen = ranking[0] if sum(counts[ranking[0]]) > sum(base) else "U64"
    generator, selector, size = plan.ALGORITHMS[chosen]
    matched = next((m for m, a in plan.ALGORITHMS.items() if a == ("G0", selector, size)), None)
    arms = list(dict.fromkeys(["U64", chosen] + ([matched] if matched and matched != chosen else [])))
    group_order = [[r["case"], r["task"]["seed"]] for r in dev if r["task"]["method"] == "U64"]
    frozen = {"chosen": chosen, "same_selector_uniform": matched, "methods": arms, "development_group_order": group_order,
              "development_passes": {m: sum(v) for m, v in counts.items()}, "development_outcomes": counts, "rank": ranking,
              "generator": generator, "selector": selector, "queries": size}
    plan.frozen_json(args.work / "E-freeze.json", frozen)
    return frozen


def confirm_targets(args, cases, stage):
    evaluator = args.work / "evaluator"
    sources = e32.call(args, evaluator, stage, "capture", [
        e32.task(case, case, scene, k, (0,), method=kind, seed=seed,
                 rig_options=list(independent_options(scene, k, kind, seed)))
        for case, (scene, k, kind, seed) in cases.items()])
    e32.call(args, evaluator, stage + "-held", "capture", [
        e32.task(case, case, scene, k, (3, 4), rig=e32.load(sources / case / "rig.json")["lamps"])
        for case, (scene, k, _, _) in cases.items()])
    target_hashes = {case: plan.stage(args, case, sources / case / "pixels.rgb") for case in cases}
    plan.frozen_json(args.work / f"{stage}-identity.json", target_hashes)


def confirm(args):
    frozen = confirmation_plan(args)
    confirm_targets(args, plan.INDEPENDENT, "E-targets")
    density(args, plan.E_SEEDS)
    registered(args, "E-confirm", [job(args, case, seed, m, plan.INDEPENDENT) for case in plan.INDEPENDENT
                                   for seed in plan.E_SEEDS for m in frozen["methods"]], "E")
    records = [r for r in registry(args) if r["scope"] == "E"]
    result = {(r["case"], r["task"]["seed"], r["task"]["method"]): pass_for(args, r) for r in records}
    pairs = list(itertools.product(plan.INDEPENDENT, plan.E_SEEDS))
    chosen = frozen["chosen"]
    gain = [g for g in pairs if result[(*g, chosen)] and not result[(*g, "U64")]]
    loss = [g for g in pairs if result[(*g, "U64")] and not result[(*g, chosen)]]
    matched = frozen["same_selector_uniform"]
    matched_gain = [g for g in pairs if result[(*g, chosen)] and not result[(*g, matched)]] if matched else []
    matched_loss = [g for g in pairs if result[(*g, matched)] and not result[(*g, chosen)]] if matched else []
    stable = sum(result[(*g, "U64")] for g in pairs) >= 6 and len({g[0] for g in pairs if result[(*g, "U64")]}) == 4
    expanded = (bool(len(gain) >= 2 and len({g[0] for g in gain}) >= 2 and not loss) if chosen != "U64" else stable)
    decision = dict(new_pass=[list(g) for g in gain], new_fail=[list(g) for g in loss], stable_c1=stable,
        same_selector_extra_pass=[list(g) for g in matched_gain], same_selector_new_fail=[list(g) for g in matched_loss],
        advanced=expanded, condition="two added passes across independent GT with no losses, or baseline-only stability")
    plan.frozen_json(args.work / "E-gate.json", decision)
    scale_experiment(args, frozen, decision)


def scale_experiment(args, frozen, decision):
    trigger = "independent_candidate_gain" if decision["advanced"] and frozen["chosen"] != "U64" else (
        "stable_frozen_C1" if decision["stable_c1"] else "not_triggered")
    methods = list(dict.fromkeys(("U64", frozen["chosen"]))) if trigger != "not_triggered" else []
    plan.frozen_json(args.work / "E7-scale-gate.json", dict(trigger=trigger, methods=methods,
        condition="independent gain across two GT, or frozen C1 >=6/8 and successes on all four independent GT", exploratory=True))
    if methods:
        confirm_targets(args, plan.SEVEN, "E-seven-targets")
        registered(args, "E-seven", [job(args, case, seed, m, plan.SEVEN) for case in plan.SEVEN for seed in plan.E_SEEDS
                                     for m in methods], "E7")


def execute(args):
    if args.stage in ("develop", "all"):
        develop(args)
    if args.stage in ("confirm", "all"):
        confirm(args)
    if args.stage in ("evaluate", "all"):
        from blackbox_e33c_report import evaluate
        if args.stage == "evaluate" and (args.work / "E-gate.json").is_file():
            scale_experiment(args, e32.load(args.work / "E-freeze.json"), e32.load(args.work / "E-gate.json"))
        evaluate(args)
