"""E35-C Support selection, nested pool scaling, natural validation and geometry pairs."""

import argparse
from collections import defaultdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
import struct
from types import SimpleNamespace
import zipfile

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_metrics import distance, xyz
from blackbox_e32c_report import write_csv
from blackbox_e33c_report import write_json
import blackbox_e34c as e34
from blackbox_e34c_experiments import basic_task, candidate_task, scored_trial, values, write_jsonl
from blackbox_e34c_scene import external_task, install as install_inside

ROOT = e32.ROOT
WORK = ROOT / "results/e35c"
DEST = ROOT / "docs/blackbox-e35-c"
E34 = "2f4901d5fe9acc691165531ac19463db9d825c8f"
SEEDS = (3301, 3319, 3337, 3359)
D_SEEDS = (3509, 3527, 3541)
SELECTORS = ("S0", "S-B16", "S-Swap", "S-HardTop8")
NATURAL = (("e34-stage-three", 3433, "covered"), ("e33-room-seven", 3319, "covered"), ("e33-complex-seven", 3319, "incomplete"))


def preregister(args):
    path = args.work / "preregistration.json"
    spec = e32.sha_file(args.spec) if args.spec else e32.load(path)["spec_sha256"]
    data = dict(experiment="E35-C", spec_sha256=spec, e34_commit=E34, e33_commit=e34.BASE, e32_o=e34.OPT, l0=e32.BASE,
        engine="2022.3.62f3c1/URP 14.0.12 D3D11", hdr_size=[448, 256], point="white fixed K", power=[.055, 9], range_m=9,
        candidate_guidance_seconds=60, recovery_seconds=300, hard_finalist_cap=8, physical_success=[.05, .05],
        seeds=list(SEEDS), new_geometry_seeds=list(D_SEEDS), A=dict(selectors=list(SELECTORS), uniform_prefix=249, injected=7,
            shuffle_seed="System.Random(seed XOR 0x35C8129) Fisher-Yates", support_pass="at least 6 exact injected positions on 3 seeds",
            recovery_pass="at least 2 paired new recoveries against S0", B16=dict(width=16, expansions=8, proposals="Signed Log tangent rank", prune="full frame Signed Log"),
            swap=dict(sweeps=2, one_out=8, two_out=2, refill=1, prune="full frame Signed Log"),
            combined="top eight deduplicated S0 and alternative supports by full-frame Signed Log, followed by native Hard",
            selection_tie_break="most physical passes, at least six injections on most seeds, smaller median selected bottleneck, then simpler selector"),
        B=dict(counts=[256, 512, 1024], selector="S0", strict_prefix=True, reference="frozen E34 Complex K7-C seed 3301"),
        C=dict(cases=[list(x) for x in NATURAL], pool_count=256, injected=0),
        D=dict(cases_per_geometry=[2, 3], paired_methods=[64, 256], held_out=True, tie_improvement=.20, tie_pair_losses_allowed=0,
            candidate_seconds_max=60, corpus="two publisher-authored new geometries plus four frozen E34 pairs"),
        E=dict(modes=["Signed Log", "Raw negative control"], native_final=True), mesh_free=False, online_multiview=False)
    e32.dump(path, data)


def verified_reference(name):
    path = e34.DEST / name
    if e32.sha_file(path) != e32.sha(e32.git("show", f"{E34}:docs/blackbox-e34-c/{name}")):
        raise ValueError(f"Published E34 reference changed: {name}")
    return path


def build_task(hist, ident, case, seed, method, count, selector, **inputs):
    job = candidate_task(basic_task(hist, ident, case), method, seed, count, **inputs)
    job["selector"] = selector
    return job


def point_key(coords):
    return struct.pack("<3f", *coords)


def prefix_hash(rows, n):
    return sha256(b"".join(point_key(values(row)) for row in rows[:n])).hexdigest()


def dictionary_hash(rows):
    return sha256(b"".join(bytes.fromhex(r["column_sha256"]) for r in rows)).hexdigest()


def compare_order(rows, metric):
    target = min(rows, key=lambda r: (float(r["hard_F"]), int(r["proxy_order"])))
    predicted = min(rows, key=lambda r: (float(r[metric]), int(r["proxy_order"])))
    tested = inversions = 0
    for a, b in itertools.combinations(rows, 2):
        diff = float(a[metric]) - float(b[metric]); hard = float(a["hard_F"]) - float(b["hard_F"])
        if abs(diff) <= 1e-9 or abs(hard) <= 1e-9:
            continue
        tested += 1
        inversions += diff * hard < 0
    return dict(predictor=metric, comparable_pairs=tested, inversions=inversions, proxy_top1=predicted["ids"], native_top1=target["ids"],
                top1_exact=int(predicted["ids"] == target["ids"]), top1_F_tie=int(abs(float(predicted["hard_F"])-float(target["hard_F"])) <= 1e-9))


def receipt(job, directory, gt, phase, oracle=False):
    folder = directory / job["id"]
    if (folder / "limited.csv").is_file():
        raise ValueError(f"E35 {job['id']} hit the candidate time budget before L0")
    trial, start = scored_trial(job, folder, gt)
    pool = e32.table(folder / "online-pool.csv")
    rank = e32.table(folder / "support-rerank.csv")
    budget = e32.table(folder / "e35-budget.csv")[0]
    actual = [r for r in rank if r["chosen"] == "True"]
    if len(actual) != 1 or int(budget["hard_rerank_images"]) != len(rank) or not 1 <= len(rank) <= 8:
        raise ValueError(f"Invalid E35 native finalists: {job['id']}")
    if float(actual[0]["hard_F"]) > min(float(r["hard_F"]) for r in rank) + 1e-12 or abs(trial["initial_Hard_F"] - float(actual[0]["hard_F"])) > 1e-12:
        raise ValueError(f"Native Hard top-1 receipt disagrees with L0 entry: {job['id']}")
    shots = e32.table(folder / "draws.csv")
    counts = lambda stage: sum(int(r["group_cameras"]) for r in shots if r["stage"] == stage)
    if counts("support_hard_rerank") != len(rank) or counts("dictionary") != int(budget["olat_images"]) or \
       counts("dictionary")+int(budget.get("reused_olat_columns",0))!=len(pool) or \
       counts("dictionary_dark_prime")!=int(budget.get("dictionary_prime_images",0)) or \
       sum(int(r["group_cameras"]) for r in shots) != trial["total_images"]:
        raise ValueError(f"Native render ledger disagrees with E35 costs: {job['id']}")
    statuses = e32.load(folder / "scene.json")
    nearest = distance(gt,[values(r) for r in pool]).min(axis=1)
    trial.update(source="E35-C", phase=phase, selector=job["selector"], oracle_diagnostic=int(oracle),
                 scene_hash=statuses["scene_hash"], cameras=len(job["views"]), pool_digest=prefix_hash(pool, len(pool)),
                 pool_per_lamp_nearest_cm=";".join(f"{v:.9g}" for v in nearest),
                 selected_complete_60=int(trial["initial_bottleneck_position_cm"]<=60),
                 selected_collider_legal=1,
                 prefix_64=prefix_hash(pool, 64), prefix_256=prefix_hash(pool, 256) if len(pool) >= 256 else "",
                 prefix_512=prefix_hash(pool, 512) if len(pool) >= 512 else "", dictionary_sha256=dictionary_hash(pool),
                 candidate_under_60=int(trial["candidate_seconds"]<=60), proxy_mapped_F=float(actual[0]["log_proxy_F"]),
                 nnls_converged=actual[0]["nnls_converged"], nnls_kkt=float(actual[0]["nnls_kkt"]),
                 **{k:float(v) if k.endswith("_s") else int(v) for k,v in budget.items()})
    if oracle:
        lookup = {point_key(xyz(r)) for r in gt}
        got = {point_key(xyz(r)) for r in start["rig_native_parameters"]}
        if sum(point_key(values(r)) in lookup for r in pool) != len(gt) or any(r["source"]!="uniform" for r in pool):
            raise ValueError("Oracle labels or exact positions differ in E35-A")
        trial.update(injected_pool_count=len(lookup),injected_selected_count=len(got & lookup),
                     support_precision=len(got & lookup)/len(got), support_recall=len(got & lookup)/len(lookup))
    start.update(source="E35-C", phase=phase, selector=job["selector"], oracle_diagnostic=int(oracle), nnls_kkt=trial["nnls_kkt"],
                 selected_ids=list(map(int, actual[0]["ids"].split(";"))), pool_digest=trial["pool_digest"],
                 dictionary_sha256=trial["dictionary_sha256"])
    compare = [dict(id=job["id"], phase=phase, case=job["case_id"], seed=job["seed"], selector=job["selector"], diagnostic=int(oracle),
                    shortlist=len(rank), hard_images=len(rank), hard_seconds=trial["hard_rerank_s"], **compare_order(rank, metric))
               for metric in ("log_proxy_F", "raw_proxy_F")]
    return trial, start, compare


def run(args, part, jobs, gt, *, oracle=False):
    root = args.work / ("evaluator/oracle" if oracle else "blind")
    if oracle:
        for case in {j["case_id"] for j in jobs}:
            file = args.work / "blind/targets" / (case+".rgb")
            e34.put(root / "targets" / file.name, file.read_bytes())
    out = e32.call(args, root, part, "e35-oracle-pool" if oracle else "e35-run", jobs)
    collected = [receipt(j, out, gt[j["case_id"]], part, oracle) for j in jobs]
    trials = [a for a,_,_ in collected]; starts = [b for _,b,_ in collected]; ranks = [c for _,_,rows in collected for c in rows]
    write_json(args.work / (part+"-collected.json"), dict(trials=trials, starts=starts, ranks=ranks))
    return trials, starts, ranks


def matched_dictionaries(trials):
    grouped = defaultdict(list)
    for row in trials:
        grouped[row["case"], row["seed"]].append(row)
    for key, rows in grouped.items():
        for item in ("pool_digest", "dictionary_sha256", "target_hash", "camera_sha256", "scene_hash"):
            if len({r[item] for r in rows}) != 1:
                raise ValueError(f"Paired selectors did not see the same {item}: {key}")


def support(args, hist):
    case = e34.SEVEN[0]
    k7 = e32.table(verified_reference("k7-oracle-ladder.csv"))
    controls = [r for r in k7 if r["method"] in ("K7-A", "K7-B")]
    if len(controls) != 4 or any(r["final_pass_physical"] != "1" for r in controls):
        raise ValueError("E34 exact/NNLS controls are missing or failed")
    # Split a single real first seed into its own immutable batch to verify the actual render and memory path.
    outputs = []
    for batch, seeds in (("A-preflight", SEEDS[:1]), ("A-support", SEEDS[1:])):
        jobs = [build_task(hist, f"A-room-seven-{seed}-{selector}", case, seed, selector, 256, selector,
                           pool_override=[r["p"] for r in hist["truth"][case]]) for seed, selector in itertools.product(seeds, SELECTORS)]
        outputs.append(run(args, batch, jobs, hist["truth"], oracle=True))
    trials, starts, ranks = [a+b for a,b in zip(*outputs)]
    matched_dictionaries(trials)
    baselines = {r["seed"]:r for r in trials if r["selector"] == "S0"}
    order = {name:i for i,name in enumerate(SELECTORS)}
    decisions = []
    for method in SELECTORS:
        items = [r for r in trials if r["selector"] == method]
        decision = dict(method=method, successes=sum(r["final_pass_physical"] for r in items), at_least_6=sum(r["injected_selected_count"]>=6 for r in items),
                        new_pass=sum(r["final_pass_physical"]>baselines[r["seed"]]["final_pass_physical"] for r in items),
                        new_fail=sum(r["final_pass_physical"]<baselines[r["seed"]]["final_pass_physical"] for r in items),
                        median_selected_cm=float(np.median([r["initial_bottleneck_position_cm"] for r in items])))
        decision["admitted_oracle"] = decision["at_least_6"]>=3 and decision["new_pass"]>=2
        decisions.append(decision)
    alt = min(decisions[1:], key=lambda r:(-r["successes"], -r["at_least_6"], r["median_selected_cm"], order[r["method"]]))
    e32.dump(args.work / "A-gates.json", dict(controls=controls, methods=decisions, selected_for_natural=alt["method"], oracle_gate=alt["admitted_oracle"]))
    write_csv(args.report / "selection-ablation.csv", trials)
    write_csv(args.report / "k7-support-recall.csv", [{k:r[k] for k in ("id","case","seed","selector","injected_selected_count","support_precision","support_recall","initial_lamp_position_cm","initial_lamp_relative_I","final_pass_physical")} for r in trials])
    print("A 16 Room K7 trials; natural probe",alt["method"],flush=True)
    return trials, starts, ranks


def scale(args, hist):
    case = e34.SEVEN[1]
    jobs = [build_task(hist, f"B-complex-seven-{seed}-U{count}", case, seed, f"U{count}", count, "S0")
            for seed,count in itertools.product(SEEDS,(256,512,1024))]
    trials, starts, ranks = run(args, "B-scale", jobs, hist["truth"])
    out = args.work / "blind/B-scale"
    old = zipfile.ZipFile(e34.REF / "native-evidence.zip")
    try:
        for seed in SEEDS:
            pool = [e32.table(out / f"B-complex-seven-{seed}-U{m}" / "online-pool.csv") for m in (256,512,1024)]
            if any(prefix_hash(a,len(a))!=prefix_hash(b,len(a)) or dictionary_hash(a)!=dictionary_hash(b[:len(a)]) for a,b in zip(pool,pool[1:])):
                raise ValueError(f"B enlarged pool changed the original positions or OLAT columns for {seed}")
            if seed in SEEDS[:2]:
                before = e34.unpack_csv(old.read(f"{case}-{seed}-G0/online-pool.csv"))
                if prefix_hash(before,256)!=prefix_hash(pool[0],256):
                    raise ValueError(f"B changed the historical U256 positions for {seed}")
    finally:
        old.close()
    oracle = next(r for r in e32.table(verified_reference("k7-oracle-ladder.csv")) if r["id"] == f"{case}-3301-K7-C")
    e32.dump(args.work / "B-gate.json", dict(oracle_reference=oracle, strict_nested_prefixes=True, metrics=[dict(queries=m,
        complete_60=sum(r["pool_full_60"] for r in trials if r["queries"]==m), successes=sum(r["final_pass_physical"] for r in trials if r["queries"]==m)) for m in (256,512,1024)]))
    write_csv(args.report / "k7-pool-scale.csv", trials + [dict(**oracle, oracle_diagnostic=1)])
    print("B 12 arms, verified 256/512/1024 nested responses",flush=True)
    return trials, starts, ranks


def natural(args, hist):
    selected = e32.load(args.work / "A-gates.json")["selected_for_natural"]
    inside = install_inside(SimpleNamespace(project=args.project, work=e34.WORK, report=e34.DEST))
    old_starts = {r["id"]:r for r in map(json.loads, verified_reference("new-scene-initial-rigs.jsonl").read_text(encoding="utf-8").splitlines())}
    truth = hist["truth"].copy()
    with zipfile.ZipFile(verified_reference("new-scene-blind-inputs.zip")) as z:
        e34.put(args.work / "blind/targets/e34-stage-three.rgb", z.read("targets/e34-stage-three.rgb"))
    with zipfile.ZipFile(verified_reference("new-scene-offline-evaluator.zip")) as z:
        truth.update(json.loads(z.read("D-frozen-gt.json")))
    historical_jobs, shared_jobs = [], []
    for case, seed, _ in NATURAL:
        for method in ("S0", selected):
            ident = f"C-{case}-{seed}-{method}"
            if case in hist["truth"]:
                task = build_task(hist, ident, case, seed, method, 256, method)
                historical_jobs.append(task)
            else:
                old = old_starts[f"{case}-{seed}-G0"]
                task = candidate_task(external_task(inside, ident+"-common", case, old["k"], target_hash=old["target_hash"]), method, seed, 256)
                task["selector"] = method
                task.update(shared_columns=f"{case}-{seed}",write_shared_columns=method=="S0")
                shared_jobs.append(task)
    stable = args.work/"blind/C-natural"
    if all((stable/j["id"]/"complete").is_file() for j in historical_jobs):
        records=[receipt(j,stable,truth[j["case_id"]],"C-natural") for j in historical_jobs]
        observed=([r[0] for r in records],[r[1] for r in records],[q for r in records for q in r[2]])
    else:
        observed=run(args,"C-natural-stable",historical_jobs,truth)
    shared=run(args,"C-natural-common",shared_jobs,truth)
    trials,starts,ranks=[a+b for a,b in zip(shared,observed)]
    matched_dictionaries(trials)
    for row in trials:
        case, seed = row["case"], row["seed"]
        row["natural_control"] = next(category for c,s,category in NATURAL if c==case and s==seed)
        target_archive = verified_reference("native-evidence.zip") if case.startswith("e34-") else e34.REF / "native-evidence.zip"
        with zipfile.ZipFile(target_archive) as z:
            old_pool = e34.unpack_csv(z.read(f"{case}-{seed}-G0/online-pool.csv"))
        if row["pool_digest"] != prefix_hash(old_pool,256):
            raise ValueError(f"Natural validation changed historical G0 positions: {case}/{seed}")
        row["selected_set_lost_available_60cm_coverage"] = int(row["pool_full_60"] and row["initial_bottleneck_position_cm"]>60)
        if row["selector"]=="S0" and row["natural_control"]=="covered" and not row["selected_set_lost_available_60cm_coverage"]:
            raise ValueError(f"Natural coverage failure did not replay: {case}/{seed}")
    pairs = []
    for case, seed, category in NATURAL:
        x,y = [r for r in trials if r["case"]==case and r["seed"]==seed]
        pairs.append(dict(case=case, seed=seed, category=category, alternative=selected, S0_pass=x["final_pass_physical"], alt_pass=y["final_pass_physical"],
                          S0_lost=x["selected_set_lost_available_60cm_coverage"], alt_lost=y["selected_set_lost_available_60cm_coverage"]))
    focused = [p for p in pairs if p["category"]=="covered"]
    fewer = sum(r["alt_lost"] for r in focused)<sum(r["S0_lost"] for r in focused)
    no_loss = sum(r["alt_pass"] for r in focused)>=sum(r["S0_pass"] for r in focused)
    alt_pass = sum(r["alt_pass"] > r["S0_pass"] for r in focused)
    e32.dump(args.work / "C-gate.json", dict(pairs=pairs, reduces_support_loss=fewer, physical_success_not_lower=no_loss,
        paired_new_physical_successes=alt_pass, promote_selector=bool(fewer and no_loss and alt_pass>0 and e32.load(args.work / "A-gates.json")["oracle_gate"]),
        shared_dictionary_sha256=e32.sha_file(args.work/"blind/dictionaries/e34-stage-three-3433.f32")))
    write_json(args.work/"C-natural-validated-collected.json",dict(trials=trials,starts=starts,ranks=ranks))
    write_csv(args.report / "natural-pool-selector.csv", trials)
    print("C six natural-pool arms",flush=True)
    return trials, starts, ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("support","scale","natural","small","stage-scenes","inspect-scenes","geometry-preflight","geometry","report","all"))
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--report", type=Path, default=DEST)
    parser.add_argument("--unity", type=Path, default=e32.LOCAL_UNITY)
    parser.add_argument("--project", type=Path, default=e32.PROJECT)
    parser.add_argument("--code-commit")
    args = parser.parse_args()
    for name in ("work","report","unity","project"):
        setattr(args,name,getattr(args,name).resolve())
    if not args.unity.is_file():
        parser.error("Provide Unity 2022.3.62f3c1 via --unity")
    if not args.spec and not (args.work / "preregistration.json").is_file():
        parser.error("Initial freeze requires --spec")
    if any(not (args.project / "Assets/Scenes" / f"{s}.unity").exists() for s in e32.SCENES.values()):
        e32.restore(args.project)
    args.report.mkdir(parents=True,exist_ok=True)
    preregister(args)
    if args.phase in ("stage-scenes","inspect-scenes"):
        from blackbox_e35c_scene import inspect, stage
        sources = stage(args)
        if args.phase=="inspect-scenes":
            inspect(args,sources)
        return
    if args.phase=="geometry-preflight":
        from blackbox_e35c_scene import audit, frozen_fixtures, render_targets
        configs,truth=frozen_fixtures(args)
        audit(args,configs,truth,"D-geometry-preflight")
        render_targets(args,configs,truth)
        return
    hist = e34.historic(args)
    if args.phase in ("support","small","all"): support(args,hist)
    if args.phase in ("scale","small","all"): scale(args,hist)
    if args.phase in ("natural","small","all"): natural(args,hist)
    if args.phase in ("geometry","report","all"):
        from blackbox_e35c_report import finish
        finish(args, hist)


if __name__ == "__main__":
    main()
