"""Verify and publish compact E32-O evidence (no render cache or intermediate screenshots)."""
import argparse
import collections
import hashlib
import json
import math
import shutil
import subprocess
import zipfile
import statistics as stats
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from blackbox_e24 import ROOT
from blackbox_e26 import dump, read, rows
from blackbox_e29 import sha
from blackbox_e29_report import decode_target, zip_sources
from blackbox_e31_report import table
from blackbox_e32_o import BASE, BACKEND, History


THRESHOLDS = [(cm, deg) for cm in (5, 10, 20, 30, 60) for deg in (2, 5, 10, 25)]
LOG_POWER = math.log(9 / .055)
EVIDENCE_FILES = (
    "result.json", "frozen-render-inputs.json", "scene.json", "target.csv", "layout-audit.csv", "observation-cameras.csv",
    "e32-target-repeat.csv", "e32-initial-errors.csv", "view-metrics.csv", "budget-queries.csv", "budget-candidates.csv",
    "termination-trials.csv", "profiling.csv", "e32-models.csv", "e32-model-relation.csv", "e32-curve.csv",
    "e32-native-rigs.json", "e32-response.csv",
)


def csv(path):
    return list(rows(path)) if path.is_file() else []


def fmax(values, default=0):
    return max(values, default=default)


def wilson(k, n):
    if n == 0:
        return None, None
    z = 1.959963984540054
    p = k/n
    denom = 1 + z*z/n
    mid = (p + z*z/(2*n))/denom
    radius = z/denom * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return max(0., mid-radius), min(1., mid+radius)


def rig_arrays(c, theta, desc):
    x = np.asarray(theta)
    n = int(desc["lamps"])
    ids = np.asarray(c["active"])
    xyz = x[:n*4].reshape(n,4)[ids,:3]
    span = np.array([desc["boundsMax"][k] - desc["boundsMin"][k] for k in "xyz"])
    if not np.all(span > 0):
        raise ValueError("Invalid native bounds")
    pos = xyz * span  # Translation is immaterial to positional error.
    log_i = x[:n*4].reshape(n,4)[ids,3] * LOG_POWER
    spots = c.get("e28Spots") or []
    d = np.zeros((len(ids),3))
    colors = c.get("e28Colors") or [c["mode"]]*n
    width = {"original":0, "colored":2, "white":1}
    ends = (n*4 + np.cumsum([0] + [width[k] for k in colors])).tolist()
    color = np.array([list(x[ends[i]:ends[i+1]])+[0]*(2-width[colors[i]]) for i in ids])
    color *= np.array([6 if colors[i] == "colored" else (1e6/2500-1e6/9000) if colors[i] == "white" else 0 for i in ids])[:,None]
    for i, k in enumerate(ids):
        if k in spots:
            offset = ends[-1] + 5*spots.index(k)
            d[i,:] = x[offset:offset+3]
    return pos, log_i, color, d, np.array([i in spots for i in ids])


def matching(c, theta, desc):
    p, l, col, d, types = rig_arrays(c, theta, desc)
    q, m, gt_col, e, _ = rig_arrays(c, c["truth"], desc)
    same_type = types[:,None] == types[None,:]
    cm = 100 * np.linalg.norm(p[:,None,:]-q[None,:,:], axis=2)
    dirs = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(d[:,None,:], e[None,:,:]),axis=2), d @ e.T))
    dirs = np.where(types[:,None] & types[None,:], dirs, 0.)
    a, b = linear_sum_assignment(np.where(same_type, cm, np.inf))
    logi = np.abs(l[a]-m[b])
    chroma = np.abs(col[a]-gt_col[b]).max(axis=1)
    coverage = {}
    for pmax, dmax in THRESHOLDS:
        eligible = same_type & (cm <= pmax+.0001) & (dirs <= dmax+.0001)
        i,j = linear_sum_assignment(~eligible)
        coverage[f"joint_{pmax}cm_{dmax}deg"] = int(eligible[i,j].sum())
    return dict(max_nearest_same_type_cm=float(np.where(same_type, cm, np.inf).min(axis=0).max()),
                hungarian_max_cm=float(cm[a,b].max()), hungarian_median_cm=float(np.median(cm[a,b])),
                hungarian_max_deg=fmax(dirs[a,b][types[a]]),
                hungarian_max_log_i=float(logi.max()), hungarian_max_chroma=float(chroma.max()), **coverage)


def candidate_gain(scan):
    """Compare a preregistered prefix at equal native endpoint camera cost, per state."""
    groups = {"model":[], "direct":[]}
    for r in scan:
        for side in ("plus", "minus"):
            if r[side+"_legal"] == "1":
                groups[r["group"]].append((r, side, float(r[f"f_{side}_half"])))
    n = min(map(len, groups.values()))
    if not n:
        return {"matched_evaluations_per_group": 0, "qualifying_directions": [], "raw_negative_directions": []}
    f0, noise = float(scan[0]["f0_half"]), float(scan[0]["noise"])
    tol = 5 * noise
    negative = collections.defaultdict(list)
    for r in scan:
        if r["symmetric"] == "1" and float(r["f_plus_half"]) + float(r["f_minus_half"]) - 2*f0 <= -tol:
            negative[r["direction"]].append(r["scale"])
    evidence = {name for name, scales in negative.items() if len(set(scales)) >= 2}
    matched = groups["model"][:n]
    best_direct = min(v for _,_,v in groups["direct"][:n])
    best_model = min(v for _,_,v in matched)
    dirs = sorted({r["direction"] for r,_,v in matched if r["direction"] in evidence and
                   v < min(best_direct, f0) - tol})
    return {"matched_evaluations_per_group":n, "best_model_half_f":best_model, "best_direct_half_f":best_direct,
            "best_model_drop":f0-best_model, "best_direct_drop":f0-best_direct,
            "raw_negative_directions":sorted(negative), "multiscale_directions":sorted(evidence), "qualifying_directions":dirs}


def as_vector(text):
    return [float(s) for s in text.split(";")] if text else []


def verify_native(a, c, r, path):
    q, b = csv(path/"budget-queries.csv"), csv(path/"budget-candidates.csv")
    if not q or not b:
        raise ValueError(f"{a['id']}: empty recovery ledger")
    count = 0
    for i, row in enumerate(q):
        count += int(row["query_images"])
        start, end = float(row["start_s"]), float(row["completed_s"])
        if count != int(row["total_images"]) or not start < 300 or end < start or (end > 300 and i != len(q)-1):
            raise ValueError(f"{a['id']}: invalid native dispatch at {count}")
        if int(row["query_images"]) != (1 if a.get("e32SingleView") else 3):
            raise ValueError(f"{a['id']}: held-out or wrong view count in online ledger")
    if count != r["cameras"] or r["targetSha256"] != c["target_sha256"] or sum(int(v["query_images"]) for v in q) > a["cap"]:
        raise ValueError(f"{a['id']}: wrong count, cap or frozen target")
    if r["optimizationSeconds"] > 300 + r["e31OverrunSeconds"] + .05:
        raise ValueError(f"{a['id']}: unexplained wall-budget overrun")
    for candidate in b:
        if (candidate["eligible"] == "1") != (float(candidate["completed_s"]) <= 300):
            raise ValueError(f"{a['id']}: wrong eligibility")
    eligible = [v for v in b if v["legal"] == v["eligible"] == "1"]
    winner = min(eligible, key=lambda v: float(v["f"]))
    if not math.isclose(float(winner["f"]),r["loss"],rel_tol=2e-13,abs_tol=1e-15) or not np.allclose(as_vector(winner["theta"]),r["final"],atol=4e-16,rtol=0):
        raise ValueError(f"{a['id']}: returned pose is not the legal native historical minimum")
    inp = read(path/"frozen-render-inputs.json")
    for label in ("initial", "truth"):
        v = np.asarray(inp[label],dtype="<f8")
        if not np.allclose(v,c[label],rtol=0,atol=4e-16):
            raise ValueError(f"{a['id']}: historical rig mismatch after native JSON round-trip ({label})")
    for flag, index in (("firstPassCamera", "pass"), ("firstIncumbentCamera", "incumbent")):
        first = next((s for s in eligible if s["pass"] == s[index] == "1"), None)
        if r[flag] != (int(first["images"]) if first else -1):
            raise ValueError(f"{a['id']}: first pass camera mismatch ({flag})")
    return eligible, inp


def advance_checkpoint(a,r,eligible):
    for kind, marks, key, last in (("image",[4725,9450,14175],"images",r["cameras"]),
                                  ("time",[60,120,180,240,300],"completed_s",r["optimizationSeconds"])):
        for mark in marks:
            seen = [v for v in eligible if float(v[key]) <= mark]
            win = min(seen,key=lambda v:float(v["f"])) if seen and mark <= last else None
            yield dict(arm=a["id"], kind=kind, mark=mark, status="measured" if win else "unreached", stop=r["stop"],
                       **({"images":win["images"],"elapsed_s":win["completed_s"],"native_loss":win["f"],"pass":win["pass"],"theta":win["theta"]} if win else {}))


def summary_trial(a,c,r,path):
    t = dict(arm=a["id"], stage=a["stage"], scene=c["scene"], views=1 if a.get("e32SingleView") else 3,
             status=("pass" if r.get("pass") else "fail") if r.get("status") == "completed" else "blocked",
             family=c.get("e32Family", ""), factor=c.get("e32Factor", ""), seed=c.get("e28InputSeed"),
             gt_seed=c.get("e28GtSeed"), tier_cm=100*c.get("e28Distance",0), tier_deg=c.get("e28PerturbDegrees",0),
             native_status=r.get("status","missing"), stop=r.get("stop"), reason=r.get("reason"),
             source_sha256=r.get("sourceSha256"), target_sha256=r.get("targetSha256"), frames_sha256=c.get("frames_sha256"),
             plan_initial_sha256=c.get("initial_sha256"), plan_gt_sha256=c.get("truth_sha256"), historical=c.get("e32Historical"),
             matched_refreeze_of=c.get("e32RefreezeOf"), active=c["active"], backend=BACKEND)
    if t["status"] == "blocked":
        return t, [], []
    eligible, inp = verify_native(a,c,r,path)
    repeated = csv(path/"e32-target-repeat.csv")
    initial = csv(path/"e32-initial-errors.csv")
    layout = csv(path/"layout-audit.csv")
    if len(repeated) != t["views"] or len(initial) != len(c["active"]) or {int(z["lamp"])-1 for z in layout} != set(c["active"]):
        raise ValueError(f"{a['id']}: incomplete target or lamp layout witness")
    if c.get("e28Axes") and len(layout) != sum(len(c["e28Axes"][i]) for i in c["active"]):
        raise ValueError(f"{a['id']}: an open component was dropped")
    held = [float(z["log_nrmse"]) for z in csv(path/"view-metrics.csv") if z["state"] == "initial" and z["role"] == "held" and int(z["view"]) >= 5]
    if len(held) != 2:
        raise ValueError(f"{a['id']}: missing independent held-out captures")
    t.update(dims=len(layout), train_scale=float(repeated[0]["scale"]), target_bytes_match=all(z["frozen_hash"] == z["first_hash"] == z["second_hash"] for z in repeated),
             training_view_hashes=[z["frozen_hash"] for z in repeated],
             captured_scale=float(repeated[0]["captured_scale"]) if "captured_scale" in repeated[0] else None,
             repeat_bytes_match=all(z["first_hash"] == z["second_hash"] for z in repeated),
             live_gt_max_raw=fmax(float(z["first_raw"]) for z in repeated), repeated_gt_max_raw=fmax(float(z["repeat_raw"]) for z in repeated),
             initial_legal=all(z["legal"] == "1" for z in initial), final_legal=r["legal"],
             initial_f=r["initialLoss"], final_f=r["loss"], initial_rms=math.sqrt(r["initialLoss"]), final_rms=math.sqrt(r["loss"]),
             initial_held_log=math.sqrt(stats.mean(z*z for z in held)), final_held_log=r["heldLog"],
             final_held_raw=r["heldRaw"], final_held_display=r["heldDisplay"],
             max_final_cm=r["maxCm"], med_final_cm=stats.median(r["positionCm"]), max_final_intensity=r["maxRelative"],
             max_final_color=r["maxColor"], max_final_deg=fmax(r["directionDegrees"]),
             first_pass_images=r["firstPassCamera"], first_pass_s=r["firstPassSeconds"],
             first_incumbent_images=r["firstIncumbentCamera"], first_incumbent_s=r["firstIncumbentSeconds"],
             optimization_s=r["optimizationSeconds"], images=r["cameras"], final_snapshot_sha256=hashlib.sha256(np.asarray(r["final"],dtype="<f8").tobytes()).hexdigest(),
             native_initial_sha256=inp["initialFloat64Sha256"], native_gt_sha256=inp["truthFloat64Sha256"],
             seconds=r["seconds"], audit_images=r["auditCameras"], acceptance_images=r["acceptanceCameras"],
             budget_s=r["e31BudgetSeconds"], setup_s=r["e31SetupSeconds"], retake_s=r["e31RetakesSeconds"],
             overrun_s=r["e31OverrunSeconds"], models=r["models"], accepted=r["accepted"],
             result_sha256=sha(path/"result.json"))
    for key, observations in [("cm", initial), ("deg", [z for z in initial if z["type"]=="Spot"]), ("log_i", initial), ("chroma", initial)]:
        field={"cm":"position_cm","deg":"direction_deg","log_i":"abs_log_i","chroma":"chroma"}[key]
        v=[float(z[field]) for z in observations]
        t[f"initial_max_{key}"], t[f"initial_med_{key}"] = fmax(v), stats.median(v) if v else 0
    scene = read(path/"scene.json")
    cameras=csv(path/"observation-cameras.csv")
    training_cameras=[{k:x[k] for k in ("view","width","height","world_to_camera","projection","gpu_projection")}
                      for x in cameras if int(x["view"])<t["views"]]
    if len(training_cameras)!=t["views"]:
        raise ValueError(f"{a['id']}: incomplete training camera receipt")
    objective=dict(backend=BACKEND,views=training_cameras,sha256=t["training_view_hashes"],scale=t["train_scale"])
    t["training_objective_sha256"]=hashlib.sha256(json.dumps(objective,sort_keys=True).encode()).hexdigest()
    t.update({f"initial_{k}":v for k,v in matching(c,r["initial"],scene).items()})
    t.update({f"final_{k}":v for k,v in matching(c,r["final"],scene).items()})
    return t, list(advance_checkpoint(a,r,eligible)), repeated


def envelope(trials, old, h):
    all_rows = []
    fields = ("cohort", "arm", "scene", "gt_seed", "seed", "family", "views", "tier_cm", "tier_deg", "status", "initial_max_cm", "initial_med_cm",
              "initial_max_deg", "initial_med_deg", "initial_max_log_i", "initial_med_log_i", "initial_max_chroma", "initial_med_chroma",
              "initial_f", "initial_held_log", "final_f", "final_held_log", "max_final_cm", "first_incumbent_s", "images", "target_sha256")
    for t in trials:
        if t["stage"] not in ("O-A", "O-B"):
            continue
        d = dict(cohort=t["stage"], **{k:t[k] for k in fields[1:] if k in t})
        d.update({k:v for k,v in t.items() if k.startswith(("initial_joint_","initial_hungarian_","initial_max_nearest_","final_joint_"))})
        d.update(operating_point=t["factor"] or ("neutral-point" if t["views"]==1 else "neutral-mixed"))
        all_rows.append(d)
    for ref in old:
        c = ref["case"]
        r = h.e31_result(ref["arm"])
        stage = h.trials[ref["arm"]]["stage"]
        desc = json.loads(h.member(f'arms/{ref["arm"]}/scene.json'))
        p, l, clr, d, types = rig_arrays(c,r["initial"],desc)
        q, m, gt_clr, e, _ = rig_arrays(c,r["truth"],desc)
        cm, li, color = 100*np.linalg.norm(p-q,axis=1), np.abs(l-m), np.abs(clr-gt_clr).max(axis=1)
        degs = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(d[types],e[types]),axis=1),np.sum(d[types]*e[types],axis=1)))
        all_rows.append(dict(cohort="E31-"+stage, arm=ref["arm"], scene=c["scene"], gt_seed=c["e28GtSeed"], seed=c["e28InputSeed"],
             family="color" if c["mode"]=="colored" else "fixed", views=3, tier_cm=c["e28Distance"]*100,tier_deg=c["e28PerturbDegrees"],
             status="pass" if ref["pass_"] else "fail", initial_max_cm=float(max(cm)),initial_med_cm=float(np.median(cm)),
             initial_max_deg=float(fmax(degs)), initial_med_deg=float(np.median(degs)),
             initial_max_log_i=float(max(li)), initial_med_log_i=float(np.median(li)),
             initial_max_chroma=float(max(color)), initial_med_chroma=float(np.median(color)),
             initial_f=r["initialLoss"], final_f=r["loss"], final_held_log=r["heldLog"], max_final_cm=r["maxCm"],
             first_incumbent_s=ref["first_incumbent_s"], images=ref["images"], target_sha256=ref["target_sha256"], operating_point="combined",
             **{f"initial_{k}":v for k,v in matching(c,r["initial"],desc).items()}))
    groups = collections.defaultdict(list)
    for t in all_rows:
        key = tuple(t[x] for x in ("cohort","scene","family","gt_seed","views","tier_cm","tier_deg","operating_point","target_sha256"))
        groups[key].append(t)
    for group in groups.values():
        completed = [t for t in group if t["status"] in ("pass","fail")]
        k = sum(t["status"] == "pass" for t in completed)
        lo, hi = wilson(k,len(completed))
        for row in group:
            row.update(cell_pass=k,cell_n=len(completed),cell_blocked=len(group)-len(completed),wilson95_low=lo,wilson95_high=hi,
                       cell_median_first_incumbent_s=stats.median(t["first_incumbent_s"] for t in completed if t["first_incumbent_s"]>=0) if k else None,
                       cell_median_final_f=stats.median(t["final_f"] for t in completed) if completed else None)
    return all_rows


def evidence_sheet(path, dest):
    files = [path/(s+suffix+".png") for suffix in ("-v0","-held") for s in ("gt","initial","final")]
    if not all(x.is_file() for x in files):
        return None
    w,h = 448,256
    canvas = Image.new("RGB", (3*w, 2*(h+25)),"#151820")
    draw = ImageDraw.Draw(canvas)
    for k,p in enumerate(files):
        x,y=k%3*w,k//3*(h+25)
        with Image.open(p) as im:
            canvas.paste(im.convert("RGB").resize((w,h),Image.Resampling.LANCZOS),(x,y+25))
        draw.text((x+9,y+6),("TRAIN" if k<3 else "HELD-OUT")+" | "+("GT","Initial","Best native F")[k%3],fill="white")
    dest.parent.mkdir(exist_ok=True,parents=True)
    canvas.save(dest,optimize=True)
    return dest


def run(args):
    out,dest=args.output,args.dest
    dest.mkdir(parents=True,exist_ok=True)
    h=History(out)
    design=read(out/"design.json")
    curvature=read(out/"design-oc.json")
    manifest=dict(experiment="E32-O", baseline=BASE, backend=BACKEND, protocol=design, curvature=curvature, batches={}, source={}, processes={})
    if args.requirements.is_file():
        manifest.update(requirements=args.requirements.name, requirements_sha256=sha(args.requirements))
    realized, jobs = {}, {}
    live = read(out/"design-or-match.json") if (out/"design-or-match.json").exists() else {"arms":[],"cases":{}}
    manifest["historical_target_recapture"] = live
    pair_paths=sorted(out.glob("design-view-pairs*.json"),key=lambda p:p.stat().st_mtime)
    pairs = read(pair_paths[-1]) if pair_paths else {"arms":[],"cases":{},"trigger_arms":[]}
    manifest["view_pair_protocol"] = pairs
    if (out/"design-view-pair-policy.json").is_file():
        manifest["view_pair_preregistration"]=read(out/"design-view-pair-policy.json")
    for p in sorted(out.glob("realized-*.json"),key=lambda p:(any(tag in p.stem for tag in ("-retry", "-resume")),p.name)):
        spec=read(p)
        manifest["batches"][p.stem]=spec
        realized.update(spec["cases"])
        for arm in spec["arms"]:
            jobs[arm["id"]] = spec["code"]
    for p in sorted(out.glob("source-*.json")):
        source=read(p)
        manifest["source"][source["code"]] = source
    process = []
    for p in sorted(out.glob("process-*.json")):
        value=read(p); manifest["processes"][p.stem]=value
        process.append(dict(arm=p.stem.removeprefix("process-"), stage="native-process", seconds=value["wall_seconds"], exit=value["return_code"]))
    trials, checkpoints, retakes, scans, models, relations, timing, kept = [], [], [], [], [], [], [], []
    responses, exported = [], []
    files={}
    for a in design["arms"] + live["arms"] + pairs["arms"] + curvature["arms"]:
        key=a["id"]
        d=out/"arms"/key
        c=realized.get(a["case"]) or design["cases"].get(a["case"]) or curvature["cases"].get(a["case"]) or live["cases"].get(a["case"]) or pairs["cases"][a["case"]]
        r=read(d/"result.json") if (d/"result.json").exists() else {"status":"missing","reason":"native receipt absent"}
        if r.get("status") == "completed" and (key not in jobs or r["sourceSha256"] != jobs[key]):
            raise ValueError(f"{key}: executed source does not match its frozen batch")
        if a["stage"] != "O-C2":
            t,k,s = summary_trial(a,c,r,d)
            if a["stage"].startswith("O-R") and t["status"] in ("pass","fail"):
                prior=c["e32Historical"]
                raw=h.e30.native_bytes(prior,"scene.json") if prior in h.e30.records else h.member(f"arms/{prior}/scene.json")
                past=json.loads(raw); now=read(d/"scene.json")
                t["historical_camera_match"]=all(past[k]==now[k] for k in ("viewPositions","viewRotations","width","height","renderer","unity","urp","graphics","colorSpace"))
            trials.append(t); checkpoints.extend(k); retakes.extend(s)
            timing.append({x:t[x] for x in ("arm","stage","status","stop","images","audit_images","acceptance_images","seconds","budget_s","optimization_s","setup_s","retake_s","overrun_s","models") if x in t})
        else:
            models_ = csv(d/"e32-models.csv")
            scan = csv(d/"e32-curve.csv")
            relation = csv(d/"e32-model-relation.csv")
            good = r.get("status")=="completed" and r["stop"]=="fixed_state_scan" and len(models_)==2 and len(relation)==1 and bool(scan)
            record=dict(arm=key,stage="O-C2",status="pass" if good else "blocked",stop=r.get("stop"),reason=r.get("reason"),control=c["e32Control"],
                        historical=c["e32Historical"], historical_images=c["e32HistoricalImages"], historical_s=c["e32HistoricalSeconds"],
                        target_sha256=r.get("targetSha256"), source_sha256=r.get("sourceSha256"))
            if good:
                if r["cameras"] != 0 or r["targetSha256"] != c["target_sha256"] or not np.allclose(r["initial"],c["initial"],atol=4e-16,rtol=0):
                    raise ValueError(f"{key}: diagnostic used the wrong target/pose or entered online ledger")
                n = 3
                for row in scan:
                    if int(row["cam_images"]) != n * sum(row[k]=="1" for k in ("plus_legal","minus_legal")):
                        raise ValueError(f"{key}: scan captured an illegal endpoint or lost camera provenance")
                record.update(candidate_gain(scan), scan_images=sum(int(s["cam_images"]) for s in scan), **{
                    k:float(relation[0][k]) for k in ("f0_half","noise","gradient_cos","view_gradient_cos_01","view_gradient_cos_02","view_gradient_cos_12")})
                record.update(target_mode=relation[0]["target_mode"], model_and_center_images=int(relation[0]["model_and_center_images"]))
                scans.extend(scan)
                models.extend(dict(m, **{k:v for k,v in record.items() if k != "arm"}) for m in models_)
            relations.append(record)
            timing.append(dict(arm=key,stage="O-C2",status=record["status"],stop=r.get("stop"),audit_images=r.get("auditCameras"),
                               diagnostic_s=r.get("optimizationSeconds"), seconds=r.get("seconds"),
                               scan_images=record.get("scan_images"), model_and_center_images=record.get("model_and_center_images")))
        for name in EVIDENCE_FILES:
            p=d/name
            if p.is_file():
                rel=p.relative_to(out).as_posix()
                kept.append((rel,p)); files[rel]=sha(p)
    evidence_cases={}
    for p in out.glob("realized-O-evidence*.json"):
        evidence_cases.update(read(p)["cases"])
    if evidence_cases:
        for key,c in evidence_cases.items():
            d=out/"arms"/key; receipt=d/"result.json"; origin=c["e32EvidenceOf"]
            r=read(receipt)
            evidence=d/"e32-native-rigs.json"
            data=csv(d/"e32-response.csv")
            if r.get("stop")!="native_evidence" or not evidence.is_file() or not data:
                raise ValueError(f"{key}: incomplete native rig evidence")
            actual=out/"arms"/origin/"result.json"
            if sha(actual)!=c["e32EvidenceReceipt"]:
                raise ValueError(f"{key}: replay receipt changed")
            rig=read(evidence)["rigs"]
            if not np.allclose(next(x["theta"] for x in rig if x["state"]=="final"),read(actual)["final"],rtol=0,atol=4e-16):
                raise ValueError(f"{key}: evidence re-rendered a different rig")
            exported.append(dict(arm=origin,receipt_sha256=sha(actual),evidence_sha256=sha(evidence)))
            responses.extend(dict(row,original_arm=origin) for row in data)
            timing.append(dict(arm=key,stage="O-evidence",status="pass",audit_images=r["auditCameras"],
                               diagnostic_s=r["optimizationSeconds"], seconds=r["seconds"]))
            for p in (receipt,evidence,d/"e32-response.csv"):
                rel=p.relative_to(out).as_posix(); kept.append((rel,p)); files[rel]=sha(p)
    table(dest/"lamp-response.csv",responses,("arm","original_arm","view","lamp","type","marginal_log_delta"))
    manifest["native_rig_exports"]=exported
    preflight=[]
    for p in sorted((out/"native-preflight-attempts").glob("*/result.json")):
        r=read(p); rel=p.relative_to(out).as_posix()
        preflight.append(dict(arm=r["id"],reason="Inherited mixed 'layout' token in pure Point MakeLayout; rejected before optimization",
                              images=r["cameras"],seconds=r["optimizationSeconds"], receipt=rel,sha256=sha(p)))
        kept.append((rel,p)); files[rel]=sha(p)
    manifest["superseded_preflight_attempts"]=preflight
    table(dest/"trials.csv",trials)
    table(dest/"initial-factor.csv",[t for t in trials if t["stage"]=="O-A"])
    table(dest/"recovery-envelope.csv",envelope(trials,design["e31_reference"],h))
    table(dest/"curvature-scan.csv",scans,("arm","direction","scale","status"))
    table(dest/"model-audit.csv",models,("arm","method","rank","gradient_norm"))
    table(dest/"curvature-states.csv",relations)
    table(dest/"input-repeat.csv",retakes)
    table(dest/"checkpoints.csv",checkpoints)
    table(dest/"timing.csv",timing+process)
    roles={"success_control":"C-recorded successful stop label or converged low training loss",
           "failure_high_residual":"non-success stop label, highest registered final training residual",
           "failure_low_residual":"non-success stop label, lowest registered final training residual",
           "displaced_candidate":"upper displacement from candidate-source proposal in C, without GT"}
    table(dest/"candidate-replay.csv",[dict(role=k,selection=v,**{f"input_{f}":"" for f in ("sha256","target_sha256","backend")},
                  status="blocked",reason=design["scopes"]["O-D"]["reason"]) for k,v in roles.items()])
    keyed={t["arm"]:t for t in trials}
    comparison=[]
    for arm in pairs["arms"]:
        a=keyed[arm["id"]]
        b=keyed[pairs["cases"][arm["case"]]["e32ViewPair"]]
        if a["status"]in ("pass","fail") and b["status"] in ("pass","fail"):
            if a["native_initial_sha256"]!=b["native_initial_sha256"] or a["train_scale"]!=b["train_scale"] or a["training_view_hashes"][0]!=b["training_view_hashes"][0]:
                raise ValueError(f"{a['arm']}: view comparison changed its frozen primary objective or rig")
        comparison.append(dict(one_view=b["arm"],three_view=a["arm"],one_status=b["status"],three_status=a["status"],
                               one_final_f=b.get("final_f"),three_final_f=a.get("final_f"),one_final_cm=b.get("max_final_cm"),three_final_cm=a.get("max_final_cm"),
                               one_held_log=b.get("final_held_log"),three_held_log=a.get("final_held_log"),
                               one_images=b.get("images"),three_images=a.get("images"),one_s=b.get("optimization_s"),three_s=a.get("optimization_s")))
    table(dest/"view-pairs.csv",comparison,("one_view","three_view","one_status","three_status"))
    counts={stage:{s:sum(t["stage"]==stage and t["status"]==s for t in trials) for s in ("pass","fail","blocked")} for stage in ("O-R","O-A","O-B","O-R-match","O-B-pair")}
    strong=[v["arm"] for v in relations if not v["control"] and v.get("qualifying_directions")]
    c2_measured=sum(v["status"]=="pass" for v in relations)
    regressions=[keyed.get(a["id"]+"-live",keyed[a["id"]]) for a in design["arms"] if a["stage"]=="O-R"]
    mismatch=[a["id"] for a in design["arms"] if a["stage"]=="O-R" and keyed[a["id"]].get("target_bytes_match") is False]
    c3 = {"measured_failed_states":sum(v["status"]=="pass" and not v["control"] for v in relations),
          "matched_cost_qualifying_states_before_confirmation":strong,
          "status":"blocked" if c2_measured != 6 or len(strong)>=2 else "not_triggered",
          "reason":"Requires six complete fixed scans and repeat verification in at least two failures with a better equal-cost endpoint"}
    gates={"O-R":{"status":"pass" if all(t["status"]=="pass" and t.get("repeat_bytes_match") and t.get("historical_camera_match") and
                                     (t.get("captured_scale") is None or math.isclose(t["train_scale"],t["captured_scale"],rel_tol=1e-6)) for t in regressions) and all(k+"-live" in keyed for k in mismatch) else "blocked" if any(t["status"]=="blocked" for t in regressions) or any(k+"-live" not in keyed for k in mismatch) else "fail",
                  "physical":sum(t["status"]=="pass" for t in regressions),"expected":4,"historical_bytes_differ":mismatch,"native_arms":[t["arm"] for t in regressions]},
           "O-A":{"status":"pass" if counts["O-A"]["blocked"]==0 else "blocked", "counts":counts["O-A"],"fixed_A4":"not_applicable"},
           "O-B":{"status":"pass" if counts["O-B"]["blocked"]==0 else "blocked", "counts":counts["O-B"],
                    "high_recovery_zone":"not_established", "criteria":">=80% whole-rig recovery with adequate independent GT and CI support"},
           "O-B-far":{"status":"not_triggered","reason":"No genuine E32-C input distribution available"},
           "O-B-view-pairs":{"status":("blocked" if counts["O-B-pair"]["blocked"] else "pass") if pairs["trigger_arms"] else "not_triggered",
                              "trigger_arms":pairs["trigger_arms"],"paired":len(comparison),
                              "reason":"Add two training views only if a preregistered 5/10cm single-view arm fails recovery at sqrt(F) < .05"},
           "O-C2":{"status":"pass" if c2_measured==6 else "blocked","completed":c2_measured,"expected":6},
           "O-C3":c3,"O-D":design["scopes"]["O-D"],"new_recovery_counts":counts}
    alternates=[t for t in design["e31_reference"] if t["case"].get("e28Distance")==.1]
    gates["O-A-seed-repeat"]={"status":"not_triggered","registered_seeds":[2417,2427],
        "historical_10cm_alternate_controls":[t["arm"] for t in alternates],
        "reason":"The two archived directions at 10cm give the same A0 recovery outcome within each GT; no seed dependence was established."}
    gates["superseded_zero_optimization_preflights"]=len(preflight)
    dump(dest/"gates.json",gates)
    evidence = []
    for key in ("OR-room-color-48D","OR-double-spot-color","OA-fixed-A0","OA-fixed-A5","OA-color-A0","OA-color-A5",
                "OB-point-room-32011-10","OB-point-complex-32011-10","OB-mixed-fixed-05","OB-mixed-color-05"):
        best = key+"-live" if keyed.get(key+"-live",{}).get("status") in ("pass","fail") else key
        fig = evidence_sheet(out/"arms"/best,dest/"figures"/(best+".png"))
        if fig:
            evidence.append(dict(arm=best,path=fig.relative_to(dest).as_posix(),sha256=sha(fig)))
    manifest["figures"]=evidence
    if args.archive:
        supplement=ROOT/"docs/blackbox-e32-o/frozen-asset-supplement.zip"
        if supplement.is_file():
            if supplement.resolve()!=(dest/supplement.name).resolve():
                shutil.copyfile(supplement,dest/supplement.name)
            manifest["classroom_supplement"]={"file":supplement.name,"sha256":sha(supplement),"license":"CC0"}
        training = []
        input_meta = {}
        known = h.e30.targets.keys() | {v["case"]["e28Target"] for v in design["e31_reference"]}
        for c in realized.values():
            key = c["e28Target"]
            if key in known or key in input_meta or not (out/"targets"/(key+".rgb")).exists():
                continue
            path = out/"targets"/(key+".rgb")
            meta = read(path.with_suffix(".json"))
            if sha(path) != meta["framesSha256"]:
                raise ValueError(f"New target bytes differ: {key}")
            # Only low-resolution native training RGB and the target receipt are published.
            # Full-session HDR frames remain local; independent held-out is evidenced separately.
            buf = path.with_suffix(".train")
            with path.open("rb") as f:
                buf.write_bytes(f.read(3*448*256*3*4))
            if sha(buf) != meta["hash"]:
                raise ValueError(f"New target train bytes differ: {key}")
            training += [(f"targets/{key}.rgb",buf),(f"targets/{key}.json",path.with_suffix(".json"))]
            input_meta[key]=meta
        manifest["native_archives"]=zip_sources(dest,"native-ledger",kept)
        manifest["native_members_sha256"]=files
        manifest["new_training_archives"]=zip_sources(dest,"training-targets",training,encode_targets=True)
        manifest["new_training_metadata"]=input_meta
        manifest["source_overlays"]={}
        for p in sorted(out.glob("source-overlay-*.zip")):
            shutil.copyfile(p,dest/p.name)
            manifest["source_overlays"][p.name]=sha(p)
        code=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,check=True,capture_output=True,text=True).stdout.strip()
        manifest["repository_code_commit_at_export"]=code
    dump(dest/"manifest.json",manifest)
    report(dest,trials,relations,gates,evidence)
    if args.archive:
        verify_package(dest)
    print(gates,flush=True)


def report(dest,trials,relations,gates,figures):
    counts=gates["new_recovery_counts"]
    def label(t):
        if not t or t["status"]=="blocked":
            return "阻塞"
        return "通过" if t["status"]=="pass" else "未通过"
    def metric(v,fmt=".4g"):
        return "—" if v is None else format(v,fmt)
    def row(t):
        return (f'| {t["arm"]} | {label(t)} | {metric(t.get("initial_rms"))} → {metric(t.get("final_rms"))} | '
                f'{metric(t.get("initial_held_log"))} → {metric(t.get("final_held_log"))} | {metric(t.get("max_final_cm"),".2f")} | '
                f'{metric(t.get("max_final_deg"),".2f")} | {metric(t.get("optimization_s"),".1f")} | {t.get("images","—")} |')
    lines=["# E32-O · Unity 原生 RGB 联合恢复与曲率审计", "",
           f"冻结参照：`{BASE}`。全部在线试次以 Unity URP Native Hard RGB、Signed Log、Strict Collider 为准；Point 用 C3，Spot 方向用 C3-A。每次以 300 秒为墙钟上限，返回预算内真实训练 F 最低的合法灯阵。GT 与独立留出只用于离线评价。",
           "", "## 门槛结果","", "| 实验 | 测量范围 | 结果 |", "|---|---|---|"]
    for k,note in (("O-R","冻结输入、GPU FD 与四个成功控制"),("O-A","两个独立 GT，13 个初值因素臂"),
                   ("O-B","12 个单视角 Point + 4 个三视角混合臂"),("O-C2","6 个固定状态；不是完整恢复"),
                   ("O-C3","跨失败状态的等成本曲率门槛"),("O-D","C 线真实 Candidate 输入副本")):
        g=gates[k]
        detail=f"（{counts[k]['pass']} 通过、{counts[k]['fail']} 未达标、{counts[k]['blocked']} 阻塞）" if k in ("O-A","O-B") else ""
        lines.append(f'| {k} | {note} | `{g["status"]}`{detail} |')
    lines+= ["", "`O-A`/`O-B` 的门槛表示试次已完整测量；单次物理恢复另列。物理通过要求最大位置误差 ≤5 cm、强度误差 ≤5%，Spot 朝向/开放锥角 ≤3°，彩色最大 log 色比误差 ≤0.05。训练表为 √F（加权 Signed Log 误差）；留出为两个独立机位的 Signed Log NRMSE RMS。二者不参与物理门槛。", "",
              "## O-R · 冻结回归", "",
              f"四个历史成功角色中，本轮匹配目标实际恢复 {gates['O-R']['physical']}/4。训练目标字节变化的角色："+(", ".join(gates["O-R"]["historical_bytes_differ"]) or "无")+"。历史字节不同的条目单列重拍目标，不称逐位复跑；同状态重复捕获、原生相机矩阵、映射 scale 和输入散列分别归档。E31 发布的 S/D 原始回执使用 CPU FD，E32-O 使用稳定 GPU Anchored FD + CPU Gram；历史回执是冻结输入对照，不与本轮合并为同配置样本。", ""]
    header=["| 试次 | 物理 | 训练 √F（初→末） | 独立留出（初→末） | 最大位置 cm | 最大方向 ° | 优化 s | 相机图 |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    lines+= header+[row(t) for t in trials if t["arm"] in gates["O-R"]["native_arms"]]
    lines+= ["", "## O-A · 初值因素", "",
              "A0 是原 E31 组合扰动；A1 只改位置，A2 只改 Spot 方向，A3 只改 log 强度，A4 只改彩色 GT 色度，A5 改位置和方向，A6 再将强度/可调颜色设为标称/中性。A1–A6 未改动的分量仍从第一步开放。固定色的 A4 不适用。", ""] + header
    factor=[t for t in trials if t["stage"]=="O-A"]
    lines += [row(t) for t in factor]
    summaries=[]
    for k in ("fixed","color"):
        group=[t for t in factor if t["family"]==k]
        clean=[t["factor"] for t in group if t["status"]=="pass"]
        summaries.append(f"{k}：{', '.join(clean) or '无通过臂'}（{len(clean)}/{len(group)}）")
    lines += ["", "物理恢复通过臂："+"；".join(summaries)+"。"]
    a2=[t for t in factor if t["factor"]=="A2" and t.get("max_final_cm") is not None]
    if len(a2)==2 and all(t["status"]=="fail" for t in a2):
        lines += [f"仅扰动 Spot 方向的 A2 也在两套 GT 上均未通过：位置从 GT 起步，最终最大偏移分别为 {a2[0]['max_final_cm']:.2f} cm 和 {a2[1]['max_final_cm']:.2f} cm。训练误差可以继续下降，而位置恢复变差；位置扰动不是组合失败的唯一条件。"]
    lines+= ["", "同一 GT 内分别比较各臂。跨 GT 的结果差异同时包含场景照明状态与 seed，不归因于单一因素。[初值因素表](initial-factor.csv)保留逐臂最大/中位位置、方向、绝对 log 强度、色度，以及首个任意候选和首个 incumbent 达标记录。", "",
             "## O-B · 恢复区", "",
             "Point 为 Room / Complex 各一套独立的三盏灯 GT，两个方向种子、5/10/20 cm，训练只用冻结主机位 v0。混合灯阵使用 O-A 的两个独立 GT，复用合法扰动方向，分别取 5 cm/2° 与 20 cm/10°，三视角。全部使用标称强度／中性色起点，保持参数全开。", "",
             "| 样本组 | 位置档 | 通过/完成 | Wilson 95% CI |", "|---|---:|---:|---:|"]
    cells=collections.defaultdict(list)
    for t in trials:
        if t["stage"]=="O-B": cells[(t["family"],t["views"],t["tier_cm"])].append(t)
    for (fam,views,cm), group in sorted(cells.items()):
        n=sum(v["status"] in ("pass","fail") for v in group)
        k=sum(v["status"]=="pass" for v in group)
        lo,hi=wilson(k,n)
        bounds=f"[{lo:.0%}, {hi:.0%}]" if n else "—"
        lines.append(f"| {fam} / {views} view | {cm:.0f} cm | {k}/{n} | {bounds} |")
    base=[t for t in trials if t["stage"]=="O-B" and t["status"] in ("pass","fail")]
    by_scene=[]
    for f in ("room","complex"):
        group=[t for t in base if t["views"]==1 and t["scene"]==f]
        by_scene.append(f"{f} {sum(t['status']=='pass' for t in group)}/{len(group)}")
    point=[t for t in base if t["views"]==1]
    mixed=[t for t in base if t["views"]==3]
    lines += ["",f"单视角 Point 通过 {sum(t['status']=='pass' for t in point)}/{len(point)}（{', '.join(by_scene)}）；三视角混合通过 {sum(t['status']=='pass' for t in mixed)}/{len(mixed)}。不同灯型、扰动和目标的通过率分别报告。"]
    p=gates["O-B-view-pairs"]
    if p["paired"]:
        lines += ["",f"单／三视角配对门槛触发；共登记 {p['paired']} 对。同一初值、同一主视角与 Signed Log scale；仅增加 v1、v2。见[视角配对](view-pairs.csv)。"]
    lines+= ["", "本轮未建立可支持 ≥80% 整套恢复率的可靠区间。历史 E31 的 envelope 12 例和 confirm 8 例在[恢复区台账](recovery-envelope.csv)按各自 GT、目标散列、扰动和视角分开，未与人工单视角 Point 混估。离线区分最近邻距离、同类型位置 Hungarian 指派、位置/方向联合门槛覆盖和优化输出。", "",
             "## O-C · 原生曲率与直接试探", "",
             "C2 使用 E31 末态，各测完整 H1 与 C3(-A) Gram 和 g。扫描用共同初始信任域单位， 0.25/0.5/1 倍步长；只有真实位移对称且两端合法才计算中心曲率。这里 F 写成 ½‖r‖²，对应表中 `*_half`；因此曲率可直接与 `dᵀJᵀJd` 对照。Classroom L6 保留历史 Off 目标作为隔离视角冲突对照，其他五例用 Hard。", "",
             "| 固定状态 | 起始 ½‖r‖² | H1/C3 g 余弦 | 两尺度负中心差分方向数 | 最佳下降：模型 / 等成本直接 | 诊断图数（模型/中心 + 扫描） |", "|---|---:|---:|---:|---:|---:|"]
    for s in relations:
        lines.append(f'| {s["arm"]} | {metric(s.get("f0_half"))} | {metric(s.get("gradient_cos"),".3f")} | {len(s.get("multiscale_directions",[]))} | '
                     f'{metric(s.get("best_model_drop"))} / {metric(s.get("best_direct_drop"))} | {s.get("model_and_center_images","—")} + {s.get("scan_images","—")} |')
    beyond=gates['O-C3']['matched_cost_qualifying_states_before_confirmation']
    named=f"（{', '.join(beyond)}）" if beyond else ""
    lines += ["",f"同时通过两个尺度、噪声下限与等相机成本比较的失败状态：{len(beyond)}/4{named}。C3 在线状态：`{gates['O-C3']['status']}`。负中心差分、合法下降端点和超过直接试探是独立证据；硬阴影处的有限差分不等同于经典 Hessian 特征值；跨尺度信号也不等同于异次端点复拍。", "",
              "## O-D · 真实 Candidate 回放", "", "`blocked`：本地与远端两条分支均未找到可核验的 E32-C 实际候选灯阵、主相机、训练目标、合法域和冻结后端回执。Point 主机位使用冻结 E31 v0；与 C 实际机位是否一致尚无法核验。O-A 的标称起点单列。", "",
              "## 成本与证据", ""]
    active=[t for t in trials if t.get("optimization_s") is not None]
    if active:
        lines += [f"原生恢复批次（含匹配重拍）记录 {len(active)} 个完整试次，合计 {sum(t['images'] for t in active):,} 张在线相机图、{sum(t['optimization_s'] for t in active)/60:.1f} 分钟优化时间；单次中位 {stats.median(t['optimization_s'] for t in active):.1f} 秒。原生进程墙钟、审计图、验收复拍与固定状态前缀成本分列在 [timing.csv](timing.csv)、[curvature-states.csv](curvature-states.csv)。", ""]
    if gates["superseded_zero_optimization_preflights"]:
        lines += ["首批单视角 Point 作业在进入优化前被布局校验拦截。修正后以原目标、原 seed 和原灯阵重跑；零优化预检单独归档，没有计作物理失败。", ""]
    lines += ["[清单与输入散列](manifest.json) · [全部恢复试次](trials.csv) · [预算检查点](checkpoints.csv) · [重复捕获](input-repeat.csv) · [曲率扫描](curvature-scan.csv) · [模型审计](model-audit.csv) · [单灯原生响应](lamp-response.csv) · [门槛](gates.json)", ""]
    for fig in figures:
        lines.append(f'- [{fig["arm"]}：训练/独立留出，GT/初值/返回灯阵]({fig["path"]})')
    lines += ["", "复验：在仓库根目录运行 `python mvp/blackbox_e32_o.py --project tmp/e32-o/repro-project --output tmp/e32-o/repro --unity <Unity.exe>`，然后运行 `python mvp/blackbox_e32_o_report.py --output tmp/e32-o/repro --dest tmp/e32-o/repro-report --archive`。原生 Assets 和历史冻结目标来自归档。控制和标定的全部 native receipt、逐查询数值台账、关键原生图以及新训练 RGB 随报告归档；逐步截图、缓存和完整高分辨率 HDR 不入库。",""]
    lines += ["Classroom 纹理补件为 Christophe Seux 的 Classroom 样例（CC0，[来源](https://www.blender.org/download/demo-files/#classroom)）。补件字节与 E31 冻结 SHA-256 一致，仅用于恢复历史 Classroom L6 Off 场景。",""]
    (dest/"README.md").write_text("\n".join(lines),encoding="utf-8")


def verify_package(dest):
    manifest=read(dest/"manifest.json")
    tests=0
    for kind in ("native_archives","new_training_archives"):
        for path,meta in manifest[kind].items():
            if sha(dest/path)!=meta["sha256"]:
                raise ValueError(f"changed evidence archive: {path}")
            with zipfile.ZipFile(dest/path) as z:
                if set(z.namelist())!=set(meta["members"]):
                    raise ValueError(f"incomplete archive: {path}")
                for name in meta["members"]:
                    data=z.read(name)
                    if kind=="native_archives":
                        expected=manifest["native_members_sha256"][name]
                    elif name.endswith(".rgb.xor32shuffle"):
                        data=decode_target(data)
                        expected=manifest["new_training_metadata"][Path(name).name.split('.')[0]]["hash"]
                    else:
                        key=Path(name).stem
                        if json.loads(data)!=manifest["new_training_metadata"][key]:
                            raise ValueError(f"invalid training target receipt: {name}")
                        continue
                    if hashlib.sha256(data).hexdigest()!=expected:
                        raise ValueError(f"invalid evidence member: {path}/{name}")
                    tests+=1
    for fig in manifest["figures"]:
        if sha(dest/fig["path"])!=fig["sha256"]:
            raise ValueError(f"changed comparison image: {fig['path']}")
        with Image.open(dest/fig["path"]) as im:
            im.verify()
        tests+=1
    for path,expected in manifest["source_overlays"].items():
        if sha(dest/path)!=expected:
            raise ValueError(f"changed executable overlay: {path}")
        revision=Path(path).stem.removeprefix("source-overlay-")
        src=next(s for s in manifest["source"].values() if s["revision"]==revision)
        with zipfile.ZipFile(dest/path) as z:
            for member in z.namelist():
                if hashlib.sha256(z.read(member)).hexdigest()!=src["source"][member]:
                    raise ValueError(f"changed executable evidence: {path}/{member}")
                tests+=1
    if supplement:=manifest.get("classroom_supplement"):
        p=dest/supplement["file"]
        if sha(p)!=supplement["sha256"]:
            raise ValueError("changed Classroom supplement archive")
        with zipfile.ZipFile(p) as z:
            for member in z.namelist():
                expected={k:v for s in manifest["source"].values() for k,v in s.get("supplemented_assets",{}).items()}[member]
                if hashlib.sha256(z.read(member)).hexdigest()!=expected:
                    raise ValueError("changed Classroom texture")
                tests+=1
    print(f"Verified {tests} native records, training targets, figures and source files",flush=True)
    if "followup" in manifest:
        from blackbox_e32_od import verify
        verify(dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"tmp/e32-o/native")
    p.add_argument("--dest",type=Path,default=ROOT/"docs/blackbox-e32-o")
    p.add_argument("--requirements",type=Path,default=Path.home()/"Downloads/E32-O_optimization_requirements.md")
    p.add_argument("--archive",action="store_true")
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.verify:
        verify_package(args.dest)
    else:
        run(args)


if __name__=="__main__":
    main()
