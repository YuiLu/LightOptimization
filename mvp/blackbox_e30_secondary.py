"""Independent E30 response/visual lanes and conditional isolation controls."""

import math

from blackbox_e30 import MIX, POINT, complete, digest, freeze, local_target, read, rows, run_stage
from blackbox_e30_protocol import anchored, arm, at_pose

E_CASES = ("OK20", "color-full-911-xyziuv", MIX[-1])
REFERENCE = ("complex-GT-P28", "complex-GT-P42", "room-GT-P35")
VISUAL = (*POINT, MIX[0], MIX[-1])


def response_cases(args, evidence, source):
    scans, arms = {}, []
    for name, old in zip(E_CASES, ("R-OK20-baseline", "R-color-full-911-xyziuv-baseline", f"C-core-{MIX[-1]}-L0")):
        case = local_target(evidence.case(name), source)
        r = complete(args,old)
        prior = case["initial"]
        accepted = []
        for x in rows(args.output/"arms"/old/"branch-trace.csv"):
            if x["accepted"] != "1":
                continue
            pose = list(map(float, x["theta"].split(";")))
            accepted.append((prior, pose, x["cameras"], x["model"]))
            prior = pose
        if len(accepted)<3:
            raise ValueError(f"{name} has only {len(accepted)} accepted pairs")
        selected = (("early", accepted[0]), ("middle", accepted[len(accepted)//2]), ("tail", accepted[-1]))
        override = case["initial"].copy()
        k = 4*case["active"][0]+3
        override[k] += -.025 if override[k] > .96 else .025
        for label,(first,second,camera,model) in (*selected, ("single-light", (case["initial"],override,0,0))):
            ident = f"{name}-{label}"
            scans[ident] = at_pose(case,ident,first,old)
            scans[ident].update(history_camera=camera, history_model=model, history_stop=r["stop"])
            arms.append(arm("E-fixed", ident, label, policy="e30-response", e30ResponseNext=second))
    return scans, arms


def response(args, evidence, source):
    cases, arms = response_cases(args, evidence, source)
    existing=args.output/"manifest-E-fixed.json"
    if existing.is_file() and (args.output/"E-online-gate.json").is_file():
        prior=read(existing)
        if prior["code"]!=source["code"] and arms==prior["arms"] and all(
            all(c[k]==prior["cases"][name][k] for k in ("initial","truth","e28Target")) for name,c in cases.items()):
            receipts=[complete(args,a["id"]) for a in arms]
            if all(r and r["status"]=="completed" and r["sourceSha256"]==prior["code"] for r in receipts):
                print(f'E-fixed: verified frozen {prior["source"]} receipts',flush=True)
                return
    run_stage(args, "E-fixed", cases, arms, source, evidence)
    checks = {}
    for a in arms:
        data = rows(args.output/"arms"/a["id"]/"response-normal.csv")
        ref = float(data[0]["actual_reduction"])
        good = [r["scheme"] for r in data[2:] if (ref > 1e-11 and r["legal"] == "1" and
            int(r["refreshed"]) <= .8*int(r["total"]) and float(r["proposal_cosine"]) >= .95 and
            max(float(r["gram_relative"]),float(r["gradient_relative"])) <= .10 and float(r["actual_reduction"]) >= .80*ref)]
        checks[a["case"]] = dict(eligible=good, reference_decrease=ref if math.isfinite(ref) else None,
                                 reference_proposal_legal=data[0]["legal"]=="1")
    robust = [case for case in E_CASES if sum(bool(checks[case+"-"+s]["eligible"]) for s in ("early","middle","tail")) >= 2]
    freeze(args.output/"E-online-gate.json", dict(ready=len(robust)>=2, samples=robust, state_checks=checks,
           prerequisites="in addition to physical fidelity, a candidate needs <=80% column rebuild to have possible image savings"))


def visual(args, evidence, source):
    cases = anchored(evidence, source, VISUAL)
    previous = f"A-online-{MIX[-1]}-L0.5"
    row = complete(args,previous)
    failed = row["final"]
    quality = [q for q in rows(args.output/"arms"/previous/"view-metrics.csv") if q["role"]=="fit_retake" and q["state"]=="final"]
    f_log=max(float(q["log_nrmse"]) for q in quality)
    f_display=max(float(q["display_nrmse"]) for q in quality)
    if row["pass"] or f_log>.02 or f_display>.01:
        raise ValueError("Visual-only diagnostic snapshot did not meet its registered physical/visual condition")
    freeze(args.output/"F-visual-snapshot.json",dict(arm=previous,worst_log=f_log,worst_display=f_display,physical_pass=False))
    purpose = "failure-snapshot-color-mix"
    cases[purpose] = at_pose(cases[MIX[-1]], purpose, failed, previous)
    arms = []
    for name in (*VISUAL[:-1], purpose):
        for label in ("research", "visual", "refine"):
            arms.append(arm("F-visual",name,label,policy="e30-visual-refine" if label=="refine" else "e30-visual-fit",
                            e29Visual="" if label=="research" else "practical",e29MeasureVisual=True,e28Save=name==purpose))
    run_stage(args,"F-visual",cases,arms,source,evidence)


def reference(args, evidence, source):
    cases, arms = {}, []
    for name in REFERENCE:
        datum = local_target(evidence.case(name, f"F-{name}-F0"), source)
        cases[name] = datum
        arms.append(arm("F-reference",name,"matched"))
        transforms = {
            "ev+0.5": (("uncalibrated", ""), ("known", "ev+0.5"), ("fixed_power", "")),
            "ev-0.5": (("uncalibrated", ""), ("known", "ev-0.5"), ("fixed_power", "")),
            "wb": (("uncalibrated", ""), ("known", "wb"), ("nominal_color", "")),
            "display": (("known", "display"), ("clip", "display-clip")),
        }
        for exposure, settings in transforms.items():
            key = digest(["E30 local reference-domain target", datum["e28Target"], exposure])
            for label, mapping in settings:
                ident = f"{name}-{exposure}-{label}"
                c = {k:v for k,v in datum.items() if k not in ("target_sha256","frames_sha256","scale","historical_target_id")}
                axes = list(c["e28Axes"])
                axis = {"fixed_power": "i", "nominal_color": "uvt"}.get(label)
                if axis:
                    axes[0] = axes[0].translate(str.maketrans("","",axis))
                    if axes[0] == c["e28Axes"][0]:
                        continue   # All Point colors were already frozen in this condition.
                    c["gauge"] = {"lamp": 1, "anchor": "frozen physically perturbed input", "fixed_axes": axis}
                cases[ident] = dict(c,id=ident,e28Transform=exposure,e29RenderMap=mapping,e28Target=key,e28Axes=axes)
                arms.append(arm("F-reference",ident,label))
    run_stage(args,"F-reference",cases,arms,source,evidence)
    run_stage(args,"F-gauge",{n:cases[n] for n in REFERENCE},
              [arm("F-gauge",n,"analytic_native_replay",policy="e29-gauge") for n in REFERENCE],source,evidence)


def calibration_gauge(args,evidence,source,registered):
    selected=[a for a in registered["arms"] if a["label"] in ("fixed_power","nominal_color")]
    cases={a["case"]:registered["cases"][a["case"]] for a in selected}
    arms=[dict(a,id=a["id"].replace("F-reference-","F-calibration-gauge-",1),stage="F-calibration-gauge",
               e30PerLampAxes=True, historical=a["id"]) for a in selected]
    if len(arms)!=8:
        raise ValueError("The reference gauge manifest requires six fixed-power and two fixed-color controls")
    run_stage(args,"F-calibration-gauge",cases,arms,source,evidence)


def extra_ladder(args,evidence,source):
    selected = read(args.output/"M-star.json")["distance"]
    isolated = {}
    for name in MIX:
        isolated[name] = {
            str(lamp): [label for label in ("C0","H1","Mstar") if
                (r:=complete(args,f"C-oracle-base-{name}-oracle-L{lamp}-{label}")) and r["pass"]]
            for lamp in (1,2)}
    choices = [n for n in MIX if all(isolated[n].values()) and not complete(args,f"C-core-{n}-L{selected:g}")["pass"]]
    freeze(args.output/"C-ladder-gate.json",dict(cases=isolated,selected=choices[:1]))
    if choices:
        names = [f"{choices[0]}-{s}" for s in ("L12","L123","L1235")]
        cases = {n:local_target(evidence.case(n,f"C-ladder-{n}-C3-A"),source) for n in names}
        run_stage(args,"C-ladder",cases,[arm("C-ladder",n,f"L{selected:g}",distance=selected) for n in names],source,evidence)


def gt_hashes(args, evidence, source):
    historical,_=evidence.regression()
    cases, arms = {}, []
    for key, original in sorted(historical.items()):
        for version, c in (("archive",original),("local",local_target(original,source))):
            name=f"{key}-{version}"
            cases[name]=dict(c,id=name)
            arms.append(arm("R-gt-hashes",name,version,policy="e29-replay-target",e30GtHashes=True))
    run_stage(args,"R-gt-hashes",cases,arms,source,evidence)


def atlas_hashes(args, evidence, source):
    prior=read(args.output/"manifest-G2-render-a.json")
    cases=prior["cases"]
    for mode in ("a","b"):
        stage=f"G2-atlas-{mode}"
        arms=[arm(stage,name,"native",method="Off" if c["target"]=="Off" else "C3",
                  policy="e30-render-replay") for name,c in cases.items()]
        run_stage(args,stage,cases,arms,source,evidence)


def mixed_snapshot(args,evidence,source):
    name=MIX[-1]
    candidates=[complete(args,f"D-online-{name}-L0-{mode}") for mode in ("single","pairs")]
    if not all(candidates) or any(r["triggered"] for r in candidates):
        return
    old=f"D-online-{name}-L0-three"
    history=complete(args,old)
    key=name+"-three-view-final"
    c=at_pose(local_target(evidence.case(name),source),key,history["final"],old)
    c["history_camera"]=history["cameras"]
    stage="D-branch-snapshot"
    arms=[arm(stage,key,label,cap=4725//4,policy="e30-view-branch",e30FitViews=3,selected=mode)
          for label,mode in (("single","forced"),("pairs","forced-pairs"))]
    run_stage(args,stage,{key:c},arms,source,evidence)


def run(args, evidence, source):
    freeze(args.output/"protocol-secondary.json", {
        "E": {"source_cases": E_CASES, "accepted_pair_indices": ["first","middle","last"], "controlled_log_power_encoded_delta": .025,
              "chart_or_stencil_change_requires_refresh":True,"position_refresh_m":.03,"relative_log_power_refresh":.03,
              "angle_refresh_deg":1, "min_unrebuilt_columns":.20},
        "F": {"hold_nominal_gauge": "pin L1 power or color axes to frozen initial values",
              "visual_cases":VISUAL, "reference_cases":REFERENCE, "ev":[-.5,.5], "temperature_or_chroma_domain": "linear RGB",
              "visual_snapshot": f"A-online-{MIX[-1]}-L0.5", "max_refine_fraction": .1}})
    extra_ladder(args,evidence,source)
    mixed_snapshot(args,evidence,source)
    gt_hashes(args,evidence,source)
    atlas_hashes(args,evidence,source)
    # Run faster independent application checks before the larger raw-HDR archives.
    visual(args,evidence,source)
    reference(args,evidence,source)
    response(args,evidence,source)
