"""E35-O fixed-state experiment orchestration and analysis gates."""
from collections import defaultdict
import math

from blackbox_e26 import read, rows as csv_rows
from blackbox_e29 import sha
from blackbox_e30 import freeze
from blackbox_e32_o import materialize
from blackbox_e35_o import OLD, CONTROLS, E34, S_START, add, historical, prior


def rows(path):
    return csv_rows(path) if path.is_file() else []


def old_run(origin):
    manifest=prior()
    h=manifest["history"].get(origin)
    conditional=read(OLD/"conditional-design.json")["history"].get(origin)
    if conditional or h:
        proof=conditional or h
        hist=proof['origin']
        p=OLD/proof.get("local","reused")/hist
        if not (p/"result.json").exists(): p=OLD/"reused"/hist
        files=proof["verified_members"]
    else:
        p=OLD/"arms"/origin
        files={}
    index=read(E34/"evidence-index.json")["members"]
    for name in ("result.json","branch-trace.csv","budget-queries.csv","budget-candidates.csv","frozen-render-inputs.json","observation-cameras.csv"):
        key=f"{p.parent.name}/{p.name}/{name}"
        if (p/name).exists():
            expected=files.get(name) or index.get(key,{}).get("sha256")
            if not expected or sha(p/name)!=expected: raise ValueError(f"Historical ledger mismatch: {key}")
    r=read(p/"result.json")
    c=manifest["cases"][origin]
    if r["status"]!="completed" or r["targetSha256"]!=c["e34ExpectedTarget"] or r["e31BudgetSeconds"]!=(0 if origin.startswith("C1-") else 300):
        raise ValueError(f"Historical arm not commensurate: {origin}")
    return p,r


def vector(text): return [float(v) for v in text.split(";")] if text else []


def numeric(v):
    try: return float(v)
    except (TypeError,ValueError): return math.nan


def select_stall(path,r,origin,provenance):
    branch=rows(path/"branch-trace.csv")
    full=[z for z in branch if z["source"]=="full"]
    if not full: return [],None
    last=full[-1]["model"]
    trial=[z for z in full if z["model"]==last]
    prior_accepted=[z for z in branch[:branch.index(trial[0])] if z["accepted"]=="1"]
    center=prior_accepted[-1]["theta"] if prior_accepted else ";".join(map(str,r["initial"]))
    trials=[]
    chosen=[]
    for i,z in enumerate(trial):
        delta=vector(z["actual_physical_step"]); predicted=numeric(z["predicted"]); actual=numeric(z["actual"])
        downside=numeric(z['branch_before'])
        kind=("infeasible" if z["legal"]!="1" or z["status"]=="infeasible" else
              "nonpositive_prediction_unqueried" if z["status"]=="nonpositive_prediction" else
              "native_gate" if "native" in z["status"] else
              "subthreshold_decrease" if 0<actual<=max(1e-14,1e-9*downside) and z["accepted"]!="1" else
              "rho_rejected" if actual>0 and numeric(z['rho'])<.02 and z["accepted"]!="1" else
              "accepted" if z["accepted"]=="1" else "queried_no_decrease")
        trials.append(dict(z,origin=origin,provenance=provenance,terminal_trial=i+1,reason=kind,
            queried=math.isfinite(actual),exact_or_small_step=max(map(abs,delta),default=0)<=1e-8,
            pred_F=numeric(z["branch_before"])-predicted,actual_F=numeric(z["branch_before"])-actual,
            committed_final_is_center=all(abs(a-b)<4e-15 for a,b in zip(r["final"],vector(center),strict=True))))
    legal=[t for t in trials if t["legal"]=="1" and not t["exact_or_small_step"] and t["accepted"]!="1"]
    for ordered in ([z for z in legal if z["reason"]=="nonpositive_prediction_unqueried"],
                    sorted((z for z in legal if z["queried"]),key=lambda z:(z["reason"]!="rho_rejected",z["terminal_trial"]))):
        hit=next((t for t in ordered if t["theta"]!=center and all(t["theta"]!=j["theta"] for j in chosen)),None)
        if hit is not None: chosen.append(hit)
    for t in trials: t["selected_retake"]=t in chosen
    return trials, (center,chosen)


def prepare_stall(args,source,d):
    out=args.output
    cases,arms={},[]
    saved={}
    for origin in d["T"]:
        path,r=old_run(origin); c=historical(out,origin)
        audit, retakes=select_stall(path,r,origin,"historical_original_model")
        if not audit or max(int(z["model"]) for z in audit)!=r["models"]:
            key=f"T-rebuild-{origin}"
            add(cases,arms,key,dict(c,initial=r["final"]),"T","e35-stall-rebuild")
            materialize(args,source,dict(cases={key:cases[key]}),key,[arms[-1]])
            path=out/"arms"/key
            k=read(path/"result.json"); k["initial"]=r["final"]
            audit,retakes=select_stall(path,k,origin,"reconstructed_from_saved_incumbent")
        if not retakes:
            raise ValueError(f"No native stop trials available for {origin}")
        center,proposals=retakes
        key=f"T-retake-{origin}"
        labels=["solver_center"]+[f"trial_{t['terminal_trial']}" for t in proposals]
        rigs=[center]+[t["theta"] for t in proposals]
        saved[origin]=dict(rows=audit,labels=labels,rigs=rigs)
        add(cases,arms,key,dict(c,e35RetakeLabels=labels,e35RetakeRigs=rigs),"T","e35-stall")
    freeze(out/"stall-replay.json",saved)
    if arms: materialize(args,source,dict(cases=cases),"T",arms)


def fixed(args,source,d,starts):
    out=args.output
    four={}
    for k in S_START:
        four[k]=historical(out,k)
    cases,arms={},[]
    for tag,c in (("complex-original",four[S_START[0]]),
                  ("complex-stall",dict(four[S_START[0]],initial=old_run(S_START[0])[1]["final"])),
                  ("double-original",four[S_START[1]]), ("new-mixed",starts["GT-B-35001-B"])):
        add(cases,arms,"S1-"+tag,c,"S1","e35-shadow")
    materialize(args,source,dict(cases=cases),"S1",arms)
    prepare_stall(args,source,d)
    cases,arms={},[]
    control=CONTROLS[-1]
    for tag,c in [(k,historical(out,k)) for k in d["C"][:3]]+[
        ("independent",starts["GT-B-35009-B"]),
        ("success",dict(historical(out,control),initial=old_run(control)[1]["final"]))]:
        key=tag if tag.startswith("C1-") else "C-"+tag
        add(cases,arms,key,c,"C","e35-correction")
    materialize(args,source,dict(cases=cases),"C",arms)


def correction_number_control(args,source):
    # Reuse the same historical positive state for a non-zero algebra control.
    # Variant 1 computes explicit/low-rank parity but leaves the RunTrust model unchanged.
    out=args.output
    cases,arms={},[]
    ident="C-numeric-native"
    add(cases,arms,ident,historical(out,"C1-positive"),"C","e33-correction-parity",e33Correction=1)
    materialize(args,source,dict(cases=cases),"C-numeric",arms)
    path=out/"arms"/ident
    rows_=rows(path/"e33-correction.csv")
    if read(path/"result.json")["status"]!="completed" or len(rows_)!=1:
        raise ValueError("Missing native nonzero low-rank algebra control")
    x=rows_[0]
    if int(x["columns"])<1 or float(x["parity_h"])>5e-10 or float(x["parity_g"])>5e-10 or float(x["orthogonality"])>1e-10 or float(x["psd_min"])<-1e-10:
        raise ValueError("Native nonzero low-rank algebra control failed")


def s_gate(out,d):
    candidates={k:[] for k in d["gates"]["S"]["order"]}
    for path in sorted((out/"arms").glob("S1-*")):
        tab=rows(path/"e35-shadow-proposals.csv")
        by=defaultdict(list)
        for x in tab:
            if x["damping"]=="fixed" and x["status"]=="legal": by[x["model"]].append(x)
        for model in candidates:
            n=min(len(by["J0"]),len(by[model]));
            if n<3: continue
            b=max(by["J0"][:n],key=lambda z:float(z["actual"]))
            a=max(by[model][:n],key=lambda z:float(z["actual"]))
            # Compare the least favorable observed pair; historical cases with same fixture count once.
            margin=min(vector(b["repeat_F"]))-max(vector(a["repeat_F"]))
            noise=max(1e-12,1e-9*float(b["F0"]),3*max(float(b["repeat_range"]),float(a["repeat_range"])))
            if margin>noise and min(float(a["F0"])-x for x in vector(a["repeat_F"]))>noise:
                candidates[model].append(dict(arm=path.name,fixture=path.name.removeprefix("S1-").split("-")[0],advantage=margin,noise=noise,queries=n))
    selected=next((k for k,w in candidates.items() if len(w)>=2 and len({a["fixture"] for a in w})>=2),None)
    return dict(status="triggered" if selected else "not_triggered",selected=selected,wins=candidates)


def c_gate(out):
    checks=[]
    for name in ("C1-positive","C1-spot","C1-mixed","C-independent","C-success"):
        p=out/"arms"/name
        parity=rows(p/"e35-correction-parity.csv")
        tab={r["variant"]:r for r in rows(p/"e35-correction-new.csv")}
        c2=tab.get("C2",{}); c1=tab.get("C1",{})
        rec=dict(arm=name,mathematical_parity=bool(parity and parity[0]["passed"]=="1"),c2=c2.get("status","missing"),passed=False)
        if rec["mathematical_parity"] and c2.get("status")==c1.get("status")=="novel":
            reps=vector(c2["repeat_F"]); direct=vector(c1["repeat_F"]); base=vector(tab.get("C0",{}).get("repeat_F", ""))
            gate=max(float(parity[0]["noise_gate"]),3*(max(reps)-min(reps)),3*(max(direct)-min(direct)),
                     3*(max(base)-min(base)) if base else 0)
            margin=min([float(c1["shared_best"]),*direct,*base])-max(reps)
            rec.update(margin=margin,gate=gate,lower_error=float(c2["corrected_error"])<float(c2["baseline_error"]))
            rec["passed"]=bool(margin>gate and rec["lower_error"])
        checks.append(rec)
    wins={r["arm"] for r in checks if r["passed"] and r["arm"] in {"C1-spot","C1-mixed","C-independent"}}
    return dict(status="triggered" if len(wins)>=2 and "C-independent" in wins else "not_triggered",won=sorted(wins),checks=checks)


def online_result(out,ident):
    p=out/"arms"/ident
    r=read(p/"result.json")
    if r["status"]!="completed": raise ValueError(f"No completed online result: {ident}")
    return r


def held_raw(paths):
    values=[float(z["raw_nrmse"]) for p in paths for z in rows(p/"view-metrics.csv")
            if z["state"]=="final" and int(z["view"]) in (5,6)]
    return math.sqrt(sum(v*v for v in values)/len(values)) if values else math.nan


def u_gate(out,d):
    gained,lost,by_gt=[],[],defaultdict(list)
    for u in d["U"]:
        if u["unlock"]!=4: continue
        key=u["id"]; pair=key.removesuffix("4")+"0"
        a,b=[online_result(out,k) for k in (key,pair)]
        if b["pass"] and not a["pass"]: lost.append(key)
        if a["pass"] and not b["pass"] and u["distribution"]=="B": gained.append(key)
        if u["distribution"]=="B":
            by_gt[u["gt"]].append(held_raw([out/"arms"/key])/max(held_raw([out/"arms"/pair]),1e-30))
    threshold=d["gates"]["U"]["other_gt_heldout_ratio"]
    viable=bool(gained) and not lost and all(not all(x>threshold for x in v) for v in by_gt.values())
    return dict(status="triggered" if viable else "not_triggered",B_gained=gained,lost=lost,B_heldout_ratios=by_gt)


def conditions(args,source,d,starts):
    out=args.output
    gates=dict(S=s_gate(out,d),C=c_gate(out),U=u_gate(out,d))
    freeze(out/"launch-gates-e35.json",gates)
    if gates["U"]["status"]=="triggered":
        cases,arms={},[]
        origin="U4-double-34002-U4"
        add(cases,arms,"Utrust-historical-double",historical(out,origin),"Utrust","e33-unlock",e33Unlock=4,e35CurrentNewAxisRadius=True)
        add(cases,arms,"Utrust-new-mixed",starts["GT-B-35009-B"],"Utrust","e33-unlock",e33Unlock=4,e35CurrentNewAxisRadius=True)
        materialize(args,source,dict(cases=cases),"Utrust",arms)
    model=gates["S"]["selected"]
    if model:
        cases,arms={},[]
        for k in d["S2"]:
            c=starts[k] if k in starts else historical(out,k)
            add(cases,arms,f"S2-{k}-{model}",c,"S2","e33-unlock",method="H1" if model=="H1" else "C3",
                e35Columns="" if model=="H1" else model,e28Save=True)
        materialize(args,source,dict(cases=cases),"S2",arms)
        edges=[]
        for k,a in zip(d["S2"],arms,strict=True):
            new=online_result(out,a["id"])
            if k in starts:
                b=(out/"arms"/f"U-{k.removeprefix('GT-')}-U0",None); old=read(b[0]/"result.json")
            else: b=old_run(k); old=b[1]
            h0=held_raw([b[0]])
            h1=held_raw([out/"arms"/a["id"]])
            edges.append(dict(case=k,baseline=b[0].name,new=a["id"],base_pass=old["pass"],pass_=new["pass"],base_raw=h0,raw=h1))
        inter=any(z["pass_"] and not z["base_pass"] for z in edges) and all(not z["base_pass"] or z["pass_"] and z["raw"]<=1.25*z["base_raw"] for z in edges)
        freeze(out/"shadow-interaction-gate.json",dict(status="triggered" if inter else "not_triggered",edges=edges))
        if inter:
            cases,arms={},[]
            for k in d["S2"]:
                c=starts[k] if k in starts else historical(out,k)
                add(cases,arms,f"SU4-{k}-{model}",c,"SU4","e33-unlock",method="H1" if model=="H1" else "C3",
                    e33Unlock=4,e35Columns="" if model=="H1" else model,e28Save=True)
            materialize(args,source,dict(cases=cases),"SU4",arms)
    return gates
