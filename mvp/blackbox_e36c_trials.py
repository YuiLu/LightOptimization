"""Candidate/L0 handoff, A36 Oracle ladder, and B36 development and confirmation."""

from collections import Counter
import subprocess

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_metrics import errors, rig_hash
from blackbox_e32c_report import display
from blackbox_e33c_report import write_json
from blackbox_e34c_experiments import scored_trial
import blackbox_e36c_analysis as analyze
import blackbox_e36c_inputs as plan
import blackbox_e36c_native as native
import blackbox_e36c_sparse as sparse


def state_file(args,key,views=1):
    return args.work/"analysis"/f"{key}-{views}v.json"


def state(args,key,views=1):
    return e32.load(state_file(args,key,views))


def relative_metrics(target,image,scales):
    result={}
    for index,(reference,actual,scale) in enumerate(zip(target,image,scales,strict=True)):
        ref=np.asarray(reference,dtype=np.float64)
        rgb=np.asarray(actual,dtype=np.float64)
        pairs=((ref,rgb),(native.slog(ref,scale),native.slog(rgb,scale)),(display(ref),display(rgb)))
        for label,(a,b) in zip(("raw","log","display"),pairs,strict=True):
            ratio=float(np.linalg.norm(b-a)/np.sqrt(np.inner(a,a)+1e-12))
            result.setdefault(label,[]).append(ratio)
    return result


def observation(args,p,views):
    case=p["case"]
    name=case+("-v3" if len(views)==3 else "")
    path=args.work/"blind/targets"/f"{name}.rgb"
    target=native.fmap(path,1,len(views))[0]
    scales=[native.scale(frame) for frame in target]
    return name,e32.sha_file(path),scales


def native_call_partial(args,directory,name,role,jobs):
    """If Unity returns a task-specific failure, preserve every independent completed receipt."""
    if not jobs:
        return directory/name
    try:
        return e32.call(args,directory,name,role,jobs)
    except subprocess.CalledProcessError:
        result=directory/name
        if not any((result/j["id"]/"error.txt").is_file() for j in jobs):
            raise
        return result


def candidate_job(args,p,key,label,alternative,analysis,*,ident=None,views=(0,),candidate_views=(0,),
                  diagnostic=None,lm_cap=0,pre_spent=None,candidate_frames=None):
    case=p["case"]
    candidate_seconds=pre_spent if pre_spent is not None else alternative.get("standalone_candidate_s",
                                                analysis["acquisition_s"]+analysis["prepare_s"]+alternative["seconds"])
    arm=ident or f"{key}-{label}"
    base=dict(id=arm,pool=key,method=label,case=case,seed=p["seed"],k=p["config"]["k"],
              diagnostic=int(p["oracle"] if diagnostic is None else diagnostic),candidate_views=list(candidate_views),
              views=list(views),candidate_pre_seconds=candidate_seconds,candidate_acquisition_s=analysis["acquisition_s"],
              candidate_gram_s=analysis["prepare_s"],candidate_optimizer_s=alternative.get("seconds",0),
              candidate_status=alternative.get("stop","supplied_diagnostic_start"),dictionary_origin=analysis["origin"],
              logical_olat_images=analysis["olat_images"] if candidate_frames is None else candidate_frames,
              logical_dictionary_setup=analysis["setup_images"],source="E36-C",alternative=alternative)
    if not alternative.get("complete",True) or alternative.get("stop")=="candidate_time" or candidate_seconds>=plan.CANDIDATE_LIMIT:
        base.update(status="blocked",reason="candidate exceeded 90s or lacked a complete K-support",job=None)
        return base
    case_id,digest,scales=observation(args,p,views)
    task=dict(p["config"],target_hash=digest)
    base["job"]=plan.job(task,arm,case_id,views,method=label,seed=p["seed"],rig=alternative["rig"],
                          e36_scales=scales,e36_pre_spent=candidate_seconds,e36_lm_limit=lm_cap)
    return base


def compact(job):
    return {k:v for k,v in job.items() if k not in ("job","alternative")}


def run_recoveries(args,stage,schedule,truth):
    jobs=[j["job"] for j in schedule if j["job"] is not None]
    output=native_call_partial(args,args.work/"blind",stage,"e36-l0",jobs)
    rows,starts=[],[]
    for entry in schedule:
        fields=compact(entry)
        entry_id=entry["id"]
        path=output/entry_id
        if entry["job"] is None or not (path/"complete").is_file():
            reason=entry.get("reason","Unity trial failed before producing a complete native receipt")
            if (path/"error.txt").is_file():
                reason=(path/"error.txt").read_text(errors="replace").splitlines()[0]
            rows.append({**fields,"source":"E36-C","status":"blocked","reason":reason,"phase":stage})
            continue
        original=e32.load(path/"result.json")
        score,start=scored_trial(entry["job"],path,truth[entry["case"]])
        if rig_hash(entry["alternative"]["rig"])!=start["initial_hash"]:
            raise ValueError(f"Actual native L0 handoff changed in {entry_id}")
        draws=e32.table(path/"draws.csv")
        drawn=sum(int(x["group_cameras"]) for x in draws)
        if drawn!=score["total_images"] or score["total_images"]!=original["hard_cameras"]+original["off_cameras"]:
            raise ValueError(f"Native Draw ledger differs in {entry_id}")
        hard=sum(int(x["group_cameras"]) for x in draws if x["stage"]=="initial_retake")
        if hard!=len(entry["views"]):
            raise ValueError(f"Recovery didn't evaluate exactly one complete initial rig in {entry_id}")
        pre=entry["candidate_pre_seconds"]
        time_budget=original["budget_time"]
        if time_budget>300 or time_budget<pre or score["total_images"]>1_000_000:
            raise ValueError(f"Recovery budget contract failed in {entry_id}")
        over=str(original["stop"]) in ("wall_clock","deadline","evaluation_budget","budget")
        incumbent=score["final_pass_physical"]
        score.update(fields,phase=stage,status="blocked" if over else "completed_pass" if incumbent else "completed_fail",
                     reason="frozen wall or evaluation deadline" if over else "",input_exactly_verified=1,
                     final_pass_physical=0 if over else incumbent,incumbent_pass=incumbent,
                     candidate_s=pre+score["candidate_seconds"],candidate_under_60=int(pre+score["candidate_seconds"]<=60),
                     candidate_native_Hard_images=hard,shared_olat_actual_for_this_arm=0,
                     standalone_images=score["total_images"]+entry["logical_olat_images"]+entry["logical_dictionary_setup"],
                     loading_and_native_setup_s=original["setup_time"],whole_budget_s=time_budget,
                     raw_proxy=entry["alternative"].get("raw"),log_proxy=entry["alternative"].get("log"),
                     used_ids=";".join(map(str,entry["alternative"].get("ids",[]))),
                     nnls_kkt=entry["alternative"].get("kkt"),nnls_converged=entry["alternative"].get("converged"),
                     lower_hits=len(entry["alternative"].get("low",[])),upper_hits=len(entry["alternative"].get("high",[])))
        rows.append(score)
        start.update(fields,phase=stage,source="E36-C",case_id=entry["job"]["case_id"],case=entry["case"],scales=entry["job"]["e36_scales"],
                     candidate_position_ids=entry["alternative"].get("ids",[]),exact_handoff_verified=True,
                     e36_pre_spent=pre,budget_300_s=300,native_L0_limit=entry["job"]["e36_lm_limit"])
        starts.append(start)
    payload=dict(rows=rows,starts=starts,scheduled=[compact(s) for s in schedule])
    write_json(args.work/f"{stage}-result.json",payload)
    counts=Counter(r["status"] for r in rows)
    print(stage,dict(counts),flush=True)
    return payload


def a_oracle(args,frozen,truth):
    schedule=[]
    for key in plan.A_POOLS:
        if not state_file(args,key).is_file():
            continue
        p=frozen["pools"][key]
        state_data=state(args,key)
        arms=dict(A0=state_data["real"]["B0"],**state_data["oracle_arms"])
        for label,sol in arms.items():
            schedule.append(candidate_job(args,p,key,label,sol,state_data,diagnostic=label!="A0"))
    return run_recoveries(args,"A-near-support",schedule,truth)


def scoring_jobs(args,frozen):
    tasks,bindings,seen={},[],{}
    for key in plan.A_POOLS+plan.ORACLE_POOLS:
        if not state_file(args,key).is_file():
            continue
        p=frozen["pools"][key]
        state_data=state(args,key)
        options=dict(state_data["real"])
        options["near-support"]=state_data["oracle_arms"]["A2"]
        options.update({f"swap-{i+1}":r for i,r in enumerate(state_data["swaps"])})
        for label,choice in options.items():
            if not choice.get("complete",True):
                continue
            digest=rig_hash(choice["rig"])
            ident=seen.setdefault((p["case"],digest),f"score-{key}-{label}")
            tasks[ident]=plan.job(p["config"],ident,p["case"],rig=choice["rig"])
            bindings.append(dict(id=ident,pool=key,case=p["case"],method=label,oracle=int(p["oracle"]),
                                 raw_proxy=choice["raw"],log_proxy=choice["log"],rig_sha256=digest))
    return list(tasks.values()),bindings


def assess_solutions(args,frozen):
    cache=args.work/"B-hard-result.json"
    if cache.is_file():
        return e32.load(cache)
    tasks,bindings=scoring_jobs(args,frozen)
    out=native_call_partial(args,args.work/"evaluator","B-offline-Hard","e36-frame",tasks)
    first={}
    for row in bindings:
        ident=row["id"]
        p=out/ident
        if not (p/"complete").is_file():
            row.update(status="blocked",reason="native Hard scoring failed")
            continue
        if ident not in first:
            reference=native.fmap(target_path(args,row["case"],(0,)),1)[0]
            rec=e32.load(p/"capture.json")
            rgb=native.fmap(p/"pixels.rgb",1)[0]
            met=relative_metrics(reference,rgb,[native.scale(reference[0])])
            first[ident]=(met,rec)
            actual=1
        else:
            actual=0
        met,rec=first[ident]
        row.update(status="completed",hard_F=met["log"][0]**2,hard_raw=met["raw"][0],hard_display=met["display"][0],
                   hard_rgb_sha256=rec["frame_hash"],score_offline_Hard_images=actual,
                   score_offline_warm_images=rec["setup_images"] if actual else 0)
    write_json(cache,bindings)
    return bindings


def target_path(args,case,views):
    return analyze.target_path(args,case,views)


def choose_method(args,scores):
    """Freeze one mechanism using only the designated natural development pools."""
    lookup={(r["pool"],r["method"]):r for r in scores if r.get("status")=="completed"}
    candidates=[key for key in plan.DEV_POOLS if key in plan.A_POOLS and state_file(args,key).is_file()]
    results=[]
    for index,method in enumerate(sparse.METHODS[1:]):
        comparisons=[]
        for k in candidates:
            entry=state(args,k)["real"]
            base,alt=entry["B0"],entry[method]
            if (k,method) not in lookup:
                comparisons.append(dict(pool=k,gain=False,serious=True,hard_win=False,complete=False))
                continue
            origin,other=lookup[k,"B0"]["hard_F"],lookup[k,method]["hard_F"]
            diff=base["support_bottleneck_cm"]-alt["support_bottleneck_cm"]
            gain=alt["support_match_60"]>base["support_match_60"] or (diff>=10 and diff>=.10*base["support_bottleneck_cm"])
            serious=(alt["support_match_60"]<base["support_match_60"] or diff< -30 or
                     other>2*origin and other-origin>.001)
            comparisons.append(dict(pool=k,gain=gain,serious=serious,hard_win=other<origin,complete=True,
                 B0_cm=base["support_bottleneck_cm"],alternative_cm=alt["support_bottleneck_cm"],
                 B0_match_60=base["support_match_60"],alternative_match_60=alt["support_match_60"],B0_Hard=origin,alternative_Hard=other))
        gains=sum(r["gain"] for r in comparisons)
        drop=sum(r["serious"] for r in comparisons)
        wins=sum(r["hard_win"] for r in comparisons)
        results.append(dict(method=method,eligible=gains>=2 and not drop,gains=gains,serious_regressions=drop,hard_wins=wins,
                            tie_order=index,pairs=comparisons))
    choice=min(results,key=lambda r:(-int(r["eligible"]),-r["gains"],r["serious_regressions"],-r["hard_wins"],r["tie_order"]))
    answer=dict(selected=choice["method"],offline_eligible=choice["eligible"],comparison=results,
                development_pools=candidates,extra_hard_dev_pools_excluded_from_selection=["alchemist256-3509","museum256-3527"])
    e32.dump(args.work/"B-method-lock.json",answer)
    return answer


def binary_pairs(left,right):
    a={r["pool"]:r for r in left}
    b={r["pool"]:r for r in right}
    pairs=[]
    for key in dict.fromkeys((*a,*b)):
        l,r=a.get(key,{}),b.get(key,{})
        left_pass=l.get("final_pass_physical")
        right_pass=r.get("final_pass_physical")
        same=l.get("dictionary_origin")==r.get("dictionary_origin") and l.get("target_hash")==r.get("target_hash")
        if left_pass is not None and right_pass is not None and not same:
            raise ValueError(f"Candidate comparison changed the dictionary or target: {key}")
        complete=left_pass is not None and right_pass is not None and l.get("status")!="blocked" and r.get("status")!="blocked"
        outcome=("win" if right_pass>left_pass else "loss" if right_pass<left_pass else "tie") if complete else "blocked"
        row=dict(pool=key,case=l.get("case",r.get("case")),seed=l.get("seed",r.get("seed")),
                 diagnostic=l.get("diagnostic",r.get("diagnostic",0)),outcome=outcome,
                 baseline_id=l.get("id"),alternative_id=r.get("id"),same_dictionary_and_target=int(same))
        for prefix,trial in (("B0",l),("alternative",r)):
            for k in ("final_pass_physical","initial_bottleneck_position_cm","initial_max_relative_intensity",
                      "initial_Hard_F","final_Hard_F","final_bottleneck_position_cm","final_max_relative_intensity",
                      "candidate_s","lm_seconds","whole_budget_s","standalone_images","phase","status","stop"):
                row[f"{prefix}_{k}"]=trial.get(k)
        pairs.append(row)
    return pairs


def development(args,frozen,truth,a,lock):
    schedule=[]
    baselines={r["pool"]:r for r in a["rows"] if r["method"]=="A0" and r["status"]!="blocked"}
    used=[]
    for key in plan.DEV_POOLS:
        if not state_file(args,key).is_file():
            continue
        p=frozen["pools"][key]
        choice=state(args,key)
        if key in baselines:
            used.append(dict(baselines[key],reused_baseline=True))
        else:
            schedule.append(candidate_job(args,p,key,"B0",choice["real"]["B0"],choice))
        schedule.append(candidate_job(args,p,key,lock["selected"],choice["real"][lock["selected"]],choice))
    result=run_recoveries(args,"B-development",schedule,truth)
    result["reused"]=used
    pairs=binary_pairs(used+[r for r in result["rows"] if r["method"]=="B0"],
                       [r for r in result["rows"] if r["method"]==lock["selected"]])
    main=[r for r in pairs if not r["diagnostic"]]
    counts=Counter(r["outcome"] for r in main)
    allow=bool(lock["offline_eligible"] and counts["win"]>0 and counts["loss"]==0)
    gate=dict(selected=lock["selected"],offline_eligible=lock["offline_eligible"],pairs=pairs,
              natural_win=counts["win"],natural_loss=counts["loss"],natural_tie=counts["tie"],
              activate_independent=allow)
    write_json(args.work/"B-development-gate.json",gate)
    return result,gate


def gate_policy(args):
    policy=dict(A_native_amplitude_max_pools=2,A_native_amplitude_passed_only=False,A_native_amplitude_score_abs=.001,
        A_native_amplitude_score_rel=.25,A_native_amplitude_diagnostic_models=20,
        trial_deadline_counters_grouped=True,P1_standalone_common_budget_s=300,P1_per_branch_s=120,
        P1_selector="lowest native training Hard among legal incumbents, ties to full U256",
        C_optional_rule="B* offline-eligible, at least one natural L0 gain and no natural paired loss")
    e32.dump(args.work/"conditional-policy.json",policy)
    return policy


def amplitude_controls(args,frozen,a):
    policy=gate_policy(args)
    jobs=[]
    evidence=[]
    for row in a["rows"]:
        if row["method"]!="A3" or row.get("status")!="completed_fail":
            continue
        native_score=row["initial_Hard_F"]
        proxy_score=row["log_proxy"]
        gap=abs(native_score-proxy_score)
        trigger=(gap>policy["A_native_amplitude_score_abs"] and gap>policy["A_native_amplitude_score_rel"]*max(native_score,proxy_score))
        if not trigger or len(jobs)>=policy["A_native_amplitude_max_pools"]:
            continue
        key=row["pool"]
        p=frozen["pools"][key]
        f=state(args,key)
        ident=f"{key}-native-amplitude"
        jobs.append(plan.job(p["config"],ident,p["case"],rig=f["oracle_arms"]["A3"]["rig"],e36_scales=f["scales"]))
        evidence.append(dict(pool=key,id=ident,case=p["case"],proxy_F=proxy_score,observed_initial_Hard=native_score,gap=gap))
    directory=native_call_partial(args,args.work/"blind","A-native-amplitude","e36-amplitude",jobs)
    for row in evidence:
        path=directory/row["id"]
        if (path/"complete").is_file():
            row.update(e32.load(path/"amplitude.json"),status="completed")
            if row["models"]>20 or any(a["p"]!=b["p"] for a,b in zip(row["initial"],row["final"],strict=True)):
                raise ValueError("Native amplitude diagnostic changed its fixed support.")
        else:
            error=path/"error.txt"
            row.update(status="blocked",reason=error.read_text().splitlines()[0] if error.exists() else "no receipt")
    write_json(args.work/"A-native-amplitude-result.json",evidence)
    return evidence


def independent_confirm(args,frozen,truth,lock,gate):
    if not gate["activate_independent"]:
        payload=dict(status="not_triggered",reason="No offline-eligible B* with net new natural L0 recovery and zero development losses.",
                     pairs=[],rows=[],starts=[])
        write_json(args.work/"B-independent-gate.json",payload)
        return payload
    from blackbox_e34c import put
    planned=frozen["independent"]
    training=[plan.job(v["config"],case,case,rig=truth[case],e36_repeats=1) for case,v in planned.items()]
    held=[plan.job(v["config"],case,case,tuple(frozen["held"][v["base"]]["views"]),rig=truth[case],e36_repeats=1)
          for case,v in planned.items()]
    native_dirs=[native_call_partial(args,args.work/"evaluator",stage,"e36-frame",jobs)
                 for stage,jobs in (("B-confirm-train",training),("B-confirm-held",held))]
    new_control={}
    pool_keys=[]
    all_pools=frozen["pools"].copy()
    for case,v in planned.items():
        train,other=[d/case for d in native_dirs]
        train_receipt=e32.load(train/"capture.json")
        for directory,views in ((train,1),(other,len(frozen["held"][v["base"]]["views"]))):
            actual,repeat=[native.fmap(directory/f,1,views)[0] for f in ("pixels.rgb","repeat.rgb")]
            for a,b in zip(actual,repeat):
                data=native.compare_frames(a,b,a,native.scale(a))
                if data["raw_relative_l2"]>plan.REL_TOL or data["log_F_delta"]>plan.LOG_TOL:
                    raise ValueError(f"Independent GT static repeat failed: {case}")
        put(target_path(args,case,(0,)),(train/"pixels.rgb").read_bytes())
        new_control[case]=dict(folder=str(other.relative_to(args.work)),views=frozen["held"][v["base"]]["views"])
        for seed in plan.CONFIRM_SEEDS:
            key=f"confirm-{case}-{seed}"
            pool_keys.append(key)
            all_pools[key]=dict(case=case,config=dict(v["config"],target_hash=train_receipt["frame_hash"]),seed=seed,count=256,oracle=False)
    e32.dump(args.work/"B-new-held.json",new_control)
    keys=pool_keys+list(plan.CONTROLS)
    context=dict(frozen,pools=all_pools)
    paths=native.capture_dictionaries(args,context,keys,"B-confirmation-dictionaries")
    schedule=[]
    for key in keys:
        p=all_pools[key]
        choice=analyze.analyze_pool(args,key,p,paths[key],truth[p["case"]],main=False,methods=("B0",lock["selected"]))
        for method in ("B0",lock["selected"]):
            schedule.append(candidate_job(args,p,key,method,choice["real"][method],choice))
    output=run_recoveries(args,"B-independent-and-controls",schedule,truth)
    pairs=binary_pairs([r for r in output["rows"] if r["method"]=="B0"],[r for r in output["rows"] if r["method"]==lock["selected"]])
    cases={r["case"] for r in pairs if r["outcome"]=="win" and r["pool"] in pool_keys}
    recovered_gt=cases|{r["case"] for r in gate["pairs"] if not r["diagnostic"] and r["outcome"]=="win"}
    natural=[r for r in pairs if r["pool"] in pool_keys]
    control=[r for r in pairs if r["pool"] in plan.CONTROLS]
    retains_controls=all(r["alternative_final_pass_physical"]==1 for r in control) and len(control)==2
    net=gate["natural_win"]-gate["natural_loss"]+sum(r["outcome"]=="win" for r in natural)-sum(r["outcome"]=="loss" for r in natural)
    promote=net>0 and len(recovered_gt)>=2 and len(cases)>=1 and retains_controls
    payload=dict(status="completed",promote=promote,independent_success_gt=sorted(cases),new_success_gt=sorted(recovered_gt),
                 natural_net=net,retains_controls=retains_controls,pairs=pairs,**output)
    write_json(args.work/"B-independent-gate.json",payload)
    return payload
