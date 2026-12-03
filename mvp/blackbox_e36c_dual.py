"""Conditional E36-C comparison of two fixed S0 starts with the same native dictionary."""

from collections import Counter

import blackbox_e32c as e32
from blackbox_e33c_report import write_json
import blackbox_e36c_analysis as analyze
import blackbox_e36c_inputs as plan
import blackbox_e36c_native as native
import blackbox_e36c_sparse as sparse
from blackbox_e36c_trials import candidate_job,run_recoveries

PHASE="D-fixed-dual-start"


def dual(args,frozen,truth,confirmed):
    if confirmed.get("promote"):
        payload=dict(status="not_triggered",reason="Sparse candidate passed natural and independent retention.",pairs=[],rows=[],starts=[])
        write_json(args.work/"D-two-start-gate.json",payload)
        return payload
    # The same failed R pool stays blocked in the optional comparison.
    gate=e32.load(args.work/"R-gates.json")
    excluded={"p1-e34-stage-three-3433"} if not gate["stage256-3433"]["passed"] else set()
    keys=[k for k in frozen["p1"] if k not in excluded]
    path=native.capture_dictionaries(args,frozen,keys,"D-two-start-dictionaries")
    schedule,logical={},{}
    for key in keys:
        p=frozen["pools"][key]
        gt=truth[p["case"]]
        d,cap=analyze.load_dictionary(args,p,path[key])
        big=sparse.solve(d,len(gt),"B0",cap["acquisition_s"])
        short=sparse.solve(d,len(gt),"B0",cap["acquisition_s"],prefix=64)
        if not big["complete"] or not short["complete"]:
            logical[key]=dict(status="blocked",reason="Dual-start S0 did not complete both exact K supports")
            continue
        for choice in (big,short):
            choice["rig"]=analyze.lamp_rig(d,choice)
        base=dict(origin=str(path[key].relative_to(args.work)),acquisition_s=cap["acquisition_s"],prepare_s=d.prepare_s,
                  olat_images=cap["olat_images"],setup_images=cap["setup_images"])
        candidate=cap["acquisition_s"]+d.prepare_s+big["seconds"]+short["seconds"]
        if candidate+240>300:
            logical[key]=dict(status="blocked",reason="Two bounded LM leases do not fit after Candidate")
            continue
        dedup=sorted((tuple(l["p"][d] for d in "xyz"),l["intensity"]) for l in big["rig"])==sorted(
                     (tuple(l["p"][d] for d in "xyz"),l["intensity"]) for l in short["rig"])
        raw=[candidate_job(args,p,key,"single-G0",big,base),
             candidate_job(args,p,key,"dual-G0",big,base,pre_spent=candidate,lm_cap=120)]
        if not dedup:
            raw.append(candidate_job(args,p,key,"dual-prefix64",short,base,pre_spent=candidate,lm_cap=120))
        schedule[key]=raw
        logical[key]=dict(dedup=dedup,candidate_s=candidate,source_frames=cap["olat_images"],status="planned")
    jobs=[j for pair in schedule.values() for j in pair]
    result=run_recoveries(args,PHASE,jobs,truth)
    rows={r["id"]:r for r in result["rows"]}
    pairs=[]
    for key in frozen["p1"]:
        p=frozen["pools"][key]
        if key in excluded:
            pairs.append(dict(pool=key,case=p["case"],seed=p["seed"],status="blocked",reason="Inside Stage seed3433 still exceeds the registered repeated Log F threshold"))
            continue
        rec=logical[key]
        if rec["status"]!="planned":
            pairs.append(dict(pool=key,case=p["case"],seed=p["seed"],**rec))
            continue
        baseline, *branches=[rows[x["id"]] for x in schedule[key]]
        available=[b for b in branches if b.get("final_Hard_F") is not None]
        if not available or "final_pass_physical" not in baseline:
            pairs.append(dict(pool=key,case=p["case"],seed=p["seed"],status="blocked",reason="No complete comparable native incumbent"))
            continue
        winner=min(available,key=lambda r:(r["final_Hard_F"],r["method"]!="dual-G0"))
        any_pass=max(r.get("incumbent_pass",0) for r in available)
        out=winner.get("incumbent_pass",0)
        single=baseline["final_pass_physical"]
        overhead=sum(max(0,b["whole_budget_s"]-rec["candidate_s"]) for b in available)
        total=rec["candidate_s"]+overhead
        if total>300:
            raise ValueError(f"Measured Dual-start aggregate exceeded the frozen budget: {key}")
        pairs.append(dict(pool=key,case=p["case"],seed=p["seed"],status="completed_pass" if out else "completed_fail",
                          baseline=single,selected=out,any_pass=any_pass,branch_rank_reversal=int(any_pass>out),
                          outcome="win" if out>single else "loss" if out<single else "tie",
                          baseline_id=baseline["id"],selected_id=winner["id"],selected_branch=winner["method"],
                          branches=len(branches),duplicate_start=int(rec["dedup"]),candidate_s=rec["candidate_s"],
                          baseline_total_s=baseline["whole_budget_s"],dual_total_s=total,
                          dual_images=sum(b["total_images"] for b in available)+rec["source_frames"]+winner["logical_dictionary_setup"]))
    outcome=Counter(r.get("outcome","blocked") for r in pairs)
    payload=dict(status="completed",pairs=pairs,outcome=dict(outcome),retain=outcome["win"]>outcome["loss"] and outcome["loss"]==0,**result)
    write_json(args.work/"D-two-start-gate.json",payload)
    return payload
