"""Run and package the E36-C native sparse-recovery study in the existing Light project."""

import argparse
import numpy as np

import blackbox_e32c as e32
from blackbox_e33c_report import write_json
import blackbox_e36c_analysis as analyze
import blackbox_e36c_inputs as plan
import blackbox_e36c_native as native
import blackbox_e36c_trials as trial
import blackbox_e36c_views as views
from blackbox_e36c_dual import dual


def native_regression(args,frozen):
    c=views.prepare(args,frozen,e32.load(args.work/"evaluator/gt.json"))
    samples=(("room256-3319",native.PRIMARY,(0,)),("complex512-3301",native.PRIMARY,(0,)),
             ("museum256-3541",native.MULTI,plan.VIEWS3))
    tasks=[]
    for key,batch,view_ids in samples:
        p=frozen["pools"][key]
        case,target,_=trial.observation(args,p,view_ids)
        tasks.append(plan.job(dict(p["config"],target_hash=target),key,case,view_ids,
            pool_override=p["positions"],pool_size=len(p["positions"]),seed=p["seed"],selector="S0",generator="G0",
            e36_dictionary_batch=batch,e36_dictionary_key=key))
    out=e32.call(args,args.work/"blind","R-native-S0","e36-s0-regression",tasks)
    result=[]
    for key,_,v in samples:
        rows=e32.table(out/key/"baseline.csv")
        replay=trial.state(args,key)["real"]["B0"] if len(v)==1 else c[key]["natural3"]["solver"]
        actual_ids=[int(r["id"]) for r in rows]
        delta=np.max(np.abs(np.array([float(r["intensity"]) for r in rows])-replay["powers"]))
        if actual_ids!=replay["ids"] or delta>2e-5:
            raise ValueError(f"E36 S0 replay differs from frozen Unity S0: {key} {actual_ids}/{replay['ids']}, amplitude delta {delta}")
        result.append(dict(pool=key,views=list(v),same_IDs=True,native_ids=actual_ids,max_power_delta=float(delta)))
    write_json(args.work/"R-native-S0.json",result)


def run_optional_c(args,frozen,truth,lock,gate):
    if not gate["activate_independent"]:
        write_json(args.work/"C-Bstar-result.json",dict(status="not_triggered",rows=[],starts=[]))
        return
    key=plan.C_POOLS[0]
    p=frozen["pools"][key]
    v=views.prepare(args,frozen,truth)[key]
    schedule=[]
    for n,vids in ((1,(0,)),(3,plan.VIEWS3)):
        data=v[f"natural{n}"]
        folder=args.work/data["origin"]
        target=native.fmap(analyze.target_path(args,p["case"],vids),1,n)[0]
        d=analyze.s.Dictionary(folder,analyze.positions(folder),target,vids,stored_views=3)
        solver=analyze.s.solve(d,p["config"]["k"],lock["selected"],data["acquisition_s"])
        if solver["complete"]:
            solver["rig"]=analyze.lamp_rig(d,solver)
        schedule.append(trial.candidate_job(args,p,key,f"Bstar-V{n}{n}",solver,data,views=vids,candidate_views=vids))
    output=trial.run_recoveries(args,"C-Bstar",schedule,truth)
    write_json(args.work/"C-Bstar-result.json",dict(status="completed",**output))


def execute(args,frozen,truth):
    if args.phase=="C":
        native_regression(args,frozen)
        views.run(args,frozen,truth)
        return
    trial.gate_policy(args)
    a=trial.a_oracle(args,frozen,truth)
    trial.amplitude_controls(args,frozen,a)
    scores=trial.assess_solutions(args,frozen)
    lock=trial.choose_method(args,scores)
    _,gate=trial.development(args,frozen,truth,a,lock)
    confirmation=trial.independent_confirm(args,frozen,truth,lock,gate)
    native_regression(args,frozen)
    views.run(args,frozen,truth)
    run_optional_c(args,frozen,truth,lock,gate)
    dual(args,frozen,truth,confirmation)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("all","native","recover","C","evaluate","report"))
    parser.add_argument("--code-commit")
    args=plan.args_for(parser)
    if args.phase in ("all","native"):
        frozen,truth=plan.prepare(args)
        plan.repeat(args,frozen,truth)
        r=native.repeat_audit(args,frozen)
        if not r["stage256-3433"]["passed"] and r["stage256-3433"]["panel"]=="R-repeat":
            native.repeat_stage_isolated(args,frozen,truth)
        native.run_ab_capture(args,frozen)
        native.auxiliary_capture(args,frozen,truth)
        analyze.primary_analysis(args,frozen,truth)
        native.margin_noise_calibration(args,frozen,truth)
    else:
        frozen=e32.load(args.work/"inputs.json")
        truth=e32.load(args.work/"evaluator/gt.json")
    if args.phase in ("all","recover","C"):
        execute(args,frozen,truth)
    if args.phase in ("all","evaluate"):
        from blackbox_e36c_eval import evaluate
        evaluate(args,frozen)
    if args.phase in ("all","report"):
        from blackbox_e36c_report import report
        report(args,frozen,truth)


if __name__=="__main__":
    main()
