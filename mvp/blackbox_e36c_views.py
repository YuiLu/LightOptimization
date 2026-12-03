"""Factorial camera diagnostics using the same observed candidate positions and T0 columns."""

import argparse
from collections import defaultdict

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_metrics import errors, xyz
from blackbox_e33c_report import write_json
from blackbox_e34c_experiments import from_xyzI
import blackbox_e36c_analysis as analyze
import blackbox_e36c_inputs as plan
import blackbox_e36c_native as native
import blackbox_e36c_sparse as sparse
from blackbox_e36c_trials import candidate_job, run_recoveries

FACTOR="C-view-factorial"
DIAGNOSTICS="C-exact-and-near"
FACTOR_ARMS=(("V11",1,1),("V31",3,1),("V13",1,3),("V33",3,3))


def factor_dict(args,p,key,case_truth,views,exact):
    width=len(views)
    stage=native.VERIFY if exact else native.MULTI
    path=args.work/"blind"/stage/key
    cap=e32.load(path/"capture.json")
    coords=analyze.positions(path)
    expected=[xyz(l) for l in case_truth] if exact else [[r[d] for d in "xyz"] for r in p["positions"]]
    if not np.array_equal(np.array(coords,dtype="<f4"),np.array(expected,dtype="<f4")):
        raise ValueError(f"Factorial changed the shared candidate position order: {key}")
    target=native.fmap(analyze.target_path(args,p["case"],views),1,width)[0]
    d=sparse.Dictionary(path,coords,target,views,stored_views=3)
    complete_native=cap["views"]==3 and cap["olat_images"]==3*len(coords)
    if not complete_native:
        raise ValueError(f"C multi-view dictionary receipt mismatches view budget: {key}")
    if width==3:
        single_cap=cap
        cost_method="actual_three_view_native_acquisition"
    elif exact:
        seconds=cap["generation_s"]+(cap["acquisition_s"]-cap["generation_s"])/3
        single_cap=dict(acquisition_s=seconds,setup_images=3,olat_images=len(coords))
        cost_method="one_third_measured_three_view_figure_excluding_generation"
    else:
        calibration=native.PRIMARY if key in plan.A_POOLS else native.EXTRA
        single_cap=e32.load(args.work/"blind"/calibration/key/"capture.json")
        cost_method="observed_single_view_capture_of_identical_positions"
    data=dict(case=p["case"],key=key,views=list(views),origin=str(path.relative_to(args.work)),
              scopes=["actual_multi_view" if width==3 else "same_T0_columns_of_multi_view_dictionary"],
              standalone_acquisition_method=cost_method,acquisition_s=single_cap["acquisition_s"],
              setup_images=single_cap["setup_images"],olat_images=single_cap["olat_images"],
              actual_shared_native_images=cap["images"],prepare_s=d.prepare_s,scales=d.scales.tolist(),
              raw_weights=d.raw_weights.tolist(),log_weights=d.log_weights.tolist())
    ids,_,_=sparse.nearest_support(case_truth,d.positions)
    data["numeric"]=analyze.numeric_frame_check(d,ids)
    data["observations"]=analyze.observations(d,ids,case_truth)
    if exact:
        raw,_=analyze.exact_fit(d,ids)
        data["solver"]=raw
    else:
        result=sparse.solve(d,len(case_truth),"B0",data["acquisition_s"])
        result["rig"]=analyze.lamp_rig(d,result)
        result.update(analyze.support_metrics(case_truth,d,result["ids"]))
        data["solver"]=result
    return data


def prepare(args,frozen,truth):
    path=args.work/"C-factor-configs.json"
    if path.is_file():
        return e32.load(path)
    data={}
    obs=e32.load(args.work/"C-observations.json")
    for key in plan.C_POOLS:
        p=frozen["pools"][key]
        gt=truth[p["case"]]
        work={}
        for n,views in ((1,(0,)),(3,plan.VIEWS3)):
            work[f"natural{n}"]=factor_dict(args,p,key,gt,views,False)
            work[f"exact{n}"]=factor_dict(args,p,key,gt,views,True)
        raw1=native.fmap(analyze.target_path(args,p["case"],(0,)),1)[0,0]
        raw3=native.fmap(analyze.target_path(args,p["case"],plan.VIEWS3),1,3)[0,0]
        if not np.array_equal(raw1,raw3) or obs[p["case"]]["original_T0_sha256"]!=e32.sha(raw1.tobytes()):
            raise ValueError(f"C T0 varies across the two observation subsets: {key}")
        data[key]=work
    write_json(path,data)
    print("C per-view Log directional finite differences and frozen T0 identity verified",flush=True)
    return data


def run(args,frozen,truth):
    config=prepare(args,frozen,truth)
    factorial,near=[],[]
    for key,options in config.items():
        p=frozen["pools"][key]
        for label,vc,vl in FACTOR_ARMS:
            data=options[f"natural{vc}"]
            factorial.append(candidate_job(args,p,key,label,data["solver"],data,views=plan.VIEWS3 if vl==3 else (0,),
                                           candidate_views=plan.VIEWS3 if vc==3 else (0,)))
        for n in (1,3):
            views=plan.VIEWS3 if n==3 else (0,)
            data=options[f"exact{n}"]
            near.append(candidate_job(args,p,key,f"exact-NNLS-v{n}",data["solver"],data,views=views,candidate_views=views,diagnostic=True))
        if p["case"]==plan.ALCH:
            for suffix,delta in enumerate(plan.PERTURB,1):
                trial=e32.load(args.work/"evaluator/gt.json")[plan.ALCH]
                rig=[e32.lamp((np.array(xyz(l))+.20*np.array(vector)).tolist(),
                             l["intensity"]*float(np.exp(direction*.15)))
                     for l,(vector,direction) in zip(trial,delta,strict=True)]
                for n in (1,3):
                    views=plan.VIEWS3 if n==3 else (0,)
                    data=options[f"exact{n}"]
                    sol=dict(rig=rig,seconds=0,stop="pre_registered_perturbation")
                    near.append(candidate_job(args,p,key,f"perturb-{suffix}-v{n}",sol,data,views=views,candidate_views=views,
                                              diagnostic=True,pre_spent=0,candidate_frames=0))
    factor=run_recoveries(args,FACTOR,factorial,truth)
    controls=run_recoveries(args,DIAGNOSTICS,near,truth)
    return factor,controls


def checkpoints(args,rows,truth):
    output=[]
    groups=defaultdict(list)
    for row in rows:
        if row.get("standalone_images") is not None:
            groups[row["pool"]].append(row)
    for key,entries in groups.items():
        common=min(r["standalone_images"] for r in entries)
        for row in entries:
            case=row["case"]
            file=args.work/"blind"/row["phase"]/row["id"]/"scores.csv"
            scores=e32.table(file)
            offset=row["logical_olat_images"]+row["logical_dictionary_setup"]
            for limit in sorted({256,768,1024,2048,4096,common}):
                if limit>common:
                    continue
                incumbents=[r for r in scores if r["new_incumbent"]=="1" and int(r["cameras"])+offset<=limit]
                if not incumbents:
                    output.append(dict(pool=key,id=row["id"],method=row["method"],budget_images=limit,reached_incumbent=0))
                    continue
                best=incumbents[-1]
                match=errors(truth[case],from_xyzI(best["rig_xyzI"]))
                output.append(dict(pool=key,id=row["id"],method=row["method"],budget_images=limit,reached_incumbent=1,
                                   observed_images=int(best["cameras"])+offset,physical_pass=int(match["passed"]),
                                   training_view_set=";".join(map(str,row["views"])),within_view_F=float(best["F"]),
                                   observed_stage=best["stage"]))
    return output


if __name__=="__main__":
    args=plan.args_for(argparse.ArgumentParser(description=__doc__))
    prepare(args,e32.load(args.work/"inputs.json"),e32.load(args.work/"evaluator/gt.json"))
