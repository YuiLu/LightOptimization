"""Observable support and sparse-solver diagnostics on the frozen frames."""

import argparse
from collections import Counter
from time import perf_counter

import numpy as np

import blackbox_e32c as e32
from blackbox_e32c_metrics import bottleneck, cardinality, distance
from blackbox_e33c_report import write_json
from blackbox_e34c_experiments import pool_metrics, values
import blackbox_e36c_inputs as plan
import blackbox_e36c_native as native
import blackbox_e36c_sparse as s


def positions(path):
    return [values(row) for row in e32.table(path/"pool.csv")]


def target_path(args,case,views):
    return args.work/"blind/targets"/f"{case}{'-v3' if len(views)==3 else ''}.rgb"


def load_dictionary(args,p,folder,views=(0,)):
    tp=target_path(args,p["case"],views)
    rows=positions(folder)
    frame=native.fmap(tp,1,len(views))[0]
    capture=e32.load(folder/"capture.json")
    if "positions" in p and not np.array_equal(np.array(rows,dtype="<f4"),np.array(
            [[r[d] for d in "xyz"] for r in p["positions"]],dtype="<f4")):
        raise ValueError(f"Native capture changed the frozen position stream: {folder}")
    if capture["olat_images"]!=len(rows)*len(views):
        raise ValueError(f"Bad native image ledger: {folder}")
    a=native.fmap(folder/"dark.f32",1,len(views))[0]
    b=native.fmap(folder/"dark-check.f32",1,len(views))[0]
    for i in range(len(views)):
        errors=native.compare_frames(a[i],b[i],frame[i],native.scale(frame[i]))
        if errors["raw_relative_l2"]>plan.REL_TOL or errors["log_F_delta"]>plan.LOG_TOL:
            raise ValueError(f"Dark frames failed the repeat gate: {folder}, view {i}, {errors}")
    return s.Dictionary(folder,rows,frame,views),capture


def lamp_rig(d,state):
    return [e32.lamp(d.positions[i].tolist(),pf) for i,pf in zip(state["ids"],state["powers"],strict=True)]


def support_metrics(truth,d,ids):
    if not len(ids):
        return {}
    cost=distance(truth,d.positions[ids])
    bott,_=bottleneck(cost)
    return dict(support_bottleneck_cm=bott,support_match_60=sum(x>=0 for x in cardinality(cost<=60)),
                support_exact_count=sum(x>=0 for x in cardinality(cost<=1e-3)),
                support_match_20=sum(x>=0 for x in cardinality(cost<=20)))


def spectrum(gram):
    eigen=np.linalg.eigvalsh(gram)
    singular=np.sqrt(np.maximum(0,eigen))
    return dict(gram_eigenvalues=eigen.tolist(),singular_values=singular.tolist(),sigma_min=float(singular[0]),
                sigma_max=float(singular[-1]),condition=(float(singular[-1]/singular[0]) if singular[0]>1e-15 else None))


def observations(d,ids,truth,exact=None):
    g=d.gram[np.ix_(ids,ids)]
    selected=set(ids.tolist())
    valid=np.flatnonzero(d.valid)
    wrong=np.array([i for i in valid if i not in selected],dtype=int)
    whole=np.abs(d.gram[np.ix_(valid,valid)])
    pairs=whole[np.triu_indices_from(whole,k=1)]
    cross=d.gram[np.ix_(ids,wrong)]
    result=dict(effective_cols=len(valid),column_norms=d.norms.tolist(),rejected_cols=np.flatnonzero(~d.valid).tolist(),
        support_norms=d.norms[ids].tolist(), raw_support=spectrum(d.raw_gram[np.ix_(ids,ids)]), normalized_support=spectrum(g),
        coherence_abs_p50_p90_p99_max=np.percentile(pairs,[50,90,99,100]).tolist() if len(pairs) else [],
        minimum_raw_gram_eigen=float(np.linalg.eigvalsh(d.raw_gram)[0]),minimum_normalized_gram_eigen=float(np.linalg.eigvalsh(d.gram)[0]))
    leftovers=[]
    ranked=[]
    angles=[]
    for j,ident in enumerate(ids):
        other=[i for i in range(len(ids)) if i!=j]
        u=g[j,other]
        residual2=g[j,j]-u@np.linalg.lstsq(g[np.ix_(other,other)],u,rcond=1e-11)[0]
        leftovers.append(float(np.sqrt(max(0,residual2))*d.norms[ident]))
        if len(wrong):
            m=int(np.argmax(np.abs(cross[j])))
            ranked.append(dict(chosen=int(ident),wrong=int(wrong[m]),cosine=float(cross[j,m])))
        if exact is not None:
            a,b=exact[j],d.a[ident]*d.divisor[ident]
            den=np.linalg.norm(a)*np.linalg.norm(b)
            c=float(np.clip((a@b)/den,-1,1)) if den>0 else 0.0
            angles.append(float(np.degrees(np.arccos(c))))
    basis=d.a[ids]
    evidence=[]
    for j,v in enumerate(d.views):
        lo,hi=CHANNEL_INTERVAL(j)
        bf=np.ascontiguousarray(basis[:,lo:hi])
        vgram=bf@bf.T
        eig_vec=np.linalg.eigh(vgram)[1][:,0].tolist()
        evidence.append(dict(view=v,scale=float(d.scales[j]),raw_weight=float(d.raw_weights[j]),log_weight=float(d.log_weights[j]),
                             normalized=spectrum(vgram),column_norms=(np.linalg.norm(bf,axis=1)*d.norms[ids]).tolist(),weak_vector=eig_vec))
    result.update(projected_remaining_norms=leftovers,max_wrong_cross_coherence=ranked,real_to_near_column_angle_deg=angles,views=evidence)
    return result


def CHANNEL_INTERVAL(index):
    return index*native.CHANNELS,(index+1)*native.CHANNELS


def numeric_frame_check(d,ids):
    a=np.linspace(s.LO,.61,len(ids))
    z=a*d.divisor[ids]
    r=d.y-z@d.a[ids]
    f=float(r@r)
    gf=d.raw_objective(ids,z)
    declared=s.weighted_fit(d.raw_gram[np.ix_(ids,ids)],d.b[ids]*d.divisor[ids],s.LO,s.HI,weak=~d.valid[ids])
    actual=d.raw_refit(ids,native=True)
    direction=np.linspace(.1,1,len(ids))
    direction/=np.linalg.norm(direction)
    analytic=d.log_grad(ids,z)[0][ids]@direction
    h=1e-5
    finite=(d.log_objective(ids,z+h*direction)-d.log_objective(ids,z-h*direction))/(2*h)
    roundtrip=np.max(np.abs(declared[0]-actual[0]/d.divisor[ids]))
    if abs(f-gf)>1e-9 or roundtrip>1e-9 or abs(finite-analytic)>2e-6*max(1,abs(analytic)):
        raise ValueError(f"FP64 Raw or per-view Log differential failed: {d.path}")
    return dict(raw_explicit=f,raw_gram=gf,raw_gram_delta=abs(f-gf),raw_fit_roundtrip=float(roundtrip),
                baseline_updates_converged=actual[2],baseline_kkt=actual[1],
                log_directional_fd=float(finite),log_directional_gradient=float(analytic),log_gradient_delta=abs(float(finite-analytic)),
                views=list(d.views))


def state(d,ids,z,kkt,converged,stop,start):
    ans=d.solution(ids,z,kkt,converged,stop,start,[],1)
    ans["rig"]=lamp_rig(d,ans)
    return ans


def exact_fit(d,ids):
    start=perf_counter()
    z,kkt,conv=d.raw_refit(ids,native=True)
    raw=state(d,ids,z,kkt,conv,"bounded_raw_nnls",start)
    start=perf_counter()
    out,_,kkt,models,stop=d.refine_log(ids,z)
    log=state(d,ids,out,kkt,kkt<=1e-7,stop,start)
    log["models"]=models
    return raw,log


def replacement_margins(d,ids,is_oracle,target_kind):
    """Refit every one-out replacement in Raw and score those same amplitudes in Log."""
    begin=perf_counter()
    z,_,_=d.raw_refit(ids,native=True)
    base_raw,base_log=d.raw_objective(ids,z),d.log_objective(ids,z)
    candidates=np.setdiff1d(np.arange(len(d.norms)),ids)
    k=len(ids)
    rows=[]
    picks=[]
    for omit in range(k):
        kept=np.delete(ids,omit)
        b=d.basis(kept)
        all_sets=np.column_stack((np.broadcast_to(kept,(len(candidates),k-1)),candidates))
        fits,raw,kkt,converged=d.raw_batch(all_sets)
        loss=np.empty(len(candidates))
        for j in range(0,len(candidates),24):
            cs=candidates[j:j+24]
            amp=fits[j:j+len(cs)]
            rgb=amp[:,:-1]@b
            rgb+=d.dark
            rgb+=amp[:,-1,None]*d.basis(cs)
            # In-place absolute Log map keeps the block small without lowering pixel resolution.
            sign=np.sign(rgb)
            np.abs(rgb,out=rgb)
            rgb/=d.scale_full
            np.log1p(rgb,out=rgb)
            rgb*=sign
            rgb-=d.log_target
            rgb*=d.log_w
            loss[j:j+len(cs)]=np.einsum("ij,ij->i",rgb,rgb)
        rr,lr=int(np.argmin(raw)),int(np.argmin(loss))
        for j in {rr,lr}:
            picks.append(dict(ids=all_sets[j].tolist(),z=fits[j].tolist(),raw=float(raw[j]),log=float(loss[j])))
        rows.append(dict(oracle=int(is_oracle),target_kind=target_kind,omit=omit,removed=int(ids[omit]),tested=len(candidates),
            raw_best_atom=int(candidates[rr]),raw_before=base_raw,raw_after=float(raw[rr]),raw_margin=float(raw[rr]-base_raw),
            log_best_atom=int(candidates[lr]),log_before=base_log,log_after=float(loss[lr]),log_margin=float(loss[lr]-base_log),
            raw_support_rank_in_one_out=1+int(np.sum(raw<base_raw-1e-12)),log_support_rank_in_one_out=1+int(np.sum(loss<base_log-1e-12)),
            nonconverged=int(np.sum(~converged)),max_kkt=float(np.max(kkt)),elapsed_s=perf_counter()-begin,
            log_fit_scope="Log scoring of complete Raw bounded refits"))
    unique={tuple(sorted(x["ids"])):x for x in picks}
    selected=[]
    for winner in (min(picks,key=lambda r:(r["raw"],r["ids"])),min(picks,key=lambda r:(r["log"],r["ids"])),
                   *sorted(unique.values(),key=lambda r:(r["log"],r["ids"]))):
        if any(sorted(winner["ids"])==sorted(r["ids"]) for r in selected):
            continue
        selected.append(winner)
        if len(selected)==2:
            break
    return rows,selected


def exact_responses(args,p,key,d,truth):
    if p["oracle"]:
        ids,_,_=s.nearest_support(truth,d.positions)
        return d.a[ids]*d.divisor[ids,None]
    representative={plan.COMPLEX:"complex512-3301",plan.ROOM:"room256-3319",plan.STAGE:"stage256-3433"}.get(p["case"])
    if representative is None:
        return None
    path=args.work/"blind"/native.A_EXACT/representative
    if not (path/"complete").is_file():
        return None
    raw=native.fmap(path/"olat.f32",len(truth))[:,0].astype(np.float64)
    dark=native.fmap(path/"dark.f32",1)[0,0]
    return (raw-dark)*d.raw_weights[0]


def analyze_pool(args,key,p,path,truth,*,main=True,views=(0,),methods=s.METHODS):
    mode_tag="3v" if len(views)==3 else "1v"
    cache=args.work/"analysis"/f"{key}-{mode_tag}.json"
    if cache.is_file():
        return e32.load(cache)
    started=perf_counter()
    d,capture=load_dictionary(args,p,path,views)
    exact=dict(case=p["case"],seed=p["seed"],views=list(views),origin=str(path.relative_to(args.work)),
               oracle=int(p["oracle"]),acquisition_s=capture["acquisition_s"],setup_images=capture["setup_images"],
               olat_images=capture["olat_images"],prepare_s=d.prepare_s,scales=d.scales.tolist(),
               raw_weights=d.raw_weights.tolist(),log_weights=d.log_weights.tolist(),pool=pool_metrics(truth,d.positions))
    ids,errors,dist=s.nearest_support(truth,d.positions)
    exact["nearest_support"]=dict(ids=ids.tolist(),errors_cm=errors.tolist(),bottleneck_cm=dist)
    exact["numeric"]=numeric_frame_check(d,ids)
    if main:
        if p["oracle"] and dist>1e-3:
            raise ValueError(f"Oracle injected a non-exact support: {key}")
        exact["observations"]=observations(d,ids,truth,exact_responses(args,p,key,d,truth))
        begin=perf_counter()
        gt_a=np.array([l["intensity"]/2 for l in truth])
        a1=state(d,ids,gt_a*d.divisor[ids],0,True,"copied_GT_amplitude",begin)
        a2,a3=exact_fit(d,ids)
        exact["oracle_arms"]={"A1":a1,"A2":a2,"A3":a3}
        exact["margins"],swaps=replacement_margins(d,ids,p["oracle"],"real")
        exact["swaps"]=[]
        for swap in swaps:
            swap.update(powers=(2*np.array(swap["z"])/d.divisor[swap["ids"]]).astype(np.float32).tolist())
            swap["rig"]=lamp_rig(d,swap)
            exact["swaps"].append(swap)
    def solve_all(mode):
        out={}
        for method in methods:
            row=s.solve(d,len(truth),method,capture["acquisition_s"],reference_ids=ids.tolist())
            if row["complete"]:
                row["rig"]=lamp_rig(d,row)
                row.update(support_metrics(truth,d,row["ids"]))
            row["standalone_candidate_s"]=capture["acquisition_s"]+d.prepare_s+row["seconds"]
            out[method]=row
        return out
    exact["real"]=solve_all("real")
    if main and p["oracle"]:
        synth=d.dark+(gt_a*d.divisor[ids])@d.basis(ids)
        if not np.isfinite(synth).all():
            raise ValueError("Synthetic dictionary generated a non-finite observation")
        d.set_target(synth)
        exact["synthetic_target_sha256"]=e32.sha(synth.astype("<f4").tobytes())
        exact["synthetic"]=solve_all("synthetic")
        synth_rows,_=replacement_margins(d,ids,True,"synthetic")
        exact["margins"].extend(synth_rows)
    exact["elapsed_s"]=perf_counter()-started
    cache.parent.mkdir(parents=True,exist_ok=True)
    write_json(cache,exact)
    print(key,mode_tag,"models",list(exact["real"]),"analysis s",round(exact["elapsed_s"],1),flush=True)
    return exact


def primary_analysis(args,frozen,truth):
    write_json(args.work/"R-numerics.json",s.validate_small())
    for key in plan.A_POOLS+plan.ORACLE_POOLS:
        p=frozen["pools"][key]
        path=args.work/"blind"/native.PRIMARY/key
        if (path/"complete").is_file():
            analyze_pool(args,key,p,path,truth[p["case"]])
    for key in ("alchemist256-3509","museum256-3527","museum256-3541"):
        p=frozen["pools"][key]
        path=args.work/"blind"/native.EXTRA/key
        if (path/"complete").is_file():
            analyze_pool(args,key,p,path,truth[p["case"]],main=False)


if __name__=="__main__":
    args=plan.args_for(argparse.ArgumentParser(description=__doc__))
    primary_analysis(args,e32.load(args.work/"inputs.json"),e32.load(args.work/"evaluator/gt.json"))
