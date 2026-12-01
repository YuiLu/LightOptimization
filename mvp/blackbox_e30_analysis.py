"""Physical-coordinate analyses of E30 native normal matrices."""

import math
import hashlib

import numpy as np

from blackbox_e29_analysis import gram_parts, numbers, serialize
from blackbox_e28_report import write_csv
from blackbox_e29_report import checkpoint_header
from blackbox_e30 import read, rows, sha

CHECK_TOL = {"encoded": 1e-5, "loss": 1e-8, "relative_loss": 1e-3}
POSITION = ("X", "Y", "Z")
DIRECTION = ("SpotTangentU", "SpotTangentV")


def relative(a, b):
    return float(np.linalg.norm(a-b) / max(1e-30, np.linalg.norm(b)))


def lamp_damping(gram, layout):
    lamps = np.array([r["lamp"] for r in layout])
    maxima = np.array([gram.diagonal()[lamps == key].max() for key in lamps])
    return np.diag(np.maximum(max(1e-10, 1e-6 * maxima.max()), maxima))


def chart_transform(case, pose, layout, distance):
    n = len(layout)
    transform = np.eye(n)
    first_spot = 4*len(case["e28Colors"]) + sum({"original":0, "white":1, "colored":2}.get(c,0) for c in case["e28Colors"])
    units = np.array([float(x["maximum"])-float(x["minimum"]) for x in layout])
    for spot_index, spot in enumerate(case["e28Spots"]):
        indices = 5*spot_index + first_spot
        direction = np.array(pose[indices:indices+3])
        u = np.cross([0,1,0] if abs(direction[1]) < .9 else [1,0,0], direction)
        u /= np.linalg.norm(u)
        v = np.cross(direction, u)
        v /= np.linalg.norm(v)
        axes = {r["coordinate"].removeprefix("Position").removeprefix("World"): int(r["index"])
                for r in layout if int(r["lamp"]) == spot+1}
        for angle, tangent in zip(DIRECTION, (u, v)):
            if angle not in axes:
                continue
            row = axes[angle]
            for k, axis in enumerate(POSITION):
                if axis in axes:
                    column = axes[axis]
                    transform[row,column] = -math.degrees(tangent[k] * units[column] / distance) / units[row]
    return transform


def spot_blocks(gram, layout, common):
    for lamp in set(q["lamp"] for q in layout):
        groups={q["coordinate"]:int(q["index"]) for q in layout if q["lamp"]==lamp}
        p=[groups[k] for k in POSITION if k in groups]
        d=[groups[k] for k in DIRECTION if k in groups]
        if not p or not d:
            continue
        hpp,hpd,hdd=gram[np.ix_(p,p)],gram[np.ix_(p,d)],gram[np.ix_(d,d)]
        def inverse_root(h):
            values,vectors=np.linalg.eigh(h)
            keep=values>max(1e-30,values[-1]*1e-9)
            return (vectors[:,keep]/np.sqrt(values[keep]))@vectors[:,keep].T
        ip,id0=inverse_root(hpp),inverse_root(hdd)
        overlap=np.linalg.svd(ip@hpd@id0,compute_uv=False)
        remaining=hdd-hpd.T@ip@ip@hpd
        yield dict(common,lamp=lamp,canonical=float(overlap[0]),direction_remaining_norm=float(
            np.sqrt(max(0,np.trace(remaining))/max(1e-30,np.trace(hdd)))))


def algebraic_equivalence(output, dest):
    basis_results, plane_algebra, blocks, per_lamp = [], [], [], []
    spec = read(output/"manifest-A-fixed.json")
    index = {(a["case"], a["method"], a["e30Distance"]): a for a in spec["arms"]}
    for (case, method, distance), arm in index.items():
        folder = output/"arms"/arm["id"]
        base = output/"arms"/index[case,method,0]["id"]
        norm = rows(folder/"plane-normal.csv")[0]
        layout = rows(folder/"layout-audit.csv")
        n = len(layout)
        g = numbers(norm["gram"]).reshape(n,n)
        grad = numbers(norm["gradient"])
        converted = dict(norm, dimension=n, normalized_gram=norm["gram"])
        _, b = gram_parts(converted, layout)
        blocks.extend(b)
        scales=numbers(norm["trust_scale"])
        per_lamp.extend(spot_blocks(g*scales[:,None]*scales[None,:],layout,{"arm":arm["id"],"distance_m":distance,"state":norm["state"]}))
        if distance:
            original = rows(base/"plane-normal.csv")[0]
            h0 = numbers(original["gram"]).reshape(n,n)
            k0 = numbers(original["gradient"])
            scale = numbers(original["trust_scale"])
            case_data = spec["cases"][case]
            s = chart_transform(case_data, case_data["initial"], layout, distance)
            damping = lamp_damping(h0, layout)
            a0 = h0 + .002*damping
            d0 = np.linalg.solve(a0,-k0)
            predicted0 = float(-(2*k0@d0+d0@h0@d0))
            coords = np.linalg.solve(s.T@a0@s, -s.T@k0)
            direct = s@coords
            same_h, same_k = s.T@h0@s, s.T@k0
            predicted1 = float(-(2*same_k@coords+coords@same_h@coords))
            e = relative(direct/scale,d0/scale)
            p = abs(predicted1-predicted0)/max(1e-30,abs(predicted0))
            basis_results.append(dict(arm=arm["id"], comparison=index[case,method,0]["id"], case=case,
                                      method=method, distance=distance, physical_step_relative_error=e,
                                      predicted_relative_error=p, original_prediction=predicted0, transported_prediction=predicted1,
                                      scale=serialize(scale), old_physical_step=serialize(d0/scale), transported_physical_step=serialize(direct/scale),
                                      physical_damping=serialize(damping.diagonal()), transform=serialize(s),
                                      transported_damping=serialize(s.T@damping@s), passed=e<=1e-8 and p<=1e-8))
            plane_algebra.append(dict(arm=arm["id"], gram_error=relative(g,same_h), gradient_error=relative(grad,same_k)))
    for name, value in (("covariant-damping.csv",basis_results),("plane-fd-versus-transport.csv",plane_algebra),
                        ("plane-block-coupling.csv",blocks),("plane-per-spot-coupling.csv",per_lamp)):
        write_csv(dest/name, value)
    return {"checks": len(basis_results), "passes": sum(x["passed"] for x in basis_results),
            "maximum_relative_step_error": max(x["physical_step_relative_error"] for x in basis_results),
            "maximum_relative_prediction_error": max(x["predicted_relative_error"] for x in basis_results)}


def observation_analysis(output, dest):
    projections, conflicts, energy = [], [], []
    spec = read(output/"manifest-D-fixed.json")
    for arm in spec["arms"]:
        folder = output/"arms"/arm["id"]
        records = rows(folder/"observation-normal.csv")
        layout = rows(folder/"layout-audit.csv")
        size = len(layout)
        vector = numbers(records[5]["weakest"])
        model = [numbers(r["sum_gradient"]) * numbers(r["trust_scale"]) for r in records]
        for row in rows(folder/"observation-cameras.csv"):
            if row["role"]=="observation":
                energy.append(dict(arm=arm["id"],view=row["view"],target_sha256=row["target_sha256"],
                                   signed_log_energy=1/(5*float(row["weight"])**2)-1e-12))
        for i, r in enumerate(records):
            normal = dict(r, dimension=size, f=r["mean_f"], normalized_gram=r["sum_gram"])
            scale = numbers(r["trust_scale"])
            g = numbers(r["sum_gram"]).reshape(size,size) * scale[:,None] * scale[None,:]
            _, parts = gram_parts(normal, layout)
            for q in parts:
                q.update(view_set=r["views"])
                projections.append(q)
            for lamp in {q["lamp"] for q in layout}:
                sub = [int(q["index"]) for q in layout if q["lamp"] == lamp]
                projections.append(dict(arm=arm["id"], view_set=r["views"], part="lamp_all", compared_with=lamp,
                                        sensitivity=math.sqrt(max(0,g.diagonal()[sub].sum()))))
            for j in range(i):
                a,b = model[i],model[j]
                conflicts.append(dict(arm=arm["id"], view_set=r["views"], with_set=records[j]["views"],
                                      angle_deg=math.degrees(math.acos(float(np.clip(a@b/max(1e-30,np.linalg.norm(a)*np.linalg.norm(b)),-1,1)))),
                                      weak3_energy=float(vector@g@vector) if len(vector) else None,
                                      gradient_retained_norm=float(np.linalg.norm(a)/max(1e-30,np.linalg.norm(model[5])))))
    write_csv(dest/"observation-projection.csv", projections)
    write_csv(dest/"observation-gradient-agreement.csv", conflicts)
    write_csv(dest/"observation-target-energy.csv",energy)


def optional(path):
    return rows(path) if path.is_file() else []


def hardware_trials(a, case, result, folder, audit):
    r = result
    line = dict(arm=a["id"], stage=a["stage"], case=a["case"], label=a.get("label",""), method=a["method"], policy=a["policy"],
                status="completed_audit" if audit else r["status"], stop=r.get("stop"), reason=r.get("reason"),
                distance_m=a.get("e30Distance",0), device="GPU" if a.get("gpu") else "CPU", fit_views=a.get("e30FitViews") or 3, seed=a.get("seed",0),
                cap=r["cap"], fit_images=r["cameras"], target_sha256=r.get("targetSha256"), target_id=case["e28Target"], source_sha256=r.get("sourceSha256"),
                audit_images=r.get("auditCameras"), acceptance_images=r.get("acceptanceCameras"), models=r.get("models"), accepted=r.get("accepted"),
                seconds=r.get("seconds"), solve_seconds=r.get("optimizationSeconds"), initial_f=r.get("initialLoss"), final_f=r.get("loss"),
                physical_pass=r.get("pass"), final_legal=r.get("legal"), first_pass_image=r.get("firstPassCamera"),
                first_incumbent_image=r.get("firstIncumbentCamera"), first_pass_model=r.get("firstPassModel"),
                first_incumbent_model=r.get("firstIncumbentModel"), first_pass_seconds=r.get("firstPassSeconds"),
                first_incumbent_seconds=r.get("firstIncumbentSeconds"), held_raw=r.get("heldRaw"), held_log=r.get("heldLog"),
                held_display=r.get("heldDisplay"), prior_receipt=a.get("historical") or a.get("e30Historical") or case.get("frozen_from"),
                scene_sha256=case.get("scene_sha256_actual"), dimensions=len(optional(folder/"layout-audit.csv")),
                frozen_pose_from=case.get("pose_evidence"), historical_fit_images=case.get("history_camera"))
    if case.get("e28Transform")=="display":
        line.update(held_raw=None,held_log=None)
    if audit or not r.get("final"):
        return line
    rig = np.array(r["initial"])
    gt = np.array(r["truth"])
    q = rig - gt
    scene = read(folder/"scene.json")
    sizes = np.array([scene["boundsMax"][k]-scene["boundsMin"][k] for k in ("x","y","z")])
    lamps = case["active"]
    colors = case.get("e28Colors") or ["original"]*(len(gt)//4)
    color_width = [1 if c=="white" else 2 if c=="colored" else 0 for c in colors]
    spots = case.get("e28Spots") or []
    positions = [100*float(np.linalg.norm(q[4*i:4*i+3]*sizes)) for i in lamps]
    power = [abs(math.expm1(float(q[4*i+3])*math.log(9/.055))) for i in lamps]
    color, direction, outer, inner = [], [], [], []
    for i in lamps:
        k = 4*len(colors) + sum(color_width[:i])
        difference = np.abs(q[k:k+color_width[i]])
        color.append(float(difference.max())*(1e6/2500-1e6/9000 if color_width[i]==1 else 6) if len(difference) else 0)
        if i in spots:
            j = 4*len(colors)+sum(color_width)+5*spots.index(i)
            a0,b0 = rig[j:j+3],gt[j:j+3]
            direction.append(math.degrees(math.atan2(np.linalg.norm(np.cross(a0,b0)),a0@b0)))
            outer.append(80*abs(q[j+3]))
            inner.append(98*abs(q[j+4]))
        else:
            direction.append(0); outer.append(0); inner.append(0)
    kind=("position_cm","intensity_relative","color","direction_deg","outer_deg","inner_deg")
    for phase, values in (("initial",[positions,power,color,direction,outer,inner]),
                           ("final",[r.get(k) for k in ("positionCm","intensityRelative","colorError","directionDegrees","outerDegrees","innerDegrees")])):
        for label, array in zip(kind,values):
            if array is not None and len(array):
                line[f"{phase}_{label}"]=serialize(array)
                line[f"{phase}_max_{label}"]=max(array)
                line[f"{phase}_median_{label}"]=float(np.median(array))
    if a["stage"] in ("F-reference","F-calibration-gauge"):
        logarithms=(np.array(r["final"])-gt)[[4*i+3 for i in lamps]]*math.log(9/.055)
        center=float(logarithms.mean())
        line["power_global_scale_relative_to_gt"]=math.exp(center)
        line["power_max_relative_error_after_scale_removal"]=float(np.abs(np.expm1(logarithms-center)).max())
    decisions=optional(folder/"branch-trace.csv")
    line["rejected_trials"]=sum(t["accepted"]=="0" for t in decisions)
    line["infeasible_trials"]=sum(t["legal"]=="0" for t in decisions)
    visual=optional(folder/"visual-stop.csv")
    for tag in ("strict","practical"):
        line[f"first_{tag}_image"]=next((int(t["cameras"]) for t in visual if t[tag]=="1"),None)
        line[f"first_{tag}_incumbent_image"]=next((int(t["cameras"]) for t in visual if t[tag]=="1" and t["incumbent"]=="1"),None)
    return line


def paired_trials(trial):
    by_id={r["arm"]:r for r in trial}
    out=[]
    for name,r in by_id.items():
        stage,case=r["stage"],r["case"]
        if r["status"]=="superseded_gauge_layout":
            continue
        ref=None
        if stage in ("A-online","C-core","C-long","C-off","C-independent") and not name.endswith("-L0"):
            ref=f"{stage}-{case}-L0"
        if stage=="C-cma":
            ref=f"{stage}-{case}-L0-s{r['seed']}" if r["distance_m"] else f"C-core-{case}-L0"
        if stage=="G1-timing" and "-GPU-" in name:
            ref=name.replace("-GPU-","-CPU-")
        if stage=="F-visual" and not name.endswith("-research"):
            ref=f"{stage}-{case}-research"
        if stage=="D-online" and not name.endswith("-three"):
            ref=name.rsplit("-",1)[0]+"-three"
        if stage=="F-reference" and r["label"] in ("known","fixed_power","nominal_color"):
            nominal=name.removesuffix("-"+r["label"]).removesuffix("-"+r["label"])+"-uncalibrated-uncalibrated"
            if nominal in by_id:
                ref=nominal
        if stage=="F-reference" and r["label"]=="clip":
            ref=name.removesuffix("-clip-clip")+"-known-known"
        if stage=="F-calibration-gauge":
            ref=name.replace("F-calibration-gauge-","F-reference-",1)
            ref=ref.removesuffix("-"+r["label"]).removesuffix("-"+r["label"])+"-uncalibrated-uncalibrated"
        if not ref or ref not in by_id:
            continue
        baseline=by_id[ref]
        row=dict(control=ref,variant=name,stage=stage,case=case,matched_target=r["target_sha256"]==baseline["target_sha256"],
                 cap_equal=r["cap"]==baseline["cap"],cap=r["cap"])
        for key in ("final_f","final_max_position_cm","physical_pass","held_log","fit_images","first_pass_image","first_incumbent_image","solve_seconds"):
            row[key+"_control"]=baseline.get(key); row[key+"_variant"]=r.get(key)
        out.append(row)
    return out


def checkpoint_records(output,spec):
    out=[]
    for a in spec["arms"]:
        if a["label"] not in ("same","cross"):
            continue
        control=f"G2-state-{a['case']}-continuous"
        b,c=[output/"arms"/name for name in (control,a["id"])]
        r,s=[read(f/"result.json") for f in (b,c)]
        state=checkpoint_header(c/"checkpoint-v2.state")
        def scrub(folder,file):
            return [{k:v for k,v in row.items() if k not in ("arm","seconds","diagnostic_cameras")} for row in optional(folder/file)]
        q1,q2=[scrub(f,"query-log.csv") for f in (b,c)]
        t1,t2=[scrub(f,"branch-trace.csv") for f in (b,c)]
        m1,m2=[scrub(f,"cma-draws.csv") for f in (b,c)]
        exact=q1==q2 and t1==t2 and m1==m2 and all(r.get(k)==s.get(k) for k in (
            "final","loss","pass","legal","cameras","models","accepted","stop","firstIncumbentCamera"))
        delta=float(np.max(np.abs(np.array(r["final"])-np.array(s["final"]))))
        f_delta=abs(r["loss"]-s["loss"])
        close=r["pass"]==s["pass"] and r["legal"] and s["legal"] and delta<=CHECK_TOL["encoded"] and (
            f_delta<=CHECK_TOL["loss"]+CHECK_TOL["relative_loss"]*r["loss"])
        difference=next(((x,y) for x,y in zip(q1,q2) if x!=y),None)
        out.append(dict(case=a["case"],control=control,variant=a["id"],mode=a["label"],boundary=state["boundary"],boundary_image=state["result"]["cameras"],
                        checkpoint_sha256=sha(c/"checkpoint-v2.state"),trace_equal=q1==q2,branch_equal=t1==t2,sample_draws_equal=m1==m2,
                        extra_native_images=s["cameras"]-r["cameras"],convergence="exact" if exact else "approximate" if close else "divergent",
                        encoded_max_delta=delta,loss_delta=f_delta,first_difference_phase=difference[0]["phase"] if difference else None,
                        first_difference_image=difference[0]["cameras"] if difference else None,first_difference_same_theta=difference[0]["theta"]==difference[1]["theta"] if difference else None,
                        checkpoint_plane_m=a.get("e30Distance",0),gaussian_calls=state["gaussianCalls"],accepted_at_boundary=state["result"]["accepted"]))
    return out


def render_records(output,spec,prefix="G2-render"):
    data=[]
    for a in spec["arms"]:
        folders=[output/"arms"/f"{prefix}-{s}-{a['case']}-native" for s in ("a","b")]
        frames=[np.fromfile(f/"render-replay.rgb",dtype="<f4").reshape(3,3,448*256*3) for f in folders]
        meta=[rows(f/"render-replay.csv") for f in folders]
        for array,table in zip(frames,meta):
            for i,row in enumerate(table):
                if hashlib.sha256(array[i//3,i%3].tobytes()).hexdigest()!=row["hdr_sha256"]:
                    raise ValueError(f"{row['arm']}: failed frozen frame checksum")
        scale=float(rows(folders[0]/"target.csv")[0]["scale"])
        for mode,index,repeat in (("in_process",0,1),("in_process",0,2),("cross_process",1,0),("cross_process",1,1),("cross_process",1,2)):
            for v in range(3):
                x,y=[f.astype(np.float64) for f in (frames[0][0,v],frames[index][repeat,v])]
                def nrmse(a,b):
                    return float(np.linalg.norm(a-b)/max(1e-30,np.linalg.norm(a)))
                reference,variant=meta[0][v],meta[index][repeat*3+v]
                data.append(dict(case=a["case"],mode=mode,repeat=repeat,view=v,bitwise=reference["hdr_sha256"]==variant["hdr_sha256"],
                                 atlas_equal=reference["atlas_layout"]==variant["atlas_layout"],max_abs=float(np.abs(x-y).max()),raw_nrmse=nrmse(x,y),
                                 log_nrmse=nrmse(np.sign(x)*np.log1p(abs(x)/scale),np.sign(y)*np.log1p(abs(y)/scale))))
    return data
